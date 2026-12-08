//! Fingerprints of seeded NUTS and HMC fits, to check that a change to the
//! samplers leaves their draws identical to the bit.
//!
//! The test hashes every draw and every transition record (acceptance,
//! energy, step size, leapfrog steps, tree depth and termination) of 48
//! seeded fits: NUTS and HMC, a graph model and a custom target, each metric
//! kind, and four warmup and step-size settings. It adds the experimental
//! NUTS entry point with a frozen and an adapted metric. It is ignored
//! because it asserts nothing; it prints a `FINGERPRINTS` block to compare.
//!
//! To compare two revisions, run it in each checkout with the same toolchain
//! (the hash is `std`'s `DefaultHasher`, which may change between Rust
//! releases) and diff the blocks:
//!
//! ```text
//! cargo test --release -p rustmc_core --test sampler_fingerprints -- \
//!     --ignored --nocapture > fingerprints.txt
//! ```
//!
//! For a revision that predates this file, copy it into that checkout's
//! `rust_core/tests/` first. Every line must match.

use rustmc_core::data::DataBinding;
use rustmc_core::graph::Graph;
use rustmc_core::sampler::{
    sample, sample_nuts_experimental, MetricKind, SampleResult, SamplerConfig, SamplerType,
};
use rustmc_core::target::{sample_target, LogDensity};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

fn fingerprint(fit: &SampleResult) -> u64 {
    let mut h = DefaultHasher::new();
    for chain in &fit.samples {
        for d in chain {
            for x in d {
                x.to_bits().hash(&mut h);
            }
        }
    }
    for chain in &fit.transitions {
        for t in chain {
            t.is_warmup.hash(&mut h);
            t.accepted.hash(&mut h);
            t.accept_prob.to_bits().hash(&mut h);
            t.energy_error.to_bits().hash(&mut h);
            t.energy.to_bits().hash(&mut h);
            t.divergent.hash(&mut h);
            t.step_size.to_bits().hash(&mut h);
            t.num_leapfrog_steps.hash(&mut h);
            t.tree_depth.hash(&mut h);
            format!("{:?}", t.termination).hash(&mut h);
        }
    }
    for s in &fit.step_sizes {
        s.to_bits().hash(&mut h);
    }
    for a in &fit.accept_rates {
        a.to_bits().hash(&mut h);
    }
    fit.divergences.hash(&mut h);
    h.finish()
}

/// A correlated 3-dimensional Gaussian as a custom target.
struct Corr;

impl LogDensity for Corr {
    fn dimension(&self) -> usize {
        3
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        let a = q[0];
        let b = q[1] - 0.8 * q[0];
        let c = (q[2] - 1.0) / 3.0;
        g[0] = -a + 0.8 * b / 0.36;
        g[1] = -b / 0.36;
        g[2] = -c / 3.0;
        Ok(-0.5 * (a * a + b * b / 0.36 + c * c))
    }
}

/// A normal regression with three coefficients and a half-normal scale.
fn graph() -> Graph {
    let mut graph = Graph::new();
    let beta = graph.add_vector_params("beta", 3);
    graph.vector_normal_logp(beta, 3, 0.0, 2.0);
    let x: Vec<f64> = (0..60)
        .map(|i| ((i * 7 % 13) as f64 / 6.0 - 1.0) * (1.0 + (i % 3) as f64))
        .collect();
    let y: Vec<f64> = (0..20)
        .map(|i| (i as f64 * 0.3).sin() * 2.0 + 0.5)
        .collect();
    let design = graph.store_matrix(x, 20, 3);
    let mu = graph.mat_vec_mul(design, beta, 3, None);
    let s = rustmc_core::distributions::HalfNormal::prior(&mut graph, "sigma", 2.0);
    let obs = graph.add_obs_data(y);
    graph.normal_obs_logp(mu, s, obs);
    graph
}

#[test]
#[ignore = "prints fingerprints to compare across revisions; see the module doc"]
fn print_fingerprints() {
    let mut out = Vec::new();
    for sampler in [SamplerType::Nuts, SamplerType::Hmc] {
        for metric in [MetricKind::Auto, MetricKind::Diagonal, MetricKind::Dense] {
            for (warmup, step) in [(20usize, 0.0), (60, 0.0), (150, 0.3), (500, 0.0)] {
                let config = SamplerConfig {
                    sampler,
                    metric,
                    num_warmup: warmup,
                    num_draws: 200,
                    step_size: step,
                    num_chains: 3,
                    num_threads: 2,
                    show_progress: false,
                    seed: 7,
                    ..Default::default()
                };
                let a = sample(graph(), config.clone()).unwrap();
                let b = sample_target(&Corr, config, None).unwrap();
                out.push(format!(
                    "{sampler:?} {metric:?} {warmup} {step}: graph {:x} target {:x}",
                    fingerprint(&a),
                    fingerprint(&b)
                ));
            }
        }
    }
    let g = graph();
    let binding = DataBinding::from_graph(&g).unwrap();
    let frozen = (0..2)
        .map(|_| rustmc_core::nuts::FrozenAdaptation::diagonal(&[0.5, 1.0, 2.0, 0.3], 0.2).unwrap())
        .collect();
    let config = SamplerConfig {
        num_warmup: 50,
        num_draws: 100,
        num_chains: 2,
        show_progress: false,
        ..Default::default()
    };
    let e = sample_nuts_experimental(
        Arc::new(g.structure_only()),
        binding.clone(),
        config.clone(),
        None,
        Some(frozen),
    )
    .unwrap();
    let f = sample_nuts_experimental(Arc::new(g.structure_only()), binding, config, None, None)
        .unwrap();
    out.push(format!(
        "experimental frozen {:x} adapted {:x} {:?}",
        fingerprint(&e.result),
        fingerprint(&f.result),
        f.inverse_metrics
    ));
    println!("FINGERPRINTS\n{}", out.join("\n"));
}
