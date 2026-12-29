//! Contracts of the compound sampler in `rustmc_core::kernels`: its NUTS and
//! HMC blocks are the whole-vector kernels, its draws do not depend on the
//! thread count, every kernel recovers simple moments, bad blocks and bad
//! Gibbs draws are refused, target errors end the fit, and telemetry is kept
//! per kernel. The exactness checks are in `kernels_exactness.rs`.

use rand_distr::{Distribution, StandardNormal};
use rustmc_core::hmc::TransitionStats;
use rustmc_core::kernels::{
    CompoundConfig, CompoundResult, CompoundSampler, EllipticalSlice, GaussianPrior, Gibbs, Hmc,
    KernelReport, Nuts, RandomWalk, Slice, SweepOrder,
};
use rustmc_core::sampler::{SampleResult, SamplerConfig, SamplerType};
use rustmc_core::target::{sample_target, LogDensity};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Independent normals with means `m` and standard deviations `s`.
struct Normals {
    means: Vec<f64>,
    sds: Vec<f64>,
}

impl Normals {
    fn new() -> Self {
        Self {
            means: vec![1.0, -2.0, 0.5],
            sds: vec![0.5, 2.0, 1.0],
        }
    }
}

impl LogDensity for Normals {
    fn dimension(&self) -> usize {
        self.means.len()
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        let mut lp = 0.0;
        for i in 0..q.len() {
            let z = (q[i] - self.means[i]) / self.sds[i];
            g[i] = -z / self.sds[i];
            lp -= 0.5 * z * z;
        }
        Ok(lp)
    }
}

fn config(seed: u64, threads: usize) -> CompoundConfig {
    CompoundConfig {
        num_chains: 3,
        num_warmup: 200,
        num_draws: 300,
        seed,
        num_threads: threads,
        ..Default::default()
    }
}

fn stats_bits(t: &TransitionStats) -> Vec<u64> {
    vec![
        t.accept_prob.to_bits(),
        t.energy_error.to_bits(),
        t.energy.to_bits(),
        t.step_size.to_bits(),
        t.num_leapfrog_steps as u64,
        t.tree_depth.unwrap_or(99) as u64,
        u64::from(t.divergent),
        u64::from(t.accepted),
        u64::from(t.is_warmup),
    ]
}

fn assert_same_fit(whole: &SampleResult, compound: &CompoundResult) {
    assert_eq!(whole.samples, compound.samples);
    let kernel = &compound.kernels[0];
    let hamiltonian = kernel.hamiltonian_transitions().unwrap();
    assert_eq!(whole.transitions.len(), hamiltonian.len());
    for (a, b) in whole.transitions.iter().zip(&hamiltonian) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert_eq!(stats_bits(a), stats_bits(b));
            assert_eq!(a.termination, b.termination);
        }
    }
    assert_eq!(whole.step_sizes, kernel.final_step_sizes());
    assert_eq!(whole.divergences, compound.divergences());
    // Converted, a single whole-target block keeps its records and limit.
    let converted = compound.to_sample_result();
    assert_eq!(converted.max_tree_depth, whole.max_tree_depth);
    assert_eq!(converted.transitions.len(), whole.transitions.len());
    for (a, b) in whole.transitions.iter().zip(&converted.transitions) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert_eq!(stats_bits(a), stats_bits(b));
            assert_eq!(a.termination, b.termination);
        }
    }
}

/// The block kernels are the whole-vector kernels: one NUTS (or HMC) block
/// over every coordinate reproduces `sample_target` to the bit, draws,
/// step sizes and every transition record, from random starts and from
/// supplied ones.
#[test]
fn one_hamiltonian_block_over_every_coordinate_reproduces_sample_target() {
    let target = Normals::new();
    for sampler in [SamplerType::Nuts, SamplerType::Hmc] {
        for initial in [None, Some(vec![vec![0.3, 0.1, -0.2]; 3])] {
            let whole = sample_target(
                &target,
                SamplerConfig {
                    sampler,
                    num_chains: 3,
                    num_warmup: 200,
                    num_draws: 300,
                    seed: 11,
                    num_threads: 2,
                    show_progress: false,
                    ..Default::default()
                },
                initial.clone(),
            )
            .unwrap();
            let builder = CompoundSampler::new(&target);
            let builder = match sampler {
                SamplerType::Nuts => builder.block(0..3, Nuts::new()),
                SamplerType::Hmc => builder.block(0..3, Hmc::new()),
            };
            let compound = builder.sample(&config(11, 2), initial).unwrap();
            assert_same_fit(&whole, &compound);
        }
    }
}

#[test]
fn draws_do_not_depend_on_the_thread_count() {
    let target = Normals::new();
    let means = target.means.clone();
    let sds = target.sds.clone();
    for order in [SweepOrder::Fixed, SweepOrder::RandomPermutation] {
        let run = |threads| {
            let (means, sds) = (means.clone(), sds.clone());
            CompoundSampler::new(&target)
                .block([1], Nuts::new())
                .block([0], Slice::new())
                .block(
                    [2],
                    Gibbs::new(move |_, rng, out| {
                        let z: f64 = StandardNormal.sample(rng);
                        out[0] = means[2] + sds[2] * z;
                        Ok(())
                    }),
                )
                .sample(
                    &CompoundConfig {
                        sweep_order: order,
                        ..config(5, threads)
                    },
                    None,
                )
                .unwrap()
        };
        let one = run(1);
        let four = run(4);
        assert_eq!(one.samples, four.samples);
        for (a, b) in one.kernels.iter().zip(&four.kernels) {
            let bits = |k: &KernelReport| -> Vec<u64> {
                k.final_step_sizes().iter().map(|s| s.to_bits()).collect()
            };
            assert_eq!(bits(a), bits(b));
        }
    }
}

/// Every kernel on its own recovers each coordinate's mean and standard
/// deviation; a quick check of each kernel's plumbing (the exactness tests
/// in `tests/kernels_exactness.rs` hold them to MCSE bounds).
#[test]
fn every_kernel_recovers_independent_normals() {
    let target = Normals::new();
    let (means, sds) = (target.means.clone(), target.sds.clone());
    let exact = move |_: &[f64], rng: &mut rand_chacha::ChaCha8Rng, out: &mut [f64]| {
        for i in 0..3 {
            let z: f64 = StandardNormal.sample(rng);
            out[i] = means[i] + sds[i] * z;
        }
        Ok(())
    };
    let (m, s) = (target.means.clone(), target.sds.clone());
    let prior = move |_: &[f64]| GaussianPrior::independent(m.clone(), &s);
    let fits = vec![
        CompoundSampler::new(&target).block(0..3, Nuts::new()),
        // Fifteen steps (the default) resonate on these scales: a fixed
        // path length that returns near its start is HMC's own weakness, the
        // same for a whole-vector fit, so the plumbing check uses five.
        CompoundSampler::new(&target).block(0..3, Hmc::new().num_leapfrog_steps(5)),
        CompoundSampler::new(&target).block(0..3, Slice::new()),
        CompoundSampler::new(&target)
            .block([0], RandomWalk::new())
            .block([1], RandomWalk::new())
            .block([2], RandomWalk::new()),
        CompoundSampler::new(&target).block(0..3, Gibbs::new(exact)),
        CompoundSampler::new(&target).block(0..3, EllipticalSlice::new(prior)),
        // A Gaussian that is not the target's, wider than it: the
        // likelihood term corrects for it, with the block in another order.
        CompoundSampler::new(&target).block(
            [2, 0, 1],
            EllipticalSlice::new(|_| GaussianPrior::independent(vec![0.0; 3], &[3.0; 3])),
        ),
    ];
    for builder in fits {
        let fit = builder
            .sample(
                &CompoundConfig {
                    num_warmup: 500,
                    num_draws: 2000,
                    ..config(3, 0)
                },
                None,
            )
            .unwrap();
        let (mean, sd) = (fit.mean(), fit.std());
        let names: Vec<&str> = fit.kernels.iter().map(|k| k.name.as_str()).collect();
        for i in 0..3 {
            assert!(
                (mean[i] - target.means[i]).abs() < 0.15 * target.sds[i],
                "{names:?}: mean {mean:?}"
            );
            assert!(
                (sd[i] / target.sds[i] - 1.0).abs() < 0.12,
                "{names:?}: sd {sd:?}"
            );
        }
        let report = fit.diagnostics();
        // Loose: fixed-length HMC mixes the narrowest coordinate unevenly
        // across chains (R-hat near 1.03 here, as for a whole-vector fit).
        assert!(
            report.params.iter().all(|p| p.r_hat < 1.05),
            "{names:?}: {}",
            report.to_table()
        );
    }
}

#[test]
fn blocks_must_be_disjoint_cover_every_coordinate_and_exist() {
    let target = Normals::new();
    let run = |builder: CompoundSampler<'_>| builder.sample(&config(1, 1), None).unwrap_err();
    assert!(run(CompoundSampler::new(&target)).contains("at least one block"));
    assert!(run(CompoundSampler::new(&target)
        .block(0..2, Slice::new())
        .block(1..3, Slice::new()))
    .contains("disjoint"));
    assert!(run(CompoundSampler::new(&target).block(0..2, Slice::new())).contains("[2]"));
    assert!(run(CompoundSampler::new(&target).block(0..4, Slice::new())).contains("coordinate 3"));
    assert!(run(CompoundSampler::new(&target)
        .block(0..3, Slice::new())
        .block(Vec::new(), Slice::new()))
    .contains("empty"));
    assert!(
        run(CompoundSampler::new(&target).block(0..3, Nuts::new().target_accept(1.5)))
            .contains("target_accept")
    );
    assert!(
        run(CompoundSampler::new(&target).block(0..3, Slice::new().width(0.0))).contains("width")
    );
    let error = CompoundSampler::new(&target)
        .block(0..3, Slice::new())
        .sample(&config(1, 1), Some(vec![vec![0.0; 3]]))
        .unwrap_err();
    assert!(error.contains("init"), "{error}");
}

/// A Gibbs draw outside the support or non-finite is caught by the Gibbs
/// kernel itself, also when it is the last block and nothing runs after it.
#[test]
fn bad_gibbs_draws_stop_the_fit_with_the_block_named() {
    struct Positive;
    impl LogDensity for Positive {
        fn dimension(&self) -> usize {
            2
        }
        fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
            g[0] = -q[0];
            g[1] = 0.0;
            if q[1] <= 0.0 {
                return Ok(f64::NEG_INFINITY);
            }
            g[1] = -1.0;
            Ok(-0.5 * q[0] * q[0] - q[1])
        }
    }
    let outside = CompoundSampler::new(&Positive)
        .block([0], Nuts::new())
        .block(
            [1],
            Gibbs::new(|_, _, out| {
                out[0] = -1.0;
                Ok(())
            }),
        )
        .sample(&config(1, 1), Some(vec![vec![0.0, 1.0]; 3]))
        .unwrap_err();
    assert!(
        outside.contains("block 1 (gibbs)") && outside.contains("support"),
        "{outside}"
    );
    // One draw, no warmup: the bad value is written in the last block of the
    // last sweep, with no kernel after it.
    let last = CompoundSampler::new(&Positive)
        .block([0], Nuts::new())
        .block(
            [1],
            Gibbs::new(|_, _, out| {
                out[0] = -1.0;
                Ok(())
            }),
        )
        .sample(
            &CompoundConfig {
                num_chains: 1,
                num_warmup: 0,
                num_draws: 1,
                ..config(1, 1)
            },
            Some(vec![vec![0.0, 1.0]]),
        )
        .unwrap_err();
    assert!(
        last.contains("block 1 (gibbs)") && last.contains("support"),
        "{last}"
    );
    let nan = CompoundSampler::new(&Positive)
        .block([0], Slice::new())
        .block(
            [1],
            Gibbs::new(|_, _, out| {
                out[0] = f64::NAN;
                Ok(())
            }),
        )
        .sample(&config(1, 1), Some(vec![vec![0.0, 1.0]; 3]))
        .unwrap_err();
    assert!(
        nan.contains("block 1 (gibbs)") && nan.contains("non-finite"),
        "{nan}"
    );
    // A closure that forgets an output does not keep the old value: the
    // buffer arrives as NaN, so the unwritten element is caught.
    let unwritten = CompoundSampler::new(&Normals::new())
        .block([0], Slice::new())
        .block(
            [1, 2],
            Gibbs::new(|_, rng, out| {
                let z: f64 = StandardNormal.sample(rng);
                out[0] = z;
                Ok(())
            }),
        )
        .sample(&config(1, 1), None)
        .unwrap_err();
    assert!(
        unwritten.contains("block 1 (gibbs)") && unwritten.contains("unwritten"),
        "{unwritten}"
    );
}

#[test]
fn target_errors_end_the_fit_and_are_reported() {
    struct FailsLater {
        calls: AtomicUsize,
    }
    impl LogDensity for FailsLater {
        fn dimension(&self) -> usize {
            2
        }
        fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
            if self.calls.fetch_add(1, Ordering::Relaxed) > 300 {
                return Err("backend unavailable".into());
            }
            g[0] = -q[0];
            g[1] = -q[1];
            Ok(-0.5 * (q[0] * q[0] + q[1] * q[1]))
        }
    }
    // One block over the whole target, so the error can only have come
    // through the kernel under test.
    for kernel in 0..6 {
        let target = FailsLater {
            calls: AtomicUsize::new(0),
        };
        let builder = CompoundSampler::new(&target);
        let (builder, name) = match kernel {
            0 => (builder.block([0, 1], Nuts::new()), "nuts"),
            1 => (builder.block([0, 1], Hmc::new()), "hmc"),
            2 => (builder.block([0, 1], RandomWalk::new()), "random_walk"),
            3 => (builder.block([0, 1], Slice::new()), "slice"),
            4 => (
                builder.block(
                    [0, 1],
                    EllipticalSlice::new(|_| {
                        GaussianPrior::independent(vec![0.0, 0.0], &[1.0, 1.0])
                    }),
                ),
                "elliptical_slice",
            ),
            _ => (
                builder.block(
                    [0, 1],
                    Gibbs::new(|_, rng, out| {
                        for v in out.iter_mut() {
                            let z: f64 = StandardNormal.sample(rng);
                            *v = z;
                        }
                        Ok(())
                    }),
                ),
                "gibbs",
            ),
        };
        let error = builder
            .sample(
                &CompoundConfig {
                    num_chains: 1,
                    ..config(1, 1)
                },
                None,
            )
            .unwrap_err();
        assert!(
            error.starts_with(&format!("chain 0: block 0 ({name})"))
                && error.contains("backend unavailable"),
            "{error}"
        );
    }
}

/// Telemetry is kept per kernel and attributed: a NUTS block reports tree
/// depths and its own step size, other blocks report theirs.
#[test]
fn per_kernel_telemetry_is_attributed() {
    let target = Normals::new();
    let fit = CompoundSampler::new(&target)
        .block([2, 0], Nuts::new().max_tree_depth(6))
        .block([1], RandomWalk::new())
        .sample(&config(9, 0), None)
        .unwrap();
    let (nuts, walk) = (&fit.kernels[0], &fit.kernels[1]);
    assert_eq!(nuts.block, [2, 0]);
    assert_eq!(nuts.param_names, ["parameter[2]", "parameter[0]"]);
    assert_eq!(nuts.max_tree_depth, Some(6));
    let diagnostics = nuts.transition_diagnostics().unwrap();
    assert_eq!(diagnostics.total_draw_transitions, 3 * 300);
    assert_eq!(diagnostics.total_warmup_transitions, 3 * 200);
    assert_eq!(diagnostics.max_tree_depth_limit, Some(6));
    assert!(
        nuts.transitions
            .iter()
            .flatten()
            .all(|t| t.num_evaluations > 0
                && t.hamiltonian.as_ref().unwrap().tree_depth.unwrap() <= 6)
    );
    assert!(walk.transition_diagnostics().is_none());
    assert!(walk
        .final_step_sizes()
        .iter()
        .all(|s| s.is_finite() && *s > 0.0));
    let rates = walk.accept_rates();
    assert!(rates.iter().all(|r| (0.25..0.65).contains(r)), "{rates:?}");
    // Each transition of a single-coordinate random walk evaluates twice:
    // the current point and the proposal.
    assert!(walk
        .transitions
        .iter()
        .flatten()
        .all(|t| t.num_evaluations == 2));
    let converted = fit.to_sample_result();
    assert_eq!(converted.diagnostics().params.len(), 3);
    assert_eq!(converted.mean(), fit.mean());
    assert_eq!(fit.diagnostics().accept_rates, fit.accept_rates());
}

/// Two blocks can diverge in one sweep. Per draw, that is one divergence.
#[test]
fn a_sweep_in_which_two_blocks_diverge_is_one_divergent_draw() {
    /// A standard normal cut off at 0.3 in both coordinates.
    struct Cut;
    impl LogDensity for Cut {
        fn dimension(&self) -> usize {
            2
        }
        fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
            (g[0], g[1]) = (-q[0], -q[1]);
            if q.iter().any(|x| x.abs() > 0.3) {
                return Ok(f64::NEG_INFINITY);
            }
            Ok(-0.5 * (q[0] * q[0] + q[1] * q[1]))
        }
    }
    let fit = CompoundSampler::new(&Cut)
        .block([0], Nuts::new().step_size(2.0).target_accept(0.6))
        .block([1], Nuts::new().step_size(2.0).target_accept(0.6))
        .sample(&config(5, 1), Some(vec![vec![0.0, 0.0]; 3]))
        .unwrap();
    let diverged = |chain: usize| {
        let blocks = (
            &fit.kernels[0].transitions[chain],
            &fit.kernels[1].transitions[chain],
        );
        let sweeps = blocks.0.iter().zip(blocks.1).filter(|(a, _)| !a.is_warmup);
        let either = sweeps.clone().filter(|(a, b)| a.divergent || b.divergent);
        let both = sweeps.filter(|(a, b)| a.divergent && b.divergent);
        (either.count(), both.count())
    };
    let sweeps: Vec<usize> = (0..3).map(|chain| diverged(chain).0).collect();
    let both: usize = (0..3).map(|chain| diverged(chain).1).sum();
    assert!(both > 0);
    let total: usize = sweeps.iter().sum();
    assert_eq!(fit.total_divergences(), total + both);

    let converted = fit.to_sample_result();
    assert_eq!(converted.divergences, sweeps);
    assert_eq!(converted.transition_diagnostics().total_divergences, total);
    let line = format!("WARNING: {total} of 900 draw transitions diverged");
    for table in [fit.diagnostics().to_table(), converted.summary()] {
        assert!(table.contains(&line), "{table}");
    }
}

/// The compound result's warnings carry each Hamiltonian block's checks,
/// divergences included, and report E-BFMI as unavailable for a block that
/// shares the target, since the other blocks move its energy.
#[test]
fn warnings_report_block_divergences_and_shared_e_bfmi() {
    use rustmc_core::diagnostics::{WarningCode, WarningStatus};
    /// A standard normal cut off at |x0| = 0.3, so NUTS trajectories in x0
    /// run off the support and diverge.
    struct Cut;
    impl LogDensity for Cut {
        fn dimension(&self) -> usize {
            2
        }
        fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
            g[0] = -q[0];
            g[1] = -q[1];
            if q[0].abs() > 0.3 {
                return Ok(f64::NEG_INFINITY);
            }
            Ok(-0.5 * (q[0] * q[0] + q[1] * q[1]))
        }
    }
    let fit = CompoundSampler::new(&Cut)
        .block([0], Nuts::new().step_size(2.0).target_accept(0.6))
        .block([1], Slice::new())
        .sample(&config(5, 1), Some(vec![vec![0.0, 0.0]; 3]))
        .unwrap();
    assert!(fit.total_divergences() > 0);
    let warnings = fit.warnings();
    assert!(
        warnings.iter().any(|w| w.code == WarningCode::Divergences
            && w.status == WarningStatus::Fail
            && w.message.starts_with("block 0 (nuts): ")),
        "{warnings:#?}"
    );
    assert!(
        warnings.iter().any(|w| w.code == WarningCode::EBfmi
            && w.status == WarningStatus::Unavailable
            && w.message.contains("shares the target")),
        "{warnings:#?}"
    );
    let nuts = &fit.kernels[0];
    assert!(nuts.shares_target());
    let report = nuts.transition_diagnostics().unwrap();
    assert!(report.chains.iter().all(|c| c.e_bfmi.is_nan()));
    assert_eq!(report.total_divergences, fit.total_divergences());

    // Converted to a SampleResult, the fit still warns about them: one
    // record per sweep, divergent when the NUTS block diverged, and the
    // NUTS block's tree depths against its limit.
    let converted = fit.to_sample_result();
    let summary = converted.transition_diagnostics();
    assert_eq!(summary.total_divergences, fit.total_divergences());
    assert_eq!(summary.total_draw_transitions, 3 * 300);
    assert_eq!(summary.total_warmup_transitions, 3 * 200);
    assert_eq!(converted.max_tree_depth, nuts.max_tree_depth);
    assert!(summary.total_tree_depth_saturation.is_some());
    assert!(summary.chains.iter().all(|c| c.e_bfmi.is_nan()));
    let converted_warnings = converted.warnings();
    assert!(
        converted_warnings
            .iter()
            .any(|w| w.code == WarningCode::Divergences && w.status == WarningStatus::Fail),
        "{converted_warnings:#?}"
    );
    // A fit with no Hamiltonian block converts with no transitions.
    let gradient_free = CompoundSampler::new(&Normals::new())
        .block(0..2, Slice::new())
        .block([2], RandomWalk::new())
        .sample(&config(5, 1), None)
        .unwrap()
        .to_sample_result();
    assert!(gradient_free.transitions.iter().all(Vec::is_empty));

    // Fits with one chain say so, with and without a Hamiltonian block.
    let target = Normals::new();
    let one_chain = CompoundConfig {
        num_chains: 1,
        ..config(5, 1)
    };
    for fit in [
        CompoundSampler::new(&target)
            .block(0..3, Slice::new())
            .sample(&one_chain, None),
        CompoundSampler::new(&target)
            .block(0..2, Slice::new())
            .block([2], Nuts::new())
            .sample(&one_chain, None),
    ] {
        let warnings = fit.unwrap().warnings();
        let records: Vec<_> = warnings
            .iter()
            .filter(|w| w.code == WarningCode::SingleChain)
            .collect();
        assert_eq!(records.len(), 1, "{warnings:#?}");
        assert_eq!(records[0].status, WarningStatus::Unavailable);
    }

    // A single block over the whole target keeps its E-BFMI.
    let whole = CompoundSampler::new(&Normals::new())
        .block(0..3, Nuts::new())
        .sample(&config(5, 1), None)
        .unwrap();
    assert!(!whole.kernels[0].shares_target());
    let report = whole.kernels[0].transition_diagnostics().unwrap();
    assert!(report.chains.iter().all(|c| c.e_bfmi.is_finite()));
}
