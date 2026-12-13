//! Exactness of compound samplers: fits that mix NUTS, slice, random-walk,
//! elliptical slice and exact Gibbs kernels, held to the exactness gate's
//! moment checks (4 MCSE, bulk ESS at least 400, no divergences) against
//! posteriors known in closed form or by one-dimensional quadrature.
//!
//! - A normal model with unknown mean and variance under the conjugate
//!   normal-inverse-gamma prior, whose marginal posteriors are a Student-t
//!   and an inverse gamma, sampled several ways.
//! - A two-level Gaussian hierarchy (eight-schools form, with a known
//!   measurement error per group) with exact Gibbs or elliptical slice
//!   updates of the group effects and NUTS or slice on the
//!   hyperparameters, against moments from quadrature over the log scale.
//! - The existing gate itself ([`exactness_support::check`], squared norm
//!   included) on a 50-dimensional correlated Gaussian split between a NUTS
//!   block and an exact Gibbs block.
//! - Power: Gibbs conditionals with the two mistakes users make (leaving
//!   out the log transform's Jacobian, and leaving out a prior term) fail
//!   the gate on every seed.
//! - Determinism: the same draws with 1 and 4 threads.
//!
//! The fits use the shipped defaults: 4 chains, 500 warmup sweeps and 1000
//! draws.

#[path = "exactness_support/mod.rs"]
mod exactness_support;

use exactness_support::{
    check, check_moments, ExactMoments, GaussianTarget, Outcome, MAX_MCSE, MIN_ESS_BULK,
};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Gamma, StandardNormal};
use rustmc_core::kernels::{
    CompoundConfig, CompoundResult, CompoundSampler, EllipticalSlice, GaussianPrior, Gibbs, Hmc,
    Kernel, Nuts, RandomWalk, Slice, SweepOrder,
};
use rustmc_core::target::LogDensity;
use std::sync::Arc;

fn config(seed: u64) -> CompoundConfig {
    CompoundConfig {
        seed,
        num_threads: 1,
        ..Default::default()
    }
}

/// Digamma by recurrence to x >= 20 and the asymptotic series, whose first
/// omitted term is below 1e-16 there.
fn digamma(mut x: f64) -> f64 {
    let mut shift = 0.0;
    while x < 20.0 {
        shift -= 1.0 / x;
        x += 1.0;
    }
    let x2 = 1.0 / (x * x);
    shift + x.ln()
        - 0.5 / x
        - x2 * (1.0 / 12.0
            - x2 * (1.0 / 120.0 - x2 * (1.0 / 252.0 - x2 * (1.0 / 240.0 - x2 / 132.0))))
}

/// Trigamma by recurrence to x >= 20 and the asymptotic series, whose first
/// omitted term is below 1e-14 there.
fn trigamma(mut x: f64) -> f64 {
    let mut shift = 0.0;
    while x < 20.0 {
        shift += 1.0 / (x * x);
        x += 1.0;
    }
    let x2 = 1.0 / (x * x);
    shift
        + 1.0 / x
        + x2 / 2.0
        + x2 / x
            * (1.0 / 6.0
                - x2 * (1.0 / 30.0 - x2 * (1.0 / 42.0 - x2 * (1.0 / 30.0 - x2 * 5.0 / 66.0))))
}

#[test]
fn polygamma_helpers_match_known_values() {
    let euler = 0.577_215_664_901_532_9;
    assert!((digamma(1.0) + euler).abs() < 1e-13);
    assert!((digamma(0.5) + euler + 2.0 * 2f64.ln()).abs() < 1e-13);
    let pi2 = std::f64::consts::PI.powi(2);
    assert!((trigamma(1.0) - pi2 / 6.0).abs() < 1e-13);
    assert!((trigamma(0.5) - pi2 / 2.0).abs() < 1e-13);
}

// ---------------------------------------------------------------------------
// Normal model, unknown mean and variance, normal-inverse-gamma prior.
// ---------------------------------------------------------------------------

/// `sigma^2 ~ InvGamma(a0, b0)`, `mu | sigma^2 ~ Normal(m0, sigma^2 / k0)`,
/// `y_i ~ Normal(mu, sigma^2)`, sampled as `(mu, eta = log sigma^2)`.
///
/// On that scale, with the log transform's Jacobian `sigma^2`, the log
/// density is `-A eta - B(mu) exp(-eta)` up to a constant, where
/// `A = a0 + (n + 1) / 2` and
/// `B(mu) = b0 + k0 (mu - m0)^2 / 2 + sum (y_i - mu)^2 / 2`.
#[derive(Clone)]
struct NormalInverseGamma {
    y: Vec<f64>,
    m0: f64,
    k0: f64,
    a0: f64,
    b0: f64,
}

impl NormalInverseGamma {
    fn new() -> Self {
        let mut rng = <ChaCha8Rng as rand::SeedableRng>::seed_from_u64(20_261_207);
        let y = (0..30)
            .map(|_| {
                let z: f64 = StandardNormal.sample(&mut rng);
                2.5 + 1.7 * z
            })
            .collect();
        Self {
            y,
            m0: 1.0,
            k0: 0.5,
            a0: 3.0,
            b0: 2.0,
        }
    }

    fn n(&self) -> f64 {
        self.y.len() as f64
    }

    fn shape(&self) -> f64 {
        self.a0 + (self.n() + 1.0) / 2.0
    }

    fn scale(&self, mu: f64) -> f64 {
        self.b0
            + 0.5 * self.k0 * (mu - self.m0).powi(2)
            + 0.5 * self.y.iter().map(|y| (y - mu).powi(2)).sum::<f64>()
    }

    /// Exact marginal posterior moments of `mu`, `eta = log sigma^2` and
    /// `sigma^2`: a Student-t, the log of an inverse gamma, an inverse gamma.
    fn exact(&self) -> ExactMoments {
        let n = self.n();
        let ybar = self.y.iter().sum::<f64>() / n;
        let kn = self.k0 + n;
        let mn = (self.k0 * self.m0 + n * ybar) / kn;
        let an = self.a0 + n / 2.0;
        let bn = self.b0
            + 0.5 * self.y.iter().map(|y| (y - ybar).powi(2)).sum::<f64>()
            + self.k0 * n * (ybar - self.m0).powi(2) / (2.0 * kn);
        ExactMoments {
            names: vec!["mu".into(), "log_sigma2".into(), "sigma2".into()],
            means: vec![mn, bn.ln() - digamma(an), bn / (an - 1.0)],
            variances: vec![
                bn / (kn * (an - 1.0)),
                trigamma(an),
                bn * bn / ((an - 1.0).powi(2) * (an - 2.0)),
            ],
        }
    }

    /// `(mu, eta, sigma^2)` for every draw.
    fn quantities(fit: &CompoundResult) -> Vec<Vec<Vec<f64>>> {
        fit.samples
            .iter()
            .map(|chain| chain.iter().map(|q| vec![q[0], q[1], q[1].exp()]).collect())
            .collect()
    }

    /// The exact conditional of `eta` given `mu`: `sigma^2 | mu, y` is
    /// `InvGamma(A, B(mu))`, and the log of a draw of `sigma^2` is a draw of
    /// `eta` from its conditional, the Jacobian included.
    fn log_variance_gibbs(&self) -> Gibbs {
        self.log_variance_gibbs_with(0.0, true)
    }

    /// The conditional above with `extra_shape` added to the shape and,
    /// unless `prior_term`, the prior's `k0 (mu - m0)^2 / 2` and the half
    /// unit of shape it brings left out: the faults the power test injects.
    fn log_variance_gibbs_with(&self, extra_shape: f64, prior_term: bool) -> Gibbs {
        let model = self.clone();
        Gibbs::new(move |state, rng, out| {
            let mu = state[0];
            let (mut shape, mut scale) = (model.shape(), model.scale(mu));
            if !prior_term {
                shape -= 0.5;
                scale -= 0.5 * model.k0 * (mu - model.m0).powi(2);
            }
            shape += extra_shape;
            let precision = Gamma::new(shape, 1.0 / scale)
                .map_err(|e| e.to_string())?
                .sample(rng);
            out[0] = -precision.ln();
            Ok(())
        })
    }

    /// The exact conditional of `mu` given `sigma^2`:
    /// `Normal((k0 m0 + n ybar) / kn, sigma^2 / kn)`.
    fn mean_gibbs(&self) -> Gibbs {
        let model = self.clone();
        Gibbs::new(move |state, rng, out| {
            let variance = state[1].exp();
            let kn = model.k0 + model.n();
            let mean = (model.k0 * model.m0 + model.y.iter().sum::<f64>()) / kn;
            let z: f64 = StandardNormal.sample(rng);
            out[0] = mean + (variance / kn).sqrt() * z;
            Ok(())
        })
    }

    /// The prior of `mu` given `eta`, `Normal(m0, sigma^2 / k0)`, for an
    /// elliptical slice update of `mu`.
    fn mean_prior(&self) -> EllipticalSlice {
        let (m0, k0) = (self.m0, self.k0);
        EllipticalSlice::new(move |state| {
            GaussianPrior::independent(vec![m0], &[(state[1].exp() / k0).sqrt()])
        })
    }
}

impl LogDensity for NormalInverseGamma {
    fn dimension(&self) -> usize {
        2
    }
    fn parameter_names(&self) -> Vec<String> {
        vec!["mu".into(), "log_sigma2".into()]
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        let (mu, eta) = (q[0], q[1]);
        let precision = (-eta).exp();
        let scale = self.scale(mu);
        let d_scale = self.k0 * (mu - self.m0) - self.y.iter().map(|y| y - mu).sum::<f64>();
        g[0] = -d_scale * precision;
        g[1] = -self.shape() + scale * precision;
        Ok(-self.shape() * eta - scale * precision)
    }
}

fn nig_outcome(label: &str, model: &NormalInverseGamma, fit: &CompoundResult) -> Outcome {
    let outcome = check_moments(
        label,
        &NormalInverseGamma::quantities(fit),
        &model.exact(),
        fit.total_divergences(),
    );
    println!("{}", outcome.summary());
    outcome
}

/// Seeds of the normal-inverse-gamma fits; the power test uses the same.
const NIG_SEEDS: [u64; 3] = [3101, 3102, 3103];

fn nig_fit(
    model: &NormalInverseGamma,
    mean: impl Kernel + Clone + Sync + 'static,
    variance: impl Kernel + Clone + Sync + 'static,
    config: &CompoundConfig,
) -> CompoundResult {
    CompoundSampler::new(model)
        .block([0], mean)
        .block([1], variance)
        .sample(config, None)
        .expect("sampling failed")
}

/// The kernel mixes the normal-inverse-gamma model is sampled with, each
/// with its sweep order.
fn nig_mixes(model: &NormalInverseGamma) -> Vec<(&'static str, CompoundSampler<'_>, SweepOrder)> {
    use SweepOrder::{Fixed, RandomPermutation};
    let new = || CompoundSampler::new(model);
    vec![
        // (a) NUTS on both coordinates, as one block.
        ("NUTS on both", new().block([0, 1], Nuts::new()), Fixed),
        // (b) NUTS on the mean, exact Gibbs on the log variance.
        (
            "NUTS on mu, Gibbs on log sigma^2",
            new()
                .block([0], Nuts::new())
                .block([1], model.log_variance_gibbs()),
            Fixed,
        ),
        // (c) Slice on both, as one block.
        ("slice on both", new().block([0, 1], Slice::new()), Fixed),
        // Two exact Gibbs blocks, in a random order each sweep.
        (
            "Gibbs on both, random order",
            new()
                .block([0], model.mean_gibbs())
                .block([1], model.log_variance_gibbs()),
            RandomPermutation,
        ),
        // An elliptical slice update whose Gaussian prior depends on the
        // other block, with an exact Gibbs update of that block.
        (
            "elliptical slice on mu, Gibbs on log sigma^2",
            new()
                .block([0], model.mean_prior())
                .block([1], model.log_variance_gibbs()),
            Fixed,
        ),
        (
            "random walk on mu, slice on log sigma^2",
            new().block([0], RandomWalk::new()).block([1], Slice::new()),
            Fixed,
        ),
        // A fixed path length near a whole period of the adapted, nearly
        // Gaussian geometry makes HMC nearly return to its start (7 steps
        // gave a bulk ESS of 32 here, as a whole-vector HMC fit would): a
        // weakness of fixed-length HMC, so this check uses a short path.
        (
            "HMC on both",
            new().block([0, 1], Hmc::new().num_leapfrog_steps(3)),
            Fixed,
        ),
    ]
}

fn nig_mix_outcome(
    model: &NormalInverseGamma,
    label: &str,
    sampler: &CompoundSampler<'_>,
    sweep_order: SweepOrder,
    seed: u64,
) -> Outcome {
    let fit = sampler
        .sample(
            &CompoundConfig {
                sweep_order,
                ..config(seed)
            },
            None,
        )
        .expect("sampling failed");
    check_moments(
        &format!("{label}, seed {seed}"),
        &NormalInverseGamma::quantities(&fit),
        &model.exact(),
        fit.total_divergences(),
    )
}

#[test]
fn normal_inverse_gamma_moments_are_exact_for_every_kernel_mix() {
    let model = NormalInverseGamma::new();
    let mut outcomes = Vec::new();
    for seed in NIG_SEEDS {
        for (label, sampler, order) in nig_mixes(&model) {
            let outcome = nig_mix_outcome(&model, label, &sampler, order, seed);
            println!("{}", outcome.summary());
            outcomes.push(outcome);
        }
    }
    for outcome in &outcomes {
        outcome.assert_passed();
    }
}

/// Whether some finite standardized error reached 4 MCSE, as the NUTS power
/// tests count a detection: a moment check, not the ESS floor.
fn failed_a_moment_check(outcome: &Outcome) -> bool {
    let detected = |z: &f64| z.is_finite() && z.abs() >= MAX_MCSE;
    outcome.mean_z.iter().any(detected) || outcome.variance_z.iter().any(detected)
}

/// Draws per chain for the power checks. At the default 1000, leaving out
/// the prior term was caught on 167 of 200 seeds (largest error per fit:
/// median 5.1, smallest 2.9 MCSE), too few to require it on every seed; at
/// 4000 the errors double. See [`wrong_conditional_detection_rate_over_seeds`].
const POWER_DRAWS: usize = 4000;

fn power_config(seed: u64) -> CompoundConfig {
    CompoundConfig {
        num_draws: POWER_DRAWS,
        ..config(seed)
    }
}

/// A Gibbs conditional with a mistake samples the wrong posterior without
/// any sign in R-hat or ESS; the moment gate must catch it on every seed.
/// The correct conditional passes the same gate on these seeds (the test
/// above, at 1000 draws) and on 200 others at both lengths (the study
/// below).
#[test]
fn a_wrong_gibbs_conditional_fails_the_gate() {
    let model = NormalInverseGamma::new();
    let faults = [
        // Drawing log sigma^2 from the inverse-gamma density read as a
        // density of the log, without the Jacobian: the log of an
        // InvGamma(A + 1, B) draw.
        (
            "Jacobian left out",
            model.log_variance_gibbs_with(1.0, true),
        ),
        // The conditional of a model without the prior on mu.
        (
            "prior term left out",
            model.log_variance_gibbs_with(0.0, false),
        ),
    ];
    for (name, gibbs) in faults {
        for seed in NIG_SEEDS {
            let fit = nig_fit(&model, Nuts::new(), gibbs.clone(), &power_config(seed));
            let outcome = nig_outcome(&format!("{name}, seed {seed}"), &model, &fit);
            assert!(
                failed_a_moment_check(&outcome),
                "the gate missed a Gibbs conditional with the {name}: {}",
                outcome.summary()
            );
            // Nothing in the usual diagnostics shows it: the chains agree
            // and mix.
            assert!(outcome.max_r_hat < 1.01, "{}", outcome.summary());
            assert!(
                outcome.ess_bulk.iter().all(|&e| e >= MIN_ESS_BULK),
                "{}",
                outcome.summary()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Two-level Gaussian hierarchy.
// ---------------------------------------------------------------------------

/// `mu ~ Normal(0, 10^2)`, `tau ~ HalfNormal(10)`,
/// `theta_j ~ Normal(mu, tau^2)`, `y_j ~ Normal(theta_j, s_j^2)` with known
/// `s_j`, sampled as `(mu, omega = log tau, theta_1..theta_J)`.
#[derive(Clone)]
struct Hierarchy {
    y: Vec<f64>,
    s: Vec<f64>,
}

const MU_SD: f64 = 10.0;
const TAU_SCALE: f64 = 10.0;

impl Hierarchy {
    fn new() -> Self {
        Self {
            y: vec![12.1, -3.5, 7.8, 0.4, 15.2, -6.1, 4.3, 9.7],
            s: vec![1.5, 1.2, 2.0, 1.0, 1.8, 1.4, 1.1, 1.6],
        }
    }

    fn groups(&self) -> usize {
        self.y.len()
    }

    /// Exact marginal posterior moments of `mu`, `omega` and every
    /// `theta_j`. Given `tau`, `mu` and the `theta_j` integrate out in
    /// closed form (`y_j ~ Normal(mu, s_j^2 + tau^2)` marginally), so the
    /// posterior of `omega` is known up to a constant on a line; its moments,
    /// and those of `mu` and `theta_j` by the laws of total expectation and
    /// variance, come from the trapezoid rule on a fine grid.
    fn exact(&self) -> ExactMoments {
        let j = self.groups();
        let (low, high, points) = (-12.0, 6.0, 200_001);
        let step = (high - low) / (points - 1) as f64;
        let mut log_weights = Vec::with_capacity(points);
        let mut conditional = Vec::with_capacity(points);
        for k in 0..points {
            let omega = low + step * k as f64;
            let tau2 = (2.0 * omega).exp();
            let v: Vec<f64> = self.s.iter().map(|s| s * s + tau2).collect();
            let precision = 1.0 / (MU_SD * MU_SD) + v.iter().map(|v| 1.0 / v).sum::<f64>();
            let mu_hat = self.y.iter().zip(&v).map(|(y, v)| y / v).sum::<f64>() / precision;
            let log_marginal = -0.5 * v.iter().map(|v| v.ln()).sum::<f64>()
                - 0.5 * precision.ln()
                - 0.5
                    * (self.y.iter().zip(&v).map(|(y, v)| y * y / v).sum::<f64>()
                        - precision * mu_hat * mu_hat);
            // Half-normal prior on tau, with the Jacobian of tau = exp(omega).
            let log_prior = -0.5 * tau2 / (TAU_SCALE * TAU_SCALE) + omega;
            log_weights.push(log_marginal + log_prior);
            // (mean, variance) given omega of omega itself, mu and theta_j.
            let mut moments = vec![(omega, 0.0), (mu_hat, 1.0 / precision)];
            for g in 0..j {
                let w = tau2 / (self.s[g] * self.s[g] + tau2);
                let within = 1.0 / (1.0 / (self.s[g] * self.s[g]) + 1.0 / tau2);
                moments.push((
                    w * self.y[g] + (1.0 - w) * mu_hat,
                    within + (1.0 - w).powi(2) / precision,
                ));
            }
            conditional.push(moments);
        }
        let max = log_weights
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        // Negligible mass at the ends of the grid, or it is too short.
        assert!(log_weights[0] - max < -40.0 && log_weights[points - 1] - max < -40.0);
        let weights: Vec<f64> = log_weights
            .iter()
            .enumerate()
            .map(|(k, lw)| {
                let trapezoid = if k == 0 || k == points - 1 { 0.5 } else { 1.0 };
                trapezoid * (lw - max).exp()
            })
            .collect();
        let total: f64 = weights.iter().sum();
        let quantities = j + 2;
        let mut means = vec![0.0; quantities];
        let mut second = vec![0.0; quantities];
        for (w, moments) in weights.iter().zip(&conditional) {
            for (i, &(m, v)) in moments.iter().enumerate() {
                means[i] += w * m / total;
                second[i] += w * (v + m * m) / total;
            }
        }
        // Stored order: mu, omega, theta.
        means.swap(0, 1);
        second.swap(0, 1);
        let variances = means.iter().zip(&second).map(|(m, s)| s - m * m).collect();
        let mut names = vec!["mu".to_string(), "log_tau".to_string()];
        names.extend((0..j).map(|g| format!("theta[{g}]")));
        ExactMoments {
            names,
            means,
            variances,
        }
    }

    /// The exact conditional of every `theta_j` given `mu` and `tau`:
    /// independent normals with precision `1/s_j^2 + 1/tau^2`.
    fn effects_gibbs(&self) -> Gibbs {
        let model = self.clone();
        Gibbs::new(move |state, rng, out| {
            let (mu, tau2) = (state[0], (2.0 * state[1]).exp());
            for g in 0..model.groups() {
                let precision = 1.0 / model.s[g].powi(2) + 1.0 / tau2;
                let mean = (model.y[g] / model.s[g].powi(2) + mu / tau2) / precision;
                let z: f64 = StandardNormal.sample(rng);
                out[g] = mean + z / precision.sqrt();
            }
            Ok(())
        })
    }

    /// The group effects' prior given `mu` and `tau`, for elliptical slice.
    fn effects_prior(&self) -> EllipticalSlice {
        let j = self.groups();
        EllipticalSlice::new(move |state| {
            GaussianPrior::independent(vec![state[0]; j], &vec![state[1].exp(); j])
        })
    }
}

impl LogDensity for Hierarchy {
    fn dimension(&self) -> usize {
        2 + self.groups()
    }
    fn parameter_names(&self) -> Vec<String> {
        let mut names = vec!["mu".to_string(), "log_tau".to_string()];
        names.extend((0..self.groups()).map(|g| format!("theta[{g}]")));
        names
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        let (mu, omega) = (q[0], q[1]);
        let tau2 = (2.0 * omega).exp();
        let j = self.groups() as f64;
        let mut lp = -0.5 * mu * mu / (MU_SD * MU_SD) - 0.5 * tau2 / (TAU_SCALE * TAU_SCALE)
            + omega
            - j * omega;
        g[0] = -mu / (MU_SD * MU_SD);
        g[1] = -tau2 / (TAU_SCALE * TAU_SCALE) + 1.0 - j;
        for k in 0..self.groups() {
            let theta = q[2 + k];
            let d = theta - mu;
            let r = self.y[k] - theta;
            lp += -0.5 * d * d / tau2 - 0.5 * r * r / self.s[k].powi(2);
            g[0] += d / tau2;
            g[1] += d * d / tau2;
            g[2 + k] = -d / tau2 + r / self.s[k].powi(2);
        }
        Ok(lp)
    }
}

/// Seeds of the hierarchy fits.
const HIERARCHY_SEEDS: [u64; 2] = [4101, 4102];

/// The kernel mixes the hierarchy is sampled with, each with its draws per
/// chain.
fn hierarchy_mixes(model: &Hierarchy) -> Vec<(&'static str, CompoundSampler<'_>, usize)> {
    let effects: Vec<usize> = (2..2 + model.groups()).collect();
    vec![
        (
            "Gibbs on theta, NUTS on (mu, log tau)",
            CompoundSampler::new(model)
                .block(effects.clone(), model.effects_gibbs())
                .block([0, 1], Nuts::new()),
            1000,
        ),
        (
            "Gibbs on theta, slice on (mu, log tau)",
            CompoundSampler::new(model)
                .block(effects.clone(), model.effects_gibbs())
                .block([0, 1], Slice::new()),
            1000,
        ),
        // Elliptical slice is efficient when the prior dominates; here each
        // effect's measurement is several times sharper than the spread tau,
        // so the update makes small moves and needs five times the draws
        // for the ESS floor (bulk ESS about 115 to 135 from 1000 draws per
        // chain at these seeds). Over that many transitions the default
        // target acceptance left one or two divergences in about one fit in
        // ten, where the conditional of log tau given slowly moving effects
        // is sharply curved; a higher target, as for any fit that diverges,
        // removes them.
        (
            "elliptical slice on theta, NUTS on (mu, log tau)",
            CompoundSampler::new(model)
                .block(effects, model.effects_prior())
                .block([0, 1], Nuts::new().target_accept(0.95)),
            5000,
        ),
    ]
}

fn hierarchy_outcome(
    exact: &ExactMoments,
    label: &str,
    sampler: &CompoundSampler<'_>,
    num_draws: usize,
    seed: u64,
) -> Outcome {
    let config = CompoundConfig {
        num_draws,
        ..config(seed)
    };
    let fit = sampler.sample(&config, None).expect("sampling failed");
    check_moments(
        &format!("{label}, seed {seed}"),
        &fit.samples,
        exact,
        fit.total_divergences(),
    )
}

#[test]
fn hierarchy_moments_are_exact_with_exact_group_updates() {
    let model = Hierarchy::new();
    let exact = model.exact();
    let mut outcomes = Vec::new();
    for seed in HIERARCHY_SEEDS {
        for (label, sampler, num_draws) in hierarchy_mixes(&model) {
            let outcome = hierarchy_outcome(&exact, label, &sampler, num_draws, seed);
            println!("{}", outcome.summary());
            outcomes.push(outcome);
        }
    }
    for outcome in &outcomes {
        outcome.assert_passed();
    }
}

/// The NUTS whole-vector fit of the same hierarchy agrees with the
/// quadrature too, so the reference and the compound fits are checked
/// against something independent of the kernels module. The centred
/// parameterization's funnel costs NUTS some divergences at small `tau`
/// only when `tau` is poorly identified; these data identify it.
#[test]
fn hierarchy_reference_agrees_with_a_whole_vector_nuts_fit() {
    let model = Hierarchy::new();
    let fit =
        rustmc_core::target::sample_target(&model, exactness_support::default_config(4201), None)
            .unwrap();
    let outcome = check_moments(
        "whole-vector NUTS",
        &fit.samples,
        &model.exact(),
        fit.total_divergences(),
    );
    println!("{}", outcome.summary());
    outcome.assert_passed();
}

// ---------------------------------------------------------------------------
// The existing gate on a correlated Gaussian.
// ---------------------------------------------------------------------------

/// Lower Cholesky factor of a symmetric positive definite `n x n` matrix.
fn cholesky(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = if i == j {
                sum.sqrt()
            } else {
                sum / l[j * n + j]
            };
        }
    }
    l
}

/// An exact Gibbs update of `block` for the Gaussian `A x - c ~ N(0, I)`.
/// The precision is `P = A'A`; given the rest, the block is normal with
/// precision `P_bb` and mean `m_b - P_bb^-1 P_br (x_r - m_r)`. With
/// `P_bb = L L'`, a draw is that mean plus `L'^-1 z`.
fn gaussian_block_gibbs(target: &GaussianTarget, block: Vec<usize>) -> Gibbs {
    let d = target.dimension();
    let mut precision = vec![0.0; d * d];
    for row in target.a.chunks(d) {
        for i in 0..d {
            for j in 0..d {
                precision[i * d + j] += row[i] * row[j];
            }
        }
    }
    let k = block.len();
    let in_block: Vec<bool> = (0..d).map(|i| block.contains(&i)).collect();
    let mut pbb = vec![0.0; k * k];
    for (a, &i) in block.iter().enumerate() {
        for (b, &j) in block.iter().enumerate() {
            pbb[a * k + b] = precision[i * d + j];
        }
    }
    let lower = Arc::new(cholesky(&pbb, k));
    let precision = Arc::new(precision);
    let means = target.means.clone();
    Gibbs::new(move |state, rng, out| {
        // rhs = -P_br (x_r - m_r); solve P_bb delta = rhs through L L'.
        let mut v = vec![0.0; k];
        for (a, &i) in block.iter().enumerate() {
            let mut rhs = 0.0;
            for j in (0..d).filter(|&j| !in_block[j]) {
                rhs -= precision[i * d + j] * (state[j] - means[j]);
            }
            for b in 0..a {
                rhs -= lower[a * k + b] * v[b];
            }
            v[a] = rhs / lower[a * k + a];
        }
        // Back through L' with v + z: delta + noise in one solve.
        let mut x = vec![0.0; k];
        for a in (0..k).rev() {
            let z: f64 = StandardNormal.sample(rng);
            let mut sum = v[a] + z;
            for b in a + 1..k {
                sum -= lower[b * k + a] * x[b];
            }
            x[a] = sum / lower[a * k + a];
        }
        for (a, &i) in block.iter().enumerate() {
            out[a] = means[i] + x[a];
        }
        Ok(())
    })
}

/// The gate `exactness.rs` applies to whole-vector fits, unchanged (squared
/// norm of the whitened draws included), passes for a compound fit of its
/// 50-dimensional correlated Gaussian: NUTS on the first half, an exact
/// block Gibbs update of the second.
#[test]
fn a_nuts_and_gibbs_split_of_a_correlated_gaussian_passes_the_whole_gate() {
    let target = GaussianTarget::correlated(50, 0.8);
    let gibbs = gaussian_block_gibbs(&target, (25..50).collect());
    let fit = CompoundSampler::new(&target)
        .block(0..25, Nuts::new())
        .block(25..50, gibbs)
        .sample(&config(2201), None)
        .unwrap();
    let outcome = check(
        "NUTS on 0..25, Gibbs on 25..50, correlated Gaussian rho 0.8",
        &fit.to_sample_result(),
        &target,
    );
    println!("{}", outcome.summary());
    outcome.assert_passed();
}

/// Elliptical slice with a dense prior factor, on the whole of a correlated
/// Gaussian: the prior given is the target's covariance doubled, with a
/// shifted mean, so the likelihood term is not trivial. Whitening and
/// unwhitening must invert each other for the update to be exact; the gate
/// catches a factor transposed in one of them.
#[test]
fn elliptical_slice_with_a_dense_prior_passes_the_whole_gate() {
    let target = GaussianTarget::correlated(6, 0.8);
    let n = 6;
    let rho: f64 = 0.8;
    let mut covariance = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let lag = (i as i32 - j as i32).unsigned_abs() as i32;
            covariance[i * n + j] = 2.0 * target.sds[i] * target.sds[j] * rho.powi(lag);
        }
    }
    let lower = cholesky(&covariance, n);
    let mean: Vec<f64> = target.means.iter().map(|m| m + 0.5).collect();
    let prior = GaussianPrior::cholesky(mean, lower).unwrap();
    let fit = CompoundSampler::new(&target)
        .block(0..n, EllipticalSlice::new(move |_| Ok(prior.clone())))
        .sample(&config(2301), None)
        .unwrap();
    let outcome = check(
        "elliptical slice, dense prior, correlated Gaussian rho 0.8",
        &fit.to_sample_result(),
        &target,
    );
    println!("{}", outcome.summary());
    outcome.assert_passed();
}

/// Two unit plateaus, log density `offset` on [0, 1) and `offset - 2` on
/// [1, 2), nothing elsewhere.
struct Plateaus {
    offset: f64,
}

impl LogDensity for Plateaus {
    fn dimension(&self) -> usize {
        1
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        g[0] = 0.0;
        Ok(if (0.0..1.0).contains(&q[0]) {
            self.offset
        } else if (1.0..2.0).contains(&q[0]) {
            self.offset - 2.0
        } else {
            f64::NEG_INFINITY
        })
    }
}

/// A constant added to the log density does not change the slice sampler's
/// draws. With the offset at -1e16, comparing the density with
/// `log f(x0) + log u` rounded the slice level and put 27% of the mass on
/// the lower plateau instead of 11.9%.
#[test]
fn slice_draws_do_not_depend_on_a_large_constant_in_the_density() {
    let lower = (-2.0f64).exp() / (1.0 + (-2.0f64).exp());
    // Uniform on each plateau: mean 0.5 + p, E[x^2] = 1/3 + 2p.
    let mean = 0.5 + lower;
    let exact = ExactMoments {
        names: vec!["x".into()],
        means: vec![mean],
        variances: vec![1.0 / 3.0 + 2.0 * lower - mean * mean],
    };
    for offset in [0.0, -1e16] {
        let target = Plateaus { offset };
        let fit = CompoundSampler::new(&target)
            .block([0], Slice::new())
            .sample(&config(2401), Some(vec![vec![0.5]; 4]))
            .unwrap();
        let outcome = check_moments(
            &format!("plateaus, offset {offset}"),
            &fit.samples,
            &exact,
            0,
        );
        println!("{}", outcome.summary());
        outcome.assert_passed();
    }
}

/// The same for elliptical slice: its slice test must see only density
/// differences. Adding the prior's `|z|^2 / 2` to a density near -1e16 and
/// building the slice level from the sum rounds both, and the kernel then
/// accepts points it should reject.
#[test]
fn elliptical_slice_draws_do_not_depend_on_a_large_constant_in_the_density() {
    let lower = (-2.0f64).exp() / (1.0 + (-2.0f64).exp());
    let mean = 0.5 + lower;
    let exact = ExactMoments {
        names: vec!["x".into()],
        means: vec![mean],
        variances: vec![1.0 / 3.0 + 2.0 * lower - mean * mean],
    };
    for offset in [0.0, -1e16] {
        let target = Plateaus { offset };
        let fit = CompoundSampler::new(&target)
            .block(
                [0],
                EllipticalSlice::new(|_| GaussianPrior::independent(vec![1.0], &[1.0])),
            )
            .sample(&config(2402), Some(vec![vec![0.5]; 4]))
            .unwrap();
        let outcome = check_moments(
            &format!("elliptical slice on plateaus, offset {offset}"),
            &fit.samples,
            &exact,
            0,
        );
        println!("{}", outcome.summary());
        outcome.assert_passed();
    }
}

/// A slice width that rounds away at the coordinate's magnitude is an
/// error, not a chain that records every update as accepted and never
/// moves.
#[test]
fn a_slice_width_too_small_for_the_coordinate_is_an_error() {
    struct FarNormal;
    impl LogDensity for FarNormal {
        fn dimension(&self) -> usize {
            1
        }
        fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
            let z = (q[0] - 1e16) / 100.0;
            g[0] = -z / 100.0;
            Ok(-0.5 * z * z)
        }
    }
    let error = CompoundSampler::new(&FarNormal)
        .block([0], Slice::new())
        .sample(&config(2501), Some(vec![vec![1e16]; 4]))
        .unwrap_err();
    assert!(error.contains("slice width"), "{error}");
    // A width on the scale of the coordinate's spacing works.
    let fit = CompoundSampler::new(&FarNormal)
        .block([0], Slice::new().width(100.0))
        .sample(&config(2501), Some(vec![vec![1e16]; 4]))
        .unwrap();
    assert!(fit.std()[0] > 50.0, "{:?}", fit.std());
}

// ---------------------------------------------------------------------------
// Determinism.
// ---------------------------------------------------------------------------

#[test]
fn draws_are_identical_with_one_and_four_threads() {
    let model = Hierarchy::new();
    let effects: Vec<usize> = (2..2 + model.groups()).collect();
    let run = |threads: usize, order: SweepOrder| {
        CompoundSampler::new(&model)
            .block(effects.clone(), model.effects_gibbs())
            .block([0], Nuts::new())
            .block([1], Slice::new())
            .sample(
                &CompoundConfig {
                    num_threads: threads,
                    num_warmup: 200,
                    num_draws: 300,
                    sweep_order: order,
                    ..config(77)
                },
                None,
            )
            .unwrap()
    };
    for order in [SweepOrder::Fixed, SweepOrder::RandomPermutation] {
        let (one, four) = (run(1, order), run(4, order));
        assert_eq!(one.samples, four.samples, "{order:?}");
        for (a, b) in one.kernels.iter().zip(&four.kernels) {
            for (a, b) in a
                .transitions
                .iter()
                .flatten()
                .zip(b.transitions.iter().flatten())
            {
                assert_eq!(a.accept_prob.to_bits(), b.accept_prob.to_bits());
                assert_eq!(a.num_evaluations, b.num_evaluations);
            }
        }
        // A different seed gives different draws.
        let other = CompoundSampler::new(&model)
            .block(effects.clone(), model.effects_gibbs())
            .block([0], Nuts::new())
            .block([1], Slice::new())
            .sample(
                &CompoundConfig {
                    num_warmup: 200,
                    num_draws: 300,
                    sweep_order: order,
                    ..config(78)
                },
                None,
            )
            .unwrap();
        assert_ne!(one.samples, other.samples);
    }
}

/// How often the gate fails the correct conditional and catches each wrong
/// one, over many seeds.
///
/// ```text
/// RUSTMC_EXACTNESS_SEEDS=200 cargo test --release -p rustmc_core \
///     --test kernels_exactness -- --ignored --nocapture
/// ```
#[test]
#[ignore = "study: hundreds of fits; run by hand, see the doc comment"]
fn wrong_conditional_detection_rate_over_seeds() {
    let seeds: u64 = std::env::var("RUSTMC_EXACTNESS_SEEDS").map_or(50, |v| {
        v.parse()
            .expect("RUSTMC_EXACTNESS_SEEDS must be a whole number")
    });
    let model = NormalInverseGamma::new();
    let cases = [
        ("correct", model.log_variance_gibbs()),
        (
            "Jacobian left out",
            model.log_variance_gibbs_with(1.0, true),
        ),
        (
            "prior term left out",
            model.log_variance_gibbs_with(0.0, false),
        ),
    ];
    for ((name, gibbs), draws) in cases
        .iter()
        .flat_map(|case| [(case.clone(), 1000), (case.clone(), POWER_DRAWS)])
    {
        let outcomes: Vec<Outcome> = (30_000..30_000 + seeds)
            .map(|seed| {
                let config = CompoundConfig {
                    num_draws: draws,
                    ..config(seed)
                };
                let fit = nig_fit(&model, Nuts::new(), gibbs.clone(), &config);
                check_moments(
                    name,
                    &NormalInverseGamma::quantities(&fit),
                    &model.exact(),
                    fit.total_divergences(),
                )
            })
            .collect();
        let caught = outcomes.iter().filter(|o| failed_a_moment_check(o)).count();
        let failed = outcomes.iter().filter(|o| !o.passed()).count();
        let mut largest: Vec<f64> = outcomes
            .iter()
            .map(|o| o.worst_mean_z().max(o.worst_variance_z()))
            .collect();
        largest.sort_by(f64::total_cmp);
        println!(
            "{name}, {draws} draws per chain: failed a moment check on {caught}/{seeds} fits \
             and the gate on {failed}/{seeds}; largest error per fit, median {:.2}, smallest \
             {:.2} MCSE",
            largest[largest.len() / 2],
            largest[0]
        );
    }
}

/// How often every mix the tests above check passes the gate, over many
/// seeds: the false-alarm rate of the gate on correct compound samplers.
///
/// ```text
/// RUSTMC_EXACTNESS_SEEDS=100 cargo test --release -p rustmc_core \
///     --test kernels_exactness -- --ignored --nocapture
/// ```
#[test]
#[ignore = "study: hundreds of fits; run by hand, see the doc comment"]
fn every_mix_pass_rate_over_seeds() {
    let seeds: u64 = std::env::var("RUSTMC_EXACTNESS_SEEDS").map_or(50, |v| {
        v.parse()
            .expect("RUSTMC_EXACTNESS_SEEDS must be a whole number")
    });
    let report = |label: &str, outcomes: Vec<Outcome>| {
        let failed: Vec<String> = outcomes
            .iter()
            .filter(|o| !o.passed())
            .map(Outcome::summary)
            .collect();
        let mut largest: Vec<f64> = outcomes
            .iter()
            .map(|o| o.worst_mean_z().max(o.worst_variance_z()))
            .collect();
        largest.sort_by(f64::total_cmp);
        // A bias too small for one fit to show moves the average signed
        // error over seeds, whose standard error is 1 / sqrt(seeds) when the
        // MCSEs are right.
        let average = |pick: fn(&Outcome) -> &Vec<f64>| -> f64 {
            let n = pick(&outcomes[0]).len();
            (0..n)
                .map(|i| outcomes.iter().map(|o| pick(o)[i]).sum::<f64>() / outcomes.len() as f64)
                .fold(0.0, |a: f64, b: f64| a.max(b.abs()))
        };
        println!(
            "{label}: failed the gate on {}/{seeds}; largest error per fit, median {:.2}, \
             largest {:.2} MCSE; largest average signed error over seeds, mean {:.2}, \
             variance {:.2} MCSE{}",
            failed.len(),
            largest[largest.len() / 2],
            largest[largest.len() - 1],
            average(|o| &o.mean_z),
            average(|o| &o.variance_z),
            if failed.is_empty() {
                String::new()
            } else {
                format!("\n  {}", failed.join("\n  "))
            }
        );
    };
    let model = NormalInverseGamma::new();
    for (label, sampler, order) in nig_mixes(&model) {
        let outcomes = (40_000..40_000 + seeds)
            .map(|seed| nig_mix_outcome(&model, label, &sampler, order, seed))
            .collect();
        report(label, outcomes);
    }
    let hierarchy = Hierarchy::new();
    let exact = hierarchy.exact();
    for (label, sampler, num_draws) in hierarchy_mixes(&hierarchy) {
        let outcomes = (40_000..40_000 + seeds)
            .map(|seed| hierarchy_outcome(&exact, label, &sampler, num_draws, seed))
            .collect();
        report(label, outcomes);
    }
}
