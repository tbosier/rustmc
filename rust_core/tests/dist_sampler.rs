//! Models written with `modeling::dist` and `ad`, sampled end to end by NUTS
//! through `target::sample_target`, against posteriors known exactly.
//!
//! Each fit runs at the shipped defaults (4 chains, 500 warmup, 1000 draws)
//! and is held to the exactness gate's checks, applied to scalar functions
//! of the draw whose posterior mean and variance are known in closed form:
//! no divergences; bulk ESS at least 400 for each quantity and for its
//! squared deviation from the exact mean; the mean within 4 MCSE of the
//! exact mean; and the mean squared deviation from the exact mean (whose
//! expectation is exactly the variance) within 4 MCSE of the exact
//! variance. The quantities are the unconstrained coordinates and, where a
//! transform is involved, the constrained values too.
//!
//! The last two tests are mutation checks: the same models with one
//! normalizing term that depends on a parameter removed. The gate must fail
//! them, which shows it can see a wrong constant of that kind.
#[path = "exactness_support/mod.rs"]
mod exactness_support;

use exactness_support::{default_config, within, MAX_MCSE, MIN_ESS_BULK};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rustmc_core::ad::{self, Real, Tape};
use rustmc_core::diagnostics::compute_diagnostics;
use rustmc_core::modeling::dist::{
    Beta, Binomial, BinomialLogit, Exponential, Gamma, InverseGamma, Normal, Poisson, PoissonLog,
};
use rustmc_core::sampler::SampleResult;
use rustmc_core::target::{sample_target, LogDensity};
use std::cell::RefCell;

/// A log density over unconstrained coordinates, generic over the scalar.
trait Density: Sync {
    fn dimension(&self) -> usize;
    fn log_density<R: Real>(&self, theta: &[R]) -> R;
}

/// The test's `LogDensity` adapter: one tape per worker thread, since
/// `LogDensity` takes `&self` and a tape is not `Sync`.
struct Target<D>(D);

thread_local! {
    static TAPE: RefCell<Tape> = RefCell::new(Tape::new());
}

impl<D: Density> LogDensity for Target<D> {
    fn dimension(&self) -> usize {
        self.0.dimension()
    }

    fn log_density_gradient(&self, position: &[f64], gradient: &mut [f64]) -> Result<f64, String> {
        Ok(TAPE.with(|tape| {
            tape.borrow_mut()
                .gradient(position, gradient, |theta| self.0.log_density(theta))
        }))
    }
}

/// ψ(x) and ψ'(x), the latter as the derivative of `ad`'s digamma.
fn digamma_trigamma(x: f64) -> (f64, f64) {
    let (value, gradient) = ad::value_and_gradient(|v| v[0].digamma(), &[x]);
    (value, gradient[0])
}

/// A scalar function of a draw.
type OfDraw = Box<dyn Fn(&[f64]) -> f64>;

/// A scalar function of the draw with its exact posterior mean and variance.
struct Exact {
    name: &'static str,
    of: OfDraw,
    mean: f64,
    variance: f64,
}

/// The gate's verdict: every failure, after printing one line per quantity.
fn gate(label: &str, fit: &SampleResult, quantities: &[Exact]) -> Vec<String> {
    let report = fit.diagnostics();
    let mut failures = Vec::new();
    if report.divergences != 0 {
        failures.push(format!("{} divergent transitions", report.divergences));
    }
    for q in quantities {
        let series = |f: &dyn Fn(f64) -> f64| -> Vec<Vec<Vec<f64>>> {
            fit.samples
                .iter()
                .map(|chain| chain.iter().map(|draw| vec![f((q.of)(draw))]).collect())
                .collect()
        };
        let names = [q.name.to_string()];
        let values = compute_diagnostics(&series(&|v| v), &names, &report.accept_rates, 0);
        let squared = compute_diagnostics(
            &series(&|v| (v - q.mean).powi(2)),
            &names,
            &report.accept_rates,
            0,
        );
        let (v, s) = (&values.params[0], &squared.params[0]);
        let mean_z = (v.mean - q.mean) / v.mcse_mean;
        let variance_z = (s.mean - q.variance) / s.mcse_mean;
        println!(
            "{label}, {}: mean {:.6} (exact {:.6}, {mean_z:+.2} MCSE), variance {:.6} (exact \
             {:.6}, {variance_z:+.2} MCSE), bulk ESS {:.0} and {:.0}, R-hat {:.4}",
            q.name, v.mean, q.mean, s.mean, q.variance, v.ess_bulk, s.ess_bulk, v.r_hat
        );
        for (what, ess) in [("", v.ess_bulk), ("squared deviation of ", s.ess_bulk)] {
            // A NaN ESS fails too.
            if ess.is_nan() || ess < MIN_ESS_BULK {
                failures.push(format!("{what}{} has bulk ESS {ess:.0}", q.name));
            }
        }
        if !within(mean_z, MAX_MCSE) {
            failures.push(format!("{} mean is {mean_z:.2} MCSE from exact", q.name));
        }
        if !within(variance_z, MAX_MCSE) {
            failures.push(format!(
                "{} variance is {variance_z:.2} MCSE from exact",
                q.name
            ));
        }
    }
    println!(
        "{label}: {}",
        if failures.is_empty() {
            "PASS".to_string()
        } else {
            failures.join("; ")
        }
    );
    failures
}

fn fit<D: Density>(density: D, seed: u64) -> SampleResult {
    sample_target(&Target(density), default_config(seed), None).expect("sampling failed")
}

// ---------------------------------------------------------------------------
// Normal means with a known scale: conjugate normal posteriors.
// ---------------------------------------------------------------------------

const PRIOR_MEAN: f64 = 0.5;
const PRIOR_SD: f64 = 2.0;
const NOISE_SD: f64 = 1.3;

/// Three group means, `mu_j ~ Normal(0.5, 2)` (one vectorized prior over a
/// slice of variables), `y_gj ~ Normal(mu_j, 1.3)` (a vectorized likelihood
/// per group: a data slice against one variable).
struct NormalMeans {
    groups: Vec<Vec<f64>>,
}

impl NormalMeans {
    fn new() -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(31);
        let truth = [-1.0, 0.4, 2.5];
        let sizes = [5, 12, 30];
        let groups = truth
            .iter()
            .zip(sizes)
            .map(|(&mu, n)| {
                (0..n)
                    .map(|_| Normal::sample(mu, NOISE_SD, &mut rng).unwrap())
                    .collect()
            })
            .collect();
        NormalMeans { groups }
    }

    /// The exact posterior of group `j`: Normal with this mean and variance.
    fn posterior(&self, j: usize) -> (f64, f64) {
        let y = &self.groups[j];
        let precision = 1.0 / PRIOR_SD.powi(2) + y.len() as f64 / NOISE_SD.powi(2);
        let mean =
            (PRIOR_MEAN / PRIOR_SD.powi(2) + y.iter().sum::<f64>() / NOISE_SD.powi(2)) / precision;
        (mean, 1.0 / precision)
    }
}

impl Density for NormalMeans {
    fn dimension(&self) -> usize {
        self.groups.len()
    }

    fn log_density<R: Real>(&self, theta: &[R]) -> R {
        let mut lp = Normal::lpdf(theta, PRIOR_MEAN, PRIOR_SD);
        for (y, &mu) in self.groups.iter().zip(theta) {
            lp += Normal::lpdf(y, mu, NOISE_SD);
        }
        lp
    }
}

#[test]
fn nuts_on_normal_means_matches_the_exact_posterior() {
    let model = NormalMeans::new();
    let quantities: Vec<Exact> = (0..3)
        .map(|j| {
            let (mean, variance) = model.posterior(j);
            Exact {
                name: ["mu[0]", "mu[1]", "mu[2]"][j],
                of: Box::new(move |d: &[f64]| d[j]),
                mean,
                variance,
            }
        })
        .collect();
    let fit = fit(model, 3101);
    let failures = gate("normal means, known scale", &fit, &quantities);
    assert!(failures.is_empty(), "{failures:?}");
}

// ---------------------------------------------------------------------------
// A normal scale with an inverse-gamma prior on the variance.
// ---------------------------------------------------------------------------

const KNOWN_MEAN: f64 = 1.0;
const VARIANCE_SHAPE: f64 = 3.0;
const VARIANCE_SCALE: f64 = 2.0;

/// `sigma^2 ~ InverseGamma(3, 2)`, `y_i ~ Normal(1, sigma)`, sampled on
/// `theta = ln sigma` with the Jacobian `ln |d sigma^2 / d theta| = ln 2 +
/// 2 theta`. The posterior of `sigma^2` is `InverseGamma(3 + n/2, 2 + S/2)`
/// with `S` the sum of squared deviations from the known mean.
struct NormalScale {
    y: Vec<f64>,
    /// Mutation: leave out the `-ln sigma` normalizing term of every
    /// observation.
    drop_normalizer: bool,
}

impl NormalScale {
    fn new(drop_normalizer: bool) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(32);
        let y = (0..20)
            .map(|_| Normal::sample(KNOWN_MEAN, 0.8, &mut rng).unwrap())
            .collect();
        NormalScale { y, drop_normalizer }
    }

    fn quantities(&self) -> Vec<Exact> {
        let n = self.y.len() as f64;
        let s: f64 = self.y.iter().map(|y| (y - KNOWN_MEAN).powi(2)).sum();
        let (a, b) = (VARIANCE_SHAPE + 0.5 * n, VARIANCE_SCALE + 0.5 * s);
        let (psi, psi1) = digamma_trigamma(a);
        vec![
            // ln sigma^2 = -ln G with G ~ Gamma(a, rate b).
            Exact {
                name: "ln sigma",
                of: Box::new(|d: &[f64]| d[0]),
                mean: 0.5 * (b.ln() - psi),
                variance: 0.25 * psi1,
            },
            Exact {
                name: "sigma^2",
                of: Box::new(|d: &[f64]| (2.0 * d[0]).exp()),
                mean: b / (a - 1.0),
                variance: b * b / ((a - 1.0).powi(2) * (a - 2.0)),
            },
        ]
    }
}

impl Density for NormalScale {
    fn dimension(&self) -> usize {
        1
    }

    fn log_density<R: Real>(&self, theta: &[R]) -> R {
        let log_sigma = theta[0];
        let sigma = log_sigma.exp();
        let variance = sigma * sigma;
        let mut lp = InverseGamma::lpdf(variance, VARIANCE_SHAPE, VARIANCE_SCALE)
            + log_sigma * 2.0
            + std::f64::consts::LN_2
            + Normal::lpdf(&self.y, KNOWN_MEAN, sigma);
        if self.drop_normalizer {
            lp += log_sigma * self.y.len() as f64;
        }
        lp
    }
}

#[test]
fn nuts_on_a_normal_scale_matches_the_exact_inverse_gamma_posterior() {
    let model = NormalScale::new(false);
    let quantities = model.quantities();
    let fit = fit(model, 3102);
    let failures = gate("normal scale, inverse-gamma prior", &fit, &quantities);
    assert!(failures.is_empty(), "{failures:?}");
}

// ---------------------------------------------------------------------------
// Right-censored exponential survival times: lpdf for events, lccdf for
// censored times.
// ---------------------------------------------------------------------------

const RATE_SHAPE: f64 = 2.0;
const RATE_RATE: f64 = 1.0;

/// `lambda ~ Gamma(2, 1)`; event times `x_i ~ Exponential(lambda)`; for a
/// unit still alive at its censoring time `c_j`, `P(T > c_j) =
/// exp(-lambda c_j)`. Sampled on `theta = ln lambda` with Jacobian `theta`.
/// The posterior is `Gamma(2 + events, 1 + sum(x) + sum(c))`.
struct CensoredExponential {
    events: Vec<f64>,
    censored: Vec<f64>,
    /// Mutation: leave out the `ln lambda` normalizing term of every event.
    drop_normalizer: bool,
}

impl CensoredExponential {
    fn new(drop_normalizer: bool) -> Self {
        // Exponential(0.6) lifetimes, censored at a study end of 2.
        let mut rng = ChaCha8Rng::seed_from_u64(33);
        let (mut events, mut censored) = (Vec::new(), Vec::new());
        for _ in 0..25 {
            let t = Exponential::sample(0.6, &mut rng).unwrap();
            if t < 2.0 {
                events.push(t);
            } else {
                censored.push(2.0);
            }
        }
        assert!(
            events.len() > 5 && censored.len() > 3,
            "{} events, {} censored",
            events.len(),
            censored.len()
        );
        CensoredExponential {
            events,
            censored,
            drop_normalizer,
        }
    }

    fn quantities(&self) -> Vec<Exact> {
        let a = RATE_SHAPE + self.events.len() as f64;
        let b = RATE_RATE + self.events.iter().sum::<f64>() + self.censored.iter().sum::<f64>();
        let (psi, psi1) = digamma_trigamma(a);
        vec![
            Exact {
                name: "ln lambda",
                of: Box::new(|d: &[f64]| d[0]),
                mean: psi - b.ln(),
                variance: psi1,
            },
            Exact {
                name: "lambda",
                of: Box::new(|d: &[f64]| d[0].exp()),
                mean: a / b,
                variance: a / (b * b),
            },
        ]
    }
}

impl Density for CensoredExponential {
    fn dimension(&self) -> usize {
        1
    }

    fn log_density<R: Real>(&self, theta: &[R]) -> R {
        let log_rate = theta[0];
        let rate = log_rate.exp();
        let mut lp = Gamma::lpdf(rate, RATE_SHAPE, RATE_RATE)
            + log_rate
            + Exponential::lpdf(&self.events, rate)
            + Exponential::lccdf(&self.censored, rate);
        if self.drop_normalizer {
            lp -= log_rate * self.events.len() as f64;
        }
        lp
    }
}

#[test]
fn nuts_on_right_censored_exponential_data_matches_the_exact_gamma_posterior() {
    let model = CensoredExponential::new(false);
    let quantities = model.quantities();
    let fit = fit(model, 3103);
    let failures = gate("censored exponential", &fit, &quantities);
    assert!(failures.is_empty(), "{failures:?}");
}

// ---------------------------------------------------------------------------
// Gamma-Poisson: four rates, each with its own counts.
// ---------------------------------------------------------------------------

const GAMMA_SHAPE: f64 = 2.5;
const GAMMA_RATE: f64 = 0.5;

/// `lambda_j ~ Gamma(2.5, 0.5)`, `y_jm ~ Poisson(lambda_j)`, sampled on
/// `theta_j = ln lambda_j`. The prior is one vectorized `Gamma::lpdf` over
/// the slice of rates (Jacobian `sum(theta)`); units 0 and 1 use
/// `Poisson::lpmf` on the rate, units 2 and 3 `PoissonLog::lpmf` on the log
/// rate. The posterior of `lambda_j` is `Gamma(2.5 + sum_m y_jm, 0.5 + m_j)`.
struct GammaPoisson {
    counts: Vec<Vec<u64>>,
}

impl GammaPoisson {
    fn new() -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(34);
        let truth = [0.4, 3.0, 12.0, 60.0];
        let sizes = [6, 3, 10, 2];
        let counts = truth
            .iter()
            .zip(sizes)
            .map(|(&rate, m)| {
                (0..m)
                    .map(|_| Poisson::sample(rate, &mut rng).unwrap())
                    .collect()
            })
            .collect();
        GammaPoisson { counts }
    }

    fn quantities(&self) -> Vec<Exact> {
        let mut out = Vec::new();
        let names = [
            ["ln lambda[0]", "lambda[0]"],
            ["ln lambda[1]", "lambda[1]"],
            ["ln lambda[2]", "lambda[2]"],
            ["ln lambda[3]", "lambda[3]"],
        ];
        for (j, y) in self.counts.iter().enumerate() {
            let a = GAMMA_SHAPE + y.iter().sum::<u64>() as f64;
            let b = GAMMA_RATE + y.len() as f64;
            let (psi, psi1) = digamma_trigamma(a);
            out.push(Exact {
                name: names[j][0],
                of: Box::new(move |d: &[f64]| d[j]),
                mean: psi - b.ln(),
                variance: psi1,
            });
            out.push(Exact {
                name: names[j][1],
                of: Box::new(move |d: &[f64]| d[j].exp()),
                mean: a / b,
                variance: a / (b * b),
            });
        }
        out
    }
}

impl Density for GammaPoisson {
    fn dimension(&self) -> usize {
        self.counts.len()
    }

    fn log_density<R: Real>(&self, theta: &[R]) -> R {
        let rates: Vec<R> = theta.iter().map(|t| t.exp()).collect();
        let mut lp = Gamma::lpdf(&rates, GAMMA_SHAPE, GAMMA_RATE) + ad::sum(theta);
        lp += Poisson::lpmf(&self.counts[0], rates[0]);
        lp += Poisson::lpmf(&self.counts[1], rates[1]);
        lp += PoissonLog::lpmf(&self.counts[2], theta[2]);
        lp += PoissonLog::lpmf(&self.counts[3], theta[3]);
        lp
    }
}

#[test]
fn nuts_on_gamma_poisson_rates_matches_the_exact_gamma_posteriors() {
    let model = GammaPoisson::new();
    let quantities = model.quantities();
    let fit = fit(model, 3104);
    let failures = gate("gamma-Poisson", &fit, &quantities);
    assert!(failures.is_empty(), "{failures:?}");
}

// ---------------------------------------------------------------------------
// Beta-binomial: four success probabilities.
// ---------------------------------------------------------------------------

const BETA_A: f64 = 1.5;
const BETA_B: f64 = 2.5;

/// `p_j ~ Beta(1.5, 2.5)`, `k_j ~ Binomial(n_j, p_j)`, sampled on
/// `theta_j = logit p_j` with Jacobian `ln p_j + ln(1 - p_j)`. The prior is
/// one vectorized `Beta::lpdf` over the slice of probabilities; units 0 and
/// 1 use `Binomial::lpmf` (counts and trials as slices, the probabilities a
/// slice of variables), units 2 and 3 `BinomialLogit::lpmf` on `theta`. The
/// posterior of `p_j` is `Beta(1.5 + k_j, 2.5 + n_j - k_j)`, so `logit p_j`
/// has mean `ψ(a) - ψ(b)` and variance `ψ'(a) + ψ'(b)`.
struct BetaBinomialModel {
    successes: Vec<u32>,
    trials: Vec<u32>,
}

impl BetaBinomialModel {
    fn new() -> Self {
        BetaBinomialModel {
            successes: vec![0, 7, 33, 150],
            trials: vec![4, 10, 40, 600],
        }
    }

    fn quantities(&self) -> Vec<Exact> {
        let names = [
            ["logit p[0]", "p[0]"],
            ["logit p[1]", "p[1]"],
            ["logit p[2]", "p[2]"],
            ["logit p[3]", "p[3]"],
        ];
        let mut out = Vec::new();
        for j in 0..4 {
            let a = BETA_A + self.successes[j] as f64;
            let b = BETA_B + (self.trials[j] - self.successes[j]) as f64;
            let (psi_a, psi1_a) = digamma_trigamma(a);
            let (psi_b, psi1_b) = digamma_trigamma(b);
            out.push(Exact {
                name: names[j][0],
                of: Box::new(move |d: &[f64]| d[j]),
                mean: psi_a - psi_b,
                variance: psi1_a + psi1_b,
            });
            let mean = a / (a + b);
            out.push(Exact {
                name: names[j][1],
                of: Box::new(move |d: &[f64]| 1.0 / (1.0 + (-d[j]).exp())),
                mean,
                variance: mean * (1.0 - mean) / (a + b + 1.0),
            });
        }
        out
    }
}

impl Density for BetaBinomialModel {
    fn dimension(&self) -> usize {
        4
    }

    fn log_density<R: Real>(&self, theta: &[R]) -> R {
        let p: Vec<R> = theta.iter().map(|t| t.sigmoid()).collect();
        let jacobian: Vec<R> = theta
            .iter()
            .map(|t| t.log_sigmoid() + (-*t).log_sigmoid())
            .collect();
        Beta::lpdf(&p, BETA_A, BETA_B)
            + ad::sum(&jacobian)
            + Binomial::lpmf(&self.successes[..2], &self.trials[..2], &p[..2])
            + BinomialLogit::lpmf(&self.successes[2..], &self.trials[2..], &theta[2..])
    }
}

#[test]
fn nuts_on_beta_binomial_probabilities_matches_the_exact_beta_posteriors() {
    let model = BetaBinomialModel::new();
    let quantities = model.quantities();
    let fit = fit(model, 3105);
    let failures = gate("beta-binomial", &fit, &quantities);
    assert!(failures.is_empty(), "{failures:?}");
}

// ---------------------------------------------------------------------------
// Mutation checks.
// ---------------------------------------------------------------------------

/// Without `-ln sigma` per observation the posterior of `sigma^2` is
/// `InverseGamma(3, 2 + S/2)` instead of `InverseGamma(13, 2 + S/2)`: the
/// gate must reject the fit on its means.
#[test]
fn the_gate_rejects_a_normal_density_missing_its_scale_normalizer() {
    let exact = NormalScale::new(false).quantities();
    let fit = fit(NormalScale::new(true), 3102);
    let failures = gate("MUTANT normal scale without -ln sigma", &fit, &exact);
    assert!(
        failures.iter().any(|f| f.contains("mean is")),
        "the gate passed a density missing a parameter-dependent normalizing term: {failures:?}"
    );
}

/// Without `ln lambda` per event the posterior is `Gamma(2, ...)` instead
/// of `Gamma(2 + events, ...)`.
#[test]
fn the_gate_rejects_an_exponential_density_missing_its_rate_normalizer() {
    let exact = CensoredExponential::new(false).quantities();
    let fit = fit(CensoredExponential::new(true), 3103);
    let failures = gate(
        "MUTANT censored exponential without ln lambda",
        &fit,
        &exact,
    );
    assert!(
        failures.iter().any(|f| f.contains("mean is")),
        "the gate passed a density missing a parameter-dependent normalizing term: {failures:?}"
    );
}
