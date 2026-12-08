//! Models written with `rustmc_core::modeling` whose posteriors have exactly
//! known moments, and the exactness gate applied to their constrained draws.
//! Shared by `modeling_exactness.rs` (the gate) and `modeling_power.rs` (the
//! gate against transforms with a Jacobian term removed on purpose).
//!
//! The gate is `exactness_support`'s, applied to scalar functions of the
//! constrained draws instead of Gaussian coordinates. For each function `f`
//! with exact mean `m` and variance `v`, on a fit at the shipped defaults
//! unless a test says otherwise:
//!
//! - no divergent transitions after warmup;
//! - bulk ESS at least 400 for the draws of `f` and of `(f - m)^2`;
//! - mean: `|mean(f) - m| < 4 MCSE`;
//! - variance: `(f - m)^2` has expectation exactly `v`, so its mean is held
//!   to the same 4-MCSE bound with its own MCSE.
//!
//! Every variance checked here needs a finite fourth moment, which each of
//! these posteriors has. R-hat is reported, not gated, as in
//! `exactness_support`.
#![allow(dead_code)]

use rustmc_core::ad::Real;
use rustmc_core::diagnostics::compute_diagnostics;
use rustmc_core::modeling::{fit, Model, NativeFit, Params};
use rustmc_core::sampler::SamplerConfig;

pub const MAX_MCSE: f64 = 4.0;
pub const MIN_ESS_BULK: f64 = 400.0;
const HALF_LN_TAU: f64 = 0.918_938_533_204_672_8;

/// The shipped defaults (NUTS, 4 chains, 500 warmup, 1000 draws, target
/// acceptance 0.8, tree depth 10), apart from the seed, one worker thread
/// and no progress bar.
pub fn default_config(seed: u64) -> SamplerConfig {
    SamplerConfig {
        seed,
        num_threads: 1,
        show_progress: false,
        ..Default::default()
    }
}

/// A scalar function of the constrained draws, `(chain, draw)`, with its
/// exact posterior mean and variance.
pub struct Moment {
    pub label: String,
    pub draws: Vec<Vec<f64>>,
    pub mean: f64,
    pub variance: f64,
}

impl Moment {
    pub fn new(label: impl Into<String>, draws: Vec<Vec<f64>>, mean: f64, variance: f64) -> Self {
        Self {
            label: label.into(),
            draws,
            mean,
            variance,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Check {
    Divergences,
    BulkEss,
    Mean,
    Variance,
}

pub struct Row {
    pub label: String,
    pub mean_z: f64,
    pub variance_z: f64,
    pub ess_bulk: f64,
    pub squared_ess_bulk: f64,
    pub r_hat: f64,
}

pub struct Outcome {
    pub label: String,
    pub seed: u64,
    pub rows: Vec<Row>,
    pub divergences: usize,
    pub failures: Vec<(Check, String)>,
}

impl Outcome {
    pub fn passed(&self) -> bool {
        self.failures.is_empty()
    }

    /// Whether some finite standardized error reached 4 MCSE. A NaN error
    /// also fails the gate, but it would not show that a fault moved the
    /// draws, so it does not count here.
    pub fn failed_on_a_moment(&self) -> bool {
        let detected = |z: f64| z.is_finite() && z.abs() >= MAX_MCSE;
        self.rows
            .iter()
            .any(|r| detected(r.mean_z) || detected(r.variance_z))
    }

    pub fn report(&self) -> String {
        let fold = |f: fn(&Row) -> f64| self.rows.iter().map(f).fold(0.0_f64, f64::max);
        let mut lines = vec![format!(
            "{} (seed {}): worst mean error {:.2} MCSE, worst variance error {:.2} MCSE, \
             min bulk ESS {:.0}, max R-hat {:.4}, {} divergences; {}",
            self.label,
            self.seed,
            fold(|r| r.mean_z.abs()),
            fold(|r| r.variance_z.abs()),
            self.rows
                .iter()
                .map(|r| r.ess_bulk.min(r.squared_ess_bulk))
                .fold(f64::INFINITY, f64::min),
            fold(|r| r.r_hat),
            self.divergences,
            if self.passed() {
                "PASS".to_string()
            } else {
                format!(
                    "FAIL ({})",
                    self.failures
                        .iter()
                        .map(|(_, m)| m.as_str())
                        .collect::<Vec<_>>()
                        .join("; ")
                )
            }
        )];
        for r in &self.rows {
            lines.push(format!(
                "    {:<24} mean {:+6.2} MCSE  variance {:+6.2} MCSE  ESS {:6.0} / {:6.0}  R-hat {:.4}",
                r.label, r.mean_z, r.variance_z, r.ess_bulk, r.squared_ess_bulk, r.r_hat
            ));
        }
        lines.join("\n")
    }

    pub fn assert_passed(&self) {
        assert!(self.passed(), "{}", self.report());
    }
}

/// Whether `|z| < bound`; false for NaN, so a NaN error fails its check.
fn within(z: f64, bound: f64) -> bool {
    z.abs() < bound
}

/// Apply the gate to `moments` of `fit`.
pub fn check(label: &str, seed: u64, fit: &NativeFit, moments: &[Moment]) -> Outcome {
    let chains = fit.result.samples.len();
    let draws = fit.result.samples[0].len();
    let names: Vec<String> = moments.iter().map(|m| m.label.clone()).collect();
    let table = |f: &dyn Fn(&Moment, f64) -> f64| -> Vec<Vec<Vec<f64>>> {
        (0..chains)
            .map(|c| {
                (0..draws)
                    .map(|d| moments.iter().map(|m| f(m, m.draws[c][d])).collect())
                    .collect()
            })
            .collect()
    };
    let divergences = fit.result.total_divergences();
    let accept = &fit.result.accept_rates;
    let plain = compute_diagnostics(&table(&|_, x| x), &names, accept, divergences);
    let squared = compute_diagnostics(
        &table(&|m, x| (x - m.mean).powi(2)),
        &names,
        accept,
        divergences,
    );
    let mut failures = Vec::new();
    if divergences != 0 {
        failures.push((
            Check::Divergences,
            format!("{divergences} divergent transitions"),
        ));
    }
    let mut rows = Vec::new();
    for (i, m) in moments.iter().enumerate() {
        let (p, s) = (&plain.params[i], &squared.params[i]);
        let row = Row {
            label: m.label.clone(),
            mean_z: (p.mean - m.mean) / p.mcse_mean,
            variance_z: (s.mean - m.variance) / s.mcse_mean,
            ess_bulk: p.ess_bulk,
            squared_ess_bulk: s.ess_bulk,
            r_hat: p.r_hat,
        };
        if !(row.ess_bulk >= MIN_ESS_BULK && row.squared_ess_bulk >= MIN_ESS_BULK) {
            failures.push((
                Check::BulkEss,
                format!(
                    "{} bulk ESS {:.0} (squared deviations {:.0}), below {MIN_ESS_BULK}",
                    m.label, row.ess_bulk, row.squared_ess_bulk
                ),
            ));
        }
        if !within(row.mean_z, MAX_MCSE) {
            failures.push((
                Check::Mean,
                format!(
                    "{} mean {} is {:.2} MCSE from the exact {}",
                    m.label, p.mean, row.mean_z, m.mean
                ),
            ));
        }
        if !within(row.variance_z, MAX_MCSE) {
            failures.push((
                Check::Variance,
                format!(
                    "{} variance {} is {:.2} MCSE from the exact {}",
                    m.label, s.mean, row.variance_z, m.variance
                ),
            ));
        }
        rows.push(row);
    }
    Outcome {
        label: label.to_string(),
        seed,
        rows,
        divergences,
        failures,
    }
}

fn fit_or_panic<M: Model>(model: M, config: SamplerConfig) -> NativeFit {
    fit(model, config).expect("fit failed")
}

/// `ln Gamma(x)` for a plain `f64`.
fn ln_gamma(x: f64) -> f64 {
    Real::ln_gamma(x)
}

// ---------------------------------------------------------------------------
// (a) Normal data with unknown mean and scale under the conjugate
// normal-inverse-gamma prior.

/// `sigma^2 ~ InvGamma(a0, b0)`, `mu | sigma ~ Normal(m0, sigma / sqrt(k0))`,
/// `y_i ~ Normal(mu, sigma)`, written over `mu` and `sigma = p.positive(..)`.
/// The prior on `sigma` is the inverse gamma on `sigma^2` times
/// `d sigma^2 / d sigma = 2 sigma`.
pub struct ConjugateNormal {
    pub y: Vec<f64>,
    pub m0: f64,
    pub k0: f64,
    pub a0: f64,
    pub b0: f64,
}

impl ConjugateNormal {
    pub fn example() -> Self {
        Self {
            y: vec![
                2.31, 1.12, 3.05, 2.67, 0.84, 1.95, 2.48, 3.41, 1.76, 2.22, 0.97, 2.89, 1.58, 2.04,
                3.12, 1.33, 2.71, 1.89, 2.56, 1.41,
            ],
            m0: 0.0,
            k0: 0.5,
            a0: 3.0,
            b0: 2.0,
        }
    }

    /// Posterior `(m_n, k_n, a_n, b_n)`.
    pub fn posterior(&self) -> (f64, f64, f64, f64) {
        let n = self.y.len() as f64;
        let ybar = self.y.iter().sum::<f64>() / n;
        let ss: f64 = self.y.iter().map(|y| (y - ybar).powi(2)).sum();
        let kn = self.k0 + n;
        let mn = (self.k0 * self.m0 + n * ybar) / kn;
        let an = self.a0 + n / 2.0;
        let bn = self.b0 + 0.5 * ss + self.k0 * n * (ybar - self.m0).powi(2) / (2.0 * kn);
        (mn, kn, an, bn)
    }
}

impl Model for ConjugateNormal {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let mu = p.real("mu");
        let sigma = p.positive("sigma");
        let ln_sigma = sigma.ln();
        let s2 = sigma * sigma;
        let (a0, b0) = (self.a0, self.b0);
        // ln InvGamma(s2 | a0, b0) + ln(2 sigma).
        let mut lp = ln_sigma * (-2.0 * (a0 + 1.0)) - R::from_f64(b0) / s2
            + (a0 * b0.ln() - ln_gamma(a0) + std::f64::consts::LN_2)
            + ln_sigma;
        let z = (mu - self.m0) / sigma * self.k0.sqrt();
        lp += z * z * -0.5 - ln_sigma + (0.5 * self.k0.ln() - HALF_LN_TAU);
        for &y in &self.y {
            let z = (mu - y) / sigma;
            lp += z * z * -0.5 - ln_sigma - HALF_LN_TAU;
        }
        lp
    }
}

pub fn conjugate_normal(config: SamplerConfig) -> Outcome {
    let model = ConjugateNormal::example();
    let (mn, kn, an, bn) = model.posterior();
    let seed = config.seed;
    let fit = fit_or_panic(&model, config);
    // mu is Student-t with 2 a_n degrees of freedom, location m_n and scale^2
    // b_n / (a_n k_n); sigma^2 is InvGamma(a_n, b_n), so
    // E sigma = sqrt(b_n) Gamma(a_n - 1/2) / Gamma(a_n).
    let e_sigma = bn.sqrt() * (ln_gamma(an - 0.5) - ln_gamma(an)).exp();
    let e_sigma2 = bn / (an - 1.0);
    let moments = vec![
        Moment::new(
            "mu",
            fit.get("mu").unwrap().element(0),
            mn,
            bn / (kn * (an - 1.0)),
        ),
        Moment::new(
            "sigma",
            fit.get("sigma").unwrap().element(0),
            e_sigma,
            e_sigma2 - e_sigma * e_sigma,
        ),
    ];
    check(
        "normal mean and scale, normal-inverse-gamma prior",
        seed,
        &fit,
        &moments,
    )
}

// ---------------------------------------------------------------------------
// (b) Dirichlet prior, multinomial counts, through `simplex`.

pub struct DirichletMultinomial {
    pub alpha: Vec<f64>,
    pub counts: Vec<f64>,
}

impl DirichletMultinomial {
    pub fn example() -> Self {
        Self {
            alpha: vec![2.0, 1.0, 0.5, 1.5],
            counts: vec![5.0, 0.0, 1.0, 8.0],
        }
    }
}

impl Model for DirichletMultinomial {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let theta = p.simplex("theta", self.alpha.len());
        let a0: f64 = self.alpha.iter().sum();
        let n: f64 = self.counts.iter().sum();
        let mut lp = R::from_f64(
            ln_gamma(a0) - self.alpha.iter().map(|&a| ln_gamma(a)).sum::<f64>() + ln_gamma(n + 1.0)
                - self.counts.iter().map(|&c| ln_gamma(c + 1.0)).sum::<f64>(),
        );
        for ((&t, &a), &c) in theta.iter().zip(&self.alpha).zip(&self.counts) {
            lp += t.ln() * (a - 1.0 + c);
        }
        lp
    }
}

pub fn dirichlet_multinomial(config: SamplerConfig) -> Outcome {
    let model = DirichletMultinomial::example();
    let seed = config.seed;
    let fit = fit_or_panic(&model, config);
    let theta = fit.get("theta").unwrap();
    for draw in theta.draws.iter().flatten() {
        assert!((draw.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(draw.iter().all(|&t| t > 0.0));
    }
    let post: Vec<f64> = model
        .alpha
        .iter()
        .zip(&model.counts)
        .map(|(a, c)| a + c)
        .collect();
    let total: f64 = post.iter().sum();
    let moments: Vec<Moment> = post
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            Moment::new(
                format!("theta[{i}]"),
                theta.element(i),
                a / total,
                a * (total - a) / (total * total * (total + 1.0)),
            )
        })
        .collect();
    check(
        "Dirichlet-multinomial posterior via simplex",
        seed,
        &fit,
        &moments,
    )
}

// ---------------------------------------------------------------------------
// (c) An LKJ(eta) prior alone, through `cholesky_corr`.

/// The LKJ(eta) density of `Omega = L L'` written over its Cholesky factor:
/// `det(Omega)^(eta - 1)` times the Jacobian of `L -> Omega`,
/// `prod_i L[i][i]^(k - i - 1)` for `i` from 0, up to a constant.
pub struct Lkj {
    pub k: usize,
    pub eta: f64,
}

impl Model for Lkj {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let k = self.k;
        let l = p.cholesky_corr("L", k);
        let mut lp = R::from_f64(0.0);
        for i in 1..k {
            lp += l[i * k + i].ln() * ((k - i - 1) as f64 + 2.0 * (self.eta - 1.0));
        }
        lp
    }
}

pub fn lkj(config: SamplerConfig, k: usize, eta: f64) -> Outcome {
    let seed = config.seed;
    let fit = fit_or_panic(Lkj { k, eta }, config);
    let l = fit.get("L").unwrap();
    let mut moments = Vec::new();
    // (r + 1) / 2 ~ Beta(a, a) with a = eta - 1 + k / 2, so r has mean 0 and
    // variance 1 / (2 a + 1) = 1 / (2 eta + k - 1).
    let variance = 1.0 / (2.0 * eta + k as f64 - 1.0);
    for i in 0..k {
        for j in 0..i {
            let r: Vec<Vec<f64>> = l
                .draws
                .iter()
                .map(|chain| {
                    chain
                        .iter()
                        .map(|lv| (0..=j).map(|m| lv[i * k + m] * lv[j * k + m]).sum())
                        .collect()
                })
                .collect();
            moments.push(Moment::new(format!("Omega[{i},{j}]"), r, 0.0, variance));
        }
    }
    for lv in l.draws.iter().flatten() {
        for i in 0..k {
            let norm: f64 = (0..=i).map(|m| lv[i * k + m].powi(2)).sum();
            assert!(
                (norm - 1.0).abs() < 1e-12,
                "row {i} has squared length {norm}"
            );
        }
    }
    check(
        &format!("LKJ({eta}) prior on a {k} x {k} correlation via cholesky_corr"),
        seed,
        &fit,
        &moments,
    )
}

// ---------------------------------------------------------------------------
// (d) Order statistics through `ordered` and `positive_ordered`.

/// A density on increasing vectors that is the product of `n` iid
/// densities: the joint density of their order statistics, up to `n!`.
pub struct OrderedNormals {
    pub n: usize,
}

impl Model for OrderedNormals {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let x = p.ordered("x", self.n);
        let mut lp = R::from_f64(0.0);
        for &x in &x {
            lp += x * x * -0.5;
        }
        lp
    }
}

pub struct OrderedExponentials {
    pub n: usize,
}

impl Model for OrderedExponentials {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let x = p.positive_ordered("x", self.n);
        let mut lp = R::from_f64(0.0);
        for &x in &x {
            lp -= x;
        }
        lp
    }
}

/// `E[X_(k)^power]` for the `k`-th smallest (from 1) of `n` iid standard
/// normals, by composite Simpson's rule on [-12, 12] with 24,000 intervals
/// (the integrand is smooth and below 2e-29 outside that range).
pub fn normal_order_statistic_moment(n: usize, k: usize, power: i32) -> f64 {
    let ln_coefficient =
        ln_gamma(n as f64 + 1.0) - ln_gamma(k as f64) - ln_gamma((n - k) as f64 + 1.0);
    let density = |x: f64| -> f64 {
        let lower: f64 = Real::std_normal_cdf(x);
        let upper: f64 = Real::std_normal_cdf(-x);
        let ln_phi = -0.5 * x * x - HALF_LN_TAU;
        if lower == 0.0 || upper == 0.0 {
            return 0.0;
        }
        (ln_coefficient + (k - 1) as f64 * lower.ln() + (n - k) as f64 * upper.ln() + ln_phi).exp()
    };
    let (a, b, intervals) = (-12.0, 12.0, 24_000);
    let h = (b - a) / intervals as f64;
    let mut sum = 0.0;
    for i in 0..=intervals {
        let x = a + i as f64 * h;
        let weight = if i == 0 || i == intervals {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += weight * x.powi(power) * density(x);
    }
    sum * h / 3.0
}

pub fn ordered_normals(config: SamplerConfig, n: usize) -> Outcome {
    let seed = config.seed;
    let fit = fit_or_panic(OrderedNormals { n }, config);
    let x = fit.get("x").unwrap();
    for draw in x.draws.iter().flatten() {
        assert!(draw.windows(2).all(|w| w[0] < w[1]));
    }
    let moments: Vec<Moment> = (0..n)
        .map(|i| {
            let m1 = normal_order_statistic_moment(n, i + 1, 1);
            let m2 = normal_order_statistic_moment(n, i + 1, 2);
            Moment::new(format!("x[{i}]"), x.element(i), m1, m2 - m1 * m1)
        })
        .collect();
    check(
        &format!("order statistics of {n} standard normals via ordered"),
        seed,
        &fit,
        &moments,
    )
}

pub fn ordered_exponentials(config: SamplerConfig, n: usize) -> Outcome {
    let seed = config.seed;
    let fit = fit_or_panic(OrderedExponentials { n }, config);
    let x = fit.get("x").unwrap();
    // The k-th smallest (from 1) of n iid Exponential(1) is a sum of
    // independent exponentials with rates n, n - 1, ..., n - k + 1.
    let moments: Vec<Moment> = (0..n)
        .map(|i| {
            let rates = n - i..=n;
            let mean: f64 = rates.clone().map(|j| 1.0 / j as f64).sum();
            let variance: f64 = rates.map(|j| 1.0 / (j * j) as f64).sum();
            Moment::new(format!("x[{i}]"), x.element(i), mean, variance)
        })
        .collect();
    check(
        &format!("order statistics of {n} unit exponentials via positive_ordered"),
        seed,
        &fit,
        &moments,
    )
}

// ---------------------------------------------------------------------------
// (e) Bounded, lower, upper, bounded_vector and positive_vector.

/// Independent parameters, each with a density whose moments are exact:
/// `u` flat on (-1, 3); `l - 2 ~ Exponential(1)`; `5 - w ~ Exponential(2)`;
/// each `v[i] ~ Beta(2, 3)`; each `g[i] ~ Gamma(3, rate 2)`; each
/// `n[i] ~ Normal(1, 2)`.
pub struct Bounds;

impl Model for Bounds {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let _u = p.bounded("u", -1.0, 3.0);
        let l = p.lower("l", 2.0);
        let w = p.upper("w", 5.0);
        let v = p.bounded_vector("v", 3, 0.0, 1.0);
        let g = p.positive_vector("g", 2);
        let n = p.vector("n", 2);
        let mut lp = -(l - 2.0) + (w - 5.0) * 2.0;
        for &v in &v {
            lp += v.ln() + (-v + 1.0).ln() * 2.0;
        }
        for &g in &g {
            lp += g.ln() * 2.0 - g * 2.0;
        }
        for &n in &n {
            let z = (n - 1.0) / 2.0;
            lp += z * z * -0.5;
        }
        lp
    }
}

pub fn bounds(config: SamplerConfig) -> Outcome {
    let seed = config.seed;
    let fit = fit_or_panic(Bounds, config);
    let get = |name: &str, e: usize| fit.get(name).unwrap().element(e);
    let mut moments = vec![
        Moment::new("u (flat on (-1, 3))", get("u", 0), 1.0, 16.0 / 12.0),
        Moment::new("l (2 + Exp(1))", get("l", 0), 3.0, 1.0),
        Moment::new("w (5 - Exp(2))", get("w", 0), 4.5, 0.25),
    ];
    for i in 0..3 {
        moments.push(Moment::new(
            format!("v[{i}] (Beta(2, 3))"),
            get("v", i),
            0.4,
            0.04,
        ));
    }
    for i in 0..2 {
        moments.push(Moment::new(
            format!("g[{i}] (Gamma(3, 2))"),
            get("g", i),
            1.5,
            0.75,
        ));
    }
    for i in 0..2 {
        moments.push(Moment::new(
            format!("n[{i}] (Normal(1, 2))"),
            get("n", i),
            1.0,
            4.0,
        ));
    }
    check(
        "bounded, lower, upper, bounded_vector, positive_vector, vector",
        seed,
        &fit,
        &moments,
    )
}

// ---------------------------------------------------------------------------
// (f) A von Mises-Fisher direction through `unit_vector`.

pub struct VonMisesFisher {
    pub kappa: f64,
    pub mu: [f64; 3],
}

impl Model for VonMisesFisher {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let x = p.unit_vector("x", 3);
        rustmc_core::ad::dot(&x, &self.mu) * self.kappa
    }
}

pub fn von_mises_fisher(config: SamplerConfig) -> Outcome {
    let model = VonMisesFisher {
        kappa: 3.0,
        mu: [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0],
    };
    let seed = config.seed;
    let fit = fit_or_panic(&model, config);
    let x = fit.get("x").unwrap();
    // On the 2-sphere, t = mu'x has density proportional to exp(kappa t) on
    // [-1, 1], so E t = A = coth(kappa) - 1 / kappa and
    // E[x x'] = (A / kappa) I + (1 - 3 A / kappa) mu mu'.
    let kappa = model.kappa;
    let a = 1.0 / kappa.tanh() - 1.0 / kappa;
    let t: Vec<Vec<f64>> = x
        .draws
        .iter()
        .map(|chain| {
            chain
                .iter()
                .map(|x| x.iter().zip(&model.mu).map(|(x, m)| x * m).sum())
                .collect()
        })
        .collect();
    let mut moments = vec![Moment::new("mu'x", t, a, 1.0 - 2.0 * a / kappa - a * a)];
    for (i, &m) in model.mu.iter().enumerate() {
        moments.push(Moment::new(
            format!("x[{i}]"),
            x.element(i),
            a * m,
            a / kappa + (1.0 - 3.0 * a / kappa) * m * m - a * a * m * m,
        ));
    }
    for draw in x.draws.iter().flatten() {
        let norm: f64 = draw.iter().map(|v| v * v).sum();
        assert!((norm - 1.0).abs() < 1e-12);
    }
    check(
        "von Mises-Fisher (kappa 3) via unit_vector",
        seed,
        &fit,
        &moments,
    )
}

// ---------------------------------------------------------------------------
// (g) A Wishart through `cov_matrix`, and through `cholesky_cov`.

pub const WISHART_DOF: f64 = 7.0;
pub const WISHART_SCALE: [f64; 9] = [1.0, 0.3, 0.1, 0.3, 2.0, -0.4, 0.1, -0.4, 1.5];

fn inverse3(m: &[f64; 9]) -> [f64; 9] {
    let det = det3(&m[..]);
    let c = |a: usize, b: usize, c: usize, d: usize| m[a] * m[d] - m[b] * m[c];
    [
        c(4, 5, 7, 8) / det,
        -c(1, 2, 7, 8) / det,
        c(1, 2, 4, 5) / det,
        -c(3, 5, 6, 8) / det,
        c(0, 2, 6, 8) / det,
        -c(0, 2, 3, 5) / det,
        c(3, 4, 6, 7) / det,
        -c(0, 1, 6, 7) / det,
        c(0, 1, 3, 4) / det,
    ]
}

fn det3<R: Real>(m: &[R]) -> R {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// `ln Wishart(S | nu, V)` up to a constant: `(nu - k - 1) / 2 ln det S -
/// tr(V^-1 S) / 2`, given `ln det S`.
fn wishart_kernel<R: Real>(s: &[R], ln_det: R) -> R {
    let inverse = inverse3(&WISHART_SCALE);
    ln_det * ((WISHART_DOF - 4.0) / 2.0) - rustmc_core::ad::dot(s, &inverse) * 0.5
}

pub struct WishartCov;

impl Model for WishartCov {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let s = p.cov_matrix("S", 3);
        wishart_kernel(&s, det3(&s).ln())
    }
}

/// The same Wishart, over the Cholesky factor `L` of `S`: the density of
/// `S = L L'` times the Jacobian of `L -> L L'`, `2^k prod_i L[i][i]^(k - i)`
/// for `i` from 0.
pub struct WishartCholesky;

impl Model for WishartCholesky {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let l = p.cholesky_cov("L", 3);
        let mut s = vec![R::from_f64(0.0); 9];
        for i in 0..3 {
            for j in 0..3 {
                let m = i.min(j);
                s[i * 3 + j] =
                    rustmc_core::ad::dot_rr(&l[i * 3..i * 3 + m + 1], &l[j * 3..j * 3 + m + 1]);
            }
        }
        let mut ln_det = R::from_f64(0.0);
        let mut jacobian = R::from_f64(0.0);
        for i in 0..3 {
            let ln_diagonal = l[i * 3 + i].ln();
            ln_det += ln_diagonal * 2.0;
            jacobian += ln_diagonal * (3 - i) as f64;
        }
        wishart_kernel(&s, ln_det) + jacobian
    }
}

/// `S[i][j]` draws for `i >= j`, with `E S = nu V` and
/// `Var S[i][j] = nu (V[i][j]^2 + V[i][i] V[j][j])`.
fn wishart_moments(s: impl Fn(usize, usize) -> Vec<Vec<f64>>) -> Vec<Moment> {
    let v = WISHART_SCALE;
    let nu = WISHART_DOF;
    let mut moments = Vec::new();
    for i in 0..3 {
        for j in 0..=i {
            moments.push(Moment::new(
                format!("S[{i},{j}]"),
                s(i, j),
                nu * v[i * 3 + j],
                nu * (v[i * 3 + j].powi(2) + v[i * 3 + i] * v[j * 3 + j]),
            ));
        }
    }
    moments
}

pub fn wishart_cov(config: SamplerConfig) -> Outcome {
    let seed = config.seed;
    let fit = fit_or_panic(WishartCov, config);
    let s = fit.get("S").unwrap();
    for draw in s.draws.iter().flatten() {
        for i in 0..3 {
            for j in 0..i {
                assert_eq!(draw[i * 3 + j], draw[j * 3 + i]);
            }
        }
    }
    let moments = wishart_moments(|i, j| s.element(i * 3 + j));
    check(
        "Wishart(7, V) on a 3 x 3 matrix via cov_matrix",
        seed,
        &fit,
        &moments,
    )
}

pub fn wishart_cholesky(config: SamplerConfig) -> Outcome {
    let seed = config.seed;
    let fit = fit_or_panic(WishartCholesky, config);
    let l = fit.get("L").unwrap();
    let moments = wishart_moments(|i, j| {
        l.draws
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|lv| (0..=j).map(|m| lv[i * 3 + m] * lv[j * 3 + m]).sum())
                    .collect()
            })
            .collect()
    });
    check(
        "Wishart(7, V) on a 3 x 3 matrix via cholesky_cov",
        seed,
        &fit,
        &moments,
    )
}
