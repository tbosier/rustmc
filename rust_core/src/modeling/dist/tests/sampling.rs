//! Seeded draws against exact moments and distribution functions.
//!
//! Each test draws `N` values from one seed. The mean is held to the exact
//! mean within `Z` Monte Carlo standard errors, the MCSE being
//! `sd(draws) / sqrt(N)` since the draws are independent. The variance is
//! held the same way through the squared deviations from the exact mean,
//! whose expectation is exactly the variance and whose MCSE is
//! `sd((x - mean)^2) / sqrt(N)` (the exactness gate's construction); the
//! parameters are chosen so the fourth moment exists and that MCSE means
//! something. Where the distribution function is available, the
//! Kolmogorov-Smirnov distance is held below `KS_CRITICAL / sqrt(N)`.
//!
//! With `Z = 4.5` a correct sampler fails a moment check with probability
//! about 7e-6, and the KS bound 1.95 is the 0.1% critical value of the
//! Kolmogorov distribution. The seeds are fixed, so a pass is
//! reproducible; the bounds say how unlikely a pass would be by luck if a
//! draw were wrong by more than a few MCSE.

use super::super::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const N: usize = 200_000;
const Z: f64 = 4.5;
const KS_CRITICAL: f64 = 1.95;

fn draws(seed: u64, mut draw: impl FnMut(&mut ChaCha8Rng) -> Result<f64, String>) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..N).map(|_| draw(&mut rng).unwrap()).collect()
}

fn mean_and_sd(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

/// Standardized errors of the mean and variance, in MCSEs.
fn moment_z(values: &[f64], mean: f64, variance: f64) -> (f64, f64) {
    let (m, sd) = mean_and_sd(values);
    let n = values.len() as f64;
    let squared: Vec<f64> = values.iter().map(|v| (v - mean).powi(2)).collect();
    let (ms, sds) = mean_and_sd(&squared);
    (
        (m - mean) / (sd / n.sqrt()),
        (ms - variance) / (sds / n.sqrt()),
    )
}

fn check_moments(name: &str, values: &[f64], mean: f64, variance: f64) {
    let (zm, zv) = moment_z(values, mean, variance);
    println!("{name}: mean error {zm:+.2} MCSE, variance error {zv:+.2} MCSE");
    assert!(zm.abs() < Z, "{name}: mean is {zm:.2} MCSE from {mean}");
    assert!(
        zv.abs() < Z,
        "{name}: variance is {zv:.2} MCSE from {variance}"
    );
}

/// The Kolmogorov-Smirnov distance of `values` from the distribution whose
/// log distribution function is `lcdf`, times `sqrt(N)`.
fn ks_statistic(values: &[f64], lcdf: impl Fn(f64) -> f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len() as f64;
    let mut d: f64 = 0.0;
    for (i, &x) in sorted.iter().enumerate() {
        let f = lcdf(x).exp();
        // f64::max would drop a NaN and let a broken lcdf pass.
        assert!((0.0..=1.0).contains(&f), "distribution function {f} at {x}");
        d = d
            .max((f - i as f64 / n).abs())
            .max(((i + 1) as f64 / n - f).abs());
    }
    d * n.sqrt()
}

/// All-NaN draws (or a NaN distribution function) must not pass: the
/// running maximum of the distances would skip every NaN and report 0.
#[test]
#[should_panic(expected = "distribution function NaN")]
fn ks_statistic_rejects_nan_draws() {
    ks_statistic(&[f64::NAN; 10], |v| {
        super::cauchy_lcdf::<f64>(&[v, 0.5, 3.0])
    });
}

fn check_ks(name: &str, values: &[f64], lcdf: impl Fn(f64) -> f64) {
    let k = ks_statistic(values, lcdf);
    println!("{name}: sqrt(N) KS distance {k:.3}");
    assert!(
        k < KS_CRITICAL,
        "{name}: sqrt(N) KS distance {k:.3} >= {KS_CRITICAL}"
    );
}

#[test]
fn normal_draws() {
    let x = draws(1, |r| Normal::sample(1.5, 2.0, r));
    check_moments("Normal", &x, 1.5, 4.0);
    check_ks("Normal", &x, |v| super::normal_lcdf::<f64>(&[v, 1.5, 2.0]));
}

#[test]
fn student_t_draws() {
    // nu = 10: the fourth moment exists.
    let nu: f64 = 10.0;
    let x = draws(2, |r| StudentT::sample(nu, -1.0, 0.5, r));
    check_moments("StudentT", &x, -1.0, 0.25 * nu / (nu - 2.0));
    check_ks("StudentT(10)", &x, |v| {
        super::student_t_lcdf::<f64>(&[v, nu, -1.0, 0.5])
    });
    // nu = 2.5 has no fourth moment, so only the distribution function.
    let x = draws(23, |r| StudentT::sample(2.5, 0.5, 2.0, r));
    check_ks("StudentT(2.5)", &x, |v| {
        super::student_t_lcdf::<f64>(&[v, 2.5, 0.5, 2.0])
    });
}

#[test]
fn cauchy_draws() {
    let x = draws(3, |r| Cauchy::sample(0.5, 3.0, r));
    check_ks("Cauchy", &x, |v| super::cauchy_lcdf::<f64>(&[v, 0.5, 3.0]));
}

#[test]
fn laplace_draws() {
    let x = draws(4, |r| Laplace::sample(-2.0, 1.5, r));
    check_moments("Laplace", &x, -2.0, 2.0 * 1.5 * 1.5);
    check_ks("Laplace", &x, |v| {
        super::laplace_lcdf::<f64>(&[v, -2.0, 1.5])
    });
}

#[test]
fn logistic_draws() {
    let x = draws(5, |r| Logistic::sample(0.7, 1.2, r));
    let pi2 = std::f64::consts::PI.powi(2);
    check_moments("Logistic", &x, 0.7, 1.2 * 1.2 * pi2 / 3.0);
    check_ks("Logistic", &x, |v| {
        super::logistic_lcdf::<f64>(&[v, 0.7, 1.2])
    });
}

#[test]
fn gumbel_draws() {
    let x = draws(6, |r| Gumbel::sample(1.0, 2.0, r));
    let euler = 0.577_215_664_901_532_9;
    let pi2 = std::f64::consts::PI.powi(2);
    check_moments("Gumbel", &x, 1.0 + 2.0 * euler, pi2 / 6.0 * 4.0);
    check_ks("Gumbel", &x, |v| super::gumbel_lcdf::<f64>(&[v, 1.0, 2.0]));
}

#[test]
fn skew_normal_draws() {
    for (seed, alpha) in [(7, 3.0), (8, -0.8), (9, 0.0)] {
        let (xi, omega): (f64, f64) = (0.5, 2.0);
        let x = draws(seed, |r| SkewNormal::sample(xi, omega, alpha, r));
        let delta = alpha / (1.0f64 + alpha * alpha).sqrt();
        let mean = xi + omega * delta * (2.0 / std::f64::consts::PI).sqrt();
        let variance = omega * omega * (1.0 - 2.0 * delta * delta / std::f64::consts::PI);
        check_moments(&format!("SkewNormal alpha {alpha}"), &x, mean, variance);
    }
}

#[test]
fn half_normal_draws() {
    let x = draws(10, |r| HalfNormal::sample(2.0, r));
    check_moments(
        "HalfNormal",
        &x,
        2.0 * (2.0 / std::f64::consts::PI).sqrt(),
        4.0 * (1.0 - 2.0 / std::f64::consts::PI),
    );
    check_ks("HalfNormal", &x, |v| {
        super::half_normal_lcdf::<f64>(&[v, 2.0])
    });
}

#[test]
fn half_cauchy_draws() {
    let x = draws(11, |r| HalfCauchy::sample(0.7, r));
    check_ks("HalfCauchy", &x, |v| {
        super::half_cauchy_lcdf::<f64>(&[v, 0.7])
    });
}

#[test]
fn half_student_t_draws() {
    // E|T| = 2 sqrt(nu) Γ((nu+1)/2) / (sqrt(pi) (nu - 1) Γ(nu/2)), E T² = nu / (nu - 2).
    let (nu, sigma): (f64, f64) = (10.0, 1.5);
    let x = draws(12, |r| HalfStudentT::sample(nu, sigma, r));
    let ln_ratio = special::ln_gamma(0.5 * (nu + 1.0)) - special::ln_gamma(0.5 * nu);
    let abs_mean = 2.0 * nu.sqrt() * ln_ratio.exp() / (std::f64::consts::PI.sqrt() * (nu - 1.0));
    let mean = sigma * abs_mean;
    let variance = sigma * sigma * (nu / (nu - 2.0) - abs_mean * abs_mean);
    check_moments("HalfStudentT", &x, mean, variance);
    check_ks("HalfStudentT(10)", &x, |v| {
        super::half_student_t_lcdf::<f64>(&[v, nu, sigma])
    });
    let x = draws(24, |r| HalfStudentT::sample(1.5, 0.7, r));
    check_ks("HalfStudentT(1.5)", &x, |v| {
        super::half_student_t_lcdf::<f64>(&[v, 1.5, 0.7])
    });
}

#[test]
fn exponential_draws() {
    let x = draws(13, |r| Exponential::sample(2.5, r));
    check_moments("Exponential", &x, 0.4, 0.16);
    check_ks("Exponential", &x, |v| {
        super::exponential_lcdf::<f64>(&[v, 2.5])
    });
}

#[test]
fn gamma_draws() {
    for (seed, alpha, beta) in [(14, 2.5, 3.0), (15, 0.3, 0.5), (16, 40.0, 2.0)] {
        let x = draws(seed, |r| Gamma::sample(alpha, beta, r));
        check_moments(
            &format!("Gamma({alpha}, {beta})"),
            &x,
            alpha / beta,
            alpha / (beta * beta),
        );
        check_ks(&format!("Gamma({alpha}, {beta})"), &x, |v| {
            super::gamma_lcdf::<f64>(&[v, alpha, beta])
        });
    }
}

#[test]
fn inverse_gamma_draws() {
    // alpha > 4, so the fourth moment exists.
    let (alpha, beta): (f64, f64) = (6.5, 2.0);
    let x = draws(17, |r| InverseGamma::sample(alpha, beta, r));
    let mean = beta / (alpha - 1.0);
    check_moments("InverseGamma", &x, mean, mean * mean / (alpha - 2.0));
    check_ks("InverseGamma(6.5, 2)", &x, |v| {
        super::inverse_gamma_lcdf::<f64>(&[v, alpha, beta])
    });
    // alpha = 1.5 has no variance, so only the distribution function.
    let x = draws(25, |r| InverseGamma::sample(1.5, 0.8, r));
    check_ks("InverseGamma(1.5, 0.8)", &x, |v| {
        super::inverse_gamma_lcdf::<f64>(&[v, 1.5, 0.8])
    });
}

#[test]
fn weibull_draws() {
    let (alpha, sigma): (f64, f64) = (1.7, 2.0);
    let x = draws(18, |r| Weibull::sample(alpha, sigma, r));
    let g1 = special::ln_gamma(1.0 + 1.0 / alpha).exp();
    let g2 = special::ln_gamma(1.0 + 2.0 / alpha).exp();
    check_moments("Weibull", &x, sigma * g1, sigma * sigma * (g2 - g1 * g1));
    check_ks("Weibull", &x, |v| {
        super::weibull_lcdf::<f64>(&[v, alpha, sigma])
    });
}

#[test]
fn lognormal_draws() {
    let (mu, sigma): (f64, f64) = (0.3, 0.4);
    let x = draws(19, |r| LogNormal::sample(mu, sigma, r));
    let s2 = sigma * sigma;
    check_moments(
        "LogNormal",
        &x,
        (mu + 0.5 * s2).exp(),
        s2.exp_m1() * (2.0 * mu + s2).exp(),
    );
    check_ks("LogNormal", &x, |v| {
        super::lognormal_lcdf::<f64>(&[v, mu, sigma])
    });
}

#[test]
fn beta_draws() {
    for (seed, a, b) in [(20, 2.0, 5.0), (21, 0.3, 0.6), (22, 50.0, 20.0)] {
        let x = draws(seed, |r| Beta::sample(a, b, r));
        let mean = a / (a + b);
        check_moments(
            &format!("Beta({a}, {b})"),
            &x,
            mean,
            mean * (1.0 - mean) / (a + b + 1.0),
        );
        check_ks(&format!("Beta({a}, {b})"), &x, |v| {
            super::beta_lcdf::<f64>(&[v, a, b])
        });
    }
}

#[test]
fn uniform_draws() {
    let x = draws(23, |r| Uniform::sample(-1.0, 3.0, r));
    check_moments("Uniform", &x, 1.0, 16.0 / 12.0);
    check_ks("Uniform", &x, |v| {
        super::uniform_lcdf::<f64>(&[v, -1.0, 3.0])
    });
}

#[test]
fn draws_are_deterministic_per_seed() {
    let a = draws(99, |r| Gamma::sample(0.7, 1.3, r));
    let b = draws(99, |r| Gamma::sample(0.7, 1.3, r));
    assert_eq!(a, b);
    let c = draws(100, |r| Gamma::sample(0.7, 1.3, r));
    assert_ne!(a, c);
}

#[test]
fn invalid_parameters_are_errors() {
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    assert!(Normal::sample(0.0, 0.0, &mut rng).is_err());
    assert!(Gamma::sample(-1.0, 1.0, &mut rng).is_err());
    assert!(Uniform::sample(1.0, 1.0, &mut rng).is_err());
    assert!(StudentT::sample(f64::NAN, 0.0, 1.0, &mut rng).is_err());
    let message = Beta::sample(1.0, -2.0, &mut rng).unwrap_err();
    assert!(
        message.contains("Beta::sample") && message.contains("beta"),
        "{message}"
    );
}
