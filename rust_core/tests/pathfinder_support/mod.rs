//! Targets for the Pathfinder tests (`tests/pathfinder.rs`) and the
//! validation report (`examples/pathfinder_validation.rs`): Gaussians with
//! exact moments, a logistic regression, eight schools in both
//! parameterizations, and Neal's funnel.
// Each binary uses a different part of this module.
#![allow(dead_code)]

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use rustmc_core::target::LogDensity;

/// `N(mean, diag(sd^2))`.
pub struct DiagonalGaussian {
    pub mean: Vec<f64>,
    pub sd: Vec<f64>,
}

impl DiagonalGaussian {
    /// `n` coordinates with means `i / 10 - 2` and standard deviations
    /// spread log-uniformly over `[0.1, 10]`.
    pub fn spread(n: usize) -> Self {
        Self {
            mean: (0..n).map(|i| i as f64 / 10.0 - 2.0).collect(),
            sd: (0..n)
                .map(|i| 10f64.powf(-1.0 + 2.0 * i as f64 / (n.max(2) - 1) as f64))
                .collect(),
        }
    }

    pub fn covariance(&self) -> Vec<f64> {
        let n = self.sd.len();
        let mut cov = vec![0.0; n * n];
        for i in 0..n {
            cov[i * n + i] = self.sd[i] * self.sd[i];
        }
        cov
    }
}

impl LogDensity for DiagonalGaussian {
    fn dimension(&self) -> usize {
        self.mean.len()
    }
    fn log_density_gradient(&self, x: &[f64], g: &mut [f64]) -> Result<f64, String> {
        let mut lp = 0.0;
        for i in 0..x.len() {
            let z = (x[i] - self.mean[i]) / self.sd[i];
            g[i] = -z / self.sd[i];
            lp -= 0.5 * z * z;
        }
        Ok(lp)
    }
}

/// `N(mean, Sigma)` with a dense covariance, given by its precision.
pub struct CorrelatedGaussian {
    pub mean: Vec<f64>,
    pub cov: Vec<f64>,
    precision: Vec<f64>,
}

impl CorrelatedGaussian {
    /// An AR(1)-correlated covariance, `Sigma_ij = s_i s_j rho^|i - j|`,
    /// with scales `s` spread over `[0.5, 3]`: strongly correlated
    /// neighbours and a tridiagonal precision.
    pub fn ar1(n: usize, rho: f64) -> Self {
        let scale: Vec<f64> = (0..n)
            .map(|i| 0.5 + 2.5 * i as f64 / (n.max(2) - 1) as f64)
            .collect();
        let mut cov = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                cov[i * n + j] = scale[i] * scale[j] * rho.powi((i as i32 - j as i32).abs());
            }
        }
        // AR(1) correlation inverse: tridiagonal.
        let c = 1.0 / (1.0 - rho * rho);
        let mut precision = vec![0.0; n * n];
        for i in 0..n {
            let diag = if i == 0 || i == n - 1 {
                c
            } else {
                c * (1.0 + rho * rho)
            };
            precision[i * n + i] = diag / (scale[i] * scale[i]);
            if i + 1 < n {
                let off = -rho * c / (scale[i] * scale[i + 1]);
                precision[i * n + i + 1] = off;
                precision[(i + 1) * n + i] = off;
            }
        }
        Self {
            mean: (0..n).map(|i| ((i as f64) * 0.7).sin() * 3.0).collect(),
            cov,
            precision,
        }
    }

    /// A random dense covariance `A A' / n + 0.1 I` from a seeded `A`.
    pub fn random(n: usize, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let a: Vec<f64> = (0..n * n)
            .map(|_| rng.sample::<f64, _>(StandardNormal))
            .collect();
        let mut cov = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                cov[i * n + j] =
                    (0..n).map(|k| a[i * n + k] * a[j * n + k]).sum::<f64>() / n as f64;
            }
            cov[i * n + i] += 0.1;
        }
        let precision = invert_spd(&cov, n);
        Self {
            mean: (0..n).map(|i| i as f64 * 0.05 - 1.0).collect(),
            cov,
            precision,
        }
    }
}

impl LogDensity for CorrelatedGaussian {
    fn dimension(&self) -> usize {
        self.mean.len()
    }
    fn log_density_gradient(&self, x: &[f64], g: &mut [f64]) -> Result<f64, String> {
        let n = x.len();
        let d: Vec<f64> = x.iter().zip(&self.mean).map(|(a, b)| a - b).collect();
        let mut lp = 0.0;
        for i in 0..n {
            let pd: f64 = (0..n).map(|j| self.precision[i * n + j] * d[j]).sum();
            g[i] = -pd;
            lp -= 0.5 * d[i] * pd;
        }
        Ok(lp)
    }
}

/// A named Gaussian target with its exact mean and row-major covariance.
pub type GaussianCase = (String, Box<dyn LogDensity>, Vec<f64>, Vec<f64>);

/// Inverse of a symmetric positive definite matrix by Gauss-Jordan.
pub fn invert_spd(a: &[f64], n: usize) -> Vec<f64> {
    let mut m = a.to_vec();
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        inv[i * n + i] = 1.0;
    }
    for col in 0..n {
        let pivot = m[col * n + col];
        for j in 0..n {
            m[col * n + j] /= pivot;
            inv[col * n + j] /= pivot;
        }
        for row in 0..n {
            if row != col {
                let factor = m[row * n + col];
                for j in 0..n {
                    m[row * n + j] -= factor * m[col * n + j];
                    inv[row * n + j] -= factor * inv[col * n + j];
                }
            }
        }
    }
    inv
}

/// Bayesian logistic regression with `Normal(0, 2.5)` priors on an
/// intercept and `p` slopes, on data simulated from a fixed seed.
pub struct LogisticRegression {
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
}

impl LogisticRegression {
    pub fn simulated(n: usize, p: usize, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let beta: Vec<f64> = (0..=p)
            .map(|j| [0.5, 1.0, -1.5, 0.75, -0.5, 2.0][j % 6])
            .collect();
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let row: Vec<f64> = (0..p)
                .map(|_| rng.sample::<f64, _>(StandardNormal))
                .collect();
            let eta = beta[0] + row.iter().zip(&beta[1..]).map(|(a, b)| a * b).sum::<f64>();
            let prob = 1.0 / (1.0 + (-eta).exp());
            y.push(f64::from(u8::from(rng.gen::<f64>() < prob)));
            x.push(row);
        }
        Self { x, y }
    }
}

impl LogDensity for LogisticRegression {
    fn dimension(&self) -> usize {
        self.x[0].len() + 1
    }
    fn parameter_names(&self) -> Vec<String> {
        std::iter::once("alpha".to_string())
            .chain((0..self.x[0].len()).map(|j| format!("beta[{j}]")))
            .collect()
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        let prior_var = 2.5f64 * 2.5;
        let mut lp = 0.0;
        for j in 0..q.len() {
            lp -= 0.5 * q[j] * q[j] / prior_var;
            g[j] = -q[j] / prior_var;
        }
        for (row, &yi) in self.x.iter().zip(&self.y) {
            let eta = q[0] + row.iter().zip(&q[1..]).map(|(a, b)| a * b).sum::<f64>();
            // log sigmoid(eta) and log sigmoid(-eta), stably.
            let log1pexp = if eta > 0.0 {
                eta + (-eta).exp().ln_1p()
            } else {
                eta.exp().ln_1p()
            };
            lp += yi * eta - log1pexp;
            let residual = yi - 1.0 / (1.0 + (-eta).exp());
            g[0] += residual;
            for (gj, xj) in g[1..].iter_mut().zip(row) {
                *gj += residual * xj;
            }
        }
        Ok(lp)
    }
}

/// The eight schools data (Rubin 1981).
pub const SCHOOLS_Y: [f64; 8] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
pub const SCHOOLS_SIGMA: [f64; 8] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];

/// Eight schools, `mu ~ N(0, 5)`, `tau ~ HalfCauchy(0, 5)`,
/// `theta_j ~ N(mu, tau)`, `y_j ~ N(theta_j, sigma_j)`, sampled as
/// `(mu, log tau, theta)` (centered) or `(mu, log tau, eta)` with
/// `theta = mu + tau eta` (non-centered). Coordinates `0` and `1` are the
/// same quantities in both.
pub struct EightSchools {
    pub centered: bool,
}

impl EightSchools {
    /// `theta` from an unconstrained position, for comparing the two
    /// parameterizations.
    pub fn theta(&self, q: &[f64]) -> Vec<f64> {
        if self.centered {
            q[2..].to_vec()
        } else {
            let tau = q[1].exp();
            q[2..].iter().map(|eta| q[0] + tau * eta).collect()
        }
    }
}

impl LogDensity for EightSchools {
    fn dimension(&self) -> usize {
        10
    }
    fn parameter_names(&self) -> Vec<String> {
        let inner = if self.centered { "theta" } else { "eta" };
        ["mu".to_string(), "log_tau".to_string()]
            .into_iter()
            .chain((0..8).map(|j| format!("{inner}[{j}]")))
            .collect()
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        let (mu, log_tau) = (q[0], q[1]);
        let tau = log_tau.exp();
        g.iter_mut().for_each(|v| *v = 0.0);
        // mu ~ N(0, 5).
        let mut lp = -0.5 * mu * mu / 25.0;
        g[0] = -mu / 25.0;
        // tau ~ HalfCauchy(0, 5) plus the log Jacobian log tau.
        lp += -(1.0 + (tau / 5.0).powi(2)).ln() + log_tau;
        g[1] = -2.0 * (tau / 5.0).powi(2) / (1.0 + (tau / 5.0).powi(2)) + 1.0;
        for j in 0..8 {
            let s2 = SCHOOLS_SIGMA[j] * SCHOOLS_SIGMA[j];
            if self.centered {
                let theta = q[2 + j];
                let z = (theta - mu) / tau;
                lp += -0.5 * z * z - log_tau;
                g[0] += z / tau;
                g[1] += z * z - 1.0;
                g[2 + j] += -z / tau;
                lp += -0.5 * (SCHOOLS_Y[j] - theta).powi(2) / s2;
                g[2 + j] += (SCHOOLS_Y[j] - theta) / s2;
            } else {
                let eta = q[2 + j];
                let theta = mu + tau * eta;
                lp += -0.5 * eta * eta;
                g[2 + j] += -eta;
                let r = (SCHOOLS_Y[j] - theta) / s2;
                lp += -0.5 * (SCHOOLS_Y[j] - theta).powi(2) / s2;
                g[0] += r;
                g[1] += r * tau * eta;
                g[2 + j] += r * tau;
            }
        }
        Ok(lp)
    }
}

/// Neal's funnel in `1 + k` dimensions: `v ~ N(0, 3)`,
/// `x_i ~ N(0, exp(v / 2))`.
pub struct Funnel {
    pub k: usize,
}

impl LogDensity for Funnel {
    fn dimension(&self) -> usize {
        self.k + 1
    }
    fn log_density_gradient(&self, q: &[f64], g: &mut [f64]) -> Result<f64, String> {
        let v = q[0];
        let mut lp = -v * v / 18.0;
        g[0] = -v / 9.0;
        let precision = (-v).exp();
        for i in 1..=self.k {
            lp += -0.5 * q[i] * q[i] * precision - 0.5 * v;
            g[0] += 0.5 * q[i] * q[i] * precision - 0.5;
            g[i] = -q[i] * precision;
        }
        Ok(lp)
    }
}

/// Finite-difference check of a target's gradient at `q`.
pub fn check_gradient(target: &impl LogDensity, q: &[f64]) {
    let n = q.len();
    let mut g = vec![0.0; n];
    target.log_density_gradient(q, &mut g).unwrap();
    for i in 0..n {
        let h = 1e-6 * (1.0 + q[i].abs());
        let mut up = q.to_vec();
        let mut down = q.to_vec();
        up[i] += h;
        down[i] -= h;
        let mut scratch = vec![0.0; n];
        let fd = (target.log_density_gradient(&up, &mut scratch).unwrap()
            - target.log_density_gradient(&down, &mut scratch).unwrap())
            / (2.0 * h);
        assert!(
            (fd - g[i]).abs() < 1e-5 * (1.0 + g[i].abs()),
            "coordinate {i}: analytic {} vs finite difference {fd}",
            g[i]
        );
    }
}
