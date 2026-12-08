//! The normal approximation Pathfinder forms at one point of the L-BFGS path.
//!
//! Zhang, Carpenter, Gelman and Vehtari (2022), section II.3 to II.5 and
//! Algorithm 4. With `S` and `Z` the last `m` accepted position and gradient
//! updates (`Z` of `-log p`), `E` the upper triangle of `S' Z`, `eta` its
//! diagonal and `alpha` the diagonal estimate of the inverse Hessian, the
//! covariance is the L-BFGS inverse Hessian in Byrd, Nocedal and Schnabel's
//! (1994) compact form,
//!
//! ```text
//! Sigma = diag(alpha) + beta gamma beta',
//! beta  = [diag(alpha) Z, S],
//! gamma = [[0, -E^-1], [-E^-T, E^-T (diag(eta) + Z' diag(alpha) Z) E^-1]],
//! ```
//!
//! and the mean is the Newton step `theta + Sigma grad log p(theta)`.
//!
//! When `2m < N` the covariance is never formed: with the thin QR
//! factorization `Q R = diag(alpha)^-1/2 beta` and the Cholesky factor `L` of
//! `I + R gamma R'`, a draw is
//! `mu + diag(alpha)^1/2 (Q (L - I) Q' u + u)` for standard normal `u`, and
//! `log |Sigma| = sum log alpha + 2 log |L|` (eq. II.5 and II.6). This costs
//! `O(N m^2 + m^3)` to build and `O(N m)` per draw. When `2m >= N`, as in
//! Stan's `taylor_approximation_dense`, the `N x N` covariance is formed and
//! Cholesky-factored instead.

use std::f64::consts::PI;

/// A multivariate normal approximation `N(mean, Sigma)` in unconstrained
/// coordinates.
#[derive(Debug, Clone)]
pub struct GaussianApproximation {
    /// The approximation's mean.
    pub mean: Vec<f64>,
    log_det: f64,
    factor: Factor,
}

#[derive(Debug, Clone)]
enum Factor {
    /// Lower Cholesky factor of `Sigma`, `N x N` row-major.
    Dense { lower: Vec<f64> },
    /// The diagonal-plus-low-rank factorization: `sqrt(alpha)`, `Q` (`N x k`
    /// row-major) and `L` (`k x k` row-major, lower), `k = 2m`.
    LowRank {
        sqrt_alpha: Vec<f64>,
        q: Vec<f64>,
        l: Vec<f64>,
        k: usize,
    },
}

impl GaussianApproximation {
    /// Build the approximation at `theta`, where the gradient of `log p` is
    /// `grad_log_p`, from the inverse Hessian diagonal `alpha` and the
    /// accepted `(s, z)` pairs, oldest first, `z` being the change in the
    /// gradient of `-log p`.
    ///
    /// Returns `None` when the pieces do not define a normal distribution: a
    /// non-positive or non-finite `alpha`, a pair without positive curvature,
    /// a covariance that is not positive definite, or a non-finite result.
    pub(crate) fn new(
        theta: &[f64],
        grad_log_p: &[f64],
        alpha: &[f64],
        pairs: &[(Vec<f64>, Vec<f64>)],
    ) -> Option<Self> {
        let n = theta.len();
        if alpha.iter().any(|a| !(a.is_finite() && *a > 0.0)) {
            return None;
        }
        let m = pairs.len();
        // E: upper triangle of S'Z. Its diagonal must be positive.
        let mut e = vec![0.0; m * m];
        for i in 0..m {
            for j in i..m {
                e[i * m + j] = dot(&pairs[i].0, &pairs[j].1);
            }
        }
        if (0..m).any(|i| !(e[i * m + i].is_finite() && e[i * m + i] > 0.0)) {
            return None;
        }
        let e_inv = upper_triangular_inverse(&e, m);
        // Z' diag(alpha) Z + diag(eta).
        let mut middle = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                let mut sum = 0.0;
                for r in 0..n {
                    sum += pairs[i].1[r] * alpha[r] * pairs[j].1[r];
                }
                middle[i * m + j] = sum;
            }
            middle[i * m + i] += e[i * m + i];
        }
        // gamma, 2m x 2m.
        let k = 2 * m;
        let mut gamma = vec![0.0; k * k];
        let lower_right = matmul(
            &transpose(&e_inv, m, m),
            m,
            m,
            &matmul(&middle, m, m, &e_inv, m),
            m,
        );
        for i in 0..m {
            for j in 0..m {
                gamma[i * k + (m + j)] = -e_inv[i * m + j];
                gamma[(m + j) * k + i] = -e_inv[i * m + j];
                gamma[(m + i) * k + (m + j)] = lower_right[i * m + j];
            }
        }
        // beta, N x 2m row-major.
        let mut beta = vec![0.0; n * k];
        for r in 0..n {
            for j in 0..m {
                beta[r * k + j] = alpha[r] * pairs[j].1[r];
                beta[r * k + m + j] = pairs[j].0[r];
            }
        }
        // mean = theta + alpha * grad + beta gamma beta' grad.
        let bt_grad: Vec<f64> = (0..k)
            .map(|j| (0..n).map(|r| beta[r * k + j] * grad_log_p[r]).sum())
            .collect();
        let g_bt_grad: Vec<f64> = (0..k)
            .map(|i| (0..k).map(|j| gamma[i * k + j] * bt_grad[j]).sum())
            .collect();
        let mean: Vec<f64> = (0..n)
            .map(|r| {
                theta[r]
                    + alpha[r] * grad_log_p[r]
                    + (0..k).map(|j| beta[r * k + j] * g_bt_grad[j]).sum::<f64>()
            })
            .collect();

        let approximation = if k >= n {
            // Form Sigma = diag(alpha) + beta gamma beta' and factor it.
            let bg = matmul(&beta, n, k, &gamma, k);
            let mut sigma = matmul(&bg, n, k, &transpose(&beta, n, k), n);
            for r in 0..n {
                sigma[r * n + r] += alpha[r];
            }
            symmetrize(&mut sigma, n);
            let lower = cholesky(&sigma, n)?;
            let log_det = 2.0 * (0..n).map(|i| lower[i * n + i].ln()).sum::<f64>();
            Self {
                mean,
                log_det,
                factor: Factor::Dense { lower },
            }
        } else {
            let sqrt_alpha: Vec<f64> = alpha.iter().map(|a| a.sqrt()).collect();
            let mut w = beta;
            for r in 0..n {
                for j in 0..k {
                    w[r * k + j] /= sqrt_alpha[r];
                }
            }
            let (q, r) = thin_qr(&w, n, k);
            // I + R gamma R'.
            let rg = matmul(&r, k, k, &gamma, k);
            let mut inner = matmul(&rg, k, k, &transpose(&r, k, k), k);
            for i in 0..k {
                inner[i * k + i] += 1.0;
            }
            symmetrize(&mut inner, k);
            let l = cholesky(&inner, k)?;
            let log_det = alpha.iter().map(|a| a.ln()).sum::<f64>()
                + 2.0 * (0..k).map(|i| l[i * k + i].ln()).sum::<f64>();
            Self {
                mean,
                log_det,
                factor: Factor::LowRank {
                    sqrt_alpha,
                    q,
                    l,
                    k,
                },
            }
        };
        let finite = approximation.mean.iter().all(|v| v.is_finite())
            && approximation.log_det.is_finite()
            && match &approximation.factor {
                Factor::Dense { lower } => lower.iter().all(|v| v.is_finite()),
                Factor::LowRank { q, l, .. } => q.iter().chain(l).all(|v| v.is_finite()),
            };
        finite.then_some(approximation)
    }

    pub fn dimension(&self) -> usize {
        self.mean.len()
    }

    /// `log |Sigma|`.
    pub fn log_det_covariance(&self) -> f64 {
        self.log_det
    }

    /// Whether the covariance was formed and factored directly (`2m >= N`)
    /// rather than kept in diagonal-plus-low-rank form.
    pub fn is_dense(&self) -> bool {
        matches!(self.factor, Factor::Dense { .. })
    }

    /// Map a standard normal vector `u` to a draw `mean + T u`, where
    /// `T T' = Sigma`, and return the draw's log density under the
    /// approximation.
    ///
    /// # Panics
    ///
    /// If `u` or `out` does not have [`Self::dimension`] elements.
    pub fn transform(&self, u: &[f64], out: &mut [f64]) -> f64 {
        let n = self.mean.len();
        assert!(
            u.len() == n && out.len() == n,
            "transform needs vectors of the approximation's dimension {n}"
        );
        match &self.factor {
            Factor::Dense { lower } => {
                for i in 0..n {
                    let row = &lower[i * n..i * n + i + 1];
                    out[i] = self.mean[i] + dot(row, &u[..=i]);
                }
            }
            Factor::LowRank {
                sqrt_alpha,
                q,
                l,
                k,
            } => {
                let k = *k;
                let mut v = vec![0.0; k];
                for (r, &ur) in u.iter().enumerate() {
                    for (j, vj) in v.iter_mut().enumerate() {
                        *vj += q[r * k + j] * ur;
                    }
                }
                // (L - I) v.
                let w: Vec<f64> = (0..k)
                    .map(|i| dot(&l[i * k..i * k + i + 1], &v[..=i]) - v[i])
                    .collect();
                for r in 0..n {
                    let t = dot(&q[r * k..(r + 1) * k], &w) + u[r];
                    out[r] = self.mean[r] + sqrt_alpha[r] * t;
                }
            }
        }
        -0.5 * (self.log_det + dot(u, u) + n as f64 * (2.0 * PI).ln())
    }

    /// The approximation's log density at `x`. [`Self::transform`] returns
    /// the density at the exact `mean + T u`; this evaluates the point as
    /// stored, so points that round to the same coordinates get the same
    /// value. Costs what a draw costs.
    ///
    /// # Panics
    ///
    /// If `x` does not have [`Self::dimension`] elements.
    pub fn log_density(&self, x: &[f64]) -> f64 {
        let n = self.mean.len();
        assert!(
            x.len() == n,
            "log_density needs a point of the approximation's dimension {n}"
        );
        let d: Vec<f64> = x.iter().zip(&self.mean).map(|(a, b)| a - b).collect();
        // u = T^-1 (x - mean).
        let u: Vec<f64> = match &self.factor {
            Factor::Dense { lower } => forward_substitute(lower, n, &d),
            Factor::LowRank {
                sqrt_alpha,
                q,
                l,
                k,
            } => {
                // T = diag(sqrt alpha) (I + Q (L - I) Q'), and with Q's
                // orthonormal columns (I + Q (L - I) Q')^-1 = I + Q (L^-1 - I) Q'.
                let k = *k;
                let y: Vec<f64> = d.iter().zip(sqrt_alpha).map(|(d, s)| d / s).collect();
                let mut v = vec![0.0; k];
                for (r, &yr) in y.iter().enumerate() {
                    for (j, vj) in v.iter_mut().enumerate() {
                        *vj += q[r * k + j] * yr;
                    }
                }
                let w = forward_substitute(l, k, &v);
                let change: Vec<f64> = w.iter().zip(&v).map(|(a, b)| a - b).collect();
                (0..n)
                    .map(|r| y[r] + dot(&q[r * k..(r + 1) * k], &change))
                    .collect()
            }
        };
        -0.5 * (self.log_det + dot(&u, &u) + n as f64 * (2.0 * PI).ln())
    }

    /// The covariance `Sigma`, `N x N` row-major. Costs `O(N^2 m)`; meant for
    /// inspection and tests, not for sampling.
    pub fn covariance(&self) -> Vec<f64> {
        let n = self.mean.len();
        match &self.factor {
            Factor::Dense { lower } => matmul(lower, n, n, &transpose(lower, n, n), n),
            Factor::LowRank {
                sqrt_alpha,
                q,
                l,
                k,
            } => {
                let k = *k;
                let mut middle = matmul(l, k, k, &transpose(l, k, k), k);
                for i in 0..k {
                    middle[i * k + i] -= 1.0;
                }
                let qm = matmul(q, n, k, &middle, k);
                let mut sigma = matmul(&qm, n, k, &transpose(q, n, k), n);
                for i in 0..n {
                    sigma[i * n + i] += 1.0;
                    for j in 0..n {
                        sigma[i * n + j] *= sqrt_alpha[i] * sqrt_alpha[j];
                    }
                }
                sigma
            }
        }
    }
}

/// Solve `L x = b` for lower triangular `n x n` row-major `L`.
fn forward_substitute(l: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in 0..n {
        x[i] = (b[i] - dot(&l[i * n..i * n + i], &x[..i])) / l[i * n + i];
    }
    x
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `A B` for row-major `A` (`rows x inner`) and `B` (`inner x cols`).
fn matmul(a: &[f64], rows: usize, inner: usize, b: &[f64], cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for i in 0..rows {
        for p in 0..inner {
            let a_ip = a[i * inner + p];
            if a_ip == 0.0 {
                continue;
            }
            for j in 0..cols {
                out[i * cols + j] += a_ip * b[p * cols + j];
            }
        }
    }
    out
}

fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = a[i * cols + j];
        }
    }
    out
}

fn symmetrize(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..i {
            let mean = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = mean;
            a[j * n + i] = mean;
        }
    }
}

/// Inverse of an upper-triangular `m x m` matrix with a nonzero diagonal.
fn upper_triangular_inverse(e: &[f64], m: usize) -> Vec<f64> {
    let mut inv = vec![0.0; m * m];
    for col in 0..m {
        // Solve E x = e_col by back substitution.
        for i in (0..=col).rev() {
            let mut sum = if i == col { 1.0 } else { 0.0 };
            for j in i + 1..=col {
                sum -= e[i * m + j] * inv[j * m + col];
            }
            inv[i * m + col] = sum / e[i * m + i];
        }
    }
    inv
}

/// Lower Cholesky factor of a symmetric `n x n` matrix, or `None` when it is
/// not numerically positive definite.
pub(crate) fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let sum = a[i * n + j] - dot(&l[i * n..i * n + j], &l[j * n..j * n + j]);
            if i == j {
                if !(sum.is_finite() && sum > 0.0) {
                    return None;
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Householder thin QR of a row-major `n x k` matrix with `k <= n`:
/// `(Q, R)` with `Q` `n x k` (orthonormal columns) and `R` `k x k` upper
/// triangular, both row-major. A rank-deficient input is fine: `R` then has
/// zeros on its diagonal and `Q` stays orthonormal.
fn thin_qr(w: &[f64], n: usize, k: usize) -> (Vec<f64>, Vec<f64>) {
    // Work column-major: column j is a[j * n..(j + 1) * n].
    let mut a = transpose(w, n, k);
    let mut reflectors: Vec<(Vec<f64>, f64)> = Vec::with_capacity(k);
    for j in 0..k {
        let x = &a[j * n + j..(j + 1) * n];
        let norm_x = dot(x, x).sqrt();
        let mut v = x.to_vec();
        let alpha = if x[0] >= 0.0 { -norm_x } else { norm_x };
        v[0] -= alpha;
        let vv = dot(&v, &v);
        let scale = if vv > 0.0 { 2.0 / vv } else { 0.0 };
        if scale != 0.0 {
            for col in j..k {
                let column = &mut a[col * n + j..(col + 1) * n];
                let projection = scale * dot(&v, column);
                for (c, vi) in column.iter_mut().zip(&v) {
                    *c -= projection * vi;
                }
            }
        }
        reflectors.push((v, scale));
    }
    let mut r = vec![0.0; k * k];
    for i in 0..k {
        for j in i..k {
            r[i * k + j] = a[j * n + i];
        }
    }
    // Q = H_0 ... H_{k-1} [I; 0], column-major then transposed.
    let mut q = vec![0.0; n * k];
    for j in 0..k {
        q[j * n + j] = 1.0;
    }
    for (j, (v, scale)) in reflectors.iter().enumerate().rev() {
        if *scale == 0.0 {
            continue;
        }
        for col in 0..k {
            let column = &mut q[col * n + j..(col + 1) * n];
            let projection = scale * dot(v, column);
            for (c, vi) in column.iter_mut().zip(v) {
                *c -= projection * vi;
            }
        }
    }
    (transpose(&q, k, n), r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use rand_distr::StandardNormal;

    /// `(s, z)` curvature pairs.
    type Pairs = Vec<(Vec<f64>, Vec<f64>)>;

    /// Random positive-curvature pairs from a fixed positive definite
    /// Hessian, plus a diagonal `alpha`.
    fn fixture(n: usize, m: usize, seed: u64) -> (Vec<f64>, Pairs) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let factor: Vec<f64> = (0..n * n)
            .map(|_| rng.sample::<f64, _>(StandardNormal))
            .collect();
        let mut hessian = matmul(&factor, n, n, &transpose(&factor, n, n), n);
        for i in 0..n {
            hessian[i * n + i] += n as f64;
        }
        let pairs = (0..m)
            .map(|_| {
                let s: Vec<f64> = (0..n)
                    .map(|_| rng.sample::<f64, _>(StandardNormal))
                    .collect();
                let z = matmul(&hessian, n, n, &s, 1);
                (s, z)
            })
            .collect();
        let alpha = (0..n).map(|_| rng.gen_range(0.05..2.0)).collect();
        (alpha, pairs)
    }

    /// The L-BFGS two-loop recursion with initial matrix `diag(alpha)`,
    /// applied to `v`: an independent way to compute `Sigma v`.
    fn two_loop(alpha: &[f64], pairs: &[(Vec<f64>, Vec<f64>)], v: &[f64]) -> Vec<f64> {
        let mut q = v.to_vec();
        let mut coefficients = vec![0.0; pairs.len()];
        for (i, (s, z)) in pairs.iter().enumerate().rev() {
            let c = dot(s, &q) / dot(z, s);
            for (qr, zr) in q.iter_mut().zip(z) {
                *qr -= c * zr;
            }
            coefficients[i] = c;
        }
        for (qr, a) in q.iter_mut().zip(alpha) {
            *qr *= a;
        }
        for (i, (s, z)) in pairs.iter().enumerate() {
            let b = dot(z, &q) / dot(z, s);
            for (qr, sr) in q.iter_mut().zip(s) {
                *qr += (coefficients[i] - b) * sr;
            }
        }
        q
    }

    #[test]
    fn covariance_is_the_lbfgs_inverse_hessian_in_both_forms() {
        // 2m < N takes the low-rank path, 2m >= N the dense one.
        for (n, m) in [(12, 3), (6, 3), (5, 4), (30, 5)] {
            let (alpha, pairs) = fixture(n, m, 7 + n as u64);
            let theta = vec![0.0; n];
            let grad: Vec<f64> = (0..n).map(|i| (i as f64 * 0.7).sin()).collect();
            let approx = GaussianApproximation::new(&theta, &grad, &alpha, &pairs).unwrap();
            assert_eq!(approx.is_dense(), 2 * m >= n);
            let sigma = approx.covariance();
            for c in 0..n {
                let e: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i == c))).collect();
                let column = two_loop(&alpha, &pairs, &e);
                for r in 0..n {
                    let (a, b) = (sigma[r * n + c], column[r]);
                    assert!(
                        (a - b).abs() < 1e-9 * (1.0 + b.abs()),
                        "{n},{m} [{r},{c}] {a} {b}"
                    );
                }
            }
            // The mean is the Newton step with that inverse Hessian.
            let step = two_loop(&alpha, &pairs, &grad);
            for r in 0..n {
                assert!((approx.mean[r] - step[r]).abs() < 1e-9 * (1.0 + step[r].abs()));
            }
            // log |Sigma| from the factors matches a direct Cholesky.
            let direct = cholesky(&sigma, n).unwrap();
            let log_det: f64 = 2.0 * (0..n).map(|i| direct[i * n + i].ln()).sum::<f64>();
            assert!((approx.log_det_covariance() - log_det).abs() < 1e-8);
        }
    }

    #[test]
    fn draws_have_the_approximations_covariance_and_density() {
        let (n, m) = (20, 4);
        let (alpha, pairs) = fixture(n, m, 3);
        let theta: Vec<f64> = (0..n).map(|i| i as f64 * 0.1).collect();
        let grad = vec![0.0; n];
        let approx = GaussianApproximation::new(&theta, &grad, &alpha, &pairs).unwrap();
        assert!(!approx.is_dense());
        let sigma = approx.covariance();
        let lower = cholesky(&sigma, n).unwrap();
        // Draw at each unit vector: T e_j are the columns of a square root of
        // Sigma, so T T' must equal Sigma.
        let mut t = vec![0.0; n * n];
        let mut out = vec![0.0; n];
        for j in 0..n {
            let u: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i == j))).collect();
            approx.transform(&u, &mut out);
            for i in 0..n {
                t[i * n + j] = out[i] - approx.mean[i];
            }
        }
        let ttt = matmul(&t, n, n, &transpose(&t, n, n), n);
        for (a, b) in ttt.iter().zip(&sigma) {
            assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()));
        }
        // The returned log density is the normal density of the draw.
        let u: Vec<f64> = (0..n).map(|i| ((i * 7) % 5) as f64 - 2.0).collect();
        let log_q = approx.transform(&u, &mut out);
        // Solve L x = (draw - mean): the quadratic form is |x|^2.
        let mut x = vec![0.0; n];
        for i in 0..n {
            let sum = out[i] - approx.mean[i] - dot(&lower[i * n..i * n + i], &x[..i]);
            x[i] = sum / lower[i * n + i];
        }
        let log_det: f64 = 2.0 * (0..n).map(|i| lower[i * n + i].ln()).sum::<f64>();
        let expected = -0.5 * (log_det + dot(&x, &x) + n as f64 * (2.0 * PI).ln());
        assert!((log_q - expected).abs() < 1e-8, "{log_q} vs {expected}");
    }

    #[test]
    fn log_density_at_a_stored_point_matches_the_draws_density() {
        // Low-rank (n = 20, 2m = 8) and dense (n = 6, 2m = 8) forms.
        for (n, m) in [(20, 4), (6, 4)] {
            let (alpha, pairs) = fixture(n, m, 5);
            let theta: Vec<f64> = (0..n).map(|i| 0.3 * i as f64 - 1.0).collect();
            let grad: Vec<f64> = (0..n).map(|i| 0.1 * i as f64).collect();
            let approx = GaussianApproximation::new(&theta, &grad, &alpha, &pairs).unwrap();
            assert_eq!(approx.is_dense(), n == 6);
            let mut out = vec![0.0; n];
            for seed in 0..5 {
                let u: Vec<f64> = (0..n)
                    .map(|i| (((i + 3 * seed) * 7) % 11) as f64 / 3.0 - 1.5)
                    .collect();
                let log_q = approx.transform(&u, &mut out);
                let at_point = approx.log_density(&out);
                assert!(
                    (log_q - at_point).abs() < 1e-9,
                    "{n}: {log_q} vs {at_point}"
                );
            }
        }
    }

    #[test]
    fn invalid_pieces_give_no_approximation() {
        let (alpha, mut pairs) = fixture(6, 2, 1);
        let theta = vec![0.0; 6];
        assert!(GaussianApproximation::new(&theta, &theta, &[0.0; 6], &pairs).is_none());
        pairs[1].1.iter_mut().for_each(|z| *z = -*z);
        assert!(GaussianApproximation::new(&theta, &theta, &alpha, &pairs).is_none());
        // No pairs: diag(alpha) alone.
        let plain = GaussianApproximation::new(&theta, &theta, &alpha, &[]).unwrap();
        let sigma = plain.covariance();
        for i in 0..6 {
            assert!((sigma[i * 6 + i] - alpha[i]).abs() < 1e-14);
        }
    }

    #[test]
    fn thin_qr_reconstructs_rank_deficient_input() {
        let (n, k) = (7, 4);
        let mut w: Vec<f64> = (0..n * k).map(|i| ((i * 13) % 11) as f64 - 5.0).collect();
        // Column 3 duplicates column 1.
        for r in 0..n {
            w[r * k + 3] = w[r * k + 1];
        }
        let (q, r) = thin_qr(&w, n, k);
        let qr = matmul(&q, n, k, &r, k);
        for (a, b) in qr.iter().zip(&w) {
            assert!((a - b).abs() < 1e-12);
        }
        let qtq = matmul(&transpose(&q, n, k), k, n, &q, k);
        for i in 0..k {
            for j in 0..k {
                let expected = f64::from(u8::from(i == j));
                assert!((qtq[i * k + j] - expected).abs() < 1e-12);
            }
        }
    }
}
