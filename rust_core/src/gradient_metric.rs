//! Warmup for the gradient-based metrics, [`MetricKind::FisherDiagonal`] and
//! [`MetricKind::LowRank`], after nutpie.
//!
//! Sources: Seyboldt, Carlson and Carpenter, "Preconditioning Hamiltonian
//! Monte Carlo by minimizing Fisher divergence", arXiv:2603.18845v1 (2026),
//! for the estimators; and nuts-rs (github.com/pymc-devs/nuts-rs) at commit
//! 67fe05ab, the version nutpie pins, for the defaults and the schedule
//! (`src/adapt_strategy.rs`, `src/transform/adapt/{diagonal,low_rank}.rs`).
//!
//! # Estimators
//!
//! For draws `x` and gradients `g` of the log density at them, the diagonal
//! affine map that minimizes the sample Fisher divergence from the mapped
//! target to a standard normal gives the inverse metric
//! `sqrt(var(x_i) / var(g_i))` per coordinate. For a Gaussian target
//! `g = -Sigma^-1 (x - mu)`, so with a diagonal `Sigma` this is exactly
//! `Sigma_ii` from any draws that vary, as long as it lies within the clamp
//! of `[1e-20, 1e20]`.
//!
//! The low-rank metric scales the window's centered draws by `1 / sigma` and
//! its centered gradients by `sigma`, with `sigma_i = (var(x_i) /
//! var(g_i))^(1/4)`. In an orthonormal basis `Q` of a subspace holding both
//! (the coordinate axes when there are no more than `2n` coordinates for `n`
//! draws, the span of the two otherwise), with `P_x = Q^T X` and
//! `P_g = Q^T G`, it forms `C_x = I + P_x P_x^T / gamma` and
//! `C_g = I + P_g P_g^T / gamma` and takes the geometric mean of `C_x` and
//! `C_g^-1`, the matrix `S` with `S C_g S = C_x`. nuts-rs computes it as
//! `C_g^-1/2 (C_g^1/2 C_x C_g^1/2)^1/2 C_g^-1/2`; this module does too,
//! unless the inner matrix is too badly conditioned for that form, and then
//! takes a polar factor instead (see `spd_geometric_mean`). Its
//! eigenvectors whose eigenvalue lies outside
//! `[1 / c, c]` give the correction: the inverse metric is
//! `D (I + U (Lambda - I) U^T) D` with `D = diag(sigma)`. When the correction
//! cannot be computed (a product overflows, or an eigendecomposition fails
//! its convergence, residual or basis check), the update installs the diagonal
//! alone, where nuts-rs keeps the old metric and retries on the next draw.
//!
//! # Schedule
//!
//! With `N` warmup iterations, the first `floor(0.3 N)` are the early phase
//! and the last `floor(0.15 N)` adapt only the step size. Before those last
//! ones, every draw whose position differs from the previous one is added
//! to a foreground and a background estimate. nuts-rs likewise skips a draw
//! that is the start of its own trajectory. This weights positions by the
//! moves that reach them rather than by the time the chain holds them. When
//! the background holds a full window (10 draws in the early phase; then 80,
//! and each later window half
//! again as long as the one before, as nuts-rs since 0.18) and the next
//! window still fits before the last phase, the background becomes the
//! foreground and a new background starts. The metric is re-estimated from
//! the foreground at every switch and otherwise after every draw (diagonal)
//! or every 20 draws (low rank). The initial point's draw and gradient count
//! as the first draw, and the metric starts at `1 / |g_0|`.
//!
//! The first metric update is followed by a step-size search and a restart
//! of dual averaging, as the samplers do after every Stan window; later
//! updates leave dual averaging running, as nutpie does. What this does not
//! copy from nutpie: its step-size jitter, its symmetric acceptance
//! statistic in the late phase, its clipping of early gradients at 1e6, its
//! skipping of divergent draws close to the trajectory's start, its initial
//! step size of 0.1 (rustmc searches from 1), and its default warmup (nutpie
//! uses 400 iterations for the diagonal and 800 for low rank; rustmc keeps
//! the configured warmup).

use crate::mass_matrix::{LowRankMetric, LowRankSettings, MassMatrix, MetricKind};
use faer::dyn_stack::{GlobalPodBuffer, PodStack, StackReq};
use faer::linalg::evd::tridiag::{tridiagonalize_in_place, tridiagonalize_in_place_req};
use faer::linalg::evd::tridiag_qr_algorithm::compute_tridiag_real_evd_qr_algorithm;
use faer::linalg::householder::{
    apply_block_householder_sequence_on_the_left_in_place_req,
    apply_block_householder_sequence_on_the_left_in_place_with_conj, upgrade_householder_factor,
};
use faer::linalg::matmul::matmul;
use faer::linalg::qr::no_pivoting::compute::recommended_blocksize;
use faer::{Conj, Mat, MatRef, Parallelism};
use std::collections::VecDeque;

/// Fraction of warmup in the early phase.
const EARLY_WINDOW: f64 = 0.3;
/// Fraction of warmup at the end that adapts only the step size.
const STEP_SIZE_WINDOW: f64 = 0.15;
/// Window length in the early phase.
const EARLY_SWITCH: usize = 10;
/// First window length after the early phase.
const MAIN_SWITCH: usize = 80;
/// Growth of each later window.
const WINDOW_GROWTH: f64 = 1.5;
/// Draws between low-rank updates that are not window switches.
const LOW_RANK_UPDATE_INTERVAL: usize = 20;
/// Fewest draws an estimate is made from.
const MIN_DRAWS: usize = 3;
/// Bounds on an estimated variance.
const VARIANCE_BOUNDS: (f64, f64) = (1e-20, 1e20);
/// Bounds on a kept eigenvalue of the low-rank correction. The lower one
/// was set when the kinetic energy was computed as `|p'|^2 + (lambda - 1)
/// (u^T p')^2`, which cancelled to below zero near 1e-20. The energy and
/// velocity now split the momentum along each direction with pairwise
/// sums (see `LowRankMetric` in `mass_matrix`) and are accurate at 1e-10 in
/// 2.3 million dimensions; the bounds stay as the range the tests cover.
const EIGENVALUE_BOUNDS: (f64, f64) = (1e-10, 1e10);
/// Directions of the draws' and gradients' span whose squared singular
/// value is below this fraction of the largest are dropped from the basis
/// as numerically null. This is relative to the largest direction, not to
/// the ridge, so a real but much smaller direction is dropped with them and
/// gets no correction; the coordinate basis, used once there are at least
/// `d / 2` draws, drops nothing.
const BASIS_TOLERANCE: f64 = 1e-12;
/// Largest accepted eigenpair residual per row, relative to the largest
/// eigenvalue and the order: a backward-stable decomposition leaves a few
/// multiples of the machine epsilon (2.2e-16). The check catches a failed
/// decomposition. It cannot catch a small eigenvalue that is wrong by less
/// than the limit (1e-10 for an eigenvalue of 1e-14 passes); those rely on
/// the solver's backward stability.
const EIGEN_RESIDUAL: f64 = 1e-10;
/// The largest computed condition number of `b^1/2 a b^1/2` for which
/// `spd_geometric_mean` keeps the textbook form. In an instrumented probe
/// (not kept with the benchmark records), over 110 updates in two fits of
/// 100 independent normals, the textbook form's eigenvalues were
/// within 3e-7 of the polar form's on a log scale at a condition number of
/// 1e10, 0.04 at 1e14 and 0.27 at 1e16; the cutoff of 2 is 0.69 there.
const INNER_CONDITION: f64 = 1e10;
/// The smallest ridge, relative to the larger Frobenius norm of the two
/// window products. Entry `(i, j)` of a computed product is off by up to
/// about `2n` machine epsilons times the square root of diagonal entries
/// `i` and `j`, at most the norm, so for windows of up to a few thousand
/// draws this is well above the rounding. It is a multiple of the
/// identity, like `gamma`, and the norm is the same in every orthonormal
/// basis, so the coordinate and Gram routes still agree, and in exact
/// arithmetic the correction still has at most `2n - 2` directions. An
/// earlier version took the largest diagonal entry instead, which depends
/// on the basis: in `both_routes_floor_the_ridge_alike` the two routes
/// kept different directions. It matters when a
/// large spread is rotated across coordinates: a chain started at 1e8 in
/// four isotropic coordinates got a correction of 12.6 without it. Its
/// cost is a parameter whose spread is below it next to a much larger
/// one: in `2026-12-08-scale-gap.log`, next to a parameter of standard
/// deviation 1e-16, the unit-scale one got a bulk ESS of 66 (R-hat 1.02;
/// 19 and 1.19 with the floor relative to the largest diagonal entry).
/// A floor on each diagonal entry instead kept more there (bulk ESS 495
/// with one per product at f55f97f, 58 with one shared by both products
/// in development code), but it is not a multiple of the identity, so it
/// adds directions outside the window's span and differs between the
/// routes. In 200 random windows of 3 draws in 8 dimensions with unequal
/// diagonals, the separate floors put a fifth direction past the cutoff
/// in 131 (`2026-12-08-low-rank-floor-rank.log`). With nutpie's gamma of
/// 1e-5, the floor binds only when a norm is above 1e5.
const RIDGE_FLOOR: f64 = 1e-10;
/// Largest accepted residual of the geometric mean, relative to `a` in
/// every direction (see `solves_mean_equation`). Both routes round
/// relative to the largest entries, so when the draws' and the gradients'
/// products are graded alike, with one direction's spread far below
/// another's, the mean can be far off in the small directions although the
/// eigenpair checks pass. Under an earlier floor on each diagonal entry,
/// two independent normals, one started at 1e10, got a correction of 1152.
/// `RIDGE_FLOOR` now swamps a direction that small, and no update in our
/// runs has failed this check: over the 258,098 updates in a run of the
/// `low_rank` studies in `benchmarks/results` (all but the static HMC
/// study and the identity sweeps), none gave up before the check and the
/// largest norm was 1.5e-6 (`2026-12-08-low-rank-mean-residuals.log`). It
/// stays as a safeguard.
const MEAN_RESIDUAL: f64 = 1e-3;
/// No numeric parallelism: the result must not depend on the thread count.
const SERIAL: Parallelism<'static> = Parallelism::None;

/// The initial metric `1 / |g_0|`, coordinate by coordinate, with `|g_0|`
/// clamped to `[1e-20, 1e20]`: an infinite gradient gives 1e-20, and a
/// NaN one gives 1.
pub(crate) fn initial_metric(gradient: &[f64]) -> MassMatrix {
    let variances: Vec<f64> = gradient
        .iter()
        .map(|g| {
            let value = 1.0 / g.abs().clamp(VARIANCE_BOUNDS.0, VARIANCE_BOUNDS.1);
            if value.is_finite() {
                value
            } else {
                1.0
            }
        })
        .collect();
    MassMatrix::from_low_rank(LowRankMetric::new(&variances, Vec::new(), Vec::new()))
}

/// Running mean and sum of squared deviations of the draws and gradients,
/// coordinate by coordinate (Welford), taken relative to the first draw and
/// gradient. A posterior far from the origin is narrow next to its
/// location: at 1e15 positions are 0.125 apart, and a running mean kept
/// there rounds the variance, while the differences from the first draw
/// are exact.
#[derive(Debug, Clone)]
struct DrawGradMoments {
    count: usize,
    draw_origin: Vec<f64>,
    /// Mean of `draw - draw_origin`.
    draw_mean: Vec<f64>,
    draw_m2: Vec<f64>,
    grad_origin: Vec<f64>,
    /// Mean of `grad - grad_origin`.
    grad_mean: Vec<f64>,
    grad_m2: Vec<f64>,
}

impl DrawGradMoments {
    fn new(dim: usize) -> Self {
        Self {
            count: 0,
            draw_origin: vec![0.0; dim],
            draw_mean: vec![0.0; dim],
            draw_m2: vec![0.0; dim],
            grad_origin: vec![0.0; dim],
            grad_mean: vec![0.0; dim],
            grad_m2: vec![0.0; dim],
        }
    }

    fn update(&mut self, draw: &[f64], grad: &[f64]) {
        if self.count == 0 {
            self.draw_origin.copy_from_slice(draw);
            self.grad_origin.copy_from_slice(grad);
        }
        self.count += 1;
        let n = self.count as f64;
        welford(
            &mut self.draw_mean,
            &mut self.draw_m2,
            draw,
            &self.draw_origin,
            n,
        );
        welford(
            &mut self.grad_mean,
            &mut self.grad_m2,
            grad,
            &self.grad_origin,
            n,
        );
    }

    /// `draw[i]` minus the window's mean draw, at coordinate `i`.
    fn centered_draw(&self, draw: &[f64], i: usize) -> f64 {
        (draw[i] - self.draw_origin[i]) - self.draw_mean[i]
    }

    /// `grad[i]` minus the window's mean gradient, at coordinate `i`.
    fn centered_grad(&self, grad: &[f64], i: usize) -> f64 {
        (grad[i] - self.grad_origin[i]) - self.grad_mean[i]
    }
}

fn welford(mean: &mut [f64], m2: &mut [f64], x: &[f64], origin: &[f64], n: f64) {
    for (((mean, m2), &x), &origin) in mean.iter_mut().zip(m2.iter_mut()).zip(x).zip(origin) {
        let shifted = x - origin;
        let delta = shifted - *mean;
        *mean += delta / n;
        *m2 += delta * (shifted - *mean);
    }
}

/// `sqrt(draw_m2 / grad_m2)` per coordinate, clamped; a coordinate where
/// either sum is not finite and positive keeps its value in `current`.
fn fisher_variances(draw_m2: &[f64], grad_m2: &[f64], current: &mut [f64]) {
    for ((value, &dx), &dg) in current.iter_mut().zip(draw_m2).zip(grad_m2) {
        if !(dx.is_finite() && dx > 0.0 && dg.is_finite() && dg > 0.0) {
            continue;
        }
        let quotient = dx / dg;
        let ratio = if quotient.is_normal() {
            quotient.sqrt()
        } else {
            // Two sums far apart can underflow or overflow the quotient,
            // and the quotient of their roots too. In logs neither does;
            // the exponential can still go to 0 or infinity, which the
            // clamp then brings to a bound.
            (0.5 * (dx.ln() - dg.ln())).exp()
        };
        *value = ratio.clamp(VARIANCE_BOUNDS.0, VARIANCE_BOUNDS.1);
    }
}

/// What the estimate is made from.
enum Estimator {
    Diagonal {
        foreground: Box<DrawGradMoments>,
        background: Box<DrawGradMoments>,
    },
    LowRank {
        settings: LowRankSettings,
        /// The foreground's draws and gradients, oldest first; the last
        /// `points.len() - background_start` of them are the background.
        points: VecDeque<(Vec<f64>, Vec<f64>)>,
        background_start: usize,
    },
}

impl Estimator {
    fn add(&mut self, draw: &[f64], grad: &[f64]) {
        match self {
            Self::Diagonal {
                foreground,
                background,
            } => {
                foreground.update(draw, grad);
                background.update(draw, grad);
            }
            Self::LowRank { points, .. } => points.push_back((draw.to_vec(), grad.to_vec())),
        }
    }

    fn background_count(&self) -> usize {
        match self {
            Self::Diagonal { background, .. } => background.count,
            Self::LowRank {
                points,
                background_start,
                ..
            } => points.len() - background_start,
        }
    }

    /// The background becomes the foreground; a new background starts.
    fn switch(&mut self) {
        match self {
            Self::Diagonal {
                foreground,
                background,
            } => {
                let dim = background.draw_mean.len();
                *foreground = std::mem::replace(background, Box::new(DrawGradMoments::new(dim)));
            }
            Self::LowRank {
                points,
                background_start,
                ..
            } => {
                points.drain(..*background_start);
                *background_start = points.len();
            }
        }
    }

    /// The metric the foreground estimates, starting from the variances of
    /// `current`; `None` when it holds too few draws, which keeps the
    /// current metric.
    fn estimate(&self, current: &[f64]) -> Option<LowRankMetric> {
        match self {
            Self::Diagonal { foreground, .. } => {
                if foreground.count < MIN_DRAWS {
                    return None;
                }
                let mut variances = current.to_vec();
                fisher_variances(&foreground.draw_m2, &foreground.grad_m2, &mut variances);
                Some(LowRankMetric::new(&variances, Vec::new(), Vec::new()))
            }
            Self::LowRank {
                settings, points, ..
            } => {
                if points.len() < MIN_DRAWS {
                    return None;
                }
                Some(estimate_low_rank(
                    points.iter(),
                    points.len(),
                    current,
                    settings,
                ))
            }
        }
    }
}

/// The gradient-based metric's warmup state, driven one draw at a time.
pub(crate) struct GradientAdaptation {
    estimator: Estimator,
    /// Iterations before this one may switch windows and update.
    early_end: usize,
    /// First iteration that adapts only the step size.
    final_start: usize,
    /// The window length after the early phase; 0 until it starts.
    window: usize,
    update_interval: usize,
    last_update: usize,
    /// The position the chain was at, to skip a draw that did not move.
    previous: Vec<f64>,
    /// Whether the metric has been replaced since warmup began.
    updated: bool,
}

impl GradientAdaptation {
    /// Warmup of `num_warmup` iterations from `q` with gradient `grad`,
    /// which count as the first draw. `metric` must be gradient-based.
    pub(crate) fn new(metric: MetricKind, num_warmup: usize, q: &[f64], grad: &[f64]) -> Self {
        let dim = q.len();
        let (estimator, update_interval) = match metric {
            MetricKind::LowRank(settings) => (
                Estimator::LowRank {
                    settings,
                    points: VecDeque::new(),
                    background_start: 0,
                },
                LOW_RANK_UPDATE_INTERVAL,
            ),
            _ => (
                Estimator::Diagonal {
                    foreground: Box::new(DrawGradMoments::new(dim)),
                    background: Box::new(DrawGradMoments::new(dim)),
                },
                1,
            ),
        };
        let mut adaptation = Self {
            estimator,
            early_end: (EARLY_WINDOW * num_warmup as f64) as usize,
            final_start: num_warmup - (STEP_SIZE_WINDOW * num_warmup as f64) as usize,
            window: 0,
            update_interval,
            last_update: 0,
            previous: q.to_vec(),
            updated: false,
        };
        adaptation.estimator.add(q, grad);
        adaptation
    }

    /// Adapt after warmup transition `iter`, which left the chain at `q`
    /// with gradient `grad`. Returns `Some(true)` when `mass` was replaced
    /// for the first time, `Some(false)` when it was replaced again, and
    /// `None` when it was not.
    pub(crate) fn after_transition(
        &mut self,
        iter: usize,
        q: &[f64],
        grad: &[f64],
        mass: &mut MassMatrix,
    ) -> Option<bool> {
        if iter >= self.final_start {
            return None;
        }
        if q != self.previous.as_slice() {
            self.estimator.add(q, grad);
            self.previous.copy_from_slice(q);
        }
        let early = iter < self.early_end;
        if !early && self.window == 0 {
            self.window = MAIN_SWITCH.max(self.estimator.background_count());
        }
        let (switch_at, next_window) = if early {
            (EARLY_SWITCH, EARLY_SWITCH)
        } else {
            let grown = (self.window as f64 * WINDOW_GROWTH).round() as usize;
            (self.window, grown.max(self.window + 1))
        };
        let room = next_window + iter <= self.final_start;
        let mut update = iter - self.last_update >= self.update_interval;
        if self.estimator.background_count() >= switch_at && room {
            self.estimator.switch();
            update = true;
            if !early {
                self.window = next_window;
            }
        }
        if !update {
            return None;
        }
        let current = mass.diagonal_variances();
        // The estimate is `None` only while the foreground holds fewer than
        // `MIN_DRAWS` draws. That leaves `last_update` where it was, so the
        // interval stays due and the next draw tries again; after such a
        // window switch with the interval not yet due, the next try waits
        // for the interval. A correction that cannot be computed still
        // gives an estimate, the new diagonal alone.
        let metric = self.estimator.estimate(&current)?;
        self.last_update = iter;
        *mass = MassMatrix::from_low_rank(metric);
        let first = !self.updated;
        self.updated = true;
        Some(first)
    }
}

/// The low-rank metric estimated from `n` draws and gradients, with the
/// diagonal falling back to `current` where the ratio is unusable. See the
/// module documentation for the construction.
fn estimate_low_rank<'a>(
    points: impl Iterator<Item = &'a (Vec<f64>, Vec<f64>)> + Clone,
    n: usize,
    current: &[f64],
    settings: &LowRankSettings,
) -> LowRankMetric {
    let gram = current.len() > 2 * n;
    estimate_low_rank_by(points, n, current, settings, gram)
}

/// [`estimate_low_rank`] in the basis of the Gram matrix's eigenvectors
/// when `gram`, and of the coordinate axes otherwise. The two give the same
/// metric up to rounding unless `BASIS_TOLERANCE` drops a direction, and the
/// cheaper one depends on `d` against `2n`. When the correction cannot be
/// computed (a product overflows, or an eigendecomposition fails its
/// check), the metric is the new diagonal alone, which is always finite,
/// so a failure neither discards the diagonal estimate nor leaves the
/// update due on every following draw.
fn estimate_low_rank_by<'a>(
    points: impl Iterator<Item = &'a (Vec<f64>, Vec<f64>)> + Clone,
    n: usize,
    current: &[f64],
    settings: &LowRankSettings,
    gram: bool,
) -> LowRankMetric {
    let dim = current.len();
    let mut moments = DrawGradMoments::new(dim);
    for (draw, grad) in points.clone() {
        moments.update(draw, grad);
    }
    let mut variances = current.to_vec();
    fisher_variances(&moments.draw_m2, &moments.grad_m2, &mut variances);
    let (vectors, values) =
        low_rank_correction(points, n, &variances, &moments, settings, gram).unwrap_or_default();
    LowRankMetric::new(&variances, vectors, values)
}

/// The directions (`rank x d`, row-major) and eigenvalues of the low-rank
/// correction to the diagonal `variances`; `None` when it cannot be
/// computed.
fn low_rank_correction<'a>(
    points: impl Iterator<Item = &'a (Vec<f64>, Vec<f64>)>,
    n: usize,
    variances: &[f64],
    moments: &DrawGradMoments,
    settings: &LowRankSettings,
    gram: bool,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let dim = variances.len();
    let sigma: Vec<f64> = variances.iter().map(|v| v.sqrt()).collect();

    // Z = [X G], d x 2n: centered draws over sigma, centered gradients
    // times sigma.
    let mut z = Mat::<f64>::zeros(dim, 2 * n);
    for (t, (draw, grad)) in points.enumerate() {
        for (i, &s) in sigma.iter().enumerate() {
            z.write(i, t, moments.centered_draw(draw, i) / s);
            z.write(i, n + t, moments.centered_grad(grad, i) * s);
        }
    }
    // Scale Z by a power of two that brings its largest entry below 2, and
    // gamma by its square, so no product of Z with itself overflows: the
    // Gram matrix of entries near 4e153 did. A power of two scales
    // exactly, so at ordinary magnitudes nothing changes.
    let mut gamma = settings.gamma;
    let largest_entry = (0..2 * n)
        .flat_map(|t| (0..dim).map(move |i| (i, t)))
        .fold(0.0f64, |acc, (i, t)| acc.max(z.read(i, t).abs()));
    if !largest_entry.is_finite() {
        return None;
    }
    let exponent = ((largest_entry.to_bits() >> 52) & 0x7ff) as i64 - 1023;
    if exponent > 0 {
        // 2^-exponent. At 1023 it is subnormal, with the bit pattern 2^51:
        // the normal encoding would give an exponent field of 0, which is 0.
        let factor = if exponent < 1023 {
            f64::from_bits(((1023 - exponent) as u64) << 52)
        } else {
            f64::from_bits(1 << 51)
        };
        for t in 0..2 * n {
            for i in 0..dim {
                z.write(i, t, z.read(i, t) * factor);
            }
        }
        // At the largest exponents this underflows to 0, and then
        // `RIDGE_FLOOR` alone regularizes.
        gamma = gamma * factor * factor;
    }
    // An orthonormal basis Q of a subspace holding the span of Z, and the
    // coordinates P = Q^T Z of Z in it. With no more coordinates than
    // columns, Q is the identity: a direction outside the span then has
    // eigenvalue 1 and the cutoff drops it. Otherwise Q = Z B with
    // B = V S^-1/2 from the eigenpairs of the Gram matrix K = Z^T Z kept
    // by `BASIS_TOLERANCE`, so P = B^T K needs no other product with Z.
    let (projected, basis) = if !gram {
        (z.clone(), None)
    } else {
        let gram = product(z.transpose(), z.as_ref());
        let (s, v) = symmetric_eigen(gram.as_ref())?;
        let largest = s.iter().copied().fold(0.0f64, f64::max);
        if largest <= 0.0 {
            return None;
        }
        let kept: Vec<usize> = (0..s.len())
            .filter(|&j| s[j] > BASIS_TOLERANCE * largest)
            .collect();
        let b = Mat::<f64>::from_fn(2 * n, kept.len(), |i, j| {
            v.read(i, kept[j]) / s[kept[j]].sqrt()
        });
        (product(b.transpose(), gram.as_ref()), Some(b))
    };
    let m = projected.nrows();
    let px = projected.as_ref().subcols(0, n);
    let pg = projected.as_ref().subcols(n, n);
    let mut cx = product(px, px.transpose());
    let mut cg = product(pg, pg.transpose());
    // I + P P^T / gamma, written as (gamma I + P P^T) / t with t the
    // largest of the ridge and the diagonal entries of either product.
    // Scaling both by the same factor leaves their geometric mean
    // unchanged, and dividing before the ridge is added keeps every entry
    // at most 2 whatever the ridge and the data's scale.
    let largest = (0..m)
        .map(|i| cx.read(i, i).max(cg.read(i, i)))
        .fold(gamma, f64::max);
    if !(largest.is_finite() && largest > 0.0) {
        return None;
    }
    // The ridge, but at least `RIDGE_FLOOR` of the larger Frobenius norm of
    // the two products: below that, rounding in the products decides the
    // small eigenvalues. Unlike `t`, which only scales, the floor must be
    // the same in every orthonormal basis, so that the two routes agree,
    // and the norms are; the diagonal entries are not. Where the floor does
    // not bind, this is the ridge `gamma / t` alone, as before it existed.
    let norm = frobenius(cx.as_ref()).max(frobenius(cg.as_ref()));
    let ridge = (gamma / largest).max(RIDGE_FLOOR * (norm / largest));
    if !(norm.is_finite() && ridge.is_finite()) {
        return None;
    }
    for j in 0..m {
        for i in 0..m {
            let added = if i == j { ridge } else { 0.0 };
            cx.write(i, j, cx.read(i, j) / largest + added);
            cg.write(i, j, cg.read(i, j) / largest + added);
        }
    }
    let mean = spd_geometric_mean(cx.as_ref(), cg.as_ref())?;
    if !solves_mean_equation(mean.as_ref(), cx.as_ref(), cg.as_ref()) {
        return None;
    }
    let (lambda, w) = symmetric_eigen(mean.as_ref())?;

    // The mean of two symmetric positive definite matrices is one; an
    // eigenvalue at or below zero means the arithmetic failed.
    if lambda.iter().any(|&value| value.is_nan() || value <= 0.0) {
        return None;
    }
    let cutoff = settings.eigenvalue_cutoff;
    let mut chosen: Vec<usize> = (0..m)
        .filter(|&j| lambda[j] > cutoff || lambda[j] < 1.0 / cutoff)
        .collect();
    // Furthest from 1 first, so a rank cap keeps the strongest directions.
    chosen.sort_by(|&a, &b| lambda[b].ln().abs().total_cmp(&lambda[a].ln().abs()));
    if let Some(cap) = settings.max_rank {
        chosen.truncate(cap);
    }
    let rank = chosen.len();
    // U = Q W over the chosen eigenvectors, d x rank.
    let w_chosen = Mat::<f64>::from_fn(m, rank, |i, j| w.read(i, chosen[j]));
    let u = match &basis {
        None => w_chosen,
        Some(b) => product(z.as_ref(), product(b.as_ref(), w_chosen.as_ref()).as_ref()),
    };
    let mut vectors = vec![0.0; rank * dim];
    for j in 0..rank {
        for i in 0..dim {
            vectors[j * dim + i] = u.read(i, j);
        }
    }
    // The vectors are orthonormal in exact arithmetic; restore that after
    // rounding, which the Gram route amplifies (two passes of Gram-Schmidt).
    for _ in 0..2 {
        for j in 0..rank {
            let (done, rest) = vectors.split_at_mut(j * dim);
            let vector = &mut rest[..dim];
            for k in 0..j {
                let other = &done[k * dim..(k + 1) * dim];
                let projection: f64 = other.iter().zip(vector.iter()).map(|(a, b)| a * b).sum();
                for (x, &o) in vector.iter_mut().zip(other) {
                    *x -= projection * o;
                }
            }
            let norm = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !(norm.is_finite() && norm > 0.0) {
                return None;
            }
            vector.iter_mut().for_each(|x| *x /= norm);
        }
    }
    let values: Vec<f64> = chosen
        .iter()
        .map(|&j| lambda[j].clamp(EIGENVALUE_BOUNDS.0, EIGENVALUE_BOUNDS.1))
        .collect();
    if vectors.iter().chain(&values).any(|x| !x.is_finite()) {
        return None;
    }
    Some((vectors, values))
}

/// `lhs * rhs`, without parallelism.
fn product(lhs: MatRef<'_, f64>, rhs: MatRef<'_, f64>) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(lhs.nrows(), rhs.ncols());
    matmul(out.as_mut(), lhs, rhs, None, 1.0, SERIAL);
    out
}

/// Eigenvalues (ascending) and eigenvectors (as columns) of a symmetric
/// matrix, from its lower triangle; `None` if any is not finite.
fn symmetric_eigen(matrix: MatRef<'_, f64>) -> Option<(Vec<f64>, Mat<f64>)> {
    let n = matrix.nrows();
    for j in 0..n {
        for i in 0..n {
            if !matrix.read(i, j).is_finite() {
                return None;
            }
        }
    }
    if n == 0 {
        return Some((Vec::new(), Mat::zeros(0, 0)));
    }
    // faer's own symmetric EVD finishes with divide and conquer above 32
    // rows, and 0.19.4's asserts on some matrices with clustered
    // eigenvalues, which `gamma I + P P^T` always has when there are fewer
    // draws than dimensions (tridiag_real_evd.rs:357 stopped a 100-d study
    // fit). This takes faer's steps with the implicit QR iteration, which
    // faer itself uses up to 32 rows, in place of divide and conquer:
    // Householder tridiagonalization, QR on the tridiagonal, and the
    // Householder sequence applied back to its eigenvectors.
    let mut trid = matrix.to_owned();
    let blocksize = recommended_blocksize::<f64>(n - 1, n - 1);
    let mut householder = Mat::<f64>::zeros(blocksize, n - 1);
    let request = StackReq::try_any_of([
        tridiagonalize_in_place_req::<f64>(n, SERIAL).ok()?,
        apply_block_householder_sequence_on_the_left_in_place_req::<f64>(n - 1, blocksize, n)
            .ok()?,
    ])
    .ok()?;
    let mut buffer = GlobalPodBuffer::new(request);
    tridiagonalize_in_place(
        trid.as_mut(),
        householder.as_mut().transpose_mut(),
        SERIAL,
        PodStack::new(&mut buffer),
    );
    let mut start = 0;
    while start < n - 1 {
        let size = blocksize.min(n - 1 - start);
        let mut block = householder.as_mut().submatrix_mut(0, start, size, size);
        for j in 0..size {
            block.write(j, j, block.read(0, j));
        }
        let essentials = trid.as_ref().submatrix(1, 0, n - 1, n);
        let essentials = essentials.submatrix(start, start, n - 1 - start, size);
        upgrade_householder_factor(block, essentials, size, 1, SERIAL);
        start += size;
    }
    let mut diagonal: Vec<f64> = (0..n).map(|i| trid.read(i, i)).collect();
    let mut offdiagonal: Vec<f64> = (0..n - 1).map(|i| trid.read(i + 1, i)).collect();
    // faer's QR iteration returns without touching the vectors for one row,
    // so they start as the identity rather than zero.
    let mut tridiagonal_vectors = Mat::<f64>::identity(n, n);
    compute_tridiag_real_evd_qr_algorithm(
        &mut diagonal,
        &mut offdiagonal,
        Some(tridiagonal_vectors.as_mut()),
        f64::EPSILON,
        f64::MIN_POSITIVE,
    );
    apply_block_householder_sequence_on_the_left_in_place_with_conj(
        trid.as_ref().submatrix(1, 0, n - 1, n - 1),
        householder.as_ref(),
        Conj::No,
        tridiagonal_vectors.as_mut().subrows_mut(1, n - 1),
        SERIAL,
        PodStack::new(&mut buffer),
    );
    accept_eigenpairs(matrix, diagonal, &offdiagonal, tridiagonal_vectors)
}

/// The eigenpairs the QR iteration returned for `matrix`, sorted ascending,
/// or `None` when they cannot be trusted. faer's iteration stops after a
/// fixed number of sweeps without saying whether it converged; it zeroes
/// each off-diagonal entry as it splits there, so one left nonzero means it
/// stopped early. The residual `|A V - V diag(s)|`, relative to the largest
/// eigenvalue, checks that each pair is an eigenpair, and `|V^T V - I|`
/// that together they are a basis: exact eigenpairs can repeat a vector
/// and still have no residual.
fn accept_eigenpairs(
    matrix: MatRef<'_, f64>,
    diagonal: Vec<f64>,
    offdiagonal: &[f64],
    vectors: Mat<f64>,
) -> Option<(Vec<f64>, Mat<f64>)> {
    let n = diagonal.len();
    if diagonal.iter().any(|x| !x.is_finite()) || offdiagonal.iter().any(|&x| x != 0.0) {
        return None;
    }
    let scale = diagonal.iter().fold(0.0f64, |acc, x| acc.max(x.abs()));
    let applied = product(matrix, vectors.as_ref());
    let limit = EIGEN_RESIDUAL * n as f64 * scale;
    for (j, &value) in diagonal.iter().enumerate() {
        for i in 0..n {
            let residual = (applied.read(i, j) - vectors.read(i, j) * value).abs();
            if residual.is_nan() || residual > limit {
                return None;
            }
        }
    }
    let gram = product(vectors.transpose(), vectors.as_ref());
    for j in 0..n {
        for i in 0..n {
            let target = if i == j { 1.0 } else { 0.0 };
            let error = (gram.read(i, j) - target).abs();
            if error.is_nan() || error > EIGEN_RESIDUAL * n as f64 {
                return None;
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| diagonal[a].total_cmp(&diagonal[b]));
    let values = order.iter().map(|&j| diagonal[j]).collect();
    let u = Mat::<f64>::from_fn(n, n, |i, j| vectors.read(i, order[j]));
    Some((values, u))
}

/// The geometric mean of `a` and `b^-1`, the symmetric positive definite
/// `S` that solves `S b S = a`; both must be symmetric positive definite.
///
/// The textbook form `b^-1/2 (b^1/2 a b^1/2)^1/2 b^-1/2`, which nuts-rs
/// uses, takes a square root of an inner matrix whose condition number can
/// reach the product of `a`'s and `b`'s. With `a = b` at 1e9 that is 1e18:
/// the inner matrix's small eigenvalues are lost to rounding, though the
/// answer is exactly `I`, and a chain started far out in 50 standard
/// normals got eigenvalues down to 0.19. Rounding moves each computed
/// eigenvalue of the inner matrix by about the machine epsilon times the
/// largest, so their computed spread shows when this happened. The textbook
/// form is kept when the spread is at most `INNER_CONDITION`, which is the
/// usual case and the cheaper one; otherwise `accurate_geometric_mean`
/// recomputes `S` without squaring anything.
fn spd_geometric_mean(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Option<Mat<f64>> {
    let (values, vectors) = symmetric_eigen(b)?;
    if values.iter().any(|&v| v <= 0.0) {
        return None;
    }
    let root = matrix_function(&values, &vectors, f64::sqrt);
    let inner = symmetrize(product(product(root.as_ref(), a).as_ref(), root.as_ref()));
    let (inner_values, inner_vectors) = symmetric_eigen(inner.as_ref())?;
    let smallest = inner_values.first().copied().unwrap_or(1.0);
    let largest = inner_values.last().copied().unwrap_or(1.0);
    if !(smallest > 0.0 && largest <= INNER_CONDITION * smallest) {
        return accurate_geometric_mean(a, b);
    }
    let inverse_root = matrix_function(&values, &vectors, |v| 1.0 / v.sqrt());
    let inner_root = matrix_function(&inner_values, &inner_vectors, f64::sqrt);
    let mean = product(
        product(inverse_root.as_ref(), inner_root.as_ref()).as_ref(),
        inverse_root.as_ref(),
    );
    Some(symmetrize(mean))
}

/// Whether `s b s = a` holds to `MEAN_RESIDUAL` in `a`'s own scale. With
/// `a = V diag(l) V^T`, the residual `R = s b s - a` is taken to `V^T R V`,
/// each entry `(i, j)` is reduced by what rounding in `s b s` can explain
/// and divided by `sqrt(l_i) sqrt(l_j)`, and the Frobenius norm of the
/// result must be at most `MEAN_RESIDUAL`. Then `s b s` lies between
/// `(1 - MEAN_RESIDUAL) a` and `(1 + MEAN_RESIDUAL) a` up to that rounding,
/// so `s` is the exact mean for such an `a`, and each of its eigenvalues is
/// within a factor `sqrt(1 +- MEAN_RESIDUAL)` of the exact mean's. Measured
/// along the coordinate axes instead, an error in a direction where `a` is
/// small but which is not an axis is hidden by the large entries.
fn solves_mean_equation(s: MatRef<'_, f64>, a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> bool {
    let Some((values, vectors)) = symmetric_eigen(a) else {
        return false;
    };
    if values.iter().any(|&v| v.is_nan() || v <= 0.0) {
        return false;
    }
    let m = a.nrows();
    let sbs = product(product(s, b).as_ref(), s);
    let residual = Mat::<f64>::from_fn(m, m, |i, j| sbs.read(i, j) - a.read(i, j));
    let rotated = product(
        product(vectors.transpose(), residual.as_ref()).as_ref(),
        vectors.as_ref(),
    );
    // The rounding in a computed product of three m x m matrices, in the
    // Frobenius norm, ordered so that it does not overflow first.
    let (s_norm, b_norm) = (frobenius(s), frobenius(b));
    let rounding = (m as f64 * f64::EPSILON * s_norm) * b_norm * s_norm;
    if !rounding.is_finite() {
        return false;
    }
    let mut total = 0.0;
    for j in 0..m {
        for i in 0..m {
            let excess = (rotated.read(i, j).abs() - rounding).max(0.0);
            // Roots first: the product of two tiny eigenvalues can underflow.
            let whitened = excess / (values[i].sqrt() * values[j].sqrt());
            total += whitened * whitened;
        }
    }
    // A NaN anywhere fails the comparison.
    total.sqrt() <= MEAN_RESIDUAL
}

/// The Frobenius norm, scaled by the largest entry so that neither
/// squaring a large entry overflows nor squaring a small one underflows.
fn frobenius(matrix: MatRef<'_, f64>) -> f64 {
    let (rows, cols) = (matrix.nrows(), matrix.ncols());
    let peak = (0..cols)
        .flat_map(|j| (0..rows).map(move |i| (i, j)))
        .fold(0.0f64, |acc, (i, j)| acc.max(matrix.read(i, j).abs()));
    if !(peak > 0.0 && peak.is_finite()) {
        return peak;
    }
    let mut sum = 0.0;
    for j in 0..cols {
        for i in 0..rows {
            let x = matrix.read(i, j) / peak;
            sum += x * x;
        }
    }
    peak * sum.sqrt()
}

/// `S` with `S b S = a`, computed without squaring a condition number.
/// With `a = M M^T` and `b = L L^T` (Cholesky), `T = L^T S L` satisfies
/// `T^2 = W^T W` for `W = M^T L`, so `T` is the symmetric polar factor of
/// `W`. It comes from the eigenpairs of `[[0, W], [W^T, 0]]`, whose
/// eigenvalues are plus and minus the singular values of `W`: twice the
/// lower right block of that matrix's positive part is `T`. Then
/// `S = L^-T T L^-1`. No condition number is squared, but the Cholesky
/// factors still round: a direction in which `a` or `b` has an eigenvalue
/// near the machine epsilon times its largest is not resolved, whatever
/// the other matrix. The eigenproblem is twice the size, which made this
/// about 3.5 times as slow as the textbook form at 100 and 200 rows in a
/// timing probe that is not kept with the benchmark records.
fn accurate_geometric_mean(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Option<Mat<f64>> {
    let m = a.nrows();
    let lower_a = cholesky(a)?;
    let lower_b = cholesky(b)?;
    let w = product(lower_a.transpose(), lower_b.as_ref());
    let augmented = Mat::<f64>::from_fn(2 * m, 2 * m, |i, j| match (i < m, j < m) {
        (true, false) => w.read(i, j - m),
        (false, true) => w.read(j, i - m),
        _ => 0.0,
    });
    let (values, vectors) = symmetric_eigen(augmented.as_ref())?;
    let positive: Vec<usize> = (0..2 * m).filter(|&k| values[k] > 0.0).collect();
    let weighted = Mat::<f64>::from_fn(m, positive.len(), |i, k| {
        vectors.read(m + i, positive[k]) * (2.0 * values[positive[k]]).sqrt()
    });
    let t = product(weighted.as_ref(), weighted.transpose());
    // S = L^-T T L^-1: solve L^T X = T, then L^T S^T = X^T.
    let x = solve_lower_transposed(lower_b.as_ref(), t.as_ref());
    let mean = solve_lower_transposed(lower_b.as_ref(), x.transpose());
    let mean = symmetrize(mean);
    for j in 0..m {
        for i in 0..m {
            if !mean.read(i, j).is_finite() {
                return None;
            }
        }
    }
    Some(mean)
}

/// The lower Cholesky factor of a symmetric matrix, from its lower
/// triangle; `None` unless the matrix is positive definite.
fn cholesky(matrix: MatRef<'_, f64>) -> Option<Mat<f64>> {
    let n = matrix.nrows();
    let mut lower = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        let mut pivot = matrix.read(j, j);
        for k in 0..j {
            pivot -= lower.read(j, k) * lower.read(j, k);
        }
        if !(pivot.is_finite() && pivot > 0.0) {
            return None;
        }
        let pivot = pivot.sqrt();
        lower.write(j, j, pivot);
        for i in j + 1..n {
            let mut entry = matrix.read(i, j);
            for k in 0..j {
                entry -= lower.read(i, k) * lower.read(j, k);
            }
            lower.write(i, j, entry / pivot);
        }
    }
    Some(lower)
}

/// `X` with `L^T X = rhs`, for lower triangular `L`, by back substitution.
fn solve_lower_transposed(lower: MatRef<'_, f64>, rhs: MatRef<'_, f64>) -> Mat<f64> {
    let n = lower.nrows();
    let mut x = rhs.to_owned();
    for c in 0..x.ncols() {
        for i in (0..n).rev() {
            let mut value = x.read(i, c);
            for k in i + 1..n {
                value -= lower.read(k, i) * x.read(k, c);
            }
            x.write(i, c, value / lower.read(i, i));
        }
    }
    x
}

/// `V f(S) V^T` for the eigendecomposition `V S V^T` of a symmetric matrix.
fn matrix_function(values: &[f64], vectors: &Mat<f64>, f: impl Fn(f64) -> f64) -> Mat<f64> {
    let n = values.len();
    let scaled = Mat::<f64>::from_fn(n, n, |i, j| vectors.read(i, j) * f(values[j]));
    product(scaled.as_ref(), vectors.transpose())
}

fn symmetrize(matrix: Mat<f64>) -> Mat<f64> {
    let n = matrix.nrows();
    Mat::<f64>::from_fn(n, n, |i, j| 0.5 * (matrix.read(i, j) + matrix.read(j, i)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, StandardNormal};

    /// `count` draws from N(mean, Sigma) for `Sigma = L L^T`, with the
    /// gradients of its log density, `-Sigma^-1 (x - mean)`.
    fn gaussian_points(
        lower: &[f64],
        mean: &[f64],
        count: usize,
        seed: u64,
    ) -> Vec<(Vec<f64>, Vec<f64>)> {
        let d = mean.len();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..count)
            .map(|_| {
                let z: Vec<f64> = (0..d).map(|_| StandardNormal.sample(&mut rng)).collect();
                // x - mean = L z, and Sigma^-1 L z = L^-T z.
                let x: Vec<f64> = (0..d)
                    .map(|i| mean[i] + (0..=i).map(|k| lower[i * d + k] * z[k]).sum::<f64>())
                    .collect();
                let mut g = z.clone();
                for i in (0..d).rev() {
                    let mut sum = g[i];
                    for k in i + 1..d {
                        sum -= lower[k * d + i] * g[k];
                    }
                    g[i] = sum / lower[i * d + i];
                }
                g.iter_mut().for_each(|v| *v = -*v);
                (x, g)
            })
            .collect()
    }

    fn covariance_of(metric: &LowRankMetric) -> Vec<f64> {
        metric.covariance()
    }

    #[test]
    fn the_fisher_diagonal_is_exact_for_a_diagonal_gaussian_from_few_draws() {
        // var(x) / var(g) = sigma^2 / sigma^-2 for every sample of any
        // size, because g = -x / sigma^2 exactly.
        let sds = [0.01, 1.0, 30.0, 1e3];
        let mut lower = vec![0.0; 16];
        for i in 0..4 {
            lower[i * 4 + i] = sds[i];
        }
        let points = gaussian_points(&lower, &[1.0, -2.0, 0.0, 5.0], 3, 1);
        let mut moments = DrawGradMoments::new(4);
        for (x, g) in &points {
            moments.update(x, g);
        }
        let mut variances = vec![1.0; 4];
        fisher_variances(&moments.draw_m2, &moments.grad_m2, &mut variances);
        for (v, sd) in variances.iter().zip(sds) {
            assert!((v / (sd * sd) - 1.0).abs() < 1e-9, "{v} vs {}", sd * sd);
        }
    }

    #[test]
    fn unusable_coordinates_keep_their_variance() {
        let mut variances = vec![7.0, 7.0, 7.0];
        fisher_variances(&[0.0, 1.0, 4.0], &[0.0, 0.0, 1.0], &mut variances);
        // 0/0 is NaN and 1/0 infinite; only the last is usable.
        assert_eq!(variances, vec![7.0, 7.0, 2.0]);
        let initial = initial_metric(&[2.0, 0.0, f64::NAN]);
        let blocks = initial.inverse_metric_blocks();
        // No correction, so it is reported as a diagonal block.
        assert!(!blocks[0].dense);
        assert!((blocks[0].values[0] - 0.5).abs() < 1e-15);
        assert!((blocks[0].values[1] / 1e20 - 1.0).abs() < 1e-15);
        assert!((blocks[0].values[2] - 1.0).abs() < 1e-15);
    }

    /// A 30-dimensional Gaussian whose covariance is the identity plus two
    /// strong directions, with per-coordinate scales.
    fn spiked_lower() -> (Vec<f64>, Vec<f64>) {
        let d = 30;
        let scale: Vec<f64> = (0..d).map(|i| 0.5 + (i % 5) as f64).collect();
        let a: Vec<f64> = (0..d).map(|i| ((i as f64) * 0.7).sin()).collect();
        let b: Vec<f64> = (0..d).map(|i| ((i as f64) * 1.3).cos()).collect();
        let mut cov = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let inner =
                    if i == j { 1.0 } else { 0.0 } + 50.0 * a[i] * a[j] + 20.0 * b[i] * b[j];
                cov[i * d + j] = scale[i] * inner * scale[j];
            }
        }
        let mut lower = cov.clone();
        for i in 0..d {
            for j in 0..=i {
                let mut sum = lower[i * d + j];
                for k in 0..j {
                    sum -= lower[i * d + k] * lower[j * d + k];
                }
                lower[i * d + j] = if i == j {
                    sum.sqrt()
                } else {
                    sum / lower[j * d + j]
                };
            }
            for j in i + 1..d {
                lower[i * d + j] = 0.0;
            }
        }
        (lower, cov)
    }

    #[test]
    fn the_low_rank_metric_recovers_a_spiked_gaussian() {
        let (lower, cov) = spiked_lower();
        let d = 30;
        let points = gaussian_points(&lower, &vec![0.5; d], 200, 3);
        let metric = estimate_low_rank(
            points.iter(),
            points.len(),
            &vec![1.0; d],
            &LowRankSettings::default(),
        );
        // The two spikes must be found; noise directions may be kept too.
        assert!(metric.rank() >= 2, "rank {}", metric.rank());
        // Orthonormal directions.
        for j in 0..metric.rank() {
            for k in 0..metric.rank() {
                let dot: f64 = (0..d)
                    .map(|i| metric.vectors[j * d + i] * metric.vectors[k * d + i])
                    .sum();
                let expected = if j == k { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-10);
            }
        }
        // The estimate whitens the target: Sigma_hat^-1/2 Sigma
        // Sigma_hat^-1/2 has eigenvalues near 1, where the target's own
        // correlation matrix has a condition number near 70 times larger.
        let estimate = covariance_of(&metric);
        let condition = whitened_condition(&estimate, &cov, d);
        let diagonal: Vec<f64> = (0..d * d)
            .map(|k| if k % (d + 1) == 0 { cov[k] } else { 0.0 })
            .collect();
        let diagonal_condition = whitened_condition(&diagonal, &cov, d);
        assert!(condition < 4.0, "low-rank condition {condition}");
        assert!(
            diagonal_condition > 100.0,
            "diagonal condition {diagonal_condition}"
        );

        // A rank cap keeps the strongest directions only.
        let capped = estimate_low_rank(
            points.iter(),
            points.len(),
            &vec![1.0; d],
            &LowRankSettings {
                max_rank: Some(1),
                ..LowRankSettings::default()
            },
        );
        assert_eq!(capped.rank(), 1);
        let strongest = metric
            .values
            .iter()
            .map(|v| v.ln().abs())
            .fold(0.0f64, f64::max);
        assert!((capped.values[0].ln().abs() - strongest).abs() < 1e-9);
        let index = (0..metric.rank())
            .max_by(|&a, &b| {
                let (a, b) = (metric.values[a].ln().abs(), metric.values[b].ln().abs());
                a.total_cmp(&b)
            })
            .unwrap();
        let alignment: f64 = (0..d)
            .map(|i| capped.vectors[i] * metric.vectors[index * d + i])
            .sum();
        assert!(
            (alignment.abs() - 1.0).abs() < 1e-9,
            "alignment {alignment}"
        );
    }

    /// Condition number of `estimate^-1/2 target estimate^-1/2`.
    fn whitened_condition(estimate: &[f64], target: &[f64], d: usize) -> f64 {
        let e = Mat::<f64>::from_fn(d, d, |i, j| estimate[i * d + j]);
        let t = Mat::<f64>::from_fn(d, d, |i, j| target[i * d + j]);
        let (values, vectors) = symmetric_eigen(e.as_ref()).unwrap();
        let inverse_root = matrix_function(&values, &vectors, |v| 1.0 / v.sqrt());
        let whitened = symmetrize(product(
            product(inverse_root.as_ref(), t.as_ref()).as_ref(),
            inverse_root.as_ref(),
        ));
        let (w, _) = symmetric_eigen(whitened.as_ref()).unwrap();
        w[d - 1] / w[0]
    }

    #[test]
    fn both_bases_give_the_same_low_rank_metric() {
        // Twelve draws in thirty dimensions: the centered draws and
        // gradients span at most 22 dimensions, and the Gram route works
        // inside that span.
        // The ridge makes the matrices whose geometric mean is taken
        // ill-conditioned (eigenvalues from 1 to near 1e7), so the routes
        // agree to about 1e-5 relative, not to rounding.
        let (lower, _) = spiked_lower();
        let points = gaussian_points(&lower, &[0.0; 30], 12, 8);
        let settings = LowRankSettings::default();
        let estimate = |gram| estimate_low_rank_by(points.iter(), 12, &[1.0; 30], &settings, gram);
        let (by_gram, by_axes) = (estimate(true), estimate(false));
        assert!(by_gram.rank() > 0);
        assert_eq!(by_gram.rank(), by_axes.rank());
        let (a, b) = (covariance_of(&by_gram), covariance_of(&by_axes));
        let scale = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-4 * scale, "{x} vs {y}");
        }
    }

    #[test]
    fn the_eigensolver_handles_one_row() {
        // faer's QR iteration leaves the vectors alone for one row.
        let one = Mat::<f64>::from_fn(1, 1, |_, _| 3.0);
        let (values, vectors) = symmetric_eigen(one.as_ref()).unwrap();
        assert_eq!(values, vec![3.0]);
        assert_eq!(vectors.read(0, 0).abs(), 1.0);
    }

    #[test]
    fn the_eigensolver_handles_clustered_eigenvalues() {
        // gamma I + P P^T with 40 draws in 100 dimensions: 60 eigenvalues
        // equal gamma, the shape that stopped faer's divide and conquer.
        let mut rng = ChaCha8Rng::seed_from_u64(31);
        let (n, k) = (100, 40);
        let p = Mat::<f64>::from_fn(n, k, |_, _| StandardNormal.sample(&mut rng));
        let mut a = product(p.as_ref(), p.transpose());
        for i in 0..n {
            a.write(i, i, a.read(i, i) + 1e-5);
        }
        let (values, vectors) = symmetric_eigen(a.as_ref()).unwrap();
        assert!(values.windows(2).all(|w| w[0] <= w[1]));
        let clustered = values.iter().filter(|&&v| (v - 1e-5).abs() < 1e-9).count();
        assert_eq!(clustered, n - k);
        let scale = values[n - 1];
        let gram = product(vectors.transpose(), vectors.as_ref());
        let rebuilt = matrix_function(&values, &vectors, |v| v);
        for i in 0..n {
            for j in 0..n {
                let identity = if i == j { 1.0 } else { 0.0 };
                assert!((gram.read(i, j) - identity).abs() < 1e-10);
                assert!((rebuilt.read(i, j) - a.read(i, j)).abs() < 1e-11 * scale);
            }
        }
    }

    #[test]
    fn the_geometric_mean_solves_its_riccati_equation() {
        let a = Mat::<f64>::from_fn(3, 3, |i, j| {
            [[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]][i][j]
        });
        let b = Mat::<f64>::from_fn(3, 3, |i, j| {
            [[2.0, -0.3, 0.0], [-0.3, 1.0, 0.4], [0.0, 0.4, 5.0]][i][j]
        });
        let s = spd_geometric_mean(a.as_ref(), b.as_ref()).unwrap();
        let sbs = product(product(s.as_ref(), b.as_ref()).as_ref(), s.as_ref());
        for i in 0..3 {
            for j in 0..3 {
                assert!((sbs.read(i, j) - a.read(i, j)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn the_schedule_switches_windows_as_nuts_rs_does() {
        // Every draw moves; record the iterations at which the window
        // switches, by watching the background count drop.
        let warmup = 1000;
        let mut adaptation =
            GradientAdaptation::new(MetricKind::FisherDiagonal, warmup, &[0.0; 2], &[1.0; 2]);
        let mut mass = initial_metric(&[1.0; 2]);
        let mut switches = Vec::new();
        let mut updates = 0;
        for iter in 0..warmup {
            let before = adaptation.estimator.background_count();
            let q = [iter as f64 + 1.0, (iter as f64).sin()];
            if adaptation
                .after_transition(iter, &q, &[-q[0], -q[1] * 2.0], &mut mass)
                .is_some()
            {
                updates += 1;
            }
            if adaptation.estimator.background_count() < before {
                switches.push(iter);
            }
        }
        // Early phase (300 draws): windows of 10, the first holding the
        // initial point; then 80 and 120, after which a window of 180 is
        // the foreground and the next, of 270, no longer fits before
        // iteration 850.
        let mut expected: Vec<usize> = (8..300).step_by(10).collect();
        expected.extend([378, 498]);
        assert_eq!(switches, expected);
        // The diagonal updates after every draw up to iteration 850 once it
        // has three draws.
        assert_eq!(updates, 849);
    }

    #[test]
    fn an_unconverged_eigendecomposition_is_rejected() {
        // What faer's QR iteration leaves when it stops at its sweep limit:
        // an off-diagonal entry not yet zero, and pairs that are not
        // eigenpairs. They are finite, so a check on finiteness alone
        // accepted them.
        let matrix = Mat::<f64>::from_fn(2, 2, |i, j| if i == j { 2.0 } else { 1.0 });
        let identity = Mat::<f64>::identity(2, 2);
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let vectors = Mat::<f64>::from_fn(2, 2, |i, j| if i == 1 && j == 0 { -h } else { h });
        // The true pairs with an off-diagonal entry left over: only the
        // convergence check rejects these.
        assert!(
            accept_eigenpairs(matrix.as_ref(), vec![1.0, 3.0], &[1e-3], vectors.clone()).is_none()
        );
        // Pairs that are not eigenpairs, with the off-diagonal cleared:
        // the residual rejects these.
        assert!(accept_eigenpairs(matrix.as_ref(), vec![2.0, 2.0], &[0.0], identity).is_none());
        // Exact eigenpairs that are not a basis: e_2 twice for diag(1, 2).
        // Every residual is zero, and V diag(s) V^T would be diag(0, 4).
        let diagonal = Mat::<f64>::from_fn(2, 2, |i, j| if i == j { (i + 1) as f64 } else { 0.0 });
        let repeated = Mat::<f64>::from_fn(2, 2, |i, _| if i == 1 { 1.0 } else { 0.0 });
        assert!(accept_eigenpairs(diagonal.as_ref(), vec![2.0, 2.0], &[0.0], repeated).is_none());
        // The true pairs pass.
        let (values, _) =
            accept_eigenpairs(matrix.as_ref(), vec![1.0, 3.0], &[0.0], vectors).unwrap();
        assert_eq!(values, vec![1.0, 3.0]);
    }

    #[test]
    fn the_fisher_diagonal_is_exact_far_from_the_origin() {
        // Positions near 1e15 are 0.125 apart, and the gradient of
        // N(1e15, 2^2) is exact at each of them, so var(x) / var(g) is 16
        // exactly; a running mean taken at 1e15 rounds it away.
        let mean = 1e15;
        let offsets = [-2.5, 1.0, 3.125, -0.75, 0.5, -1.875, 2.25, 0.0, -3.0, 1.5];
        let points: Vec<(Vec<f64>, Vec<f64>)> = offsets
            .iter()
            .map(|&o| {
                let x: f64 = mean + o;
                (vec![x], vec![-(x - mean) / 4.0])
            })
            .collect();
        let mut moments = DrawGradMoments::new(1);
        for (x, g) in &points {
            moments.update(x, g);
        }
        let mut variances = [1.0];
        fisher_variances(&moments.draw_m2, &moments.grad_m2, &mut variances);
        assert!((variances[0] / 4.0 - 1.0).abs() < 1e-12, "{}", variances[0]);
        let metric = estimate_low_rank(
            points.iter(),
            points.len(),
            &[1.0],
            &LowRankSettings::default(),
        );
        assert!((metric.scale[0].powi(2) / 4.0 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn standard_normals_need_no_correction() {
        // For N(0, I) the gradient is minus the draw, so C_x = C_g, their
        // geometric mean with C_g^-1 is the identity, and no direction may
        // be kept, whatever the window's length against the dimension.
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        for d in [5usize, 20, 50] {
            for n in [3usize, 10, 24, 25, 26, 60, 120] {
                let points: Vec<(Vec<f64>, Vec<f64>)> = (0..n)
                    .map(|_| {
                        let x: Vec<f64> = (0..d).map(|_| StandardNormal.sample(&mut rng)).collect();
                        let g = x.iter().map(|v| -v).collect();
                        (x, g)
                    })
                    .collect();
                let metric =
                    estimate_low_rank(points.iter(), n, &vec![1.0; d], &LowRankSettings::default());
                assert_eq!(metric.rank(), 0, "d {d}, n {n}: values {:?}", metric.values);
            }
        }
    }

    #[test]
    fn the_mean_of_a_badly_conditioned_matrix_and_its_inverse_is_the_identity() {
        // S b S = a with a = b has the solution I whatever b's condition.
        // Forming b^1/2 a b^1/2 squares the condition number, and at 1e9
        // the small eigenvalues are lost: a chain started at 5 in each of
        // 50 standard normals got eigenvalues down to 0.19 this way.
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        for (m, ridge) in [(2usize, 1e-9), (10, 1e-9), (40, 1e-10), (40, 1e-6)] {
            let directions = 3.min(m);
            let p = Mat::<f64>::from_fn(m, directions, |_, _| {
                let z: f64 = StandardNormal.sample(&mut rng);
                z
            });
            let mut a = product(p.as_ref(), p.transpose());
            let largest = (0..m).map(|i| a.read(i, i)).fold(0.0f64, f64::max);
            for j in 0..m {
                for i in 0..m {
                    let added = if i == j { ridge } else { 0.0 };
                    a.write(i, j, a.read(i, j) / largest + added);
                }
            }
            let mean = spd_geometric_mean(a.as_ref(), a.as_ref()).expect("a mean");
            let error = (0..m)
                .flat_map(|j| (0..m).map(move |i| (i, j)))
                .map(|(i, j)| (mean.read(i, j) - if i == j { 1.0 } else { 0.0 }).abs())
                .fold(0.0f64, f64::max);
            assert!(error < 1e-4, "m {m} ridge {ridge}: largest error {error}");
        }
    }

    #[test]
    fn the_mean_solves_its_equation_for_unequal_matrices() {
        let mut rng = ChaCha8Rng::seed_from_u64(10);
        let m = 12;
        let random_spd = |rng: &mut ChaCha8Rng, ridge: f64| {
            let p = Mat::<f64>::from_fn(m, 4, |_, _| {
                let z: f64 = StandardNormal.sample(rng);
                z
            });
            let mut a = product(p.as_ref(), p.transpose());
            for i in 0..m {
                a.write(i, i, a.read(i, i) + ridge);
            }
            a
        };
        let a = random_spd(&mut rng, 1e-3);
        let b = random_spd(&mut rng, 1e-2);
        // `spd_geometric_mean`, and the polar route called directly.
        for s in [
            spd_geometric_mean(a.as_ref(), b.as_ref()).expect("a mean"),
            accurate_geometric_mean(a.as_ref(), b.as_ref()).expect("a mean"),
        ] {
            let sbs = product(product(s.as_ref(), b.as_ref()).as_ref(), s.as_ref());
            let scale = (0..m).map(|i| a.read(i, i)).fold(0.0f64, f64::max);
            for j in 0..m {
                for i in 0..m {
                    assert!((sbs.read(i, j) - a.read(i, j)).abs() < 1e-8 * scale);
                    assert_eq!(s.read(i, j), s.read(j, i));
                }
            }
            let (values, _) = symmetric_eigen(s.as_ref()).expect("eigenvalues");
            assert!(values[0] > 0.0);
        }
    }

    #[test]
    fn a_huge_ridge_does_not_overflow() {
        // Sums of squares near 8e306 and a valid ridge of 1.75e308 overflowed
        // when added before scaling, and the whole update was dropped. The
        // two matrices are equal, so the correction is empty and the
        // diagonal estimate, 4, must still be installed.
        let points: Vec<(Vec<f64>, Vec<f64>)> = [-4e153, 0.0, 4e153]
            .iter()
            .map(|&x: &f64| (vec![x], vec![-x / 4.0]))
            .collect();
        let settings = LowRankSettings {
            gamma: 1.75e308,
            ..LowRankSettings::default()
        };
        assert!(settings.validate().is_ok());
        let metric = estimate_low_rank(points.iter(), 3, &[1.0], &settings);
        assert_eq!(metric.rank(), 0);
        assert!((metric.scale[0].powi(2) / 4.0 - 1.0).abs() < 1e-12);
        // Giving up on the correction also leaves rank 0 and the variance,
        // so check that the correction itself was computed, by both routes.
        // The Gram route gave up here until Z was rescaled: Z^T Z of entries
        // near 2e153 overflowed in the eigensolver. Here the draws lie along
        // (1, 1) and the gradients along (1, -1), so only a ridge that
        // swamps both, as this one does, leaves the correction empty; with
        // the default ridge the same points give two directions.
        let points: Vec<(Vec<f64>, Vec<f64>)> = [-4e153, 0.0, 4e153]
            .iter()
            .map(|&x: &f64| (vec![x, x], vec![-x / 4.0, x / 4.0]))
            .collect();
        let mut moments = DrawGradMoments::new(2);
        for (draw, grad) in &points {
            moments.update(draw, grad);
        }
        for gram in [false, true] {
            let variances = [4.0, 4.0];
            let correction =
                low_rank_correction(points.iter(), 3, &variances, &moments, &settings, gram);
            assert_eq!(correction, Some((Vec::new(), Vec::new())), "gram {gram}");
            let default = LowRankSettings::default();
            let (_, values) =
                low_rank_correction(points.iter(), 3, &variances, &moments, &default, gram)
                    .unwrap();
            assert_eq!(values.len(), 2, "gram {gram}: {values:?}");
        }
    }

    #[test]
    fn the_largest_finite_entries_are_rescaled() {
        // Draws of +-2^1022 over a standard deviation of 1/2 put 2^1023 in Z,
        // which needs the subnormal factor 2^-1023. Built as a normal number
        // the factor was 0, which erased Z and the ridge, and the update gave
        // up. Z is rescaled exactly, so the same points times 2^-100 must give
        // the same correction.
        let correction = |scale: f64, gram: bool| {
            let a = 2f64.powi(1022) * scale;
            let points: Vec<(Vec<f64>, Vec<f64>)> = [-a, 0.0, a]
                .iter()
                .map(|&x| (vec![x], vec![-x / 8.0]))
                .collect();
            let mut moments = DrawGradMoments::new(1);
            for (draw, grad) in &points {
                moments.update(draw, grad);
            }
            let settings = LowRankSettings::default();
            low_rank_correction(points.iter(), 3, &[0.25], &moments, &settings, gram)
        };
        for gram in [false, true] {
            let large = correction(1.0, gram).expect("the update gave up");
            assert_eq!(large.1.len(), 1, "gram {gram}");
            assert_eq!(
                Some(large),
                correction(2f64.powi(-100), gram),
                "gram {gram}"
            );
        }
    }

    fn matrix2(entries: [[f64; 2]; 2]) -> Mat<f64> {
        Mat::<f64>::from_fn(2, 2, |i, j| entries[i][j])
    }

    #[test]
    fn a_mean_off_in_a_small_coordinate_fails_the_residual_check() {
        // Products graded alike, as in a window where one coordinate moved
        // 1e5 times as far as the other: the exact mean is the identity.
        let a = matrix2([[1.0, 1e-6], [1e-6, 1e-10]]);
        let identity = matrix2([[1.0, 0.0], [0.0, 1.0]]);
        assert!(solves_mean_equation(
            identity.as_ref(),
            a.as_ref(),
            a.as_ref()
        ));
        // A correction of 1151 along the small coordinate, as a fit under an
        // earlier floor got: off by a factor of 1151^2 on a's own scale
        // there, but by at most 1.2e-3 against a's largest entry.
        let off = matrix2([[1.0, 0.0], [0.0, 1151.0]]);
        assert!(!solves_mean_equation(off.as_ref(), a.as_ref(), a.as_ref()));
    }

    #[test]
    fn a_mean_off_in_a_rotated_direction_fails_the_residual_check() {
        // The review's case: a = b has eigenvalue 1e-10 along (1, -1), so
        // the exact mean is the identity. This S has eigenvalue 1000 along
        // (1, -1). Entry by entry against the diagonal of a, the largest
        // residual was 5e-5 of the scale, and the old check passed it.
        let r = 1e-10;
        let a = matrix2([[1.0 + r, 1.0], [1.0, 1.0 + r]]);
        let identity = matrix2([[1.0, 0.0], [0.0, 1.0]]);
        assert!(solves_mean_equation(
            identity.as_ref(),
            a.as_ref(),
            a.as_ref()
        ));
        let off = matrix2([[500.5, -499.5], [-499.5, 500.5]]);
        assert!(!solves_mean_equation(off.as_ref(), a.as_ref(), a.as_ref()));
    }

    #[test]
    fn the_residual_check_bounds_the_relative_error_of_the_mean() {
        // S = c I for a = b gives S b S = c^2 a: a relative error of c^2 - 1
        // in every direction, sqrt(2) (c^2 - 1) in the Frobenius norm here.
        let r = 1e-10;
        let a = matrix2([[1.0 + r, 1.0], [1.0, 1.0 + r]]);
        let scaled = |c: f64| matrix2([[c, 0.0], [0.0, c]]);
        assert!(solves_mean_equation(
            scaled(1.0002).as_ref(),
            a.as_ref(),
            a.as_ref()
        ));
        assert!(!solves_mean_equation(
            scaled(1.0008).as_ref(),
            a.as_ref(),
            a.as_ref()
        ));
    }

    #[test]
    fn tiny_eigenvalues_do_not_fail_the_residual_check() {
        // The scale sqrt(l_i l_j) underflows to 0 for eigenvalues of 1e-200,
        // and 0 / 0 would reject an exact mean; sqrt(l_i) sqrt(l_j) does not.
        let a = matrix2([[1.0, 0.0], [0.0, 1e-200]]);
        let identity = matrix2([[1.0, 0.0], [0.0, 1.0]]);
        assert!(solves_mean_equation(
            identity.as_ref(),
            a.as_ref(),
            a.as_ref()
        ));
    }

    #[test]
    fn both_routes_floor_the_ridge_alike() {
        // The review's window: three centered draws in four coordinates
        // along u = (1, 1, 1, 1) / 2 and v = (1, -1, 1, -1) / 2, with the
        // draws' sums of squares 1e12 along u and 150 along v and the
        // gradients' 1e12 + 149 and 1, so every Fisher variance is 1. The
        // floor was relative to the largest diagonal entry, 2.5e11 along
        // the axes but 1e12 in the Gram basis, and the review computed the
        // correction along v as 2.59 by one route and 1.57 by the other, so
        // the cutoff of 2 kept it in one and dropped it in the other.
        let (p, q) = ((5e11f64).sqrt(), 5.0);
        let (pg, qg) = (((1e12 + 149.0) / 2.0f64).sqrt(), (1.0 / 6.0f64).sqrt());
        let u = [0.5, 0.5, 0.5, 0.5];
        let v = [0.5, -0.5, 0.5, -0.5];
        let point = |a: f64, b: f64| -> Vec<f64> { (0..4).map(|i| a * u[i] + b * v[i]).collect() };
        let points: Vec<(Vec<f64>, Vec<f64>)> = [(-1.0, 1.0), (0.0, -2.0), (1.0, 1.0)]
            .iter()
            .map(|&(a, b)| (point(a * p, b * q), point(a * pg, b * qg)))
            .collect();
        let settings = LowRankSettings::default();
        let estimate = |gram| estimate_low_rank_by(points.iter(), 3, &[1.0; 4], &settings, gram);
        let (by_gram, by_axes) = (estimate(true), estimate(false));
        assert_eq!(by_gram.rank(), by_axes.rank());
        let (a, b) = (covariance_of(&by_gram), covariance_of(&by_axes));
        let scale = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-4 * scale, "{x} vs {y}");
        }
    }

    #[test]
    fn sums_far_apart_are_clamped_not_dropped() {
        // 1e-200 / 1e200 underflows to 0, which kept the old variance; the
        // square root of the quotient, 1e-200, is below the clamp. With
        // 5e307 and 2e-320 the quotient of the roots overflows as well.
        let mut current = [3.0; 6];
        fisher_variances(
            &[1e-200, 1e200, 0.0, 1.0, 5e307, 2e-320],
            &[1e200, 1e-200, 1.0, 0.0, 2e-320, 5e307],
            &mut current,
        );
        let (low, high) = VARIANCE_BOUNDS;
        assert_eq!(current, [low, high, 3.0, 3.0, high, low]);
    }

    #[test]
    fn draws_that_did_not_move_are_skipped() {
        let mut adaptation =
            GradientAdaptation::new(MetricKind::FisherDiagonal, 100, &[0.0], &[1.0]);
        let mut mass = initial_metric(&[1.0]);
        adaptation.after_transition(0, &[0.0], &[1.0], &mut mass);
        assert_eq!(adaptation.estimator.background_count(), 1);
        adaptation.after_transition(1, &[1.0], &[1.0], &mut mass);
        assert_eq!(adaptation.estimator.background_count(), 2);
    }
}
