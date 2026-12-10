use crate::graph::Graph;
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

/// Largest parameter block that may receive a dense metric.
const DENSE_BLOCK_MAX_DIM: usize = 512;
/// Under [`MetricKind::Auto`], whether a window of `window_len` draws can
/// give a block of `dim` elements a dense metric: each half of the window
/// must hold more draws than the block has elements, or its sample
/// covariance is singular and [`dense_beats_diagonal`] has nothing to score
/// on. This is deliberately a low bar: a strongly correlated block gains an
/// order of magnitude in step size from even a noisy dense estimate, and the
/// decision rule keeps other blocks diagonal.
fn auto_window_can_be_dense(window_len: usize, dim: usize) -> bool {
    window_len / 2 > dim
}
const REGULARIZATION_WEIGHT: f64 = 5.0;
const BASE_JITTER: f64 = 1e-3;

/// How warmup estimates the metric.
///
/// `Auto`, `Diagonal` and `Dense` estimate the metric of each parameter
/// block from the draws in Stan's doubling windows, and give scalar
/// parameters a scalar metric. `FisherDiagonal` and `LowRank` estimate one
/// metric over every coordinate from the draws and the gradients at them
/// together, on nutpie's schedule (see `crate::gradient_metric`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MetricKind {
    /// Diagonal, except that a vector parameter of at most 512 elements gets a
    /// dense block from a window whose halves each hold more draws than it has
    /// elements, when a dense estimate from each half leaves the other half
    /// better conditioned than a diagonal one, on average over the two: by
    /// any amount in early windows and by a factor of 2 in the last one, and
    /// when the whole-window dense metric would also condition each half
    /// better than the whole-window diagonal one (see `dense_beats_diagonal`). Weakly correlated blocks are meant to stay
    /// diagonal, as under Stan's default metric; this is a statistical
    /// decision, not a guarantee. Dense blocks never span more than one
    /// vector parameter, and scalar parameters are always diagonal.
    #[default]
    Auto,
    /// Diagonal for every block, as Stan's default `diag_e` metric.
    Diagonal,
    /// Dense within every vector parameter of at most 512 elements,
    /// estimated from each window whatever its length; a window with fewer
    /// than two draws per element has its correlations shrunk toward zero so
    /// that a short window cannot give a near-singular estimate (see
    /// `shrink_correlations`).
    /// Unlike Stan's `dense_e`, which estimates one covariance over all
    /// parameters, there is no correlation across parameters or between
    /// scalar parameters.
    Dense,
    /// A diagonal metric whose variance for coordinate `i` is
    /// `sqrt(var(x_i) / var(g_i))`, from the draws `x` and the gradients `g`
    /// of the log density at them, clamped to `[1e-20, 1e20]`: the diagonal
    /// scaling that minimizes the sample Fisher divergence from the scaled
    /// target to a standard normal (Seyboldt, Carlson and Carpenter,
    /// arXiv:2603.18845), nutpie's default. For a Gaussian
    /// with diagonal covariance it is exact from a few draws, where the
    /// variance of the draws alone needs many. Warmup follows nutpie's
    /// schedule: the metric starts at `1 / |g|` from the initial gradient and
    /// is re-estimated after every draw, from windows of 10 draws in the
    /// first 30% of warmup and then of 80 draws or more, each half again as
    /// long as the last; the last 15% of warmup adapts only the step size.
    /// It covers every coordinate, scalar or not, so it applies to custom
    /// targets too.
    FisherDiagonal,
    /// The `FisherDiagonal` scale `S` with a low-rank correction across all
    /// coordinates, nutpie's `adaptation="low_rank"`: the inverse metric is
    /// `S (I + U (Lambda - I) U^T) S` for orthonormal directions `U` with
    /// eigenvalues `Lambda`. The directions are eigenvectors of the
    /// geometric mean of the scaled draws' covariance and the inverse of the
    /// scaled gradients' covariance, within the span of the window's draws
    /// and gradients, kept when their eigenvalue lies outside `[1 / c, c]`;
    /// see [`LowRankSettings`]. Applying the metric in a leapfrog step costs
    /// O(d (k + 1)) for `k` kept directions, which is below the O(d^2) of a
    /// dense metric while `k` is small; without a rank cap `k` can reach
    /// `min(d, 2n - 2)`, the dimension of the span of `n` centered draws
    /// and their gradients. This is the metric's share; the gradient is on
    /// top. Kept eigenvalues are clamped to `[1e-10, 1e10]`.
    /// Re-estimating it, every 20 draws and at each window switch, takes a
    /// few symmetric eigendecompositions of size `min(d, 2n)` for a window of
    /// `n` draws, and one of twice that size when the geometric mean needs
    /// its accurate form, and warmup keeps the window's draws and gradients
    /// in memory. Same schedule as `FisherDiagonal`.
    LowRank(LowRankSettings),
}

/// Parameters of [`MetricKind::LowRank`]. The defaults are nutpie's.
#[derive(Debug, Clone, Copy)]
pub struct LowRankSettings {
    /// Most directions the correction keeps, those whose eigenvalues are
    /// furthest from 1 on a log scale. `None`, the default as in nutpie,
    /// keeps every direction past the cutoff: at most `min(d, 2n - 2)` for a
    /// window of `n` draws.
    pub max_rank: Option<usize>,
    /// The cutoff `c`: a direction is kept when its eigenvalue `lambda`
    /// satisfies `lambda > c` or `lambda < 1 / c`. Must be a finite number
    /// above 1. Default 2.
    pub eigenvalue_cutoff: f64,
    /// The ridge `gamma`: the scaled draws' and gradients' sums of squares
    /// `P P^T` in the window's subspace enter as `I + P P^T / gamma`, which
    /// keeps both positive definite when the window has fewer draws than
    /// dimensions. Must be finite and positive. Default 1e-5.
    pub gamma: f64,
}

impl Default for LowRankSettings {
    fn default() -> Self {
        Self {
            max_rank: None,
            eigenvalue_cutoff: 2.0,
            gamma: 1e-5,
        }
    }
}

/// Settings compare by their bits, so that [`MetricKind`] stays `Eq`.
impl PartialEq for LowRankSettings {
    fn eq(&self, other: &Self) -> bool {
        self.max_rank == other.max_rank
            && self.eigenvalue_cutoff.to_bits() == other.eigenvalue_cutoff.to_bits()
            && self.gamma.to_bits() == other.gamma.to_bits()
    }
}

impl Eq for LowRankSettings {}

impl LowRankSettings {
    /// Refuse settings the estimator cannot use: a cutoff that is not a
    /// finite number above 1, a `gamma` that is not finite and positive, or
    /// a rank cap of 0.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.eigenvalue_cutoff.is_finite() && self.eigenvalue_cutoff > 1.0) {
            return Err(format!(
                "the low-rank eigenvalue cutoff must be a finite number above 1, not {}",
                self.eigenvalue_cutoff
            ));
        }
        if !(self.gamma.is_finite() && self.gamma > 0.0) {
            return Err(format!(
                "the low-rank ridge gamma must be finite and positive, not {}",
                self.gamma
            ));
        }
        if self.max_rank == Some(0) {
            return Err("the low-rank rank cap must be at least 1".into());
        }
        Ok(())
    }
}

impl MetricKind {
    /// Parse the user-facing spelling: `"auto"`, `"diag"`, `"dense"`,
    /// `"fisher_diag"` or `"low_rank"` (with [`LowRankSettings::default`]).
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "auto" => Ok(Self::Auto),
            "diag" | "diagonal" => Ok(Self::Diagonal),
            "dense" => Ok(Self::Dense),
            "fisher_diag" => Ok(Self::FisherDiagonal),
            "low_rank" => Ok(Self::LowRank(LowRankSettings::default())),
            _ => Err(format!(
                "metric must be 'auto', 'diag', 'dense', 'fisher_diag' or 'low_rank', not '{name}'"
            )),
        }
    }

    /// Check the settings a metric carries; only `LowRank` has any.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::LowRank(settings) => settings.validate(),
            _ => Ok(()),
        }
    }

    /// Whether warmup estimates this metric from gradients as well as
    /// draws, on nutpie's schedule rather than Stan's windows.
    pub(crate) fn uses_gradients(&self) -> bool {
        matches!(self, Self::FisherDiagonal | Self::LowRank(_))
    }
}

impl std::str::FromStr for MetricKind {
    type Err = String;

    /// The same spellings as [`MetricKind::parse`], so `"dense".parse()` works.
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::parse(name)
    }
}

#[derive(Debug, Clone)]
pub struct MassMatrix {
    dim: usize,
    blocks: Vec<MassBlock>,
    /// Under [`MetricKind::LowRank`], the metric over every coordinate, which
    /// replaces `blocks`.
    low_rank: Option<LowRankMetric>,
}

/// An inverse metric (position covariance) over every coordinate of the form
/// `Sigma = S (I + U (Lambda - I) U^T) S`: a diagonal scale `S` and a
/// correction along `k` orthonormal directions `U` (the columns of an
/// orthonormal `d x k` matrix) with eigenvalues `Lambda`. Every sampling
/// operation costs O(d (k + 1)).
#[derive(Debug, Clone)]
pub(crate) struct LowRankMetric {
    /// `S`: the square roots of the diagonal variances.
    pub(crate) scale: Vec<f64>,
    /// `U^T`, row-major `k x d`: row `j` is the unit vector `u_j`.
    pub(crate) vectors: Vec<f64>,
    /// `Lambda`, one positive eigenvalue per vector.
    pub(crate) values: Vec<f64>,
}

impl LowRankMetric {
    /// The metric with diagonal `variances` and the correction along the rows
    /// of `vectors` (`values.len()` rows of `variances.len()` entries,
    /// orthonormal up to rounding) with eigenvalues `values`.
    ///
    /// The rows are orthonormalized again here with pairwise sums (two
    /// passes of Gram-Schmidt). The energy and velocity split the momentum
    /// along them, which needs `U^T U = I` to near the machine epsilon: a
    /// direction normalized with a plain sum in 2.3 million dimensions was
    /// off by about 1e-10 in squared length, which put a 4% gap between
    /// `p^T v / 2` and the energy at an eigenvalue of 1e-10.
    pub(crate) fn new(variances: &[f64], mut vectors: Vec<f64>, values: Vec<f64>) -> Self {
        let d = variances.len();
        debug_assert_eq!(vectors.len(), values.len() * d);
        debug_assert!(values.iter().all(|v| v.is_finite() && *v > 0.0));
        for _ in 0..2 {
            for j in 0..values.len() {
                let (done, rest) = vectors.split_at_mut(j * d);
                let vector = &mut rest[..d];
                for k in 0..j {
                    let other = &done[k * d..(k + 1) * d];
                    let projection = pairwise_dot(other, vector);
                    for (x, &o) in vector.iter_mut().zip(other) {
                        *x -= projection * o;
                    }
                }
                let norm = pairwise_dot(vector, vector).sqrt();
                debug_assert!(norm.is_finite() && norm > 0.0);
                vector.iter_mut().for_each(|x| *x /= norm);
            }
        }
        Self {
            scale: variances.iter().map(|v| v.sqrt()).collect(),
            vectors,
            values,
        }
    }

    fn dim(&self) -> usize {
        self.scale.len()
    }

    #[cfg(test)]
    pub(crate) fn rank(&self) -> usize {
        self.values.len()
    }

    fn vector(&self, j: usize) -> &[f64] {
        let d = self.dim();
        &self.vectors[j * d..(j + 1) * d]
    }

    /// `p ~ N(0, Sigma^-1)`. With `B = S^-1 (I + U (Lambda^-1/2 - I) U^T)`,
    /// `B B^T = S^-1 (I + U (Lambda^-1 - I) U^T) S^-1 = Sigma^-1` because the
    /// columns of `U` are orthonormal, so `p = B z` for `z ~ N(0, I)`.
    fn sample_momentum_into<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        momentum: &mut [f64],
        scratch: &mut [f64],
    ) {
        let d = self.dim();
        let z = &mut scratch[..d];
        for value in z.iter_mut() {
            *value = StandardNormal.sample(rng);
        }
        momentum.copy_from_slice(z);
        for (j, &lambda) in self.values.iter().enumerate() {
            let u = self.vector(j);
            let coefficient = (lambda.sqrt().recip() - 1.0) * dot(u, z);
            for (p, &u_i) in momentum.iter_mut().zip(u) {
                *p += coefficient * u_i;
            }
        }
        for (p, &s) in momentum.iter_mut().zip(&self.scale) {
            *p /= s;
        }
    }

    /// `Sigma p = S (r + sum_j lambda_j c_j u_j)`, with `p' = S p` split
    /// as in `kinetic_energy`. The equal `p' + sum_j (lambda_j - 1) c_j u_j`
    /// subtracts nearly equal terms when `lambda_j` is near zero, and the
    /// rounding of `c_j` then swamps `lambda_j`. Rounding remains: the error
    /// in `c_j`, about the machine epsilon times `|p'|`, is multiplied by
    /// `lambda_j`, and the residual keeps an error of that size in every
    /// direction. With eigenvalues 1e10 and 2e-10 the result can be far from
    /// `Sigma p` in relative terms. That is not forced by the condition
    /// number: another order of operations can avoid it for particular
    /// inputs, and this one does not try. Every operation is symmetric in
    /// the sign of `p`, so the result is an odd function of `p`, which is
    /// what the leapfrog's reversibility needs.
    fn velocity_into(&self, momentum: &[f64], out: &mut [f64], scratch: &mut [f64]) {
        let d = self.dim();
        let residual = &mut scratch[..d];
        for ((value, &p), &s) in residual.iter_mut().zip(momentum).zip(&self.scale) {
            *value = p * s;
        }
        out.fill(0.0);
        for (j, &lambda) in self.values.iter().enumerate() {
            let u = self.vector(j);
            let coordinate = pairwise_dot(u, residual);
            let along = lambda * coordinate;
            for ((v, r), &u_i) in out.iter_mut().zip(residual.iter_mut()).zip(u) {
                *r -= coordinate * u_i;
                *v += along * u_i;
            }
        }
        for ((v, &r), &s) in out.iter_mut().zip(residual.iter()).zip(&self.scale) {
            *v = (*v + r) * s;
        }
    }

    /// `p^T Sigma p / 2 = (|r|^2 + sum_j lambda_j c_j^2) / 2` with `p' = S p`
    /// split into its coordinates `c_j = u_j^T p'` along the directions and
    /// the residual `r = p' - sum_j c_j u_j`. Every term is a square times a
    /// positive number, so the result cannot be negative in floating point;
    /// `|p'|^2 + sum_j (lambda_j - 1) c_j^2`, equal in exact arithmetic,
    /// cancelled to below zero for `lambda_j` near zero in high dimensions.
    /// The coordinates use a pairwise sum, as in `velocity_into`, so the
    /// two agree.
    fn kinetic_energy(&self, momentum: &[f64], scratch: &mut [f64]) -> f64 {
        let d = self.dim();
        let residual = &mut scratch[..d];
        for ((value, &p), &s) in residual.iter_mut().zip(momentum).zip(&self.scale) {
            *value = p * s;
        }
        let mut along = 0.0f64;
        for (j, &lambda) in self.values.iter().enumerate() {
            let u = self.vector(j);
            let coordinate = pairwise_dot(u, residual);
            for (r, &u_i) in residual.iter_mut().zip(u) {
                *r -= coordinate * u_i;
            }
            along += lambda * coordinate * coordinate;
        }
        0.5 * (dot(residual, residual) + along)
    }

    /// `Sigma` written out, row-major `d x d`; for reporting only. Each
    /// entry below the diagonal is computed once and copied above it, so the
    /// result is exactly symmetric and reloads as a dense metric: computed
    /// separately, `(lambda - 1) u_a u_b` and `(lambda - 1) u_b u_a` can
    /// round differently.
    pub(crate) fn covariance(&self) -> Vec<f64> {
        let d = self.dim();
        let mut cov = vec![0.0; d * d];
        for i in 0..d {
            cov[i * d + i] = 1.0;
        }
        for (j, &lambda) in self.values.iter().enumerate() {
            let u = self.vector(j);
            for a in 0..d {
                for b in 0..=a {
                    cov[a * d + b] += (lambda - 1.0) * u[a] * u[b];
                }
            }
        }
        for a in 0..d {
            for b in 0..=a {
                let value = cov[a * d + b] * (self.scale[a] * self.scale[b]);
                cov[a * d + b] = value;
                cov[b * d + a] = value;
            }
        }
        cov
    }
}

#[derive(Debug, Clone)]
struct MassBlock {
    start: usize,
    len: usize,
    kind: BlockKind,
}

#[derive(Debug, Clone)]
enum BlockKind {
    Scalar {
        /// Adapted position variance, equal to the inverse mass metric.
        variance: f64,
    },
    Diagonal {
        /// Adapted position variances, equal to the diagonal inverse mass metric.
        variances: Vec<f64>,
    },
    Dense {
        /// Cholesky factor of the adapted position covariance (inverse mass metric).
        chol: Vec<f64>,
    },
}

#[derive(Debug, Clone)]
pub struct MassMatrixAccumulator {
    blocks: Vec<AccumulatorBlock>,
}

#[derive(Debug, Clone)]
enum AccumulatorBlock {
    Scalar {
        start: usize,
        count: usize,
        mean: f64,
        m2: f64,
    },
    Diagonal {
        start: usize,
        count: usize,
        mean: Vec<f64>,
        m2: Vec<f64>,
    },
    Dense {
        start: usize,
        dim: usize,
        /// Every draw of the window; the metric is estimated from these.
        all: Moments,
        /// Deviations from the previous mean, reused across updates.
        delta: Vec<f64>,
        /// Under [`MetricKind::Auto`], each half's moments: whether the
        /// metric is dense is decided from how well each half's estimate
        /// whitens the other (see [`dense_beats_diagonal`]).
        halves: Option<Halves>,
    },
}

/// What [`MetricKind::Auto`] keeps of a dense-eligible window: its two
/// halves apart, and the margin a dense estimate must win by.
#[derive(Debug, Clone)]
struct Halves {
    /// The draw count at which the second half begins.
    split: usize,
    first: Moments,
    second: Moments,
    margin: f64,
}

/// Running mean and centered cross-product sum of a block's draws, by
/// Welford's update; the sum is the lower triangle of a full `dim * dim`
/// array.
#[derive(Debug, Clone)]
struct Moments {
    count: usize,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl Moments {
    fn new(dim: usize) -> Self {
        Self {
            count: 0,
            mean: vec![0.0; dim],
            m2: vec![0.0; dim * dim],
        }
    }

    fn update(&mut self, x: &[f64], delta: &mut [f64]) {
        let dim = x.len();
        self.count += 1;
        let n = self.count as f64;
        for ((delta_i, mean_i), &x_i) in delta.iter_mut().zip(&mut self.mean).zip(x) {
            *delta_i = x_i - *mean_i;
            *mean_i += *delta_i / n;
        }
        // M2 += (x - mean_old)(x - mean_new)^T, lower triangle.
        for (i, &delta_i) in delta.iter().enumerate() {
            let row = &mut self.m2[i * dim..i * dim + i + 1];
            for (j, value) in row.iter_mut().enumerate() {
                *value += delta_i * (x[j] - self.mean[j]);
            }
        }
    }

    /// The sample covariance with both triangles filled, or `None` from
    /// fewer than two draws.
    fn covariance(&self) -> Option<Vec<f64>> {
        if self.count < 2 {
            return None;
        }
        let dim = self.mean.len();
        let scale = 1.0 / (self.count as f64 - 1.0);
        let mut cov = vec![0.0; dim * dim];
        for i in 0..dim {
            for j in 0..=i {
                let value = self.m2[i * dim + j] * scale;
                cov[i * dim + j] = value;
                cov[j * dim + i] = value;
            }
        }
        Some(cov)
    }
}

impl MassMatrix {
    /// The unit metric. Vector blocks start diagonal whatever the adapted
    /// metric will be: a dense identity costs O(d²) per leapfrog step for
    /// exactly the same dynamics.
    pub fn identity(graph: &Graph) -> Self {
        let mut blocks = Vec::with_capacity(graph.param_spans.len());
        for span in &graph.param_spans {
            blocks.push(MassBlock::identity(span.start, span.len));
        }
        Self {
            dim: graph.param_count,
            blocks,
            low_rank: None,
        }
    }

    pub fn sample_momentum_into<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        momentum: &mut [f64],
        scratch: &mut [f64],
    ) {
        debug_assert_eq!(momentum.len(), self.dim);
        debug_assert!(scratch.len() >= self.dim);

        if let Some(metric) = &self.low_rank {
            return metric.sample_momentum_into(rng, momentum, scratch);
        }
        for block in &self.blocks {
            block.sample_momentum_into(rng, momentum, scratch);
        }
    }

    pub fn velocity_into(&self, momentum: &[f64], out: &mut [f64], scratch: &mut [f64]) {
        debug_assert_eq!(momentum.len(), self.dim);
        debug_assert_eq!(out.len(), self.dim);
        debug_assert!(scratch.len() >= self.dim);

        if let Some(metric) = &self.low_rank {
            return metric.velocity_into(momentum, out, scratch);
        }
        for block in &self.blocks {
            block.velocity_into(momentum, out, scratch);
        }
    }

    pub fn kinetic_energy(&self, momentum: &[f64], scratch: &mut [f64]) -> f64 {
        debug_assert_eq!(momentum.len(), self.dim);
        debug_assert!(scratch.len() >= self.dim);

        if let Some(metric) = &self.low_rank {
            return metric.kinetic_energy(momentum, scratch);
        }
        let mut ke = 0.0f64;
        for block in &self.blocks {
            ke += block.kinetic_energy(momentum, scratch);
        }
        ke
    }

    pub fn uturn(&self, left_q: &[f64], left_p: &[f64], right_q: &[f64], right_p: &[f64]) -> bool {
        debug_assert_eq!(left_q.len(), self.dim);
        debug_assert_eq!(right_q.len(), self.dim);
        debug_assert_eq!(left_p.len(), self.dim);
        debug_assert_eq!(right_p.len(), self.dim);

        if self.low_rank.is_some() {
            // The same criterion: the metric cancels from delta_q^T p.
            let (dot_left, dot_right) = uturn_terms(0..self.dim, left_q, left_p, right_q, right_p);
            return dot_left < 0.0 || dot_right < 0.0;
        }
        let mut dot_left = 0.0f64;
        let mut dot_right = 0.0f64;
        for block in &self.blocks {
            let (dl, dr) = block.uturn_terms(left_q, left_p, right_q, right_p);
            dot_left += dl;
            dot_right += dr;
        }
        dot_left < 0.0 || dot_right < 0.0
    }

    /// Whether any block carries a dense factor (for tests and diagnostics).
    #[cfg(test)]
    pub(crate) fn has_dense_block(&self) -> bool {
        self.blocks
            .iter()
            .any(|block| matches!(block.kind, BlockKind::Dense { .. }))
    }

    /// Experimental, for `benchmarks/adaptation_attribution.py`: a fixed
    /// diagonal inverse metric (position variances) over every coordinate,
    /// as one block. A diagonal metric acts element by element, so one
    /// block gives the same dynamics as one per parameter.
    pub(crate) fn from_inverse_diagonal(variances: &[f64]) -> Result<Self, String> {
        if variances.is_empty() || variances.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err("an inverse metric needs finite, positive variances".into());
        }
        let dim = variances.len();
        Ok(Self {
            dim,
            blocks: vec![MassBlock {
                start: 0,
                len: dim,
                kind: BlockKind::Diagonal {
                    variances: variances.to_vec(),
                },
            }],
            low_rank: None,
        })
    }

    /// Experimental, for `benchmarks/adaptation_attribution.py`: a fixed
    /// dense inverse metric (a position covariance, row-major `dim * dim`)
    /// over every coordinate, as one block, so it can correlate parameters
    /// that the adapted metrics keep in separate blocks. The covariance must
    /// be symmetric and positive definite; it is factored without jitter.
    pub(crate) fn from_inverse_dense(covariance: &[f64], dim: usize) -> Result<Self, String> {
        if dim == 0
            || dim.checked_mul(dim) != Some(covariance.len())
            || covariance.iter().any(|v| !v.is_finite())
        {
            return Err(format!(
                "a dense inverse metric needs {dim} x {dim} finite values"
            ));
        }
        // Symmetric to rounding, judged against the entry's scale in the
        // matrix, sqrt(c_ii) sqrt(c_jj), not against the entry alone: an
        // off-diagonal entry near 0 in a covariance computed in floating
        // point can differ from its mirror by far more than 1e-12 of
        // itself. The factorization reads only the lower triangle.
        for i in 0..dim {
            for j in 0..i {
                let (a, b) = (covariance[i * dim + j], covariance[j * dim + i]);
                let scale =
                    covariance[i * dim + i].abs().sqrt() * covariance[j * dim + j].abs().sqrt();
                let tolerance = 1e-12 * a.abs().max(b.abs()).max(scale).max(f64::MIN_POSITIVE);
                if (a - b).abs() > tolerance {
                    return Err("a dense inverse metric must be symmetric".into());
                }
            }
        }
        let mut chol = covariance.to_vec();
        if !cholesky_lower_in_place(&mut chol, dim) {
            return Err("a dense inverse metric must be positive definite".into());
        }
        Ok(Self {
            dim,
            blocks: vec![MassBlock {
                start: 0,
                len: dim,
                kind: BlockKind::Dense { chol },
            }],
            low_rank: None,
        })
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    /// The metric `metric` over every coordinate.
    pub(crate) fn from_low_rank(metric: LowRankMetric) -> Self {
        Self {
            dim: metric.dim(),
            blocks: Vec::new(),
            low_rank: Some(metric),
        }
    }

    /// One variance per coordinate: the diagonal of the inverse metric, except
    /// that for a low-rank metric it is the diagonal scale `S^2` alone,
    /// without the correction, which is what its estimator falls back to.
    pub(crate) fn diagonal_variances(&self) -> Vec<f64> {
        if let Some(metric) = &self.low_rank {
            return metric.scale.iter().map(|s| s * s).collect();
        }
        let mut variances = vec![1.0; self.dim];
        for block in &self.blocks {
            match &block.kind {
                BlockKind::Scalar { variance } => variances[block.start] = *variance,
                BlockKind::Diagonal { variances: values } => {
                    variances[block.start..block.start + block.len].copy_from_slice(values)
                }
                BlockKind::Dense { chol } => {
                    let n = block.len;
                    for i in 0..n {
                        variances[block.start + i] =
                            chol[i * n..i * n + i + 1].iter().map(|l| l * l).sum();
                    }
                }
            }
        }
        variances
    }

    /// Experimental, for `benchmarks/adaptation_attribution.py`: the inverse
    /// metric block by block, a dense block as its covariance `L L^T`. A
    /// gradient-based metric reports one block over every coordinate: a
    /// diagonal one of `d` variances under `FisherDiagonal`, or under
    /// `LowRank` while its correction has no directions, and otherwise a
    /// dense `d x d` covariance.
    #[doc(hidden)]
    pub fn inverse_metric_blocks(&self) -> Vec<InverseMetricBlock> {
        if let Some(metric) = &self.low_rank {
            if metric.values.is_empty() {
                return vec![InverseMetricBlock {
                    start: 0,
                    len: self.dim,
                    dense: false,
                    values: metric.scale.iter().map(|s| s * s).collect(),
                }];
            }
            // Written out as one dense block, at O(d^2) memory: this is for
            // inspection, not for sampling.
            return vec![InverseMetricBlock {
                start: 0,
                len: self.dim,
                dense: true,
                values: metric.covariance(),
            }];
        }
        self.blocks
            .iter()
            .map(|block| match &block.kind {
                BlockKind::Scalar { variance } => InverseMetricBlock {
                    start: block.start,
                    len: 1,
                    dense: false,
                    values: vec![*variance],
                },
                BlockKind::Diagonal { variances } => InverseMetricBlock {
                    start: block.start,
                    len: block.len,
                    dense: false,
                    values: variances.clone(),
                },
                BlockKind::Dense { chol } => {
                    let n = block.len;
                    let mut values = vec![0.0; n * n];
                    for i in 0..n {
                        for j in 0..n {
                            values[i * n + j] = (0..=i.min(j))
                                .map(|k| chol[i * n + k] * chol[j * n + k])
                                .sum();
                        }
                    }
                    InverseMetricBlock {
                        start: block.start,
                        len: n,
                        dense: true,
                        values,
                    }
                }
            })
            .collect()
    }
}

/// One block of an inverse metric as [`MassMatrix::inverse_metric_blocks`]
/// reports it. Experimental, for `benchmarks/adaptation_attribution.py`; not
/// a supported API.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq)]
pub struct InverseMetricBlock {
    /// First coordinate of the block.
    pub start: usize,
    /// Coordinates in the block.
    pub len: usize,
    /// Whether `values` is a row-major `len * len` covariance; otherwise it
    /// holds `len` variances.
    pub dense: bool,
    pub values: Vec<f64>,
}

impl MassMatrixAccumulator {
    /// An accumulator for the last adaptation window, of `window_len` draws,
    /// whose metric the chain samples with; see [`Self::for_warmup_window`].
    pub fn for_window(graph: &Graph, kind: MetricKind, window_len: usize) -> Self {
        Self::for_warmup_window(graph, kind, window_len, true)
    }

    /// An accumulator for one adaptation window of `window_len` draws.
    ///
    /// It sees positions only, so it estimates [`MetricKind::FisherDiagonal`]
    /// and [`MetricKind::LowRank`], which also need gradients, as
    /// [`MetricKind::Diagonal`]; the samplers estimate those with
    /// `crate::gradient_metric` instead.
    ///
    /// The window length is known when the window opens, so under
    /// [`MetricKind::Auto`] which blocks may become dense is settled here, and
    /// a block that will be diagonal never pays for the O(d²) cross products.
    /// Under `Auto` a dense estimate must beat the diagonal one by
    /// [`LAST_WINDOW_MARGIN`] in the `last` window, whose metric the draws are
    /// sampled with, and by [`EARLY_WINDOW_MARGIN`] in the others, whose
    /// metric only samples the next window.
    pub fn for_warmup_window(
        graph: &Graph,
        kind: MetricKind,
        window_len: usize,
        last: bool,
    ) -> Self {
        let margin = if last {
            LAST_WINDOW_MARGIN
        } else {
            EARLY_WINDOW_MARGIN
        };
        let mut blocks = Vec::with_capacity(graph.param_spans.len());
        for span in &graph.param_spans {
            let dense = span.len > 1
                && span.len <= DENSE_BLOCK_MAX_DIM
                && match kind {
                    // Positions alone cannot estimate the gradient-based
                    // metrics; see `for_warmup_window`.
                    MetricKind::Diagonal | MetricKind::FisherDiagonal | MetricKind::LowRank(_) => {
                        false
                    }
                    MetricKind::Dense => true,
                    MetricKind::Auto => auto_window_can_be_dense(window_len, span.len),
                };
            blocks.push(AccumulatorBlock::new(
                span.start,
                span.len,
                dense,
                (kind == MetricKind::Auto).then_some((window_len / 2, margin)),
            ));
        }
        Self { blocks }
    }

    /// Draws accumulated so far.
    pub fn draws(&self) -> usize {
        self.blocks.first().map_or(0, AccumulatorBlock::count)
    }

    pub fn update(&mut self, q: &[f64]) {
        for block in &mut self.blocks {
            block.update(q);
        }
    }

    pub fn finalize(&self) -> MassMatrix {
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            blocks.push(block.finalize());
        }
        let dim = blocks
            .iter()
            .map(|block| block.start + block.len)
            .max()
            .unwrap_or(0);
        MassMatrix {
            dim,
            blocks,
            low_rank: None,
        }
    }
}

impl MassBlock {
    fn identity(start: usize, len: usize) -> Self {
        let kind = if len == 1 {
            BlockKind::Scalar { variance: 1.0 }
        } else {
            BlockKind::Diagonal {
                variances: vec![1.0; len],
            }
        };
        Self { start, len, kind }
    }

    fn sample_momentum_into<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        momentum: &mut [f64],
        scratch: &mut [f64],
    ) {
        let range = self.start..self.start + self.len;
        match &self.kind {
            BlockKind::Scalar { variance, .. } => {
                let z: f64 = StandardNormal.sample(rng);
                // The adapted position covariance is the inverse mass metric,
                // so momentum has variance M = variance^-1.
                momentum[self.start] = z / variance.sqrt();
            }
            BlockKind::Diagonal { variances, .. } => {
                for (offset, &variance) in variances.iter().enumerate() {
                    let z: f64 = StandardNormal.sample(rng);
                    momentum[self.start + offset] = z / variance.sqrt();
                }
            }
            BlockKind::Dense { chol } => {
                let scratch_block = &mut scratch[range.clone()];
                for value in scratch_block.iter_mut() {
                    *value = StandardNormal.sample(rng);
                }
                // If Sigma = L L^T is the adapted position covariance, then
                // p = L^-T z has covariance Sigma^-1, the momentum mass M.
                solve_lower_transpose_in_place(chol, scratch_block);
                momentum[range].copy_from_slice(scratch_block);
            }
        }
    }

    fn velocity_into(&self, momentum: &[f64], out: &mut [f64], scratch: &mut [f64]) {
        let range = self.start..self.start + self.len;
        match &self.kind {
            BlockKind::Scalar { variance } => {
                out[self.start] = momentum[self.start] * variance;
            }
            BlockKind::Diagonal { variances } => {
                for (offset, &variance) in variances.iter().enumerate() {
                    out[self.start + offset] = momentum[self.start + offset] * variance;
                }
            }
            BlockKind::Dense { chol } => {
                let scratch_block = &mut scratch[range.clone()];
                // M^-1 p = Sigma p = L (L^T p).
                dense_matvec_lower_transpose(chol, &momentum[range.clone()], scratch_block);
                dense_matvec_lower(chol, scratch_block, &mut out[range]);
            }
        }
    }

    fn kinetic_energy(&self, momentum: &[f64], scratch: &mut [f64]) -> f64 {
        let range = self.start..self.start + self.len;
        match &self.kind {
            BlockKind::Scalar { variance } => {
                0.5 * momentum[self.start] * momentum[self.start] * variance
            }
            BlockKind::Diagonal { variances } => {
                let mut ke = 0.0f64;
                for (offset, &variance) in variances.iter().enumerate() {
                    let p = momentum[self.start + offset];
                    ke += 0.5 * p * p * variance;
                }
                ke
            }
            BlockKind::Dense { chol } => {
                let scratch_block = &mut scratch[range.clone()];
                // p^T Sigma p = ||L^T p||^2.
                dense_matvec_lower_transpose(chol, &momentum[range], scratch_block);
                0.5 * scratch_block.iter().map(|value| value * value).sum::<f64>()
            }
        }
    }

    fn uturn_terms(
        &self,
        left_q: &[f64],
        left_p: &[f64],
        right_q: &[f64],
        right_p: &[f64],
    ) -> (f64, f64) {
        uturn_terms(
            self.start..self.start + self.len,
            left_q,
            left_p,
            right_q,
            right_p,
        )
    }
}

/// `delta_q^T p` at each end of a trajectory, over the coordinates `range`.
///
/// In whitened canonical coordinates z=L^-1 q and p_z=L^T p,
/// delta_z^T p_z = delta_q^T p: the constant metric cancels.
/// Using velocity here distorts the turning direction and can cause
/// dense-metric trajectories to run to maximum tree depth.
fn uturn_terms(
    range: std::ops::Range<usize>,
    left_q: &[f64],
    left_p: &[f64],
    right_q: &[f64],
    right_p: &[f64],
) -> (f64, f64) {
    let mut dot_left = 0.0f64;
    let mut dot_right = 0.0f64;
    for index in range {
        let delta = right_q[index] - left_q[index];
        dot_left += delta * left_p[index];
        dot_right += delta * right_p[index];
    }
    (dot_left, dot_right)
}

impl AccumulatorBlock {
    /// A block that, when `halves` gives a split count and a margin, also
    /// keeps the moments of the draws before and after that count apart.
    fn new(start: usize, len: usize, dense: bool, halves: Option<(usize, f64)>) -> Self {
        if len == 1 {
            Self::Scalar {
                start,
                count: 0,
                mean: 0.0,
                m2: 0.0,
            }
        } else if dense {
            Self::Dense {
                start,
                dim: len,
                all: Moments::new(len),
                delta: vec![0.0; len],
                halves: halves.map(|(split, margin)| Halves {
                    split,
                    first: Moments::new(len),
                    second: Moments::new(len),
                    margin,
                }),
            }
        } else {
            Self::Diagonal {
                start,
                count: 0,
                mean: vec![0.0; len],
                m2: vec![0.0; len],
            }
        }
    }

    fn count(&self) -> usize {
        match self {
            Self::Scalar { count, .. } | Self::Diagonal { count, .. } => *count,
            Self::Dense { all, .. } => all.count,
        }
    }

    fn update(&mut self, q: &[f64]) {
        match self {
            Self::Scalar {
                start,
                count,
                mean,
                m2,
            } => {
                let x = q[*start];
                *count += 1;
                let n = *count as f64;
                let delta = x - *mean;
                *mean += delta / n;
                let delta2 = x - *mean;
                *m2 += delta * delta2;
            }
            Self::Diagonal {
                start,
                count,
                mean,
                m2,
            } => {
                *count += 1;
                let n = *count as f64;
                for (offset, mean_i) in mean.iter_mut().enumerate() {
                    let x = q[*start + offset];
                    let delta = x - *mean_i;
                    *mean_i += delta / n;
                    let delta2 = x - *mean_i;
                    m2[offset] += delta * delta2;
                }
            }
            Self::Dense {
                start,
                dim,
                all,
                delta,
                halves,
            } => {
                let x = &q[*start..*start + *dim];
                if let Some(halves) = halves {
                    let half = if all.count < halves.split {
                        &mut halves.first
                    } else {
                        &mut halves.second
                    };
                    half.update(x, delta);
                }
                all.update(x, delta);
            }
        }
    }

    fn finalize(&self) -> MassBlock {
        match self {
            Self::Scalar {
                start, count, m2, ..
            } => {
                let variance = regularize_variance(
                    if *count > 1 {
                        *m2 / (*count as f64 - 1.0)
                    } else {
                        1.0
                    },
                    *count,
                );
                MassBlock {
                    start: *start,
                    len: 1,
                    kind: BlockKind::Scalar { variance },
                }
            }
            Self::Diagonal {
                start, count, m2, ..
            } => {
                let variances = m2
                    .iter()
                    .map(|&m2| {
                        regularize_variance(
                            if *count > 1 {
                                m2 / (*count as f64 - 1.0)
                            } else {
                                1.0
                            },
                            *count,
                        )
                    })
                    .collect();
                MassBlock {
                    start: *start,
                    len: m2.len(),
                    kind: BlockKind::Diagonal { variances },
                }
            }
            Self::Dense {
                start,
                dim,
                all,
                halves,
                ..
            } => {
                let dim = *dim;
                let Some(cov) = all.covariance() else {
                    return MassBlock::identity(*start, dim);
                };
                let count = all.count;
                if let Some(halves) = halves {
                    if !dense_beats_diagonal(
                        &halves.first,
                        &halves.second,
                        &cov,
                        count,
                        halves.margin,
                    ) {
                        return MassBlock {
                            start: *start,
                            len: dim,
                            kind: BlockKind::Diagonal {
                                variances: installed_variances(&cov, dim, count),
                            },
                        };
                    }
                }

                MassBlock {
                    start: *start,
                    len: dim,
                    kind: BlockKind::Dense {
                        chol: installed_dense_factor(cov, dim, count),
                    },
                }
            }
        }
    }
}

/// The variances a diagonal block installs from a window's covariance `cov`
/// of `count` draws.
fn installed_variances(cov: &[f64], dim: usize, count: usize) -> Vec<f64> {
    (0..dim)
        .map(|i| regularize_variance(cov[i * dim + i], count))
        .collect()
}

/// The Cholesky factor a dense block installs from a window's covariance
/// `cov` of `count` draws: correlations shrunk for a short window (see
/// [`shrink_correlations`]), then Stan's `dense_e` regularization, which
/// shrinks toward a small multiple of the identity, weighted by the count.
fn installed_dense_factor(mut cov: Vec<f64>, dim: usize, count: usize) -> Vec<f64> {
    shrink_correlations(&mut cov, dim, count);
    let n = count as f64;
    let shrink = n / (n + REGULARIZATION_WEIGHT);
    let jitter = BASE_JITTER * (REGULARIZATION_WEIGHT / (n + REGULARIZATION_WEIGHT));
    for i in 0..dim {
        for j in 0..dim {
            cov[i * dim + j] *= shrink;
        }
        cov[i * dim + i] += jitter;
    }
    cholesky_with_jitter(cov, dim)
}

/// Draws per dimension from which a dense estimate is used unshrunk.
const UNSHRUNK_DRAWS_PER_DIM: f64 = 2.0;

/// Shrink the off-diagonal of the sample covariance `cov` of `draws` draws
/// toward zero when the window holds fewer than [`UNSHRUNK_DRAWS_PER_DIM`]
/// draws per dimension, and return the weight used.
///
/// Such a window gives a sample covariance that is singular, or nearly so, in
/// directions the target is not, and whitening by it forces a tiny step size
/// along them: without this, a 300-dimensional isotropic block under
/// `metric="dense"` took about 30 times the diagonal metric's leapfrog steps
/// per iteration (`benchmarks/metric_adaptation.py`). Shrinking the
/// correlation matrix toward the identity by `w` keeps every variance and
/// lifts every eigenvalue of the correlation estimate to at least `w`. The
/// weight `1 - n / (2d)` rises from zero at two draws per dimension to one
/// half at one draw per dimension, where the estimate becomes singular.
///
/// This bounds the damage, not the noise: just above two draws per dimension
/// an isotropic block's estimate is still as noisy as sampling makes it
/// (condition number near 30 at `n = 2d`), and a dense request there costs
/// about twice the diagonal metric's steps. A weight that stays positive
/// further up removes that, but shrinking any correlation also lifts the
/// smallest eigenvalues of a strongly correlated block, the very directions
/// a dense metric is for: ramping to zero at three draws per dimension cost
/// the 20- and 50-dimensional correlated regressions of that benchmark 10 to
/// 25% more steps. The weight depends on the draw count alone for the same
/// reason; data-driven targets such as Ledoit–Wolf or Schäfer–Strimmer read a
/// regression posterior's many small correlations as noise.
fn shrink_correlations(cov: &mut [f64], dim: usize, draws: usize) -> f64 {
    let weight = (1.0 - draws as f64 / (UNSHRUNK_DRAWS_PER_DIM * dim as f64)).max(0.0);
    if weight > 0.0 {
        for i in 0..dim {
            for j in 0..dim {
                if i != j {
                    cov[i * dim + j] *= 1.0 - weight;
                }
            }
        }
    }
    weight
}

/// Whether a dense metric should precondition a block better than the
/// diagonal one, judged by cross-validation on the window's two halves.
///
/// A metric `M` leaves the integrator the target covariance `Σ` whitened by
/// `M`, and the step size and trajectory length NUTS needs follow that
/// matrix's condition number. Each half's sample covariance stands in for
/// `Σ` while the other half's estimates the metric, so both metrics are
/// scored on draws they were not estimated from: a dense estimate that only
/// fits its own half's noise whitens the other half no better than the
/// diagonal one, and usually worse. The rule this replaced had to estimate
/// the window's effective sample size for its noise bound, and could not do
/// so reliably when coordinates mixed at different speeds; this one needs
/// no such estimate. What it cannot see is a direction neither half has
/// explored: when the chain mixes slowly along a direction off the axes,
/// both halves understate its variance alike, and a dense estimate that
/// shares the shortfall scores well. In simulated 200-draw windows of two
/// coordinates with identity covariance, one mixing as an AR(1) at 0.99 and
/// rotated 45 degrees, the last window's margin chose dense in 17 of 30
/// (`benchmarks/auto_metric_noise.py`), where the old rule chose it in
/// none. The dense metric must leave a
/// geometric mean of the two folds' condition numbers smaller by `margin`
/// ([`LAST_WINDOW_MARGIN`] or [`EARLY_WINDOW_MARGIN`]). A half too short for
/// a nonsingular covariance chooses diagonal.
///
/// The halves' estimates are what is scored, but the metric installed is
/// estimated from the whole window, `all` (from `count` draws), whose
/// covariance also holds any difference between the halves' means. When the
/// chain drifted between them, that estimate can be far worse than either
/// half's: two halves with correlation 0.95 centered 20 apart pass the
/// cross-validation and give a whole-window dense estimate with condition
/// number near 4000 against the target, where the diagonal one leaves 39. So
/// a block is dense only if, in addition, the whole-window dense estimate
/// leaves each half's covariance better conditioned, on average, than the
/// whole-window diagonal estimate does.
/// The condition numbers come from a fixed number of power and inverse-power
/// iterations, which can only underestimate them.
fn dense_beats_diagonal(
    first: &Moments,
    second: &Moments,
    all: &[f64],
    count: usize,
    margin: f64,
) -> bool {
    let (Some(a), Some(b)) = (first.covariance(), second.covariance()) else {
        return false;
    };
    let dim = first.mean.len();
    let mut diagonal = 0.0;
    let mut dense = 0.0;
    for (train, train_count, test) in [(&a, first.count, &b), (&b, second.count, &a)] {
        let Some(whitened) = whiten_by_variances(train, test, dim) else {
            return false;
        };
        diagonal += log_condition(&whitened, dim);
        dense += whiten_by_covariance(train, train_count, test, dim)
            .map_or(f64::INFINITY, |whitened| log_condition(&whitened, dim));
    }
    if !(dense.is_finite() && dense / 2.0 < diagonal / 2.0 - margin.ln()) {
        return false;
    }
    // The metrics that would be installed, exactly, scored on each half.
    let variances = installed_variances(all, dim, count);
    let factor = installed_dense_factor(all.to_vec(), dim, count);
    let mut installed_diagonal = 0.0;
    let mut installed_dense = 0.0;
    for half in [&a, &b] {
        let Some(whitened) = whiten_by_diagonal(&variances, half, dim) else {
            return false;
        };
        installed_diagonal += log_condition(&whitened, dim);
        installed_dense += log_condition(&whiten_by_lower(&factor, half, dim), dim);
    }
    installed_dense.is_finite() && installed_dense < installed_diagonal
}

/// How much better conditioned, on held-out draws, a dense metric must leave
/// a block than the diagonal one in the last warmup window, whose metric the
/// draws are sampled with: a factor of 2 in the condition number. In
/// simulated warmup windows (`benchmarks/auto_metric_noise.py`) it kept
/// uncorrelated windows diagonal where a factor of 1 did not: windows whose
/// halves held barely more draws than dimensions (1 went dense in 3 and 28
/// of 30) and a two-dimensional window with one coordinate at 0.9 (12 of
/// 30). It does not protect a direction the chain has hardly explored; see
/// [`dense_beats_diagonal`]. A dense leapfrog step also does O(d²) more
/// arithmetic than a diagonal one.
const LAST_WINDOW_MARGIN: f64 = 2.0;

/// The same margin for the earlier windows, whose metric only samples the
/// next window: 1, no margin. A wrong dense choice there costs one window's
/// sampling and the next window decides again, while a missed one leaves the
/// next window's draws to mix slowly along the correlation and so degrades
/// every later estimate. With 2 in every window the 10- and 20-dimensional
/// correlated regressions of `benchmarks/auto_metric_targets.py` took 8% and
/// 19% more leapfrog steps per unit of ESS than with this split (medians
/// over ten seeds at 1000 warmup iterations). Paired over the same seeds,
/// the split cost 4% and 10% more on the scaled correlated regression and
/// the centered eight schools and 35% less on the banana; the other targets
/// were within 0.3%. The record is
/// `benchmarks/results/2026-10-19-targets-margin2-1000.json`, from a build
/// of this rule with this constant set to 2 (so its provenance says dirty).
const EARLY_WINDOW_MARGIN: f64 = 1.0;

/// `test` whitened by the variances on `train`'s diagonal: the metric a
/// diagonal estimate from `train` leaves for draws distributed as `test`.
fn whiten_by_variances(train: &[f64], test: &[f64], dim: usize) -> Option<Vec<f64>> {
    let variances: Vec<f64> = (0..dim).map(|i| train[i * dim + i]).collect();
    whiten_by_diagonal(&variances, test, dim)
}

/// `test` whitened by a diagonal metric with these `variances`.
fn whiten_by_diagonal(variances: &[f64], test: &[f64], dim: usize) -> Option<Vec<f64>> {
    let inv_sd: Vec<f64> = variances.iter().map(|v| v.sqrt().recip()).collect();
    if inv_sd.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut whitened = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            whitened[i * dim + j] = test[i * dim + j] * inv_sd[i] * inv_sd[j];
        }
    }
    Some(whitened)
}

/// `L^-1 test L^-T` for the Cholesky factor `L` of `train`, with
/// `train`'s correlations shrunk as a dense estimate from `train_count`
/// draws is (see [`shrink_correlations`]). `None` when that factor does not
/// exist.
fn whiten_by_covariance(
    train: &[f64],
    train_count: usize,
    test: &[f64],
    dim: usize,
) -> Option<Vec<f64>> {
    let mut lower = train.to_vec();
    shrink_correlations(&mut lower, dim, train_count);
    if !cholesky_lower_in_place(&mut lower, dim) {
        return None;
    }
    Some(whiten_by_lower(&lower, test, dim))
}

/// `L^-1 test L^-T` for a lower-triangular factor `L`.
fn whiten_by_lower(lower: &[f64], test: &[f64], dim: usize) -> Vec<f64> {
    // `half` holds L^-1 test by rows: row j is L^-1 applied to column j of
    // `test`, which is row j because `test` is symmetric.
    let mut half = test.to_vec();
    for row in half.chunks_exact_mut(dim) {
        solve_lower_in_place(lower, row);
    }
    // Column k of L^-1 (L^-1 test)^T is L^-1 applied to row k of L^-1 test,
    // which is column k of `half`.
    let mut column = vec![0.0; dim];
    let mut whitened = vec![0.0; dim * dim];
    for k in 0..dim {
        for j in 0..dim {
            column[j] = half[j * dim + k];
        }
        solve_lower_in_place(lower, &mut column);
        for i in 0..dim {
            whitened[i * dim + k] = column[i];
        }
    }
    for i in 0..dim {
        for j in 0..i {
            let mean = 0.5 * (whitened[i * dim + j] + whitened[j * dim + i]);
            whitened[i * dim + j] = mean;
            whitened[j * dim + i] = mean;
        }
    }
    whitened
}

/// The natural log of a symmetric matrix's condition number, from its
/// extreme eigenvalues by power and inverse-power iteration; infinite when
/// the matrix is not numerically positive definite.
fn log_condition(matrix: &[f64], dim: usize) -> f64 {
    const ITERATIONS: usize = 100;
    let mut chol = matrix.to_vec();
    if !cholesky_lower_in_place(&mut chol, dim) {
        return f64::INFINITY;
    }
    let start: Vec<f64> = (0..dim).map(|i| 1.0 + i as f64 / dim as f64).collect();
    let mut v = start.clone();
    let mut w = vec![0.0; dim];
    let mut largest = 0.0;
    for _ in 0..ITERATIONS {
        normalize(&mut v);
        symmetric_matvec(matrix, &v, &mut w, dim);
        largest = dot(&v, &w);
        std::mem::swap(&mut v, &mut w);
    }
    let mut v = start;
    let mut smallest_inverse = 0.0;
    for _ in 0..ITERATIONS {
        normalize(&mut v);
        w.copy_from_slice(&v);
        solve_lower_in_place(&chol, &mut w);
        solve_lower_transpose_in_place(&chol, &mut w);
        smallest_inverse = dot(&v, &w);
        std::mem::swap(&mut v, &mut w);
    }
    let condition = largest * smallest_inverse;
    if condition.is_finite() && condition > 0.0 {
        condition.ln()
    } else {
        f64::INFINITY
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `a^T b` by pairwise summation over halves, with blocks of 64 terms
/// summed in four lanes. Its rounding error grows with `log2(d / 64)` plus
/// 16 terms instead of with `d`, as a plain sum's does, at about the same
/// speed. Only the low-rank metric uses it, so the other metrics' draws do
/// not change.
fn pairwise_dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    if a.len() > 64 {
        let half = a.len() / 2;
        return pairwise_dot(&a[..half], &b[..half]) + pairwise_dot(&a[half..], &b[half..]);
    }
    let mut lanes = [0.0f64; 4];
    let mut a_chunks = a.chunks_exact(4);
    let mut b_chunks = b.chunks_exact(4);
    for (x, y) in (&mut a_chunks).zip(&mut b_chunks) {
        for k in 0..4 {
            lanes[k] += x[k] * y[k];
        }
    }
    let tail: f64 = a_chunks
        .remainder()
        .iter()
        .zip(b_chunks.remainder())
        .map(|(x, y)| x * y)
        .sum();
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + tail
}

fn normalize(v: &mut [f64]) {
    let norm = dot(v, v).sqrt();
    if norm > 0.0 && norm.is_finite() {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

fn symmetric_matvec(a: &[f64], x: &[f64], out: &mut [f64], dim: usize) {
    for i in 0..dim {
        out[i] = dot(&a[i * dim..(i + 1) * dim], x);
    }
}

fn solve_lower_in_place(lower: &[f64], rhs: &mut [f64]) {
    let dim = rhs.len();
    for i in 0..dim {
        let mut sum = rhs[i];
        for j in 0..i {
            sum -= lower[i * dim + j] * rhs[j];
        }
        rhs[i] = sum / lower[i * dim + i];
    }
}

fn regularize_variance(variance: f64, count: usize) -> f64 {
    let n = count as f64;
    let shrunk = if count > 0 {
        (n / (n + REGULARIZATION_WEIGHT)) * variance
            + BASE_JITTER * (REGULARIZATION_WEIGHT / (n + REGULARIZATION_WEIGHT))
    } else {
        1.0
    };
    shrunk.max(1e-12)
}

fn identity_lower(dim: usize) -> Vec<f64> {
    let mut chol = vec![0.0; dim * dim];
    for i in 0..dim {
        chol[i * dim + i] = 1.0;
    }
    chol
}

fn dense_matvec_lower(lower: &[f64], x: &[f64], out: &mut [f64]) {
    let dim = x.len();
    for i in 0..dim {
        let mut sum = 0.0f64;
        for j in 0..=i {
            sum += lower[i * dim + j] * x[j];
        }
        out[i] = sum;
    }
}

fn dense_matvec_lower_transpose(lower: &[f64], x: &[f64], out: &mut [f64]) {
    let dim = x.len();
    for i in 0..dim {
        let mut sum = 0.0f64;
        for j in i..dim {
            sum += lower[j * dim + i] * x[j];
        }
        out[i] = sum;
    }
}

fn solve_lower_transpose_in_place(lower: &[f64], rhs: &mut [f64]) {
    let dim = rhs.len();
    for i in (0..dim).rev() {
        let mut sum = rhs[i];
        for j in i + 1..dim {
            sum -= lower[j * dim + i] * rhs[j];
        }
        rhs[i] = sum / lower[i * dim + i];
    }
}

/// Cholesky factor of `cov`, adding diagonal jitter only if the plain
/// factorization fails. The regularized estimate is already positive
/// definite in exact arithmetic, so the jitter is a rounding safeguard and
/// must not distort a factorization that succeeds without it.
fn cholesky_with_jitter(cov: Vec<f64>, dim: usize) -> Vec<f64> {
    let mut candidate = cov.clone();
    if cholesky_lower_in_place(&mut candidate, dim) {
        return candidate;
    }
    let mut jitter = BASE_JITTER;
    for _ in 0..8 {
        candidate.copy_from_slice(&cov);
        for i in 0..dim {
            candidate[i * dim + i] += jitter;
        }
        if cholesky_lower_in_place(&mut candidate, dim) {
            return candidate;
        }
        jitter *= 10.0;
    }

    identity_lower(dim)
}

fn cholesky_lower_in_place(a: &mut [f64], dim: usize) -> bool {
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = a[i * dim + j];
            for k in 0..j {
                sum -= a[i * dim + k] * a[j * dim + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return false;
                }
                a[i * dim + j] = sum.sqrt();
            } else {
                let diag = a[j * dim + j];
                if !diag.is_finite() || diag <= 0.0 {
                    return false;
                }
                a[i * dim + j] = sum / diag;
            }
        }
        for j in i + 1..dim {
            a[i * dim + j] = 0.0;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected} +/- {tolerance}, got {actual}"
        );
    }

    #[test]
    fn a_dense_metric_symmetric_to_rounding_reloads() {
        // The review's pair from a reported low-rank covariance: its two
        // triangles differ by 4.6e-20, about 2e-12 of the entry but far
        // below rounding on the diagonal's scale. It was rejected.
        let (upper, lower) = (2.1677882344309797e-8, 2.167788234426376e-8);
        assert!(MassMatrix::from_inverse_dense(&[0.5, upper, lower, 0.6], 2).is_ok());
        // A real asymmetry on the diagonal's scale is still rejected.
        let error = MassMatrix::from_inverse_dense(&[0.5, 0.1, 0.1 + 1e-9, 0.6], 2).unwrap_err();
        assert!(error.contains("symmetric"), "{error}");
    }

    #[test]
    fn a_reported_low_rank_covariance_is_exactly_symmetric() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let d = 40;
        let mut vectors: Vec<Vec<f64>> = Vec::new();
        for _ in 0..3 {
            let mut v: Vec<f64> = (0..d).map(|_| StandardNormal.sample(&mut rng)).collect();
            for w in &vectors {
                let along: f64 = v.iter().zip(w).map(|(x, y)| x * y).sum();
                for (x, y) in v.iter_mut().zip(w) {
                    *x -= along * y;
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            vectors.push(v.iter().map(|x| x / norm).collect());
        }
        let variances: Vec<f64> = (0..d).map(|i| 0.01 + i as f64 * 0.1).collect();
        let metric = LowRankMetric::new(&variances, vectors.concat(), vec![7.0, 0.3, 0.004]);
        let cov = metric.covariance();
        for a in 0..d {
            for b in 0..a {
                assert_eq!(
                    cov[a * d + b].to_bits(),
                    cov[b * d + a].to_bits(),
                    "({a}, {b})"
                );
            }
        }
        assert!(MassMatrix::from_inverse_dense(&cov, d).is_ok());
    }

    #[test]
    fn fixed_inverse_metrics_give_the_kinetic_energy_of_a_known_momentum() {
        // K(p) = p^T Sigma p / 2 and velocity Sigma p, written out by hand.
        let mut scratch = [0.0; 2];
        let mut velocity = [0.0; 2];
        let diagonal = MassMatrix::from_inverse_diagonal(&[4.0, 0.25]).unwrap();
        // (1.5^2 * 4 + 2^2 * 0.25) / 2 = (9 + 1) / 2.
        assert_eq!(diagonal.kinetic_energy(&[1.5, 2.0], &mut scratch), 5.0);
        diagonal.velocity_into(&[1.5, 2.0], &mut velocity, &mut scratch);
        assert_eq!(velocity, [6.0, 0.5]);
        assert_eq!(diagonal.inverse_metric_blocks()[0].values, vec![4.0, 0.25]);

        let dense = MassMatrix::from_inverse_dense(&[4.0, 3.0, 3.0, 2.5], 2).unwrap();
        // p = (1, -2): p^T Sigma p = 4 - 12 + 10 = 2; Sigma p = (-2, -2).
        assert_close(dense.kinetic_energy(&[1.0, -2.0], &mut scratch), 1.0, 1e-12);
        dense.velocity_into(&[1.0, -2.0], &mut velocity, &mut scratch);
        assert_close(velocity[0], -2.0, 1e-12);
        assert_close(velocity[1], -2.0, 1e-12);
        let reported = &dense.inverse_metric_blocks()[0];
        assert!(reported.dense);
        for (value, expected) in reported.values.iter().zip([4.0, 3.0, 3.0, 2.5]) {
            assert_close(*value, expected, 1e-12);
        }

        // Momentum drawn under the metric has covariance Sigma^-1, so the
        // mean kinetic energy is d / 2 = 1 whatever Sigma is, and each
        // coordinate of a diagonal draw has variance 1 / Sigma_ii.
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let mut p = [0.0; 2];
        let (mut energy, mut square) = (0.0, 0.0);
        let draws = 40_000;
        for _ in 0..draws {
            diagonal.sample_momentum_into(&mut rng, &mut p, &mut scratch);
            square += p[0] * p[0];
            energy += diagonal.kinetic_energy(&p, &mut scratch);
        }
        assert_close(square / draws as f64, 0.25, 0.01);
        assert_close(energy / draws as f64, 1.0, 0.02);
    }

    /// A low-rank metric in three dimensions with one direction, and its
    /// covariance written out by hand.
    fn small_low_rank() -> (MassMatrix, [f64; 9]) {
        // u = (1, 2, 2) / 3, lambda = 9, variances (4, 1, 0.25), so
        // Sigma = S (I + 8 u u^T) S with S = diag(2, 1, 0.5).
        let u = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
        let s = [2.0, 1.0, 0.5];
        let mut cov = [0.0; 9];
        for a in 0..3 {
            for b in 0..3 {
                let inner = if a == b { 1.0 } else { 0.0 } + 8.0 * u[a] * u[b];
                cov[a * 3 + b] = s[a] * inner * s[b];
            }
        }
        let metric = LowRankMetric::new(&[4.0, 1.0, 0.25], u.to_vec(), vec![9.0]);
        let mass = MassMatrix {
            dim: 3,
            blocks: Vec::new(),
            low_rank: Some(metric),
        };
        (mass, cov)
    }

    #[test]
    fn low_rank_kinetic_energy_is_never_negative() {
        // A rank-one correction with the smallest eigenvalue the estimator
        // keeps, 1e-10, along the uniform direction in 2.3 million
        // dimensions, normalized twice as the estimator does, with momentum
        // along that direction. The exact energy is lambda d / 2; adding
        // (lambda - 1) (u^T p)^2 to |p|^2 cancelled to below zero.
        let d = 2_300_000;
        let mut u = vec![1.0; d];
        for _ in 0..2 {
            let norm = dot(&u, &u).sqrt();
            u.iter_mut().for_each(|x| *x /= norm);
        }
        let lambda = 1e-10;
        let metric = LowRankMetric::new(&vec![1.0; d], u, vec![lambda]);
        let p = vec![1.0; d];
        let mut scratch = vec![0.0; d];
        let energy = metric.kinetic_energy(&p, &mut scratch);
        let exact = 0.5 * lambda * d as f64;
        assert!(energy >= 0.0, "kinetic energy {energy}");
        assert!((energy / exact - 1.0).abs() < 1e-3, "{energy} vs {exact}");
        // The velocity is lambda in every coordinate. Computed as
        // p' + (lambda - 1) c u with a plain sum for c, the rounding of c
        // (up to d times the machine epsilon, 5e-10) was larger than
        // lambda, and p^T v / 2 came out at 45% of the energy.
        let mut velocity = vec![0.0; d];
        metric.velocity_into(&p, &mut velocity, &mut scratch);
        let worst = velocity
            .iter()
            .map(|v| (v / lambda - 1.0).abs())
            .fold(0.0f64, f64::max);
        assert!(worst < 1e-3, "velocity off by {worst} relative to lambda");
        let half_work = 0.5 * dot(&p, &velocity);
        assert!(
            (half_work / energy - 1.0).abs() < 1e-3,
            "{half_work} vs {energy}"
        );
    }

    #[test]
    fn low_rank_operations_share_the_same_inverse_mass_metric() {
        let (mass, cov) = small_low_rank();
        let mut scratch = [0.0; 3];
        let p = [0.5, -1.0, 2.0];
        // Velocity Sigma p and kinetic energy p^T Sigma p / 2 against the
        // written-out covariance.
        let mut velocity = [0.0; 3];
        mass.velocity_into(&p, &mut velocity, &mut scratch);
        let mut energy = 0.0;
        for a in 0..3 {
            let expected: f64 = (0..3).map(|b| cov[a * 3 + b] * p[b]).sum();
            assert_close(velocity[a], expected, 1e-12);
            energy += 0.5 * p[a] * expected;
        }
        assert_close(mass.kinetic_energy(&p, &mut scratch), energy, 1e-12);
        let reported = &mass.inverse_metric_blocks()[0];
        assert!(reported.dense);
        for (value, expected) in reported.values.iter().zip(cov) {
            assert_close(*value, expected, 1e-12);
        }

        // Momentum has covariance Sigma^-1, so Sigma^1/2 p is standard
        // normal: E[p p^T] Sigma = I, checked entry by entry.
        let mut rng = ChaCha8Rng::seed_from_u64(21);
        let mut sampled = [0.0; 3];
        let mut second = [0.0; 9];
        let draws = 200_000;
        for _ in 0..draws {
            mass.sample_momentum_into(&mut rng, &mut sampled, &mut scratch);
            for a in 0..3 {
                for b in 0..3 {
                    second[a * 3 + b] += sampled[a] * sampled[b] / draws as f64;
                }
            }
        }
        for a in 0..3 {
            for b in 0..3 {
                let product: f64 = (0..3).map(|k| second[a * 3 + k] * cov[k * 3 + b]).sum();
                let expected = if a == b { 1.0 } else { 0.0 };
                assert_close(product, expected, 0.03);
            }
        }
        // The U-turn terms are the metric-free delta_q^T p at each end. With
        // p = (0.1, -1, 0) at both ends and delta_q = e_1, delta_q^T p is
        // positive while delta_q^T Sigma p is negative, so this tells
        // momentum from velocity. The arguments are (left_q, left_p,
        // right_q, right_p).
        let p = [0.1, -1.0, 0.0];
        let e_1 = [1.0, 0.0, 0.0];
        let minus_e_1 = [-1.0, 0.0, 0.0];
        let mut v = [0.0; 3];
        mass.velocity_into(&p, &mut v, &mut scratch);
        assert!(v[0] < 0.0);
        assert!(!mass.uturn(&[0.0; 3], &p, &e_1, &p));
        assert!(!mass.uturn(&[0.0; 3], &e_1, &e_1, &e_1));
        // Turning back at either end alone is a U-turn.
        assert!(mass.uturn(&[0.0; 3], &e_1, &e_1, &minus_e_1));
        assert!(mass.uturn(&[0.0; 3], &minus_e_1, &e_1, &e_1));
    }

    #[test]
    fn scalar_block_uses_position_variance_as_inverse_mass_metric() {
        let block = MassBlock {
            start: 0,
            len: 1,
            kind: BlockKind::Scalar { variance: 4.0 },
        };
        let mut scratch = [0.0];
        let momentum = [1.5];
        let mut velocity = [0.0];

        block.velocity_into(&momentum, &mut velocity, &mut scratch);
        assert_eq!(velocity, [6.0]);
        assert_eq!(block.kinetic_energy(&momentum, &mut scratch), 4.5);

        let (left, right) = block.uturn_terms(&[0.0], &momentum, &[2.0], &[-0.5]);
        assert_eq!((left, right), (3.0, -1.0));

        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let mut sampled = [0.0];
        let mut sum_sq = 0.0;
        let draws = 20_000;
        for _ in 0..draws {
            block.sample_momentum_into(&mut rng, &mut sampled, &mut scratch);
            sum_sq += sampled[0] * sampled[0];
        }
        assert_close(sum_sq / draws as f64, 0.25, 0.015);
    }

    #[test]
    fn diagonal_block_operations_share_the_same_inverse_mass_metric() {
        let block = MassBlock {
            start: 0,
            len: 2,
            kind: BlockKind::Diagonal {
                variances: vec![4.0, 0.25],
            },
        };
        let mut scratch = [0.0; 2];
        let momentum = [1.0, -2.0];
        let mut velocity = [0.0; 2];

        block.velocity_into(&momentum, &mut velocity, &mut scratch);
        assert_eq!(velocity, [4.0, -0.5]);
        assert_eq!(block.kinetic_energy(&momentum, &mut scratch), 2.5);

        let left_q = [1.0, -1.0];
        let right_q = [3.0, 2.0];
        let right_p = [-0.5, 4.0];
        let (left, right) = block.uturn_terms(&left_q, &momentum, &right_q, &right_p);
        let delta = [right_q[0] - left_q[0], right_q[1] - left_q[1]];
        assert_eq!(left, delta[0] * momentum[0] + delta[1] * momentum[1]);
        assert_eq!(right, delta[0] * right_p[0] + delta[1] * right_p[1]);

        let mut rng = ChaCha8Rng::seed_from_u64(12);
        let mut sampled = [0.0; 2];
        let mut sum_sq = [0.0; 2];
        let draws = 20_000;
        for _ in 0..draws {
            block.sample_momentum_into(&mut rng, &mut sampled, &mut scratch);
            for i in 0..2 {
                sum_sq[i] += sampled[i] * sampled[i];
            }
        }
        assert_close(sum_sq[0] / draws as f64, 0.25, 0.015);
        assert_close(sum_sq[1] / draws as f64, 4.0, 0.15);
    }

    #[test]
    fn dense_block_operations_share_the_same_inverse_mass_metric() {
        // L L^T = [[4, 1], [1, 1]], whose inverse is
        // [[1/3, -1/3], [-1/3, 4/3]].
        let block = MassBlock {
            start: 0,
            len: 2,
            kind: BlockKind::Dense {
                chol: vec![2.0, 0.0, 0.5, 0.75_f64.sqrt()],
            },
        };
        let mut scratch = [0.0; 2];
        let momentum = [1.0, -2.0];
        let mut velocity = [0.0; 2];

        block.velocity_into(&momentum, &mut velocity, &mut scratch);
        assert_close(velocity[0], 2.0, 1e-12);
        assert_close(velocity[1], -1.0, 1e-12);
        assert_close(block.kinetic_energy(&momentum, &mut scratch), 2.0, 1e-12);

        let left_q = [1.0, -1.0];
        let right_q = [3.0, 2.0];
        let right_p = [-0.5, 4.0];
        let (left, right) = block.uturn_terms(&left_q, &momentum, &right_q, &right_p);
        let delta = [right_q[0] - left_q[0], right_q[1] - left_q[1]];
        assert_close(left, delta[0] * momentum[0] + delta[1] * momentum[1], 1e-12);
        assert_close(right, delta[0] * right_p[0] + delta[1] * right_p[1], 1e-12);

        let mut rng = ChaCha8Rng::seed_from_u64(13);
        let mut sampled = [0.0; 2];
        let mut second_moment = [0.0; 3];
        let draws = 40_000;
        for _ in 0..draws {
            block.sample_momentum_into(&mut rng, &mut sampled, &mut scratch);
            second_moment[0] += sampled[0] * sampled[0];
            second_moment[1] += sampled[0] * sampled[1];
            second_moment[2] += sampled[1] * sampled[1];
        }
        assert_close(second_moment[0] / draws as f64, 1.0 / 3.0, 0.02);
        assert_close(second_moment[1] / draws as f64, -1.0 / 3.0, 0.02);
        assert_close(second_moment[2] / draws as f64, 4.0 / 3.0, 0.04);
    }

    fn vector_graph(dim: usize) -> Graph {
        let mut graph = Graph::new();
        let start = graph.add_vector_params("b", dim);
        graph.vector_normal_logp(start, dim, 0.0, 1.0);
        graph
    }

    /// `count` draws from N(0, Σ) with unit variances and equal correlation `rho`.
    fn equicorrelated_draws(dim: usize, rho: f64, count: usize, seed: u64) -> Vec<Vec<f64>> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        (0..count)
            .map(|_| {
                let shared: f64 = StandardNormal.sample(&mut rng);
                (0..dim)
                    .map(|_| {
                        let own: f64 = StandardNormal.sample(&mut rng);
                        rho.sqrt() * shared + (1.0 - rho).sqrt() * own
                    })
                    .collect()
            })
            .collect()
    }

    fn estimate(graph: &Graph, kind: MetricKind, draws: &[Vec<f64>]) -> MassMatrix {
        let mut accumulator = MassMatrixAccumulator::for_window(graph, kind, draws.len());
        for draw in draws {
            accumulator.update(draw);
        }
        accumulator.finalize()
    }

    #[test]
    fn auto_metric_keeps_isotropic_blocks_diagonal() {
        // Enough draws to be eligible for a dense estimate; the sample
        // covariance's own noise is the only structure there is to find.
        for (dim, count) in [(20, 100), (20, 400), (50, 1100)] {
            let graph = vector_graph(dim);
            let draws = equicorrelated_draws(dim, 0.0, count, dim as u64);
            assert!(!estimate(&graph, MetricKind::Auto, &draws).has_dense_block());
            assert!(estimate(&graph, MetricKind::Dense, &draws).has_dense_block());
            assert!(!estimate(&graph, MetricKind::Diagonal, &draws).has_dense_block());
        }
    }

    #[test]
    fn auto_metric_uses_a_dense_block_for_strong_correlation() {
        let graph = vector_graph(10);
        let draws = equicorrelated_draws(10, 0.9, 200, 5);
        assert!(estimate(&graph, MetricKind::Auto, &draws).has_dense_block());
        // Too few draws per dimension to estimate it, however correlated.
        let short = &draws[..15];
        assert!(!estimate(&graph, MetricKind::Auto, short).has_dense_block());
        assert!(estimate(&graph, MetricKind::Dense, short).has_dense_block());
    }

    #[test]
    fn a_window_that_drifted_between_its_halves_stays_diagonal() {
        // Each half is correlated at 0.95, so both cross-validation folds
        // favor dense; but the halves sit on opposite sides of the origin, so
        // the whole-window covariance that would be installed is dominated by
        // the shift between them and whitens neither half.
        let graph = vector_graph(2);
        let mut draws = equicorrelated_draws(2, 0.95, 200, 11);
        for (index, draw) in draws.iter_mut().enumerate() {
            let shift = if index < 100 { 10.0 } else { -10.0 };
            draw[0] += shift;
            draw[1] -= shift;
        }
        assert!(!estimate(&graph, MetricKind::Auto, &draws).has_dense_block());
        let centered = equicorrelated_draws(2, 0.95, 200, 11);
        assert!(estimate(&graph, MetricKind::Auto, &centered).has_dense_block());
    }

    #[test]
    fn dense_must_still_win_after_the_regularization_installed() {
        // Scales of 1, 1e-4 and 0.1 with correlations 0.5 to 0.9, and halves
        // shifted apart: both cross-validation and an unregularized whole-window
        // score favor dense, but the jitter installed with the dense factor
        // swamps the 1e-8 variance, and the installed dense metric conditions
        // the halves worse than the installed diagonal one.
        let graph = vector_graph(3);
        let sd = [1.0, 1e-4, 0.1];
        let corr = [[1.0, 0.5, 0.8], [0.5, 1.0, 0.9], [0.8, 0.9, 1.0]];
        let mut cov = vec![0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                cov[i * 3 + j] = sd[i] * corr[i][j] * sd[j];
            }
        }
        assert!(cholesky_lower_in_place(&mut cov, 3));
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let draws: Vec<Vec<f64>> = (0..100)
            .map(|index| {
                let z: Vec<f64> = (0..3).map(|_| StandardNormal.sample(&mut rng)).collect();
                let sign = if index < 50 { 1.0 } else { -1.0 };
                let shift = [sign, 0.0, 0.2 * sign];
                (0..3)
                    .map(|i| shift[i] + (0..=i).map(|k| cov[i * 3 + k] * z[k]).sum::<f64>())
                    .collect()
            })
            .collect();
        assert!(!estimate(&graph, MetricKind::Auto, &draws).has_dense_block());
    }

    #[test]
    fn autocorrelated_isotropic_draws_stay_diagonal() {
        // MCMC draws are not independent: an AR(1) chain with coefficient 0.6
        // carries a quarter of the information of independent draws, so the
        // sample covariance's noise is that of a quarter of the draws. Judged
        // by the independent-draw noise bound, many of these windows looked
        // correlated enough to go dense.
        let dim = 40;
        let graph = vector_graph(dim);
        for seed in 0..20 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut state = vec![0.0; dim];
            let draws: Vec<Vec<f64>> = (0..200)
                .map(|_| {
                    for value in state.iter_mut() {
                        let z: f64 = StandardNormal.sample(&mut rng);
                        *value = 0.6 * *value + 0.8 * z;
                    }
                    state.clone()
                })
                .collect();
            assert!(
                !estimate(&graph, MetricKind::Auto, &draws).has_dense_block(),
                "seed {seed}"
            );
        }
    }

    /// Condition number of the covariance a dense block's factor encodes.
    fn dense_condition(mass: &MassMatrix) -> f64 {
        let BlockKind::Dense { chol } = &mass.blocks[0].kind else {
            panic!("expected a dense block");
        };
        let dim = mass.blocks[0].len;
        let cov = faer::Mat::from_fn(dim, dim, |i, j| {
            (0..dim)
                .map(|k| chol[i * dim + k] * chol[j * dim + k])
                .sum::<f64>()
        });
        let eigenvalues = cov.selfadjoint_eigenvalues(faer::Side::Lower);
        let (min, max) = eigenvalues
            .iter()
            .fold((f64::INFINITY, 0.0f64), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        max / min
    }

    #[test]
    fn dense_estimates_from_few_draws_per_dimension_stay_well_conditioned() {
        // Twenty draws in thirty dimensions: the sample covariance is singular
        // and, regularized only toward a small multiple of the identity, had
        // eigenvalues of 2e-4 beside ones near 4 (condition near 2e4).
        let graph = vector_graph(30);
        for seed in 0..5 {
            let draws = equicorrelated_draws(30, 0.0, 20, seed);
            let condition = dense_condition(&estimate(&graph, MetricKind::Dense, &draws));
            assert!(condition < 30.0, "seed {seed}: condition {condition}");
        }
    }

    #[test]
    fn correlations_are_shrunk_only_below_two_draws_per_dimension() {
        let dim = 4;
        let original: Vec<f64> = (0..dim * dim)
            .map(|k| if k % (dim + 1) == 0 { 2.0 } else { 0.9 })
            .collect();
        for (draws, weight) in [(8, 0.0), (100, 0.0), (6, 0.25), (4, 0.5), (1, 0.875)] {
            let mut cov = original.clone();
            assert_eq!(shrink_correlations(&mut cov, dim, draws), weight);
            for (k, (&shrunk, &value)) in cov.iter().zip(&original).enumerate() {
                let expected = if k % (dim + 1) == 0 {
                    value
                } else {
                    value * (1.0 - weight)
                };
                assert_eq!(shrunk, expected, "draws {draws}");
            }
        }
    }

    #[test]
    fn dense_factorization_adds_no_jitter_when_it_succeeds() {
        let cov = vec![4.0, 1.0, 1.0, 1.0];
        let chol = cholesky_with_jitter(cov, 2);
        assert_eq!(chol, vec![2.0, 0.0, 0.5, 0.75_f64.sqrt()]);
        // A singular matrix still factors, through the jittered retry.
        let singular = cholesky_with_jitter(vec![1.0, 1.0, 1.0, 1.0], 2);
        assert!(singular.iter().all(|value| value.is_finite()));
        assert!(singular[3] > 0.0);
    }

    #[test]
    fn metric_names_parse() {
        assert_eq!(MetricKind::parse("auto"), Ok(MetricKind::Auto));
        assert_eq!(MetricKind::parse("diag"), Ok(MetricKind::Diagonal));
        assert_eq!(MetricKind::parse("dense"), Ok(MetricKind::Dense));
        assert_eq!(
            MetricKind::parse("fisher_diag"),
            Ok(MetricKind::FisherDiagonal)
        );
        assert_eq!(
            MetricKind::parse("low_rank"),
            Ok(MetricKind::LowRank(LowRankSettings::default()))
        );
        assert!(MetricKind::parse("unit").is_err());
        assert!(MetricKind::parse("low-rank").is_err());
        let bad = |settings: LowRankSettings| MetricKind::LowRank(settings).validate().is_err();
        let default = LowRankSettings::default();
        assert!(MetricKind::LowRank(default).validate().is_ok());
        assert!(bad(LowRankSettings {
            eigenvalue_cutoff: 1.0,
            ..default
        }));
        assert!(bad(LowRankSettings {
            eigenvalue_cutoff: f64::NAN,
            ..default
        }));
        assert!(bad(LowRankSettings {
            gamma: 0.0,
            ..default
        }));
        assert!(bad(LowRankSettings {
            max_rank: Some(0),
            ..default
        }));
        assert_eq!("diagonal".parse(), Ok(MetricKind::Diagonal));
        assert_eq!(
            "unit".parse::<MetricKind>(),
            Err(MetricKind::parse("unit").unwrap_err())
        );
    }
}
