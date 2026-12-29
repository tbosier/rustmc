//! Pathfinder variational inference.
//!
//! Zhang, Carpenter, Gelman and Vehtari, "Pathfinder: Parallel quasi-Newton
//! variational inference", JMLR 23 (2022), as Stan implements it
//! (`stan/services/pathfinder`). Each path runs L-BFGS on `-log p` from a
//! random start, forms a normal approximation at every iterate from the
//! L-BFGS inverse Hessian (a diagonal plus a low-rank part, see
//! [`GaussianApproximation`]), estimates each one's evidence lower bound
//! (ELBO) by Monte Carlo, and keeps the iterate with the highest estimate.
//! Multi-path Pathfinder runs several paths in parallel and importance
//! resamples their pooled draws with Pareto-smoothed importance sampling
//! ([`psis`]), whose k-hat says how far the result can be trusted.
//!
//! Everything works in unconstrained coordinates on any
//! [`LogDensity`] ([`pathfinder`]) or graph model
//! ([`pathfinder_graph`]). Seeded results do not depend on the thread count
//! (given a target whose own evaluation does not): path `p` draws its start
//! and its Monte Carlo draws from streams keyed by the seed and `p`
//! ([`crate::seeding`]), and the resampling has a stream of its own. A graph
//! model's seed is first keyed to its data; a [`LogDensity`] holds its data
//! where this module cannot see them, so give separate fits different seeds.
//! L-BFGS needs finite gradients; scoring a draw needs only a finite `log p`,
//! as in Stan.
//!
//! # What counts as a failure
//!
//! As for the samplers, a target that returns `Err` ends the run with that
//! error, and a density or gradient that is NaN or infinite marks a point
//! outside the support. A path *fails*, and is reported in
//! [`PathDiagnostics::error`] rather than dropped, when its start is unusable
//! (a supplied one, or none of the random ones) or when no iterate gives a
//! normal approximation with a finite ELBO estimate. An iterate whose approximation is not a proper normal
//! distribution, or whose ELBO draws leave the support, counts toward
//! [`PathDiagnostics::approximation_failures`] or gets an ELBO of `-inf`.
//! L-BFGS stopping because its line search found no acceptable step is
//! reported in [`PathDiagnostics::termination`]; the path still succeeds if
//! an earlier iterate was usable. The run fails when every path fails, or
//! when every final draw of the successful paths lands outside the support.
//!
//! # Differences from Stan
//!
//! - Only position and gradient updates passing the curvature check
//!   (`s'z > 0` and `|z|^2 / s'z <= 1e12`) enter the approximation, as in the
//!   paper's Algorithms 3 and 4; Stan keeps every update in its history and
//!   applies the check only to the diagonal update.
//! - The returned draws of a path are fresh draws from the selected
//!   approximation; Stan reuses the ELBO draws of the selected iterate as the
//!   first of them.
//! - The L-BFGS trial step after the first iteration is 1 rather than Stan's
//!   cubic extrapolation from the previous step.

mod approximation;
mod lbfgs;

pub use approximation::GaussianApproximation;
pub use lbfgs::LbfgsTermination;

use crate::autodiff::Evaluator;
use crate::data::DataBinding;
use crate::graph::Graph;
use crate::psis;
use crate::sampler::{
    random_initial_position_in_domain, reject_discrete_latent_parameters, with_thread_pool,
    SampleResult, SamplerConfig,
};
use crate::seeding::{
    chain_seed, stream_seed, PATHFINDER_INIT_SEED_DOMAIN, PATHFINDER_PATH_SEED_DOMAIN,
    PATHFINDER_RESAMPLE_SEED_DOMAIN,
};
use crate::target::LogDensity;
use lbfgs::{Lbfgs, LbfgsOptions};
use rand::distributions::{Distribution, WeightedIndex};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::Arc;

/// Pathfinder settings. The defaults are CmdStan's `pathfinder` defaults.
#[derive(Debug, Clone)]
pub struct PathfinderConfig {
    /// Independent paths, each from its own random start (Stan's
    /// `num_paths`, default 4).
    pub num_paths: usize,
    /// Draws each path returns from its selected approximation (Stan's
    /// `num_draws`, default 1000).
    pub num_draws: usize,
    /// Draws importance resampling returns from the pooled paths (Stan's
    /// `num_psis_draws`, default 1000). Not used when `psis_resample` is
    /// false, but still checked: it must be positive.
    pub num_psis_draws: usize,
    /// Monte Carlo draws per ELBO estimate (Stan's `num_elbo_draws`,
    /// default 25).
    pub num_elbo_draws: usize,
    /// Position and gradient updates kept for the inverse Hessian, by
    /// L-BFGS and by the approximation (Stan's `history_size`, default 5).
    pub history_size: usize,
    /// L-BFGS iterations per path (Stan's `max_lbfgs_iters`, default 1000).
    pub max_lbfgs_iters: usize,
    /// First trial step of the line search, along the negative gradient
    /// (Stan's `init_alpha`, default 0.001).
    pub init_alpha: f64,
    /// Convergence when the objective changes by less than this (default
    /// 1e-12).
    pub tol_obj: f64,
    /// Convergence when the relative objective change is below this many
    /// machine epsilons (default 1e4).
    pub tol_rel_obj: f64,
    /// Convergence when the gradient norm is below this (default 1e-8).
    pub tol_grad: f64,
    /// Convergence when `g' H g / max(|f|, 1)` is below this many machine
    /// epsilons (default 1e7).
    pub tol_rel_grad: f64,
    /// Convergence when the step is shorter than this (default 1e-8).
    pub tol_param: f64,
    /// Resample the pooled draws by PSIS (default true). When false the
    /// result holds every path's draws, `num_paths * num_draws` of them
    /// from the successful paths, unweighted.
    pub psis_resample: bool,
    pub seed: u64,
    /// Worker threads for the paths; 0 uses the ambient Rayon pool.
    pub num_threads: usize,
}

impl Default for PathfinderConfig {
    fn default() -> Self {
        Self {
            num_paths: 4,
            num_draws: 1000,
            num_psis_draws: 1000,
            num_elbo_draws: 25,
            history_size: 5,
            max_lbfgs_iters: 1000,
            init_alpha: 1e-3,
            tol_obj: 1e-12,
            tol_rel_obj: 1e4,
            tol_grad: 1e-8,
            tol_rel_grad: 1e7,
            tol_param: 1e-8,
            psis_resample: true,
            seed: 42,
            num_threads: 0,
        }
    }
}

impl PathfinderConfig {
    pub fn validate(&self) -> Result<(), String> {
        let counts = [
            ("num_paths", self.num_paths),
            ("num_draws", self.num_draws),
            ("num_psis_draws", self.num_psis_draws),
            ("num_elbo_draws", self.num_elbo_draws),
            ("history_size", self.history_size),
            ("max_lbfgs_iters", self.max_lbfgs_iters),
        ];
        for (name, value) in counts {
            if value == 0 {
                return Err(format!("{name} must be >= 1"));
            }
        }
        let tolerances = [
            ("init_alpha", self.init_alpha),
            ("tol_obj", self.tol_obj),
            ("tol_rel_obj", self.tol_rel_obj),
            ("tol_grad", self.tol_grad),
            ("tol_rel_grad", self.tol_rel_grad),
            ("tol_param", self.tol_param),
        ];
        for (name, value) in tolerances {
            if !(value.is_finite() && value >= 0.0) {
                return Err(format!("{name} must be finite and >= 0"));
            }
        }
        if !(self.init_alpha.is_finite() && self.init_alpha >= lbfgs::MIN_STEP) {
            return Err(format!(
                "init_alpha must be finite and >= {:e}; the line search never tries a shorter \
                 first step",
                lbfgs::MIN_STEP
            ));
        }
        crate::sampler::check_thread_count(self.num_threads)?;
        crate::sampler::check_request_size(
            "pathfinder draws",
            &[self.num_paths, self.num_draws],
            crate::sampler::MAX_RETAINED_VALUES,
            "reduce num_paths or num_draws",
        )?;
        for (name, count) in [
            ("num_elbo_draws", self.num_elbo_draws),
            ("num_psis_draws", self.num_psis_draws),
        ] {
            crate::sampler::check_request_size(
                name,
                &[count],
                crate::sampler::MAX_RETAINED_VALUES,
                &format!("reduce {name}"),
            )?;
        }
        Ok(())
    }

    fn lbfgs_options(&self) -> LbfgsOptions {
        LbfgsOptions {
            history_size: self.history_size,
            max_iterations: self.max_lbfgs_iters,
            init_alpha: self.init_alpha,
            tol_obj: self.tol_obj,
            tol_rel_obj: self.tol_rel_obj,
            tol_grad: self.tol_grad,
            tol_rel_grad: self.tol_rel_grad,
            tol_param: self.tol_param,
        }
    }
}

/// Calls to the log density and gradient one path made, by purpose.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PathEvaluations {
    /// Finding the start and running L-BFGS, line-search trials included.
    pub optimization: usize,
    /// Estimating the ELBO at each iterate.
    pub elbo: usize,
    /// Scoring the path's returned draws.
    pub draws: usize,
}

impl PathEvaluations {
    pub fn total(&self) -> usize {
        self.optimization + self.elbo + self.draws
    }
}

/// What one path did, whether or not it produced draws.
#[derive(Debug, Clone)]
pub struct PathDiagnostics {
    pub path: usize,
    /// Why the path produced no draws; `None` for a successful path.
    pub error: Option<String>,
    /// The unconstrained start, when one was found.
    pub initial_position: Option<Vec<f64>>,
    /// Why L-BFGS stopped; `None` when it never ran.
    pub termination: Option<LbfgsTermination>,
    /// L-BFGS iterations that moved the point.
    pub iterations: usize,
    /// The ELBO estimate at each iteration, `elbo[l - 1]` for iteration `l`:
    /// `-inf` where an ELBO draw left the support, NaN where no normal
    /// approximation could be formed.
    pub elbo: Vec<f64>,
    /// Iterations whose approximation was not a proper normal distribution.
    pub approximation_failures: usize,
    /// The iteration (1-based) whose approximation was selected.
    pub best_iteration: Option<usize>,
    /// Its ELBO estimate; `-inf` when no iterate was usable.
    pub best_elbo: f64,
    /// The selected approximation.
    pub approximation: Option<GaussianApproximation>,
    pub evaluations: PathEvaluations,
    /// The k-hat of this path's own draws as importance draws for the
    /// target; `None` when it could not be estimated.
    pub pareto_k: Option<f64>,
    /// Returned draws whose log density was not finite.
    pub draws_outside_support: usize,
}

impl PathDiagnostics {
    pub fn succeeded(&self) -> bool {
        self.error.is_none()
    }
}

/// The draws and diagnostics of a Pathfinder run, in unconstrained
/// coordinates.
#[derive(Debug, Clone)]
pub struct PathfinderResult {
    pub param_names: Vec<String>,
    /// One unconstrained vector per draw. After PSIS resampling they are in
    /// the random order they were drawn, not grouped by path. Without
    /// resampling, draws outside the support (log density `-inf`) are left
    /// out, so there can be fewer than requested; each path counts them in
    /// [`PathDiagnostics::draws_outside_support`].
    pub draws: Vec<Vec<f64>>,
    /// `log p` at each draw, `-inf` outside the support.
    pub log_density: Vec<f64>,
    /// The draw's log density under the approximation of the path that
    /// produced it, evaluated at the stored point.
    pub log_approx_density: Vec<f64>,
    /// The path each draw came from.
    pub draw_path: Vec<usize>,
    /// The k-hat of the pooled importance ratios `log p - log q` of every
    /// successful path's draws, the diagnostic of the resampling. Above
    /// [`Self::pareto_k_threshold`] the draws are not a reliable stand-in
    /// for the target. `None` when the tail fit was not possible; see
    /// `pareto_k_tail`.
    pub pareto_k: Option<f64>,
    /// What the tail fit behind `pareto_k` found, from the pooled ratios
    /// before any resampling. [`psis::TailFit::NoTail`] means the largest
    /// ratios are equal, so the approximation does not miss mass where the
    /// target's weight is largest; it says nothing about draws with small
    /// ratios, which count fully when the draws are not resampled. The other
    /// cases without a k-hat leave the draws unchecked.
    pub pareto_k_tail: psis::TailFit,
    /// Draws pooled from the successful paths before any resampling.
    pub pooled_draws: usize,
    /// Whether the draws were importance resampled.
    pub resampled: bool,
    /// Distinct points among the returned draws, compared bit for bit
    /// (resampling repeats draws, and far from the origin different normal
    /// draws can round to the same point).
    pub distinct_draws: usize,
    /// Every path, failed ones included, in path order.
    pub paths: Vec<PathDiagnostics>,
}

impl PathfinderResult {
    /// The k-hat above which the pooled draws are unreliable:
    /// `min(1 - 1 / log10(S), 0.7)` for the `S` pooled draws, or 0 when
    /// `S <= 10` ([`psis::pareto_k_threshold`]).
    pub fn pareto_k_threshold(&self) -> f64 {
        psis::pareto_k_threshold(self.pooled_draws)
    }

    /// Paths that produced draws.
    pub fn successful_paths(&self) -> usize {
        self.paths.iter().filter(|p| p.succeeded()).count()
    }

    /// Mean of the returned draws, per coordinate.
    pub fn mean(&self) -> Vec<f64> {
        let n = self.param_names.len();
        let Some(first) = self.draws.first() else {
            return vec![f64::NAN; n];
        };
        // Summed as offsets from the first draw, so draws far from the origin
        // (or all equal) do not lose their spread to rounding in the sum.
        let mut offset = vec![0.0; n];
        for draw in &self.draws {
            for ((o, x), x0) in offset.iter_mut().zip(draw).zip(first) {
                *o += x - x0;
            }
        }
        let count = self.draws.len() as f64;
        first
            .iter()
            .zip(&offset)
            .map(|(x0, o)| x0 + o / count)
            .collect()
    }

    /// Sample covariance of the returned draws (`n - 1` denominator),
    /// row-major. With a single draw it is all zeros.
    pub fn covariance(&self) -> Vec<f64> {
        let n = self.param_names.len();
        let mean = self.mean();
        let mut cov = vec![0.0; n * n];
        for draw in &self.draws {
            for i in 0..n {
                let di = draw[i] - mean[i];
                for j in 0..n {
                    cov[i * n + j] += di * (draw[j] - mean[j]);
                }
            }
        }
        let denominator = (self.draws.len().saturating_sub(1)).max(1) as f64;
        cov.iter_mut().for_each(|c| *c /= denominator);
        cov
    }

    /// One start per chain for NUTS or HMC, taken from the returned draws in
    /// order: draws with a finite log density that `usable` accepts, each
    /// point at most once while there are enough. A sampler also needs a
    /// finite gradient at its start, which a draw's finite log density does
    /// not promise, so `usable` should check it. When there are fewer
    /// distinct usable draws than chains (heavily degenerate importance
    /// weights), starts repeat. Resampled draws are mixed across paths, but
    /// without resampling the draws are in path order, so every start can
    /// come from the first successful path.
    ///
    /// # Errors
    ///
    /// No draw is usable, or `usable` fails.
    pub fn initial_positions(
        &self,
        num_chains: usize,
        mut usable: impl FnMut(&[f64]) -> Result<bool, String>,
    ) -> Result<Vec<Vec<f64>>, String> {
        let mut distinct: Vec<&Vec<f64>> = Vec::new();
        let mut seen: HashSet<Vec<u64>> = HashSet::new();
        for (draw, log_p) in self.draws.iter().zip(&self.log_density) {
            if distinct.len() == num_chains {
                break;
            }
            if !log_p.is_finite() || !seen.insert(draw.iter().map(|x| x.to_bits()).collect()) {
                continue;
            }
            if usable(draw)? {
                distinct.push(draw);
            }
        }
        if distinct.is_empty() {
            return Err(
                "no Pathfinder draw has a finite log density and gradient to start \
                        a chain from"
                    .into(),
            );
        }
        Ok((0..num_chains)
            .map(|chain| distinct[chain % distinct.len()].clone())
            .collect())
    }
}

/// Pathfinder on a custom target, in its unconstrained coordinates.
///
/// `initial`, when given, holds one start per path; otherwise each path
/// starts uniformly on (-2, 2) in every coordinate, retried as the samplers
/// retry, from a stream of its own.
///
/// # Errors
///
/// An invalid configuration or `initial`, a target `Err`, or every path
/// failing (the message lists each path's reason).
pub fn pathfinder<T: LogDensity + ?Sized>(
    target: &T,
    config: &PathfinderConfig,
    initial: Option<Vec<Vec<f64>>>,
) -> Result<PathfinderResult, String> {
    let dimension = target.dimension();
    // Before the names: the default names are one string per dimension.
    check_config(config, dimension)?;
    let names = target.parameter_names();
    if dimension == 0
        || names.len() != dimension
        || names.iter().any(String::is_empty)
        || names.iter().collect::<HashSet<_>>().len() != dimension
    {
        return Err(
            "custom target needs a positive dimension and unique nonempty parameter names".into(),
        );
    }
    run(dimension, names, config, initial, || {
        Ok(TargetDensity {
            target,
            scratch: Vec::new(),
        })
    })
}

/// Pathfinder on a graph model bound to `binding`, in the graph's
/// unconstrained coordinates. See [`pathfinder`]. Its streams are keyed by
/// `config.seed` and the data, as the samplers' are.
pub fn pathfinder_graph(
    graph: &Graph,
    binding: &DataBinding,
    config: &PathfinderConfig,
    initial: Option<Vec<Vec<f64>>>,
) -> Result<PathfinderResult, String> {
    reject_discrete_latent_parameters(graph)?;
    binding.validate_for(graph).map_err(|e| e.to_string())?;
    let config = PathfinderConfig {
        seed: binding.fit_seed(config.seed),
        ..config.clone()
    };
    run(
        graph.param_count,
        graph.param_names.clone(),
        &config,
        initial,
        || {
            let evaluator = Evaluator::try_with_binding(graph, binding.clone())
                .map_err(|error| error.to_string())?;
            Ok(GraphDensity { graph, evaluator })
        },
    )
}

/// Sample a custom target with NUTS or HMC, starting each chain from a
/// Pathfinder draw ([`PathfinderResult::initial_positions`]). Returns the
/// fit and the Pathfinder run that chose the starts.
pub fn sample_target_with_pathfinder_init<T: LogDensity + ?Sized>(
    target: &T,
    config: SamplerConfig,
    pathfinder_config: &PathfinderConfig,
) -> Result<(SampleResult, PathfinderResult), String> {
    config.validate()?;
    // The sampler's own size check, before Pathfinder runs and before one
    // start per chain is allocated.
    crate::sampler::check_retained_draws(config.num_chains, config.num_draws, target.dimension())?;
    let found = pathfinder(target, pathfinder_config, None)?;
    let mut density = TargetDensity {
        target,
        scratch: Vec::new(),
    };
    let mut gradient = vec![0.0; target.dimension()];
    let initial = found.initial_positions(config.num_chains, |x| {
        Ok(density.evaluate(x, &mut gradient)?.is_some())
    })?;
    let fit = crate::target::sample_target(target, config, Some(initial))?;
    Ok((fit, found))
}

/// Sample a bound graph model with NUTS or HMC, starting each chain from a
/// Pathfinder draw. See [`sample_target_with_pathfinder_init`].
pub fn sample_bound_with_pathfinder_init(
    graph: Arc<Graph>,
    binding: DataBinding,
    config: SamplerConfig,
    pathfinder_config: &PathfinderConfig,
) -> Result<(SampleResult, PathfinderResult), String> {
    config.validate()?;
    // The sampler's own size check, before Pathfinder runs and before one
    // start per chain is allocated.
    crate::sampler::check_retained_draws(config.num_chains, config.num_draws, graph.param_count)?;
    let found = pathfinder_graph(&graph, &binding, pathfinder_config, None)?;
    let mut density = GraphDensity {
        graph: &graph,
        evaluator: Evaluator::try_with_binding(&graph, binding.clone())
            .map_err(|error| error.to_string())?,
    };
    let mut gradient = vec![0.0; graph.param_count];
    let initial = found.initial_positions(config.num_chains, |x| {
        Ok(density.evaluate(x, &mut gradient)?.is_some())
    })?;
    let fit = crate::sampler::sample_bound_with_init(graph, binding, config, Some(initial))?;
    Ok((fit, found))
}

/// A log density for one path: `Ok(Some(log p))` with the gradient of
/// `log p` written, `Ok(None)` outside the support, `Err` on failure.
trait PathDensity {
    fn evaluate(&mut self, x: &[f64], gradient: &mut [f64]) -> Result<Option<f64>, String>;

    /// `log p` alone, for scoring draws: `Ok(Some)` whenever it is finite,
    /// even where the gradient is not, since a draw's weight needs only the
    /// density (Stan scores draws with `log_prob` alone).
    fn score(&mut self, x: &[f64], gradient: &mut [f64]) -> Result<Option<f64>, String>;
}

struct TargetDensity<'a, T: ?Sized> {
    target: &'a T,
    scratch: Vec<f64>,
}

impl<T: LogDensity + ?Sized> PathDensity for TargetDensity<'_, T> {
    fn evaluate(&mut self, x: &[f64], gradient: &mut [f64]) -> Result<Option<f64>, String> {
        if x.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        // Elements the target does not write stay NaN and mark the point
        // unusable, as in `target::sample_target`.
        self.scratch.clear();
        self.scratch.resize(gradient.len(), f64::NAN);
        let value = self.target.log_density_gradient(x, &mut self.scratch)?;
        if value.is_finite() && self.scratch.iter().all(|g| g.is_finite()) {
            gradient.copy_from_slice(&self.scratch);
            Ok(Some(value))
        } else {
            Ok(None)
        }
    }

    fn score(&mut self, x: &[f64], _gradient: &mut [f64]) -> Result<Option<f64>, String> {
        if x.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        self.scratch.clear();
        self.scratch.resize(x.len(), f64::NAN);
        let value = self.target.log_density_gradient(x, &mut self.scratch)?;
        Ok(value.is_finite().then_some(value))
    }
}

struct GraphDensity<'a> {
    graph: &'a Graph,
    evaluator: Evaluator,
}

impl PathDensity for GraphDensity<'_> {
    fn evaluate(&mut self, x: &[f64], gradient: &mut [f64]) -> Result<Option<f64>, String> {
        if x.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        self.evaluator.compute(self.graph, x);
        let value = self.evaluator.total_logp;
        if value.is_finite() && self.evaluator.grad.iter().all(|g| g.is_finite()) {
            gradient.copy_from_slice(&self.evaluator.grad);
            Ok(Some(value))
        } else {
            Ok(None)
        }
    }

    fn score(&mut self, x: &[f64], _gradient: &mut [f64]) -> Result<Option<f64>, String> {
        if x.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        self.evaluator.compute(self.graph, x);
        let value = self.evaluator.total_logp;
        Ok(value.is_finite().then_some(value))
    }
}

/// One path's output.
struct PathOutcome {
    diagnostics: PathDiagnostics,
    draws: Vec<Vec<f64>>,
    log_p: Vec<f64>,
    log_q: Vec<f64>,
}

/// The configuration checks and the size limits for `dimension`, before
/// anything of that size is allocated.
fn check_config(config: &PathfinderConfig, dimension: usize) -> Result<(), String> {
    config.validate()?;
    crate::sampler::check_request_size(
        "pathfinder draws",
        &[
            config.num_paths,
            config.num_draws,
            dimension.saturating_add(3),
        ],
        crate::sampler::MAX_RETAINED_VALUES,
        "reduce num_paths or num_draws",
    )?;
    for (name, count) in [
        ("num_elbo_draws", config.num_elbo_draws),
        ("num_psis_draws", config.num_psis_draws),
    ] {
        crate::sampler::check_request_size(
            name,
            &[count, dimension.saturating_add(3)],
            crate::sampler::MAX_RETAINED_VALUES,
            &format!("reduce {name}"),
        )?;
    }
    Ok(())
}

fn run<D, F>(
    dimension: usize,
    names: Vec<String>,
    config: &PathfinderConfig,
    initial: Option<Vec<Vec<f64>>>,
    make_density: F,
) -> Result<PathfinderResult, String>
where
    D: PathDensity,
    F: Fn() -> Result<D, String> + Sync,
{
    check_config(config, dimension)?;
    if let Some(positions) = &initial {
        // A start with a non-finite value is the caller's choice for that
        // path only: it fails there, as any unusable start does.
        if positions.len() != config.num_paths || positions.iter().any(|q| q.len() != dimension) {
            return Err("init must contain one unconstrained parameter vector per path".into());
        }
    }
    let results = with_thread_pool(config.num_threads, || {
        (0..config.num_paths)
            .into_par_iter()
            .map(|path| {
                let mut density = make_density()?;
                let start = initial.as_ref().map(|positions| positions[path].as_slice());
                run_path(path, dimension, config, start, &mut density)
                    .map_err(|error| format!("path {path}: {error}"))
            })
            .collect::<Vec<Result<PathOutcome, String>>>()
    })?;
    // Every path runs to the end, so when several report a target error the
    // one returned, the lowest path's, does not depend on thread timing.
    let outcomes = results.into_iter().collect::<Result<Vec<_>, String>>()?;
    combine(names, config, outcomes)
}

/// Pool the paths' draws and resample them.
fn combine(
    names: Vec<String>,
    config: &PathfinderConfig,
    outcomes: Vec<PathOutcome>,
) -> Result<PathfinderResult, String> {
    let mut draws = Vec::new();
    let mut log_p = Vec::new();
    let mut log_q = Vec::new();
    let mut draw_path = Vec::new();
    let mut paths = Vec::with_capacity(outcomes.len());
    for outcome in outcomes {
        let path = outcome.diagnostics.path;
        draw_path.extend(std::iter::repeat_n(path, outcome.draws.len()));
        draws.extend(outcome.draws);
        log_p.extend(outcome.log_p);
        log_q.extend(outcome.log_q);
        paths.push(outcome.diagnostics);
    }
    if draws.is_empty() {
        let reasons: Vec<String> = paths
            .iter()
            .map(|p| {
                format!(
                    "path {}: {}",
                    p.path,
                    p.error.as_deref().unwrap_or("no draws")
                )
            })
            .collect();
        return Err(format!(
            "every Pathfinder path failed; {}",
            reasons.join("; ")
        ));
    }
    let ratios: Vec<f64> = log_p.iter().zip(&log_q).map(|(p, q)| p - q).collect();
    let Some(smoothed) = psis::psis_with_tie_tolerance(&ratios, ratio_rounding(&log_p, &log_q))
    else {
        return Err(format!(
            "none of the {} final Pathfinder draws has a finite log density, so there is \
             nothing to return; the paths' approximations reach outside the target's support \
             (more draws, or a target defined everywhere, may help)",
            draws.len()
        ));
    };
    // CmdStan runs single-path Pathfinder when `num_paths` is 1, which
    // returns the path's draws without importance resampling. A draw outside
    // the support has weight zero, so it is left out here as resampling
    // would leave it out; each path counts them in `draws_outside_support`.
    if !config.psis_resample || config.num_paths == 1 {
        let pooled = draws.len();
        let keep: Vec<usize> = (0..pooled).filter(|&i| log_p[i].is_finite()).collect();
        let distinct = keep
            .iter()
            .map(|&i| draws[i].iter().map(|x| x.to_bits()).collect::<Vec<u64>>())
            .collect::<HashSet<_>>()
            .len();
        let mut kept_draws = Vec::with_capacity(keep.len());
        let mut draws = draws.into_iter().map(Some).collect::<Vec<_>>();
        for &i in &keep {
            kept_draws.push(draws[i].take().expect("each index is kept once"));
        }
        return Ok(PathfinderResult {
            param_names: names,
            draws: kept_draws,
            log_density: keep.iter().map(|&i| log_p[i]).collect(),
            log_approx_density: keep.iter().map(|&i| log_q[i]).collect(),
            draw_path: keep.iter().map(|&i| draw_path[i]).collect(),
            pareto_k: smoothed.pareto_k,
            pareto_k_tail: smoothed.tail,
            pooled_draws: pooled,
            resampled: false,
            distinct_draws: distinct,
            paths,
        });
    }
    let weights: Vec<f64> = smoothed.log_weights.iter().map(|w| w.exp()).collect();
    let index = WeightedIndex::new(&weights)
        .map_err(|error| format!("importance weights are unusable: {error}"))?;
    let mut rng =
        ChaCha8Rng::seed_from_u64(stream_seed(config.seed, PATHFINDER_RESAMPLE_SEED_DOMAIN));
    let chosen: Vec<usize> = (0..config.num_psis_draws)
        .map(|_| index.sample(&mut rng))
        .collect();
    let distinct = chosen
        .iter()
        .map(|&i| draws[i].iter().map(|x| x.to_bits()).collect::<Vec<u64>>())
        .collect::<HashSet<_>>()
        .len();
    Ok(PathfinderResult {
        param_names: names,
        draws: chosen.iter().map(|&i| draws[i].clone()).collect(),
        log_density: chosen.iter().map(|&i| log_p[i]).collect(),
        log_approx_density: chosen.iter().map(|&i| log_q[i]).collect(),
        draw_path: chosen.iter().map(|&i| draw_path[i]).collect(),
        pareto_k: smoothed.pareto_k,
        pareto_k_tail: smoothed.tail,
        pooled_draws: draws.len(),
        resampled: true,
        distinct_draws: distinct,
        paths,
    })
}

/// How far apart two importance ratios `log p - log q` can be from rounding
/// alone: 64 machine epsilons times the largest magnitude of `log p` or
/// `log q` among the draws that can be in the PSIS tail (the `M + 1` largest
/// finite ratios). If every ratio in the tail is within this of the cutoff,
/// there is no tail ([`psis::psis_with_tie_tolerance`]), so an approximation
/// that matches the target exactly is not reported as having a short tail.
/// Draws further down do not count: a draw with `log p` near `-1e18` cannot
/// be in the tail, and letting it set the scale would hide a real one.
/// Exact matches on Gaussian targets of 1 to 400 dimensions, with constants
/// up to 2e13 added to `log p`, spread those ratios by at most 2.3 of these
/// epsilons. The tolerance only decides whether there is a tail, never which
/// ratios are in it. It grows with `|log p|` in the tail, because the
/// rounding of `log p` does: with a constant of 2e13 it is 0.28, and a
/// constant near 1e15 would make it as large as the spread of a real heavy
/// tail.
fn ratio_rounding(log_p: &[f64], log_q: &[f64]) -> f64 {
    let mut finite: Vec<(f64, usize)> = log_p
        .iter()
        .zip(log_q)
        .map(|(p, q)| p - q)
        .enumerate()
        .filter(|(_, r)| r.is_finite())
        .map(|(i, r)| (r, i))
        .collect();
    let candidates = (psis::tail_length(log_p.len()) + 1).min(finite.len());
    if candidates == 0 {
        return 64.0 * f64::EPSILON;
    }
    // The `candidates` largest ratios, in any order.
    finite.select_nth_unstable_by(candidates - 1, |a, b| b.0.total_cmp(&a.0));
    let scale = finite[..candidates].iter().fold(1.0f64, |m, &(_, i)| {
        m.max(log_p[i].abs()).max(log_q[i].abs())
    });
    64.0 * f64::EPSILON * scale
}

/// The curvature check of Algorithm 3 (Stan's `check_curve`): keep the
/// update only when `s'z > 0` and the gradient changed at most `1e12` times
/// more than the position along it.
fn curvature_ok(s: &[f64], z: &[f64]) -> bool {
    let sz = lbfgs::dot(s, z);
    sz > 0.0 && sz.is_finite() && (lbfgs::dot(z, z) / sz).abs() <= 1e12
}

/// Gilbert and Lemaréchal's (1989, eq. 4.9) update of the inverse Hessian
/// diagonal, Algorithm 3 line 9. Leaves `alpha` alone if the result would
/// not be positive and finite.
fn update_alpha(alpha: &mut [f64], s: &[f64], z: &[f64]) {
    let a: f64 = z
        .iter()
        .zip(alpha.iter())
        .map(|(zi, ai)| zi * ai * zi)
        .sum();
    let b = lbfgs::dot(z, s);
    let c: f64 = s
        .iter()
        .zip(alpha.iter())
        .map(|(si, ai)| si * si / ai)
        .sum();
    let updated: Vec<f64> = alpha
        .iter()
        .zip(s.iter().zip(z))
        .map(|(&ai, (&si, &zi))| {
            1.0 / (a / (b * ai) + zi * zi / b - a * si * si / (b * c * ai * ai))
        })
        .collect();
    if updated.iter().all(|v| v.is_finite() && *v > 0.0) {
        alpha.copy_from_slice(&updated);
    }
}

/// Draws, their log densities under the target, and under the
/// approximation.
type Draws = (Vec<Vec<f64>>, Vec<f64>, Vec<f64>);

/// Draws from `approximation` with their log densities under it and under
/// the target.
fn draw_from(
    approximation: &GaussianApproximation,
    count: usize,
    rng: &mut ChaCha8Rng,
    density: &mut impl PathDensity,
) -> Result<Draws, String> {
    let n = approximation.dimension();
    let mut draws = Vec::with_capacity(count);
    let mut log_p = Vec::with_capacity(count);
    let mut log_q = Vec::with_capacity(count);
    let mut u = vec![0.0; n];
    let mut gradient = vec![0.0; n];
    for _ in 0..count {
        for value in u.iter_mut() {
            *value = rng.sample(StandardNormal);
        }
        let mut draw = vec![0.0; n];
        approximation.transform(&u, &mut draw);
        // Score the stored point, not `u`: far from the origin the stored
        // coordinates are rounded, and one stored point must have one log q.
        log_q.push(approximation.log_density(&draw));
        log_p.push(
            density
                .score(&draw, &mut gradient)?
                .unwrap_or(f64::NEG_INFINITY),
        );
        draws.push(draw);
    }
    Ok((draws, log_p, log_q))
}

/// Run one path. `Err` is a target failure, which ends the whole run; a
/// path that merely fails is an `Ok` outcome with an error in its
/// diagnostics.
fn run_path(
    path: usize,
    dimension: usize,
    config: &PathfinderConfig,
    start: Option<&[f64]>,
    density: &mut impl PathDensity,
) -> Result<PathOutcome, String> {
    let mut diagnostics = PathDiagnostics {
        path,
        error: None,
        initial_position: None,
        termination: None,
        iterations: 0,
        elbo: Vec::new(),
        approximation_failures: 0,
        best_iteration: None,
        best_elbo: f64::NEG_INFINITY,
        approximation: None,
        evaluations: PathEvaluations::default(),
        pareto_k: None,
        draws_outside_support: 0,
    };
    let failed = |mut diagnostics: PathDiagnostics, error: String| PathOutcome {
        diagnostics: {
            diagnostics.error = Some(error);
            diagnostics
        },
        draws: Vec::new(),
        log_p: Vec::new(),
        log_q: Vec::new(),
    };
    let mut gradient = vec![0.0; dimension];
    let mut start_evaluations = 0;
    let start = match start {
        Some(position) => {
            start_evaluations += 1;
            if density.evaluate(position, &mut gradient)?.is_none() {
                diagnostics.evaluations.optimization = start_evaluations;
                return Ok(failed(
                    diagnostics,
                    "the log density or its gradient is not finite at the supplied init".into(),
                ));
            }
            position.to_vec()
        }
        None => {
            let mut target_error = None;
            let found = random_initial_position_in_domain(
                config.seed,
                path,
                dimension,
                PATHFINDER_INIT_SEED_DOMAIN,
                |position| {
                    start_evaluations += 1;
                    density
                        .evaluate(position, &mut gradient)
                        .map(|v| v.is_some())
                        .inspect_err(|error| target_error = Some(error.clone()))
                },
            );
            if let Some(error) = target_error {
                return Err(error);
            }
            match found {
                Ok(position) => position,
                Err(_) => {
                    diagnostics.evaluations.optimization = start_evaluations;
                    return Ok(failed(
                        diagnostics,
                        "no start with a finite log density and gradient was found among 100 \
                         uniform draws on (-2, 2) and the origin; pass init"
                            .into(),
                    ));
                }
            }
        }
    };
    // `gradient` holds the gradient of log p at the start: the last point
    // evaluated was the accepted one.
    let log_p0 = density.evaluate(&start, &mut gradient)?.ok_or_else(|| {
        "the log density is not reproducible at the start: it was finite and is not now".to_string()
    })?;
    start_evaluations += 1;
    diagnostics.initial_position = Some(start.clone());
    let objective_gradient: Vec<f64> = gradient.iter().map(|g| -g).collect();
    let mut lbfgs = Lbfgs::new(config.lbfgs_options(), start, -log_p0, objective_gradient);
    let mut rng =
        ChaCha8Rng::seed_from_u64(chain_seed(config.seed, path, PATHFINDER_PATH_SEED_DOMAIN));
    let mut alpha = vec![1.0; dimension];
    let mut pairs: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut previous_x = lbfgs.x.clone();
    let mut previous_g = lbfgs.g.clone();
    let mut best: Option<GaussianApproximation> = None;
    let mut elbo_evaluations = 0;
    loop {
        let iterations_before = lbfgs.iterations;
        let outcome = lbfgs.step(&mut |x: &[f64], g: &mut [f64]| {
            Ok(density.evaluate(x, g)?.map(|log_p| {
                g.iter_mut().for_each(|v| *v = -*v);
                -log_p
            }))
        })?;
        // No move (a failed line search, or a start that was already
        // stationary) gives no new curvature and no new iterate to judge.
        if lbfgs.iterations == iterations_before {
            diagnostics.termination = outcome;
            break;
        }
        let s: Vec<f64> = lbfgs
            .x
            .iter()
            .zip(&previous_x)
            .map(|(a, b)| a - b)
            .collect();
        let z: Vec<f64> = lbfgs
            .g
            .iter()
            .zip(&previous_g)
            .map(|(a, b)| a - b)
            .collect();
        previous_x.clone_from(&lbfgs.x);
        previous_g.clone_from(&lbfgs.g);
        if curvature_ok(&s, &z) {
            update_alpha(&mut alpha, &s, &z);
            if pairs.len() == config.history_size {
                pairs.remove(0);
            }
            pairs.push((s, z));
        }
        let grad_log_p: Vec<f64> = lbfgs.g.iter().map(|g| -g).collect();
        let elbo = match GaussianApproximation::new(&lbfgs.x, &grad_log_p, &alpha, &pairs) {
            None => {
                diagnostics.approximation_failures += 1;
                f64::NAN
            }
            Some(approximation) => {
                let (_, log_p, log_q) =
                    draw_from(&approximation, config.num_elbo_draws, &mut rng, density)?;
                elbo_evaluations += config.num_elbo_draws;
                let elbo = log_p.iter().zip(&log_q).map(|(p, q)| p - q).sum::<f64>()
                    / config.num_elbo_draws as f64;
                if elbo.is_finite() && elbo > diagnostics.best_elbo {
                    diagnostics.best_elbo = elbo;
                    diagnostics.best_iteration = Some(lbfgs.iterations);
                    best = Some(approximation);
                }
                // -inf when a draw left the support; never NaN, since log q
                // is finite.
                if elbo.is_nan() {
                    f64::NEG_INFINITY
                } else {
                    elbo
                }
            }
        };
        diagnostics.elbo.push(elbo);
        if let Some(reason) = outcome {
            diagnostics.termination = Some(reason);
            break;
        }
    }
    diagnostics.iterations = lbfgs.iterations;
    diagnostics.evaluations.optimization = start_evaluations + lbfgs.evaluations;
    diagnostics.evaluations.elbo = elbo_evaluations;
    let Some(approximation) = best else {
        let reason = diagnostics
            .termination
            .map_or("did not run", LbfgsTermination::as_str);
        let error = format!(
            "no iteration gave a normal approximation with a finite ELBO estimate \
             ({} L-BFGS iterations, stopped by {reason}; {} approximations were not \
             positive definite, the rest had ELBO draws outside the support)",
            diagnostics.iterations, diagnostics.approximation_failures
        );
        return Ok(failed(diagnostics, error));
    };
    let (draws, log_p, log_q) = draw_from(&approximation, config.num_draws, &mut rng, density)?;
    diagnostics.evaluations.draws = config.num_draws;
    diagnostics.draws_outside_support = log_p.iter().filter(|v| !v.is_finite()).count();
    let ratios: Vec<f64> = log_p.iter().zip(&log_q).map(|(p, q)| p - q).collect();
    diagnostics.pareto_k = psis::psis_with_tie_tolerance(&ratios, ratio_rounding(&log_p, &log_q))
        .and_then(|r| r.pareto_k);
    diagnostics.approximation = Some(approximation);
    Ok(PathOutcome {
        diagnostics,
        draws,
        log_p,
        log_q,
    })
}
