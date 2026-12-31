use crate::autodiff::Evaluator;
use crate::data::DataBinding;
use crate::diagnostics::{self, DiagnosticsReport};
use crate::forecast_common::{checked_value_count, MAX_MATERIALIZED_VALUES};
use crate::graph::{Graph, Op, ParamTransform};
use crate::hmc::{self, ChainResult, HmcConfig, TransitionStats};
pub use crate::mass_matrix::MetricKind;
use crate::mass_matrix::{InverseMetricBlock, MassMatrix};
use crate::nuts::{self, NutsConfig};
use crate::progress::{ProgressGuard, ProgressState};
use crate::seeding::{chain_seed, SAMPLER_FIT_SEED_DOMAIN, SAMPLER_INIT_SEED_DOMAIN};
use crate::target::GradientEvaluator;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::sync::Arc;

/// Most `f64` values one generic-model request may hold: a fit's retained
/// draws, counted once although constrained and unconstrained copies may
/// both be kept, or one set of prior-predictive, posterior-predictive,
/// log-likelihood or deterministic draws. At eight bytes each this is 8 GB.
///
/// It exists to turn a request that could never be allocated, such as
/// `draws=10**12`, into an error instead of a process abort; it is not a
/// bound on peak memory, and it is set well above what ordinary fits need
/// (4 chains of 1000 draws of a 30,000-observation log-likelihood hold 120
/// million values). A request below it can still exhaust a smaller machine.
pub const MAX_RETAINED_VALUES: usize = 1_000_000_000;

/// Refuse a request whose `factors` multiply to more than `limit` values, or
/// overflow, naming what to reduce in `hint`.
pub(crate) fn check_request_size(
    what: &str,
    factors: &[usize],
    limit: usize,
    hint: &str,
) -> Result<usize, String> {
    checked_value_count("request", factors, limit).map_err(|error| match error.requested {
        Some(count) => {
            format!("{what} would hold {count} values, above the safety limit of {limit}; {hint}")
        }
        None => format!("{what} size overflows the safety limit of {limit} values; {hint}"),
    })
}

/// Refuse a fit whose retained draws would exceed [`MAX_RETAINED_VALUES`].
///
/// Each draw is its own vector, whose header costs as much as three values,
/// so a fit of many tiny draws is counted by what it really holds.
pub(crate) fn check_retained_draws(
    num_chains: usize,
    num_draws: usize,
    param_count: usize,
) -> Result<usize, String> {
    check_request_size(
        "sampling",
        &[num_chains, num_draws, param_count.saturating_add(3)],
        MAX_RETAINED_VALUES,
        "reduce chains or draws, or the number of parameters",
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerType {
    Nuts,
    Hmc,
}

#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub sampler: SamplerType,
    pub num_chains: usize,
    pub num_draws: usize,
    pub num_warmup: usize,
    pub step_size: f64,
    /// Desired average acceptance probability for step-size adaptation.
    pub target_accept: f64,
    /// HMC only: fixed number of leapfrog steps.
    pub num_leapfrog_steps: usize,
    /// NUTS only: maximum tree depth (default 10).
    pub max_tree_depth: usize,
    pub seed: u64,
    pub num_threads: usize,
    pub show_progress: bool,
    /// How warmup estimates the metric of vector parameters; see
    /// [`MetricKind`].
    pub metric: MetricKind,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            sampler: SamplerType::Nuts,
            num_chains: 4,
            num_draws: 1000,
            num_warmup: 500,
            step_size: 0.0,
            target_accept: 0.80,
            num_leapfrog_steps: 15,
            max_tree_depth: 10,
            seed: 42,
            num_threads: 0,
            show_progress: true,
            metric: MetricKind::Auto,
        }
    }
}

/// Settings for a batch of independent fits: [`SamplerConfig`] without
/// `num_threads`, since the batch's own pool runs every chain.
///
/// The defaults are smaller than a single fit's on purpose (one chain of 300
/// warmup and 500 draws, tree depth 8): a batch of many small series trades
/// per-fit diagnostics for throughput. They match the Python `batch_sample`
/// defaults, which the bindings' signature writes out separately, so a change
/// here has to be made there too.
#[derive(Debug, Clone)]
pub struct BatchSampleConfig {
    pub sampler: SamplerType,
    pub num_chains: usize,
    pub num_draws: usize,
    pub num_warmup: usize,
    pub step_size: f64,
    pub target_accept: f64,
    pub num_leapfrog_steps: usize,
    pub max_tree_depth: usize,
    pub seed: u64,
    pub show_progress: bool,
    /// How warmup estimates the metric of vector parameters.
    pub metric: MetricKind,
}

impl Default for BatchSampleConfig {
    fn default() -> Self {
        Self {
            sampler: SamplerType::Nuts,
            num_chains: 1,
            num_draws: 500,
            num_warmup: 300,
            step_size: 0.0,
            target_accept: 0.80,
            num_leapfrog_steps: 15,
            max_tree_depth: 8,
            seed: 42,
            show_progress: true,
            metric: MetricKind::Auto,
        }
    }
}

impl SamplerConfig {
    /// Validate controls at the Rust boundary before any allocation or execution.
    pub fn validate(&self) -> Result<(), String> {
        if self.num_chains == 0 {
            return Err("chains must be >= 1".into());
        }
        if self.num_draws == 0 {
            return Err("draws must be >= 1".into());
        }
        if self.num_warmup == 0 {
            return Err("warmup must be >= 1".into());
        }
        // Both kernels' settings are checked whichever sampler is selected.
        validate_step_size(self.step_size)?;
        validate_target_accept(self.target_accept)?;
        validate_max_tree_depth(self.max_tree_depth)?;
        validate_leapfrog_steps(self.num_leapfrog_steps)?;
        check_thread_count(self.num_threads)?;
        // Every iteration keeps a transition record; refuse a run whose
        // records alone could not be allocated before any chain starts.
        check_request_size(
            "sampling's transition records",
            &[
                self.num_chains,
                self.num_warmup.saturating_add(self.num_draws),
            ],
            MAX_MATERIALIZED_VALUES,
            "reduce chains, warmup or draws",
        )?;
        // The draws themselves: at least one value each, whatever the model.
        check_retained_draws(self.num_chains, self.num_draws, 1)?;
        Ok(())
    }

    /// The NUTS kernel's share of this configuration.
    pub(crate) fn nuts_config(&self) -> NutsConfig {
        NutsConfig {
            step_size: self.step_size,
            target_accept: self.target_accept,
            max_tree_depth: self.max_tree_depth,
            num_draws: self.num_draws,
            num_warmup: self.num_warmup,
            metric: self.metric,
        }
    }

    /// The HMC kernel's share of this configuration.
    pub(crate) fn hmc_config(&self) -> HmcConfig {
        HmcConfig {
            step_size: self.step_size,
            target_accept: self.target_accept,
            num_leapfrog_steps: self.num_leapfrog_steps,
            num_draws: self.num_draws,
            num_warmup: self.num_warmup,
            metric: self.metric,
        }
    }
}

impl BatchSampleConfig {
    /// The checks [`SamplerConfig::validate`] applies, with the same messages.
    pub fn validate(&self) -> Result<(), String> {
        self.sampler_config(self.seed).validate()
    }

    /// The single-fit configuration with these settings, `seed`, a pool of
    /// `num_threads` workers (0 for the ambient one) and `show_progress`.
    pub fn to_sampler_config(
        &self,
        seed: u64,
        num_threads: usize,
        show_progress: bool,
    ) -> SamplerConfig {
        SamplerConfig {
            sampler: self.sampler,
            num_chains: self.num_chains,
            num_draws: self.num_draws,
            num_warmup: self.num_warmup,
            metric: self.metric,
            step_size: self.step_size,
            target_accept: self.target_accept,
            num_leapfrog_steps: self.num_leapfrog_steps,
            max_tree_depth: self.max_tree_depth,
            seed,
            num_threads,
            show_progress,
        }
    }

    /// One cell's fit: it runs on the batch's pool and under the batch's
    /// progress bar, if any.
    fn sampler_config(&self, seed: u64) -> SamplerConfig {
        self.to_sampler_config(seed, 0, false)
    }
}

/// Check caller-supplied starting points: one finite vector per chain.
pub(crate) fn validate_initial_values(
    initial: Option<Vec<Vec<f64>>>,
    chains: usize,
    dimension: usize,
) -> Result<Option<Vec<Vec<f64>>>, String> {
    let Some(positions) = initial else {
        return Ok(None);
    };
    if positions.len() != chains
        || positions
            .iter()
            .any(|q| q.len() != dimension || q.iter().any(|x| !x.is_finite()))
    {
        return Err("init must contain one finite unconstrained parameter vector per chain".into());
    }
    Ok(Some(positions))
}

/// Half-width of the box an unsupplied start is drawn from, in unconstrained
/// coordinates: Stan's `init_radius`.
const RANDOM_INIT_RADIUS: f64 = 2.0;
/// Draws tried before an unsupplied start falls back to the origin, as many as
/// Stan tries.
const RANDOM_INIT_ATTEMPTS: usize = 100;

/// Find a start for `chain` when the caller supplied none.
///
/// Each coordinate is drawn uniformly from (-2, 2) on the unconstrained scale,
/// Stan's convention, from a stream of its own so the draws do not depend on
/// or disturb the chain's sampling stream. Starting every chain at the origin
/// made them agree before they had explored anything, which is exactly what
/// R-hat needs them not to do. A draw is kept when `usable` accepts it (the
/// density and gradient are finite there); after
/// [`RANDOM_INIT_ATTEMPTS`] refusals the origin is tried, and if that is
/// refused too the fit fails with an error asking for `init`.
///
/// `usable` returns `Err` for an evaluation failure, which ends the search:
/// that is not something another random point can fix.
pub(crate) fn random_initial_position(
    seed: u64,
    chain: usize,
    dimension: usize,
    usable: impl FnMut(&[f64]) -> Result<bool, String>,
) -> Result<Vec<f64>, String> {
    random_initial_position_in_domain(seed, chain, dimension, SAMPLER_INIT_SEED_DOMAIN, usable)
}

/// [`random_initial_position`] drawing from the stream `domain` keys, so
/// another stage (Pathfinder's paths) can search the same box without
/// sharing the sampler's starts.
pub(crate) fn random_initial_position_in_domain(
    seed: u64,
    chain: usize,
    dimension: usize,
    domain: u64,
    mut usable: impl FnMut(&[f64]) -> Result<bool, String>,
) -> Result<Vec<f64>, String> {
    let mut rng = ChaCha8Rng::seed_from_u64(chain_seed(seed, chain, domain));
    let mut position = vec![0.0; dimension];
    for _ in 0..RANDOM_INIT_ATTEMPTS {
        for value in position.iter_mut() {
            *value = rng.gen_range(-RANDOM_INIT_RADIUS..RANDOM_INIT_RADIUS);
        }
        if usable(&position)? {
            return Ok(position);
        }
    }
    position.fill(0.0);
    if usable(&position)? {
        return Ok(position);
    }
    Err(format!(
        "chain {chain}: no initial point with a finite log density and gradient was found \
         ({RANDOM_INIT_ATTEMPTS} uniform draws on (-{RANDOM_INIT_RADIUS}, {RANDOM_INIT_RADIUS}) \
         in unconstrained space, then the origin); pass init= with a valid starting point"
    ))
}

/// The RNG for fitting chain `chain` of a fit seeded with `seed`.
///
/// Chains are keyed through [`chain_seed`] rather than `seed + chain`, so a fit
/// seeded 42 does not share chain 1's stream with chain 0 of a fit seeded 43.
pub(crate) fn chain_rng(seed: u64, chain: usize) -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(chain_seed(seed, chain, SAMPLER_FIT_SEED_DOMAIN))
}

/// Starting point for a raw kernel: the caller's vector, checked, or the
/// origin.
pub(crate) fn kernel_initial_position(
    init: Option<Vec<f64>>,
    dimension: usize,
) -> Result<Vec<f64>, String> {
    match init {
        None => Ok(vec![0.0; dimension]),
        Some(position) if position.len() == dimension && position.iter().all(|x| x.is_finite()) => {
            Ok(position)
        }
        Some(position) if position.len() != dimension => Err(format!(
            "init must be a finite unconstrained vector of length {dimension}, got length {}",
            position.len()
        )),
        Some(_) => Err("init must contain only finite unconstrained values".to_string()),
    }
}

/// The checks and setup the public raw kernels (`nuts::run_chain(_bound)`,
/// `hmc::run_chain(_bound)`) share, before `run` drives the chain.
///
/// These kernels do not pass through any other entry point in this module, so
/// the discrete-latent check and the request-size checks `SamplerConfig::validate`
/// and [`checked_initial`] make have to happen here or not at all. `binding` is
/// `None` when the data are still embedded in `graph`.
pub(crate) fn run_raw_kernel(
    graph: &Graph,
    binding: Option<DataBinding>,
    (num_warmup, num_draws): (usize, usize),
    init: Option<Vec<f64>>,
    run: impl FnOnce(Vec<f64>, &mut Evaluator) -> ChainResult,
) -> Result<ChainResult, String> {
    // A chain keeps a record of every iteration and a vector per draw; refuse
    // a request whose buffers could not be allocated rather than abort.
    check_request_size(
        "sampling's transition records",
        &[num_warmup.saturating_add(num_draws)],
        MAX_MATERIALIZED_VALUES,
        "reduce warmup or draws",
    )?;
    check_retained_draws(1, num_draws, graph.param_count)?;
    reject_discrete_latent_parameters(graph)?;
    let binding = match binding {
        Some(binding) => binding,
        None => DataBinding::from_graph(graph).map_err(|error| error.to_string())?,
    };
    let mut evaluator =
        Evaluator::try_with_binding(graph, binding).map_err(|error| error.to_string())?;
    let position = kernel_initial_position(init, graph.param_count)?;
    Ok(run(position, &mut evaluator))
}

/// Run one chain of the kernel `config` selects from a start the caller has
/// already checked. `sample*` and `target::sample_target` both run chains
/// through here.
pub(crate) fn run_kernel(
    config: &SamplerConfig,
    graph: &Graph,
    rng: &mut ChaCha8Rng,
    init: Vec<f64>,
    progress: Option<&ProgressState>,
    evaluator: &mut impl GradientEvaluator,
) -> ChainResult {
    match config.sampler {
        SamplerType::Nuts => nuts::run_chain_with_evaluator(
            graph,
            &config.nuts_config(),
            rng,
            init,
            progress,
            evaluator,
        ),
        SamplerType::Hmc => hmc::run_chain_with_evaluator(
            graph,
            &config.hmc_config(),
            rng,
            init,
            progress,
            evaluator,
        ),
    }
}

#[derive(Debug, Clone)]
pub struct SampleResult {
    pub samples: Vec<Vec<Vec<f64>>>,
    /// Exact sampler positions, indexed by chain/draw/parameter, retained when
    /// any parameter is transformed. Constrained floating-point draws cannot
    /// always be inverted (for example sigmoid(40) rounds to one).
    pub unconstrained_samples: Option<Arc<Vec<Vec<Vec<f64>>>>>,
    pub accept_rates: Vec<f64>,
    pub step_sizes: Vec<f64>,
    pub divergences: Vec<usize>,
    pub transitions: Vec<Vec<TransitionStats>>,
    pub param_names: Vec<String>,
    /// The NUTS maximum tree depth the chains ran with, which tree-depth
    /// saturation is counted against. `None` for HMC, and for a NUTS fit
    /// loaded from an artifact that did not record it.
    pub max_tree_depth: Option<usize>,
}

impl SampleResult {
    /// Gather the kernels' per-chain output, moving each chain's draws and
    /// telemetry rather than copying them. `config` is the one the chains ran
    /// with.
    pub(crate) fn from_chains(
        chains: Vec<ChainResult>,
        param_names: Vec<String>,
        config: &SamplerConfig,
    ) -> Self {
        let mut result = Self {
            samples: Vec::with_capacity(chains.len()),
            unconstrained_samples: None,
            accept_rates: Vec::with_capacity(chains.len()),
            step_sizes: Vec::with_capacity(chains.len()),
            divergences: Vec::with_capacity(chains.len()),
            transitions: Vec::with_capacity(chains.len()),
            param_names,
            max_tree_depth: match config.sampler {
                SamplerType::Nuts => Some(config.max_tree_depth),
                SamplerType::Hmc => None,
            },
        };
        for chain in chains {
            result.samples.push(chain.samples);
            result.accept_rates.push(chain.accept_rate);
            result.step_sizes.push(chain.step_size);
            result.divergences.push(chain.divergences);
            result.transitions.push(chain.transitions);
        }
        result
    }

    /// Posterior mean per parameter, from the same implementation the summary
    /// table uses.
    ///
    /// See [`diagnostics::scaled_moments`]: the draws are centred and scaled
    /// before they are summed, so a posterior whose draws sit near the top of
    /// the representable range reports a finite mean rather than an infinity,
    /// and reports the same one `diagnostics()` does.
    pub fn mean(&self) -> Vec<f64> {
        let n_params = self.param_names.len();
        if !self.is_rectangular() {
            return vec![f64::NAN; n_params];
        }
        (0..n_params)
            .map(|i| diagnostics::scaled_moments(|| self.draws_of(i)).0)
            .collect()
    }

    /// Posterior standard deviation per parameter, from the same implementation
    /// the summary table uses.
    ///
    /// This is the sample standard deviation (`n - 1` in the denominator), as
    /// the summary table has always reported; before the two paths were shared
    /// this one divided by `n` and the two disagreed by `sqrt(n / (n - 1))`.
    pub fn std(&self) -> Vec<f64> {
        let n_params = self.param_names.len();
        if !self.is_rectangular() {
            return vec![f64::NAN; n_params];
        }
        (0..n_params)
            .map(|i| diagnostics::scaled_moments(|| self.draws_of(i)).1)
            .collect()
    }

    /// Whether `samples` is the rectangular chain × draw × parameter array the
    /// sampler produces.
    ///
    /// These fields are public, so a caller can assemble one that is not.
    /// `compute_diagnostics` refuses such an array outright — a ragged one has
    /// no chain axis to compute R-hat along — and reports NaN for every
    /// parameter; the moments agree with it rather than indexing past the end
    /// of a short draw or averaging different parameters over different numbers
    /// of draws.
    fn is_rectangular(&self) -> bool {
        let Some(first) = self.samples.first() else {
            return false;
        };
        let n_draws = first.len();
        let n_params = self.param_names.len();
        n_draws > 0
            && self.samples.iter().all(|chain| {
                chain.len() == n_draws && chain.iter().all(|draw| draw.len() == n_params)
            })
    }

    /// Every draw of parameter `index`, chain-major. Requires
    /// [`Self::is_rectangular`].
    ///
    /// The order is the order the naive loop accumulated in; the summation
    /// order is part of the reported value.
    fn draws_of(&self, index: usize) -> impl Iterator<Item = f64> + '_ {
        self.samples
            .iter()
            .flat_map(move |chain| chain.iter().map(move |draw| draw[index]))
    }

    pub fn total_divergences(&self) -> usize {
        self.divergences.iter().sum()
    }

    /// Mean of the chains' acceptance rates (0 with no chains), the figure
    /// the summary table reports.
    pub fn mean_accept_rate(&self) -> f64 {
        diagnostics::mean_accept_rate(&self.accept_rates)
    }

    pub fn diagnostics(&self) -> DiagnosticsReport {
        diagnostics::compute_diagnostics(
            &self.samples,
            &self.param_names,
            &self.accept_rates,
            self.total_divergences(),
        )
    }

    /// Every failed or unavailable check of this fit, by the one rule
    /// [`diagnostics::fit_warnings`] applies to every engine.
    pub fn warnings(&self) -> Vec<diagnostics::FitWarning> {
        let transitions = self.transition_diagnostics();
        diagnostics::fit_warnings(
            &self.diagnostics(),
            diagnostics::SamplerTelemetry::Hamiltonian(&transitions),
        )
    }

    /// The diagnostics table, ending with one line for each check
    /// [`Self::warnings`] reports as failed.
    pub fn summary(&self) -> String {
        let report = self.diagnostics();
        let transitions = self.transition_diagnostics();
        let warnings = diagnostics::fit_warnings(
            &report,
            diagnostics::SamplerTelemetry::Hamiltonian(&transitions),
        );
        report.to_table_with_warnings(None, &warnings)
    }

    /// Structured per-transition telemetry aggregated across chains, with
    /// tree-depth saturation counted against [`Self::max_tree_depth`].
    pub fn transition_diagnostics(&self) -> diagnostics::TransitionDiagnosticsReport {
        diagnostics::compute_transition_diagnostics_with_max_tree_depth(
            &self.transitions,
            self.max_tree_depth,
        )
    }
}

/// The most worker threads a call may ask for.
///
/// It is above the core count of any one machine this is likely to run on. A
/// pool of this size takes seconds to start, and the time grows faster than the
/// count, so that a request for a million did not return.
pub const MAX_THREADS: usize = 4096;

/// Refuse a pool of more than [`MAX_THREADS`] workers.
pub(crate) fn check_thread_count(threads: usize) -> Result<(), String> {
    if threads > MAX_THREADS {
        return Err(format!(
            "{threads} threads is above the safety limit of {MAX_THREADS}"
        ));
    }
    Ok(())
}

pub(crate) fn with_thread_pool<T, F>(num_threads: usize, f: F) -> Result<T, String>
where
    F: FnOnce() -> T + Send,
    T: Send,
{
    check_thread_count(num_threads)?;
    if num_threads > 0 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .map_err(|error| format!("could not build sampler thread pool: {error}"))?;
        Ok(pool.install(f))
    } else {
        Ok(f())
    }
}

fn validate_initial_target(
    graph: &Graph,
    binding: DataBinding,
    initial: &[f64],
) -> Result<(), String> {
    let mut evaluator =
        Evaluator::try_with_binding(graph, binding).map_err(|error| error.to_string())?;
    evaluator.compute(graph, initial);
    if !evaluator.total_logp.is_finite() {
        return Err(format!(
            "initial log density is not finite at the supplied initialization ({})",
            evaluator.total_logp
        ));
    }
    if let Some((index, value)) = evaluator
        .grad
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        let name = graph
            .param_names
            .get(index)
            .map_or("<unknown>", String::as_str);
        return Err(format!(
            "initial gradient for parameter '{}' is not finite at the supplied initialization ({})",
            name, value
        ));
    }
    Ok(())
}

/// Reject discrete latent parameters before any gradient-based sampling.
///
/// HMC and NUTS evolve a continuous Euclidean state, so a discrete latent needs
/// marginalisation or a discrete transition kernel. `Bernoulli::prior` and
/// `Poisson::prior` build exactly that — `Op::BernoulliLogP` / `Op::PoissonLogP`
/// over a free `Op::Param` — and the two fail differently, neither usefully:
///
/// Both densities now check their support — `bernoulli_logp_scalar` returns
/// -inf off `{0, 1}` and `count_sampling::log_mass` returns -inf for a
/// fractional count — so every off-integer proposal is rejected and the chain
/// is pinned to its integer initialization, reporting divergence on every
/// transition while the step size collapses. Not a wrong number, but no number
/// at all, and no support error either: without this check the run looks like
/// an ordinary fit that simply mixed badly.
///
/// Before the support check landed, Bernoulli failed worse than that rather
/// than better: `x * ln p + (1 - x) * ln(1 - p)` is constant over all of R at
/// `p = 0.5`, so the chain random-walked a flat direction and returned
/// fractional "draws" for a parameter whose support is `{0, 1}`, reaching -813
/// within 20 draws.
///
/// The `ModelSpec` layer already refuses these priors, but that check is
/// upstream of the sampler: a Rust caller assembling a `Graph` by hand bypasses
/// it entirely. This scan sits on the graph itself, so it covers every
/// gradient-based entry point in this module, plus `model::GraphModel::sample`,
/// which funnels here.
///
/// The raw kernels `nuts::run_chain`, `nuts::run_chain_bound`, `hmc::run_chain`
/// and `hmc::run_chain_bound` are `pub` and do not pass through the `sample*`
/// entry points, so they call this through [`run_raw_kernel`]. That is why they
/// return a `Result` rather than a bare `ChainResult`. `sampler`'s own chains
/// go through [`run_kernel`] instead, having already run this once at their
/// boundary.
///
/// Observed data is never rejected, and not by a heuristic: the observation
/// likelihoods (`obs_logp_bernoulli_logit`, `obs_logp_poisson_log`) are a
/// different op entirely — `Op::ObsLogP`, whose response is `obs_data_idx`, an
/// index into the binding's observation vectors rather than a `NodeId` — so a
/// sampled value cannot occupy the response side of one, and they are not
/// visited here at all. A discrete *latent* is the other shape: `x: NodeId`
/// pointing at `Op::Param`.
///
/// A free parameter reaching `x` indirectly counts too —
/// `bernoulli_logp(graph.exp(param), p)`, or an artifact wiring an
/// `Add`/`Sigmoid` between them. Such a graph is equally invalid, and worse in
/// one respect: `Op::BernoulliLogP`'s backward pass propagates no adjoint to
/// `x` at all, so the term moves the density without moving the gradient.
/// `Graph::reachable_param` does the walk, over an exhaustive match on `Op`
/// that lives beside the enum so it cannot fall behind it. No constructor in
/// this crate builds that shape — `Bernoulli::prior` and `Poisson::prior` both
/// pass a bare parameter — so this is about what the published `Graph` API
/// lets a caller assemble.
pub(crate) fn reject_discrete_latent_parameters(graph: &Graph) -> Result<(), String> {
    let mut offenders: Vec<(usize, &str, &str)> = Vec::new();
    // Scan every node rather than just `graph.logp_terms`. For a graph built
    // through `Graph`'s own API the two are equivalent, because `bernoulli_logp`
    // and `poisson_logp` always register the term they create. Scanning all
    // nodes costs one extra pass and does not rely on that invariant holding for
    // every future constructor, so it fails closed if one ever forgets to
    // register its term.
    //
    // Cost is one pass over the nodes, plus one operand walk per discrete term
    // found. Models with no `Bernoulli`/`Poisson` prior — which is nearly all
    // of them — pay only the pass; a model with `d` discrete terms pays `d`
    // walks, each allocating and clearing one bitmap over the nodes. Both are
    // negligible beside the sampling that follows.
    for node in &graph.nodes {
        let (x, family) = match node.op {
            Op::BernoulliLogP { x, .. } => (x, "Bernoulli"),
            Op::PoissonLogP { x, .. } => (x, "Poisson"),
            _ => continue,
        };
        // A transform cannot rescue a discrete support, so every free parameter
        // under one of these densities is an offender regardless of its
        // `ParamTransform` — and regardless of how many nodes separate it from
        // the density. A discrete term over a constant reaches no parameter and
        // is not a latent, so it is left alone.
        let Some(index) = graph.reachable_param(x) else {
            continue;
        };
        let name = graph
            .param_names
            .get(index)
            .map_or("<unknown>", String::as_str);
        offenders.push((index, name, family));
    }
    if offenders.is_empty() {
        return Ok(());
    }
    offenders.sort_unstable();
    offenders.dedup();
    let listed: Vec<String> = offenders
        .iter()
        .map(|(_, name, family)| format!("'{name}' ({family})"))
        .collect();
    Err(format!(
        "discrete latent parameter(s) {} cannot be sampled with HMC/NUTS: \
         gradient-based samplers evolve a continuous state, so a discrete \
         parameter requires marginalisation or a discrete transition kernel. \
         Bernoulli and Poisson priors are available for prior-predictive \
         simulation only; for discrete observations use a Bernoulli-logit or \
         Poisson-log observation likelihood instead.",
        listed.join(", ")
    ))
}

// The rules every sampler configuration shares, written once: the
// `SamplerConfig` checks above and the raw kernels' `NutsConfig::validate` and
// `HmcConfig::validate` all call these.

/// The step size warmup starts adapting from (and samples with when there is
/// no warmup), or 0 to have warmup search for one.
pub(crate) fn validate_step_size(step_size: f64) -> Result<(), String> {
    if step_size.is_finite() && step_size >= 0.0 {
        Ok(())
    } else {
        Err("step_size must be finite and >= 0 (0 enables adaptation)".to_string())
    }
}

pub(crate) fn validate_target_accept(target_accept: f64) -> Result<(), String> {
    if target_accept.is_finite() && target_accept > 0.0 && target_accept < 1.0 {
        Ok(())
    } else {
        Err("target_accept must be finite and strictly between 0 and 1".to_string())
    }
}

/// At depth 0 NUTS never expands a tree, so every transition would return its
/// start; past 63 the leaf count overflows.
pub(crate) fn validate_max_tree_depth(max_tree_depth: usize) -> Result<(), String> {
    if (1..=63).contains(&max_tree_depth) {
        Ok(())
    } else {
        Err("max_tree_depth must be between 1 and 63".to_string())
    }
}

/// With no leapfrog step an HMC proposal is its own start, with a stale
/// gradient; with too many the first transition never ends.
pub(crate) fn validate_leapfrog_steps(num_leapfrog_steps: usize) -> Result<(), String> {
    if (1..=MAX_MATERIALIZED_VALUES).contains(&num_leapfrog_steps) {
        Ok(())
    } else {
        Err("num_leapfrog_steps must be between 1 and 25 million".to_string())
    }
}

pub fn sample(graph: Graph, config: SamplerConfig) -> Result<SampleResult, String> {
    graph.validate_shapes().map_err(|e| e.to_string())?;
    let binding = DataBinding::from_graph(&graph).map_err(|e| e.to_string())?;
    sample_bound(Arc::new(graph.structure_only()), binding, config)
}

/// Sample one validated binding while sharing immutable model structure.
pub fn sample_bound(
    graph: Arc<Graph>,
    binding: DataBinding,
    config: SamplerConfig,
) -> Result<SampleResult, String> {
    sample_bound_with_init(graph, binding, config, None)
}

/// Sample with one explicit raw (unconstrained) initial vector per chain.
/// `None` draws each chain's start uniformly from (-2, 2) in unconstrained
/// space, retrying until the density and gradient are finite there.
pub fn sample_bound_with_init(
    graph: Arc<Graph>,
    binding: DataBinding,
    config: SamplerConfig,
    initial: Option<Vec<Vec<f64>>>,
) -> Result<SampleResult, String> {
    config.validate()?;
    let initial = checked_initial(&graph, &binding, &config, initial)?;

    let progress_state = config.show_progress.then(|| {
        Arc::new(ProgressState::new(
            config.num_chains,
            config.num_draws,
            config.num_warmup,
            approximate_leapfrog_steps(&config),
        ))
    });
    let _progress_guard = progress_state
        .as_ref()
        .map(|ps| ProgressGuard::spawn(Arc::clone(ps)));

    with_thread_pool(config.num_threads, || {
        sample_checked(
            &graph,
            &binding,
            &config,
            initial.as_deref(),
            progress_state.as_deref(),
        )
    })?
}

/// The checks every gradient-based fit passes before any chain runs, returning
/// the validated starts.
///
/// Single chokepoint: `sample`, `sample_bound`, the batch entry points and
/// `model::GraphModel::sample` all funnel through here.
fn checked_initial(
    graph: &Graph,
    binding: &DataBinding,
    config: &SamplerConfig,
    initial: Option<Vec<Vec<f64>>>,
) -> Result<Option<Vec<Vec<f64>>>, String> {
    reject_discrete_latent_parameters(graph)?;
    check_retained_draws(config.num_chains, config.num_draws, graph.param_count)?;
    let initial = validate_initial_values(initial, config.num_chains, graph.param_count)?;
    binding.validate_for(graph).map_err(|e| e.to_string())?;
    if let Some(positions) = &initial {
        for position in positions {
            validate_initial_target(graph, binding.clone(), position)?;
        }
    }
    Ok(initial)
}

/// What [`sample_nuts_experimental`] returns. Experimental, for
/// `benchmarks/adaptation_attribution.py`; not a supported API.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct ExperimentalNutsFit {
    pub result: SampleResult,
    /// Per chain, the inverse metric its draws were sampled with.
    pub inverse_metrics: Vec<Vec<InverseMetricBlock>>,
}

/// Experimental, for `benchmarks/adaptation_attribution.py`; not a supported
/// API. NUTS as [`sample_bound_with_init`] runs it, without a progress bar,
/// also reporting each chain's final inverse metric. With `frozen`, chain `c`
/// uses `frozen[c]`'s metric and step size for every transition, warmup
/// included, and adapts neither; `config.step_size` and `config.metric` are
/// then ignored.
///
/// # Errors
///
/// As [`sample_bound_with_init`], and when the sampler is not NUTS or
/// `frozen` does not hold one metric of the model's dimension per chain.
#[doc(hidden)]
pub fn sample_nuts_experimental(
    graph: Arc<Graph>,
    binding: DataBinding,
    config: SamplerConfig,
    initial: Option<Vec<Vec<f64>>>,
    frozen: Option<Vec<nuts::FrozenAdaptation>>,
) -> Result<ExperimentalNutsFit, String> {
    config.validate()?;
    if config.sampler != SamplerType::Nuts {
        return Err("the experimental entry point runs NUTS only".into());
    }
    if let Some(frozen) = &frozen {
        if frozen.len() != config.num_chains || frozen.iter().any(|f| f.dim() != graph.param_count)
        {
            return Err(format!(
                "frozen adaptation needs one metric of dimension {} per chain ({})",
                graph.param_count, config.num_chains
            ));
        }
    }
    let initial = checked_initial(&graph, &binding, &config, initial)?;
    let nuts_config = config.nuts_config();
    let seed = binding.fit_seed(config.seed);
    with_thread_pool(config.num_threads, || {
        let chains: Vec<(ChainResult, MassMatrix)> = (0..config.num_chains)
            .into_par_iter()
            .map(|chain| {
                let position = match &initial {
                    Some(positions) => positions[chain].clone(),
                    None => random_graph_initial_position(&graph, &binding, seed, chain)?,
                };
                let mut rng = chain_rng(seed, chain);
                let mut evaluator = Evaluator::try_with_binding(&graph, binding.clone())
                    .map_err(|error| error.to_string())?;
                Ok(nuts::run_chain_reporting_metric(
                    &graph,
                    &nuts_config,
                    &mut rng,
                    position,
                    None,
                    &mut evaluator,
                    frozen.as_ref().map(|frozen| &frozen[chain]),
                ))
            })
            .collect::<Result<_, String>>()?;
        let (chains, metrics): (Vec<_>, Vec<_>) = chains.into_iter().unzip();
        let mut result = SampleResult::from_chains(chains, graph.param_names.clone(), &config);
        let (samples, unconstrained_samples) =
            constrain_chains(&graph, std::mem::take(&mut result.samples))?;
        result.samples = samples;
        result.unconstrained_samples = unconstrained_samples;
        Ok(ExperimentalNutsFit {
            result,
            inverse_metrics: metrics
                .iter()
                .map(MassMatrix::inverse_metric_blocks)
                .collect(),
        })
    })?
}

/// For the progress bar only: the leapfrog count is approximate for NUTS.
fn approximate_leapfrog_steps(config: &SamplerConfig) -> usize {
    match config.sampler {
        SamplerType::Hmc => config.num_leapfrog_steps,
        SamplerType::Nuts => 1 << (config.max_tree_depth / 2),
    }
}

/// Run and constrain every chain of a fit that passed [`checked_initial`].
fn sample_checked(
    graph: &Graph,
    binding: &DataBinding,
    config: &SamplerConfig,
    initial: Option<&[Vec<f64>]>,
    progress: Option<&ProgressState>,
) -> Result<SampleResult, String> {
    let chains = run_chains(graph, binding, config, initial, progress)?;
    let mut result = SampleResult::from_chains(chains, graph.param_names.clone(), config);
    let (samples, unconstrained_samples) =
        constrain_chains(graph, std::mem::take(&mut result.samples))?;
    result.samples = samples;
    result.unconstrained_samples = unconstrained_samples;
    Ok(result)
}

/// Run every chain of one fit on the current Rayon pool.
///
/// Chain `c` samples from [`chain_rng`]`(seed, c)`, where `seed` is `config.seed` keyed to
/// the data ([`DataBinding::fit_seed`]), and starts at `initial[c]`, or at a
/// [`random_initial_position`] when none was supplied.
fn run_chains(
    graph: &Graph,
    binding: &DataBinding,
    config: &SamplerConfig,
    initial: Option<&[Vec<f64>]>,
    progress: Option<&ProgressState>,
) -> Result<Vec<ChainResult>, String> {
    let seed = binding.fit_seed(config.seed);
    (0..config.num_chains)
        .into_par_iter()
        .map(|chain| {
            let position = match initial {
                Some(positions) => positions[chain].clone(),
                None => random_graph_initial_position(graph, binding, seed, chain)?,
            };
            let mut rng = chain_rng(seed, chain);
            let mut evaluator = Evaluator::try_with_binding(graph, binding.clone())
                .map_err(|error| error.to_string())?;
            Ok(run_kernel(
                config,
                graph,
                &mut rng,
                position,
                progress,
                &mut evaluator,
            ))
        })
        .collect()
}

fn random_graph_initial_position(
    graph: &Graph,
    binding: &DataBinding,
    seed: u64,
    chain: usize,
) -> Result<Vec<f64>, String> {
    let mut evaluator =
        Evaluator::try_with_binding(graph, binding.clone()).map_err(|error| error.to_string())?;
    random_initial_position(seed, chain, graph.param_count, |position| {
        evaluator.compute(graph, position);
        Ok(evaluator.total_logp.is_finite() && evaluator.grad.iter().all(|g| g.is_finite()))
    })
}

pub(crate) type ChainDraws = Vec<Vec<Vec<f64>>>;

/// Back-transform every chain's draws to the constrained scale, keeping the
/// raw positions too when any parameter is transformed.
///
/// `raw` is moved, not copied: into the result's raw draws when any parameter
/// is transformed, and into the constrained draws when none is, since the
/// identity transform returns its input unchanged.
pub(crate) fn constrain_chains(
    graph: &Graph,
    raw: ChainDraws,
) -> Result<(ChainDraws, Option<Arc<ChainDraws>>), String> {
    let transforms = &graph.param_transforms;
    let transformed = transforms
        .iter()
        .any(|t| !matches!(t, ParamTransform::Identity));
    let (samples, unconstrained) = if transformed {
        let samples: ChainDraws = raw
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|draw| {
                        draw.iter()
                            .enumerate()
                            .map(|(i, &raw)| transforms[i].apply(raw))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        (samples, Some(Arc::new(raw)))
    } else {
        (raw, None)
    };
    for draw in samples.iter().flatten() {
        validate_constrained_draw(draw, &graph.param_names)?;
    }
    Ok((samples, unconstrained))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchSeedPolicy {
    /// Stable version-one cell IDs, invariant to ordering and chunk boundaries.
    CellIdV1,
    /// Dataset `i` is fitted with seed `seed + (i << 32)`, the positional
    /// scheme of the original generic batch API. Only the cell seed is
    /// preserved: the chains below it are keyed and started as in any other
    /// fit, so draws from releases that seeded chain `c` as `seed + c` and
    /// started every chain at the origin are not reproduced.
    PositionV0,
}

#[derive(Debug, Clone)]
pub struct BoundBatchOptions {
    pub threads: usize,
    pub chunk_size: usize,
    pub collect_errors: bool,
    pub seed_policy: BatchSeedPolicy,
}

impl Default for BoundBatchOptions {
    fn default() -> Self {
        Self {
            threads: 1,
            chunk_size: 64,
            collect_errors: false,
            seed_policy: BatchSeedPolicy::CellIdV1,
        }
    }
}

/// Execute generic models on the same bounded pool and cell-ID scheme as forecasts.
/// Bind errors are cell results so callers can retain successful datasets.
///
/// Initialization is keyed by stable dataset ID; a dataset without one draws
/// random starts like [`sample_bound_with_init`]. Invalid per-cell initial
/// positions follow the selected error collection policy.
pub fn sample_batch_bound_with_initial(
    graph: Arc<Graph>,
    bindings: Vec<(String, Result<DataBinding, String>)>,
    config: BatchSampleConfig,
    options: BoundBatchOptions,
    mut initial: std::collections::HashMap<String, Vec<Vec<f64>>>,
) -> Result<Vec<Result<SampleResult, String>>, String> {
    config.validate()?;
    let ids: std::collections::HashSet<_> = bindings.iter().map(|(id, _)| id.as_str()).collect();
    if let Some(id) = initial.keys().find(|id| !ids.contains(id.as_str())) {
        return Err(format!(
            "initialization supplied for unknown dataset ID '{id}'"
        ));
    }
    let cells = bindings
        .into_iter()
        .map(|(id, binding)| BatchCell {
            initial: initial.remove(&id),
            id,
            graph: Arc::clone(&graph),
            binding,
        })
        .collect();
    sample_batch_cells(cells, config, options)
}

/// One dataset of a batch: the structure to fit, its data (or why it could
/// not be bound), and optionally one start per chain.
#[derive(Debug, Clone)]
pub struct BatchCell {
    pub id: String,
    pub graph: Arc<Graph>,
    pub binding: Result<DataBinding, String>,
    pub initial: Option<Vec<Vec<f64>>>,
}

/// Fit independent cells, which may have different structures, on a bounded
/// pool.
///
/// Each cell is fitted as [`sample_bound_with_init`] would fit it, with the
/// seed [`BoundBatchOptions::seed_policy`] chooses. With `collect_errors` a
/// failed cell is that cell's result; otherwise the first failure ends the
/// batch as `"dataset '<id>': <error>"`. `config.show_progress` draws one
/// progress bar over every chain of every cell.
pub fn sample_batch_cells(
    cells: Vec<BatchCell>,
    config: BatchSampleConfig,
    options: BoundBatchOptions,
) -> Result<Vec<Result<SampleResult, String>>, String> {
    use crate::forecast_batch::{execute_batch, execute_batch_fail_fast, BatchError};
    config.validate()?;
    check_thread_count(options.threads)?;
    let progress_state = config.show_progress.then(|| {
        Arc::new(ProgressState::new(
            cells.len() * config.num_chains,
            config.num_draws,
            config.num_warmup,
            approximate_leapfrog_steps(&config.sampler_config(config.seed)),
        ))
    });
    let _progress_guard = progress_state
        .as_ref()
        .map(|ps| ProgressGuard::spawn(Arc::clone(ps)));
    let cells: Vec<_> = cells
        .into_iter()
        .enumerate()
        .map(|(index, cell)| (cell.id.clone(), (index, cell)))
        .collect();
    let fit = |(index, cell): &(usize, BatchCell), stable_seed| {
        // The policy chooses the cell's seed; its chains are then keyed from
        // that seed exactly as a single fit's are.
        let seed = match options.seed_policy {
            BatchSeedPolicy::CellIdV1 => stable_seed,
            BatchSeedPolicy::PositionV0 => config.seed.wrapping_add((*index as u64) << 32),
        };
        let binding = cell.binding.clone()?;
        // Chain work runs on the batch's own pool.
        let cell_config = config.sampler_config(seed);
        let initial = checked_initial(&cell.graph, &binding, &cell_config, cell.initial.clone())?;
        sample_checked(
            &cell.graph,
            &binding,
            &cell_config,
            initial.as_deref(),
            progress_state.as_deref(),
        )
    };
    if options.collect_errors {
        execute_batch(
            &cells,
            config.seed,
            options.threads,
            options.chunk_size,
            fit,
        )
    } else {
        execute_batch_fail_fast(
            &cells,
            config.seed,
            options.threads,
            options.chunk_size,
            fit,
        )
        .map(|results| results.into_iter().map(Ok).collect())
        .map_err(|error| match error {
            BatchError::Configuration(error) => error,
            BatchError::Cell { id, error } => format!("dataset '{id}': {error}"),
        })
    }
}

fn validate_constrained_draw(draw: &[f64], names: &[String]) -> Result<(), String> {
    if let Some(index) = draw.iter().position(|value| !value.is_finite()) {
        return Err(format!(
            "sampled parameter '{}' is nonfinite after transformation",
            names[index]
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::current_num_threads;

    #[test]
    fn size_limits_admit_ordinary_large_requests() {
        // 4 chains of 1000 draws of a 30,000-parameter model, or of a
        // 30,000-observation log-likelihood, are ordinary fits.
        assert!(check_retained_draws(4, 1000, 30_000).is_ok());
        assert!(check_request_size("x", &[4000, 30_000], MAX_RETAINED_VALUES, "").is_ok());
        let config = SamplerConfig {
            num_chains: 4,
            num_warmup: 100_000,
            num_draws: 1_000_000,
            ..Default::default()
        };
        assert!(config.validate().is_ok());
        let error = check_retained_draws(4, 1000, 300_000).unwrap_err();
        assert!(
            error.contains("safety limit") && error.contains("parameters"),
            "{error}"
        );
        assert!(check_retained_draws(usize::MAX, 2, 1).is_err());
    }

    #[test]
    fn transformed_results_retain_exact_raw_tail_positions() {
        let mut graph = Graph::new();
        crate::distributions::BetaDist::prior(&mut graph, "p", 0.01, 0.01);
        let config = SamplerConfig {
            num_chains: 2,
            num_draws: 4,
            num_warmup: 1,
            step_size: 1e-9,
            max_tree_depth: 2,
            show_progress: false,
            ..Default::default()
        };
        let result = sample_bound_with_init(
            Arc::new(graph.structure_only()),
            DataBinding::from_graph(&graph).unwrap(),
            config.clone(),
            Some(vec![vec![40.0], vec![50.0]]),
        )
        .unwrap();
        let raw = result.unconstrained_samples.as_ref().unwrap();
        for (chain_index, chain) in raw.iter().enumerate() {
            let mut rng = chain_rng(config.seed, chain_index);
            let expected = nuts::run_chain(
                &graph,
                &NutsConfig {
                    step_size: config.step_size,
                    target_accept: config.target_accept,
                    max_tree_depth: config.max_tree_depth,
                    num_draws: config.num_draws,
                    num_warmup: config.num_warmup,
                    metric: config.metric,
                },
                &mut rng,
                Some(vec![40.0 + 10.0 * chain_index as f64]),
                None,
            )
            .expect("continuous test model must run");
            assert_eq!(chain, &expected.samples);
            assert!(chain.iter().all(|q| q[0].is_finite() && q[0] > 39.0));
            assert!(result.samples[chain_index].iter().all(|q| q[0] == 1.0));
        }
        let cloned = result.clone();
        assert!(Arc::ptr_eq(
            raw,
            cloned.unconstrained_samples.as_ref().unwrap()
        ));
        let mut identity = Graph::new();
        crate::distributions::Normal::prior(&mut identity, "x", 0.0, 1.0);
        assert!(sample(identity, config)
            .unwrap()
            .unconstrained_samples
            .is_none());
    }

    #[test]
    fn batch_paths_retain_raw_chain_axes() {
        let mut graph = Graph::new();
        crate::distributions::BetaDist::prior(&mut graph, "p", 0.01, 0.01);
        let config = BatchSampleConfig {
            num_chains: 2,
            num_draws: 20,
            num_warmup: 50,
            show_progress: false,
            ..Default::default()
        };
        // The position policy seeds dataset `i` as `seed + (i << 32)`, so
        // dataset 0 is fitted exactly as a single fit seeded `seed` is.
        let single = sample_bound_with_init(
            Arc::new(graph.structure_only()),
            DataBinding::from_graph(&graph).unwrap(),
            config.sampler_config(config.seed),
            None,
        )
        .unwrap();
        let bound = sample_batch_bound_with_initial(
            Arc::new(graph.structure_only()),
            vec![("0".into(), Ok(DataBinding::from_graph(&graph).unwrap()))],
            config,
            BoundBatchOptions {
                seed_policy: BatchSeedPolicy::PositionV0,
                ..Default::default()
            },
            Default::default(),
        )
        .unwrap();
        let bound = bound[0].as_ref().unwrap();
        let raw = bound.unconstrained_samples.as_ref().unwrap();
        assert_eq!(raw.len(), 2);
        assert_eq!(raw[0].len(), 20);
        assert_eq!(raw, single.unconstrained_samples.as_ref().unwrap());
        assert_eq!(bound.samples, single.samples);
        for (position, constrained) in raw.iter().flatten().zip(bound.samples.iter().flatten()) {
            assert_eq!(graph.param_transforms[0].apply(position[0]), constrained[0]);
        }
    }

    #[test]
    fn kernel_configs_forward_every_setting_unchanged() {
        // Every value distinct, so a swapped or shifted field shows.
        let config = SamplerConfig {
            num_draws: 11,
            num_warmup: 13,
            step_size: 0.25,
            target_accept: 0.7,
            num_leapfrog_steps: 17,
            max_tree_depth: 5,
            metric: MetricKind::Dense,
            ..Default::default()
        };
        let nuts = config.nuts_config();
        assert_eq!(
            (
                nuts.num_draws,
                nuts.num_warmup,
                nuts.step_size,
                nuts.target_accept,
                nuts.max_tree_depth,
                nuts.metric,
            ),
            (11, 13, 0.25, 0.7, 5, MetricKind::Dense)
        );
        let hmc = config.hmc_config();
        assert_eq!(
            (
                hmc.num_draws,
                hmc.num_warmup,
                hmc.step_size,
                hmc.target_accept,
                hmc.num_leapfrog_steps,
                hmc.metric,
            ),
            (11, 13, 0.25, 0.7, 17, MetricKind::Dense)
        );
    }

    #[test]
    fn batch_configs_convert_and_validate_as_single_fits() {
        let batch = BatchSampleConfig {
            sampler: SamplerType::Hmc,
            num_chains: 3,
            step_size: 0.2,
            seed: 7,
            metric: MetricKind::Dense,
            ..Default::default()
        };
        let single = batch.to_sampler_config(9, 2, true);
        assert_eq!(
            (
                single.sampler,
                single.num_chains,
                single.num_draws,
                single.num_warmup,
                single.step_size,
                single.target_accept,
                single.num_leapfrog_steps,
                single.max_tree_depth,
                single.metric,
            ),
            (
                batch.sampler,
                batch.num_chains,
                batch.num_draws,
                batch.num_warmup,
                batch.step_size,
                batch.target_accept,
                batch.num_leapfrog_steps,
                batch.max_tree_depth,
                batch.metric,
            )
        );
        assert_eq!(
            (single.seed, single.num_threads, single.show_progress),
            (9, 2, true)
        );
        // The wording the Python bindings have always used for these.
        let refused = [
            (
                BatchSampleConfig {
                    num_chains: 0,
                    ..batch.clone()
                },
                "chains must be >= 1",
            ),
            (
                BatchSampleConfig {
                    num_draws: 0,
                    ..batch.clone()
                },
                "draws must be >= 1",
            ),
            (
                BatchSampleConfig {
                    num_warmup: 0,
                    ..batch.clone()
                },
                "warmup must be >= 1",
            ),
            (
                BatchSampleConfig {
                    step_size: -1.0,
                    ..batch.clone()
                },
                "step_size must be finite and >= 0 (0 enables adaptation)",
            ),
            (
                BatchSampleConfig {
                    target_accept: 0.0,
                    ..batch.clone()
                },
                "target_accept must be finite and strictly between 0 and 1",
            ),
            (
                BatchSampleConfig {
                    max_tree_depth: 0,
                    ..batch.clone()
                },
                "max_tree_depth must be between 1 and 63",
            ),
            (
                BatchSampleConfig {
                    num_leapfrog_steps: 0,
                    ..batch.clone()
                },
                "num_leapfrog_steps must be between 1 and 25 million",
            ),
            (
                BatchSampleConfig {
                    num_leapfrog_steps: 25_000_001,
                    ..batch.clone()
                },
                "num_leapfrog_steps must be between 1 and 25 million",
            ),
        ];
        for (config, message) in refused {
            assert_eq!(config.validate(), Err(message.to_string()));
            assert_eq!(
                config.to_sampler_config(1, 1, false).validate(),
                Err(message.to_string())
            );
        }
    }

    #[test]
    fn thread_pool_helper_uses_requested_parallelism() {
        let one = with_thread_pool(1, current_num_threads).unwrap();
        let two = with_thread_pool(2, current_num_threads).unwrap();

        assert_eq!(one, 1);
        assert_eq!(two, 2);
    }

    #[test]
    fn invalid_sampling_controls_are_rejected_in_rust() {
        let mut graph = Graph::new();
        crate::distributions::Normal::prior(&mut graph, "x", 0.0, 1.0);
        let base = SamplerConfig {
            show_progress: false,
            ..Default::default()
        };
        let invalid = [
            SamplerConfig {
                num_chains: 0,
                ..base.clone()
            },
            SamplerConfig {
                num_draws: 0,
                ..base.clone()
            },
            SamplerConfig {
                num_leapfrog_steps: 0,
                ..base.clone()
            },
            SamplerConfig {
                max_tree_depth: 64,
                ..base.clone()
            },
            SamplerConfig {
                num_draws: usize::MAX,
                ..base.clone()
            },
            SamplerConfig {
                step_size: f64::NAN,
                ..base.clone()
            },
        ];
        for config in invalid {
            assert!(sample(graph.clone(), config).is_err());
        }
        let binding = DataBinding::from_graph(&graph).unwrap();
        let structure = Arc::new(graph.structure_only());
        assert!(sample_bound_with_init(
            structure.clone(),
            binding.clone(),
            base.clone(),
            Some(vec![vec![0.0]])
        )
        .is_err());
        assert!(sample_bound_with_init(
            structure,
            binding,
            base,
            Some(vec![vec![f64::INFINITY]; 4])
        )
        .is_err());
    }

    #[test]
    fn sample_result_exposes_transition_diagnostics() {
        let result = SampleResult {
            samples: vec![],
            unconstrained_samples: None,
            accept_rates: vec![0.8],
            step_sizes: vec![0.1],
            divergences: vec![1],
            transitions: vec![vec![
                TransitionStats {
                    is_warmup: true,
                    accepted: true,
                    accept_prob: 0.9,
                    energy_error: 0.2,
                    energy: f64::NAN,
                    divergent: false,
                    step_size: 0.1,
                    num_leapfrog_steps: 4,
                    tree_depth: Some(2),
                    termination: None,
                },
                TransitionStats {
                    is_warmup: false,
                    accepted: false,
                    accept_prob: 0.7,
                    energy_error: -0.3,
                    energy: f64::NAN,
                    divergent: true,
                    step_size: 0.1,
                    num_leapfrog_steps: 4,
                    tree_depth: Some(2),
                    termination: None,
                },
            ]],
            param_names: vec!["x".to_string()],
            max_tree_depth: None,
        };

        assert_eq!(result.mean_accept_rate(), 0.8);
        assert_eq!(
            SampleResult {
                accept_rates: vec![],
                ..result.clone()
            }
            .mean_accept_rate(),
            0.0
        );

        let report = result.transition_diagnostics();
        assert_eq!(report.total_transitions, 2);
        assert_eq!(report.total_warmup_transitions, 1);
        assert_eq!(report.total_divergences, 1);
        assert_eq!(report.total_leapfrog_steps, 8);
        assert_eq!(report.chains.len(), 1);
        assert!(report.mean_accept_prob > 0.0);
    }

    #[test]
    fn sampling_reports_when_no_random_start_is_usable() {
        // A negative scale makes the density -inf at every point, so every
        // random draw and then the origin are refused.
        let mut graph = Graph::new();
        let x = graph.add_param("x");
        let zero = graph.add_constant(0.0);
        let negative = graph.add_constant(-1.0);
        graph.normal_logp(x, zero, negative);

        let error = sample(
            graph,
            SamplerConfig {
                num_chains: 1,
                num_draws: 1,
                num_warmup: 1,
                show_progress: false,
                ..SamplerConfig::default()
            },
        )
        .unwrap_err();
        assert!(error.contains("no initial point"), "{error}");
        assert!(error.contains("init="), "{error}");
    }

    #[test]
    fn supplied_non_finite_start_is_still_rejected() {
        let mut graph = Graph::new();
        let x = graph.add_param("x");
        let sigma = graph.add_param("sigma");
        let zero = graph.add_constant(0.0);
        graph.normal_logp(x, zero, sigma);
        let binding = DataBinding::from_graph(&graph).unwrap();
        let error = sample_bound_with_init(
            Arc::new(graph.structure_only()),
            binding,
            SamplerConfig {
                num_chains: 1,
                num_draws: 1,
                num_warmup: 1,
                show_progress: false,
                ..SamplerConfig::default()
            },
            Some(vec![vec![0.0, 0.0]]),
        )
        .unwrap_err();
        assert!(error.contains("initial log density is not finite"));
    }

    #[test]
    fn unsupplied_starts_differ_across_chains_and_avoid_bad_regions() {
        // `sigma` is an unconstrained raw parameter here, so half of the box
        // (-2, 2) is outside the support; the search must skip it.
        let mut graph = Graph::new();
        let x = graph.add_param("x");
        let sigma = graph.add_param("sigma");
        let zero = graph.add_constant(0.0);
        let one = graph.add_constant(1.0);
        graph.normal_logp(x, zero, sigma);
        graph.normal_logp(sigma, one, one);
        let binding = DataBinding::from_graph(&graph).unwrap();
        let starts: Vec<Vec<f64>> = (0..4)
            .map(|chain| random_graph_initial_position(&graph, &binding, 42, chain).unwrap())
            .collect();
        for (chain, start) in starts.iter().enumerate() {
            assert!(start.iter().all(|v| v.abs() < 2.0), "{start:?}");
            assert!(start[1] > 0.0, "chain {chain} started outside the support");
            for other in &starts[..chain] {
                assert_ne!(start, other);
            }
        }
        // Reproducible, and independent of the sampling stream.
        assert_eq!(
            starts[1],
            random_graph_initial_position(&graph, &binding, 42, 1).unwrap()
        );
    }

    #[test]
    fn adjacent_seeds_do_not_reproduce_each_others_chains() {
        let mut graph = Graph::new();
        crate::distributions::Normal::prior(&mut graph, "x", 0.0, 1.0);
        let config = |seed| SamplerConfig {
            num_chains: 2,
            num_draws: 50,
            num_warmup: 50,
            seed,
            show_progress: false,
            ..SamplerConfig::default()
        };
        let first = sample(graph.clone(), config(42)).unwrap();
        let second = sample(graph, config(43)).unwrap();
        for chain in &first.samples {
            for other in &second.samples {
                assert_ne!(chain, other);
            }
        }
    }

    #[test]
    fn sampling_rejects_invalid_target_accept() {
        let mut graph = Graph::new();
        let x = graph.add_param("x");
        let zero = graph.add_constant(0.0);
        let one = graph.add_constant(1.0);
        graph.normal_logp(x, zero, one);

        let error = sample(
            graph,
            SamplerConfig {
                target_accept: 1.0,
                num_chains: 1,
                num_draws: 1,
                num_warmup: 1,
                show_progress: false,
                ..SamplerConfig::default()
            },
        )
        .unwrap_err();
        assert!(error.contains("target_accept"));
    }
}
