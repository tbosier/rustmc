use crate::adaptation::WarmupAdapter;
use crate::data::DataBinding;
use crate::graph::Graph;
use crate::mass_matrix::{MassMatrix, MetricKind};
use crate::progress::ProgressState;
use crate::sampler::{
    run_raw_kernel, validate_leapfrog_steps, validate_step_size, validate_target_accept,
};
use crate::target::GradientEvaluator;
use rand::Rng;
use rand_chacha::ChaCha8Rng;

pub(crate) const MAX_DELTA_H: f64 = 1000.0;

pub(crate) fn acceptance_probability(energy_error: f64) -> f64 {
    if !energy_error.is_finite() {
        0.0
    } else {
        (-energy_error).min(0.0).exp()
    }
}

/// Per-transition sampler telemetry shared by HMC and NUTS.
///
/// `tree_depth` is only populated for NUTS. `num_leapfrog_steps` always
/// records the actual integrator work done by the transition.
#[derive(Debug, Clone)]
pub struct TransitionStats {
    pub is_warmup: bool,
    /// HMC: the Metropolis proposal was accepted. NUTS: the tree did not
    /// diverge; multinomial sampling may still retain the initial state.
    pub accepted: bool,
    pub accept_prob: f64,
    /// HMC proposal energy error, or NUTS selected-state energy error (which
    /// can be zero when the initial state is selected).
    pub energy_error: f64,
    /// The Hamiltonian of the state the transition ends in: the negative log
    /// density plus the kinetic energy of its momentum under the metric the
    /// transition ran with. HMC: the proposal's when it was accepted, else the
    /// starting state's with the momentum drawn for this transition. NUTS: the
    /// selected state's. This is the `energy` sample statistic of Stan, PyMC
    /// and ArviZ, from which E-BFMI is computed. NaN when it was not recorded
    /// (a fit loaded from a version 1 or 2 artifact).
    pub energy: f64,
    pub divergent: bool,
    pub step_size: f64,
    pub num_leapfrog_steps: usize,
    /// Number of attempted NUTS doubling expansions, including the expansion
    /// that terminates with a U-turn or divergence.
    pub tree_depth: Option<usize>,
    /// NUTS: why the trajectory stopped growing. `None` for HMC, which takes
    /// a fixed number of steps, and for a fit loaded from an artifact older
    /// than version 4.
    pub termination: Option<TreeTermination>,
}

/// Why a NUTS transition stopped extending its trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeTermination {
    /// The whole trajectory, or a subtree being added to it, turned back on
    /// itself.
    UTurn,
    /// A leapfrog step's energy error exceeded the divergence threshold or
    /// was not finite.
    Divergence,
    /// The tree used every doubling `max_tree_depth` allows without either.
    MaxTreeDepth,
}

impl TreeTermination {
    /// The name `to_arviz` and the artifact use: `"u_turn"`, `"divergence"`
    /// or `"max_tree_depth"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UTurn => "u_turn",
            Self::Divergence => "divergence",
            Self::MaxTreeDepth => "max_tree_depth",
        }
    }
}

#[derive(Debug, Clone)]
pub struct HmcConfig {
    pub step_size: f64,
    /// Desired average Metropolis acceptance probability during adaptation.
    pub target_accept: f64,
    pub num_leapfrog_steps: usize,
    pub num_draws: usize,
    pub num_warmup: usize,
    /// How warmup estimates the metric of vector parameters.
    pub metric: MetricKind,
}

impl Default for HmcConfig {
    fn default() -> Self {
        Self {
            step_size: 0.0, // 0 = auto-detect
            target_accept: 0.80,
            num_leapfrog_steps: 15,
            num_draws: 1000,
            num_warmup: 500,
            metric: MetricKind::Auto,
        }
    }
}

impl HmcConfig {
    /// Check the settings the kernel cannot run with: a non-finite or negative
    /// step size (0 asks warmup to find one), `target_accept` outside (0, 1),
    /// and no leapfrog steps. `num_warmup` may be 0, which samples
    /// with the given step size (or the one a search finds, for 0) and the
    /// unit metric.
    pub fn validate(&self) -> Result<(), String> {
        validate_step_size(self.step_size)?;
        validate_target_accept(self.target_accept)?;
        validate_leapfrog_steps(self.num_leapfrog_steps)
    }
}

#[derive(Debug, Clone)]
pub struct ChainResult {
    pub samples: Vec<Vec<f64>>,
    /// HMC: the fraction of draw transitions whose proposal was accepted.
    /// NUTS: the mean acceptance statistic over draw transitions.
    pub accept_rate: f64,
    pub step_size: f64,
    pub divergences: usize,
    pub transitions: Vec<TransitionStats>,
}

/// The per-transition bookkeeping HMC and NUTS share: retained draws,
/// telemetry, posterior-only counters and the progress bar.
///
/// Warmup transitions are kept in `transitions` for auditability but do not
/// count towards divergences, the acceptance rate or the draws.
pub(crate) struct ChainRecorder<'a> {
    samples: Vec<Vec<f64>>,
    transitions: Vec<TransitionStats>,
    divergences: usize,
    accept_sum: f64,
    draws: u64,
    progress: Option<&'a ProgressState>,
}

impl<'a> ChainRecorder<'a> {
    pub(crate) fn new(
        num_warmup: usize,
        num_draws: usize,
        progress: Option<&'a ProgressState>,
    ) -> Self {
        Self {
            samples: Vec::with_capacity(num_draws),
            transitions: Vec::with_capacity(num_warmup + num_draws),
            divergences: 0,
            accept_sum: 0.0,
            draws: 0,
            progress,
        }
    }

    /// Record a transition that left the chain at `q`. `accept` is this
    /// transition's contribution to [`ChainResult::accept_rate`], which is
    /// the mean of `accept` over draw transitions.
    pub(crate) fn record(&mut self, q: &[f64], stats: TransitionStats, accept: f64) {
        if !stats.is_warmup {
            self.draws += 1;
            if stats.divergent {
                self.divergences += 1;
            }
            self.accept_sum += accept;
            self.samples.push(q.to_vec());
        }
        if let Some(progress) = self.progress {
            progress.increment();
            if !stats.is_warmup && stats.divergent {
                progress.add_divergence();
            }
        }
        self.transitions.push(stats);
    }

    /// The chain's result, sampled at the final step size `step_size`.
    pub(crate) fn finish(self, step_size: f64) -> ChainResult {
        ChainResult {
            samples: self.samples,
            accept_rate: if self.draws > 0 {
                self.accept_sum / self.draws as f64
            } else {
                0.0
            },
            step_size,
            divergences: self.divergences,
            transitions: self.transitions,
        }
    }
}

/// Run a single HMC chain with block-structured mass matrix adaptation.
///
/// Warmup uses the windowed schedule shared with NUTS, Stan's from 500
/// warmup iterations: the step size adapts throughout warmup, and the metric
/// is re-estimated at the end of each doubling window between an initial and
/// a terminal buffer (see `adaptation::WarmupSchedule`).
///
/// A leapfrog step that lands where the log density is not finite, outside
/// the support, ends the trajectory there: the transition is divergent, its
/// proposal is rejected, and its `num_leapfrog_steps` counts the steps taken.
///
/// Integrator buffers are allocated once per chain. After warmup a
/// transition allocates only the retained draw; during warmup the end of each
/// metric-estimation window also allocates the new metric and accumulator.
/// # Errors
///
/// Returns an error when `config` fails [`HmcConfig::validate`], and the
/// rejection message from
/// [`crate::sampler::reject_discrete_latent_parameters`] if `graph` carries a
/// discrete latent. This entry point does not go through `sampler`, so the
/// check has to happen here or not at all — see [`run_chain_bound`]. Also
/// returns an error when the draws and transition records requested would
/// exceed the crate's allocation limits, when the graph's data do not bind, or
/// when `init` is not a finite vector with one entry per parameter. `None`
/// starts at the origin.
pub fn run_chain(
    graph: &Graph,
    config: &HmcConfig,
    rng: &mut ChaCha8Rng,
    init: Option<Vec<f64>>,
    progress: Option<&ProgressState>,
) -> Result<ChainResult, String> {
    config.validate()?;
    let length = (config.num_warmup, config.num_draws);
    run_raw_kernel(graph, None, length, init, |position, evaluator| {
        run_chain_with_evaluator(graph, config, rng, position, progress, evaluator)
    })
}

/// Run a chain against a validated dataset without embedding it in `Graph`.
///
/// # Errors
///
/// As [`run_chain`]. These kernels are `pub`, so a caller can reach them
/// without passing through any `sampler` entry point; refusing a model the
/// gradient-based samplers cannot evaluate needs an error channel here, which
/// is why both return a `Result` rather than a bare [`ChainResult`].
pub fn run_chain_bound(
    graph: &Graph,
    binding: DataBinding,
    config: &HmcConfig,
    rng: &mut ChaCha8Rng,
    init: Option<Vec<f64>>,
    progress: Option<&ProgressState>,
) -> Result<ChainResult, String> {
    config.validate()?;
    let length = (config.num_warmup, config.num_draws);
    run_raw_kernel(graph, Some(binding), length, init, |position, evaluator| {
        run_chain_with_evaluator(graph, config, rng, position, progress, evaluator)
    })
}

pub(crate) fn run_chain_with_evaluator(
    graph: &Graph,
    config: &HmcConfig,
    rng: &mut ChaCha8Rng,
    init: Vec<f64>,
    progress: Option<&ProgressState>,
    evaluator: &mut impl GradientEvaluator,
) -> ChainResult {
    // Every caller has validated the configuration it was built from.
    debug_assert_eq!(config.validate(), Ok(()));
    let total_iters = config.num_warmup + config.num_draws;
    let mut recorder = ChainRecorder::new(config.num_warmup, config.num_draws, progress);
    let mut chain = HmcChain::start(graph, config, rng, init, evaluator);
    for iter in 0..total_iters {
        let Some(stats) = chain.transition(graph, evaluator, rng, iter) else {
            break;
        };
        // HMC's acceptance rate is the fraction of accepted proposals.
        let accept = if stats.accepted { 1.0 } else { 0.0 };
        recorder.record(chain.position(), stats, accept);
    }
    recorder.finish(chain.step_size())
}

/// One HMC chain's state between transitions: its position with the density
/// and gradient there, its metric, step size and warmup adapter, and the
/// integrator's buffers.
///
/// [`run_chain_with_evaluator`] drives one of these for a whole chain; the
/// compound sampler in [`crate::kernels`] drives one per HMC block, a
/// transition at a time, against the block's conditional target.
pub(crate) struct HmcChain {
    mass: MassMatrix,
    adapter: WarmupAdapter,
    step_size: f64,
    num_warmup: usize,
    num_leapfrog_steps: usize,
    q: Vec<f64>,
    q_prop: Vec<f64>,
    p: Vec<f64>,
    p_prop: Vec<f64>,
    grad: Vec<f64>,
    velocity: Vec<f64>,
    scratch: Vec<f64>,
    logp_current: f64,
    grad_current: Vec<f64>,
}

impl HmcChain {
    /// A chain at `init` with the unit metric and the step size of its first
    /// transition, which a search may find. Evaluates the target at `init`.
    pub(crate) fn start(
        graph: &Graph,
        config: &HmcConfig,
        rng: &mut ChaCha8Rng,
        init: Vec<f64>,
        evaluator: &mut impl GradientEvaluator,
    ) -> Self {
        let dim = graph.param_count;
        let q = init;
        let mut scratch = vec![0.0; dim];

        let mass = MassMatrix::identity(graph);
        // The same windowed schedule, dual averaging and step-size search as NUTS.
        let (adapter, step_size) = WarmupAdapter::start(
            graph,
            config.num_warmup,
            config.target_accept,
            config.step_size,
            config.metric,
            evaluator,
            &q,
            &mass,
            rng,
            &mut scratch,
        );

        // The density and gradient at the current position are cached across
        // iterations: a rejected proposal leaves them unchanged and an accepted
        // one already evaluated them at its endpoint.
        evaluator.compute(graph, &q);
        let logp_current = evaluator.log_density();
        let grad_current = evaluator.gradient().to_vec();
        Self {
            mass,
            adapter,
            step_size,
            num_warmup: config.num_warmup,
            num_leapfrog_steps: config.num_leapfrog_steps,
            q,
            q_prop: vec![0.0; dim],
            p: vec![0.0; dim],
            p_prop: vec![0.0; dim],
            grad: vec![0.0; dim],
            velocity: vec![0.0; dim],
            scratch,
            logp_current,
            grad_current,
        }
    }

    /// The chain's current position.
    pub(crate) fn position(&self) -> &[f64] {
        &self.q
    }

    /// The step size the next transition takes; after warmup, the adapted
    /// one.
    pub(crate) fn step_size(&self) -> f64 {
        self.step_size
    }

    /// Move the chain to `q` and evaluate the target there, for a caller
    /// whose target has changed since the last transition. Returns the log
    /// density at `q` as the evaluator reports it.
    pub(crate) fn move_to(
        &mut self,
        graph: &Graph,
        evaluator: &mut impl GradientEvaluator,
        q: &[f64],
    ) -> f64 {
        self.q.copy_from_slice(q);
        evaluator.compute(graph, &self.q);
        self.logp_current = evaluator.log_density();
        self.grad_current.copy_from_slice(evaluator.gradient());
        self.logp_current
    }

    /// Run transition `iter` (warmup while `iter < num_warmup`), adapting
    /// after it during warmup. `None` when the evaluator has failed before
    /// or during the transition, warmup's step-size search included; the
    /// chain then must not continue.
    pub(crate) fn transition(
        &mut self,
        graph: &Graph,
        evaluator: &mut impl GradientEvaluator,
        rng: &mut ChaCha8Rng,
        iter: usize,
    ) -> Option<TransitionStats> {
        if evaluator.has_failed() {
            return None;
        }
        let dim = self.q.len();
        let is_warmup = iter < self.num_warmup;
        let step_size = self.step_size;
        let step_size_used = step_size;
        let Self {
            mass,
            q,
            q_prop,
            p,
            p_prop,
            grad,
            velocity,
            scratch,
            grad_current,
            ..
        } = self;

        mass.sample_momentum_into(rng, p, scratch);

        q_prop.copy_from_slice(q);
        p_prop.copy_from_slice(p);

        for i in 0..dim {
            p_prop[i] += 0.5 * step_size * grad_current[i];
        }

        // A step that lands outside the support (a non-finite log density)
        // ends the trajectory there, as a NUTS leaf there ends its tree: the
        // proposal is divergent and rejected, however the remaining steps
        // would have ended.
        let mut steps_taken = 0;
        let mut left_support = false;
        for step in 0..self.num_leapfrog_steps {
            mass.velocity_into(p_prop, velocity, scratch);
            for i in 0..dim {
                q_prop[i] += step_size * velocity[i];
            }

            evaluator.compute(graph, q_prop);
            if evaluator.has_failed() {
                return None;
            }
            steps_taken += 1;
            if !evaluator.log_density().is_finite() {
                left_support = true;
                break;
            }
            grad.copy_from_slice(evaluator.gradient());

            if step < self.num_leapfrog_steps - 1 {
                for i in 0..dim {
                    p_prop[i] += step_size * grad[i];
                }
            }
        }

        for i in 0..dim {
            p_prop[i] += 0.5 * step_size * grad[i];
        }

        for v in p_prop.iter_mut() {
            *v = -*v;
        }

        let logp_prop = evaluator.log_density();
        let ke_current = mass.kinetic_energy(p, scratch);
        let ke_prop = mass.kinetic_energy(p_prop, scratch);
        let h_current = -self.logp_current + ke_current;
        let h_prop = -logp_prop + ke_prop;
        let log_accept_ratio = h_current - h_prop;
        // Outside the support the density is -inf, so the energy error is
        // +inf. It is set rather than computed: the abandoned trajectory's
        // last momentum kick used a gradient from an earlier step, and the
        // evaluator's non-finite density need not be -inf, so the computed
        // value could be NaN.
        let energy_error = if left_support {
            f64::INFINITY
        } else {
            h_prop - h_current
        };
        let accept_prob = acceptance_probability(energy_error);

        let divergent = left_support || energy_error > MAX_DELTA_H || !energy_error.is_finite();
        let mut accepted_transition = false;
        if !divergent && rng.gen::<f64>().ln() < log_accept_ratio {
            q.copy_from_slice(q_prop);
            grad_current.copy_from_slice(grad);
            self.logp_current = logp_prop;
            accepted_transition = true;
        }

        if is_warmup {
            self.step_size = self.adapter.after_transition(
                iter,
                accept_prob,
                &self.q,
                graph,
                evaluator,
                &mut self.mass,
                rng,
                &mut self.scratch,
            );
        }
        // The adapter's step-size search can evaluate the target too.
        if evaluator.has_failed() {
            return None;
        }

        Some(TransitionStats {
            is_warmup,
            accepted: accepted_transition,
            accept_prob,
            energy_error,
            // Read off values the accept step already computed; no new
            // evaluation and no RNG draw.
            energy: if accepted_transition {
                h_prop
            } else {
                h_current
            },
            divergent,
            step_size: step_size_used,
            num_leapfrog_steps: steps_taken,
            tree_depth: None,
            termination: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;
    use rand::SeedableRng;

    fn simple_gaussian_graph() -> Graph {
        let mut graph = Graph::new();
        let x = graph.add_param("x");
        let zero = graph.add_constant(0.0);
        let one = graph.add_constant(1.0);
        graph.normal_logp(x, zero, one);
        graph
    }

    #[test]
    fn metric_reset_recenters_step_size_adaptation() {
        let graph = simple_gaussian_graph();
        let config = HmcConfig {
            step_size: 0.001,
            num_leapfrog_steps: 3,
            num_draws: 2,
            num_warmup: 100,
            ..HmcConfig::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let chain = run_chain(&graph, &config, &mut rng, Some(vec![0.0]), None)
            .expect("continuous test model must run");
        // Warmup 100 has a 15-iteration initial buffer, a 25-iteration
        // terminal buffer and windows [15, 40) and [40, 75) between them, so
        // the last metric update follows transition 74.
        let first_after_reset = &chain.transitions[75];
        let second_after_reset = &chain.transitions[76];
        assert!((first_after_reset.step_size - config.step_size).abs() > 1e-3);
        // The first update of the new adaptation phase is centered on the
        // initial step found with the new metric, not the pre-warmup step.
        let expected = 10.0
            * first_after_reset.step_size
            * (-(config.target_accept - first_after_reset.accept_prob) / (11.0 * 0.05)).exp();
        assert!((second_after_reset.step_size - expected).abs() < 1e-10);
    }

    #[test]
    fn hmc_chain_emits_transition_stats() {
        let graph = simple_gaussian_graph();
        let config = HmcConfig {
            step_size: 0.1,
            target_accept: 0.80,
            num_leapfrog_steps: 2,
            num_draws: 3,
            num_warmup: 2,
            metric: MetricKind::Auto,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(7);

        let chain = run_chain(&graph, &config, &mut rng, None, None)
            .expect("continuous test model must run");

        assert_eq!(chain.samples.len(), 3);
        assert_eq!(chain.transitions.len(), 5);
        assert_eq!(chain.transitions.iter().filter(|t| t.is_warmup).count(), 2);
        assert_eq!(chain.transitions.iter().filter(|t| !t.is_warmup).count(), 3);
        assert!(chain.transitions.iter().all(|t| t.step_size > 0.0));
        assert!(chain
            .transitions
            .iter()
            .all(|t| t.accept_prob.is_finite() && t.energy_error.is_finite()));
        let posterior_transitions: Vec<_> = chain
            .transitions
            .iter()
            .filter(|transition| !transition.is_warmup)
            .collect();
        assert_eq!(
            chain.divergences,
            posterior_transitions
                .iter()
                .filter(|transition| transition.divergent)
                .count()
        );
        let posterior_accept_rate = posterior_transitions
            .iter()
            .filter(|transition| transition.accepted)
            .count() as f64
            / posterior_transitions.len() as f64;
        assert_eq!(chain.accept_rate, posterior_accept_rate);
    }

    /// `energy` is the Hamiltonian of the state the transition leaves the
    /// chain in, so `energy + log density at the retained position` is that
    /// state's kinetic energy, which is finite and non-negative whether the
    /// proposal was accepted (the proposal's state) or rejected (the starting
    /// position with this transition's momentum).
    ///
    /// At stationarity on a standard normal with the unit metric, the
    /// Hamiltonian's expectation is `E[q^2 / 2] + E[p^2 / 2] - log p(0) =
    /// 1 - log p(0)`. Recording a rejected proposal's energy instead of the
    /// retained state's biases that mean upwards by the rejected energy
    /// errors: with this seed and step size (about a fifth of the proposals
    /// rejected) the correct mean is 0.006 from the expectation and the wrong
    /// one 0.25, so the bound of 0.05 separates them.
    #[test]
    fn hmc_energy_is_the_hamiltonian_of_the_retained_state() {
        let graph = simple_gaussian_graph();
        let config = HmcConfig {
            step_size: 1.6,
            num_leapfrog_steps: 3,
            num_draws: 20_000,
            num_warmup: 0,
            ..HmcConfig::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let chain = run_chain(&graph, &config, &mut rng, Some(vec![0.3]), None)
            .expect("continuous test model must run");
        let mut evaluator = crate::autodiff::Evaluator::try_new(&graph).unwrap();
        let (mut accepted, mut rejected) = (0, 0);
        for (transition, draw) in chain.transitions.iter().zip(&chain.samples) {
            evaluator.compute(&graph, draw);
            let kinetic = transition.energy + evaluator.total_logp;
            assert!(kinetic.is_finite() && kinetic >= -1e-12, "{kinetic}");
            if transition.accepted {
                accepted += 1;
            } else {
                rejected += 1;
            }
        }
        // Both branches of the energy bookkeeping are exercised.
        assert!(accepted > 0 && rejected > 0, "{accepted} / {rejected}");
        evaluator.compute(&graph, &[0.0]);
        let expected = 1.0 - evaluator.total_logp;
        let mean = chain.transitions.iter().map(|t| t.energy).sum::<f64>()
            / chain.transitions.len() as f64;
        assert!((mean - expected).abs() < 0.05, "{mean} vs {expected}");
    }

    #[test]
    fn hmc_flags_large_finite_energy_errors_as_divergent() {
        let graph = simple_gaussian_graph();
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let unstable = run_chain(
            &graph,
            &HmcConfig {
                step_size: 10.0,
                target_accept: 0.80,
                num_leapfrog_steps: 2,
                num_draws: 1,
                num_warmup: 0,
                metric: MetricKind::Auto,
            },
            &mut rng,
            None,
            None,
        )
        .expect("continuous test model must run");
        assert!(unstable.transitions[0].energy_error.is_finite());
        assert!(unstable.transitions[0].energy_error > MAX_DELTA_H);
        assert!(unstable.transitions[0].divergent);
        assert_eq!(unstable.transitions[0].accept_prob, 0.0);

        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let stable = run_chain(
            &graph,
            &HmcConfig {
                step_size: 0.1,
                target_accept: 0.80,
                num_leapfrog_steps: 2,
                num_draws: 1,
                num_warmup: 0,
                metric: MetricKind::Auto,
            },
            &mut rng,
            None,
            None,
        )
        .expect("continuous test model must run");
        assert!(!stable.transitions[0].divergent);
    }

    #[test]
    fn raw_kernel_refuses_settings_it_cannot_run_with() {
        let graph = simple_gaussian_graph();
        let base = HmcConfig {
            num_draws: 2,
            num_warmup: 0,
            step_size: 0.1,
            ..HmcConfig::default()
        };
        assert!(base.validate().is_ok());
        for (config, field) in [
            (
                HmcConfig {
                    num_leapfrog_steps: 0,
                    ..base.clone()
                },
                "num_leapfrog_steps",
            ),
            (
                HmcConfig {
                    step_size: -0.1,
                    ..base.clone()
                },
                "step_size",
            ),
            (
                HmcConfig {
                    target_accept: 1.0,
                    ..base.clone()
                },
                "target_accept",
            ),
            (
                HmcConfig {
                    num_draws: usize::MAX,
                    ..base.clone()
                },
                "safety limit",
            ),
        ] {
            let mut rng = ChaCha8Rng::seed_from_u64(1);
            let error = run_chain(&graph, &config, &mut rng, None, None).unwrap_err();
            assert!(error.contains(field), "{error}");
            let binding = DataBinding::from_graph(&graph).unwrap();
            let error =
                run_chain_bound(&graph, binding, &config, &mut rng, None, None).unwrap_err();
            assert!(error.contains(field), "{error}");
        }
    }

    #[test]
    fn hmc_non_finite_energy_errors_have_zero_acceptance_probability() {
        assert_eq!(acceptance_probability(f64::INFINITY), 0.0);
        assert_eq!(acceptance_probability(f64::NEG_INFINITY), 0.0);
        assert_eq!(acceptance_probability(f64::NAN), 0.0);

        assert_eq!(acceptance_probability(0.0), 1.0);
        assert_eq!(acceptance_probability(-1.0), 1.0);
        assert!((acceptance_probability(1.0) - (-1.0_f64).exp()).abs() < 1e-15);
    }
}
