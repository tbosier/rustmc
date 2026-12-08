//! NUTS and HMC on a block, through the crate's one implementation of each.

use super::block::{BlockTarget, ConditionalEvaluator};
use super::{Kernel, KernelTransition};
use crate::graph::Graph;
use crate::hmc::{HmcChain, HmcConfig};
use crate::mass_matrix::MetricKind;
use crate::nuts::{NutsChain, NutsConfig};
use rand_chacha::ChaCha8Rng;

/// A graph of one scalar parameter per block coordinate. The Hamiltonian
/// code reads only its dimension and parameter layout, which makes the
/// block's metric diagonal, as it is for every custom target.
fn block_graph(len: usize) -> Graph {
    let mut graph = Graph::new();
    for i in 0..len {
        graph.add_param(&format!("block[{i}]"));
    }
    graph
}

/// Everything a Hamiltonian block keeps between transitions of one chain.
struct Running<C> {
    graph: Graph,
    chain: C,
    gradient: Vec<f64>,
    values: Vec<f64>,
}

/// The No-U-Turn sampler on a block: the same tree building, multinomial
/// selection, divergence check and windowed warmup (step size by dual
/// averaging, a diagonal metric from doubling windows) as
/// [`crate::target::sample_target`], applied to the block's conditional
/// density.
///
/// Before each transition the block's density and gradient are evaluated
/// again at its current position, since other kernels may have moved the
/// coordinates it is conditioned on. That is one gradient evaluation per
/// transition beyond what a whole-vector fit needs.
///
/// The metric is diagonal whatever [`Nuts::metric`] asks for, as for every
/// custom target: the block's coordinates are scalars.
pub struct Nuts {
    config: NutsConfig,
    running: Option<Running<NutsChain>>,
}

impl Default for Nuts {
    /// The whole-vector sampler's defaults: step size found by search,
    /// target acceptance 0.80, maximum tree depth 10.
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for Nuts {
    /// The settings only: a clone starts with no chain state, which
    /// [`Kernel::initialize`] would reset anyway.
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            running: None,
        }
    }
}

impl Nuts {
    /// NUTS with the whole-vector sampler's defaults.
    pub fn new() -> Self {
        Self {
            config: NutsConfig::default(),
            running: None,
        }
    }

    /// Initial step size; 0 (the default) asks warmup to search for one.
    pub fn step_size(mut self, step_size: f64) -> Self {
        self.config.step_size = step_size;
        self
    }

    /// Average acceptance statistic step-size adaptation aims for, in (0, 1).
    pub fn target_accept(mut self, target_accept: f64) -> Self {
        self.config.target_accept = target_accept;
        self
    }

    /// Most doublings of a trajectory, 1 to 63.
    pub fn max_tree_depth(mut self, max_tree_depth: usize) -> Self {
        self.config.max_tree_depth = max_tree_depth;
        self
    }

    /// How warmup estimates the metric. Every block coordinate is a scalar,
    /// so `Dense` and `Auto` adapt a diagonal metric, as `Diagonal` does.
    pub fn metric(mut self, metric: MetricKind) -> Self {
        self.config.metric = metric;
        self
    }
}

impl Kernel for Nuts {
    fn name(&self) -> &str {
        "nuts"
    }

    fn max_tree_depth(&self) -> Option<usize> {
        Some(self.config.max_tree_depth)
    }

    fn initialize(
        &mut self,
        target: &mut BlockTarget<'_>,
        num_warmup: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<(), String> {
        self.config.validate()?;
        let config = NutsConfig {
            num_warmup,
            ..self.config.clone()
        };
        let graph = block_graph(target.len());
        let mut gradient = vec![0.0; target.len()];
        let values = target.values();
        let mut evaluator = ConditionalEvaluator::new(target, &mut gradient);
        let chain = NutsChain::start(&graph, &config, rng, values.clone(), &mut evaluator, None);
        if let Some(error) = evaluator.take_failure() {
            return Err(error);
        }
        self.running = Some(Running {
            graph,
            chain,
            gradient,
            values,
        });
        Ok(())
    }

    fn transition(
        &mut self,
        target: &mut BlockTarget<'_>,
        iteration: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<KernelTransition, String> {
        let running = self
            .running
            .as_mut()
            .ok_or("the NUTS kernel was not initialized")?;
        target.copy_values(&mut running.values);
        let mut evaluator = ConditionalEvaluator::new(target, &mut running.gradient);
        let log_density = running
            .chain
            .move_to(&running.graph, &mut evaluator, &running.values);
        if let Some(error) = evaluator.take_failure() {
            return Err(error);
        }
        if !log_density.is_finite() {
            return Err(outside_support("NUTS"));
        }
        let stats = running
            .chain
            .transition(&running.graph, &mut evaluator, rng, iteration);
        if let Some(error) = evaluator.take_failure() {
            return Err(error);
        }
        let stats = stats.ok_or("the NUTS transition stopped without an error")?;
        target.set_values(running.chain.position());
        Ok(KernelTransition::hamiltonian(stats))
    }
}

/// Hamiltonian Monte Carlo with a fixed number of leapfrog steps on a block,
/// through the crate's HMC implementation and its windowed warmup, applied
/// to the block's conditional density. As for [`Nuts`], the block is
/// evaluated again before each transition and its metric is diagonal.
pub struct Hmc {
    config: HmcConfig,
    running: Option<Running<HmcChain>>,
}

impl Default for Hmc {
    /// The whole-vector sampler's defaults: step size found by search,
    /// target acceptance 0.80, 15 leapfrog steps.
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for Hmc {
    /// The settings only: a clone starts with no chain state.
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            running: None,
        }
    }
}

impl Hmc {
    /// HMC with the whole-vector sampler's defaults.
    pub fn new() -> Self {
        Self {
            config: HmcConfig::default(),
            running: None,
        }
    }

    /// Initial step size; 0 (the default) asks warmup to search for one.
    pub fn step_size(mut self, step_size: f64) -> Self {
        self.config.step_size = step_size;
        self
    }

    /// Average acceptance probability step-size adaptation aims for, in (0, 1).
    pub fn target_accept(mut self, target_accept: f64) -> Self {
        self.config.target_accept = target_accept;
        self
    }

    /// Leapfrog steps per transition, at least 1.
    pub fn num_leapfrog_steps(mut self, num_leapfrog_steps: usize) -> Self {
        self.config.num_leapfrog_steps = num_leapfrog_steps;
        self
    }

    /// How warmup estimates the metric; diagonal in every case, as for
    /// [`Nuts::metric`].
    pub fn metric(mut self, metric: MetricKind) -> Self {
        self.config.metric = metric;
        self
    }
}

impl Kernel for Hmc {
    fn name(&self) -> &str {
        "hmc"
    }

    fn initialize(
        &mut self,
        target: &mut BlockTarget<'_>,
        num_warmup: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<(), String> {
        self.config.validate()?;
        let config = HmcConfig {
            num_warmup,
            ..self.config.clone()
        };
        let graph = block_graph(target.len());
        let mut gradient = vec![0.0; target.len()];
        let values = target.values();
        let mut evaluator = ConditionalEvaluator::new(target, &mut gradient);
        let chain = HmcChain::start(&graph, &config, rng, values.clone(), &mut evaluator);
        if let Some(error) = evaluator.take_failure() {
            return Err(error);
        }
        self.running = Some(Running {
            graph,
            chain,
            gradient,
            values,
        });
        Ok(())
    }

    fn transition(
        &mut self,
        target: &mut BlockTarget<'_>,
        iteration: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<KernelTransition, String> {
        let running = self
            .running
            .as_mut()
            .ok_or("the HMC kernel was not initialized")?;
        target.copy_values(&mut running.values);
        let mut evaluator = ConditionalEvaluator::new(target, &mut running.gradient);
        let log_density = running
            .chain
            .move_to(&running.graph, &mut evaluator, &running.values);
        if let Some(error) = evaluator.take_failure() {
            return Err(error);
        }
        if !log_density.is_finite() {
            return Err(outside_support("HMC"));
        }
        let stats = running
            .chain
            .transition(&running.graph, &mut evaluator, rng, iteration);
        if let Some(error) = evaluator.take_failure() {
            return Err(error);
        }
        let stats = stats.ok_or("the HMC transition stopped without an error")?;
        target.set_values(running.chain.position());
        Ok(KernelTransition::hamiltonian(stats))
    }
}

/// The error for a block whose current point has no finite density, which
/// only another kernel (most likely a Gibbs draw outside the support) can
/// have caused: every kernel here moves only to points with a finite one.
pub(super) fn outside_support(kernel: &str) -> String {
    format!(
        "the {kernel} kernel found the current state outside the target's support (a log \
         density that is not finite); another kernel moved it there, so check that every \
         Gibbs update draws values the target accepts"
    )
}
