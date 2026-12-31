//! The compound sampler: kernels on disjoint blocks, swept in turn.

use super::block::BlockTarget;
use super::{Kernel, KernelTransition};
use crate::diagnostics::{
    self, DiagnosticsReport, FitWarning, SamplerTelemetry, TransitionDiagnosticsReport,
    WarningCode, WarningStatus,
};
use crate::forecast_common::MAX_MATERIALIZED_VALUES;
use crate::hmc::TransitionStats;
use crate::sampler::{
    chain_rng, check_request_size, check_retained_draws, random_initial_position,
    validate_initial_values, with_thread_pool, SampleResult,
};
use crate::target::LogDensity;
use rand::seq::SliceRandom;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::Arc;

/// In which order a sweep runs the kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SweepOrder {
    /// The order the blocks were added, every sweep.
    #[default]
    Fixed,
    /// A fresh uniformly random order every sweep, drawn from the chain's
    /// random number generator. Each kernel still runs once per sweep.
    RandomPermutation,
}

/// Chains, warmup, draws, seed and threads for a compound fit.
#[derive(Debug, Clone)]
pub struct CompoundConfig {
    pub num_chains: usize,
    /// Sweeps in which every kernel may adapt. 0 samples from the start with
    /// each kernel's initial settings. A Hamiltonian kernel without an
    /// explicit step size still searches for one from the starting point,
    /// as the whole-vector samplers do, so with no warmup give it a step
    /// size if the first draws must come from a fixed transition.
    pub num_warmup: usize,
    /// Retained sweeps per chain; each retains the state after the sweep.
    pub num_draws: usize,
    pub seed: u64,
    /// Worker threads for the chains; 0 uses the ambient Rayon pool. Draws
    /// do not depend on it.
    pub num_threads: usize,
    pub sweep_order: SweepOrder,
}

impl Default for CompoundConfig {
    /// The whole-vector sampler's defaults: 4 chains, 500 warmup sweeps,
    /// 1000 draws, seed 42, a fixed sweep order.
    fn default() -> Self {
        Self {
            num_chains: 4,
            num_warmup: 500,
            num_draws: 1000,
            seed: 42,
            num_threads: 0,
            sweep_order: SweepOrder::Fixed,
        }
    }
}

type KernelFactory = Arc<dyn Fn() -> Box<dyn Kernel> + Send + Sync>;

struct BlockSpec {
    indices: Vec<usize>,
    make: KernelFactory,
}

/// Builds and runs a compound fit of a [`LogDensity`]: each kernel owns a
/// block of the unconstrained vector, the blocks are disjoint and cover
/// every coordinate, and one sweep runs every kernel once.
///
/// See the [module documentation](super) for an example.
pub struct CompoundSampler<'a> {
    target: &'a dyn LogDensity,
    blocks: Vec<BlockSpec>,
}

impl<'a> CompoundSampler<'a> {
    /// A sampler for `target` with no blocks yet.
    pub fn new(target: &'a dyn LogDensity) -> Self {
        Self {
            target,
            blocks: Vec::new(),
        }
    }

    /// Give the coordinates `indices` of the unconstrained vector to
    /// `kernel`. The kernel reads and writes the block's values in the
    /// order given here. Each chain runs its own clone of `kernel`.
    pub fn block<K>(mut self, indices: impl IntoIterator<Item = usize>, kernel: K) -> Self
    where
        K: Kernel + Clone + Sync + 'static,
    {
        self.blocks.push(BlockSpec {
            indices: indices.into_iter().collect(),
            make: Arc::new(move || Box::new(kernel.clone())),
        });
        self
    }

    /// Run the fit. `initial` holds one unconstrained start per chain; with
    /// `None` each chain starts at a random point as
    /// [`crate::target::sample_target`] chooses one, uniformly on (-2, 2)
    /// per coordinate, retried until the density and gradient are finite.
    ///
    /// Chain `c` draws its random numbers from streams keyed by `seed` and
    /// `c`, the streams a whole-vector fit with the same seed uses (one for
    /// a random start, one for the transitions), so draws are identical for
    /// any `num_threads` as long as every kernel takes its randomness from
    /// the generator it is passed. The seed is not keyed to the target's data, so
    /// give separate fits different seeds. A compound fit with one
    /// [`super::Nuts`] block over every coordinate, in order, reproduces
    /// `sample_target`'s NUTS draws exactly.
    ///
    /// # Errors
    ///
    /// When the blocks are empty, repeat or miss a coordinate, or name one
    /// beyond the target's dimension; when the target's parameter names are
    /// not unique and nonempty; when the configuration or `initial` is
    /// invalid; and when any kernel or the target returns an error, which
    /// ends the fit with the chain and kernel named.
    pub fn sample(
        &self,
        config: &CompoundConfig,
        initial: Option<Vec<Vec<f64>>>,
    ) -> Result<CompoundResult, String> {
        let dimension = self.target.dimension();
        let names = self.target.parameter_names();
        if dimension == 0
            || names.len() != dimension
            || names.iter().any(String::is_empty)
            || names.iter().collect::<HashSet<_>>().len() != dimension
        {
            return Err(
                "the target needs a positive dimension and unique nonempty parameter names".into(),
            );
        }
        self.check_blocks(dimension)?;
        if config.num_chains == 0 {
            return Err("chains must be >= 1".into());
        }
        if config.num_draws == 0 {
            return Err("draws must be >= 1".into());
        }
        check_request_size(
            "the compound sampler's transition records",
            &[
                config.num_chains,
                config.num_warmup.saturating_add(config.num_draws),
                self.blocks.len(),
            ],
            MAX_MATERIALIZED_VALUES,
            "reduce chains, warmup or draws, or the number of blocks",
        )?;
        check_retained_draws(config.num_chains, config.num_draws, dimension)?;
        let initial = validate_initial_values(initial, config.num_chains, dimension)?;

        let chains = with_thread_pool(config.num_threads, || {
            (0..config.num_chains)
                .into_par_iter()
                .map(|chain| {
                    self.run_chain(config, chain, initial.as_ref().map(|i| i[chain].clone()))
                        .map_err(|error| format!("chain {chain}: {error}"))
                })
                .collect::<Result<Vec<_>, String>>()
        })??;

        let mut kernels: Vec<KernelReport> = self
            .blocks
            .iter()
            .map(|spec| {
                let prototype = (spec.make)();
                KernelReport {
                    name: prototype.name().to_string(),
                    block: spec.indices.clone(),
                    param_names: spec.indices.iter().map(|&i| names[i].clone()).collect(),
                    max_tree_depth: prototype.max_tree_depth(),
                    target_dimension: dimension,
                    transitions: Vec::with_capacity(config.num_chains),
                }
            })
            .collect();
        let mut samples = Vec::with_capacity(config.num_chains);
        for chain in chains {
            samples.push(chain.samples);
            for (report, transitions) in kernels.iter_mut().zip(chain.transitions) {
                report.transitions.push(transitions);
            }
        }
        Ok(CompoundResult {
            samples,
            param_names: names,
            kernels,
        })
    }

    fn check_blocks(&self, dimension: usize) -> Result<(), String> {
        if self.blocks.is_empty() {
            return Err("the compound sampler needs at least one block".into());
        }
        let mut owner: Vec<Option<usize>> = vec![None; dimension];
        for (b, spec) in self.blocks.iter().enumerate() {
            if spec.indices.is_empty() {
                return Err(format!("block {b} is empty"));
            }
            for &i in &spec.indices {
                let Some(slot) = owner.get_mut(i) else {
                    return Err(format!(
                        "block {b} names coordinate {i}, but the target has {dimension}"
                    ));
                };
                if let Some(other) = slot {
                    return Err(format!(
                        "coordinate {i} is in block {other} and block {b}; blocks must be disjoint"
                    ));
                }
                *slot = Some(b);
            }
        }
        let missing: Vec<usize> = (0..dimension).filter(|&i| owner[i].is_none()).collect();
        if !missing.is_empty() {
            return Err(format!(
                "coordinates {missing:?} are in no block; every coordinate needs a kernel"
            ));
        }
        Ok(())
    }

    fn run_chain(
        &self,
        config: &CompoundConfig,
        chain: usize,
        initial: Option<Vec<f64>>,
    ) -> Result<ChainOutput, String> {
        let dimension = self.target.dimension();
        let mut position = vec![0.0; dimension];
        let mut gradient = vec![0.0; dimension];
        let mut usable = |q: &[f64]| -> Result<bool, String> {
            gradient.fill(f64::NAN);
            let value = self.target.log_density_gradient(q, &mut gradient)?;
            Ok(value.is_finite() && gradient.iter().all(|g| g.is_finite()))
        };
        let mut state = match initial {
            Some(q) => {
                if !usable(&q)? {
                    return Err(
                        "the initial point has a non-finite log density or gradient \
                                (init must lie inside the target's support)"
                            .into(),
                    );
                }
                q
            }
            None => random_initial_position(config.seed, chain, dimension, &mut usable)?,
        };
        let mut rng = chain_rng(config.seed, chain);
        let mut kernels: Vec<Box<dyn Kernel>> = self.blocks.iter().map(|b| (b.make)()).collect();
        for (b, (kernel, spec)) in kernels.iter_mut().zip(&self.blocks).enumerate() {
            let mut view = BlockTarget::new(
                self.target,
                &mut state,
                &spec.indices,
                &mut position,
                &mut gradient,
            );
            kernel
                .initialize(&mut view, config.num_warmup, &mut rng)
                .map_err(|error| format!("block {b} ({}): {error}", kernel.name()))?;
        }

        let total = config.num_warmup + config.num_draws;
        let mut order: Vec<usize> = (0..kernels.len()).collect();
        let mut transitions: Vec<Vec<KernelTransition>> =
            kernels.iter().map(|_| Vec::with_capacity(total)).collect();
        let mut samples = Vec::with_capacity(config.num_draws);
        for iteration in 0..total {
            if config.sweep_order == SweepOrder::RandomPermutation {
                order.shuffle(&mut rng);
            }
            let is_warmup = iteration < config.num_warmup;
            for &b in &order {
                let spec = &self.blocks[b];
                let kernel = &mut kernels[b];
                let mut view = BlockTarget::new(
                    self.target,
                    &mut state,
                    &spec.indices,
                    &mut position,
                    &mut gradient,
                );
                let mut stats =
                    kernel
                        .transition(&mut view, iteration, &mut rng)
                        .map_err(|error| {
                            format!("block {b} ({}), sweep {iteration}: {error}", kernel.name())
                        })?;
                stats.is_warmup = is_warmup;
                stats.num_evaluations = view.num_evaluations();
                if let Some(hamiltonian) = stats.hamiltonian.as_mut() {
                    hamiltonian.is_warmup = is_warmup;
                }
                transitions[b].push(stats);
            }
            if !is_warmup {
                samples.push(state.clone());
            }
        }
        Ok(ChainOutput {
            samples,
            transitions,
        })
    }
}

struct ChainOutput {
    samples: Vec<Vec<f64>>,
    transitions: Vec<Vec<KernelTransition>>,
}

/// One kernel's block and its record of every transition, per chain.
#[derive(Debug, Clone)]
pub struct KernelReport {
    /// The kernel's [`Kernel::name`].
    pub name: String,
    /// The coordinates it updated, in its order.
    pub block: Vec<usize>,
    /// The target's names for those coordinates.
    pub param_names: Vec<String>,
    /// For NUTS, the maximum tree depth, which saturation is counted
    /// against.
    pub max_tree_depth: Option<usize>,
    /// The target's dimension. A block smaller than this shares the target
    /// with other kernels.
    pub target_dimension: usize,
    /// `transitions[chain][sweep]`, warmup sweeps included.
    pub transitions: Vec<Vec<KernelTransition>>,
}

impl KernelReport {
    /// Per chain, the mean acceptance statistic over draw transitions: the
    /// mean Metropolis acceptance probability for random-walk and HMC
    /// kernels, NUTS's mean tree acceptance statistic, and 1 for kernels
    /// that never reject (Gibbs, slice, elliptical slice). For HMC this is
    /// the mean probability, where the whole-vector HMC sampler reports the
    /// fraction of proposals accepted; both estimate the same rate, but they
    /// differ on the same transitions.
    pub fn accept_rates(&self) -> Vec<f64> {
        self.transitions
            .iter()
            .map(|chain| {
                let draws: Vec<&KernelTransition> = chain.iter().filter(|t| !t.is_warmup).collect();
                if draws.is_empty() {
                    0.0
                } else {
                    draws.iter().map(|t| t.accept_prob).sum::<f64>() / draws.len() as f64
                }
            })
            .collect()
    }

    /// Per chain, the divergent draw transitions; always 0 for kernels
    /// without a Hamiltonian trajectory.
    pub fn divergences(&self) -> Vec<usize> {
        self.transitions
            .iter()
            .map(|chain| chain.iter().filter(|t| !t.is_warmup && t.divergent).count())
            .collect()
    }

    /// Divergent draw transitions over all chains.
    pub fn total_divergences(&self) -> usize {
        self.divergences().iter().sum()
    }

    /// Per chain, the step size (or proposal scale, or mean slice width) of
    /// the last transition; NaN for kernels without one.
    pub fn final_step_sizes(&self) -> Vec<f64> {
        self.transitions
            .iter()
            .map(|chain| chain.last().map_or(f64::NAN, |t| t.step_size))
            .collect()
    }

    /// The NUTS or HMC records, `[chain][sweep]`, of a Hamiltonian kernel;
    /// `None` for any other.
    pub fn hamiltonian_transitions(&self) -> Option<Vec<Vec<TransitionStats>>> {
        self.transitions
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|t| t.hamiltonian.clone())
                    .collect::<Option<Vec<_>>>()
            })
            .collect()
    }

    /// Whether other kernels update part of the target.
    pub fn shares_target(&self) -> bool {
        self.block.len() < self.target_dimension
    }

    /// The whole-vector samplers' transition telemetry (divergences, energy,
    /// E-BFMI, tree depth and its saturation) for this block, when it is a
    /// NUTS or HMC block.
    ///
    /// E-BFMI is NaN for a block that [shares the target](Self::shares_target).
    /// The recorded energy is the negative log density of the whole state
    /// plus the kinetic energy, and the other kernels change the whole state
    /// between this block's transitions, so the differences E-BFMI is built
    /// from would mix their moves into this block's.
    pub fn transition_diagnostics(&self) -> Option<TransitionDiagnosticsReport> {
        self.hamiltonian_transitions().map(|transitions| {
            let mut report = diagnostics::compute_transition_diagnostics_with_max_tree_depth(
                &transitions,
                self.max_tree_depth,
            );
            if self.shares_target() {
                for chain in &mut report.chains {
                    chain.e_bfmi = f64::NAN;
                }
            }
            report
        })
    }
}

/// The draws and per-kernel telemetry of a compound fit.
#[derive(Debug, Clone)]
pub struct CompoundResult {
    /// Unconstrained draws, `samples[chain][draw][coordinate]`, as
    /// [`SampleResult::samples`] holds them for a custom target.
    pub samples: Vec<Vec<Vec<f64>>>,
    /// The target's parameter names.
    pub param_names: Vec<String>,
    /// One report per block, in the order the blocks were added.
    pub kernels: Vec<KernelReport>,
}

impl CompoundResult {
    /// Per chain, the mean over kernels of each kernel's acceptance rate;
    /// read [`KernelReport::accept_rates`] for the rate of each.
    pub fn accept_rates(&self) -> Vec<f64> {
        let rates: Vec<Vec<f64>> = self.kernels.iter().map(|k| k.accept_rates()).collect();
        (0..self.samples.len())
            .map(|chain| rates.iter().map(|r| r[chain]).sum::<f64>() / rates.len() as f64)
            .collect()
    }

    /// Per chain, the divergent draw transitions of every kernel.
    pub fn divergences(&self) -> Vec<usize> {
        let per_kernel: Vec<Vec<usize>> = self.kernels.iter().map(|k| k.divergences()).collect();
        (0..self.samples.len())
            .map(|chain| per_kernel.iter().map(|d| d[chain]).sum())
            .collect()
    }

    /// Divergent draw transitions over all chains and kernels.
    pub fn total_divergences(&self) -> usize {
        self.divergences().iter().sum()
    }

    /// Per chain, the draw sweeps in which any kernel diverged: a count of
    /// draws, where [`Self::divergences`] counts a sweep once per kernel.
    fn divergent_sweeps(&self) -> Vec<usize> {
        (0..self.samples.len())
            .map(|chain| {
                let sweeps = self
                    .kernels
                    .first()
                    .map_or(0, |k| k.transitions[chain].len());
                let diverged = |k: &KernelReport, sweep: usize| {
                    let t = &k.transitions[chain][sweep];
                    !t.is_warmup && t.divergent
                };
                (0..sweeps)
                    .filter(|&sweep| self.kernels.iter().any(|k| diverged(k, sweep)))
                    .count()
            })
            .collect()
    }

    /// R-hat, bulk and tail ESS, MCSE and the summary statistics of every
    /// coordinate, from [`diagnostics::compute_diagnostics`], with
    /// [`Self::accept_rates`] and the number of draw sweeps in which any
    /// kernel diverged.
    pub fn diagnostics(&self) -> DiagnosticsReport {
        diagnostics::compute_diagnostics(
            &self.samples,
            &self.param_names,
            &self.accept_rates(),
            self.divergent_sweeps().iter().sum(),
        )
    }

    /// Every failed or unavailable check, as [`SampleResult::warnings`]
    /// reports them: R-hat and ESS per coordinate, then the divergence,
    /// E-BFMI and tree-depth checks of each NUTS or HMC block, with the
    /// block named in the message. E-BFMI is unavailable for a block that
    /// shares the target ([`KernelReport::transition_diagnostics`] says
    /// why). A fit without a Hamiltonian block reports those checks as
    /// unavailable.
    pub fn warnings(&self) -> Vec<FitWarning> {
        let report = self.diagnostics();
        let hamiltonian: Vec<(usize, &KernelReport, TransitionDiagnosticsReport)> = self
            .kernels
            .iter()
            .enumerate()
            .filter_map(|(b, kernel)| kernel.transition_diagnostics().map(|t| (b, kernel, t)))
            .collect();
        if hamiltonian.is_empty() {
            return diagnostics::fit_warnings(
                &report,
                SamplerTelemetry::NonHamiltonian {
                    sampler: "compound",
                    constant: &[],
                },
            );
        }
        let mut warnings = Vec::new();
        for parameter in &report.params {
            diagnostics::warnings::parameter_warnings(
                report.num_chains,
                report.num_draws,
                parameter,
                false,
                Some(false),
                &mut warnings,
            );
        }
        warnings.extend(diagnostics::warnings::single_chain_warning(
            report.num_chains,
        ));
        for (b, kernel, transitions) in hamiltonian {
            let mut block = Vec::new();
            diagnostics::warnings::hamiltonian_warnings(&transitions, &mut block);
            if kernel.shares_target() {
                block.retain(|w| {
                    !(w.code == WarningCode::EBfmi && w.status == WarningStatus::Unavailable)
                });
                block.push(FitWarning {
                    code: WarningCode::EBfmi,
                    status: WarningStatus::Unavailable,
                    parameter: None,
                    chain: None,
                    value: f64::NAN,
                    threshold: diagnostics::E_BFMI_THRESHOLD,
                    message: "E-BFMI is not checked: the block shares the target with other \
                              kernels, which change the energy between its transitions"
                        .to_string(),
                });
            }
            for warning in &mut block {
                warning.message = format!("block {b} ({}): {}", kernel.name, warning.message);
            }
            warnings.extend(block);
        }
        warnings
    }

    /// Posterior mean per coordinate, as [`SampleResult::mean`] computes it.
    pub fn mean(&self) -> Vec<f64> {
        self.moments(|(mean, _)| mean)
    }

    /// Posterior standard deviation per coordinate, as
    /// [`SampleResult::std`] computes it.
    pub fn std(&self) -> Vec<f64> {
        self.moments(|(_, sd)| sd)
    }

    fn moments(&self, pick: impl Fn((f64, f64)) -> f64) -> Vec<f64> {
        let n = self.param_names.len();
        let draws = self.samples.first().map_or(0, Vec::len);
        let rectangular = draws > 0
            && self
                .samples
                .iter()
                .all(|chain| chain.len() == draws && chain.iter().all(|d| d.len() == n));
        if !rectangular {
            return vec![f64::NAN; n];
        }
        (0..n)
            .map(|i| {
                pick(diagnostics::scaled_moments(|| {
                    self.samples
                        .iter()
                        .flat_map(move |chain| chain.iter().map(move |draw| draw[i]))
                }))
            })
            .collect()
    }

    /// The draws as a [`SampleResult`], for code that consumes one.
    ///
    /// `samples`, `param_names` and `accept_rates` ([`Self::accept_rates`])
    /// carry over, and `divergences` holds, per chain, the draw sweeps in
    /// which any kernel diverged, so its `diagnostics`, `mean` and `std`
    /// equal this result's.
    ///
    /// A `SampleResult` describes one kernel, so its `transitions` are a
    /// summary when there is more than one block:
    ///
    /// - A fit that is one NUTS or HMC block over every coordinate carries
    ///   that block's records unchanged, with its maximum tree depth.
    /// - A fit with any NUTS or HMC block gets one record per sweep:
    ///   divergent when any Hamiltonian block diverged in that sweep,
    ///   accepted when every kernel accepted, the mean acceptance statistic
    ///   over kernels, and the Hamiltonian blocks' leapfrog steps summed.
    ///   Energy, energy error and step size are NaN, because no single
    ///   Hamiltonian describes the sweep, so E-BFMI is unavailable. The tree
    ///   depth and the reason the tree stopped carry over, with the maximum
    ///   tree depth, only when exactly one block is NUTS.
    /// - A fit without a NUTS or HMC block has no transitions.
    ///
    /// Its `warnings` therefore report divergences, but say less than
    /// [`Self::warnings`], which names the block of each check. `step_sizes`
    /// is NaN; read the per-kernel telemetry from [`Self::kernels`].
    pub fn to_sample_result(&self) -> SampleResult {
        let chains = self.samples.len();
        let (transitions, max_tree_depth) = self.summary_transitions();
        SampleResult {
            samples: self.samples.clone(),
            unconstrained_samples: None,
            accept_rates: self.accept_rates(),
            step_sizes: vec![f64::NAN; chains],
            divergences: self.divergent_sweeps(),
            transitions,
            param_names: self.param_names.clone(),
            max_tree_depth,
        }
    }

    /// The per-chain transition records [`Self::to_sample_result`] gives a
    /// `SampleResult`, with the maximum tree depth they are counted against.
    fn summary_transitions(&self) -> (Vec<Vec<TransitionStats>>, Option<usize>) {
        let chains = self.samples.len();
        let hamiltonian: Vec<&KernelReport> = self
            .kernels
            .iter()
            .filter(|k| {
                k.transitions
                    .iter()
                    .flatten()
                    .all(|t| t.hamiltonian.is_some())
            })
            .filter(|k| k.transitions.iter().any(|chain| !chain.is_empty()))
            .collect();
        if hamiltonian.is_empty() {
            return (vec![Vec::new(); chains], None);
        }
        if let [only] = self.kernels.as_slice() {
            if let Some(records) = only.hamiltonian_transitions() {
                return (records, only.max_tree_depth);
            }
        }
        let nuts: Vec<&KernelReport> = hamiltonian
            .iter()
            .copied()
            .filter(|k| k.max_tree_depth.is_some())
            .collect();
        let single_nuts = match nuts.as_slice() {
            [only] => Some(*only),
            _ => None,
        };
        let records = (0..chains)
            .map(|chain| {
                let sweeps = self.kernels[0].transitions[chain].len();
                (0..sweeps)
                    .map(|sweep| {
                        let all: Vec<&KernelTransition> = self
                            .kernels
                            .iter()
                            .map(|k| &k.transitions[chain][sweep])
                            .collect();
                        let records: Vec<&TransitionStats> = hamiltonian
                            .iter()
                            .filter_map(|k| k.transitions[chain][sweep].hamiltonian.as_ref())
                            .collect();
                        let tree = single_nuts
                            .and_then(|k| k.transitions[chain][sweep].hamiltonian.as_ref());
                        TransitionStats {
                            is_warmup: all[0].is_warmup,
                            accepted: all.iter().all(|t| t.accepted),
                            accept_prob: all.iter().map(|t| t.accept_prob).sum::<f64>()
                                / all.len() as f64,
                            energy_error: f64::NAN,
                            energy: f64::NAN,
                            divergent: records.iter().any(|t| t.divergent),
                            step_size: f64::NAN,
                            num_leapfrog_steps: records.iter().map(|t| t.num_leapfrog_steps).sum(),
                            tree_depth: tree.and_then(|t| t.tree_depth),
                            termination: tree.and_then(|t| t.termination),
                        }
                    })
                    .collect()
            })
            .collect();
        (records, single_nuts.and_then(|k| k.max_tree_depth))
    }
}
