//! Compound samplers: a different kernel for each block of parameters, in
//! one chain.
//!
//! Split the unconstrained vector of a [`LogDensity`] into disjoint blocks
//! that cover every coordinate, give each block a [`Kernel`], and
//! [`CompoundSampler`] runs them in turn: one sweep updates every block once,
//! each from its full conditional given the current values of the others,
//! and the state after a sweep is one draw. Since each kernel leaves its
//! block's conditional distribution invariant, the sweep leaves the joint
//! posterior invariant, so NUTS on some parameters and exact conjugate draws
//! on others still sample the posterior of the model you wrote.
//!
//! The kernels provided:
//!
//! - [`Nuts`] and [`Hmc`]: the crate's own NUTS and HMC, with their windowed
//!   warmup, run on the block's conditional density. There is one
//!   implementation of each; a whole-vector fit and a block run the same
//!   code.
//! - [`Slice`]: univariate slice sampling, coordinate by coordinate, with no
//!   gradient.
//! - [`RandomWalk`]: random-walk Metropolis with an adapted scale.
//! - [`EllipticalSlice`]: elliptical slice sampling for a block whose prior
//!   is Gaussian given the other coordinates.
//! - [`Gibbs`]: an exact conditional draw you write as a closure. Its
//!   correctness is yours to establish; read its documentation.
//!
//! Your own type can own a block too, if it implements [`Kernel`] and is
//! `Clone + Sync + 'static`: the sampler clones it once per chain.
//!
//! # Example
//!
//! A normal model with unknown mean `mu` and variance `sigma^2`, stored as
//! `(mu, log sigma^2)`. NUTS updates the mean; the variance's conditional is
//! inverse gamma, so a Gibbs kernel draws it exactly and stores its log.
//!
//! ```
//! use rand_distr::{Distribution, Gamma};
//! use rustmc_core::kernels::{CompoundConfig, CompoundSampler, Gibbs, Nuts};
//! use rustmc_core::target::LogDensity;
//!
//! // mu ~ Normal(0, 10^2), sigma^2 ~ InvGamma(2, 2), y_i ~ Normal(mu, sigma^2).
//! struct NormalModel {
//!     y: Vec<f64>,
//! }
//!
//! impl LogDensity for NormalModel {
//!     fn dimension(&self) -> usize {
//!         2
//!     }
//!     fn parameter_names(&self) -> Vec<String> {
//!         vec!["mu".into(), "log_sigma2".into()]
//!     }
//!     fn log_density_gradient(&self, q: &[f64], grad: &mut [f64]) -> Result<f64, String> {
//!         let (mu, eta) = (q[0], q[1]);
//!         let n = self.y.len() as f64;
//!         let precision = (-eta).exp();
//!         let squares: f64 = self.y.iter().map(|y| (y - mu).powi(2)).sum();
//!         let residuals: f64 = self.y.iter().map(|y| y - mu).sum();
//!         // The inverse-gamma prior on sigma^2 = exp(eta), with the Jacobian
//!         // of the log transform: -2 eta - 2 exp(-eta).
//!         grad[0] = -mu / 100.0 + residuals * precision;
//!         grad[1] = -2.0 + 2.0 * precision - n / 2.0 + 0.5 * squares * precision;
//!         Ok(-mu * mu / 200.0 - 2.0 * eta - 2.0 * precision - n / 2.0 * eta
//!             - 0.5 * squares * precision)
//!     }
//! }
//!
//! let model = NormalModel { y: vec![4.1, 5.3, 3.8, 4.9, 6.0, 4.4, 5.1, 3.6] };
//!
//! // sigma^2 | mu, y ~ InvGamma(2 + n/2, 2 + sum((y - mu)^2) / 2). Draw it
//! // on its own scale and store its log: the log of an exact draw is an
//! // exact draw of the stored coordinate.
//! let y = model.y.clone();
//! let variance = Gibbs::new(move |state, rng, out| {
//!     let mu = state[0];
//!     let shape = 2.0 + y.len() as f64 / 2.0;
//!     let rate = 2.0 + 0.5 * y.iter().map(|v| (v - mu).powi(2)).sum::<f64>();
//!     let precision = Gamma::new(shape, 1.0 / rate)
//!         .map_err(|e| e.to_string())?
//!         .sample(rng);
//!     out[0] = -precision.ln();
//!     Ok(())
//! });
//!
//! let config = CompoundConfig {
//!     num_chains: 2,
//!     num_warmup: 300,
//!     num_draws: 500,
//!     ..Default::default()
//! };
//! let fit = CompoundSampler::new(&model)
//!     .block([0], Nuts::new())
//!     .block([1], variance)
//!     .sample(&config, None)?;
//!
//! // R-hat, ESS and MCSE as for any fit.
//! let report = fit.diagnostics();
//! assert!(report.params.iter().all(|p| p.r_hat < 1.05));
//! // Telemetry per kernel: the NUTS block's step size and tree depths.
//! let nuts = &fit.kernels[0];
//! assert_eq!(nuts.name, "nuts");
//! assert_eq!(nuts.param_names, ["mu"]);
//! assert!(nuts.transition_diagnostics().is_some());
//! assert_eq!(fit.kernels[1].name, "gibbs");
//! # Ok::<(), String>(())
//! ```
//!
//! # Sweeps, warmup and seeds
//!
//! Warmup is counted in sweeps and is shared: every kernel may adapt during
//! the first `num_warmup` sweeps and keeps its settings fixed after them, so
//! the retained draws come from fixed kernels. Each kernel adapts on its own
//! statistics (NUTS its step size and diagonal metric, slice its widths,
//! random walk its scale). A kernel's adaptation sees the other blocks moving
//! during warmup, as Gibbs-within-NUTS schemes always do.
//!
//! The sweep runs the blocks in the order they were added, or in a fresh
//! random order each sweep with [`SweepOrder::RandomPermutation`]. Either way
//! the sweep leaves the posterior invariant, which is all the draws' validity
//! needs. A fixed order is generally not reversible as a whole; a uniformly
//! random order is when every kernel is, since each order and its reverse
//! are equally likely.
//!
//! Chains run in parallel on the crate's thread pool. Each chain draws every
//! random number, its start included, from streams keyed by the seed and the
//! chain index exactly as [`crate::target::sample_target`] keys them, so a
//! seed gives the same draws for any thread count, provided every kernel and
//! every Gibbs closure takes its random numbers only from the generator it
//! is passed.
//!
//! # Results
//!
//! [`CompoundResult`] holds the unconstrained draws and a [`KernelReport`]
//! per block: every transition's acceptance, divergence, step size (or
//! proposal scale, or slice width) and evaluation count, and for NUTS and HMC
//! blocks the full [`crate::hmc::TransitionStats`] record, tree depth
//! included. [`CompoundResult::diagnostics`] computes R-hat, ESS and MCSE
//! with [`crate::diagnostics`], [`CompoundResult::warnings`] lists every
//! failed check with each NUTS or HMC block's divergences and tree depth,
//! and [`CompoundResult::to_sample_result`] converts the draws for code that
//! takes a [`crate::sampler::SampleResult`]; with more than one block its
//! transitions are one summary record per sweep, so its warnings report
//! divergences but cannot name the block.
//!
//! # Limitations
//!
//! - Rust only for now; Python bindings do not expose compound samplers.
//! - Blocks are coordinates of the unconstrained vector of a custom
//!   [`LogDensity`]. A [`crate::graph::Graph`] model cannot be split into
//!   blocks yet.
//! - Draws are reported on the unconstrained scale, as
//!   [`crate::target::sample_target`] reports them; apply your transforms
//!   to present them.
//! - A Hamiltonian block's metric is diagonal, and its density and gradient
//!   are evaluated once more per transition than a whole-vector fit needs,
//!   because the other blocks may have moved.
//! - Every kernel's density evaluation computes the whole target, gradient
//!   included: [`LogDensity`] has no cheaper conditional or gradient-free
//!   entry point. A model with costly unrelated terms pays for them on every
//!   block, and a Gibbs block pays for one evaluation per sweep to check its
//!   draw is inside the support.
//! - E-BFMI is not computed for a Hamiltonian block that shares the target
//!   with other kernels.
//! - There is no progress bar.
//!
//! [`LogDensity`]: crate::target::LogDensity

mod block;
mod compound;
mod gibbs;
mod hamiltonian;
mod metropolis;
mod slice;

pub use block::BlockTarget;
pub use compound::{CompoundConfig, CompoundResult, CompoundSampler, KernelReport, SweepOrder};
pub use gibbs::{ConditionalDraw, EllipticalSlice, GaussianPrior, Gibbs, PriorFn};
pub use hamiltonian::{Hmc, Nuts};
pub use metropolis::RandomWalk;
pub use slice::Slice;

use crate::hmc::TransitionStats;
use rand_chacha::ChaCha8Rng;

/// One transition that updates a block of the unconstrained vector given
/// the rest, and leaves the block's full conditional distribution invariant.
///
/// The sampler clones the kernel it was given once per chain, calls
/// [`Kernel::initialize`] once, and then [`Kernel::transition`] once per
/// sweep. A kernel owns its adaptation state: reset it in `initialize`, adapt
/// in transitions whose `iteration` is below the `num_warmup` that
/// `initialize` received, and keep every setting fixed from that sweep on.
/// The draws are only valid if a kernel stops adapting there.
///
/// To be correct, a transition must leave the conditional density
/// [`BlockTarget`] evaluates invariant: if the block is distributed according
/// to it before the transition, it must be after. Exact draws, Metropolis
/// corrections, slice sampling and Hamiltonian trajectories with a
/// Metropolis or multinomial correction all do.
pub trait Kernel: Send {
    /// Short name for reports and errors, such as `"nuts"`.
    fn name(&self) -> &str;

    /// For a NUTS kernel, its maximum tree depth, which tree-depth
    /// saturation is counted against. `None` (the default) otherwise.
    fn max_tree_depth(&self) -> Option<usize> {
        None
    }

    /// Prepare for a chain starting at `target`'s current state, with
    /// `num_warmup` warmup sweeps. Called once per chain, before the first
    /// transition; the kernels are initialized in the order they were
    /// added, sharing the chain's random number generator.
    ///
    /// # Errors
    ///
    /// For invalid settings or a failed evaluation; the fit then fails.
    fn initialize(
        &mut self,
        target: &mut BlockTarget<'_>,
        num_warmup: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<(), String>;

    /// Update the block once, in sweep `iteration` (counted from 0, warmup
    /// included), writing the new values with [`BlockTarget::set_values`].
    ///
    /// The other coordinates may have changed since the kernel last ran, so
    /// any cached density or gradient must be computed again.
    ///
    /// # Errors
    ///
    /// When the transition cannot be completed; the fit then fails.
    fn transition(
        &mut self,
        target: &mut BlockTarget<'_>,
        iteration: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<KernelTransition, String>;
}

/// What one transition of one kernel did.
///
/// [`KernelTransition::default`] describes a transition that never rejects,
/// such as an exact draw: accepted, acceptance statistic 1, no divergence,
/// no step size.
#[derive(Debug, Clone)]
pub struct KernelTransition {
    /// Whether the sweep was a warmup sweep; set by the sampler.
    pub is_warmup: bool,
    /// Whether the block moved to a proposal. For NUTS, whether the tree did
    /// not diverge, as in [`TransitionStats::accepted`].
    pub accepted: bool,
    /// The acceptance probability or statistic; 1 for kernels that never
    /// reject.
    pub accept_prob: f64,
    /// Whether a Hamiltonian trajectory diverged.
    pub divergent: bool,
    /// The step size, proposal scale or mean slice width the transition
    /// used; NaN for kernels without one.
    pub step_size: f64,
    /// Log density evaluations the transition made through its
    /// [`BlockTarget`]; set by the sampler.
    pub num_evaluations: usize,
    /// For NUTS and HMC, the full record, tree depth and energy included.
    pub hamiltonian: Option<TransitionStats>,
}

impl Default for KernelTransition {
    fn default() -> Self {
        Self {
            is_warmup: false,
            accepted: true,
            accept_prob: 1.0,
            divergent: false,
            step_size: f64::NAN,
            num_evaluations: 0,
            hamiltonian: None,
        }
    }
}

impl KernelTransition {
    /// A NUTS or HMC transition, from its record.
    pub fn hamiltonian(stats: TransitionStats) -> Self {
        Self {
            is_warmup: stats.is_warmup,
            accepted: stats.accepted,
            accept_prob: stats.accept_prob,
            divergent: stats.divergent,
            step_size: stats.step_size,
            num_evaluations: 0,
            hamiltonian: Some(stats),
        }
    }
}
