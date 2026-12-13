//! Write a model in Rust and fit it with NUTS (or HMC).
//!
//! A model is a type implementing [`Model`]: one function, generic over
//! [`Real`], that declares its parameters through [`Params`] and returns the
//! log prior plus the log likelihood. `Params` hands back each parameter on
//! its constrained scale (a positive scale, a simplex, the Cholesky factor of
//! a correlation matrix) and adds the log absolute Jacobian of the transform
//! itself, so the model is written as the density reads on paper.
//!
//! ```
//! use rustmc_core::ad::Real;
//! use rustmc_core::modeling::{self, Model, Params};
//! use rustmc_core::sampler::SamplerConfig;
//!
//! /// y ~ Normal(mu, sigma), mu ~ Normal(0, 10), sigma ~ Exponential(1).
//! struct Normal {
//!     y: Vec<f64>,
//! }
//!
//! impl Model for Normal {
//!     fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
//!         let mu = p.real("mu");
//!         let sigma = p.positive("sigma");
//!         let mut lp = mu * mu * (-0.5 / 100.0) - sigma;
//!         for &y in &self.y {
//!             let z = (mu - y) / sigma;
//!             lp += z * z * -0.5 - sigma.ln();
//!         }
//!         lp
//!     }
//! }
//!
//! let model = Normal { y: vec![1.2, 0.4, 2.1, 1.7, 0.9] };
//! let config = SamplerConfig {
//!     num_draws: 200,
//!     num_warmup: 200,
//!     show_progress: false,
//!     ..Default::default()
//! };
//! let fit = modeling::fit(&model, config).unwrap();
//! let sigma = fit.get("sigma").unwrap();
//! // Draws are on the constrained scale, indexed (chain, draw, element).
//! assert!(sigma.draws.iter().flatten().all(|draw| draw[0] > 0.0));
//! println!("{}", fit.diagnostics().to_table());
//! ```
//!
//! The pieces, for when [`fit`] is not enough:
//!
//! - [`NativeTarget`] wraps a model as a [`crate::target::LogDensity`] on the
//!   unconstrained scale, so [`crate::target::sample_target`] can sample it
//!   with any [`crate::sampler::SamplerConfig`] and explicit initial points.
//!   [`NativeTarget::unconstrain`] turns constrained starting values into an
//!   initial position.
//! - [`NativeTarget::constrain`] maps one unconstrained position to named
//!   constrained values, and [`NativeFit::new`] maps a whole
//!   [`crate::sampler::SampleResult`].
//! - [`dist`] has the distributions to write the density with: log
//!   densities and masses, log distribution functions and samplers, generic
//!   over [`Real`].
//!
//! Each parameter is declared by name, once per evaluation, in the same order
//! with the same shape and bounds every time. The first evaluation, with
//! `R = f64` at the origin of the unconstrained space (all ones for a unit
//! vector, which is undefined at the origin), records those declarations; every later one is checked against them, and a mismatch is
//! an error that ends the fit rather than a silently wrong density.
//!
//! Limitations: bounds are constants (`f64`), not other parameters. For a
//! bound that depends on a parameter, declare the offset and add it yourself
//! (`let x = mu + p.positive("x_minus_mu")`), which is the same transform.
//! Every constrained draw is recomputed by evaluating the model once more per
//! draw after sampling.

pub mod dist;
mod fit;
mod params;
mod target;

pub use fit::{fit, NativeFit, ParamDraws};
pub use params::{ParamSpec, Params};
pub use target::{Constrained, ConstrainedParam, NativeTarget};

use crate::ad::Real;

/// A model: its log density on the constrained scale, up to the Jacobian
/// that [`Params`] adds.
///
/// Declare every parameter through `p`, in the same order each call, and
/// return the log prior plus the log likelihood. Do not add Jacobians for
/// the transforms `Params` performs; it adds them. Write the density generic
/// over [`Real`] so it runs both on `f64` (values only) and on
/// [`crate::ad::Var`] (values and gradients).
///
/// Return `-inf` for a point outside the support. A model must be `Sync`
/// because chains evaluate it from several threads at once.
pub trait Model: Sync {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R;
}

impl<M: Model + ?Sized> Model for &M {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        (**self).log_density(p)
    }
}

#[cfg(test)]
mod tests;
