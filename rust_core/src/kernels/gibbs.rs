//! User-supplied exact conditional draws, and elliptical slice sampling for
//! blocks with a Gaussian prior.

use super::block::BlockTarget;
use super::hamiltonian::outside_support;
use super::{Kernel, KernelTransition};
use rand_chacha::ChaCha8Rng;
use std::sync::Arc;

/// The closure a [`Gibbs`] kernel calls: the whole current unconstrained
/// state, the chain's random number generator, and the block's new values to
/// write, in block order.
pub type ConditionalDraw =
    dyn Fn(&[f64], &mut ChaCha8Rng, &mut [f64]) -> Result<(), String> + Send + Sync;

/// A Gibbs update from a conditional you derive: each transition replaces
/// the block with one draw from its exact full conditional distribution,
/// given every other coordinate.
///
/// The closure receives the whole current unconstrained state (block
/// included; ignore the block's own values), the chain's random number
/// generator, and a slice of the block's length to fill with the new values,
/// in the order the block's indices were given. Write every element: the
/// slice arrives filled with NaN, so an element left unwritten stops the fit
/// with an error. Return `Err` to stop the fit yourself.
///
/// You are responsible for two things the sampler cannot check:
///
/// - **Transforms.** The values you write are unconstrained, on the scale
///   the target's log density reads. A variance stored as its logarithm
///   needs the logarithm of a draw of the variance. Drawing on the
///   constrained scale and transforming is exact, because the Jacobian is
///   already part of the unconstrained density: if `v ~ InvGamma(a, b)` is
///   the conditional of a variance, `log v` is a draw from the conditional
///   of its logarithm. What is not exact is drawing the logarithm from the
///   constrained density read as a density on the log scale, which leaves
///   out the Jacobian.
/// - **Exactness.** The draw must come from the conditional of the target
///   the sampler was given, the density [`crate::target::LogDensity`]
///   returns, not an approximation of it or of a different prior. A wrong
///   conditional does not fail; the chain converges to the wrong posterior,
///   and nothing in R-hat or ESS shows it. Test it the way this crate tests
///   its own: fit a model with known posterior moments.
///
/// For seeded fits to be reproducible, take every random number from the
/// generator passed in. The closure is shared by every chain, so state it
/// keeps outside its arguments (a shared counter, say) makes draws depend on
/// how the chains are scheduled.
///
/// The kernel evaluates the target once, at the values written, and stops
/// the fit with an error when they are outside its support (the density is
/// `-inf`, or not finite, or a value is not finite). It cannot check
/// anything more about the draw.
#[derive(Clone)]
pub struct Gibbs {
    draw: Arc<ConditionalDraw>,
    values: Vec<f64>,
}

impl Gibbs {
    /// A Gibbs update from `draw`.
    pub fn new(
        draw: impl Fn(&[f64], &mut ChaCha8Rng, &mut [f64]) -> Result<(), String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            draw: Arc::new(draw),
            values: Vec::new(),
        }
    }
}

impl std::fmt::Debug for Gibbs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gibbs").finish_non_exhaustive()
    }
}

impl Kernel for Gibbs {
    fn name(&self) -> &str {
        "gibbs"
    }

    fn initialize(
        &mut self,
        target: &mut BlockTarget<'_>,
        _num_warmup: usize,
        _rng: &mut ChaCha8Rng,
    ) -> Result<(), String> {
        self.values = target.values();
        Ok(())
    }

    fn transition(
        &mut self,
        target: &mut BlockTarget<'_>,
        _iteration: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<KernelTransition, String> {
        // NaN, so a value the closure leaves unwritten fails the check below
        // instead of silently keeping the old value.
        self.values.fill(f64::NAN);
        (self.draw)(target.state(), rng, &mut self.values)?;
        if self.values.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "a Gibbs update wrote a non-finite value to its block {:?}, or left one \
                 unwritten: {:?}",
                target.block(),
                self.values
            ));
        }
        if target.log_density(&self.values)? == f64::NEG_INFINITY {
            return Err(format!(
                "a Gibbs update wrote values outside the target's support to its block {:?}: \
                 {:?}",
                target.block(),
                self.values
            ));
        }
        target.set_values(&self.values);
        Ok(KernelTransition::default())
    }
}

/// A Gaussian distribution for an [`EllipticalSlice`] block: a mean and a
/// factor `L` of the covariance `L L'`, either diagonal (independent
/// coordinates) or lower triangular.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianPrior {
    mean: Vec<f64>,
    scale: Scale,
}

#[derive(Debug, Clone, PartialEq)]
enum Scale {
    /// Standard deviations: `L` is diagonal, stored as its diagonal.
    Diagonal(Vec<f64>),
    /// `L`, row-major `n * n`, zero above the diagonal.
    Lower(Vec<f64>),
}

impl GaussianPrior {
    /// Independent coordinates with standard deviations `sd`.
    ///
    /// # Errors
    ///
    /// When the lengths differ or a value is not finite or an `sd` is not
    /// positive.
    pub fn independent(mean: Vec<f64>, sd: &[f64]) -> Result<Self, String> {
        if mean.is_empty() || sd.len() != mean.len() {
            return Err(
                "a Gaussian prior needs a nonempty mean and one standard deviation per mean".into(),
            );
        }
        if mean.iter().chain(sd).any(|v| !v.is_finite()) || sd.iter().any(|&s| s <= 0.0) {
            return Err(
                "a Gaussian prior needs finite values and positive standard deviations".into(),
            );
        }
        Ok(Self {
            mean,
            scale: Scale::Diagonal(sd.to_vec()),
        })
    }

    /// Covariance `L L'` from the lower-triangular `lower`, row-major
    /// `n * n`; entries above the diagonal are ignored.
    ///
    /// # Errors
    ///
    /// When the shape is wrong, a value is not finite, or a diagonal entry
    /// is not positive.
    pub fn cholesky(mean: Vec<f64>, mut lower: Vec<f64>) -> Result<Self, String> {
        let n = mean.len();
        if n == 0 || lower.len() != n * n {
            return Err("a Gaussian prior needs a nonempty mean and an n by n factor".into());
        }
        for i in 0..n {
            for j in i + 1..n {
                lower[i * n + j] = 0.0;
            }
        }
        if mean.iter().chain(&lower).any(|v| !v.is_finite())
            || (0..n).any(|i| lower[i * n + i] <= 0.0)
        {
            return Err(
                "a Gaussian prior needs finite values and a positive Cholesky diagonal".into(),
            );
        }
        Ok(Self {
            mean,
            scale: Scale::Lower(lower),
        })
    }

    fn len(&self) -> usize {
        self.mean.len()
    }

    /// `mean + L z`.
    fn unwhiten(&self, z: &[f64], out: &mut [f64]) {
        let n = self.len();
        match &self.scale {
            Scale::Diagonal(sd) => {
                for i in 0..n {
                    out[i] = self.mean[i] + sd[i] * z[i];
                }
            }
            Scale::Lower(lower) => {
                for i in 0..n {
                    let row = &lower[i * n..i * n + i + 1];
                    out[i] = self.mean[i] + row.iter().zip(z).map(|(l, z)| l * z).sum::<f64>();
                }
            }
        }
    }

    /// `L^-1 (x - mean)`, by forward substitution.
    fn whiten(&self, x: &[f64], z: &mut [f64]) {
        let n = self.len();
        match &self.scale {
            Scale::Diagonal(sd) => {
                for i in 0..n {
                    z[i] = (x[i] - self.mean[i]) / sd[i];
                }
            }
            Scale::Lower(lower) => {
                for i in 0..n {
                    let row = &lower[i * n..i * n + i];
                    let partial = row.iter().zip(z.iter()).map(|(l, z)| l * z).sum::<f64>();
                    z[i] = (x[i] - self.mean[i] - partial) / lower[i * n + i];
                }
            }
        }
    }
}

/// The closure an [`EllipticalSlice`] kernel calls for its block's Gaussian
/// prior, given the whole current state.
pub type PriorFn = dyn Fn(&[f64]) -> Result<GaussianPrior, String> + Send + Sync;

/// Elliptical slice sampling (Murray, Adams and MacKay 2010) for a block
/// whose prior is Gaussian given the other coordinates: no tuning, no
/// gradient, and every transition moves.
///
/// The closure returns that Gaussian from the whole current state; it may
/// depend on any coordinate outside the block (a hierarchical scale, say),
/// but not on the block's own values. Each transition writes the target as
/// that Gaussian times the rest, `p(x) = N(x_block; mean, L L') * R(x)`,
/// and runs one elliptical slice update with `R` as the likelihood, through
/// [`crate::elliptical_slice::update`] in whitened coordinates. The update
/// leaves the block's conditional invariant for any Gaussian the closure
/// returns. It is a Markov move, not an independent draw: successive
/// values are correlated, the more so the more the likelihood dominates the
/// Gaussian, and it is efficient when the Gaussian is the block's actual
/// prior and the data do not overwhelm it.
#[derive(Clone)]
pub struct EllipticalSlice {
    prior: Arc<PriorFn>,
    values: Vec<f64>,
    standard: Vec<f64>,
}

impl EllipticalSlice {
    /// Elliptical slice sampling with the block's Gaussian prior from
    /// `prior`.
    pub fn new(
        prior: impl Fn(&[f64]) -> Result<GaussianPrior, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            prior: Arc::new(prior),
            values: Vec::new(),
            standard: Vec::new(),
        }
    }
}

impl std::fmt::Debug for EllipticalSlice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EllipticalSlice").finish_non_exhaustive()
    }
}

impl Kernel for EllipticalSlice {
    fn name(&self) -> &str {
        "elliptical_slice"
    }

    fn initialize(
        &mut self,
        target: &mut BlockTarget<'_>,
        _num_warmup: usize,
        _rng: &mut ChaCha8Rng,
    ) -> Result<(), String> {
        self.values = target.values();
        self.standard = vec![0.0; target.len()];
        Ok(())
    }

    fn transition(
        &mut self,
        target: &mut BlockTarget<'_>,
        _iteration: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<KernelTransition, String> {
        let prior = (self.prior)(target.state())?;
        if prior.len() != target.len() {
            return Err(format!(
                "the elliptical slice prior has {} coordinates for a block of {}",
                prior.len(),
                target.len()
            ));
        }
        target.copy_values(&mut self.values);
        prior.whiten(&self.values, &mut self.standard);
        // With x = mean + L z the prior is a standard normal on z, and the
        // likelihood is the log density plus |z|^2 / 2 (the prior's own
        // log density, up to a constant, taken back out). The likelihood is
        // passed relative to the current point, with the density difference
        // taken first, so that only differences reach the slice test: with a
        // large constant in the density, `density + |z|^2 / 2` and the slice
        // level built from it would round.
        let half_norm = |z: &[f64]| 0.5 * z.iter().map(|z| z * z).sum::<f64>();
        let current_density = target.log_density(&self.values)?;
        if !current_density.is_finite() {
            return Err(outside_support("elliptical slice"));
        }
        let current_half_norm = half_norm(&self.standard);
        let mut failure = None;
        let values = &mut self.values;
        let result = crate::elliptical_slice::update(
            &mut self.standard,
            0..values.len(),
            0.0,
            |z| {
                prior.unwhiten(z, values);
                match target.log_density(values) {
                    Ok(density) => (density - current_density) + (half_norm(z) - current_half_norm),
                    Err(error) => {
                        failure = Some(error);
                        f64::NAN
                    }
                }
            },
            rng,
        );
        if let Some(error) = failure {
            return Err(error);
        }
        result.map_err(|error| error.to_string())?;
        // The callback's last call was at the accepted point.
        prior.unwhiten(&self.standard, &mut self.values);
        target.set_values(&self.values);
        Ok(KernelTransition::default())
    }
}
