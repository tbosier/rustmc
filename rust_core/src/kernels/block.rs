//! A kernel's view of the target: the conditional density of its block.

use crate::graph::Graph;
use crate::target::{GradientEvaluator, LogDensity};

/// The target as one kernel sees it during one call: the log density of the
/// whole unconstrained vector as a function of the kernel's block, with
/// every other coordinate held at its current value.
///
/// Up to a constant that does not depend on the block, this is the log of the
/// block's full conditional density, which is the density a kernel must leave
/// invariant.
///
/// Values are handled as [`crate::target`] handles them for the whole-vector
/// samplers, so every kernel sees the same support: only `Err` from the
/// target ends the fit. A density that is NaN or `+inf` is reported as `-inf`
/// (outside the support), and so is a point where any element of the
/// gradient, in the block or not, is non-finite or was never written, and a
/// point with a non-finite coordinate, which is never passed to the target.
/// The density-only methods apply the same rule, so a gradient-free kernel
/// cannot move to a point a Hamiltonian kernel, or the choice of a starting
/// point, treats as outside the support.
pub struct BlockTarget<'a> {
    target: &'a dyn LogDensity,
    state: &'a mut [f64],
    block: &'a [usize],
    position: &'a mut [f64],
    gradient: &'a mut [f64],
    evaluations: usize,
}

impl<'a> BlockTarget<'a> {
    /// `position` and `gradient` are scratch of the target's dimension.
    pub(crate) fn new(
        target: &'a dyn LogDensity,
        state: &'a mut [f64],
        block: &'a [usize],
        position: &'a mut [f64],
        gradient: &'a mut [f64],
    ) -> Self {
        position.copy_from_slice(state);
        Self {
            target,
            state,
            block,
            position,
            gradient,
            evaluations: 0,
        }
    }

    /// Coordinates of the unconstrained vector this kernel updates, in the
    /// order its block values are read and written.
    pub fn block(&self) -> &[usize] {
        self.block
    }

    /// Number of coordinates in the block.
    pub fn len(&self) -> usize {
        self.block.len()
    }

    /// Whether the block is empty; the sampler never builds an empty one.
    pub fn is_empty(&self) -> bool {
        self.block.is_empty()
    }

    /// The whole current unconstrained state, block included.
    pub fn state(&self) -> &[f64] {
        self.state
    }

    /// The block's current values, in block order.
    pub fn values(&self) -> Vec<f64> {
        self.block.iter().map(|&i| self.state[i]).collect()
    }

    /// Copy the block's current values into `out`, in block order.
    pub fn copy_values(&self, out: &mut [f64]) {
        assert_eq!(out.len(), self.block.len(), "block length mismatch");
        for (value, &i) in out.iter_mut().zip(self.block) {
            *value = self.state[i];
        }
    }

    /// Move the block to `values`: the kernel's new state. The sampler reads
    /// the state after the kernel returns, so a kernel that rejects simply
    /// does not call this.
    pub fn set_values(&mut self, values: &[f64]) {
        assert_eq!(values.len(), self.block.len(), "block length mismatch");
        for (&value, &i) in values.iter().zip(self.block) {
            self.state[i] = value;
            self.position[i] = value;
        }
    }

    /// Log density evaluations made through this view so far.
    pub fn num_evaluations(&self) -> usize {
        self.evaluations
    }

    /// The log density with the block at `values`.
    ///
    /// # Errors
    ///
    /// Only when the target returns `Err`.
    pub fn log_density(&mut self, values: &[f64]) -> Result<f64, String> {
        Ok(self.evaluate(values)?.unwrap_or(f64::NEG_INFINITY))
    }

    /// The log density with the block at `values`, and its gradient with
    /// respect to the block's coordinates, in block order, in `gradient`.
    ///
    /// # Errors
    ///
    /// Only when the target returns `Err`.
    pub fn log_density_gradient(
        &mut self,
        values: &[f64],
        gradient: &mut [f64],
    ) -> Result<f64, String> {
        assert_eq!(gradient.len(), self.block.len(), "block length mismatch");
        match self.evaluate(values)? {
            Some(value) => {
                for (g, &i) in gradient.iter_mut().zip(self.block) {
                    *g = self.gradient[i];
                }
                Ok(value)
            }
            None => {
                gradient.fill(0.0);
                Ok(f64::NEG_INFINITY)
            }
        }
    }

    /// Call the target with the block at `values`. `None` for a point
    /// outside the support: a non-finite coordinate (not evaluated), or a
    /// density or any gradient element that is not finite.
    fn evaluate(&mut self, values: &[f64]) -> Result<Option<f64>, String> {
        assert_eq!(values.len(), self.block.len(), "block length mismatch");
        if values.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        for (&value, &i) in values.iter().zip(self.block) {
            self.position[i] = value;
        }
        self.gradient.fill(f64::NAN);
        self.evaluations += 1;
        let value = self
            .target
            .log_density_gradient(self.position, self.gradient)?;
        let usable = value.is_finite() && self.gradient.iter().all(|g| g.is_finite());
        Ok(usable.then_some(value))
    }
}

/// [`BlockTarget`] as the Hamiltonian kernels' evaluator, so a NUTS or HMC
/// block runs the same integrator, tree building and adaptation code as a
/// whole-vector fit, on the block's conditional density.
pub(crate) struct ConditionalEvaluator<'t, 'a> {
    target: &'t mut BlockTarget<'a>,
    gradient: &'t mut [f64],
    log_density: f64,
    failure: Option<String>,
}

impl<'t, 'a> ConditionalEvaluator<'t, 'a> {
    /// `gradient` is scratch of the block's length.
    pub(crate) fn new(target: &'t mut BlockTarget<'a>, gradient: &'t mut [f64]) -> Self {
        Self {
            target,
            gradient,
            log_density: f64::NAN,
            failure: None,
        }
    }

    /// The target's error, if an evaluation returned one.
    pub(crate) fn take_failure(&mut self) -> Option<String> {
        self.failure.take()
    }
}

impl GradientEvaluator for ConditionalEvaluator<'_, '_> {
    fn compute(&mut self, _graph: &Graph, position: &[f64]) {
        if self.failure.is_some() {
            return;
        }
        match self.target.log_density_gradient(position, self.gradient) {
            Ok(value) => self.log_density = value,
            Err(message) => {
                self.failure = Some(message);
                self.log_density = f64::NEG_INFINITY;
                self.gradient.fill(0.0);
            }
        }
    }
    fn log_density(&self) -> f64 {
        self.log_density
    }
    fn gradient(&self) -> &[f64] {
        self.gradient
    }
    fn has_failed(&self) -> bool {
        self.failure.is_some()
    }
}
