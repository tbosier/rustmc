//! Random-walk Metropolis on a block.

use super::block::BlockTarget;
use super::hamiltonian::outside_support;
use super::{Kernel, KernelTransition};
use crate::adaptation::DualAveraging;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

/// Random-walk Metropolis: propose `x + scale * z` for the whole block with
/// `z` standard normal, and accept with probability
/// `min(1, p(proposal) / p(x))`.
///
/// The proposal is isotropic, so the block's coordinates should share a
/// scale; put coordinates of very different scales in separate blocks. During
/// warmup the scale adapts by the same dual averaging that tunes the
/// Hamiltonian step size, toward an acceptance rate of 0.44 for a single
/// coordinate and 0.234 for more (Roberts, Gelman and Gilks 1997), unless
/// [`RandomWalk::target_accept`] sets one. The scale is fixed when warmup
/// ends.
#[derive(Debug, Clone)]
pub struct RandomWalk {
    initial_scale: f64,
    target_accept: Option<f64>,
    scale: f64,
    num_warmup: usize,
    dual: Option<DualAveraging>,
    values: Vec<f64>,
    proposal: Vec<f64>,
}

impl Default for RandomWalk {
    fn default() -> Self {
        Self::new()
    }
}

impl RandomWalk {
    /// Initial scale 1, adapted during warmup.
    pub fn new() -> Self {
        Self {
            initial_scale: 1.0,
            target_accept: None,
            scale: 1.0,
            num_warmup: 0,
            dual: None,
            values: Vec::new(),
            proposal: Vec::new(),
        }
    }

    /// Initial proposal scale; finite and positive.
    pub fn scale(mut self, scale: f64) -> Self {
        self.initial_scale = scale;
        self
    }

    /// Acceptance rate warmup aims for, in (0, 1).
    pub fn target_accept(mut self, target_accept: f64) -> Self {
        self.target_accept = Some(target_accept);
        self
    }
}

impl Kernel for RandomWalk {
    fn name(&self) -> &str {
        "random_walk"
    }

    fn initialize(
        &mut self,
        target: &mut BlockTarget<'_>,
        num_warmup: usize,
        _rng: &mut ChaCha8Rng,
    ) -> Result<(), String> {
        if !(self.initial_scale.is_finite() && self.initial_scale > 0.0) {
            return Err("the random-walk kernel's scale must be finite and positive".into());
        }
        let target_accept =
            self.target_accept
                .unwrap_or(if target.len() == 1 { 0.44 } else { 0.234 });
        if !(target_accept > 0.0 && target_accept < 1.0) {
            return Err("the random-walk kernel's target_accept must be in (0, 1)".into());
        }
        self.scale = self.initial_scale;
        self.num_warmup = num_warmup;
        self.dual = (num_warmup > 0).then(|| DualAveraging::new(self.scale, target_accept));
        self.values = target.values();
        self.proposal = vec![0.0; target.len()];
        Ok(())
    }

    fn transition(
        &mut self,
        target: &mut BlockTarget<'_>,
        iteration: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<KernelTransition, String> {
        target.copy_values(&mut self.values);
        let current = target.log_density(&self.values)?;
        if !current.is_finite() {
            return Err(outside_support("random-walk"));
        }
        let scale = self.scale;
        for (proposal, &value) in self.proposal.iter_mut().zip(&self.values) {
            let z: f64 = StandardNormal.sample(rng);
            *proposal = value + scale * z;
        }
        let proposed = target.log_density(&self.proposal)?;
        let log_ratio = proposed - current;
        let accept_prob = if log_ratio.is_nan() {
            0.0
        } else {
            log_ratio.min(0.0).exp()
        };
        let accepted = rng.gen::<f64>() < accept_prob;
        if accepted {
            target.set_values(&self.proposal);
        }
        if iteration < self.num_warmup {
            if let Some(dual) = self.dual.as_mut() {
                self.scale = dual.update(accept_prob);
                if iteration + 1 == self.num_warmup {
                    self.scale = dual.adapted_step_size();
                }
            }
        }
        Ok(KernelTransition {
            accepted,
            accept_prob,
            step_size: scale,
            ..KernelTransition::default()
        })
    }
}
