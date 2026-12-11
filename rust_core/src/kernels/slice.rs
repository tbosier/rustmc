//! Univariate slice sampling, one block coordinate at a time.

use super::block::BlockTarget;
use super::hamiltonian::outside_support;
use super::{Kernel, KernelTransition};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

/// Most shrinkage steps one coordinate update may take. Each step at least
/// halves the interval on average, so a correct density never comes close.
const MAX_SHRINK_STEPS: usize = 10_000;

/// Neal's (2003) univariate slice sampler with stepping out and shrinkage,
/// applied to each coordinate of the block in turn. Each coordinate update
/// leaves the conditional density invariant, needs no gradient, and never
/// rejects. The slice test compares log density differences, so a large
/// constant in the target does not move the slice through rounding.
///
/// The initial interval width is `width` (default 1). During warmup each
/// coordinate's width follows twice the running mean of the distance its
/// updates moved, which is about the width of its slices; the widths are
/// fixed when warmup ends. Stepping out takes at most `max_steps_out` steps
/// (default 100) in all, split at random between the two ends as Neal
/// describes, which keeps the update exact.
#[derive(Debug, Clone)]
pub struct Slice {
    initial_width: f64,
    max_steps_out: usize,
    adapt: bool,
    widths: Vec<f64>,
    moves: Vec<f64>,
    adapted: usize,
    num_warmup: usize,
    values: Vec<f64>,
}

impl Default for Slice {
    fn default() -> Self {
        Self::new()
    }
}

impl Slice {
    /// Width 1, at most 100 steps out, widths adapted during warmup.
    pub fn new() -> Self {
        Self {
            initial_width: 1.0,
            max_steps_out: 100,
            adapt: true,
            widths: Vec::new(),
            moves: Vec::new(),
            adapted: 0,
            num_warmup: 0,
            values: Vec::new(),
        }
    }

    /// Initial interval width for every coordinate; finite and positive.
    pub fn width(mut self, width: f64) -> Self {
        self.initial_width = width;
        self
    }

    /// Most stepping-out steps per coordinate update; at least 1.
    pub fn max_steps_out(mut self, max_steps_out: usize) -> Self {
        self.max_steps_out = max_steps_out;
        self
    }

    /// Whether warmup adapts the widths (default true).
    pub fn adapt_width(mut self, adapt: bool) -> Self {
        self.adapt = adapt;
        self
    }

    /// One exact update of coordinate `j` of `self.values`, whose log
    /// density is `current`. Returns the log density at the new point.
    fn update_coordinate(
        &mut self,
        target: &mut BlockTarget<'_>,
        j: usize,
        current: f64,
        rng: &mut ChaCha8Rng,
    ) -> Result<f64, String> {
        let x0 = self.values[j];
        let width = self.widths[j];
        if x0 - width == x0 || x0 + width == x0 {
            return Err(format!(
                "the slice width {width} is too small to move coordinate {j} of the block from \
                 {x0}: at that magnitude it rounds away; set a larger width"
            ));
        }
        // The slice under the current point is where log f(x) - log f(x0)
        // is at least log u, u uniform on (0, 1]. The test compares the
        // difference rather than log f(x) with log f(x0) + log u: with a
        // large offset in the density that sum rounds, and the slice with it.
        let log_u = (1.0 - rng.gen::<f64>()).ln();
        let on_slice = |density: f64| density - current >= log_u;
        let mut left = x0 - width * rng.gen::<f64>();
        let mut right = left + width;
        let mut steps_left = (self.max_steps_out as f64 * rng.gen::<f64>()) as usize;
        let mut steps_right = self.max_steps_out - 1 - steps_left;
        while steps_left > 0 && on_slice(self.density_at(target, j, left)?) {
            left -= width;
            steps_left -= 1;
        }
        while steps_right > 0 && on_slice(self.density_at(target, j, right)?) {
            right += width;
            steps_right -= 1;
        }
        for _ in 0..MAX_SHRINK_STEPS {
            let candidate = left + rng.gen::<f64>() * (right - left);
            let density = self.density_at(target, j, candidate)?;
            if on_slice(density) {
                self.values[j] = candidate;
                return Ok(density);
            }
            if candidate < x0 {
                left = candidate;
            } else {
                right = candidate;
            }
        }
        self.values[j] = x0;
        Err(format!(
            "the slice kernel shrank its interval {MAX_SHRINK_STEPS} times without finding a \
             point on the slice; the target's density is probably not continuous at the \
             current point"
        ))
    }

    /// The log density with coordinate `j` at `x` and the others at
    /// `self.values`.
    fn density_at(
        &mut self,
        target: &mut BlockTarget<'_>,
        j: usize,
        x: f64,
    ) -> Result<f64, String> {
        let saved = self.values[j];
        self.values[j] = x;
        let density = target.log_density(&self.values);
        self.values[j] = saved;
        density
    }
}

impl Kernel for Slice {
    fn name(&self) -> &str {
        "slice"
    }

    fn initialize(
        &mut self,
        target: &mut BlockTarget<'_>,
        num_warmup: usize,
        _rng: &mut ChaCha8Rng,
    ) -> Result<(), String> {
        if !(self.initial_width.is_finite() && self.initial_width > 0.0) {
            return Err("the slice kernel's width must be finite and positive".into());
        }
        if self.max_steps_out == 0 {
            return Err("the slice kernel needs max_steps_out >= 1".into());
        }
        self.widths = vec![self.initial_width; target.len()];
        self.moves = vec![0.0; target.len()];
        self.adapted = 0;
        self.num_warmup = num_warmup;
        self.values = target.values();
        Ok(())
    }

    fn transition(
        &mut self,
        target: &mut BlockTarget<'_>,
        iteration: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<KernelTransition, String> {
        target.copy_values(&mut self.values);
        let mut current = target.log_density(&self.values)?;
        if !current.is_finite() {
            return Err(outside_support("slice"));
        }
        let mean_width = self.widths.iter().sum::<f64>() / self.widths.len() as f64;
        for j in 0..self.values.len() {
            let before = self.values[j];
            current = self.update_coordinate(target, j, current, rng)?;
            self.moves[j] = (self.values[j] - before).abs();
        }
        target.set_values(&self.values);
        if self.adapt && iteration < self.num_warmup {
            // Twice the running mean distance moved; the initial width
            // counts as the first observation, so one short move cannot
            // collapse it.
            self.adapted += 1;
            let weight = 1.0 / (self.adapted as f64 + 1.0);
            for (width, &moved) in self.widths.iter_mut().zip(&self.moves) {
                let updated = (1.0 - weight) * *width + weight * 2.0 * moved;
                if updated.is_finite() && updated > 0.0 {
                    *width = updated;
                }
            }
        }
        Ok(KernelTransition {
            step_size: mean_width,
            ..KernelTransition::default()
        })
    }
}
