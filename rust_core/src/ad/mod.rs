//! Reverse-mode automatic differentiation for log densities written as
//! ordinary Rust.
//!
//! Write the log density once, generic over [`Real`]. Evaluate it with `f64`
//! for a plain value, or with [`Var`] on a [`Tape`] for the value and its
//! exact gradient:
//!
//! ```
//! use rustmc_core::ad::{self, Real, Tape};
//!
//! /// Logistic regression: beta ~ Normal(0, 1), y ~ Bernoulli(sigmoid(x beta)).
//! fn log_density<R: Real>(beta: &[R], x: &[f64], y: &[f64]) -> R {
//!     let p = beta.len();
//!     let mut lp = R::from_f64(0.0);
//!     for b in beta {
//!         lp += *b * *b * -0.5;
//!     }
//!     for (row, &yi) in x.chunks(p).zip(y) {
//!         let eta = ad::dot(beta, row);
//!         // ln p(y | eta) is ln sigmoid(eta) for y = 1 and
//!         // -ln(1 + e^eta) for y = 0. Each is accurate in its own tail,
//!         // where `y eta - softplus(eta)` would cancel to 0.
//!         lp += if yi == 1.0 {
//!             eta.log_sigmoid()
//!         } else {
//!             -eta.softplus()
//!         };
//!     }
//!     lp
//! }
//!
//! let x = [1.0, 0.5, 1.0, -1.5, 1.0, 2.0];
//! let y = [1.0, 0.0, 1.0];
//! let beta = [0.3, -0.2];
//!
//! // The value alone, with no tape.
//! let value: f64 = log_density(&beta, &x, &y);
//!
//! // The value and gradient. Keep the tape and reuse it: each call clears
//! // it and keeps its allocations.
//! let mut tape = Tape::new();
//! let mut grad = [0.0; 2];
//! let same = tape.gradient(&beta, &mut grad, |b| log_density(b, &x, &y));
//! assert_eq!(value, same);
//!
//! // Compare the gradient with finite differences.
//! ad::check_gradient(|b| log_density(b, &x, &y), &beta, 1e-7).unwrap();
//! ```
//!
//! # How it records
//!
//! An operation on a recorded [`Var`] records one node: its value and its
//! partial derivatives with respect to its inputs, computed on the spot.
//! (Operations on constants record nothing, and `max` and `min` return one of
//! their arguments.) The gradient is one backwards pass over those nodes. The
//! nodes live in a few flat arrays, so a node costs no allocation of its own,
//! and once a reused tape has seen its largest evaluation the only
//! allocation per gradient call is the slice of input `Var`s.
//!
//! A long sum or product written element by element records a node per
//! element. [`sum`], [`dot`] and [`dot_rr`] record one node for the whole
//! reduction, and [`Real::from_parts`] records one node for anything whose
//! value and partials you compute yourself: a vectorized likelihood over
//! thousands of observations can be one node whose parents are its
//! parameters.
//!
//! # Limits
//!
//! - In code generic over `R: Real`, write `z * -0.5`, not `-0.5 * z`. See
//!   [`Real`] for why.
//! - Pass the function to [`Tape::gradient`] as a closure written in the
//!   call, as above (`|b| log_density(b, &x, &y)`). A closure bound to a
//!   name first, or a generic `fn` passed by name, does not get the
//!   signature that works for every tape lifetime, and the call fails to
//!   compile with a lifetime error ("one type is more general than the
//!   other", or "implementation of `FnOnce` is not general enough").
//! - A tape is for one thread. Give each chain its own.
//! - Partials are formed before the adjoint that multiplies them is known,
//!   so a composition whose exact gradient is representable can still
//!   overflow or underflow when one local derivative does (`1 / x` at
//!   `x = 1e-200` has derivative `-1e400`). The graph evaluator in
//!   [`crate::autodiff`] rescues some of these cases; this module does not.
//! - For the same reason an infinite partial meets a zero one as NaN, as in
//!   any reverse mode: `(x * 0.0).sqrt()` has gradient NaN, not 0, because
//!   the square root's partial at 0 is infinite.
//! - Comparisons and branches look at values only. A model that branches on
//!   a parameter is differentiated along the branch taken.

mod real;
mod tape;

pub use real::Real;
pub use tape::{Tape, Var};

/// The value and gradient of `f` at `x`, on a fresh tape.
///
/// A convenience for one-off use; in a loop, keep a [`Tape`] and call
/// [`Tape::gradient`] so the tape's allocations are reused.
///
/// ```
/// use rustmc_core::ad::{self, Real};
///
/// let (value, grad) = ad::value_and_gradient(|x| x[0] * x[1] + x[0].exp(), &[0.0, 3.0]);
/// assert_eq!(value, 1.0);
/// assert_eq!(grad, vec![4.0, 0.0]);
/// ```
pub fn value_and_gradient<F>(f: F, x: &[f64]) -> (f64, Vec<f64>)
where
    F: for<'t> FnOnce(&[Var<'t>]) -> Var<'t>,
{
    let mut tape = Tape::new();
    let mut grad = vec![0.0; x.len()];
    let value = tape.gradient(x, &mut grad, f);
    (value, grad)
}

/// The sum of `xs`, recorded as one node.
///
/// ```
/// use rustmc_core::ad::{self, Real};
///
/// let (value, grad) = ad::value_and_gradient(|x| ad::sum(x), &[1.0, 2.0, 3.0]);
/// assert_eq!((value, grad), (6.0, vec![1.0, 1.0, 1.0]));
/// ```
pub fn sum<R: Real>(xs: &[R]) -> R {
    let value = xs.iter().map(|x| x.value()).sum();
    R::from_parts_iter(value, xs.iter().map(|&x| (x, 1.0)))
}

/// `sum(xs[i] * weights[i])` for constant weights, recorded as one node.
///
/// # Panics
///
/// If the slices differ in length.
pub fn dot<R: Real>(xs: &[R], weights: &[f64]) -> R {
    assert_eq!(xs.len(), weights.len(), "dot needs slices of equal length");
    let value = xs.iter().zip(weights).map(|(x, w)| x.value() * w).sum();
    R::from_parts_iter(value, xs.iter().zip(weights).map(|(&x, &w)| (x, w)))
}

/// `sum(a[i] * b[i])` where both sides are differentiable, recorded as one
/// node with `2n` parents.
///
/// # Panics
///
/// If the slices differ in length.
pub fn dot_rr<R: Real>(a: &[R], b: &[R]) -> R {
    assert_eq!(a.len(), b.len(), "dot_rr needs slices of equal length");
    let value = a.iter().zip(b).map(|(x, y)| x.value() * y.value()).sum();
    let left = a.iter().zip(b).map(|(&x, y)| (x, y.value()));
    let right = b.iter().zip(a).map(|(&y, x)| (y, x.value()));
    R::from_parts_iter(value, left.chain(right))
}

/// Compare the gradient of `f` at `x` with finite differences.
///
/// Each coordinate's derivative is estimated by Ridders' method: central
/// differences at twenty steps halving from `0.1 * max(1, |x_i|)`,
/// extrapolated towards a zero step, keeping the estimate whose
/// extrapolation error is smallest. That adapts to the function's own scale,
/// so `sin` at 100 and `log_sum_exp` at -1000 are resolved as well as `ln`
/// at 0.05. It costs 40 evaluations of `f` per coordinate. A function that
/// varies on a scale far below the first step looks converged at the coarse
/// steps too (`x exp(-(x / 0.001)^2)` at 0 reads as flat at steps of 0.1 and
/// 0.05), so where the converged estimates disagree, the ones at the finest
/// steps win.
///
/// A coordinate passes when `|gradient - estimate|` is within
/// `tol * max(1, |estimate|)`: relative for derivatives above 1 in magnitude
/// and absolute below, so a derivative far below 1 (a tail) is not checked to
/// relative precision. Check those against an analytic derivative instead.
///
/// The probes are only as good as the values' rounding, about
/// `2 eps |f|` per difference, divided by the step. If at every step the
/// difference is within that noise and the noise exceeds the tolerance, the
/// coordinate fails as unresolved, whatever the gradient: `1e16 + x` rounds
/// every probe to the same value, so the differences say nothing about its
/// slope. A large constant added to a nearly flat function does the same
/// (`1e12 + tanh(x / 100)` at 10000, at a tolerance of 1e-7); subtract the
/// constant or loosen the tolerance. Where the noise is smaller but still
/// above the tolerance, the estimate itself is uncertain by more than `tol`,
/// and a right gradient can fail; the message then says the gradient is
/// within the estimate's uncertainty.
///
/// Rounding inside `f` that its values do not show is invisible here:
/// `(1e16 + x) - 1e16` is exactly 0 at every probe, so a gradient of 0
/// passes although the slope of the formula is 1.
///
/// Finite differences cannot see a feature narrower than the smallest step,
/// about `1.9e-7 * max(1, |x_i|)`. `x exp(-(x / 1e-9)^2)` at 0 looks flat at
/// every step, so a gradient of 0 there passes although the slope is 1.
///
/// If no extrapolation settles (`x sqrt(|x|)` at 0, whose curvature is
/// infinite there, or `sqrt` at 1e-6, where only the last few steps stay in
/// its domain), the coordinate fails as not converged, whatever the
/// gradient, rather than being compared with a best guess. If every step's
/// difference is NaN or infinite (`sqrt` at 1e-8, where every step crosses
/// 0), it fails saying so. Points within a step of a singularity that
/// return NaN for only the largest steps lose just those steps.
///
/// Returns `Err` describing every failing coordinate, or if the value at `x`
/// or an estimate is not finite. A kink at `x` (`abs` at 0) has no
/// derivative to estimate.
///
/// ```
/// use rustmc_core::ad::{self, Real};
///
/// ad::check_gradient(|x| x[0].ln_gamma() + x[1].sigmoid(), &[2.5, -1.0], 1e-7).unwrap();
/// ```
pub fn check_gradient<F>(f: F, x: &[f64], tol: f64) -> Result<(), String>
where
    F: for<'t> Fn(&[Var<'t>]) -> Var<'t>,
{
    let mut tape = Tape::new();
    let mut grad = vec![0.0; x.len()];
    let value = tape.gradient(x, &mut grad, &f);
    if !value.is_finite() {
        return Err(format!("the value at {x:?} is {value}"));
    }
    let mut point = x.to_vec();
    let mut failures = Vec::new();
    for i in 0..x.len() {
        let central = |h: f64| -> (f64, f64) {
            // The steps actually taken, which differ from h by rounding.
            point[i] = x[i] + h;
            let up = tape.value(&point, &f);
            let step_up = point[i] - x[i];
            point[i] = x[i] - h;
            let down = tape.value(&point, &f);
            let step_down = x[i] - point[i];
            point[i] = x[i];
            let step = step_up + step_down;
            // The rounding noise of this difference: a couple of ulps of the
            // larger value, over the step.
            let noise = 2.0 * f64::EPSILON * up.abs().max(down.abs()) / step;
            ((up - down) / step, noise)
        };
        let (estimate, extrapolation_error) = match ridders(central, 0.1 * x[i].abs().max(1.0), tol)
        {
            Ok(found) => found,
            Err(reason) => {
                let why = match reason {
                    Unresolved::NotFinite => "the differences were not finite at any step \
                         (the step crossed the function's domain?)"
                        .to_string(),
                    Unresolved::Noise => format!(
                        "finite differences cannot resolve the slope here: at every step the \
                         difference is within the rounding noise of the values, and that noise \
                         exceeds the tolerance {tol:e}"
                    ),
                    Unresolved::NotConverged => "finite differences did not converge: no \
                         extrapolation agreed with its neighbors (a kink or a singularity at \
                         the point?)"
                        .to_string(),
                };
                failures.push(format!("coordinate {i}: {why}; gradient {}", grad[i]));
                continue;
            }
        };
        let scale = estimate.abs().max(1.0);
        let error = (grad[i] - estimate).abs() / scale;
        let passed = estimate.is_finite() && error <= tol;
        // Written so a NaN comparison counts as outside.
        let within_uncertainty = (grad[i] - estimate).abs() <= extrapolation_error;
        if !passed && within_uncertainty {
            failures.push(format!(
                "coordinate {i}: gradient {} is within the finite difference's own \
                 uncertainty ({estimate} +/- {extrapolation_error:e}), which is wider than the \
                 tolerance {tol:e}; rounding in the values limits how well the slope can be \
                 checked here",
                grad[i]
            ));
        } else if !passed {
            failures.push(format!(
                "coordinate {i}: gradient {} against finite difference {estimate} \
                 (error {error:e}, tolerance {tol:e}, extrapolation error {extrapolation_error:e})",
                grad[i]
            ));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "gradient check failed at {x:?}:\n{}",
            failures.join("\n")
        ))
    }
}

/// Ridders' extrapolation of central differences (after Numerical Recipes'
/// `dfridr`): a Neville tableau over steps `h0, h0 / 2, h0 / 4, ...`,
/// returning an estimate and its error, or why no estimate can be trusted.
///
/// `central(h)` returns the difference at step `h` and its rounding noise
/// (a couple of ulps of the values, over the step). The noise decides two things:
///
/// - If at every step the difference is within its noise and that noise
///   exceeds `tol`, the values say nothing about the slope (`1e16 + x`
///   rounds every probe to the same value), and the result is
///   [`Unresolved::Noise`]. If no step gives a finite difference at all, it
///   is [`Unresolved::NotFinite`].
/// - An entry is stable when its extrapolation error is within a tenth of
///   `tol`, or within a few times its own row's noise. Coarse steps that
///   both jump over a narrow feature agree exactly and look stable, but at
///   the wrong value, so the stable entry at the finest step is the anchor.
///   A stable entry is kept if it is within half of `tol` of the anchor, or
///   within the two entries' own uncertainties of each other, the anchor's
///   taken as at least four times its row's noise because extrapolation
///   amplifies noise. A clean coarse estimate that jumped over a feature has
///   a small uncertainty of its own, so it cannot get in on the anchor's
///   noise alone. The best of those kept wins. "Best" ranks by the larger of the extrapolation error and twice
///   the row's noise, so a noisy fine step that agreed with its neighbor by
///   chance does not win over a clean coarser one.
/// - With no stable entry at all, nothing has converged, and the result is
///   [`Unresolved::NotConverged`] rather than a best guess.
///
/// Unlike `dfridr` it does not stop at the first sign of divergence: the
/// starting step ignores the function's scale, so the first rows may be
/// useless. Every row is run, at 40 evaluations per coordinate.
fn ridders(
    mut central: impl FnMut(f64) -> (f64, f64),
    h0: f64,
    tol: f64,
) -> Result<(f64, f64), Unresolved> {
    const STEPS: usize = 20;
    const SHRINK: f64 = 2.0;
    const SHRINK2: f64 = SHRINK * SHRINK;
    let scale = |estimate: f64| estimate.abs().max(1.0);
    // table[j][i]: order-j extrapolation ending at step h0 / 2^i.
    let mut table = [[f64::NAN; STEPS]; STEPS];
    let mut noise = [f64::NAN; STEPS];
    // (row, estimate, extrapolation error) of every finite extrapolation.
    let mut entries = Vec::with_capacity(STEPS * STEPS / 2);
    let mut h = h0;
    (table[0][0], noise[0]) = central(h);
    for i in 1..STEPS {
        h /= SHRINK;
        (table[0][i], noise[i]) = central(h);
        let mut factor = SHRINK2;
        for j in 1..=i {
            table[j][i] = (table[j - 1][i] * factor - table[j - 1][i - 1]) / (factor - 1.0);
            factor *= SHRINK2;
            let error = (table[j][i] - table[j - 1][i])
                .abs()
                .max((table[j][i] - table[j - 1][i - 1]).abs());
            if table[j][i].is_finite() && error.is_finite() {
                entries.push((i, table[j][i], error));
            }
        }
    }
    if (0..STEPS).all(|i| !table[0][i].is_finite()) {
        return Err(Unresolved::NotFinite);
    }
    let blind = (0..STEPS).all(|i| {
        let (d, n) = (table[0][i], noise[i]);
        // A non-finite difference is no information either.
        !d.is_finite() || (d.abs() <= n && n > tol * scale(d))
    });
    if blind {
        return Err(Unresolved::Noise);
    }
    let rank = |&(i, _, error): &(usize, f64, f64)| error.max(2.0 * noise[i]);
    let best = |candidates: &mut dyn Iterator<Item = &(usize, f64, f64)>| {
        candidates
            .min_by(|a, b| rank(a).total_cmp(&rank(b)))
            .map_or((f64::NAN, f64::INFINITY), |e| (e.1, rank(e)))
    };
    let stable = |e: &&(usize, f64, f64)| {
        let &(i, estimate, error) = *e;
        error <= (0.1 * tol * scale(estimate)).max(4.0 * noise[i])
    };
    let Some(finest) = entries.iter().filter(stable).map(|e| e.0).max() else {
        return Err(Unresolved::NotConverged);
    };
    let (anchor, anchor_rank) = best(&mut entries.iter().filter(stable).filter(|e| e.0 == finest));
    let agrees = |e: &&(usize, f64, f64)| {
        let band = (0.5 * tol * scale(anchor)).max(anchor_rank.max(4.0 * noise[finest]) + rank(e));
        (e.1 - anchor).abs() <= band
    };
    Ok(best(&mut entries.iter().filter(stable).filter(agrees)))
}

/// Why [`ridders`] could not give an estimate.
enum Unresolved {
    /// No step gave a finite difference.
    NotFinite,
    /// Every difference was within the values' rounding noise, which
    /// exceeded the tolerance.
    Noise,
    /// No extrapolation was stable.
    NotConverged,
}

#[cfg(test)]
mod tests;
