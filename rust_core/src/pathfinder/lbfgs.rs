//! Limited-memory BFGS with a line search satisfying the strong Wolfe
//! conditions, minimizing `f = -log p`.
//!
//! The iteration and its stopping rules follow Stan's `BFGSMinimizer`
//! (`stan/optimization/bfgs.hpp`), which Stan's Pathfinder runs: the first
//! step, and the step after a failed line search, go down the negative
//! gradient with a trial step of `init_alpha`; later steps use the two-loop
//! recursion (Nocedal and Wright, *Numerical Optimization*, 2nd ed.,
//! Algorithm 7.4) with a trial step of 1. A line search that fails along a
//! quasi-Newton direction is retried once along the negative gradient with
//! the history cleared, as Stan does, and a second failure ends the run.
//!
//! The line search is Nocedal and Wright's Algorithm 3.5 with the `zoom` of
//! Algorithm 3.6, using safeguarded cubic interpolation. A trial point where
//! the density or gradient is not finite is treated as too far: the step is
//! cut back toward the last good one.

/// A function evaluation for L-BFGS. `Ok(Some(f))` is a finite objective with
/// a finite gradient written to the slice; `Ok(None)` is a point outside the
/// support (a non-finite density or gradient); `Err` is an evaluation failure,
/// which ends the run.
pub(crate) type Evaluation = Result<Option<f64>, String>;

/// Why L-BFGS stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LbfgsTermination {
    /// The objective changed by less than `tol_obj`.
    AbsoluteObjective,
    /// The objective changed by less than `tol_rel_obj` machine epsilons,
    /// relative to its size.
    RelativeObjective,
    /// The gradient norm fell below `tol_grad`.
    AbsoluteGradient,
    /// `g' H g`, scaled by the objective, fell below `tol_rel_grad` machine
    /// epsilons.
    RelativeGradient,
    /// The step was shorter than `tol_param`.
    Parameter,
    /// `max_lbfgs_iters` iterations ran.
    MaxIterations,
    /// No step satisfying the Wolfe conditions was found, even along the
    /// negative gradient.
    LineSearchFailed,
}

impl LbfgsTermination {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AbsoluteObjective => "absolute_objective",
            Self::RelativeObjective => "relative_objective",
            Self::AbsoluteGradient => "absolute_gradient",
            Self::RelativeGradient => "relative_gradient",
            Self::Parameter => "parameter",
            Self::MaxIterations => "max_iterations",
            Self::LineSearchFailed => "line_search_failed",
        }
    }

    /// Whether this is a convergence test rather than a failure or the
    /// iteration limit.
    pub fn converged(self) -> bool {
        !matches!(self, Self::MaxIterations | Self::LineSearchFailed)
    }
}

/// Settings for [`Lbfgs`]; the defaults the caller passes are Stan's.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LbfgsOptions {
    pub history_size: usize,
    pub max_iterations: usize,
    pub init_alpha: f64,
    pub tol_obj: f64,
    pub tol_rel_obj: f64,
    pub tol_grad: f64,
    pub tol_rel_grad: f64,
    pub tol_param: f64,
}

/// Sufficient decrease constant of the Wolfe conditions (Stan's `c1`).
pub(crate) const C1: f64 = 1e-4;
/// Curvature constant of the strong Wolfe conditions (Stan's `c2`).
pub(crate) const C2: f64 = 0.9;
/// Trial points one line search may evaluate (Stan allows 20 iterations and
/// up to 10 restarts after a failed evaluation).
const MAX_LINE_SEARCH_EVALUATIONS: usize = 40;
/// The line search stops when successive steps, or the ends of its
/// bracket, are closer than this (Stan's `minAlpha`).
pub(crate) const MIN_STEP: f64 = 1e-12;
/// Steps grow by this factor while the line search looks for a bracket.
const EXPANSION: f64 = 4.0;

/// An L-BFGS minimizer of `f = -log p`, stepped one iteration at a time so
/// Pathfinder can build an approximation after each iteration.
pub(crate) struct Lbfgs {
    options: LbfgsOptions,
    /// Current point, objective, and gradient of the objective.
    pub x: Vec<f64>,
    pub f: f64,
    pub g: Vec<f64>,
    /// Accepted `(s, y)` pairs, oldest first, at most `history_size`.
    history: Vec<(Vec<f64>, Vec<f64>)>,
    /// Iterations that moved the point.
    pub iterations: usize,
    /// Calls to the evaluation function, failed ones included.
    pub evaluations: usize,
    /// The point a line search last evaluated; after a move, the previous
    /// point.
    other_x: Vec<f64>,
    other_g: Vec<f64>,
}

/// One point along a search direction.
#[derive(Clone, Copy, Debug)]
struct Trial {
    step: f64,
    f: f64,
    slope: f64,
}

impl Lbfgs {
    /// Start at `x`, whose objective `f` and gradient `g` the caller has
    /// already evaluated and found finite.
    pub fn new(options: LbfgsOptions, x: Vec<f64>, f: f64, g: Vec<f64>) -> Self {
        let n = x.len();
        Self {
            options,
            x,
            f,
            g,
            history: Vec::new(),
            iterations: 0,
            evaluations: 0,
            other_x: vec![0.0; n],
            other_g: vec![0.0; n],
        }
    }

    /// `-H g` by the two-loop recursion over the accepted history, with the
    /// initial inverse Hessian scaled by `s'y / y'y` of the newest pair.
    fn direction(&self) -> Vec<f64> {
        let mut q: Vec<f64> = self.g.clone();
        let m = self.history.len();
        let mut alphas = vec![0.0; m];
        for (i, (s, y)) in self.history.iter().enumerate().rev() {
            let alpha = dot(s, &q) / dot(y, s);
            axpy(-alpha, y, &mut q);
            alphas[i] = alpha;
        }
        if let Some((s, y)) = self.history.last() {
            let scale = dot(s, y) / dot(y, y);
            q.iter_mut().for_each(|v| *v *= scale);
        }
        for (i, (s, y)) in self.history.iter().enumerate() {
            let beta = dot(y, &q) / dot(y, s);
            axpy(alphas[i] - beta, s, &mut q);
        }
        q.iter_mut().for_each(|v| *v = -*v);
        q
    }

    /// Run one iteration. `Ok(None)` means it moved and no stopping rule
    /// fired; `Ok(Some(reason))` means it stopped, having moved unless the
    /// reason is [`LbfgsTermination::LineSearchFailed`].
    pub fn step(
        &mut self,
        evaluate: &mut impl FnMut(&[f64], &mut [f64]) -> Evaluation,
    ) -> Result<Option<LbfgsTermination>, String> {
        // A start that is already stationary has no descent direction; that
        // is convergence, not a failed line search.
        if self.iterations == 0 && norm(&self.g) <= self.options.tol_grad {
            return Ok(Some(LbfgsTermination::AbsoluteGradient));
        }
        let mut reset = self.history.is_empty();
        loop {
            let (direction, initial_step) = if reset {
                (self.g.iter().map(|v| -v).collect(), self.options.init_alpha)
            } else {
                (self.direction(), 1.0)
            };
            let slope = dot(&self.g, &direction);
            let usable = slope < 0.0 && slope.is_finite();
            let accepted = if usable {
                self.line_search(&direction, slope, initial_step, evaluate)?
            } else {
                None
            };
            match accepted {
                Some(f_new) => {
                    // The accepted point is in `other_*`; swap it in, leaving
                    // the previous point there.
                    std::mem::swap(&mut self.x, &mut self.other_x);
                    std::mem::swap(&mut self.g, &mut self.other_g);
                    let f_prev = std::mem::replace(&mut self.f, f_new);
                    self.iterations += 1;
                    return Ok(self.accept(f_prev));
                }
                None if reset => return Ok(Some(LbfgsTermination::LineSearchFailed)),
                None => {
                    // Not a descent direction, or no acceptable step along
                    // it: start over along the gradient, as Stan does.
                    self.history.clear();
                    reset = true;
                }
            }
        }
    }

    /// Evaluate the point `step` along `direction` into `other_*`.
    fn trial(
        &mut self,
        step: f64,
        direction: &[f64],
        evaluate: &mut impl FnMut(&[f64], &mut [f64]) -> Evaluation,
    ) -> Result<Option<Trial>, String> {
        for ((out, x), d) in self.other_x.iter_mut().zip(&self.x).zip(direction) {
            *out = x + step * d;
        }
        self.evaluations += 1;
        Ok(evaluate(&self.other_x, &mut self.other_g)?.map(|f| Trial {
            step,
            f,
            slope: dot(&self.other_g, direction),
        }))
    }

    /// Find a step satisfying the strong Wolfe conditions, leaving that
    /// point in `other_*` and returning its objective; `None` if none was
    /// found within the evaluation budget.
    fn line_search(
        &mut self,
        direction: &[f64],
        slope0: f64,
        initial_step: f64,
        evaluate: &mut impl FnMut(&[f64], &mut [f64]) -> Evaluation,
    ) -> Result<Option<f64>, String> {
        let f0 = self.f;
        let mut budget = MAX_LINE_SEARCH_EVALUATIONS;
        let mut previous = Trial {
            step: 0.0,
            f: f0,
            slope: slope0,
        };
        // The shortest step known to leave the support.
        let mut ceiling = f64::INFINITY;
        let mut step = initial_step;
        let mut first = true;
        while budget > 0 && step - previous.step >= MIN_STEP {
            budget -= 1;
            let Some(trial) = self.trial(step, direction, evaluate)? else {
                ceiling = step;
                step = previous.step + 0.5 * (step - previous.step);
                continue;
            };
            if trial.f > f0 + C1 * trial.step * slope0 || (!first && trial.f >= previous.f) {
                return self.zoom(previous, trial, f0, slope0, direction, budget, evaluate);
            }
            if trial.slope.abs() <= -C2 * slope0 {
                return Ok(Some(trial.f));
            }
            if trial.slope >= 0.0 {
                return self.zoom(trial, previous, f0, slope0, direction, budget, evaluate);
            }
            previous = trial;
            first = false;
            step = if ceiling.is_finite() {
                0.5 * (trial.step + ceiling)
            } else {
                trial.step * EXPANSION
            };
        }
        Ok(None)
    }

    /// Nocedal and Wright's `zoom`: `lo` satisfies sufficient decrease and
    /// has the lowest objective seen; the bracket between `lo` and `hi`
    /// contains a step satisfying the strong Wolfe conditions.
    #[allow(clippy::too_many_arguments)]
    fn zoom(
        &mut self,
        mut lo: Trial,
        mut hi: Trial,
        f0: f64,
        slope0: f64,
        direction: &[f64],
        mut budget: usize,
        evaluate: &mut impl FnMut(&[f64], &mut [f64]) -> Evaluation,
    ) -> Result<Option<f64>, String> {
        while budget > 0 && (hi.step - lo.step).abs() >= MIN_STEP {
            budget -= 1;
            let step = interpolate(lo, hi);
            let Some(trial) = self.trial(step, direction, evaluate)? else {
                hi = Trial {
                    step,
                    f: f64::INFINITY,
                    slope: f64::NAN,
                };
                continue;
            };
            if trial.f > f0 + C1 * step * slope0 || trial.f >= lo.f {
                hi = trial;
            } else {
                if trial.slope.abs() <= -C2 * slope0 {
                    return Ok(Some(trial.f));
                }
                if trial.slope * (hi.step - lo.step) >= 0.0 {
                    hi = lo;
                }
                lo = trial;
            }
        }
        Ok(None)
    }

    /// Record the move from the point now in `other_*` (objective `f_prev`)
    /// to the current point and apply the stopping rules in Stan's order.
    fn accept(&mut self, f_prev: f64) -> Option<LbfgsTermination> {
        let s: Vec<f64> = self
            .x
            .iter()
            .zip(&self.other_x)
            .map(|(a, b)| a - b)
            .collect();
        let y: Vec<f64> = self
            .g
            .iter()
            .zip(&self.other_g)
            .map(|(a, b)| a - b)
            .collect();
        let sy = dot(&s, &y);
        let step_norm = norm(&s);
        // Byrd, Lu, Nocedal and Zhu (1995), condition 3.9, with the epsilon
        // of the Pathfinder paper's Algorithm 6: keep the pair only when it
        // carries positive curvature.
        if sy.is_finite() && sy > f64::EPSILON * dot(&y, &y) {
            if self.history.len() == self.options.history_size {
                self.history.remove(0);
            }
            self.history.push((s, y));
        }
        let o = &self.options;
        let change = (f_prev - self.f).abs();
        if change < o.tol_obj {
            return Some(LbfgsTermination::AbsoluteObjective);
        }
        if norm(&self.g) < o.tol_grad {
            return Some(LbfgsTermination::AbsoluteGradient);
        }
        if step_norm < o.tol_param {
            return Some(LbfgsTermination::Parameter);
        }
        if self.iterations >= o.max_iterations {
            return Some(LbfgsTermination::MaxIterations);
        }
        let scale = f_prev.abs().max(self.f.abs()).max(1.0);
        if change / scale < o.tol_rel_obj * f64::EPSILON {
            return Some(LbfgsTermination::RelativeObjective);
        }
        let g_h_g = -dot(&self.direction(), &self.g);
        if g_h_g / self.f.abs().max(1.0) < o.tol_rel_grad * f64::EPSILON {
            return Some(LbfgsTermination::RelativeGradient);
        }
        None
    }
}

/// A trial step inside the bracket `[lo, hi]`: the minimizer of the cubic
/// matching both ends' values and slopes (Nocedal and Wright, eq. 3.59),
/// kept at least a tenth of the bracket from either end, or the midpoint when
/// the cubic is unusable.
fn interpolate(lo: Trial, hi: Trial) -> f64 {
    let (a, b) = (lo.step, hi.step);
    let width = b - a;
    let midpoint = a + 0.5 * width;
    if !(hi.f.is_finite() && hi.slope.is_finite()) {
        return midpoint;
    }
    let d1 = lo.slope + hi.slope - 3.0 * (lo.f - hi.f) / (a - b);
    let radicand = d1 * d1 - lo.slope * hi.slope;
    if radicand.is_nan() || radicand < 0.0 {
        return midpoint;
    }
    let d2 = width.signum() * radicand.sqrt();
    let step = b - width * (hi.slope + d2 - d1) / (hi.slope - lo.slope + 2.0 * d2);
    let (low, high) = if a < b { (a, b) } else { (b, a) };
    let margin = 0.1 * (high - low);
    if step.is_finite() {
        step.clamp(low + margin, high - margin)
    } else {
        midpoint
    }
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += alpha * x;
    }
}

pub(crate) fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> LbfgsOptions {
        LbfgsOptions {
            history_size: 5,
            max_iterations: 1000,
            init_alpha: 1e-3,
            tol_obj: 1e-12,
            tol_rel_obj: 1e4,
            tol_grad: 1e-8,
            tol_rel_grad: 1e7,
            tol_param: 1e-8,
        }
    }

    /// Rosenbrock's function, the usual hard case for a line search.
    fn rosenbrock(x: &[f64], g: &mut [f64]) -> Evaluation {
        let (a, b) = (x[0], x[1]);
        g[0] = -2.0 * (1.0 - a) - 400.0 * a * (b - a * a);
        g[1] = 200.0 * (b - a * a);
        Ok(Some((1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2)))
    }

    fn run(
        start: Vec<f64>,
        mut f: impl FnMut(&[f64], &mut [f64]) -> Evaluation,
    ) -> (Lbfgs, LbfgsTermination, Vec<Trial>) {
        let mut g = vec![0.0; start.len()];
        let f0 = f(&start, &mut g).unwrap().unwrap();
        let mut lbfgs = Lbfgs::new(options(), start, f0, g);
        let mut accepted = Vec::new();
        loop {
            let f_before = lbfgs.f;
            let x_before = lbfgs.x.clone();
            let g_before = lbfgs.g.clone();
            let iterations_before = lbfgs.iterations;
            let outcome = lbfgs.step(&mut f).unwrap();
            if lbfgs.iterations > iterations_before {
                // Every move satisfies the strong Wolfe conditions along the
                // move itself (the direction scaled by the step).
                let move_: Vec<f64> = lbfgs.x.iter().zip(&x_before).map(|(a, b)| a - b).collect();
                let slope0 = dot(&g_before, &move_);
                let slope1 = dot(&lbfgs.g, &move_);
                assert!(slope0 < 0.0);
                assert!(lbfgs.f <= f_before + C1 * slope0 + 1e-12 * f_before.abs());
                assert!(slope1.abs() <= -C2 * slope0 * (1.0 + 1e-9));
                accepted.push(Trial {
                    step: 1.0,
                    f: lbfgs.f,
                    slope: slope1,
                });
            }
            if let Some(reason) = outcome {
                return (lbfgs, reason, accepted);
            }
        }
    }

    #[test]
    fn minimizes_rosenbrock_with_strong_wolfe_steps() {
        let (lbfgs, reason, accepted) = run(vec![-1.2, 1.0], rosenbrock);
        assert!(reason.converged(), "{reason:?}");
        assert!((lbfgs.x[0] - 1.0).abs() < 1e-5, "{:?}", lbfgs.x);
        assert!((lbfgs.x[1] - 1.0).abs() < 1e-5, "{:?}", lbfgs.x);
        assert!(accepted.len() < 100, "{} iterations", accepted.len());
        // The objective never increases.
        assert!(accepted.windows(2).all(|w| w[1].f <= w[0].f));
    }

    #[test]
    fn minimizes_an_ill_conditioned_quadratic() {
        let scales: Vec<f64> = (0..50).map(|i| 10f64.powf(i as f64 / 49.0 * 4.0)).collect();
        let quadratic = |x: &[f64], g: &mut [f64]| -> Evaluation {
            let mut f = 0.0;
            for i in 0..x.len() {
                g[i] = scales[i] * (x[i] - 1.0);
                f += 0.5 * scales[i] * (x[i] - 1.0).powi(2);
            }
            Ok(Some(f))
        };
        let (lbfgs, reason, _) = run(vec![0.0; 50], quadratic);
        assert!(reason.converged(), "{reason:?}");
        // Stan's relative gradient rule measures the gradient through the
        // L-BFGS inverse Hessian estimate, which a 5-pair history keeps coarse
        // on a condition-1e4 problem; here it stops after 550 iterations at
        // f = 3.4e-8, so the flattest coordinates (curvature 1) are within
        // about sqrt(2 f) = 2.6e-4 of the minimum.
        assert!(
            lbfgs.f < 1e-7,
            "f {} after {} iterations, {reason:?}",
            lbfgs.f,
            lbfgs.iterations
        );
        assert!(
            lbfgs.x.iter().all(|x| (x - 1.0).abs() < 1e-3),
            "{:?}",
            lbfgs.x
        );
    }

    #[test]
    fn steps_back_from_points_outside_the_support() {
        // sqrt(1 + (x - 3)^2) truncated to x < 3.5. Far from 3 the slope
        // is almost constant, so the secant curvature is tiny and the
        // quasi-Newton step overshoots past 3.5; it must be cut back, not
        // fail.
        let mut outside = 0;
        let truncated = |x: &[f64], g: &mut [f64]| -> Evaluation {
            if x[0] >= 3.5 {
                outside += 1;
                return Ok(None);
            }
            let r = (1.0 + (x[0] - 3.0).powi(2)).sqrt();
            g[0] = (x[0] - 3.0) / r;
            Ok(Some(r - 1.0))
        };
        let (lbfgs, reason, _) = run(vec![-20.0], truncated);
        assert!(outside > 0, "no trial point left the support");
        assert!(reason.converged(), "{reason:?}");
        // The relative tolerances stop with f near 1e-10, |x - 3| near 1e-5.
        assert!((lbfgs.x[0] - 3.0).abs() < 1e-4, "{:?}", lbfgs.x);
    }

    #[test]
    fn a_stationary_start_has_converged() {
        let quadratic = |x: &[f64], g: &mut [f64]| -> Evaluation {
            g[0] = x[0] - 2.0;
            Ok(Some(0.5 * (x[0] - 2.0).powi(2)))
        };
        let (lbfgs, reason, accepted) = run(vec![2.0], quadratic);
        assert_eq!(reason, LbfgsTermination::AbsoluteGradient);
        assert_eq!((lbfgs.iterations, lbfgs.evaluations), (0, 0));
        assert!(accepted.is_empty());
    }

    #[test]
    fn reports_a_line_search_that_cannot_succeed() {
        // Every point but the start is outside the support.
        let nowhere = |x: &[f64], g: &mut [f64]| -> Evaluation {
            if x[0] != 1.0 {
                return Ok(None);
            }
            g[0] = 1.0;
            Ok(Some(0.0))
        };
        let (lbfgs, reason, accepted) = run(vec![1.0], nowhere);
        assert_eq!(reason, LbfgsTermination::LineSearchFailed);
        assert_eq!(lbfgs.iterations, 0);
        assert!(accepted.is_empty());
        assert!(lbfgs.evaluations <= MAX_LINE_SEARCH_EVALUATIONS);
    }

    #[test]
    fn evaluation_errors_propagate() {
        let mut calls = 0;
        let failing = |x: &[f64], g: &mut [f64]| -> Evaluation {
            calls += 1;
            if calls > 1 {
                return Err("backend unavailable".into());
            }
            g[0] = x[0];
            Ok(Some(0.5 * x[0] * x[0]))
        };
        let mut failing = failing;
        let mut g = vec![0.0];
        let f0 = failing(&[2.0], &mut g).unwrap().unwrap();
        let mut lbfgs = Lbfgs::new(options(), vec![2.0], f0, g);
        assert_eq!(lbfgs.step(&mut failing).unwrap_err(), "backend unavailable");
    }

    #[test]
    fn two_loop_recursion_inverts_a_quadratic_after_enough_pairs() {
        // On a quadratic with a full history the L-BFGS matrix maps each
        // stored y back onto its s (the secant condition on the newest pair).
        let a = [[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]];
        let quadratic = |x: &[f64], g: &mut [f64]| -> Evaluation {
            let mut f = 0.0;
            for i in 0..3 {
                g[i] = (0..3).map(|j| a[i][j] * x[j]).sum::<f64>() - 1.0;
                f += 0.5 * x[i] * (0..3).map(|j| a[i][j] * x[j]).sum::<f64>() - x[i];
            }
            Ok(Some(f))
        };
        let mut quadratic = quadratic;
        let mut g = vec![0.0; 3];
        let start = vec![3.0, -2.0, 1.0];
        let f0 = quadratic(&start, &mut g).unwrap().unwrap();
        let mut lbfgs = Lbfgs::new(options(), start, f0, g);
        lbfgs.step(&mut quadratic).unwrap();
        lbfgs.step(&mut quadratic).unwrap();
        let (s, y) = lbfgs.history.last().unwrap().clone();
        // Replace g by y: the direction is then -H y, which must be -s.
        let saved = std::mem::replace(&mut lbfgs.g, y);
        let d = lbfgs.direction();
        lbfgs.g = saved;
        for (di, si) in d.iter().zip(&s) {
            assert!((di + si).abs() < 1e-10 * (1.0 + si.abs()), "{d:?} vs {s:?}");
        }
    }
}
