//! The reverse-mode tape and its variables.
//!
//! Every recorded node is its value's partial derivatives with respect to
//! its parents, computed when the node is recorded (the "precomputed
//! gradient" node of Stan Math). A node is a span of a flat arena of parent
//! indices and partials: three growable arrays (span ends, parents,
//! partials), plus one of adjoints for the sweep. Recording a node pushes onto
//! them, and the reverse sweep walks them once, backwards, accumulating
//! `adjoint[parent] += adjoint[node] * partial`. Clearing the tape keeps their
//! capacity, so once a reused tape has seen its largest evaluation, a
//! gradient call allocates only the slice of input `Var`s it hands to the
//! model.

use super::real::Real;
use crate::numerics;
use std::cell::{RefCell, RefMut};
use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// The recorded nodes: node `i` has parents `parents[start..end]` with the
/// matching `partials`, where `end = ends[i]` and `start = ends[i - 1]` (0 for
/// the first node). Inputs are nodes with no parents.
#[derive(Default)]
struct Arena {
    ends: Vec<u32>,
    parents: Vec<u32>,
    partials: Vec<f64>,
}

impl Arena {
    fn clear(&mut self) {
        self.ends.clear();
        self.parents.clear();
        self.partials.clear();
    }

    /// Close the node whose parents were just pushed, returning its index.
    #[inline]
    fn finish_node(&mut self) -> u32 {
        let index = u32::try_from(self.ends.len()).expect(TOO_LARGE);
        let end = u32::try_from(self.parents.len()).expect(TOO_LARGE);
        self.ends.push(end);
        index
    }

    #[inline]
    fn push_edge(&mut self, parent: u32, partial: f64) {
        self.parents.push(parent);
        self.partials.push(partial);
    }
}

const TOO_LARGE: &str = "an ad tape holds at most 2^32 - 1 nodes and as many edges";

/// A node under construction with any number of parents. If recording stops
/// before [`finish`](Self::finish) (a panic in the caller's iterator, or a
/// `Var` from another tape), dropping it removes the edges already pushed,
/// so they cannot be attributed to the next node recorded.
struct OpenNode<'a> {
    arena: RefMut<'a, Arena>,
    start: usize,
}

impl<'a> OpenNode<'a> {
    fn new(arena: RefMut<'a, Arena>) -> Self {
        let start = arena.parents.len();
        Self { arena, start }
    }

    fn finish(mut self) -> u32 {
        let index = self.arena.finish_node();
        self.start = self.arena.parents.len();
        index
    }
}

impl Drop for OpenNode<'_> {
    fn drop(&mut self) {
        let start = self.start;
        self.arena.parents.truncate(start);
        self.arena.partials.truncate(start);
    }
}

/// The tape is only ever borrowed for the length of one record, except while
/// `from_parts_iter` consumes its iterator; this is the one way to collide.
const RECORDING_IN_ITER: &str =
    "cannot record onto a tape inside the iterator given to from_parts_iter for that tape";

/// A reverse-mode tape: the record of one evaluation, from which
/// [`gradient`](Tape::gradient) computes the gradient.
///
/// Keep one per chain (or per thread) and reuse it; each call clears it and
/// keeps its allocations. A tape is `Send` but not `Sync`, so it can be moved
/// to the thread that runs a chain but not shared between threads. The
/// [`Var`]s recorded on it borrow it, so they cannot outlive the call that
/// made them.
///
/// ```
/// use rustmc_core::ad::{Real, Tape};
///
/// fn rosenbrock<R: Real>(x: &[R]) -> R {
///     let a = x[0] * -1.0 + 1.0;
///     let b = x[1] - x[0] * x[0];
///     a * a + b * b * 100.0
/// }
///
/// let mut tape = Tape::new();
/// let mut grad = [0.0; 2];
/// let value = tape.gradient(&[1.0, 2.0], &mut grad, |x| rosenbrock(x));
/// assert_eq!(value, 100.0);
/// assert_eq!(grad, [-400.0, 200.0]);
/// ```
#[derive(Default)]
pub struct Tape {
    arena: RefCell<Arena>,
    adjoints: Vec<f64>,
}

impl fmt::Debug for Tape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let arena = self.arena.borrow();
        f.debug_struct("Tape")
            .field("nodes", &arena.ends.len())
            .field("edges", &arena.parents.len())
            .finish()
    }
}

impl Tape {
    /// An empty tape.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty tape with room for `nodes` nodes and `edges` parent links
    /// before it reallocates.
    pub fn with_capacity(nodes: usize, edges: usize) -> Self {
        Self {
            arena: RefCell::new(Arena {
                ends: Vec::with_capacity(nodes),
                parents: Vec::with_capacity(edges),
                partials: Vec::with_capacity(edges),
            }),
            adjoints: Vec::with_capacity(nodes),
        }
    }

    /// Forget every recorded node, keeping the allocations.
    pub fn clear(&mut self) {
        self.arena.get_mut().clear();
    }

    /// The number of nodes recorded since the last clear, inputs included.
    pub fn len(&self) -> usize {
        self.arena.borrow().ends.len()
    }

    /// Whether nothing has been recorded since the last clear.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The address and capacity of the node, edge and adjoint buffers, for
    /// the tests that check a reused tape stops allocating: an unchanged
    /// address and capacity means the buffer was not replaced.
    #[cfg(test)]
    pub(super) fn buffers(&self) -> [(usize, usize); 4] {
        let arena = self.arena.borrow();
        [
            (arena.ends.as_ptr() as usize, arena.ends.capacity()),
            (arena.parents.as_ptr() as usize, arena.parents.capacity()),
            (arena.partials.as_ptr() as usize, arena.partials.capacity()),
            (self.adjoints.as_ptr() as usize, self.adjoints.capacity()),
        ]
    }

    /// Evaluate `f` at `x`, write its gradient into `grad`, and return its
    /// value.
    ///
    /// `f` receives one [`Var`] per element of `x`. The tape is cleared first,
    /// so it can be reused call after call without reallocating. If `f`
    /// returns a constant, the gradient is zero.
    ///
    /// A non-finite value or partial is propagated, not checked: a NaN
    /// partial anywhere on a path to the result makes the affected gradient
    /// elements NaN. Paths whose adjoint is exactly zero are skipped, so a
    /// NaN partial on a branch that does not reach the result (or reaches it
    /// with weight zero) does not leak into the gradient.
    ///
    /// # Panics
    ///
    /// If `grad` and `x` differ in length, if `f` returns a `Var` recorded on
    /// another tape, or if the tape outgrows 2^32 - 1 nodes or edges.
    pub fn gradient<F>(&mut self, x: &[f64], grad: &mut [f64], f: F) -> f64
    where
        F: for<'t> FnOnce(&[Var<'t>]) -> Var<'t>,
    {
        assert_eq!(
            x.len(),
            grad.len(),
            "the gradient needs one element per input"
        );
        let (value, output) = self.record(x, f);
        self.sweep(output, grad);
        value
    }

    /// Evaluate `f` at `x` on this tape and return its value, without the
    /// reverse sweep. The finite-difference checker uses it.
    pub(crate) fn value<F>(&mut self, x: &[f64], f: F) -> f64
    where
        F: for<'t> FnOnce(&[Var<'t>]) -> Var<'t>,
    {
        self.record(x, f).0
    }

    /// Clear, record `f` at `x`, and return its value and output node (`None`
    /// for a constant result).
    fn record<F>(&mut self, x: &[f64], f: F) -> (f64, Option<u32>)
    where
        F: for<'t> FnOnce(&[Var<'t>]) -> Var<'t>,
    {
        self.clear();
        {
            let arena = self.arena.get_mut();
            for _ in 0..x.len() {
                arena.finish_node();
            }
        }
        // One allocation per call. Keeping this buffer in the tape would
        // need a `Var<'static>` element type, whose `&'static Tape` would make
        // the tape itself `!Send`.
        let tape: &Tape = self;
        let inputs: Vec<Var<'_>> = x
            .iter()
            .enumerate()
            .map(|(i, &value)| Var {
                index: i as u32,
                value,
                tape: Some(tape),
            })
            .collect();
        let output = f(&inputs);
        let result = match output.tape {
            None => (output.value, None),
            Some(owner) => {
                assert!(
                    std::ptr::eq(owner, tape),
                    "the function returned a Var recorded on a different tape"
                );
                (output.value, Some(output.index))
            }
        };
        result
    }

    /// The reverse sweep from `output`, writing the inputs' adjoints to
    /// `grad`.
    fn sweep(&mut self, output: Option<u32>, grad: &mut [f64]) {
        let Some(output) = output else {
            grad.fill(0.0);
            return;
        };
        let arena = self.arena.get_mut();
        let nodes = output as usize + 1;
        let adjoints = &mut self.adjoints;
        adjoints.clear();
        adjoints.resize(nodes, 0.0);
        adjoints[output as usize] = 1.0;
        // Nodes recorded after the output cannot reach it, so the walk starts
        // at the output and only its own span and those before it are read.
        let mut end = arena.ends[output as usize] as usize;
        for node in (0..nodes).rev() {
            let start = if node == 0 {
                0
            } else {
                arena.ends[node - 1] as usize
            };
            let adjoint = adjoints[node];
            if adjoint != 0.0 {
                let parents = &arena.parents[start..end];
                let partials = &arena.partials[start..end];
                for (&parent, &partial) in parents.iter().zip(partials) {
                    adjoints[parent as usize] += adjoint * partial;
                }
            }
            end = start;
        }
        let inputs = grad.len().min(nodes);
        grad[..inputs].copy_from_slice(&adjoints[..inputs]);
        // Inputs after the output's index cannot have influenced it.
        grad[inputs..].fill(0.0);
    }

    #[inline]
    fn push1(&self, value: f64, a: u32, da: f64) -> Var<'_> {
        let mut arena = self.arena.try_borrow_mut().expect(RECORDING_IN_ITER);
        arena.push_edge(a, da);
        let index = arena.finish_node();
        Var {
            index,
            value,
            tape: Some(self),
        }
    }

    #[inline]
    fn push2(&self, value: f64, a: u32, da: f64, b: u32, db: f64) -> Var<'_> {
        let mut arena = self.arena.try_borrow_mut().expect(RECORDING_IN_ITER);
        arena.push_edge(a, da);
        arena.push_edge(b, db);
        let index = arena.finish_node();
        Var {
            index,
            value,
            tape: Some(self),
        }
    }
}

/// A scalar recorded on a [`Tape`]: a node index, its value, and the tape.
///
/// `Var` is `Copy` and implements [`Real`], so generic model code runs on it
/// unchanged. A `Var` made with [`Real::from_f64`] is a constant that belongs
/// to no tape and records nothing; arithmetic between constants stays
/// constant, and arithmetic with a recorded `Var` records one node.
#[derive(Clone, Copy)]
pub struct Var<'t> {
    index: u32,
    value: f64,
    tape: Option<&'t Tape>,
}

impl fmt::Debug for Var<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.tape {
            Some(_) => write!(f, "Var({} @ node {})", self.value, self.index),
            None => write!(f, "Var({} constant)", self.value),
        }
    }
}

impl<'t> Var<'t> {
    #[inline]
    fn constant(value: f64) -> Self {
        Var {
            index: 0,
            value,
            tape: None,
        }
    }

    /// Whether this is a constant rather than a recorded node.
    pub fn is_constant(self) -> bool {
        self.tape.is_none()
    }

    /// A function of one argument with value `value` and derivative `d`.
    #[inline]
    fn unary(self, value: f64, d: f64) -> Self {
        match self.tape {
            None => Var::constant(value),
            Some(tape) => tape.push1(value, self.index, d),
        }
    }

    /// A function of two arguments with value `value` and partials `da`
    /// and `db`.
    #[inline]
    fn binary(self, other: Self, value: f64, da: f64, db: f64) -> Self {
        match (self.tape, other.tape) {
            (None, None) => Var::constant(value),
            (Some(tape), None) => tape.push1(value, self.index, da),
            (None, Some(tape)) => tape.push1(value, other.index, db),
            (Some(tape), Some(other_tape)) => {
                assert_same_tape(tape, other_tape);
                tape.push2(value, self.index, da, other.index, db)
            }
        }
    }
}

#[inline]
fn assert_same_tape(a: &Tape, b: &Tape) {
    assert!(
        std::ptr::eq(a, b),
        "cannot combine Vars recorded on different tapes"
    );
}

impl<'t> Real for Var<'t> {
    #[inline]
    fn from_f64(value: f64) -> Self {
        Var::constant(value)
    }

    #[inline]
    fn value(self) -> f64 {
        self.value
    }

    fn from_parts(value: f64, inputs: &[Self], partials: &[f64]) -> Self {
        assert_eq!(
            inputs.len(),
            partials.len(),
            "from_parts needs one partial per input"
        );
        let Some(first) = inputs.iter().position(|x| x.tape.is_some()) else {
            return Var::constant(value);
        };
        let tape = inputs[first].tape.expect("found above");
        let mut node = OpenNode::new(tape.arena.try_borrow_mut().expect(RECORDING_IN_ITER));
        // Constants record no edge, so they are not reserved for.
        let remaining = inputs[first..].iter().filter(|x| x.tape.is_some()).count();
        node.arena.parents.reserve(remaining);
        node.arena.partials.reserve(remaining);
        for (x, &partial) in inputs[first..].iter().zip(&partials[first..]) {
            if let Some(owner) = x.tape {
                assert_same_tape(tape, owner);
                node.arena.push_edge(x.index, partial);
            }
        }
        let index = node.finish();
        Var {
            index,
            value,
            tape: Some(tape),
        }
    }

    fn from_parts_iter<I>(value: f64, parts: I) -> Self
    where
        I: IntoIterator<Item = (Self, f64)>,
    {
        let mut parts = parts.into_iter();
        // The tape is the first recorded input's; constants before it are
        // skipped without borrowing anything.
        let (tape, first) = loop {
            match parts.next() {
                None => return Var::constant(value),
                Some((x, partial)) => {
                    if let Some(tape) = x.tape {
                        break (tape, (x.index, partial));
                    }
                }
            }
        };
        let mut node = OpenNode::new(tape.arena.try_borrow_mut().expect(RECORDING_IN_ITER));
        // No reserve from the size hint: it counts constants too, which record
        // no edge, and reserving for them can double a reused tape's buffers
        // for good. The arrays grow as edges are pushed.
        node.arena.push_edge(first.0, first.1);
        for (x, partial) in parts {
            if let Some(owner) = x.tape {
                assert_same_tape(tape, owner);
                node.arena.push_edge(x.index, partial);
            }
        }
        let index = node.finish();
        Var {
            index,
            value,
            tape: Some(tape),
        }
    }

    #[inline]
    fn exp(self) -> Self {
        let v = self.value.exp();
        self.unary(v, v)
    }

    #[inline]
    fn ln(self) -> Self {
        self.unary(self.value.ln(), 1.0 / self.value)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        self.unary(self.value.ln_1p(), 1.0 / (1.0 + self.value))
    }

    #[inline]
    fn exp_m1(self) -> Self {
        self.unary(self.value.exp_m1(), self.value.exp())
    }

    #[inline]
    fn sqrt(self) -> Self {
        let v = self.value.sqrt();
        self.unary(v, 0.5 / v)
    }

    #[inline]
    fn abs(self) -> Self {
        let x = self.value;
        let d = if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else if x == 0.0 {
            0.0
        } else {
            f64::NAN
        };
        self.unary(x.abs(), d)
    }

    fn powf(self, exponent: Self) -> Self {
        let (a, b) = (self.value, exponent.value);
        let v = a.powf(b);
        // `pow_adjoints` with a unit adjoint is the local derivative pair,
        // rescued where `b a^(b-1)` or `a^b ln a` leaves the exponent range
        // although the derivative itself does not (`a = 1e-310, b = 1e-10`).
        // Its exponent partial is NaN for a negative base, so a constant
        // exponent records only the base partial and cannot leak it.
        match (self.tape, exponent.tape) {
            (None, None) => Var::constant(v),
            (Some(_), None) => self.unary(v, numerics::pow_adjoints(1.0, a, b, v).0),
            _ => {
                let (da, db) = numerics::pow_adjoints(1.0, a, b, v);
                self.binary(exponent, v, da, db)
            }
        }
    }

    #[inline]
    fn powi(self, n: i32) -> Self {
        let x = self.value;
        let value = x.powi(n);
        let power = match n {
            0 => 0.0,
            // n - 1 would overflow; the exponent is exact as an f64.
            i32::MIN => x.powf(f64::from(n) - 1.0),
            _ => x.powi(n - 1),
        };
        // x^(n-1) can leave the range on its own (a negative power is formed
        // as the reciprocal of a positive one, which can overflow) while the
        // derivative does not: at x = 2, n = -1023 it is a normal number.
        // x^n can do the same (at n = -1024 both come out 0), so the power is
        // formed again with `powf`, which does not take the reciprocal. That
        // still gives 0 when x^(n-1) is below the smallest subnormal although
        // n x^(n-1) is not: at x = 2^215, n = -4 the derivative -2^-1073 comes
        // out 0.
        let rescue = (power == 0.0 || power.is_infinite()) && x != 0.0;
        let d = if n == 0 {
            0.0
        } else if rescue {
            f64::from(n) * x.powf(f64::from(n) - 1.0)
        } else {
            f64::from(n) * power
        };
        self.unary(value, d)
    }

    #[inline]
    fn sin(self) -> Self {
        self.unary(self.value.sin(), self.value.cos())
    }

    #[inline]
    fn cos(self) -> Self {
        self.unary(self.value.cos(), -self.value.sin())
    }

    #[inline]
    fn tanh(self) -> Self {
        self.unary(self.value.tanh(), numerics::tanh_slope(self.value))
    }

    #[inline]
    fn sigmoid(self) -> Self {
        let x = self.value;
        self.unary(
            numerics::stable_sigmoid(x),
            numerics::stable_sigmoid_derivative(x),
        )
    }

    #[inline]
    fn log_sigmoid(self) -> Self {
        let x = self.value;
        self.unary(-numerics::softplus(-x), numerics::stable_sigmoid(-x))
    }

    #[inline]
    fn softplus(self) -> Self {
        let x = self.value;
        self.unary(numerics::softplus(x), numerics::stable_sigmoid(x))
    }

    #[inline]
    fn ln_gamma(self) -> Self {
        let x = self.value;
        // `ln_gamma` reports +inf for x <= 0, where it has no slope; digamma
        // has finite values at negative non-integers that do not belong here.
        let slope = if x > 0.0 {
            numerics::digamma(x)
        } else {
            f64::NAN
        };
        self.unary(numerics::ln_gamma(x), slope)
    }

    #[inline]
    fn digamma(self) -> Self {
        let x = self.value;
        self.unary(numerics::digamma(x), numerics::trigamma(x))
    }

    #[inline]
    fn erf(self) -> Self {
        let x = self.value;
        self.unary(numerics::erf(x), numerics::erf_derivative(x))
    }

    #[inline]
    fn erfc(self) -> Self {
        let x = self.value;
        self.unary(numerics::erfc(x), -numerics::erf_derivative(x))
    }

    #[inline]
    fn std_normal_cdf(self) -> Self {
        let x = self.value;
        self.unary(numerics::std_normal_cdf(x), numerics::std_normal_pdf(x))
    }

    #[inline]
    fn std_normal_log_cdf(self) -> Self {
        let x = self.value;
        self.unary(
            numerics::std_normal_log_cdf(x),
            numerics::std_normal_log_cdf_derivative(x),
        )
    }

    fn log_sum_exp(xs: &[Self]) -> Self {
        let (value, max, sum) = numerics::log_sum_exp_parts(xs.iter().map(|x| x.value));
        let weight = |x: f64| -> f64 {
            if max == f64::INFINITY {
                // A convention: the weight is shared equally among the
                // infinite entries, the limit along an equal approach.
                if x == f64::INFINITY {
                    1.0 / sum
                } else {
                    0.0
                }
            } else if max == f64::NEG_INFINITY {
                // A convention: equal weights, the limit along an equal
                // approach to -inf, and slope 1 for a single entry, where
                // log-sum-exp is the identity.
                1.0 / xs.len() as f64
            } else {
                // `exp(x - max) / sum` rather than `exp(x - value)`, whose
                // argument carries the rounding of `value`. NaN stays NaN.
                (x - max).exp() / sum
            }
        };
        Self::from_parts_iter(value, xs.iter().map(|&x| (x, weight(x.value))))
    }

    #[inline]
    fn max(self, other: Self) -> Self {
        if self.value >= other.value || other.value.is_nan() {
            self
        } else {
            other
        }
    }

    #[inline]
    fn min(self, other: Self) -> Self {
        if self.value <= other.value || other.value.is_nan() {
            self
        } else {
            other
        }
    }
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

impl<'t> Add for Var<'t> {
    type Output = Var<'t>;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.binary(rhs, self.value + rhs.value, 1.0, 1.0)
    }
}

impl<'t> Sub for Var<'t> {
    type Output = Var<'t>;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.binary(rhs, self.value - rhs.value, 1.0, -1.0)
    }
}

impl<'t> Mul for Var<'t> {
    type Output = Var<'t>;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.binary(rhs, self.value * rhs.value, rhs.value, self.value)
    }
}

impl<'t> Div for Var<'t> {
    type Output = Var<'t>;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let (a, b) = (self.value, rhs.value);
        self.binary(
            rhs,
            a / b,
            1.0 / b,
            numerics::div_denominator_derivative(a, b),
        )
    }
}

impl<'t> Neg for Var<'t> {
    type Output = Var<'t>;
    #[inline]
    fn neg(self) -> Self {
        self.unary(-self.value, -1.0)
    }
}

impl<'t> Add<f64> for Var<'t> {
    type Output = Var<'t>;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        self.unary(self.value + rhs, 1.0)
    }
}

impl<'t> Sub<f64> for Var<'t> {
    type Output = Var<'t>;
    #[inline]
    fn sub(self, rhs: f64) -> Self {
        self.unary(self.value - rhs, 1.0)
    }
}

impl<'t> Mul<f64> for Var<'t> {
    type Output = Var<'t>;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        self.unary(self.value * rhs, rhs)
    }
}

impl<'t> Div<f64> for Var<'t> {
    type Output = Var<'t>;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        self.unary(self.value / rhs, 1.0 / rhs)
    }
}

impl<'t> Add<Var<'t>> for f64 {
    type Output = Var<'t>;
    #[inline]
    fn add(self, rhs: Var<'t>) -> Var<'t> {
        rhs.unary(self + rhs.value, 1.0)
    }
}

impl<'t> Sub<Var<'t>> for f64 {
    type Output = Var<'t>;
    #[inline]
    fn sub(self, rhs: Var<'t>) -> Var<'t> {
        rhs.unary(self - rhs.value, -1.0)
    }
}

impl<'t> Mul<Var<'t>> for f64 {
    type Output = Var<'t>;
    #[inline]
    fn mul(self, rhs: Var<'t>) -> Var<'t> {
        rhs.unary(self * rhs.value, self)
    }
}

impl<'t> Div<Var<'t>> for f64 {
    type Output = Var<'t>;
    #[inline]
    fn div(self, rhs: Var<'t>) -> Var<'t> {
        let b = rhs.value;
        rhs.unary(self / b, numerics::div_denominator_derivative(self, b))
    }
}

macro_rules! assign_ops {
    ($($trait:ident $method:ident $op:tt),*) => {$(
        impl<'t> $trait for Var<'t> {
            #[inline]
            fn $method(&mut self, rhs: Self) {
                *self = *self $op rhs;
            }
        }
        impl<'t> $trait<f64> for Var<'t> {
            #[inline]
            fn $method(&mut self, rhs: f64) {
                *self = *self $op rhs;
            }
        }
    )*};
}

assign_ops!(AddAssign add_assign +, SubAssign sub_assign -, MulAssign mul_assign *, DivAssign div_assign /);

impl PartialEq for Var<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl PartialOrd for Var<'_> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.value.partial_cmp(&other.value)
    }
}

impl PartialEq<f64> for Var<'_> {
    #[inline]
    fn eq(&self, other: &f64) -> bool {
        self.value == *other
    }
}

impl PartialOrd<f64> for Var<'_> {
    #[inline]
    fn partial_cmp(&self, other: &f64) -> Option<std::cmp::Ordering> {
        self.value.partial_cmp(other)
    }
}

impl PartialEq<Var<'_>> for f64 {
    #[inline]
    fn eq(&self, other: &Var<'_>) -> bool {
        *self == other.value
    }
}

impl PartialOrd<Var<'_>> for f64 {
    #[inline]
    fn partial_cmp(&self, other: &Var<'_>) -> Option<std::cmp::Ordering> {
        self.partial_cmp(&other.value)
    }
}
