//! Parameter declarations: constrained transforms and their log Jacobians.

use crate::ad::{self, Real};
use std::ops::Range;

/// The kind, size and bounds of one declared parameter.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Kind {
    Real,
    Positive,
    Lower(f64),
    Upper(f64),
    Bounded(f64, f64),
    Vector(usize),
    PositiveVector(usize),
    BoundedVector(usize, f64, f64),
    Ordered(usize),
    PositiveOrdered(usize),
}

impl Kind {
    fn unconstrained_len(&self) -> usize {
        match *self {
            Kind::Real | Kind::Positive | Kind::Lower(_) | Kind::Upper(_) | Kind::Bounded(..) => 1,
            Kind::Vector(n)
            | Kind::PositiveVector(n)
            | Kind::BoundedVector(n, ..)
            | Kind::Ordered(n)
            | Kind::PositiveOrdered(n) => n,
        }
    }

    fn shape(&self) -> Vec<usize> {
        match *self {
            Kind::Real | Kind::Positive | Kind::Lower(_) | Kind::Upper(_) | Kind::Bounded(..) => {
                vec![]
            }
            Kind::Vector(n)
            | Kind::PositiveVector(n)
            | Kind::BoundedVector(n, ..)
            | Kind::Ordered(n)
            | Kind::PositiveOrdered(n) => vec![n],
        }
    }

    fn validate(&self) -> Result<(), String> {
        let finite = |bound: f64, which: &str| {
            if bound.is_finite() {
                Ok(())
            } else {
                Err(format!("the {which} bound {bound} is not finite"))
            }
        };
        match *self {
            Kind::Lower(lo) => finite(lo, "lower"),
            Kind::Upper(hi) => finite(hi, "upper"),
            Kind::Bounded(lo, hi) | Kind::BoundedVector(_, lo, hi) => {
                finite(lo, "lower")?;
                finite(hi, "upper")?;
                if lo >= hi {
                    Err(format!(
                        "the lower bound {lo} is not below the upper bound {hi}"
                    ))
                } else if !(hi - lo).is_finite() {
                    Err(format!("the width of ({lo}, {hi}) overflows"))
                } else {
                    Ok(())
                }
            }
            _ => Ok(()),
        }
    }
}

/// One declared parameter: its name, its constrained shape, and where its
/// coordinates sit in the unconstrained position.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamSpec {
    name: String,
    kind: Kind,
    start: usize,
}

impl ParamSpec {
    /// The name it was declared with.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The constrained shape: `[]` for a scalar, `[n]` for a vector.
    pub fn shape(&self) -> Vec<usize> {
        self.kind.shape()
    }

    /// The number of constrained values (the product of the shape).
    pub fn constrained_len(&self) -> usize {
        self.kind.shape().iter().product()
    }

    /// The indices of its coordinates in the unconstrained position.
    pub fn unconstrained_range(&self) -> Range<usize> {
        self.start..self.start + self.kind.unconstrained_len()
    }

    /// Names of the unconstrained coordinates, in the graph models' style:
    /// `name` for a scalar, `name[i]` otherwise.
    pub(crate) fn coordinate_names(&self) -> Vec<String> {
        if self.kind.shape().is_empty() {
            vec![self.name.clone()]
        } else {
            (0..self.kind.unconstrained_len())
                .map(|i| format!("{}[{i}]", self.name))
                .collect()
        }
    }

    /// Names of the constrained elements: `name` or `name[i]`.
    pub(crate) fn element_names(&self) -> Vec<String> {
        match self.kind.shape().as_slice() {
            [] => vec![self.name.clone()],
            [n] => (0..*n).map(|i| format!("{}[{i}]", self.name)).collect(),
            _ => unreachable!("shapes have at most one dimension"),
        }
    }

    /// The unconstrained coordinates of the constrained `values`: the inverse
    /// of the transform.
    pub(crate) fn unconstrain(&self, values: &[f64]) -> Result<Vec<f64>, String> {
        let expected = self.constrained_len();
        let name = &self.name;
        if values.len() != expected {
            return Err(format!(
                "parameter `{name}` needs {expected} values, got {}",
                values.len()
            ));
        }
        if let Some(bad) = values.iter().find(|v| !v.is_finite()) {
            return Err(format!("parameter `{name}` has a non-finite value {bad}"));
        }
        let outside = |what: &str| Err(format!("parameter `{name}`: {what}"));
        let y = self.unconstrain_kind(values, &outside)?;
        if y.iter().any(|v| !v.is_finite()) {
            return outside(
                "a value is too far from its bound or its neighbor for its unconstrained \
                 coordinate to be finite",
            );
        }
        Ok(y)
    }

    fn unconstrain_kind(
        &self,
        values: &[f64],
        outside: &dyn Fn(&str) -> Result<Vec<f64>, String>,
    ) -> Result<Vec<f64>, String> {
        match self.kind {
            Kind::Real | Kind::Vector(_) => Ok(values.to_vec()),
            Kind::Positive | Kind::PositiveVector(_) => {
                if values.iter().any(|&x| x <= 0.0) {
                    return outside("every value must be positive");
                }
                Ok(values.iter().map(|x| x.ln()).collect())
            }
            Kind::Lower(lo) => {
                if values[0] <= lo {
                    return outside("the value must be above the lower bound");
                }
                Ok(vec![(values[0] - lo).ln()])
            }
            Kind::Upper(hi) => {
                if values[0] >= hi {
                    return outside("the value must be below the upper bound");
                }
                Ok(vec![(hi - values[0]).ln()])
            }
            Kind::Bounded(lo, hi) | Kind::BoundedVector(_, lo, hi) => {
                if values.iter().any(|&x| x <= lo || x >= hi) {
                    return outside("every value must be strictly between the bounds");
                }
                Ok(values
                    .iter()
                    .map(|&x| (x - lo).ln() - (hi - x).ln())
                    .collect())
            }
            Kind::Ordered(_) | Kind::PositiveOrdered(_) => {
                if values.windows(2).any(|w| w[1] <= w[0]) {
                    return outside("the values must be strictly increasing");
                }
                let mut y = Vec::with_capacity(values.len());
                if let Some(&first) = values.first() {
                    if matches!(self.kind, Kind::PositiveOrdered(_)) {
                        if first <= 0.0 {
                            return outside("every value must be positive");
                        }
                        y.push(first.ln());
                    } else {
                        y.push(first);
                    }
                }
                y.extend(values.windows(2).map(|w| (w[1] - w[0]).ln()));
                Ok(y)
            }
        }
    }
}

/// How an evaluation treats declarations.
pub(crate) enum Mode<'a> {
    /// The first evaluation: record each declaration, reading zeros.
    Discover(&'a mut Vec<ParamSpec>),
    /// Every later one: check each declaration against the recorded ones,
    /// and optionally keep each parameter's constrained values.
    Check {
        specs: &'a [ParamSpec],
        capture: Option<&'a mut Vec<Vec<f64>>>,
    },
}

/// The unconstrained coordinates of one declaration: a slice of the
/// position, or a fill value (0 while discovering, NaN after an error).
#[derive(Clone, Copy)]
struct Raw<'a, R> {
    values: &'a [R],
    fill: f64,
}

impl<R: Real> Raw<'_, R> {
    fn at(&self, i: usize) -> R {
        self.values
            .get(i)
            .copied()
            .unwrap_or_else(|| R::from_f64(self.fill))
    }

    fn take(&self, n: usize) -> Vec<R> {
        (0..n).map(|i| self.at(i)).collect()
    }
}

/// The parameters of one evaluation of a [`Model`](super::Model).
///
/// Each method declares a parameter, reads its unconstrained coordinates
/// from the position (in declaration order), returns it on the constrained
/// scale, and adds the log absolute determinant of the transform's Jacobian
/// to the density. The model returns its prior and likelihood only.
///
/// A name may be declared once per evaluation. Every evaluation must make
/// the same declarations in the same order with the same sizes and bounds;
/// the first evaluation records them and later ones that differ are errors.
/// After an error every method returns NaN values.
///
/// The transforms follow Stan's (Stan Reference Manual, chapter "Constraint
/// Transforms"), and each method names the section it follows. Unconstrained
/// coordinates match Stan's.
///
/// A model keeps running after an error, on NaN values, so that the error
/// can be returned; a model that panics on NaN turns that error into a
/// panic.
pub struct Params<'a, R: Real> {
    position: &'a [R],
    offset: usize,
    declared: usize,
    log_jacobian: R,
    mode: Mode<'a>,
    error: Option<String>,
}

impl<'a, R: Real> Params<'a, R> {
    pub(crate) fn new(position: &'a [R], mode: Mode<'a>) -> Self {
        Self {
            position,
            offset: 0,
            declared: 0,
            log_jacobian: R::from_f64(0.0),
            mode,
            error: None,
        }
    }

    /// The model's value plus the log Jacobian, and the first error, after
    /// checking that the model declared every recorded parameter and read
    /// the whole position.
    pub(crate) fn finish(mut self, model_value: R) -> (R, Option<String>) {
        if self.error.is_none() {
            if let Mode::Check { specs, .. } = &self.mode {
                if self.declared != specs.len() {
                    self.error = Some(format!(
                        "the model declared {} parameters, but its first evaluation declared {}",
                        self.declared,
                        specs.len()
                    ));
                } else if self.offset != self.position.len() {
                    self.error = Some(format!(
                        "the model read {} unconstrained coordinates of {}",
                        self.offset,
                        self.position.len()
                    ));
                }
            }
        }
        (model_value + self.log_jacobian, self.error)
    }

    fn fail(&mut self, message: String) {
        if self.error.is_none() {
            self.error = Some(message);
        }
    }

    /// Declare `name` as `kind` and return its unconstrained coordinates.
    fn begin(&mut self, name: &str, kind: Kind) -> Raw<'a, R> {
        let failed = Raw {
            values: &[],
            fill: f64::NAN,
        };
        if self.error.is_some() {
            return failed;
        }
        if let Err(message) = kind.validate() {
            self.fail(format!("parameter `{name}`: {message}"));
            return failed;
        }
        let index = self.declared;
        let start = self.offset;
        let len = kind.unconstrained_len();
        self.declared += 1;
        self.offset += len;
        let position = self.position;
        let problem = match &mut self.mode {
            Mode::Discover(specs) => {
                if name.is_empty() {
                    Some("a parameter name must not be empty".to_string())
                } else if specs.iter().any(|spec| spec.name == name) {
                    Some(format!("parameter `{name}` is declared more than once"))
                } else {
                    specs.push(ParamSpec {
                        name: name.to_string(),
                        kind,
                        start,
                    });
                    return Raw {
                        values: &[],
                        fill: 0.0,
                    };
                }
            }
            Mode::Check { specs, .. } => match specs.get(index) {
                Some(spec) if spec.name == name && spec.kind == kind => None,
                Some(spec) => Some(format!(
                    "declaration {index} is `{name}` as {kind:?}, but the first evaluation \
                     declared `{}` as {:?} there; declare the same parameters in the same \
                     order with the same sizes and bounds on every evaluation",
                    spec.name, spec.kind
                )),
                None => Some(format!(
                    "declaration {index} (`{name}`) is one more than the first evaluation made"
                )),
            },
        };
        if let Some(message) = problem {
            self.fail(message);
            return failed;
        }
        // Unreachable through the crate's callers, which check the
        // position's length and the declarations first; kept so that a
        // mismatch cannot index out of bounds.
        match position.get(start..start + len) {
            Some(values) => Raw {
                values,
                fill: f64::NAN,
            },
            None => {
                self.fail(format!(
                    "parameter `{name}` reads past the end of a position of length {}",
                    position.len()
                ));
                failed
            }
        }
    }

    /// Keep the constrained values when capturing.
    fn end(&mut self, values: &[R]) {
        if let Mode::Check {
            capture: Some(capture),
            ..
        } = &mut self.mode
        {
            capture.push(values.iter().map(|v| v.value()).collect());
        }
    }

    /// An unconstrained scalar. No Jacobian.
    pub fn real(&mut self, name: &str) -> R {
        let x = self.begin(name, Kind::Real).at(0);
        self.end(&[x]);
        x
    }

    /// A scalar above 0: `x = exp(y)`, log Jacobian `y`.
    pub fn positive(&mut self, name: &str) -> R {
        let y = self.begin(name, Kind::Positive).at(0);
        self.log_jacobian += y;
        let x = y.exp();
        self.end(&[x]);
        x
    }

    /// A scalar above `lo`: `x = lo + exp(y)`, log Jacobian `y` (Stan
    /// Reference Manual, "Lower bounded scalar").
    pub fn lower(&mut self, name: &str, lo: f64) -> R {
        let y = self.begin(name, Kind::Lower(lo)).at(0);
        self.log_jacobian += y;
        let x = y.exp() + lo;
        self.end(&[x]);
        x
    }

    /// A scalar below `hi`: `x = hi - exp(y)`, log Jacobian `y` (Stan
    /// Reference Manual, "Upper bounded scalar").
    pub fn upper(&mut self, name: &str, hi: f64) -> R {
        let y = self.begin(name, Kind::Upper(hi)).at(0);
        self.log_jacobian += y;
        let x = -y.exp() + hi;
        self.end(&[x]);
        x
    }

    /// A scalar in `(lo, hi)`, both finite: `x = lo + (hi - lo) logistic(y)`,
    /// log Jacobian `ln(hi - lo) + ln logistic(y) + ln logistic(-y)` (Stan
    /// Reference Manual, "Lower and upper bounded scalar"). For `y > 0` the
    /// value is computed as `hi - (hi - lo) logistic(-y)`, so it keeps its
    /// precision near the upper bound as well as the lower, and the distance
    /// to the nearer bound is `exp(ln(hi - lo) + ln logistic(-|y|))`, so
    /// neither it nor its gradient overflows or underflows early when the
    /// width is near `f64::MAX`. Far enough into either tail (|y| above
    /// about 37 for bounds of order 1) the value still rounds to the bound
    /// itself, and
    /// [`NativeTarget::unconstrain`](super::NativeTarget::unconstrain)
    /// rejects such a value as outside the open interval.
    pub fn bounded(&mut self, name: &str, lo: f64, hi: f64) -> R {
        let y = self.begin(name, Kind::Bounded(lo, hi)).at(0);
        self.log_jacobian += bounded_log_jacobian(y, hi - lo);
        let x = bounded_value(y, lo, hi);
        self.end(&[x]);
        x
    }

    /// `n` unconstrained scalars. No Jacobian.
    pub fn vector(&mut self, name: &str, n: usize) -> Vec<R> {
        let x = self.begin(name, Kind::Vector(n)).take(n);
        self.end(&x);
        x
    }

    /// `n` scalars above 0, each as [`positive`](Self::positive).
    pub fn positive_vector(&mut self, name: &str, n: usize) -> Vec<R> {
        let y = self.begin(name, Kind::PositiveVector(n)).take(n);
        self.log_jacobian += ad::sum(&y);
        let x: Vec<R> = y.iter().map(|y| y.exp()).collect();
        self.end(&x);
        x
    }

    /// `n` scalars in `(lo, hi)`, each as [`bounded`](Self::bounded).
    pub fn bounded_vector(&mut self, name: &str, n: usize, lo: f64, hi: f64) -> Vec<R> {
        let y = self.begin(name, Kind::BoundedVector(n, lo, hi)).take(n);
        let x: Vec<R> = y.iter().map(|&y| bounded_value(y, lo, hi)).collect();
        for &y in &y {
            self.log_jacobian += bounded_log_jacobian(y, hi - lo);
        }
        self.end(&x);
        x
    }

    /// A strictly increasing vector: `x[0] = y[0]` and
    /// `x[i] = x[i - 1] + exp(y[i])`, log Jacobian `y[1] + ... + y[n - 1]`
    /// (Stan Reference Manual, "Ordered vector").
    pub fn ordered(&mut self, name: &str, n: usize) -> Vec<R> {
        let y = self.begin(name, Kind::Ordered(n)).take(n);
        if n > 1 {
            self.log_jacobian += ad::sum(&y[1..]);
        }
        let x = increasing(&y, false);
        self.end(&x);
        x
    }

    /// A strictly increasing vector of positive values: as
    /// [`ordered`](Self::ordered) but with `x[0] = exp(y[0])`, so the log
    /// Jacobian is `y[0] + ... + y[n - 1]` (Stan's `positive_ordered`).
    pub fn positive_ordered(&mut self, name: &str, n: usize) -> Vec<R> {
        let y = self.begin(name, Kind::PositiveOrdered(n)).take(n);
        self.log_jacobian += ad::sum(&y);
        let x = increasing(&y, true);
        self.end(&x);
        x
    }
}

fn bounded_value<R: Real>(y: R, lo: f64, hi: f64) -> R {
    let log_width = (hi - lo).ln();
    if y > 0.0 {
        -((-y).log_sigmoid() + log_width).exp() + hi
    } else {
        (y.log_sigmoid() + log_width).exp() + lo
    }
}

fn bounded_log_jacobian<R: Real>(y: R, width: f64) -> R {
    y.log_sigmoid() + (-y).log_sigmoid() + width.ln()
}

fn increasing<R: Real>(y: &[R], positive: bool) -> Vec<R> {
    let mut x = Vec::with_capacity(y.len());
    for (i, &y) in y.iter().enumerate() {
        x.push(match i {
            0 if positive => y.exp(),
            0 => y,
            _ => x[i - 1] + y.exp(),
        });
    }
    x
}
