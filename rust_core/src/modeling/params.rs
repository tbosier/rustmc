//! Parameter declarations: constrained transforms and their log Jacobians.

use crate::ad::{self, Real};
use std::f64::consts::LN_2;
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
    Simplex(usize),
    UnitVector(usize),
    CholeskyCorr(usize),
    CholeskyCov(usize),
    CovMatrix(usize),
}

impl Kind {
    fn unconstrained_len(&self) -> usize {
        match *self {
            Kind::Real | Kind::Positive | Kind::Lower(_) | Kind::Upper(_) | Kind::Bounded(..) => 1,
            Kind::Vector(n)
            | Kind::PositiveVector(n)
            | Kind::BoundedVector(n, ..)
            | Kind::Ordered(n)
            | Kind::PositiveOrdered(n)
            | Kind::UnitVector(n) => n,
            Kind::Simplex(k) => k.saturating_sub(1),
            Kind::CholeskyCorr(k) => k * k.saturating_sub(1) / 2,
            Kind::CholeskyCov(k) | Kind::CovMatrix(k) => k * (k + 1) / 2,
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
            | Kind::PositiveOrdered(n)
            | Kind::UnitVector(n)
            | Kind::Simplex(n) => vec![n],
            Kind::CholeskyCorr(k) | Kind::CholeskyCov(k) | Kind::CovMatrix(k) => vec![k, k],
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
            // With one element the value is the sign of y: a discontinuous
            // target that HMC cannot move across.
            Kind::UnitVector(0 | 1) => Err("a unit vector needs at least two elements".into()),
            Kind::Simplex(0)
            | Kind::CholeskyCorr(0)
            | Kind::CholeskyCov(0)
            | Kind::CovMatrix(0) => Err("the size must be at least 1".into()),
            Kind::CholeskyCorr(k) | Kind::CholeskyCov(k) | Kind::CovMatrix(k) if too_large(k) => {
                Err(format!("the size {k} is too large"))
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

    /// The constrained shape: `[]` for a scalar, `[n]` for a vector or
    /// simplex, `[k, k]` for a matrix (stored row-major).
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

    /// Names of the constrained elements: `name`, `name[i]` or `name[i,j]`.
    pub(crate) fn element_names(&self) -> Vec<String> {
        match self.kind.shape().as_slice() {
            [] => vec![self.name.clone()],
            [n] => (0..*n).map(|i| format!("{}[{i}]", self.name)).collect(),
            [rows, cols] => (0..rows * cols)
                .map(|e| format!("{}[{},{}]", self.name, e / cols, e % cols))
                .collect(),
            _ => unreachable!("shapes have at most two dimensions"),
        }
    }

    /// Whether constrained element `element` is left out of summaries: fixed
    /// by the transform (the zeros above a Cholesky factor's diagonal, the 1
    /// at the top left of a correlation factor, the single element of a
    /// one-element simplex) or a repeat of another (the entries above a
    /// covariance matrix's diagonal).
    pub(crate) fn is_summary_excluded(&self, element: usize) -> bool {
        match self.kind {
            Kind::CovMatrix(k) => element % k > element / k,
            Kind::CholeskyCorr(k) => {
                let (i, j) = (element / k, element % k);
                j > i || element == 0
            }
            Kind::CholeskyCov(k) => element % k > element / k,
            Kind::Simplex(1) => true,
            _ => false,
        }
    }

    /// The unconstrained coordinates of the constrained `values`: the inverse
    /// of the transform, or for a unit vector the point itself (one of the
    /// many that map to it).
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
        let name = &self.name;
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
            Kind::Simplex(k) => {
                let total: f64 = values.iter().sum();
                if values.iter().any(|&x| x <= 0.0) || (total - 1.0).abs() > 1e-8 {
                    return outside("the values must be positive and sum to 1");
                }
                // stick[i] = x[i] + ... + x[k - 1], the length left before
                // break i; then 1 - z_i = stick[i + 1] / stick[i].
                let mut stick = vec![0.0; k + 1];
                for i in (0..k).rev() {
                    stick[i] = stick[i + 1] + values[i];
                }
                Ok((0..k - 1)
                    .map(|i| values[i].ln() - stick[i + 1].ln() + ((k - i - 1) as f64).ln())
                    .collect())
            }
            Kind::UnitVector(_) => {
                let norm = values.iter().map(|x| x * x).sum::<f64>().sqrt();
                if (norm - 1.0).abs() > 1e-8 {
                    return outside("the vector must have unit length");
                }
                Ok(values.to_vec())
            }
            Kind::CholeskyCorr(k) => {
                check_lower_triangular(values, k)
                    .map_err(|e| format!("parameter `{name}`: {e}"))?;
                let mut y = Vec::with_capacity(self.kind.unconstrained_len());
                for i in 0..k {
                    let row = &values[i * k..i * k + i + 1];
                    let norm2: f64 = row.iter().map(|x| x * x).sum();
                    if row[i] <= 0.0 || (norm2 - 1.0).abs() > 1e-8 {
                        return outside(
                            "each row must have unit squared length and a positive diagonal entry",
                        );
                    }
                    for j in 0..i {
                        // tanh(y) = a / sqrt(a^2 + b^2), with a = row[j] and
                        // b the length of row[j + 1..=i], so sinh(y) = a / b.
                        // Written this way the inverse keeps entries whose
                        // squares are below the rounding of 1 (a row
                        // `[1, 3e-11]`, which `atanh` of `a / sqrt(a^2 + b^2)`
                        // would turn into `atanh(1)`).
                        let rest: f64 = row[j + 1..].iter().map(|x| x * x).sum();
                        y.push((row[j] / rest.sqrt()).asinh());
                    }
                }
                Ok(y)
            }
            Kind::CholeskyCov(k) => {
                check_lower_triangular(values, k)
                    .map_err(|e| format!("parameter `{name}`: {e}"))?;
                cholesky_free(values, k).map_err(|e| format!("parameter `{name}`: {e}"))
            }
            Kind::CovMatrix(k) => {
                let scale = values.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                for i in 0..k {
                    for j in 0..i {
                        if (values[i * k + j] - values[j * k + i]).abs() > 1e-8 * scale {
                            return outside("the matrix must be symmetric");
                        }
                    }
                }
                let factor = cholesky(values, k)
                    .ok_or_else(|| format!("parameter `{name}`: not positive definite"))?;
                cholesky_free(&factor, k).map_err(|e| format!("parameter `{name}`: {e}"))
            }
        }
    }
}

fn check_lower_triangular(values: &[f64], k: usize) -> Result<(), String> {
    for i in 0..k {
        for j in i + 1..k {
            if values[i * k + j] != 0.0 {
                return Err("the entries above the diagonal must be zero".into());
            }
        }
    }
    Ok(())
}

/// The unconstrained coordinates of a lower-triangular factor with a
/// positive diagonal: each row's entries left of the diagonal as they are,
/// then the log of the diagonal entry.
fn cholesky_free(factor: &[f64], k: usize) -> Result<Vec<f64>, String> {
    let mut y = Vec::with_capacity(k * (k + 1) / 2);
    for i in 0..k {
        y.extend_from_slice(&factor[i * k..i * k + i]);
        let diagonal = factor[i * k + i];
        if diagonal <= 0.0 {
            return Err("the diagonal must be positive".into());
        }
        y.push(diagonal.ln());
    }
    Ok(y)
}

/// Lower Cholesky factor of a symmetric positive definite row-major matrix,
/// reading the lower triangle only.
fn cholesky(a: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = a[i * k + j];
            for m in 0..j {
                sum -= l[i * k + m] * l[j * k + m];
            }
            if i == j {
                // Not positive, or NaN.
                if sum <= 0.0 || sum.is_nan() {
                    return None;
                }
                l[i * k + i] = sum.sqrt();
            } else {
                l[i * k + j] = sum / l[j * k + j];
            }
        }
    }
    Some(l)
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
/// After an error every value computed from coordinates is NaN; entries a
/// transform fixes (the zeros above a Cholesky diagonal, the 1 at the top
/// left of a correlation factor, a one-element simplex) keep their values,
/// and a matrix declared too large to index comes back empty.
///
/// Matrices are returned row-major as `Vec<R>` of length `k * k`.
///
/// The transforms follow Stan's (Stan Reference Manual, chapter "Constraint
/// Transforms"), and each method names the section it follows. Unconstrained
/// coordinates match Stan's, except a simplex's: this is the stick-breaking
/// transform of Stan 2.36 and earlier, and Stan 2.37 changed to a
/// sum-to-zero (log-ratio) transform.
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
                    // The origin, except for a unit vector, which is
                    // undefined there: (1, ..., 1) maps to a finite value.
                    let fill = if matches!(kind, Kind::UnitVector(_)) {
                        1.0
                    } else {
                        0.0
                    };
                    specs.push(ParamSpec {
                        name: name.to_string(),
                        kind,
                        start,
                    });
                    return Raw { values: &[], fill };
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

    /// `k` positive values summing to 1, from `k - 1` coordinates, by
    /// the stick-breaking transform of Stan 2.36 and earlier (Stan
    /// Reference Manual 2.36, "Unit simplex"; Stan 2.37 changed to a
    /// sum-to-zero log-ratio transform):
    ///
    /// ```text
    /// z_i = logistic(y_i - ln(k - i - 1))      for i = 0 .. k - 2
    /// x_i = (1 - x_0 - ... - x_(i-1)) z_i,     x_(k-1) = what is left
    /// ln |J| = sum_i [ln z_i + ln(1 - z_i) + ln(1 - x_0 - ... - x_(i-1))]
    /// ```
    ///
    /// The offset `ln(k - i - 1)` puts `y = 0` at the center, every
    /// `x_i = 1 / k`. The Jacobian is that of the map to the first `k - 1`
    /// values; the density the model writes is over those, with the last
    /// one determined. Stick-breaking rather than an isometric log-ratio
    /// transform because its Jacobian is triangular, so the log determinant
    /// is a sum built during the forward pass in O(k) with no basis matrix,
    /// and its inverse is closed form. The remaining stick is carried as a product of
    /// `logistic(-.)` terms rather than `1 - sum`, which keeps its precision
    /// when most of the mass has been broken off.
    pub fn simplex(&mut self, name: &str, k: usize) -> Vec<R> {
        let raw = self.begin(name, Kind::Simplex(k));
        let mut x = Vec::with_capacity(k);
        let mut stick = R::from_f64(1.0);
        let mut log_stick = R::from_f64(0.0);
        for i in 0..k.saturating_sub(1) {
            let shifted = raw.at(i) - ((k - i - 1) as f64).ln();
            let log_rest = (-shifted).log_sigmoid();
            self.log_jacobian += shifted.log_sigmoid() + log_rest;
            if i > 0 && !drop_simplex_stick_term() {
                self.log_jacobian += log_stick;
            }
            x.push(stick * shifted.sigmoid());
            stick *= (-shifted).sigmoid();
            log_stick += log_rest;
        }
        if k > 0 {
            x.push(stick);
        }
        self.end(&x);
        x
    }

    /// A vector of unit length, by Stan's transform (Stan Reference Manual,
    /// "Unit vector"): `x = y / |y|` from `n` coordinates, with
    /// `-|y|^2 / 2` added to the density.
    ///
    /// This is not a bijection, so there is no Jacobian determinant. With
    /// the added term, the joint density of `y` is the model's density of
    /// the direction times a standard normal density of `y`. A standard
    /// normal's direction is uniform on the sphere and independent of its
    /// radius (which is chi with `n` degrees of freedom), so the direction
    /// `x` has exactly the density the model writes, with respect to the
    /// uniform measure on the sphere. Needs `n >= 2`. The radius is a
    /// nuisance the sampler also explores.
    ///
    /// `x` is undefined at `y = 0`, and `|y|^2` underflows to 0 or overflows
    /// for lengths outside about `(1e-154, 1e154)`. Those points are outside
    /// the support: the density there is `-inf`, so a sampler rejects them
    /// (it reaches them with probability 0 anyway), and
    /// [`NativeTarget::constrain`](super::NativeTarget::constrain) returns
    /// an error rather than NaN values.
    pub fn unit_vector(&mut self, name: &str, n: usize) -> Vec<R> {
        let y = self.begin(name, Kind::UnitVector(n)).take(n);
        let r2 = ad::dot_rr(&y, &y);
        self.log_jacobian += r2 * -0.5;
        let length2 = r2.value();
        if length2 <= 0.0 || !length2.is_finite() {
            self.log_jacobian += R::from_f64(f64::NEG_INFINITY);
            if matches!(
                self.mode,
                Mode::Check {
                    capture: Some(_),
                    ..
                }
            ) {
                self.fail(format!(
                    "parameter `{name}`: the unit vector's coordinates have squared length \
                     {length2}, outside the support"
                ));
            }
        }
        let r = r2.sqrt();
        let x: Vec<R> = y.iter().map(|&y| y / r).collect();
        self.end(&x);
        x
    }

    /// The lower Cholesky factor `L` of a `k x k` correlation matrix
    /// (`L L'` has unit diagonal), from `k (k - 1) / 2` coordinates, by
    /// Stan's transform (Stan Reference Manual, "Cholesky factors of
    /// correlation matrices").
    ///
    /// The coordinates, row by row, become canonical partial correlations
    /// `z = tanh(y)`. Row `i` is then `L[i][0] = z`,
    /// `L[i][j] = z sqrt(1 - L[i][0]^2 - ... - L[i][j-1]^2)` and
    /// `L[i][i] = sqrt(1 - L[i][0]^2 - ... - L[i][i-1]^2)`. The log Jacobian,
    /// with respect to the entries below the diagonal, is
    /// `sum ln(1 - z^2)` plus, for every entry `j > 0` of a row,
    /// `0.5 ln(1 - L[i][0]^2 - ... - L[i][j-1]^2)`.
    ///
    /// `ln(1 - z^2)` is computed as `2 (y + ln 2 - softplus(2 y))` and the
    /// row's remaining squared length as a running sum of those, so neither
    /// rounds to `ln 0` when `|y|` is large.
    pub fn cholesky_corr(&mut self, name: &str, k: usize) -> Vec<R> {
        let raw = self.begin(name, Kind::CholeskyCorr(k));
        if too_large(k) {
            return Vec::new();
        }
        let mut l = vec![R::from_f64(0.0); k * k];
        if k > 0 {
            l[0] = R::from_f64(1.0);
        }
        let mut next = 0;
        for i in 1..k {
            // ln of the squared length the row has left.
            let mut log_left = R::from_f64(0.0);
            for j in 0..i {
                let y = raw.at(next);
                next += 1;
                let log_one_minus_z2 = (y + LN_2 - (y * 2.0).softplus()) * 2.0;
                self.log_jacobian += log_one_minus_z2;
                l[i * k + j] = if j == 0 {
                    y.tanh()
                } else {
                    if !drop_corr_cholesky_term() {
                        self.log_jacobian += log_left * 0.5;
                    }
                    y.tanh() * (log_left * 0.5).exp()
                };
                log_left += log_one_minus_z2;
            }
            l[i * k + i] = (log_left * 0.5).exp();
        }
        self.end(&l);
        l
    }

    /// The lower Cholesky factor of a `k x k` covariance matrix, from
    /// `k (k + 1) / 2` coordinates (Stan Reference Manual, "Cholesky factors
    /// of covariance matrices"): row by row, the entries left of the
    /// diagonal as they are, then the diagonal entry as `exp(y)`. The log
    /// Jacobian is the sum of the diagonal's coordinates.
    pub fn cholesky_cov(&mut self, name: &str, k: usize) -> Vec<R> {
        let raw = self.begin(name, Kind::CholeskyCov(k));
        if too_large(k) {
            return Vec::new();
        }
        let (l, log_diagonal) = cholesky_factor(raw, k);
        self.log_jacobian += ad::sum(&log_diagonal);
        self.end(&l);
        l
    }

    /// A `k x k` symmetric positive definite matrix `S = L L'`, with `L`
    /// built as in [`cholesky_cov`](Self::cholesky_cov) (Stan Reference
    /// Manual, "Covariance matrices"). The log Jacobian, with respect to the
    /// lower triangle of `S` including the diagonal, is
    /// `k ln 2 + sum_i (k - i + 1) ln L[i][i]` for `i` counted from 0.
    pub fn cov_matrix(&mut self, name: &str, k: usize) -> Vec<R> {
        let raw = self.begin(name, Kind::CovMatrix(k));
        if too_large(k) {
            return Vec::new();
        }
        let (l, log_diagonal) = cholesky_factor(raw, k);
        let weights: Vec<f64> = (0..k).map(|i| (k - i + 1) as f64).collect();
        self.log_jacobian += ad::dot(&log_diagonal, &weights) + k as f64 * LN_2;
        let mut s = vec![R::from_f64(0.0); k * k];
        for i in 0..k {
            for j in 0..=i {
                let entry = ad::dot_rr(&l[i * k..i * k + j + 1], &l[j * k..j * k + j + 1]);
                s[i * k + j] = entry;
                s[j * k + i] = entry;
            }
        }
        self.end(&s);
        s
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

/// Whether a `k x k` matrix is too large to index: `k * (k + 1)` bounds
/// every count a matrix kind computes. Declaring one is an error (see
/// `Kind::validate`), and the method returns an empty vector rather than
/// allocating.
fn too_large(k: usize) -> bool {
    k.checked_mul(k + 1).is_none()
}

/// A `k x k` lower-triangular factor from `k (k + 1) / 2` coordinates, row
/// by row with `exp` on the diagonal, and the diagonal's coordinates.
fn cholesky_factor<R: Real>(raw: Raw<'_, R>, k: usize) -> (Vec<R>, Vec<R>) {
    let mut l = vec![R::from_f64(0.0); k * k];
    let mut log_diagonal = Vec::with_capacity(k);
    let mut next = 0;
    for i in 0..k {
        for j in 0..i {
            l[i * k + j] = raw.at(next);
            next += 1;
        }
        let y = raw.at(next);
        next += 1;
        log_diagonal.push(y);
        l[i * k + i] = y.exp();
    }
    (l, log_diagonal)
}

/// Whether the `fault-injection` feature has selected dropping the
/// remaining-stick term of the simplex Jacobian. Always false without it.
#[inline]
fn drop_simplex_stick_term() -> bool {
    #[cfg(feature = "fault-injection")]
    {
        crate::fault_injection::active() == crate::fault_injection::Fault::DropSimplexStickJacobian
    }
    #[cfg(not(feature = "fault-injection"))]
    {
        false
    }
}

/// Whether the `fault-injection` feature has selected dropping the
/// remaining-length term of the correlation Cholesky Jacobian. Always false
/// without it.
#[inline]
fn drop_corr_cholesky_term() -> bool {
    #[cfg(feature = "fault-injection")]
    {
        crate::fault_injection::active() == crate::fault_injection::Fault::DropCholeskyCorrJacobian
    }
    #[cfg(not(feature = "fault-injection"))]
    {
        false
    }
}
