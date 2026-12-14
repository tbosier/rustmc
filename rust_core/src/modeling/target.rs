//! A [`Model`] as a log density on the unconstrained scale.

use super::params::{Mode, ParamSpec, Params};
use super::Model;
use crate::ad::{Real, Tape};
use crate::target::LogDensity;
use std::collections::HashSet;
use std::sync::{Mutex, PoisonError};

/// A [`Model`] as a [`LogDensity`] over its unconstrained coordinates, ready
/// for [`crate::target::sample_target`].
///
/// [`new`](Self::new) evaluates the model once with `f64` at the origin of
/// the unconstrained space (all ones for a unit vector) to find its
/// parameters, their shapes and the dimension. Gradients come from [`crate::ad`].
///
/// Tapes: `LogDensity` takes `&self` from several chains at once, and an
/// [`ad::Tape`](crate::ad::Tape) is not `Sync`. The target keeps a pool of
/// tapes behind a mutex. A gradient call takes a tape out (or makes one),
/// records and differentiates with the lock released, and puts the tape
/// back, so the lock is held only for a `Vec` pop and push and chains do not
/// wait for each other's evaluations. The pool grows to the largest number
/// of evaluations that ran at once, each tape keeps the allocations of the
/// largest evaluation it has seen, and all of it is freed with the target.
/// A thread-local tape would avoid the lock but would outlive the target on
/// a long-lived thread pool, holding memory sized for a model no longer in
/// use.
pub struct NativeTarget<M: Model> {
    model: M,
    specs: Vec<ParamSpec>,
    names: Vec<String>,
    dimension: usize,
    tapes: Mutex<Vec<Tape>>,
}

/// Named constrained values of one position, in declaration order.
#[derive(Debug, Clone, PartialEq)]
pub struct Constrained {
    pub params: Vec<ConstrainedParam>,
}

/// One parameter's constrained values: a scalar has shape `[]` and one
/// value, a matrix shape `[k, k]` and `k * k` values in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstrainedParam {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f64>,
}

impl Constrained {
    /// The parameter called `name`.
    pub fn get(&self, name: &str) -> Option<&ConstrainedParam> {
        self.params.iter().find(|p| p.name == name)
    }
}

impl<M: Model> NativeTarget<M> {
    /// Find the model's parameters by evaluating it once.
    ///
    /// Errors if a declaration is invalid (an empty or repeated name, bounds
    /// that are not finite or not ordered, a size of 0 where one is needed),
    /// if the model has no unconstrained coordinates, or if two coordinate
    /// names or two constrained element names coincide (a scalar called
    /// `a[0]` next to a vector called `a`, or `s[2]` next to a simplex `s` of
    /// three elements, whose coordinates are only `s[0]` and `s[1]`).
    pub fn new(model: M) -> Result<Self, String> {
        let mut specs = Vec::new();
        let error = {
            let mut params = Params::<f64>::new(&[], Mode::Discover(&mut specs));
            let lp = model.log_density(&mut params);
            params.finish(lp).1
        };
        if let Some(error) = error {
            return Err(error);
        }
        let names: Vec<String> = specs.iter().flat_map(ParamSpec::coordinate_names).collect();
        let dimension = names.len();
        if dimension == 0 {
            return Err("the model declares no unconstrained coordinates".into());
        }
        let mut seen = HashSet::new();
        if let Some(duplicate) = names.iter().find(|name| !seen.insert(name.as_str())) {
            return Err(format!(
                "two parameters share the coordinate name `{duplicate}`"
            ));
        }
        let elements: Vec<String> = specs.iter().flat_map(ParamSpec::element_names).collect();
        let mut seen = HashSet::new();
        if let Some(duplicate) = elements.iter().find(|name| !seen.insert(name.as_str())) {
            return Err(format!(
                "two parameters share the element name `{duplicate}`"
            ));
        }
        Ok(Self {
            model,
            specs,
            names,
            dimension,
            tapes: Mutex::new(Vec::new()),
        })
    }

    /// The model.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// The declared parameters, in declaration order.
    pub fn parameters(&self) -> &[ParamSpec] {
        &self.specs
    }

    /// The log density (model plus log Jacobians) at an unconstrained
    /// position, with `f64` for the value alone or with
    /// [`ad::Var`](crate::ad::Var) inside [`Tape::gradient`] or
    /// [`crate::ad::check_gradient`] for derivatives.
    ///
    /// Errors if `position` has the wrong length or the model's declarations
    /// differ from the first evaluation's.
    pub fn log_density<R: Real>(&self, position: &[R]) -> Result<R, String> {
        self.check_len(position.len())?;
        let mut params = Params::new(
            position,
            Mode::Check {
                specs: &self.specs,
                capture: None,
            },
        );
        let lp = self.model.log_density(&mut params);
        match params.finish(lp) {
            (value, None) => Ok(value),
            (_, Some(error)) => Err(error),
        }
    }

    /// The constrained values of every parameter at an unconstrained
    /// position.
    pub fn constrain(&self, position: &[f64]) -> Result<Constrained, String> {
        let values = self.constrain_values(position)?;
        Ok(Constrained {
            params: self
                .specs
                .iter()
                .zip(values)
                .map(|(spec, values)| ConstrainedParam {
                    name: spec.name().to_string(),
                    shape: spec.shape(),
                    values,
                })
                .collect(),
        })
    }

    /// Each parameter's constrained values, in declaration order.
    pub(crate) fn constrain_values(&self, position: &[f64]) -> Result<Vec<Vec<f64>>, String> {
        self.check_len(position.len())?;
        let mut values = Vec::with_capacity(self.specs.len());
        let mut params = Params::new(
            position,
            Mode::Check {
                specs: &self.specs,
                capture: Some(&mut values),
            },
        );
        let lp = self.model.log_density(&mut params);
        if let (_, Some(error)) = params.finish(lp) {
            return Err(error);
        }
        Ok(values)
    }

    /// The unconstrained position of constrained values, for example to
    /// start a chain at a chosen point. Every parameter must be present,
    /// with its declared shape, inside its support (a simplex's sum, and a
    /// unit vector's or correlation factor row's squared length, within 1e-8
    /// of 1).
    ///
    /// For a unit vector, many positions map to the same value; this returns
    /// the value itself, the one of length 1. A name the model does not
    /// declare, or a name given twice, is an error.
    pub fn unconstrain(&self, constrained: &Constrained) -> Result<Vec<f64>, String> {
        let mut seen = HashSet::new();
        for param in &constrained.params {
            if !self.specs.iter().any(|spec| spec.name() == param.name) {
                return Err(format!("the model has no parameter `{}`", param.name));
            }
            if !seen.insert(param.name.as_str()) {
                return Err(format!("parameter `{}` is given twice", param.name));
            }
        }
        let mut position = vec![0.0; self.dimension];
        for spec in &self.specs {
            let param = constrained
                .get(spec.name())
                .ok_or_else(|| format!("no value for parameter `{}`", spec.name()))?;
            if param.shape != spec.shape() {
                return Err(format!(
                    "parameter `{}` has shape {:?}, declared {:?}",
                    spec.name(),
                    param.shape,
                    spec.shape()
                ));
            }
            position[spec.unconstrained_range()].copy_from_slice(&spec.unconstrain(&param.values)?);
        }
        Ok(position)
    }

    fn check_len(&self, len: usize) -> Result<(), String> {
        if len == self.dimension {
            Ok(())
        } else {
            Err(format!(
                "the position has {len} coordinates; the model has {}",
                self.dimension
            ))
        }
    }

    fn take_tape(&self) -> Tape {
        self.tapes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_default()
    }

    fn return_tape(&self, tape: Tape) {
        self.tapes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(tape);
    }

    /// Tapes in the pool: the most evaluations that have run at once.
    #[cfg(test)]
    pub(crate) fn pooled_tapes(&self) -> usize {
        self.tapes.lock().unwrap().len()
    }
}

impl<M: Model> LogDensity for NativeTarget<M> {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn log_density_gradient(&self, position: &[f64], gradient: &mut [f64]) -> Result<f64, String> {
        self.check_len(position.len())?;
        if gradient.len() != position.len() {
            return Err(format!(
                "the gradient buffer has {} elements; the model has {}",
                gradient.len(),
                self.dimension
            ));
        }
        let mut tape = self.take_tape();
        let mut failure = None;
        let value = tape.gradient(position, gradient, |x| {
            let mut params = Params::new(
                x,
                Mode::Check {
                    specs: &self.specs,
                    capture: None,
                },
            );
            let lp = self.model.log_density(&mut params);
            let (value, error) = params.finish(lp);
            failure = error;
            value
        });
        self.return_tape(tape);
        match failure {
            None => Ok(value),
            Some(error) => Err(error),
        }
    }

    fn parameter_names(&self) -> Vec<String> {
        self.names.clone()
    }
}
