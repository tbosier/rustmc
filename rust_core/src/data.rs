//! Dataset schemas and validated, re-bindable payloads.

use std::collections::{BTreeSet, HashMap};
use std::fmt::{Display, Formatter};
use std::sync::Arc;

use crate::seeding::data_seed;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum SlotKind {
    Vector,
    Observation { likelihood: String },
    Matrix { n_cols: usize },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataSlot {
    pub key: String,
    pub kind: SlotKind,
    pub dim: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataSchema {
    pub vectors: Vec<DataSlot>,
    pub observations: Vec<DataSlot>,
    pub matrices: Vec<DataSlot>,
}

impl DataSchema {
    pub fn required_keys(&self) -> Vec<&str> {
        self.observations
            .iter()
            .chain(&self.vectors)
            .chain(&self.matrices)
            .map(|slot| slot.key.as_str())
            .collect()
    }

    pub fn describe(&self) -> Vec<(String, SlotKind)> {
        self.observations
            .iter()
            .chain(&self.vectors)
            .chain(&self.matrices)
            .map(|slot| (slot.key.clone(), slot.kind.clone()))
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct MatrixBinding {
    pub data: Arc<[f64]>,
    pub n_rows: usize,
    pub n_cols: usize,
    /// One distinct name per column, or `None` when the source had none.
    /// Predictions compare them with the training matrix's; nothing else reads
    /// them, and a product always multiplies columns by position.
    pub columns: Option<Arc<[String]>>,
}

impl MatrixBinding {
    fn check_columns(&self, key: &str) -> Result<(), BindError> {
        match &self.columns {
            Some(names) => check_column_names(key, names, self.n_cols),
            None => Ok(()),
        }
    }
}

/// Refuse training names that could not be compared with another matrix's: too
/// few or too many, or repeated, which would hide a swap of the two columns.
pub fn check_column_names(key: &str, names: &[String], n_cols: usize) -> Result<(), BindError> {
    if names.len() != n_cols {
        return Err(BindError::ColumnNameCount {
            key: key.to_string(),
            names: names.len(),
            n_cols,
        });
    }
    if names.iter().collect::<BTreeSet<_>>().len() != names.len() {
        return Err(BindError::RepeatedColumnName {
            key: key.to_string(),
            names: names.to_vec(),
        });
    }
    Ok(())
}

/// Refuse a matrix to predict from whose column names are not the training
/// ones, in the same order: a coefficient belongs to a position, so each column
/// would meet another one's.
pub fn match_column_names(key: &str, trained: &[String], given: &[String]) -> Result<(), String> {
    if trained == given {
        return Ok(());
    }
    Err(format!(
        "matrix '{key}': future features {given:?} must match training order {trained:?}"
    ))
}

#[derive(Debug, Clone, Default)]
pub struct DataInputs {
    pub vectors: HashMap<String, Arc<[f64]>>,
    pub matrices: HashMap<String, MatrixBinding>,
}

#[derive(Debug, Clone)]
pub struct DataBinding {
    pub(crate) vectors: Vec<Arc<[f64]>>,
    pub(crate) observations: Vec<Arc<[f64]>>,
    pub(crate) matrices: Vec<MatrixBinding>,
    schema: DataSchema,
    n_obs: usize,
    id: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BindError {
    MissingKey {
        key: String,
        kind: SlotKind,
    },
    UnexpectedKey {
        key: String,
        did_you_mean: Option<String>,
    },
    WrongKind {
        key: String,
        expected: SlotKind,
        found: SlotKind,
    },
    Empty {
        key: String,
    },
    LengthMismatch {
        key: String,
        len: usize,
        expected: usize,
        expected_from: String,
    },
    MatrixColsMismatch {
        key: String,
        n_cols: usize,
        expected: usize,
    },
    RaggedMatrix {
        key: String,
        n_rows: usize,
        n_cols: usize,
        values: usize,
    },
    ColumnNameCount {
        key: String,
        names: usize,
        n_cols: usize,
    },
    RepeatedColumnName {
        key: String,
        names: Vec<String>,
    },
    NonFinite {
        key: String,
        index: usize,
        value: f64,
    },
    InvalidObservation {
        likelihood: String,
        family: String,
        index: usize,
        value: f64,
        requirement: &'static str,
    },
    InvalidGroupIndex {
        key: String,
        index: usize,
        value: f64,
        n_groups: usize,
    },
    SchemaMismatch,
}

impl Display for BindError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingKey { key, kind } => {
                write!(f, "missing required {:?} data key '{}'", kind, key)
            }
            Self::UnexpectedKey {
                key,
                did_you_mean: Some(s),
            } => write!(f, "unexpected data key '{}'; did you mean '{}'?", key, s),
            Self::UnexpectedKey {
                key,
                did_you_mean: None,
            } => write!(f, "unexpected data key '{}'", key),
            Self::WrongKind {
                key,
                expected,
                found,
            } => write!(
                f,
                "data key '{}' has kind {:?}, expected {:?}",
                key, found, expected
            ),
            Self::Empty { key } => write!(f, "data key '{}' must not be empty", key),
            Self::LengthMismatch {
                key,
                len,
                expected,
                expected_from,
            } => write!(
                f,
                "'{}' has length {}, expected {} (from '{}')",
                key, len, expected, expected_from
            ),
            Self::MatrixColsMismatch {
                key,
                n_cols,
                expected,
            } => write!(
                f,
                "matrix '{}' has {} columns, expected {}",
                key, n_cols, expected
            ),
            Self::RaggedMatrix {
                key,
                n_rows,
                n_cols,
                values,
            } => write!(
                f,
                "matrix '{}' declares shape {}x{} but contains {} values",
                key, n_rows, n_cols, values
            ),
            Self::ColumnNameCount { key, names, n_cols } => write!(
                f,
                "matrix '{}' has {} columns but {} column names",
                key, n_cols, names
            ),
            Self::RepeatedColumnName { key, names } => write!(
                f,
                "matrix '{}': DataFrame column names must be unique to be checked; got {:?}",
                key, names
            ),
            Self::NonFinite { key, index, value } => write!(
                f,
                "data key '{}' contains non-finite value {} at flat index {}",
                key, value, index
            ),
            Self::InvalidObservation {
                likelihood,
                family,
                index,
                value,
                requirement,
            } => write!(
                f,
                "{} likelihood '{}' requires {} observed values; found {} at index {}",
                family, likelihood, requirement, value, index
            ),
            Self::InvalidGroupIndex {
                key,
                index,
                value,
                n_groups,
            } => write!(
                f,
                "group indices in '{}' must be integers in [0, {}); found {} at index {}",
                key, n_groups, value, index
            ),
            Self::SchemaMismatch => write!(f, "binding was created for a different data schema"),
        }
    }
}

impl std::error::Error for BindError {}

impl BindError {
    /// An unexpected `key`, suggesting the `required` key that differs only in
    /// case, or else the nearest one: by edits alone, `Y` is as near `x` as `y`.
    pub fn unexpected_key(key: &str, required: &BTreeSet<&str>) -> Self {
        let lowercase = key.to_lowercase();
        let suggestion = required
            .iter()
            .copied()
            .find(|candidate| candidate.to_lowercase() == lowercase)
            .or_else(|| crate::param_ref::closest(key, required.iter().copied(), 2));
        Self::UnexpectedKey {
            key: key.to_string(),
            did_you_mean: suggestion.map(str::to_string),
        }
    }
}

/// Whether `x` can index one of `n_groups` groups: a finite, non-negative
/// integer below `n_groups`. The binding and the evaluator's shape pass both
/// check `Gather` indices with this, so they cannot disagree about one.
pub(crate) fn is_group_index(x: f64, n_groups: usize) -> bool {
    x.is_finite() && x >= 0.0 && x.fract() == 0.0 && x < n_groups as f64
}

impl DataBinding {
    /// Compatibility bridge for legacy graphs that still carry one dataset.
    /// A graph has no column names; see [`Self::set_matrix_columns`].
    pub fn from_graph(graph: &crate::graph::Graph) -> Result<Self, BindError> {
        let vectors = graph
            .data_vectors
            .iter()
            .cloned()
            .map(Arc::<[f64]>::from)
            .collect::<Vec<_>>();
        let observations = graph
            .obs_vectors
            .iter()
            .cloned()
            .map(Arc::<[f64]>::from)
            .collect::<Vec<_>>();
        let matrices = graph
            .data_matrices
            .iter()
            .map(|m| MatrixBinding {
                data: Arc::from(m.data.clone()),
                n_rows: m.n_rows,
                n_cols: m.n_cols,
                columns: None,
            })
            .collect::<Vec<_>>();
        let n_obs = observations.first().map_or_else(
            || {
                vectors
                    .first()
                    .map_or_else(|| matrices.first().map_or(1, |m| m.n_rows), |v| v.len())
            },
            |v| v.len(),
        );
        let binding = Self {
            vectors,
            observations,
            matrices,
            schema: graph.schema.clone(),
            n_obs,
            id: "0".to_string(),
        };
        binding.validate_for(graph)?;
        Ok(binding)
    }

    pub fn bind(
        schema: &DataSchema,
        inputs: DataInputs,
        id: impl Into<String>,
        strict: bool,
        check_finite: bool,
    ) -> Result<Self, BindError> {
        for slot in schema.observations.iter().chain(&schema.vectors) {
            if !inputs.vectors.contains_key(&slot.key) {
                if inputs.matrices.contains_key(&slot.key) {
                    return Err(BindError::WrongKind {
                        key: slot.key.clone(),
                        expected: slot.kind.clone(),
                        found: SlotKind::Matrix {
                            n_cols: inputs.matrices[&slot.key].n_cols,
                        },
                    });
                }
                return Err(BindError::MissingKey {
                    key: slot.key.clone(),
                    kind: slot.kind.clone(),
                });
            }
        }
        for slot in &schema.matrices {
            if !inputs.matrices.contains_key(&slot.key) {
                if inputs.vectors.contains_key(&slot.key) {
                    return Err(BindError::WrongKind {
                        key: slot.key.clone(),
                        expected: slot.kind.clone(),
                        found: SlotKind::Vector,
                    });
                }
                return Err(BindError::MissingKey {
                    key: slot.key.clone(),
                    kind: slot.kind.clone(),
                });
            }
        }
        if strict {
            // Check each input against the namespace it was supplied in, not against
            // the union of all three. `required_keys()` flattens observations,
            // vectors and matrices together, so a matrix supplied under the name of
            // a required *vector* looked like a known key, passed this check, and was
            // then silently dropped when the binding was re-saved. The union is still
            // the right set to draw a "did you mean" suggestion from.
            let one_d: BTreeSet<&str> = schema
                .observations
                .iter()
                .chain(&schema.vectors)
                .map(|slot| slot.key.as_str())
                .collect();
            let two_d: BTreeSet<&str> = schema
                .matrices
                .iter()
                .map(|slot| slot.key.as_str())
                .collect();
            let required: BTreeSet<&str> = schema.required_keys().into_iter().collect();
            let mut extras: Vec<&str> = inputs
                .vectors
                .keys()
                .map(String::as_str)
                .filter(|k| !one_d.contains(k))
                .chain(
                    inputs
                        .matrices
                        .keys()
                        .map(String::as_str)
                        .filter(|k| !two_d.contains(k)),
                )
                .collect();
            extras.sort_unstable();
            if let Some(key) = extras.first() {
                return Err(BindError::unexpected_key(key, &required));
            }
        }

        let mut dimensions: HashMap<String, (usize, String)> = HashMap::new();
        let mut validate_len = |slot: &DataSlot, len: usize| -> Result<(), BindError> {
            if len == 0 {
                return Err(BindError::Empty {
                    key: slot.key.clone(),
                });
            }
            if let Some((expected, source)) = dimensions.get(&slot.dim) {
                if len != *expected {
                    return Err(BindError::LengthMismatch {
                        key: slot.key.clone(),
                        len,
                        expected: *expected,
                        expected_from: source.clone(),
                    });
                }
            } else {
                dimensions.insert(slot.dim.clone(), (len, slot.key.clone()));
            }
            Ok(())
        };
        let mut observations = Vec::with_capacity(schema.observations.len());
        for slot in &schema.observations {
            let v = Arc::clone(&inputs.vectors[&slot.key]);
            validate_len(slot, v.len())?;
            observations.push(v);
        }
        let mut vectors = Vec::with_capacity(schema.vectors.len());
        for slot in &schema.vectors {
            let v = Arc::clone(&inputs.vectors[&slot.key]);
            validate_len(slot, v.len())?;
            vectors.push(v);
        }
        let mut matrices = Vec::with_capacity(schema.matrices.len());
        for slot in &schema.matrices {
            let m = inputs.matrices[&slot.key].clone();
            if m.n_rows.checked_mul(m.n_cols) != Some(m.data.len()) {
                return Err(BindError::RaggedMatrix {
                    key: slot.key.clone(),
                    n_rows: m.n_rows,
                    n_cols: m.n_cols,
                    values: m.data.len(),
                });
            }
            if let SlotKind::Matrix { n_cols } = slot.kind {
                if m.n_cols != n_cols {
                    return Err(BindError::MatrixColsMismatch {
                        key: slot.key.clone(),
                        n_cols: m.n_cols,
                        expected: n_cols,
                    });
                }
            }
            m.check_columns(&slot.key)?;
            validate_len(slot, m.n_rows)?;
            matrices.push(m);
        }
        if check_finite {
            for (slot, values) in schema
                .observations
                .iter()
                .zip(&observations)
                .chain(schema.vectors.iter().zip(&vectors))
            {
                if let Some((index, value)) = values
                    .iter()
                    .copied()
                    .enumerate()
                    .find(|(_, v)| !v.is_finite())
                {
                    return Err(BindError::NonFinite {
                        key: slot.key.clone(),
                        index,
                        value,
                    });
                }
            }
            for (slot, matrix) in schema.matrices.iter().zip(&matrices) {
                if let Some((index, value)) = matrix
                    .data
                    .iter()
                    .copied()
                    .enumerate()
                    .find(|(_, v)| !v.is_finite())
                {
                    return Err(BindError::NonFinite {
                        key: slot.key.clone(),
                        index,
                        value,
                    });
                }
            }
        }
        let n_obs = observations.first().map_or_else(
            || {
                vectors
                    .first()
                    .map_or_else(|| matrices.first().map_or(1, |m| m.n_rows), |v| v.len())
            },
            |v| v.len(),
        );
        Ok(Self {
            vectors,
            observations,
            matrices,
            schema: schema.clone(),
            n_obs,
            id: id.into(),
        })
    }

    /// Whether two bindings share the immutable allocation for a named payload.
    /// Equal copied data returns false; no allocation addresses are exposed.
    pub fn shares_payload_with(&self, other: &Self, key: &str) -> bool {
        let vector = |binding: &Self| {
            binding
                .schema
                .vectors
                .iter()
                .zip(&binding.vectors)
                .chain(
                    binding
                        .schema
                        .observations
                        .iter()
                        .zip(&binding.observations),
                )
                .find(|(slot, _)| slot.key == key)
                .map(|(_, values)| Arc::clone(values))
        };
        if let (Some(a), Some(b)) = (vector(self), vector(other)) {
            return Arc::ptr_eq(&a, &b);
        }
        let matrix = |binding: &Self| {
            binding
                .schema
                .matrices
                .iter()
                .zip(&binding.matrices)
                .find(|(slot, _)| slot.key == key)
                .map(|(_, matrix)| Arc::clone(&matrix.data))
        };
        match (matrix(self), matrix(other)) {
            (Some(a), Some(b)) => Arc::ptr_eq(&a, &b),
            _ => false,
        }
    }

    /// Compatibility row count for the first observation population.
    pub fn n_obs(&self) -> usize {
        self.n_obs
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn set_id(&mut self, id: impl Into<String>) {
        self.id = id.into();
    }

    /// Key a fit's `seed` to the data it is fitted to, for the reason [`data_seed`] gives.
    ///
    /// The key is the observations, one response after another with their lengths, and not
    /// the predictors. A model without a likelihood can still use data in a potential,
    /// which does not say what was observed, so then all of its data counts. Without data
    /// the seed is returned as it is.
    pub(crate) fn fit_seed(&self, seed: u64) -> u64 {
        let mut data: Vec<&[f64]> = self.observations.iter().map(|v| &v[..]).collect();
        if data.is_empty() {
            data.extend(self.vectors.iter().map(|v| &v[..]));
            data.extend(self.matrices.iter().map(|m| &m.data[..]));
        }
        if data.is_empty() {
            return seed;
        }
        let keyed = data
            .into_iter()
            .flat_map(|values| std::iter::once(values.len() as f64).chain(values.iter().copied()));
        data_seed(seed, keyed)
    }

    /// The column names of each matrix that has them, by data key.
    pub fn matrix_columns(&self) -> HashMap<String, Arc<[String]>> {
        self.schema
            .matrices
            .iter()
            .zip(&self.matrices)
            .filter_map(|(slot, matrix)| Some((slot.key.clone(), matrix.columns.clone()?)))
            .collect()
    }

    /// Name the columns of the matrices in `columns`, by data key. Every other
    /// matrix is left without names, and a key that is no matrix of this
    /// binding is ignored. An error leaves the binding as it was.
    pub fn set_matrix_columns(
        &mut self,
        columns: &HashMap<String, Arc<[String]>>,
    ) -> Result<(), BindError> {
        let mut matrices = self.matrices.clone();
        for (slot, matrix) in self.schema.matrices.iter().zip(&mut matrices) {
            matrix.columns = columns.get(&slot.key).cloned();
            matrix.check_columns(&slot.key)?;
        }
        self.matrices = matrices;
        Ok(())
    }

    /// Recheck the binding's structural identity and internal payload shapes
    /// before it enters evaluator code. `DataBinding` fields are opaque so all
    /// externally constructible values have already passed `bind()`.
    pub fn validate_for(&self, graph: &crate::graph::Graph) -> Result<(), BindError> {
        if self.schema != graph.schema {
            return Err(BindError::SchemaMismatch);
        }
        let mut dimensions: HashMap<&str, usize> = HashMap::new();
        for (slot, len) in self
            .schema
            .observations
            .iter()
            .zip(&self.observations)
            .map(|(s, v)| (s, v.len()))
            .chain(
                self.schema
                    .vectors
                    .iter()
                    .zip(&self.vectors)
                    .map(|(s, v)| (s, v.len())),
            )
            .chain(
                self.schema
                    .matrices
                    .iter()
                    .zip(&self.matrices)
                    .map(|(s, m)| (s, m.n_rows)),
            )
        {
            if let Some(expected) = dimensions.insert(&slot.dim, len) {
                if expected != len {
                    return Err(BindError::LengthMismatch {
                        key: slot.key.clone(),
                        len,
                        expected,
                        expected_from: slot.dim.clone(),
                    });
                }
            }
        }
        // `bind()` refuses an empty payload, but `from_graph` builds a binding
        // from whatever a hand-built graph carries, and an empty vector gives
        // the vector ops that read it no elements to hold: the evaluator would
        // classify them as scalars and fall into an unreachable arm.
        let slot_key = |slots: &[DataSlot], index: usize, kind: &str| {
            slots
                .get(index)
                .map_or_else(|| format!("{kind} slot {index}"), |slot| slot.key.clone())
        };
        for (index, values) in self.observations.iter().enumerate() {
            if values.is_empty() {
                return Err(BindError::Empty {
                    key: slot_key(&self.schema.observations, index, "observation"),
                });
            }
        }
        for (index, values) in self.vectors.iter().enumerate() {
            if values.is_empty() {
                return Err(BindError::Empty {
                    key: slot_key(&self.schema.vectors, index, "data vector"),
                });
            }
        }
        for (index, matrix) in self.matrices.iter().enumerate() {
            if matrix.n_rows == 0 || matrix.n_cols == 0 {
                return Err(BindError::Empty {
                    key: slot_key(&self.schema.matrices, index, "matrix"),
                });
            }
        }
        for (index, matrix) in self.matrices.iter().enumerate() {
            if matrix.n_rows.checked_mul(matrix.n_cols) != Some(matrix.data.len()) {
                return Err(BindError::RaggedMatrix {
                    key: format!("binding matrix slot {index}"),
                    n_rows: matrix.n_rows,
                    n_cols: matrix.n_cols,
                    values: matrix.data.len(),
                });
            }
        }
        // Group indices select parameters by value, so a binding whose indices
        // fall outside the group count is as malformed as one with the wrong
        // length; refuse it here rather than leave it to the evaluator.
        for node in &graph.nodes {
            let crate::graph::Op::Gather {
                n_params, indices, ..
            } = &node.op
            else {
                continue;
            };
            let Some(crate::graph::Op::Data(data_index)) =
                graph.nodes.get(indices.0).map(|node| &node.op)
            else {
                continue;
            };
            let Some(values) = self.vectors.get(*data_index) else {
                continue;
            };
            if let Some((index, value)) = values
                .iter()
                .copied()
                .enumerate()
                .find(|(_, x)| !is_group_index(*x, *n_params))
            {
                return Err(BindError::InvalidGroupIndex {
                    key: slot_key(&self.schema.vectors, *data_index, "data vector"),
                    index,
                    value,
                    n_groups: *n_params,
                });
            }
        }
        for node in &graph.nodes {
            let crate::graph::Op::ObsLogP {
                family,
                obs_data_idx,
                ..
            } = &node.op
            else {
                continue;
            };
            let values = self
                .observations
                .get(*obs_data_idx)
                .ok_or(BindError::SchemaMismatch)?;
            let (family_name, requirement, invalid): (&str, &'static str, fn(f64) -> bool) =
                match family {
                    crate::graph::ObsFamily::Normal => {
                        ("Normal", "finite", |value| !value.is_finite())
                    }
                    crate::graph::ObsFamily::BernoulliLogit => {
                        ("Bernoulli-logit", "binary (0 or 1)", |value| {
                            !value.is_finite() || (value != 0.0 && value != 1.0)
                        })
                    }
                    crate::graph::ObsFamily::PoissonLog => {
                        ("Poisson-log", "non-negative integers", |value| {
                            !value.is_finite() || value < 0.0 || value.fract() != 0.0
                        })
                    }
                    crate::graph::ObsFamily::ExponentialLog => {
                        ("Exponential", "non-negative", |value| {
                            !value.is_finite() || value < 0.0
                        })
                    }
                    crate::graph::ObsFamily::LogNormal => {
                        ("LogNormal", "strictly positive", |value| {
                            !value.is_finite() || value <= 0.0
                        })
                    }
                    crate::graph::ObsFamily::NegativeBinomialLog => {
                        ("NegativeBinomial", "non-negative integers", |value| {
                            !value.is_finite() || value < 0.0 || value.fract() != 0.0
                        })
                    }
                };
            if let Some((index, value)) = values
                .iter()
                .copied()
                .enumerate()
                .find(|(_, value)| invalid(*value))
            {
                let likelihood = graph
                    .schema
                    .observations
                    .get(*obs_data_idx)
                    .and_then(|slot| match &slot.kind {
                        SlotKind::Observation { likelihood } => Some(likelihood.clone()),
                        SlotKind::Vector | SlotKind::Matrix { .. } => None,
                    })
                    .unwrap_or_else(|| family_name.to_string());
                return Err(BindError::InvalidObservation {
                    likelihood,
                    family: family_name.to_string(),
                    index,
                    value,
                    requirement,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::Evaluator;
    use crate::graph::Graph;
    use std::sync::Arc;

    fn schema() -> DataSchema {
        DataSchema {
            observations: vec![DataSlot {
                key: "y".into(),
                kind: SlotKind::Observation {
                    likelihood: "y_obs".into(),
                },
                dim: "obs".into(),
            }],
            vectors: vec![DataSlot {
                key: "x".into(),
                kind: SlotKind::Vector,
                dim: "obs".into(),
            }],
            matrices: vec![DataSlot {
                key: "X".into(),
                kind: SlotKind::Matrix { n_cols: 2 },
                dim: "obs".into(),
            }],
        }
    }

    fn inputs(n: usize) -> DataInputs {
        DataInputs {
            vectors: HashMap::from([
                ("x".into(), Arc::from(vec![1.0; n])),
                ("y".into(), Arc::from(vec![2.0; n])),
            ]),
            matrices: HashMap::from([(
                "X".into(),
                MatrixBinding {
                    data: Arc::from(vec![1.0; n * 2]),
                    n_rows: n,
                    n_cols: 2,
                    columns: None,
                },
            )]),
        }
    }

    #[test]
    fn row_count_is_binding_not_structure() {
        let a = DataBinding::bind(&schema(), inputs(3), "a", true, true).unwrap();
        let b = DataBinding::bind(&schema(), inputs(7), "b", true, true).unwrap();
        assert_eq!((a.n_obs, b.n_obs), (3, 7));
    }

    #[test]
    fn reports_schema_errors_actionably() {
        let mut missing = inputs(3);
        missing.vectors.remove("y");
        assert!(DataBinding::bind(&schema(), missing, "x", true, true)
            .unwrap_err()
            .to_string()
            .contains("missing required"));
        let mut wrong_cols = inputs(3);
        wrong_cols.matrices.insert(
            "X".into(),
            MatrixBinding {
                data: Arc::from(vec![1.0; 9]),
                n_rows: 3,
                n_cols: 3,
                columns: None,
            },
        );
        assert!(DataBinding::bind(&schema(), wrong_cols, "x", true, true)
            .unwrap_err()
            .to_string()
            .contains("expected 2"));
        let mut nan = inputs(3);
        nan.vectors
            .insert("x".into(), Arc::from(vec![1.0, f64::NAN, 2.0]));
        assert!(DataBinding::bind(&schema(), nan, "x", true, true)
            .unwrap_err()
            .to_string()
            .contains("non-finite"));
    }

    #[test]
    fn evaluator_rebinds_row_count_while_arc_shares_structure() {
        let mut graph = Graph::new();
        let beta = graph.add_param("beta");
        let zero = graph.add_constant(0.0);
        let one = graph.add_constant(1.0);
        graph.normal_logp(beta, zero, one);
        let x = graph.add_data("x", vec![1.0]);
        let mu = graph.scalar_mul_data(beta, x);
        let obs = graph.add_named_obs_data("y", "obs", vec![1.0]);
        graph.obs_logp_normal(mu, one, obs);
        let structure = Arc::new(graph.structure_only());
        let shared = Arc::clone(&structure);

        let small = DataBinding::bind(
            &structure.schema,
            DataInputs {
                vectors: HashMap::from([
                    ("x".into(), Arc::from(vec![1.0; 2])),
                    ("y".into(), Arc::from(vec![1.0; 2])),
                ]),
                matrices: HashMap::new(),
            },
            "small",
            true,
            true,
        )
        .unwrap();
        let large = DataBinding::bind(
            &structure.schema,
            DataInputs {
                vectors: HashMap::from([
                    ("x".into(), Arc::from(vec![1.0; 6])),
                    ("y".into(), Arc::from(vec![1.0; 6])),
                ]),
                matrices: HashMap::new(),
            },
            "large",
            true,
            true,
        )
        .unwrap();

        let mut evaluator = Evaluator::with_binding(&structure, small);
        evaluator.compute(&structure, &[0.5]);
        let small_logp = evaluator.total_logp;
        evaluator.rebind(&structure, large).unwrap();
        evaluator.compute(&structure, &[0.5]);
        assert!(evaluator.total_logp < small_logp);
        assert!(Arc::ptr_eq(&structure, &shared));
    }

    /// An unexpected key is matched against the closest required key, not the
    /// first one within the edit budget: "xa" is one edit from "x" and two
    /// from "ab", and "ab" sorts first.
    #[test]
    fn unexpected_key_suggests_the_closest_required_key() {
        let mut graph = Graph::new();
        graph.add_data("ab", vec![1.0]);
        graph.add_data("x", vec![1.0]);
        let column = || Arc::from(vec![1.0, 2.0]);
        let error = DataBinding::bind(
            &graph.schema,
            DataInputs {
                vectors: HashMap::from([
                    ("ab".into(), column()),
                    ("x".into(), column()),
                    ("xa".into(), column()),
                ]),
                matrices: HashMap::new(),
            },
            "extra",
            true,
            true,
        )
        .unwrap_err();
        assert_eq!(
            error,
            BindError::UnexpectedKey {
                key: "xa".into(),
                did_you_mean: Some("x".into()),
            }
        );
    }

    #[test]
    fn unexpected_key_suggests_the_key_that_differs_only_in_case() {
        let required = BTreeSet::from(["x", "y", "Price"]);
        for (key, suggestion) in [("Y", "y"), ("PRICE", "Price"), ("prize", "Price")] {
            assert_eq!(
                BindError::unexpected_key(key, &required).to_string(),
                format!("unexpected data key '{key}'; did you mean '{suggestion}'?")
            );
        }
    }

    /// The evaluator caches `ln(y)` for LogNormal observations. A rebind to
    /// new data of the same shape keeps the buffers, and must not keep the
    /// logarithms of the old data with them.
    #[test]
    fn same_shape_rebind_refreshes_cached_lognormal_logs() {
        let mut graph = Graph::new();
        let beta = graph.add_param("beta");
        let one = graph.add_constant(1.0);
        let x = graph.add_data("x", vec![1.0]);
        let mu = graph.scalar_mul_data(beta, x);
        let obs = graph.add_named_obs_data("y", "obs", vec![1.0]);
        graph.obs_logp_lognormal(mu, one, obs);
        let structure = graph.structure_only();
        let bind = |y: Vec<f64>| {
            DataBinding::bind(
                &structure.schema,
                DataInputs {
                    vectors: HashMap::from([
                        ("x".into(), Arc::from(vec![0.5, 1.0, 2.0])),
                        ("y".into(), Arc::from(y)),
                    ]),
                    matrices: HashMap::new(),
                },
                "y",
                true,
                true,
            )
            .unwrap()
        };
        let first = bind(vec![1.0, 2.0, 3.0]);
        let second = bind(vec![0.25, 8.0, 40.0]);

        let mut fresh = Evaluator::with_binding(&structure, second.clone());
        fresh.compute(&structure, &[0.3]);
        let mut rebound = Evaluator::with_binding(&structure, first);
        rebound.compute(&structure, &[0.3]);
        assert_ne!(rebound.total_logp, fresh.total_logp);
        rebound.rebind(&structure, second).unwrap();
        rebound.compute(&structure, &[0.3]);
        assert_eq!(rebound.total_logp.to_bits(), fresh.total_logp.to_bits());
        assert_eq!(rebound.grad, fresh.grad);
    }

    /// The evaluator keeps each Bernoulli-logit and Poisson-log exponential,
    /// and each Normal and LogNormal standardized residual, from the forward
    /// pass for the reverse pass. A same-shape rebind, a call that only runs
    /// the forward pass, and repeated calls at other parameters must all leave
    /// it matching a fresh evaluator to the bit.
    #[test]
    fn cached_observation_values_follow_rebinds_and_parameters() {
        let mut graph = Graph::new();
        let beta = graph.add_param("beta");
        let gamma = graph.add_param("gamma");
        let log_sigma = graph.add_param("log_sigma");
        let sigma = graph.exp(log_sigma);
        let unit = graph.add_constant(1.0);
        let x = graph.add_data("x", vec![1.0]);
        let logit = graph.scalar_mul_data(beta, x);
        let log_rate = graph.scalar_mul_data(gamma, x);
        let yes = graph.add_named_obs_data("yes", "occurs", vec![1.0]);
        let count = graph.add_named_obs_data("count", "counts", vec![1.0]);
        let level = graph.add_named_obs_data("level", "levels", vec![1.0]);
        let size = graph.add_named_obs_data("size", "sizes", vec![1.0]);
        graph.obs_logp_bernoulli_logit(logit, yes);
        graph.obs_logp_poisson_log(log_rate, count);
        // Normal terms with an inferred and a constant scale, and LogNormal.
        graph.obs_logp_normal(logit, sigma, level);
        graph.obs_logp_normal(log_rate, unit, level);
        graph.obs_logp_lognormal(log_rate, sigma, size);
        let structure = graph.structure_only();
        let bind = |yes: Vec<f64>, count: Vec<f64>| {
            let level = count.iter().map(|c| 0.5 * c - 1.0).collect::<Vec<_>>();
            let size = count.iter().map(|c| c + 0.25).collect::<Vec<_>>();
            DataBinding::bind(
                &structure.schema,
                DataInputs {
                    vectors: HashMap::from([
                        ("x".into(), Arc::from(vec![0.5, -1.0, 2.0, 0.0])),
                        ("yes".into(), Arc::from(yes)),
                        ("count".into(), Arc::from(count)),
                        ("level".into(), Arc::from(level)),
                        ("size".into(), Arc::from(size)),
                    ]),
                    matrices: HashMap::new(),
                },
                "",
                true,
                true,
            )
            .unwrap()
        };
        let first = bind(vec![1.0, 0.0, 1.0, 1.0], vec![0.0, 3.0, 1.0, 7.0]);
        let second = bind(vec![0.0, 0.0, 1.0, 0.0], vec![2.0, 0.0, 5.0, 1.0]);
        // The log density and every gradient component as bits, so a sign of
        // zero or a NaN payload cannot pass as equal.
        let bits = |evaluator: &Evaluator| {
            let grad = evaluator
                .grad
                .iter()
                .map(|g| g.to_bits())
                .collect::<Vec<_>>();
            (evaluator.total_logp.to_bits(), grad)
        };
        let fresh_at = |binding: DataBinding, params: &[f64]| {
            let mut evaluator = Evaluator::with_binding(&structure, binding);
            evaluator.compute(&structure, params);
            bits(&evaluator)
        };
        let mut reused = Evaluator::with_binding(&structure, first.clone());
        reused.compute(&structure, &[0.3, -0.2, 0.1]);
        reused.forward(&structure, &[4.0, 1.5, -2.0]);
        reused.compute(&structure, &[-0.7, 0.4, 0.3]);
        assert_eq!(bits(&reused), fresh_at(first, &[-0.7, 0.4, 0.3]));
        reused.rebind(&structure, second.clone()).unwrap();
        reused.compute(&structure, &[0.9, 0.1, -0.4]);
        assert_eq!(bits(&reused), fresh_at(second, &[0.9, 0.1, -0.4]));
    }

    #[test]
    fn evaluator_rejects_a_binding_from_a_different_schema() {
        let mut graph = Graph::new();
        let beta = graph.add_param("beta");
        let one = graph.add_constant(1.0);
        let x = graph.add_data("x", vec![1.0]);
        let mu = graph.scalar_mul_data(beta, x);
        let obs = graph.add_named_obs_data("y", "obs", vec![1.0]);
        graph.obs_logp_normal(mu, one, obs);
        let structure = graph.structure_only();

        let foreign_schema = DataSchema {
            observations: structure.schema.observations.clone(),
            vectors: vec![DataSlot {
                key: "foreign_x".into(),
                kind: SlotKind::Vector,
                dim: "obs".into(),
            }],
            matrices: Vec::new(),
        };
        let wrong = DataBinding::bind(
            &foreign_schema,
            DataInputs {
                vectors: HashMap::from([
                    ("foreign_x".into(), Arc::from(vec![1.0])),
                    ("y".into(), Arc::from(vec![1.0])),
                ]),
                matrices: HashMap::new(),
            },
            "wrong",
            true,
            true,
        )
        .unwrap();
        let error = match Evaluator::try_with_binding(&structure, wrong) {
            Ok(_) => panic!("binding from another schema was accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("different data schema"));
    }

    #[test]
    fn evaluator_rejects_rebound_observations_outside_likelihood_domain() {
        let mut graph = Graph::new();
        let eta = graph.add_param("eta");
        let eta_vec = graph.scalar_broadcast(eta);
        let obs = graph.add_named_obs_data("y", "conversion", vec![1.0]);
        graph.obs_logp_bernoulli_logit(eta_vec, obs);
        let structure = graph.structure_only();
        let binding = DataBinding::bind(
            &structure.schema,
            DataInputs {
                vectors: HashMap::from([("y".into(), Arc::from(vec![0.5]))]),
                matrices: HashMap::new(),
            },
            "invalid",
            true,
            true,
        )
        .unwrap();

        let error = match Evaluator::try_with_binding(&structure, binding) {
            Ok(_) => panic!("invalid Bernoulli observations were accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("requires binary"));
        assert!(error.to_string().contains("conversion"));
    }

    #[test]
    fn rebound_observation_boundaries_use_exact_support() {
        let mut lognormal = Graph::new();
        let mu = lognormal.add_param("mu");
        let mu_vec = lognormal.scalar_broadcast(mu);
        let sigma = lognormal.add_constant(1.0);
        let obs = lognormal.add_named_obs_data("y", "duration", vec![1.0]);
        lognormal.obs_logp_lognormal(mu_vec, sigma, obs);
        let structure = lognormal.structure_only();
        let tiny_positive = DataBinding::bind(
            &structure.schema,
            DataInputs {
                vectors: HashMap::from([("y".into(), Arc::from(vec![1e-12]))]),
                matrices: HashMap::new(),
            },
            "tiny-positive",
            true,
            true,
        )
        .unwrap();
        assert!(Evaluator::try_with_binding(&structure, tiny_positive).is_ok());

        let mut exponential = Graph::new();
        let eta = exponential.add_param("eta");
        let eta_vec = exponential.scalar_broadcast(eta);
        let obs = exponential.add_named_obs_data("y", "waiting_time", vec![1.0]);
        exponential.obs_logp_exponential_log(eta_vec, obs);
        let structure = exponential.structure_only();
        let tiny_negative = DataBinding::bind(
            &structure.schema,
            DataInputs {
                vectors: HashMap::from([("y".into(), Arc::from(vec![-1e-12]))]),
                matrices: HashMap::new(),
            },
            "tiny-negative",
            true,
            true,
        )
        .unwrap();
        let error = match Evaluator::try_with_binding(&structure, tiny_negative) {
            Ok(_) => panic!("negative Exponential observation was accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("requires non-negative"));
    }
}
