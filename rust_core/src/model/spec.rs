//! The declarative model definition: priors, likelihoods, expressions and
//! the errors every model operation reports.
use crate::data::BindError;
use crate::graph::Graph;
use crate::param_ref::ParamRefError;
use std::collections::{BTreeSet, HashMap};

pub type Data1d = HashMap<String, Vec<f64>>;
pub type Data2d = HashMap<String, (Vec<f64>, usize, usize)>;
pub(super) type LinearTerms = Vec<(String, String)>;
pub type ModelResult<T> = Result<T, ModelError>;
#[derive(Debug, Clone, PartialEq)]
pub enum ModelError {
    Invalid(String),
    Parameter(String),
}
impl ModelError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
    pub fn parameter(message: impl Into<String>) -> Self {
        Self::Parameter(message.into())
    }
}
impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(s) | Self::Parameter(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for ModelError {}
pub(super) fn param_error(error: ParamRefError) -> ModelError {
    ModelError::parameter(error.to_string())
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    #[serde(serialize_with = "serialize_sorted")]
    pub dimensions: HashMap<String, String>,
    pub potentials: Vec<(String, MuExpr)>,
    pub deterministics: Vec<(String, MuExpr)>,
    pub priors: Vec<PriorSpec>,
    pub likelihoods: Vec<LikelihoodSpec>,
    #[serde(skip)]
    pub bound_data_1d: HashMap<String, Vec<f64>>,
    #[serde(skip)]
    pub bound_data_2d: HashMap<String, (Vec<f64>, usize, usize)>,
}

/// Serialise a map in key order, so the same model always writes the same
/// artifact bytes.
fn serialize_sorted<S: serde::Serializer>(
    map: &HashMap<String, String>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serde::Serialize::serialize(
        &map.iter().collect::<std::collections::BTreeMap<_, _>>(),
        serializer,
    )
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub enum DisplayParamSpec {
    Raw {
        name: String,
        raw_index: usize,
    },
    DerivedNonCenteredNormal {
        name: String,
        raw_index: usize,
        mu: HyperParam,
        sigma: HyperParam,
    },
}

#[derive(Debug, Clone)]
pub struct CompiledDefinition {
    pub graph: Graph,
    pub likelihood_names: Vec<String>,
    pub display_params: Vec<DisplayParamSpec>,
    pub auto_vector_params: HashMap<String, usize>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum HyperParam {
    Const(f64),
    /// Name of a parameter whose value node (post-transform) is used as the hyperparameter.
    Param(String),
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub enum PriorSpec {
    Normal {
        name: String,
        mu: HyperParam,
        sigma: HyperParam,
    },
    HalfNormal {
        name: String,
        sigma: HyperParam,
    },
    Exponential {
        name: String,
        rate: HyperParam,
    },
    LogNormal {
        name: String,
        mu: HyperParam,
        sigma: HyperParam,
    },
    StudentT {
        name: String,
        nu: f64,
        mu: f64,
        sigma: f64,
    },
    Uniform {
        name: String,
        lower: f64,
        upper: f64,
    },
    Bernoulli {
        name: String,
        p: f64,
    },
    Poisson {
        name: String,
        lam: f64,
    },
    Gamma {
        name: String,
        alpha: f64,
        beta: f64,
    },
    Beta {
        name: String,
        alpha: f64,
        beta: f64,
    },
    VectorNormal {
        name: String,
        n: usize,
        mu: f64,
        sigma: f64,
    },
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum SigmaSpec {
    Const(f64),
    Param(String),
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum LikelihoodFamily {
    Normal,
    BernoulliLogit,
    PoissonLog,
    ExponentialLog,
    LogNormal,
    NegativeBinomialLog,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LikelihoodSpec {
    pub family: LikelihoodFamily,
    pub name: String,
    pub mu_expr: MuExpr,
    pub sigma: Option<SigmaSpec>,
    pub observed_key: String,
}

/// The deepest expression a model accepts, in nested operations.
///
/// Dropping a [`MuExpr`] recurses, on the stack of whichever thread holds it:
/// 32 bytes an operation in a release build and about 100 in a debug one,
/// measured on x86-64, so 0.4 MB and 1.2 MB here, within the 2 MiB `std::thread`
/// gives. Everything else a model does with one keeps its own list of pending
/// operations or, to read and write JSON, runs on a stack sized for it.
///
/// The limit is above the 11,800 or so operations that could be compiled on an
/// 8 MiB stack before it existed, except that a plain sum of `b * x` terms
/// could then have about 35,000.
pub const MAX_EXPRESSION_DEPTH: usize = 12_000;

/// A predictor, potential or deterministic, as a tree of operations.
///
/// An expression nested deeper than [`MAX_EXPRESSION_DEPTH`] can be built, but
/// not compiled or saved, and dropping one can overflow the stack.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub enum MuExpr {
    Data(String),
    Gather {
        param_name: String,
        data_key: String,
    },
    Unary(crate::graph::ElementwiseOp, Box<MuExpr>),
    Binary(crate::graph::ElementwiseOp, Box<MuExpr>, Box<MuExpr>),
    Sum(Box<MuExpr>),
    Const(f64),
    ParamTimesData {
        param_name: String,
        data_key: String,
    },
    /// Element-wise sum of two vector expressions.
    Add(Box<MuExpr>, Box<MuExpr>),
    /// Bare parameter broadcast-added to a vector expression.
    Param(String),
    /// faer-backed matrix-vector multiply: matrix_data_key @ vector_param.
    MatVec {
        param_name: String,
        data_key: String,
    },
}

impl Clone for MuExpr {
    fn clone(&self) -> Self {
        // In reverse, `nodes` gives both operands before their operation,
        // right then left, so the left one is the last built.
        let nodes: Vec<&MuExpr> = self.nodes().collect();
        let mut built: Vec<MuExpr> = Vec::new();
        for node in nodes.into_iter().rev() {
            let mut operand = || Box::new(built.pop().expect("operands come before operations"));
            let copy = match node {
                MuExpr::Unary(op, _) => MuExpr::Unary(*op, operand()),
                MuExpr::Sum(_) => MuExpr::Sum(operand()),
                MuExpr::Binary(op, _, _) => MuExpr::Binary(*op, operand(), operand()),
                MuExpr::Add(_, _) => MuExpr::Add(operand(), operand()),
                MuExpr::Data(key) => MuExpr::Data(key.clone()),
                MuExpr::Const(value) => MuExpr::Const(*value),
                MuExpr::Param(name) => MuExpr::Param(name.clone()),
                MuExpr::Gather {
                    param_name,
                    data_key,
                } => MuExpr::Gather {
                    param_name: param_name.clone(),
                    data_key: data_key.clone(),
                },
                MuExpr::ParamTimesData {
                    param_name,
                    data_key,
                } => MuExpr::ParamTimesData {
                    param_name: param_name.clone(),
                    data_key: data_key.clone(),
                },
                MuExpr::MatVec {
                    param_name,
                    data_key,
                } => MuExpr::MatVec {
                    param_name: param_name.clone(),
                    data_key: data_key.clone(),
                },
            };
            built.push(copy);
        }
        built.pop().expect("an expression has at least one node")
    }
}

impl MuExpr {
    /// The operands of an operation, left then right; none for a leaf.
    pub(super) fn operands(&self) -> [Option<&MuExpr>; 2] {
        match self {
            MuExpr::Unary(_, a) | MuExpr::Sum(a) => [Some(a), None],
            MuExpr::Binary(_, a, b) | MuExpr::Add(a, b) => [Some(a), Some(b)],
            MuExpr::Data(_)
            | MuExpr::Gather { .. }
            | MuExpr::Const(_)
            | MuExpr::ParamTimesData { .. }
            | MuExpr::Param(_)
            | MuExpr::MatVec { .. } => [None, None],
        }
    }

    /// Every operation and leaf, an operation before its operands and the
    /// left operand before the right, without recursion.
    pub fn nodes(&self) -> impl Iterator<Item = &MuExpr> {
        let mut pending = vec![self];
        std::iter::from_fn(move || {
            let node = pending.pop()?;
            pending.extend(node.operands().into_iter().rev().flatten());
            Some(node)
        })
    }

    /// Operations on the longest path from the root to a leaf: 0 for a leaf.
    pub fn depth(&self) -> usize {
        let mut deepest = 0;
        let mut pending = vec![(self, 0)];
        while let Some((node, depth)) = pending.pop() {
            deepest = deepest.max(depth);
            pending.extend(
                node.operands()
                    .into_iter()
                    .flatten()
                    .map(|a| (a, depth + 1)),
            );
        }
        deepest
    }

    /// Refuse an expression nested deeper than [`MAX_EXPRESSION_DEPTH`].
    pub fn validate_depth(&self) -> ModelResult<()> {
        let depth = self.depth();
        if depth <= MAX_EXPRESSION_DEPTH {
            return Ok(());
        }
        Err(ModelError::invalid(format!(
            "expression is nested {depth} operations deep; the limit is \
             {MAX_EXPRESSION_DEPTH}. Use a matrix product (beta @ 'X') for many terms, \
             or add them in groups"
        )))
    }

    pub fn is_scalar(&self) -> bool {
        // Scalar unless some operand outside a sum varies by observation.
        let mut pending = vec![self];
        while let Some(node) = pending.pop() {
            match node {
                MuExpr::Const(_) | MuExpr::Sum(_) | MuExpr::Param(_) => {}
                MuExpr::Data(_)
                | MuExpr::Gather { .. }
                | MuExpr::ParamTimesData { .. }
                | MuExpr::MatVec { .. } => return false,
                MuExpr::Unary(..) | MuExpr::Binary(..) | MuExpr::Add(..) => {
                    pending.extend(node.operands().into_iter().rev().flatten());
                }
            }
        }
        true
    }
}

pub(crate) fn collect_expr_param_names(expr: &MuExpr, out: &mut Vec<String>) {
    out.extend(expr.nodes().filter_map(|node| match node {
        MuExpr::Param(name)
        | MuExpr::ParamTimesData {
            param_name: name, ..
        }
        | MuExpr::MatVec {
            param_name: name, ..
        }
        | MuExpr::Gather {
            param_name: name, ..
        } => Some(name.clone()),
        _ => None,
    }));
}

impl ModelSpec {
    /// Every predictor, potential and deterministic, in that order.
    pub(super) fn expressions(&self) -> impl Iterator<Item = &MuExpr> {
        self.likelihoods
            .iter()
            .map(|likelihood| &likelihood.mu_expr)
            .chain(
                self.potentials
                    .iter()
                    .chain(&self.deterministics)
                    .map(|(_, expr)| expr),
            )
    }

    /// Refuse a model with an expression past [`MAX_EXPRESSION_DEPTH`].
    pub(super) fn validate_depth(&self) -> ModelResult<()> {
        self.expressions().try_for_each(MuExpr::validate_depth)
    }

    pub fn structure_definition(&self) -> Self {
        let mut definition = self.clone();
        definition.bound_data_1d.clear();
        definition.bound_data_2d.clear();
        definition
    }

    /// Refuse data keys supplied with a call that the model does not read, as
    /// [`crate::data::DataBinding::bind`] does: by name, first in name order.
    /// `bound_data_1d` and `bound_data_2d` are not checked and may hold more.
    pub fn reject_unexpected_keys<'a>(
        &self,
        supplied: impl IntoIterator<Item = &'a str>,
    ) -> ModelResult<()> {
        let mut read: BTreeSet<&str> = BTreeSet::new();
        let mut pending: Vec<&MuExpr> = Vec::new();
        for likelihood in &self.likelihoods {
            read.insert(&likelihood.observed_key);
            pending.push(&likelihood.mu_expr);
        }
        pending.extend(self.potentials.iter().map(|(_, expr)| expr));
        pending.extend(self.deterministics.iter().map(|(_, expr)| expr));
        while let Some(expr) = pending.pop() {
            match expr {
                MuExpr::Data(data_key)
                | MuExpr::Gather { data_key, .. }
                | MuExpr::ParamTimesData { data_key, .. }
                | MuExpr::MatVec { data_key, .. } => {
                    read.insert(data_key);
                }
                MuExpr::Unary(_, a) | MuExpr::Sum(a) => pending.push(a),
                MuExpr::Binary(_, a, b) | MuExpr::Add(a, b) => pending.extend([&**a, &**b]),
                MuExpr::Const(_) | MuExpr::Param(_) => {}
            }
        }
        match supplied.into_iter().filter(|key| !read.contains(key)).min() {
            Some(key) => Err(ModelError::invalid(
                BindError::unexpected_key(key, &read).to_string(),
            )),
            None => Ok(()),
        }
    }
}
