//! A fitted graph model and everything computed from its posterior draws:
//! posterior prediction, pointwise log-likelihood and deterministics.
//!
//! The Python `FitResult` is a thin adapter over [`ModelFit`], so a fit made
//! in either language predicts, scores and persists through this one
//! implementation.
use crate::autodiff::Evaluator;
use crate::data::{DataBinding, DataInputs};
use crate::graph::{Graph, ObservationHead, ParamTransform};
use crate::sampler::{check_request_size, SampleResult, MAX_RETAINED_VALUES};
use crate::seeding::{key_draws, posterior_seed, stream_seed, POSTERIOR_PREDICT_SEED_DOMAIN};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

use super::*;

/// Posterior predictions indexed by response, chain, draw, and observation.
pub type Prediction = HashMap<String, Vec<Vec<Vec<f64>>>>;

/// Posterior draws evaluated per worker: large enough to amortise one
/// evaluator's allocation, small enough to spread a single chain over a pool.
const EVALUATION_CHUNK: usize = 64;

#[derive(Clone, Debug)]
pub struct ModelFit {
    model: GraphModel,
    binding: DataBinding,
    raw: Arc<SampleResult>,
    /// Draws in the reported parameter order. When no parameter is derived
    /// this is the same allocation as the raw draws, not a copy.
    pub samples: Arc<SampleResult>,
}

/// Simulated observations at a set of posterior draws.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictiveDraws {
    /// The posterior `(chain, draw)` each row was simulated from, in row order.
    pub coordinates: Vec<(usize, usize)>,
    /// Observations per row, for each likelihood in `likelihood_names` order.
    pub n_obs: Vec<usize>,
    /// One row-major `coordinates.len() × n_obs[i]` block per likelihood.
    pub values: Vec<Vec<f64>>,
}

/// One deterministic evaluated at every posterior draw.
#[derive(Clone, Debug, PartialEq)]
pub struct DeterministicDraws {
    pub name: String,
    /// Elements per draw; zero for a scalar.
    pub len: usize,
    /// Row-major `(chain, draw[, element])` values.
    pub values: Vec<f64>,
}

impl ModelFit {
    /// Assemble a fit from a model, the data it was fitted to and the
    /// sampler's output, deriving the reported parameters.
    pub fn new(model: GraphModel, binding: DataBinding, raw: SampleResult) -> ModelResult<Self> {
        Self::from_shared(model, binding, Arc::new(raw))
    }

    pub(crate) fn from_shared(
        model: GraphModel,
        binding: DataBinding,
        raw: Arc<SampleResult>,
    ) -> ModelResult<Self> {
        if raw.param_names != model.structure.param_names {
            return Err(ModelError::invalid(
                "posterior parameter names/order differ from the model",
            ));
        }
        binding
            .validate_for(&model.structure)
            .map_err(|e| ModelError::invalid(e.to_string()))?;
        let samples = display_sample_result(&raw, &model.display_params)?;
        Ok(Self {
            model,
            binding,
            raw,
            samples,
        })
    }

    pub fn model(&self) -> &GraphModel {
        &self.model
    }

    /// The data the model was fitted to.
    pub fn binding(&self) -> &DataBinding {
        &self.binding
    }

    /// Draws of the sampled (graph) parameters, before display derivation.
    pub fn raw_samples(&self) -> &Arc<SampleResult> {
        &self.raw
    }

    pub fn num_chains(&self) -> usize {
        self.raw.samples.len()
    }

    fn total_draws(&self) -> usize {
        self.num_chains().saturating_mul(self.num_draws())
    }

    pub fn num_draws(&self) -> usize {
        self.raw.samples.first().map_or(0, Vec::len)
    }

    /// The model structure hydrated with its training data.
    pub fn graph(&self) -> Graph {
        self.model.structure.with_binding(&self.binding)
    }

    /// The stream predictions at `seed` draw from, keyed to this posterior so
    /// that separate fits predicted at one seed do not share their noise.
    fn predictive_rng(&self, seed: u64) -> ChaCha8Rng {
        // Positions, not constrained values: probabilities can all round to 1.
        let draws: Vec<usize> = (0..self.num_draws()).collect();
        let positions = key_draws(&draws).flat_map(|&draw| self.position(0, draw).into_owned());
        let seed = posterior_seed(seed, positions);
        ChaCha8Rng::seed_from_u64(stream_seed(seed, POSTERIOR_PREDICT_SEED_DOMAIN))
    }

    /// The unconstrained sampler position of one posterior draw.
    ///
    /// The stored exact position is preferred: a constrained value may have
    /// rounded onto a transform boundary, where its inverse is infinite or
    /// otherwise lossy.
    pub fn position(&self, chain: usize, draw: usize) -> Cow<'_, [f64]> {
        match &self.raw.unconstrained_samples {
            Some(positions) => Cow::Borrowed(&positions[chain][draw]),
            None => Cow::Owned(constrained_draw_to_raw(
                &self.raw.samples[chain][draw],
                &self.model.structure.param_transforms,
            )),
        }
    }

    /// Refuse a matrix whose columns are named otherwise, or in another order,
    /// than the training matrix's: a product multiplies columns by position, so
    /// each would meet another column's coefficient. There is nothing to compare
    /// when either matrix has no names.
    ///
    /// The names are taken from `inputs`: a graph has none, and those the fit
    /// cannot compare are no reason to refuse the matrix.
    fn match_columns(&self, inputs: &mut DataInputs) -> ModelResult<()> {
        let slots = &self.model.structure.schema.matrices;
        for (slot, matrix) in slots.iter().zip(&self.binding.matrices) {
            let given = inputs
                .matrices
                .get_mut(&slot.key)
                .and_then(|matrix| matrix.columns.take());
            if let (Some(trained), Some(given)) = (&matrix.columns, given) {
                if *trained != given {
                    return Err(ModelError::invalid(format!(
                        "matrix '{}': future features {given:?} must match training order \
                         {trained:?}",
                        slot.key
                    )));
                }
            }
        }
        Ok(())
    }

    /// The graph predictions are evaluated on: the training data when neither
    /// inputs nor sizes are given, otherwise the training structure bound to them.
    /// A matrix in `inputs` with column names must have the names of the training
    /// matrix, in the same order, if that one has names. The graph itself has
    /// none, so nothing checks the columns of one built in any other way.
    pub fn prediction_graph(
        &self,
        inputs: Option<DataInputs>,
        sizes: Option<HashMap<String, usize>>,
    ) -> ModelResult<Graph> {
        self.prediction_graph_for_samples(None, inputs, sizes)
    }

    /// [`Self::prediction_graph`] for a [`Self::posterior_predictive`] call
    /// with the same `n_samples`: only the draws it uses count toward the
    /// size limit.
    pub fn prediction_graph_for_samples(
        &self,
        n_samples: Option<usize>,
        mut inputs: Option<DataInputs>,
        sizes: Option<HashMap<String, usize>>,
    ) -> ModelResult<Graph> {
        if let Some(inputs) = &mut inputs {
            self.match_columns(inputs)?;
        }
        let graph = self.graph();
        if let Some(sizes) = &sizes {
            // Every prediction holds one value per posterior draw used and
            // observation, so refuse a size that could never be simulated
            // before its placeholder response is allocated.
            let total = self.total_draws();
            let draws = n_samples.unwrap_or(total).min(total).max(1);
            for &size in sizes.values() {
                check_draw_values("prediction", draws, &[size])?;
            }
            if n_samples.is_some() {
                // For few draws that leaves room for large placeholders, one
                // per likelihood, so count the likelihoods together here too.
                let responses = graph.schema.observations.iter();
                let per_draw: Vec<usize> = responses
                    .filter_map(|slot| sizes.get(&slot.dim).copied())
                    .collect();
                check_draw_values("prediction", draws, &per_draw)?;
            }
        }
        if inputs.is_none() && sizes.is_none() {
            graph
                .validate_shapes()
                .map_err(|e| ModelError::invalid(e.to_string()))?;
            return Ok(graph);
        }
        bind_prediction(
            &graph,
            inputs.unwrap_or_default(),
            sizes.unwrap_or_default(),
        )
    }

    /// Predict at new inputs, keeping the posterior's chain and draw axes.
    /// Response placeholders are constructed internally.
    pub fn predict(
        &self,
        inputs: DataInputs,
        sizes: HashMap<String, usize>,
        seed: u64,
        expected: bool,
    ) -> ModelResult<Prediction> {
        let graph = self.prediction_graph(Some(inputs), Some(sizes))?;
        let draws = self.posterior_predictive(&graph, None, seed, expected)?;
        let (chains, n_draws) = (self.num_chains(), self.num_draws());
        Ok(self
            .model
            .likelihood_names
            .iter()
            .zip(draws.values)
            .zip(draws.n_obs)
            .map(|((name, values), n_obs)| {
                let mut rows = values.chunks(n_obs.max(1)).map(<[f64]>::to_vec);
                let nested = (0..chains)
                    .map(|_| rows.by_ref().take(n_draws).collect())
                    .collect();
                (name.clone(), nested)
            })
            .collect())
    }

    /// Posterior-predictive simulation on a flat draw axis.
    ///
    /// Draws are taken chain-major; when `n_samples` asks for fewer than were
    /// sampled, that many are chosen without replacement and kept in
    /// chain-major order. `expected` returns each observation's mean instead
    /// of a simulated value. The stream is keyed by `seed` and this
    /// posterior, so a seeded call reproduces exactly.
    pub fn posterior_predictive(
        &self,
        graph: &Graph,
        n_samples: Option<usize>,
        seed: u64,
        expected: bool,
    ) -> ModelResult<PredictiveDraws> {
        let mut rng = self.predictive_rng(seed);
        let all_draws: Vec<(usize, usize)> = self
            .raw
            .samples
            .iter()
            .enumerate()
            .flat_map(|(chain, draws)| (0..draws.len()).map(move |draw| (chain, draw)))
            .collect();
        let coordinates = select_posterior_draw_indices(all_draws.len(), n_samples, &mut rng)
            .into_iter()
            .map(|index| all_draws[index])
            .collect();
        self.simulate(graph, coordinates, expected, &mut rng)
    }

    /// Posterior-predictive simulation on the posterior's own
    /// `(chain, draw, obs)` grid, at the training data.
    ///
    /// When `n_samples` asks for fewer draws than were sampled, the thinning
    /// is chain-stratified: one shared set of per-chain draw indices is kept
    /// in every chain, so the block stays rectangular and every chain is
    /// represented equally. A request smaller than the chain count still
    /// keeps one draw per chain. The second value holds the retained draw
    /// indices in increasing order.
    pub fn posterior_predictive_grid(
        &self,
        n_samples: Option<usize>,
        seed: u64,
    ) -> ModelResult<(PredictiveDraws, Vec<usize>)> {
        let graph = self.prediction_graph(None, None)?;
        let mut rng = self.predictive_rng(seed);
        let (n_chains, n_draws) = (self.num_chains(), self.num_draws());
        let per_chain = match n_samples {
            Some(requested) if n_chains > 0 => (requested / n_chains).max(1).min(n_draws),
            _ => n_draws,
        };
        let retained = select_posterior_draw_indices(n_draws, Some(per_chain), &mut rng);
        let coordinates = (0..n_chains)
            .flat_map(|chain| retained.iter().map(move |&draw| (chain, draw)))
            .collect();
        let draws = self.simulate(&graph, coordinates, false, &mut rng)?;
        Ok((draws, retained))
    }

    /// Forward-simulate every likelihood at the given posterior coordinates.
    fn simulate<R: Rng + ?Sized>(
        &self,
        graph: &Graph,
        coordinates: Vec<(usize, usize)>,
        expected: bool,
        rng: &mut R,
    ) -> ModelResult<PredictiveDraws> {
        let heads = graph.observation_heads();
        let n_obs: Vec<usize> = heads.iter().map(|head| head.n_obs).collect();
        check_draw_values("posterior prediction", coordinates.len(), &n_obs)?;
        let mut evaluator =
            Evaluator::try_new(graph).map_err(|error| ModelError::invalid(error.to_string()))?;
        let mut values: Vec<Vec<f64>> = heads
            .iter()
            .map(|head| Vec::with_capacity(coordinates.len() * head.n_obs))
            .collect();
        for &(chain, draw) in &coordinates {
            evaluator.forward(graph, &self.position(chain, draw));
            for (block, head) in values.iter_mut().zip(&heads) {
                let aux = head.aux.map(|node| evaluator.scalar_at(node));
                for i in 0..head.n_obs {
                    let eta = evaluator.vec_elem(head.linpred, i);
                    block.push(
                        if expected {
                            crate::observation::mean(head.family, eta, aux)
                        } else {
                            crate::observation::sample(head.family, eta, aux, rng)
                        }
                        .map_err(|error| {
                            ModelError::invalid(format!("likelihood '{}': {error}", head.name))
                        })?,
                    );
                }
            }
        }
        Ok(PredictiveDraws {
            coordinates,
            n_obs: heads.iter().map(|head| head.n_obs).collect(),
            values,
        })
    }

    /// Pointwise log-likelihood of every training observation at every
    /// posterior draw: one row-major `(chain, draw, obs)` block per
    /// likelihood, in `likelihood_names` order. This is the group ArviZ uses
    /// for LOO and WAIC.
    pub fn log_likelihood(&self) -> ModelResult<Vec<Vec<f64>>> {
        let graph = self.prediction_graph(None, None)?;
        let heads = graph.observation_heads();
        let n_obs: Vec<usize> = heads.iter().map(|head| head.n_obs).collect();
        check_draw_values("log-likelihood", self.total_draws(), &n_obs)?;
        self.evaluate_chunks(&graph, heads.len(), |evaluator, blocks| {
            for (block, head) in blocks.iter_mut().zip(&heads) {
                pointwise_log_likelihood(evaluator, &graph, head, block)?;
            }
            Ok(())
        })
    }

    /// Every deterministic evaluated at every posterior draw on `graph`
    /// (the training data, or a [`Self::prediction_graph`]).
    ///
    /// A nonfinite value is a failed computation, not a result -- the same
    /// standard the sampler holds the parameters to.
    pub fn deterministics(&self, graph: &Graph) -> ModelResult<Vec<DeterministicDraws>> {
        let evaluator =
            Evaluator::try_new(graph).map_err(|error| ModelError::invalid(error.to_string()))?;
        let lens: Vec<usize> = graph
            .deterministics
            .iter()
            .map(|(_, node)| evaluator.node_len(*node))
            .collect();
        let widths: Vec<usize> = lens.iter().map(|len| (*len).max(1)).collect();
        check_draw_values("deterministics", self.total_draws(), &widths)?;
        let values = self.evaluate_chunks(graph, lens.len(), |evaluator, blocks| {
            for ((block, (_, node)), len) in blocks.iter_mut().zip(&graph.deterministics).zip(&lens)
            {
                block.extend((0..(*len).max(1)).map(|i| evaluator.vec_elem(*node, i)));
            }
            Ok(())
        })?;
        let n_draws = self.num_draws();
        graph
            .deterministics
            .iter()
            .zip(lens)
            .zip(values)
            .map(|(((name, _), len), values)| {
                if let Some(index) = values.iter().position(|value| !value.is_finite()) {
                    let flat_draw = index / len.max(1);
                    return Err(ModelError::invalid(format!(
                        "deterministic '{name}' is nonfinite at chain {}, draw {}",
                        flat_draw / n_draws.max(1),
                        flat_draw % n_draws.max(1)
                    )));
                }
                Ok(DeterministicDraws {
                    name: name.clone(),
                    len,
                    values,
                })
            })
            .collect()
    }

    /// Run a forward pass at every posterior draw, chain-major, and let
    /// `record` append that draw's outputs to each of `n_outputs` blocks.
    ///
    /// Draws are split into chunks evaluated in parallel, each with one
    /// evaluator, and the chunks' blocks are concatenated in draw order, so
    /// the result does not depend on the pool.
    fn evaluate_chunks<F>(
        &self,
        graph: &Graph,
        n_outputs: usize,
        record: F,
    ) -> ModelResult<Vec<Vec<f64>>>
    where
        F: Fn(&mut Evaluator, &mut Vec<Vec<f64>>) -> ModelResult<()> + Sync,
    {
        let n_draws = self.num_draws();
        let total = self.num_chains() * n_draws;
        let starts: Vec<usize> = (0..total).step_by(EVALUATION_CHUNK).collect();
        if starts.is_empty() {
            return Ok(vec![Vec::new(); n_outputs]);
        }
        // Split the graph's data into a binding once, not once per chunk: each
        // chunk's evaluator then shares its `Arc`s instead of copying every
        // data vector and design matrix again.
        let binding = DataBinding::from_graph(graph)
            .map_err(|error| ModelError::invalid(error.to_string()))?;
        let chunks = starts
            .into_par_iter()
            .map(|start| {
                let mut evaluator = Evaluator::try_with_binding(graph, binding.clone())
                    .map_err(|error| ModelError::invalid(error.to_string()))?;
                let mut out = vec![Vec::new(); n_outputs];
                for flat in start..(start + EVALUATION_CHUNK).min(total) {
                    let (chain, draw) = (flat / n_draws, flat % n_draws);
                    evaluator.forward(graph, &self.position(chain, draw));
                    record(&mut evaluator, &mut out)?;
                }
                Ok(out)
            })
            .collect::<ModelResult<Vec<_>>>()?;
        let mut blocks = vec![Vec::new(); n_outputs];
        for chunk in chunks {
            for (block, part) in blocks.iter_mut().zip(chunk) {
                block.extend(part);
            }
        }
        Ok(blocks)
    }
}

/// Refuse outputs of `per_draw` values (summed over blocks) at each of
/// `draws` posterior draws above [`MAX_RETAINED_VALUES`].
fn check_draw_values(what: &'static str, draws: usize, per_draw: &[usize]) -> ModelResult<()> {
    let per_draw = per_draw
        .iter()
        .try_fold(0usize, |total, &n| total.checked_add(n))
        .unwrap_or(usize::MAX);
    check_request_size(
        what,
        &[draws, per_draw],
        MAX_RETAINED_VALUES,
        "reduce the draws used, the number of observations or the prediction sizes",
    )
    .map(|_| ())
    .map_err(ModelError::invalid)
}

fn pointwise_log_likelihood(
    evaluator: &Evaluator,
    graph: &Graph,
    head: &ObservationHead,
    out: &mut Vec<f64>,
) -> ModelResult<()> {
    let aux = head.aux.map(|node| evaluator.scalar_at(node));
    for (i, &observed) in graph.obs_vectors[head.obs_data_idx].iter().enumerate() {
        out.push(
            crate::observation::log_density(
                head.family,
                observed,
                evaluator.vec_elem(head.linpred, i),
                aux,
            )
            .map_err(ModelError::invalid)?,
        );
    }
    Ok(())
}

/// `n_samples` of `total_draws` indices without replacement, sorted; all of
/// them, consuming no randomness, when `n_samples` is absent or not smaller.
fn select_posterior_draw_indices<R: Rng + ?Sized>(
    total_draws: usize,
    n_samples: Option<usize>,
    rng: &mut R,
) -> Vec<usize> {
    let n = n_samples.unwrap_or(total_draws).min(total_draws);
    if n >= total_draws {
        return (0..total_draws).collect();
    }
    let mut indices: Vec<usize> = (0..total_draws).collect();
    indices.shuffle(rng);
    indices.truncate(n);
    indices.sort_unstable();
    indices
}

/// The unconstrained value a constrained draw came from.
fn unconstrain(transform: &ParamTransform, value: f64) -> f64 {
    use crate::prior_sampling::logit_stable;
    match transform {
        ParamTransform::Identity => value,
        ParamTransform::Exp => value.ln(),
        ParamTransform::Sigmoid => logit_stable(value),
        ParamTransform::BoundedSigmoid { lower, upper } => {
            logit_stable((value - lower) / (upper - lower))
        }
    }
}

pub(crate) fn constrained_draw_to_raw(draw: &[f64], transforms: &[ParamTransform]) -> Vec<f64> {
    draw.iter()
        .zip(transforms)
        .map(|(&value, transform)| unconstrain(transform, value))
        .collect()
}
