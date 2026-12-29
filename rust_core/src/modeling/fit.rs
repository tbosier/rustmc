//! Fitting a [`Model`] and reporting its draws on the constrained scale.

use super::target::NativeTarget;
use super::Model;
use crate::diagnostics::{self, compute_diagnostics, DiagnosticsReport, FitWarning};
use crate::sampler::{
    check_request_size, with_thread_pool, SampleResult, SamplerConfig, MAX_RETAINED_VALUES,
};
use crate::target::{sample_target, LogDensity};
use rayon::prelude::*;

/// Fit `model` with `config` (NUTS by default, or HMC through
/// `config.sampler`) from random starting points, as
/// [`crate::target::sample_target`] chooses them, and return its draws on
/// the constrained scale.
///
/// Pass `&model` to keep the model. For explicit starting points, build a
/// [`NativeTarget`], call `sample_target` with positions from
/// [`NativeTarget::unconstrain`], and wrap the result with
/// [`NativeFit::new`].
///
/// As with `sample_target`, give fits of separate datasets different seeds.
///
/// Errors if the model's parameters cannot be discovered (see
/// [`NativeTarget::new`]), if sampling fails, or if the model makes
/// different declarations on a later evaluation.
pub fn fit<M: Model>(model: M, config: SamplerConfig) -> Result<NativeFit, String> {
    let target = NativeTarget::new(model)?;
    let threads = config.num_threads;
    let result = sample_target(&target, config, None)?;
    // Constrain the draws on a pool of the size the chains ran with (a new
    // one: `sample_target` has dropped its own), so `num_threads` bounds the
    // whole fit.
    with_thread_pool(threads, || NativeFit::new(&target, result))?
}

/// A fitted model: every parameter's draws on the constrained scale, and the
/// sampler's raw result on the unconstrained scale.
#[derive(Debug, Clone)]
pub struct NativeFit {
    /// The sampler's output: unconstrained draws, named per coordinate, with
    /// its transition telemetry.
    pub result: SampleResult,
    /// One entry per declared parameter, in declaration order.
    pub params: Vec<ParamDraws>,
}

/// One parameter's constrained draws, indexed `(chain, draw, element)`;
/// elements of a matrix are in row-major order.
#[derive(Debug, Clone)]
pub struct ParamDraws {
    pub name: String,
    pub shape: Vec<usize>,
    pub draws: Vec<Vec<Vec<f64>>>,
    element_names: Vec<String>,
    excluded: Vec<bool>,
}

impl ParamDraws {
    /// Element names: `name`, `name[i]`, or `name[i,j]` for a matrix.
    pub fn element_names(&self) -> &[String] {
        &self.element_names
    }

    /// The draws of element `element`, indexed `(chain, draw)`.
    ///
    /// # Panics
    ///
    /// If `element` is not below the number of elements.
    pub fn element(&self, element: usize) -> Vec<Vec<f64>> {
        self.draws
            .iter()
            .map(|chain| chain.iter().map(|draw| draw[element]).collect())
            .collect()
    }
}

impl NativeFit {
    /// Map a result of sampling `target` to the constrained scale, by
    /// evaluating the model once per draw, chains in parallel on the current
    /// rayon pool.
    ///
    /// `result` must come from sampling this target. Only its coordinate
    /// names are checked, so a result from another model with the same names
    /// (a `positive("sigma")` where this one has `real("sigma")`) is mapped
    /// through the wrong transforms without an error.
    pub fn new<M: Model>(target: &NativeTarget<M>, result: SampleResult) -> Result<Self, String> {
        if result.param_names != target.parameter_names() {
            return Err("the result's parameter names are not the target's".into());
        }
        // A matrix has more constrained values than coordinates (`k * k`
        // against `k (k + 1) / 2` for a covariance), so a result within the
        // sampler's limit can still need more than it allows here.
        let per_draw: usize = target
            .parameters()
            .iter()
            .map(|p| p.constrained_len())
            .sum();
        let draws = result.samples.iter().map(Vec::len).max().unwrap_or(0);
        check_request_size(
            "the constrained draws",
            &[result.samples.len(), draws, per_draw],
            MAX_RETAINED_VALUES,
            "use fewer draws or chains",
        )?;
        let per_chain: Vec<Vec<Vec<Vec<f64>>>> = result
            .samples
            .par_iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|draw| target.constrain_values(draw))
                    .collect::<Result<Vec<_>, String>>()
            })
            .collect::<Result<_, String>>()?;
        let params = target
            .parameters()
            .iter()
            .enumerate()
            .map(|(index, spec)| ParamDraws {
                name: spec.name().to_string(),
                shape: spec.shape(),
                draws: per_chain
                    .iter()
                    .map(|chain| chain.iter().map(|draw| draw[index].clone()).collect())
                    .collect(),
                element_names: spec.element_names(),
                excluded: (0..spec.constrained_len())
                    .map(|e| spec.is_summary_excluded(e))
                    .collect(),
            })
            .collect();
        Ok(Self { result, params })
    }

    /// The parameter called `name`.
    pub fn get(&self, name: &str) -> Option<&ParamDraws> {
        self.params.iter().find(|p| p.name == name)
    }

    /// Summary, R-hat, ESS and MCSE of every constrained element, from
    /// [`crate::diagnostics`]. Elements fixed by the transform (the zeros
    /// above a Cholesky factor's diagonal, the 1 at the top left of a
    /// correlation factor) are left out, since they have no spread to
    /// measure, and so are the entries above a covariance matrix's diagonal,
    /// which repeat those below it.
    ///
    /// # Panics
    ///
    /// If the public fields were edited so that `params` no longer has a
    /// draw for every chain and draw of `result`.
    ///
    /// For the unconstrained coordinates the sampler moved in, use
    /// `self.result.diagnostics()`.
    pub fn diagnostics(&self) -> DiagnosticsReport {
        let mut names = Vec::new();
        let mut columns = Vec::new();
        for (p, param) in self.params.iter().enumerate() {
            for (e, name) in param.element_names.iter().enumerate() {
                if !param.excluded[e] {
                    names.push(name.clone());
                    columns.push((p, e));
                }
            }
        }
        let samples: Vec<Vec<Vec<f64>>> = (0..self.result.samples.len())
            .map(|c| {
                (0..self.result.samples[c].len())
                    .map(|d| {
                        columns
                            .iter()
                            .map(|&(p, e)| self.params[p].draws[c][d][e])
                            .collect()
                    })
                    .collect()
            })
            .collect();
        compute_diagnostics(
            &samples,
            &names,
            &self.result.accept_rates,
            self.result.total_divergences(),
        )
    }

    /// Every failed or unavailable check, by the rule
    /// [`diagnostics::fit_warnings`] applies to every engine, over the
    /// constrained elements of [`Self::diagnostics`] and the sampler's
    /// transition telemetry.
    pub fn warnings(&self) -> Vec<FitWarning> {
        let transitions = self.result.transition_diagnostics();
        diagnostics::fit_warnings(
            &self.diagnostics(),
            diagnostics::SamplerTelemetry::Hamiltonian(&transitions),
        )
    }
}
