//! Composable structural models. Each inferred variance is updated by one slice
//! step on its conditional given the others, with every state integrated out by a
//! Kalman filter (see `marginal_filter`). A harmonic whose two variances are both
//! inferred takes one more, on how their sum splits between them. Student-t observations use Gamma
//! precision mixtures with fixed df, drawn given a state path from FFBS.
//! Initial state priors are independent of innovation variances.
use crate::data::check_column_names;
use crate::forecast_common::{
    checked_value_count, dot, forecast_seed, overdispersed_positive, require_finite_observations,
    run_gibbs_chains, sample_inverse_gamma, simulate_draws_from, standard_normal, DrawValues,
    GibbsSchedule, InverseGammaPrior, MAX_MATERIALIZED_VALUES,
    STRUCTURAL_FIT_SEED_DOMAIN as FIT_SEED_DOMAIN,
    STRUCTURAL_FORECAST_SEED_DOMAIN as FORECAST_SEED_DOMAIN, STRUCTURAL_PRIOR_SEED_DOMAIN,
};
use crate::marginal_filter::{
    slice_split, slice_sweep, state_stream, MarginalFilter, VariancePrior,
};
use crate::prior_conflict::{
    check_initial_state, check_seed, conflict_warning, widened_covariance, Drawn,
    InitialStateCheck, Precisions, StateLabel, Sweeps, PRIOR_CONFLICT_THRESHOLD,
};
use crate::seeding::{chain_seed, data_seed};
use crate::state_space::{LinearGaussianStateSpace, StateSpaceError};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Gamma};
use serde::{Deserialize, Serialize};
type Result<T> = std::result::Result<T, StateSpaceError>;
fn invalid(s: &str) -> StateSpaceError {
    StateSpaceError::InvalidParameter(s.into())
}
fn allocation(what: &'static str, factors: &[usize]) -> Result<()> {
    checked_value_count(what, factors, MAX_MATERIALIZED_VALUES)?;
    Ok(())
}

/// `deny_unknown_fields` reaches the `InverseGamma` struct variant; the
/// `Fixed` newtype variant carries no field names for it to act on, and serde
/// already refuses an unrecognised variant name.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum VarianceParameter {
    Fixed(f64),
    InverseGamma { shape: f64, scale: f64 },
}
impl VarianceParameter {
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Fixed(v) if v.is_finite() && v >= 0.0 => Ok(()),
            Self::InverseGamma {shape, scale} if shape.is_finite() && scale.is_finite() && shape > 0.0 && scale > 0.0 => Ok(()),
            _ => Err(invalid("variance requires a finite nonnegative fixed value or positive inverse-gamma shape and scale"))
        }
    }
    fn initial(&self) -> f64 {
        match *self {
            Self::Fixed(v) => v,
            Self::InverseGamma { shape, scale } => scale / (shape + 1.0),
        }
    }
    /// A chain's starting value: the fixed value, or the prior mode spread
    /// over a log-uniform window so that chains start apart.
    fn start<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        match *self {
            Self::Fixed(v) => v,
            Self::InverseGamma { .. } => overdispersed_positive(self.initial(), rng),
        }
    }
    /// The fixed value, or a draw from the prior.
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Result<f64> {
        match *self {
            Self::Fixed(v) => Ok(v),
            Self::InverseGamma { shape, scale } => Ok(sample_inverse_gamma(shape, scale, rng)?),
        }
    }
    /// The prior a slice step updates this variance under, or `None` when it
    /// is fixed.
    fn slice_prior(&self) -> Option<VariancePrior> {
        match *self {
            Self::Fixed(_) => None,
            Self::InverseGamma { shape, scale } => Some(InverseGammaPrior { shape, scale }.into()),
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Component {
    pub name: String,
    pub transition: Vec<f64>,
    pub observation: Vec<f64>,
    pub initial_mean: Vec<f64>,
    pub initial_covariance: Vec<f64>,
    /// One independent variance per coordinate. Equal values do not imply pooling.
    pub innovations: Vec<VarianceParameter>,
    /// Regression observation rows are supplied by the design matrix, in component order.
    pub regression: bool,
}
impl Component {
    /// Whether this component has the shape [`Component::trend`] builds: a
    /// level and a slope, transition `[[1, phi], [0, phi]]` and observation
    /// `[1, 0]`, whatever its damping `phi`.
    pub fn is_trend(&self) -> bool {
        let t = &self.transition;
        t.len() == 4
            && t[0] == 1.0
            && t[2] == 0.0
            && t[1] == t[3]
            && t[1] > 0.0
            && t[1] <= 1.0
            && self.observation == [1.0, 0.0]
            && self.innovations.len() == 2
            && !self.regression
    }
    pub fn level(name: String, innovation: VarianceParameter, mean: f64, variance: f64) -> Self {
        Self {
            name,
            transition: vec![1.0],
            observation: vec![1.0],
            initial_mean: vec![mean],
            initial_covariance: vec![variance],
            innovations: vec![innovation],
            regression: false,
        }
    }
    pub fn trend(
        name: String,
        damping: f64,
        level: VarianceParameter,
        slope: VarianceParameter,
        mean: Vec<f64>,
        covariance: Vec<f64>,
    ) -> Result<Self> {
        if !damping.is_finite() || damping <= 0.0 || damping > 1.0 {
            return Err(invalid("trend damping must lie in (0,1]"));
        }
        Ok(Self {
            name,
            transition: vec![1.0, damping, 0.0, damping],
            observation: vec![1.0, 0.0],
            initial_mean: mean,
            initial_covariance: covariance,
            innovations: vec![level, slope],
            regression: false,
        })
    }
    /// Harmonic pairs rotate by 2*pi*k/period. Fractional periods are supported;
    /// Nyquist and aliased harmonics are rejected (2*harmonics must be < period).
    ///
    /// Each of the `2 * harmonics` state coordinates receives its own copy of
    /// `innovation`, so an inverse-gamma innovation means `2 * harmonics`
    /// separately inferred variances. That is not the usual trigonometric
    /// seasonal (Harvey, 1989), which shares one variance across every
    /// harmonic. It also lets the sine and cosine coordinates of one pair have
    /// different variances, so the seasonal disturbance depends on its phase,
    /// and it needs more data to pin down.
    pub fn seasonal(
        name: String,
        period: f64,
        harmonics: usize,
        innovation: VarianceParameter,
        initial_variance: f64,
    ) -> Result<Self> {
        if !period.is_finite() || harmonics == 0 || 2.0 * harmonics as f64 >= period {
            return Err(invalid(
                "seasonality requires finite period > 2*harmonics > 0",
            ));
        }
        let d = harmonics
            .checked_mul(2)
            .ok_or_else(|| invalid("too many harmonics"))?;
        let square = d
            .checked_mul(d)
            .ok_or_else(|| invalid("too many harmonics"))?;
        allocation("seasonal component", &[square, 3])?;
        let mut t = vec![0.0; square];
        let mut h = vec![0.0; d];
        let mut p = vec![0.0; square];
        for k in 0..harmonics {
            let (s, c) = (std::f64::consts::TAU * (k + 1) as f64 / period).sin_cos();
            let i = 2 * k;
            t[i * d + i] = c;
            t[i * d + i + 1] = s;
            t[(i + 1) * d + i] = -s;
            t[(i + 1) * d + i + 1] = c;
            h[i] = 1.0;
        }
        for i in 0..d {
            p[i * d + i] = initial_variance;
        }
        Ok(Self {
            name,
            transition: t,
            observation: h,
            initial_mean: vec![0.0; d],
            initial_covariance: p,
            // One independent variance per coordinate, not one shared by all
            // harmonics; see the doc comment above.
            innovations: vec![innovation; d],
            regression: false,
        })
    }
    pub fn regression(
        name: String,
        mean: Vec<f64>,
        covariance: Vec<f64>,
        innovations: Vec<VarianceParameter>,
    ) -> Self {
        let d = mean.len();
        let mut t = vec![0.0; d * d];
        for i in 0..d {
            t[i * d + i] = 1.0;
        }
        Self {
            name,
            transition: t,
            observation: vec![0.0; d],
            initial_mean: mean,
            initial_covariance: covariance,
            innovations,
            regression: true,
        }
    }
    /// Fixed stable AR(p) residual coefficients; the explicit initial prior need
    /// not be stationary. Only the leading coordinate receives innovations.
    pub fn ar(
        name: String,
        coefficients: Vec<f64>,
        innovation: VarianceParameter,
        mean: Vec<f64>,
        covariance: Vec<f64>,
    ) -> Result<Self> {
        let d = coefficients.len();
        if d == 0 || coefficients.iter().any(|v| !v.is_finite()) {
            return Err(invalid("AR coefficients must be finite and nonempty"));
        }
        allocation("AR component", &[d, d, 3])?;
        let mut reduced = coefficients.clone();
        while !reduced.is_empty() {
            let k = *reduced.last().unwrap();
            if k.abs() >= 1.0 {
                return Err(invalid("AR coefficients must define a stable process"));
            }
            let n = reduced.len() - 1;
            reduced = (0..n)
                .map(|j| (reduced[j] + k * reduced[n - 1 - j]) / (1.0 - k * k))
                .collect();
        }
        let mut t = vec![0.0; d * d];
        t[..d].copy_from_slice(&coefficients);
        for i in 1..d {
            t[i * d + i - 1] = 1.0;
        }
        let mut h = vec![0.0; d];
        h[0] = 1.0;
        let mut q = vec![VarianceParameter::Fixed(0.0); d];
        q[0] = innovation;
        Ok(Self {
            name,
            transition: t,
            observation: h,
            initial_mean: mean,
            initial_covariance: covariance,
            innovations: q,
            regression: false,
        })
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralConfig {
    pub components: Vec<Component>,
    pub observation_variance: VarianceParameter,
    pub student_df: Option<f64>,
}
#[derive(Clone, Debug)]
pub struct SamplingConfig {
    pub chains: usize,
    pub draws: usize,
    pub warmup: usize,
    pub thinning: usize,
    pub seed: u64,
    pub store_states: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralDraw {
    pub variances: Vec<f64>,
    pub observation_variance: f64,
    pub terminal_state: Vec<f64>,
    pub states: Option<Vec<Vec<f64>>>,
}

impl DrawValues for StructuralDraw {
    fn values(&self) -> Vec<f64> {
        [
            &self.variances[..],
            &[self.observation_variance],
            &self.terminal_state,
        ]
        .concat()
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralPosterior {
    pub config: StructuralConfig,
    pub chains: Vec<Vec<StructuralDraw>>,
    pub training_rows: Vec<Vec<f64>>,
    /// The seed [`fit`] sampled this posterior with, from which a forecast
    /// made without a seed derives its own
    /// ([`crate::seeding::default_forecast_seed`]). `None` for a
    /// prior-predictive posterior and for one loaded from a version 1
    /// artifact, which did not record it.
    #[serde(
        default,
        deserialize_with = "recorded",
        skip_serializing_if = "Option::is_none"
    )]
    pub seed: Option<u64>,
    /// Whether the variances were drawn with the states integrated out, as
    /// [`fit`] draws them. False for a posterior saved by an earlier version,
    /// which drew them given sampled states and mixed slowly, and whose
    /// artifact does not have this field.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub states_integrated_out: bool,
    /// How far the data put the initial state from its prior, which
    /// [`Self::warnings`] reads. The observations are not kept, so [`fit`]
    /// computes it and an artifact carries it, without the first observation.
    /// `None` if it could not be computed or an earlier version saved the
    /// artifact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_state: Option<InitialStateCheck>,
    /// The names of the training design's columns, if it had any, to compare
    /// with those of a future design. [`fit`] is given none, so its caller
    /// sets them, and [`forecast`](Self::forecast) cannot check them.
    #[serde(
        default,
        deserialize_with = "recorded",
        skip_serializing_if = "Option::is_none"
    )]
    pub exog_columns: Option<Vec<String>>,
}
/// A stored seed, count or list of names holds a value when present. Without
/// this, `"seed": null` would read as an absent seed and pass as a version 1
/// posterior, which has no `seed` field at all.
fn recorded<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> std::result::Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}
/// Not reachable from either structural loader today - it is a forecast/smoother
/// result, not part of an artifact - but it derives `Deserialize`, so it is held
/// to the same rule in case it is ever embedded in one.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructuralPaths {
    /// [chain][draw][time][state]
    pub states: Vec<Vec<Vec<Vec<f64>>>>,
    /// [chain][draw][time][component], sums to means.
    pub components: Vec<Vec<Vec<Vec<f64>>>>,
    pub means: Vec<Vec<Vec<f64>>>,
    pub observations: Vec<Vec<Vec<f64>>>,
    pub cumulative: Vec<Vec<Vec<f64>>>,
}
impl StructuralConfig {
    pub fn dimension(&self) -> usize {
        self.components.iter().map(|c| c.initial_mean.len()).sum()
    }
    /// The component that holds one coordinate of the state, and the
    /// coordinate's index in it. `None` past the last.
    fn component_of(&self, mut state: usize) -> Option<(&Component, usize)> {
        for component in &self.components {
            let d = component.initial_mean.len();
            if state < d {
                return Some((component, state));
            }
            state -= d;
        }
        None
    }
    /// The name of one coordinate of the initial state and the arguments of
    /// its component's constructor that set its prior.
    fn state_label(&self, state: usize) -> StateLabel {
        let (component, state) = self
            .component_of(state)
            .expect("the coordinate is one of the model's");
        let owner = format!(" of component '{}'", component.name);
        let (d, t) = (component.initial_mean.len(), &component.transition);
        if component.regression {
            return StateLabel {
                state: format!("initial coefficient {state}{owner}"),
                ..StateLabel::entry("", state)
            };
        }
        if d == 1 && t[0] == 1.0 {
            let level = format!("initial level{owner}");
            return StateLabel::new(&level, "initial_mean", "initial_variance");
        }
        if component.is_trend() {
            let name = ["level", "slope"][state];
            return StateLabel {
                state: format!("initial {name}{owner}"),
                ..StateLabel::entry("", state)
            };
        }
        // A harmonic pair, whose constructor fixes the mean at 0. The sine is
        // positive, which tells it from an autoregression, whose `t[d]` is 1.
        if d >= 2 && t[1] > 0.0 && t[d] == -t[1] {
            return StateLabel {
                mean: None,
                ..StateLabel::new(
                    &format!("initial harmonic coordinate {state}{owner}"),
                    "",
                    "initial_variance",
                )
            };
        }
        StateLabel::entry(&owner, state)
    }
    pub fn features(&self) -> usize {
        self.components
            .iter()
            .filter(|c| c.regression)
            .map(|c| c.initial_mean.len())
            .sum()
    }
    pub fn variance_names(&self) -> Vec<String> {
        self.components
            .iter()
            .flat_map(|c| (0..c.innovations.len()).map(|i| format!("{}.innovation[{i}]", c.name)))
            .collect()
    }
    pub fn validate(&self) -> Result<()> {
        if self.components.is_empty() {
            return Err(invalid("at least one component is required"));
        }
        let mut names = std::collections::HashSet::new();
        for c in &self.components {
            let d = c.initial_mean.len();
            if c.name.is_empty() || !names.insert(&c.name) || d == 0 || c.innovations.len() != d {
                return Err(invalid("components require unique nonempty names, positive dimensions and one variance per coordinate"));
            }
            allocation("structural component", &[d, d, 4])?;
            for q in &c.innovations {
                q.validate()?;
            }
            let mut q = vec![0.0; d * d];
            for i in 0..d {
                q[i * d + i] = c.innovations[i].initial();
            }
            LinearGaussianStateSpace::new(
                d,
                c.transition.clone(),
                c.observation.clone(),
                q,
                1.0,
                c.initial_mean.clone(),
                c.initial_covariance.clone(),
            )?;
        }
        allocation("structural state", &[self.dimension(), self.dimension(), 4])?;
        self.observation_variance.validate()?;
        if self.observation_variance.initial() <= 0.0 {
            return Err(invalid("observation variance must be positive"));
        }
        if self.student_df.is_some_and(|v| !v.is_finite() || v <= 1.0) {
            return Err(invalid(
                "Student-t degrees of freedom must be finite and greater than one for conditional mean forecasts",
            ));
        }
        Ok(())
    }
    pub fn observation_rows(
        &self,
        count: usize,
        design: Option<&[Vec<f64>]>,
    ) -> Result<Vec<Vec<f64>>> {
        let p = self.features();
        if (p > 0 && design.is_none())
            || design.is_some_and(|x| {
                x.len() != count
                    || x.iter()
                        .any(|r| r.len() != p || r.iter().any(|v| !v.is_finite()))
            })
        {
            return Err(invalid(
                "design must have one finite row per time and match total regression features",
            ));
        }
        let mut rows = Vec::with_capacity(count);
        for time in 0..count {
            let mut row = vec![];
            let mut j = 0;
            for c in &self.components {
                if c.regression {
                    let d = c.initial_mean.len();
                    row.extend_from_slice(&design.unwrap()[time][j..j + d]);
                    j += d;
                } else {
                    row.extend_from_slice(&c.observation);
                }
            }
            rows.push(row);
        }
        Ok(rows)
    }
    pub fn build(&self, variances: &[f64], noise: f64) -> Result<LinearGaussianStateSpace> {
        self.validate()?;
        let d = self.dimension();
        if variances.len() != d {
            return Err(invalid("innovation variance dimension mismatch"));
        }
        let mut t = vec![0.0; d * d];
        let mut p = vec![0.0; d * d];
        let mut q = vec![0.0; d * d];
        let mut h = vec![];
        let mut m = vec![];
        let mut off = 0;
        for c in &self.components {
            let n = c.initial_mean.len();
            for i in 0..n {
                for j in 0..n {
                    t[(off + i) * d + off + j] = c.transition[i * n + j];
                    p[(off + i) * d + off + j] = c.initial_covariance[i * n + j];
                }
            }
            h.extend_from_slice(&c.observation);
            m.extend_from_slice(&c.initial_mean);
            off += n;
        }
        for i in 0..d {
            q[i * d + i] = variances[i];
        }
        LinearGaussianStateSpace::new(d, t, h, q, noise, m, p)
    }
    /// The assembled model with every variance at its fixed value or prior mode.
    ///
    /// `build` validates the configuration and factors every covariance, which
    /// is O(d^3) work that depends only on the configuration. Samplers build
    /// this once and then overwrite the diagonal variances with
    /// [`with_variances`], rather than rebuilding per sweep or per draw.
    fn template(&self) -> Result<LinearGaussianStateSpace> {
        let q: Vec<f64> = self.priors().iter().map(|p| p.initial()).collect();
        self.build(&q, self.observation_variance.initial())
    }
    fn priors(&self) -> Vec<&VarianceParameter> {
        self.components
            .iter()
            .flat_map(|c| &c.innovations)
            .collect()
    }
    pub fn prior_predict(
        &self,
        steps: usize,
        design: Option<&[Vec<f64>]>,
        draws: usize,
        seed: u64,
    ) -> Result<StructuralPaths> {
        self.validate()?;
        if draws == 0 || steps == 0 {
            return Err(invalid("draws and steps must be positive"));
        }
        allocation("structural prior draws", &[draws, self.dimension(), 3])?;
        allocation(
            "structural prior predictive",
            &[draws, steps, self.dimension() + self.components.len() + 3],
        )?;
        let template = self.template()?;
        let prior_seed = chain_seed(seed, 0, STRUCTURAL_PRIOR_SEED_DOMAIN);
        let mut rng = ChaCha8Rng::seed_from_u64(prior_seed);
        let mut chain = vec![];
        for _ in 0..draws {
            let q = self
                .priors()
                .iter()
                .map(|p| p.sample(&mut rng))
                .collect::<Result<Vec<_>>>()?;
            let r = self.observation_variance.sample(&mut rng)?;
            // The initial state distribution does not depend on the variances.
            let state = template.simulate_initial(&mut rng)?;
            chain.push(StructuralDraw {
                variances: q,
                observation_variance: r,
                terminal_state: state,
                states: None,
            });
        }
        StructuralPosterior {
            config: self.clone(),
            chains: vec![chain],
            training_rows: vec![],
            seed: None,
            states_integrated_out: true,
            initial_state: None,
            exog_columns: None,
        }
        // `simulate` keys whatever it is given through FORECAST_SEED_DOMAIN,
        // so handing it the prior-predictive key rather than the caller's own
        // separates these paths from both the prior draws above and a posterior
        // forecast made with the same caller seed.
        .simulate(steps, design, prior_seed)
    }
}
/// Overwrite a [`StructuralConfig::template`]'s diagonal innovation variances
/// and its observation variance. Every structural innovation covariance is
/// diagonal, so this reproduces `build(variances, noise)` exactly.
fn with_variances(model: &mut LinearGaussianStateSpace, variances: &[f64], noise: f64) {
    let indices: Vec<usize> = (0..variances.len()).collect();
    model.set_variances(&indices, variances, noise);
}

pub fn fit(
    y: &[f64],
    design: Option<&[Vec<f64>]>,
    config: &StructuralConfig,
    sampling: &SamplingConfig,
) -> Result<StructuralPosterior> {
    let (mut posterior, _) = sample_posterior(y, design, config, sampling, false)?;
    posterior.initial_state = check_prior(y, &posterior.training_rows, design, config, sampling);
    Ok(posterior)
}

/// Compare the initial state the data imply with its prior.
fn check_prior(
    y: &[f64],
    rows: &[Vec<f64>],
    design: Option<&[Vec<f64>]>,
    config: &StructuralConfig,
    sampling: &SamplingConfig,
) -> Option<InitialStateCheck> {
    let template = config.template().ok()?;
    let model = template.with_observation_rows(rows.to_vec()).ok()?;
    let d = config.dimension();
    let widened = widened_covariance(y, &model, d);
    let mut wide_config = config.clone();
    let mut offset = 0;
    for component in &mut wide_config.components {
        let n = component.initial_mean.len();
        for (i, row) in component.initial_covariance.chunks_mut(n).enumerate() {
            let start = (offset + i) * d + offset;
            row.copy_from_slice(&widened[start..start + n]);
        }
        offset += n;
    }
    let refit = |sweeps: Sweeps| {
        // Each retained Student-t draw keeps a precision per observation, so
        // a very long series keeps fewer draws.
        let draws = match config.student_df {
            Some(_) => sweeps.draws.min(MAX_MATERIALIZED_VALUES / y.len()).max(1),
            None => sweeps.draws,
        };
        let refitted = SamplingConfig {
            chains: 1,
            draws,
            warmup: sweeps.warmup,
            thinning: sweeps.draws.div_ceil(draws),
            seed: check_seed(sampling.seed),
            store_states: false,
        };
        let (mut posterior, precisions) =
            sample_posterior(y, design, &wide_config, &refitted, true).ok()?;
        let draws = posterior.chains.pop()?.into_iter().zip(precisions);
        let drawn = draws.map(|(draw, precisions)| Drawn {
            variances: draw.variances,
            noise: draw.observation_variance,
            precisions: match config.student_df {
                Some(_) => Precisions::Each(precisions),
                None => Precisions::One,
            },
        });
        Some(drawn.collect())
    };
    let inferred: Vec<usize> = (0..d).collect();
    check_initial_state(y, &model, &widened, &inferred, d, refit)
}

/// Fit without the check of the initial state. With `keep_precisions`, also
/// each draw's Student-t precisions, chain after chain, empty for Gaussian
/// observations.
fn sample_posterior(
    y: &[f64],
    design: Option<&[Vec<f64>]>,
    config: &StructuralConfig,
    sampling: &SamplingConfig,
    keep_precisions: bool,
) -> Result<(StructuralPosterior, Vec<Vec<f64>>)> {
    config.validate()?;
    // No infinite observations, and one finite observation per inferred
    // (inverse-gamma) variance, and at least one even when every variance is
    // fixed.
    let inferred_count = config
        .priors()
        .into_iter()
        .chain(std::iter::once(&config.observation_variance))
        .filter(|prior| matches!(prior, VarianceParameter::InverseGamma { .. }))
        .count();
    require_finite_observations(y, inferred_count, "structural")?;
    let schedule = GibbsSchedule::new(
        sampling.chains,
        sampling.warmup,
        sampling.draws,
        sampling.thinning,
    )?;
    let d = config.dimension();
    // Student-t precisions are drawn given the states, and stored states are
    // drawn as whole paths; otherwise only the filter's current moments and
    // the observation rows are held.
    let needs_paths = config.student_df.is_some() || sampling.store_states;
    if needs_paths {
        allocation(
            "structural FFBS working state",
            &[sampling.chains, y.len() + 1, d, d, 6],
        )?;
    } else {
        allocation(
            "structural filter working state",
            &[sampling.chains, y.len() + 4 * d, d],
        )?;
    }
    allocation(
        "structural posterior",
        &[
            sampling.chains,
            sampling.draws,
            d,
            if sampling.store_states {
                y.len() + 3
            } else {
                3
            },
        ],
    )?;
    let rows = config.observation_rows(y.len(), design)?;
    let precisions = if config.student_df.is_some() {
        y.len()
    } else {
        0
    };
    let template = config.template()?.with_observation_rows(rows.clone())?;
    let specifications = config.priors();
    let inferred: Vec<usize> = (0..d)
        .filter(|&i| specifications[i].slice_prior().is_some())
        .collect();
    // The inferred innovation variances, then the observation variance, which
    // is left alone when it is fixed.
    let priors: Vec<Option<VariancePrior>> = inferred
        .iter()
        .map(|&i| specifications[i].slice_prior())
        .chain(std::iter::once(config.observation_variance.slice_prior()))
        .collect();
    // The two coordinates of a harmonic, where both variances are inferred.
    let transition = template.transition();
    let pairs: Vec<_> = (1..inferred.len())
        .filter_map(|k| {
            let (i, j) = (inferred[k - 1], inferred[k]);
            let turn = transition[i * d + j];
            let (Some(first), Some(second)) = (priors[k - 1], priors[k]) else {
                return None;
            };
            (turn != 0.0 && transition[j * d + i] == -turn)
                .then_some(((k - 1, k), (first.prior, second.prior)))
        })
        .collect();
    let filter = MarginalFilter::new(&template, &inferred)?;
    let sampled = run_gibbs_chains(
        &schedule,
        data_seed(sampling.seed, y.iter().copied()),
        FIT_SEED_DOMAIN,
        |rng| {
            let mut variances: Vec<f64> = inferred
                .iter()
                .map(|&i| specifications[i].start(rng))
                .collect();
            variances.push(config.observation_variance.start(rng));
            Ok::<_, StateSpaceError>(ChainState {
                model: needs_paths.then(|| template.clone()),
                filter: filter.clone(),
                variances,
                lambda: vec![1.0; precisions],
            })
        },
        |ChainState {
             model,
             filter,
             variances,
             lambda,
         },
         rng,
         retain| {
            // Every variance given the others, with the states integrated out
            // (and, for Student-t observations, given the precisions).
            let mut log_likelihood = |variances: &[f64]| {
                let (innovations, noise) = variances.split_at(inferred.len());
                let precisions = config.student_df.map(|_| lambda.as_slice());
                filter.log_likelihood(y, innovations, noise[0], precisions)
            };
            slice_sweep(variances, &priors, &mut log_likelihood, rng)?;
            for &(pair, pair_priors) in &pairs {
                slice_split(variances, pair, pair_priors, &mut log_likelihood, rng)?;
            }
            let mut state_rng = state_stream(rng);
            if !retain && config.student_df.is_none() {
                return Ok(None);
            }
            let r = variances[inferred.len()];
            let mut q: Vec<f64> = specifications.iter().map(|v| v.initial()).collect();
            for (&i, &variance) in inferred.iter().zip(variances.iter()) {
                q[i] = variance;
            }
            let Some(model) = model else {
                // Leaves the filter at its terminal distribution.
                log_likelihood(variances);
                let draw = StructuralDraw {
                    variances: q,
                    observation_variance: r,
                    terminal_state: filter.sample_terminal(&mut state_rng)?,
                    states: None,
                };
                return Ok(Some((draw, Vec::new())));
            };
            with_variances(model, &q, r);
            if config.student_df.is_some() {
                model.set_observation_variances(lambda.iter().map(|l| r / l).collect())?;
            }
            let states = model.sample_states_ffbs(y, &mut state_rng)?;
            if let Some(df) = config.student_df {
                for (t, v) in y.iter().enumerate() {
                    if v.is_finite() {
                        let e = v - dot(&rows[t], &states[t + 1]);
                        lambda[t] = Gamma::new((df + 1.0) / 2.0, 2.0 / (df + e * e / r))
                            .map_err(|_| invalid("invalid Student-t conditional"))?
                            .sample(&mut state_rng);
                        if !lambda[t].is_finite() || lambda[t] <= 0.0 {
                            return Err(invalid(
                                "Student-t precision draw overflowed or underflowed",
                            ));
                        }
                    }
                }
            }
            Ok(retain.then(|| {
                let draw = StructuralDraw {
                    variances: q,
                    observation_variance: r,
                    terminal_state: states[y.len()].clone(),
                    states: sampling.store_states.then_some(states),
                };
                let kept = keep_precisions.then(|| lambda.clone());
                (draw, kept.unwrap_or_default())
            }))
        },
    )?;
    let mut precisions = Vec::new();
    let chains = sampled
        .into_iter()
        .map(|chain| {
            let (draws, kept): (Vec<_>, Vec<_>) = chain.into_iter().unzip();
            precisions.extend(kept);
            draws
        })
        .collect();
    let posterior = StructuralPosterior {
        config: config.clone(),
        chains,
        training_rows: rows,
        seed: Some(sampling.seed),
        states_integrated_out: true,
        initial_state: None,
        exog_columns: None,
    };
    Ok((posterior, precisions))
}

/// One draw's forecast, indexed `[step]` (and then `[state]` or
/// `[component]`).
#[derive(Default)]
struct DrawPath {
    states: Vec<Vec<f64>>,
    components: Vec<Vec<f64>>,
    means: Vec<f64>,
    observations: Vec<f64>,
    cumulative: Vec<f64>,
}

/// The Gibbs state carried between sweeps: the inferred innovation variances
/// followed by the observation variance and, for Student-t observations, the
/// per-time precision multipliers. The model and the filter are working
/// storage.
struct ChainState {
    /// Only for a fit that samples state paths.
    model: Option<LinearGaussianStateSpace>,
    filter: MarginalFilter,
    variances: Vec<f64>,
    lambda: Vec<f64>,
}

impl StructuralPosterior {
    pub fn parameter_names(&self) -> Vec<String> {
        let mut names = self.config.variance_names();
        names.push("observation_variance".into());
        names.extend((0..self.config.dimension()).map(|i| format!("terminal_state[{i}]")));
        names
    }
    pub fn parameter_samples(&self) -> Vec<Vec<Vec<f64>>> {
        self.chains
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|d| {
                        let mut values = d.variances.clone();
                        values.push(d.observation_variance);
                        values.extend_from_slice(&d.terminal_state);
                        values
                    })
                    .collect()
            })
            .collect()
    }
    /// The sampler that ran, as `sampler_stats` reports it.
    pub fn sampler_name(&self) -> &'static str {
        match (self.states_integrated_out, self.config.student_df.is_some()) {
            (true, true) => "gibbs_collapsed_student_t",
            (true, false) => "gibbs_collapsed_structural",
            (false, true) => "gibbs_ffbs_student_t",
            (false, false) => "gibbs_ffbs_structural",
        }
    }
    pub fn diagnostics(&self) -> crate::diagnostics::DiagnosticsReport {
        crate::forecast_diagnostics::parameter_diagnostics(
            &self.parameter_samples(),
            &self.parameter_names(),
        )
    }
    /// Every failed or unavailable check of this fit (see
    /// [`crate::diagnostics::fit_warnings`]), and a `known_limitation` record
    /// if an earlier version sampled any of its variances.
    pub fn warnings(&self) -> Vec<crate::diagnostics::FitWarning> {
        let sampler = self.sampler_name();
        // A fixed variance is constant by construction. A terminal state is
        // deterministic only if no innovation or initial variance can reach
        // it (an AR coordinate with coefficient 0 and its innovation fixed at
        // 0 stays at 0). Everything else is drawn and should vary.
        let innovations: Vec<&VarianceParameter> = self
            .config
            .components
            .iter()
            .flat_map(|c| &c.innovations)
            .collect();
        let mut constant: Vec<String> = self
            .config
            .variance_names()
            .into_iter()
            .zip(&innovations)
            .filter(|(_, v)| matches!(v, VarianceParameter::Fixed(_)))
            .map(|(name, _)| name)
            .collect();
        if matches!(
            self.config.observation_variance,
            VarianceParameter::Fixed(_)
        ) {
            constant.push("observation_variance".into());
        }
        // The template holds each inferred variance at its positive prior
        // mode, so its zero pattern is the configuration's. If it cannot be
        // built, nothing is declared and a constant state fails.
        if let Ok(template) = self.config.template() {
            for (i, deterministic) in template
                .deterministic_coordinates(&[])
                .into_iter()
                .enumerate()
            {
                if deterministic {
                    constant.push(format!("terminal_state[{i}]"));
                }
            }
        }
        let mut warnings = crate::diagnostics::fit_warnings(
            &self.diagnostics(),
            crate::diagnostics::SamplerTelemetry::NonHamiltonian {
                sampler,
                constant: &constant,
            },
        );
        let any_inferred = innovations
            .into_iter()
            .chain([&self.config.observation_variance])
            .any(|v| matches!(v, VarianceParameter::InverseGamma { .. }));
        if any_inferred && !self.states_integrated_out {
            warnings.push(crate::diagnostics::warnings::known_limitation(
                "known limitation: this fit was saved by an earlier version of rustmc, whose \
                 sampler drew each variance given sampled states and mixed slowly, often with an \
                 R-hat above the 1.01 threshold; refit the model rather than rely on its \
                 variances or forecast intervals"
                    .into(),
            ));
        }
        warnings.extend(conflict_warning(
            self.initial_state.as_ref(),
            "first observation",
            |state| self.config.state_label(state),
        ));
        warnings
    }
    pub fn forecast(
        &self,
        steps: usize,
        design: Option<&[Vec<f64>]>,
        seed: u64,
    ) -> Result<StructuralPaths> {
        self.simulate(steps, design, forecast_seed(seed, &self.chains))
    }

    /// [`Self::forecast`] with a seed that is already keyed.
    fn simulate(
        &self,
        steps: usize,
        design: Option<&[Vec<f64>]>,
        seed: u64,
    ) -> Result<StructuralPaths> {
        self.validate()?;
        if steps == 0 || self.chains.is_empty() || self.chains.iter().any(Vec::is_empty) {
            return Err(invalid("steps and posterior chains must be nonempty"));
        }
        allocation(
            "structural forecast",
            &[
                self.chains.len(),
                self.chains[0].len(),
                steps,
                self.config.dimension() + self.config.components.len() + 3,
            ],
        )?;
        let rows = self.config.observation_rows(steps, design)?;
        let template = self.config.template()?;
        let per_draw = simulate_draws_from(
            &self.chains,
            seed,
            FORECAST_SEED_DOMAIN,
            |_, _, draw: &StructuralDraw, rng| {
                let mut model = template.clone();
                with_variances(&mut model, &draw.variances, draw.observation_variance);
                let mut state = draw.terminal_state.clone();
                let mut path = DrawPath::default();
                let mut total = 0.0;
                for row in &rows {
                    state = model.simulate_transition(&state, rng)?;
                    let mut off = 0;
                    let comps = self
                        .config
                        .components
                        .iter()
                        .map(|c| {
                            let end = off + c.initial_mean.len();
                            let v = dot(&row[off..end], &state[off..end]);
                            off = end;
                            v
                        })
                        .collect::<Vec<_>>();
                    let mean = comps.iter().sum::<f64>();
                    let precision = if let Some(df) = self.config.student_df {
                        Gamma::new(df / 2.0, 2.0 / df)
                            .map_err(|_| invalid("invalid Student-t degrees of freedom"))?
                            .sample(rng)
                    } else {
                        1.0
                    };
                    if !precision.is_finite() || precision <= 0.0 {
                        return Err(invalid(
                            "Student-t predictive precision overflowed or underflowed",
                        ));
                    }
                    let observation = mean
                        + standard_normal(rng) * (draw.observation_variance / precision).sqrt();
                    total += observation;
                    if !total.is_finite() || !mean.is_finite() {
                        return Err(invalid("predictive simulation overflowed"));
                    }
                    path.states.push(state.clone());
                    path.components.push(comps);
                    path.means.push(mean);
                    path.observations.push(observation);
                    path.cumulative.push(total);
                }
                Ok(path)
            },
        )?;
        let mut out = StructuralPaths::default();
        for chain in per_draw {
            let (mut states, mut components, mut means, mut observations, mut cumulative) =
                (vec![], vec![], vec![], vec![], vec![]);
            for path in chain {
                states.push(path.states);
                components.push(path.components);
                means.push(path.means);
                observations.push(path.observations);
                cumulative.push(path.cumulative);
            }
            out.states.push(states);
            out.components.push(components);
            out.means.push(means);
            out.observations.push(observations);
            out.cumulative.push(cumulative);
        }
        Ok(out)
    }
    /// Contributions to fitted observation means. Stored states include x[-1],
    /// while returned decompositions start at the first observation x[0].
    pub fn historical_components(&self) -> Result<Vec<Vec<Vec<Vec<f64>>>>> {
        self.validate()?;
        self.chains
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|draw| {
                        let states = draw.states.as_ref().ok_or_else(|| {
                            invalid("fit with store_states=true to obtain historical components")
                        })?;
                        Ok(self
                            .training_rows
                            .iter()
                            .zip(states.iter().skip(1))
                            .map(|(row, state)| {
                                let mut off = 0;
                                self.config
                                    .components
                                    .iter()
                                    .map(|c| {
                                        let end = off + c.initial_mean.len();
                                        let v = dot(&row[off..end], &state[off..end]);
                                        off = end;
                                        v
                                    })
                                    .collect()
                            })
                            .collect())
                    })
                    .collect()
            })
            .collect()
    }
}

/// The first `rustmc.structural` posterior version to record the fit seed.
const SEEDED_POSTERIOR_VERSION: u32 = 2;
/// The first to record the chain and draw counts as well.
const COUNTED_POSTERIOR_VERSION: u32 = 3;
const NAMES_NEED_VERSION: &str = "column names need structural posterior version 3";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedPosterior {
    format: String,
    version: u32,
    /// The counts `posterior` was saved with. Nothing else in the artifact
    /// tells a posterior that lost a chain from one that never had it.
    #[serde(
        default,
        deserialize_with = "recorded",
        skip_serializing_if = "Option::is_none"
    )]
    chains: Option<usize>,
    #[serde(
        default,
        deserialize_with = "recorded",
        skip_serializing_if = "Option::is_none"
    )]
    draws: Option<usize>,
    posterior: StructuralPosterior,
}
impl StructuralPosterior {
    pub fn validate(&self) -> Result<()> {
        self.config.validate()?;
        let d = self.config.dimension();
        let n = self.training_rows.len();
        if self.chains.is_empty()
            || self.chains[0].is_empty()
            || self.chains.iter().any(|c| c.len() != self.chains[0].len())
            || self
                .training_rows
                .iter()
                .any(|r| r.len() != d || r.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid(
                "invalid posterior chain or training row dimensions",
            ));
        }
        if let Some(names) = &self.exog_columns {
            // Without a seed it is saved as version 1, whose readers refuse them.
            if self.seed.is_none() {
                return Err(invalid(NAMES_NEED_VERSION));
            }
            check_column_names("exog", names, self.config.features())
                .map_err(|error| invalid(&error.to_string()))?;
        }
        allocation(
            "structural posterior",
            &[self.chains.len(), self.chains[0].len(), d, 3],
        )?;
        if self.chains.iter().flatten().any(|d| d.states.is_some()) {
            allocation(
                "structural state history",
                &[self.chains.len(), self.chains[0].len(), d, n + 3],
            )?;
        }
        if let Some(check) = &self.initial_state {
            let prior = self.config.component_of(check.state).map(|(c, i)| {
                let n = c.initial_mean.len();
                (c.initial_mean[i], c.initial_covariance[i * n + i].sqrt())
            });
            if prior != Some((check.prior_mean, check.prior_sd))
                || !(check.distance.is_finite() && check.distance >= 0.0)
                || check.estimate.is_some() != (check.distance > PRIOR_CONFLICT_THRESHOLD)
                || check.estimate.is_some_and(|v| !v.is_finite())
            {
                return Err(invalid("invalid initial state check"));
            }
            if self.seed.is_none() {
                return Err(invalid(
                    "a structural posterior without a seed, as version 1 has, has no initial \
                     state check",
                ));
            }
        }
        for draw in self.chains.iter().flatten() {
            if draw.terminal_state.len() != d
                || draw.terminal_state.iter().any(|v| !v.is_finite())
                || draw.variances.len() != d
                || !draw.observation_variance.is_finite()
                || draw.observation_variance <= 0.0
            {
                return Err(invalid("invalid posterior state or variance dimensions"));
            }
            for (value, prior) in draw.variances.iter().zip(self.config.priors()) {
                if !value.is_finite()
                    || *value < 0.0
                    || match prior {
                        VarianceParameter::Fixed(v) => *value != *v,
                        VarianceParameter::InverseGamma { .. } => *value == 0.0,
                    }
                {
                    return Err(invalid(
                        "posterior innovation violates variance specification",
                    ));
                }
            }
            if let VarianceParameter::Fixed(v) = self.config.observation_variance {
                if draw.observation_variance != v {
                    return Err(invalid(
                        "posterior noise violates fixed variance specification",
                    ));
                }
            }
            if let Some(states) = &draw.states {
                if states.len() != n + 1
                    || states
                        .iter()
                        .any(|s| s.len() != d || s.iter().any(|v| !v.is_finite()))
                    || states.last() != Some(&draw.terminal_state)
                {
                    return Err(invalid("invalid historical states"));
                }
            }
        }
        Ok(())
    }
    /// Serialize as a `rustmc.structural` artifact: version 3, which records
    /// the fit seed, the chain and draw counts and the names of the training
    /// design's columns, if it had any, or version 1, which records none of
    /// these, for a posterior without a seed (one loaded from a version 1
    /// artifact), so that older readers can still load it.
    pub fn to_json(&self) -> Result<String> {
        self.validate()?;
        let counted = self.seed.is_some();
        serde_json::to_string(&SavedPosterior {
            format: "rustmc.structural".into(),
            version: if counted {
                COUNTED_POSTERIOR_VERSION
            } else {
                1
            },
            chains: counted.then_some(self.chains.len()),
            draws: counted.then_some(self.chains[0].len()),
            posterior: self.clone(),
        })
        .map_err(|e| invalid(&e.to_string()))
    }
    /// Load a version 1, 2 or 3 `rustmc.structural` artifact. Versions 2 and 3
    /// must record the fit seed and version 1 must not. Version 3 must hold
    /// the chains and draws it records; the earlier versions do not say how
    /// many they were saved with.
    pub fn from_json(value: &str) -> Result<Self> {
        let saved: SavedPosterior =
            serde_json::from_str(value).map_err(|e| invalid(&e.to_string()))?;
        if !matches!(saved.version, 1..=COUNTED_POSTERIOR_VERSION)
            || saved.format != "rustmc.structural"
        {
            return Err(invalid("unsupported structural posterior format/version"));
        }
        if (saved.version >= SEEDED_POSTERIOR_VERSION) != saved.posterior.seed.is_some() {
            return Err(invalid(
                "a version 3 or version 2 structural posterior records its fit seed and a version 1 one does not",
            ));
        }
        saved.posterior.validate()?;
        if saved.version < COUNTED_POSTERIOR_VERSION && saved.posterior.exog_columns.is_some() {
            return Err(invalid(NAMES_NEED_VERSION));
        }
        let held = (
            saved.posterior.chains.len(),
            saved.posterior.chains[0].len(),
        );
        match (saved.version, saved.chains, saved.draws) {
            (COUNTED_POSTERIOR_VERSION, Some(chains), Some(draws)) if (chains, draws) != held => {
                return Err(invalid(&format!(
                    "the structural posterior records {chains} x {draws} draws (chains x draws) but holds {} x {}",
                    held.0, held.1
                )));
            }
            (COUNTED_POSTERIOR_VERSION, Some(_), Some(_)) | (1 | 2, None, None) => {}
            _ => {
                return Err(invalid(
                    "a version 3 structural posterior records its chain and draw counts and earlier versions do not",
                ))
            }
        }
        Ok(saved.posterior)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedModel {
    format: String,
    version: u32,
    model: StructuralConfig,
}
impl StructuralConfig {
    pub fn to_json(&self) -> Result<String> {
        self.validate()?;
        serde_json::to_string(&SavedModel {
            format: "rustmc.structural.model".into(),
            version: 1,
            model: self.clone(),
        })
        .map_err(|e| invalid(&e.to_string()))
    }
    pub fn from_json(value: &str) -> Result<Self> {
        let saved: SavedModel = serde_json::from_str(value).map_err(|e| invalid(&e.to_string()))?;
        if saved.version != 1 || saved.format != "rustmc.structural.model" {
            return Err(invalid("unsupported structural model format/version"));
        }
        saved.model.validate()?;
        Ok(saved.model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prior_predictive_forecasts_do_not_reuse_fit_or_forecast_streams() {
        // The domains themselves are checked for collisions in forecast_common.
        // These are the keys the three sampling roles build from one seed: `fit` and
        // `forecast` key per chain, each from a seed first keyed to its data or
        // posterior, while `prior_predict` keys its prior draws once and simulates
        // from that key.
        for seed in [0, 1, 42, 491, u64::MAX] {
            let prior = chain_seed(seed, 0, STRUCTURAL_PRIOR_SEED_DOMAIN);
            for chain in 0..4 {
                let keys = [
                    chain_seed(seed, chain, FIT_SEED_DOMAIN),
                    chain_seed(seed, chain, FORECAST_SEED_DOMAIN),
                    prior,
                    chain_seed(prior, chain, FORECAST_SEED_DOMAIN),
                ];
                for (i, left) in keys.iter().enumerate() {
                    for right in &keys[i + 1..] {
                        assert_ne!(
                            left, right,
                            "seed {seed} chain {chain} reuses one stream for two roles"
                        );
                    }
                }
            }
        }
    }

    fn fixed(v: f64) -> VarianceParameter {
        VarianceParameter::Fixed(v)
    }
    fn settings(draws: usize) -> SamplingConfig {
        SamplingConfig {
            chains: 1,
            draws,
            warmup: 100,
            thinning: 1,
            seed: 491,
            store_states: true,
        }
    }
    fn level(q: f64, r: f64) -> StructuralConfig {
        StructuralConfig {
            components: vec![Component::level("level".into(), fixed(q), 0.0, 2.0)],
            observation_variance: fixed(r),
            student_df: None,
        }
    }
    fn mean(v: &[f64]) -> f64 {
        v.iter().sum::<f64>() / v.len() as f64
    }
    fn covariance(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / a.len() as f64 - mean(a) * mean(b)
    }
    #[test]
    fn thinning_keeps_the_last_sweep_of_each_block_like_every_other_sampler() {
        // With warmup w and thinning k, every Gibbs sampler in the crate keeps
        // sweeps w + k - 1, w + 2k - 1, ..., ending on the final sweep. A
        // thinned fit is therefore every k-th draw of the unthinned fit with
        // the same seed, starting from the (k-1)-th.
        let mut c = level(0.1, 0.5);
        c.components[0].innovations[0] = VarianceParameter::InverseGamma {
            shape: 3.0,
            scale: 0.2,
        };
        let y = [0.3, -0.1, 0.4, f64::NAN, 0.8, 0.5];
        let mut every = settings(12);
        every.warmup = 2;
        every.chains = 2;
        let mut thinned = every.clone();
        thinned.draws = 4;
        thinned.thinning = 3;
        let all = fit(&y, None, &c, &every).unwrap();
        let kept = fit(&y, None, &c, &thinned).unwrap();
        for (all, kept) in all.chains.iter().zip(&kept.chains) {
            let expected: Vec<_> = [2, 5, 8, 11]
                .iter()
                .map(|&index| all[index].variances.clone())
                .collect();
            let actual: Vec<_> = kept.iter().map(|draw| draw.variances.clone()).collect();
            assert_eq!(actual, expected);
        }
    }
    #[test]
    fn gaussian_posterior_and_joint_forecast_match_independent_kalman_moments() {
        // The reference used to be `model.smooth` and `model.forecast`, which is
        // the same `build` and the same filter the sampler runs: a shared error
        // in either would have moved the draws and the expected answer together,
        // so the test showed internal consistency and not the independence its
        // name claims. The fixture is small enough to write the Kalman recursion
        // out in closed form instead.
        //
        // `x0 ~ N(0, 2)`, `x_t = x_{t-1} + N(0, 3/10)`, `y_t = x_t + N(0, 7/10)`,
        // with `y = [1, missing, 2]`. Predicting to the first observation gives
        // variance 2 + 3/10 = 23/10 and innovation variance 23/10 + 7/10 = 3, so
        // the filtered mean is (23/30) * 1 and the filtered variance is
        // (23/10)(7/10)/3 = 161/300. Two further transitions with no update in
        // between carry that to mean 23/30 and variance 161/300 + 6/10 = 341/300;
        // the second update has innovation variance 341/300 + 7/10 = 551/300, so
        //
        //   terminal mean     = 23/30 + (341/551)(2 - 23/30) = 843/551
        //   terminal variance = (341/300)(7/10)/(551/300)    = 2387/5510
        //
        // and, the state being a driftless random walk, every predictive mean is
        // the terminal mean while
        //
        //   Cov(y_{T+i}, y_{T+j}) = P_T + (3/10) min(i, j) + (7/10) [i = j].
        const TERMINAL_MEAN: f64 = 843.0 / 551.0;
        const TERMINAL_VARIANCE: f64 = 2387.0 / 5510.0;
        let c = level(0.3, 0.7);
        let y = [1.0, f64::NAN, 2.0];
        let post = fit(&y, None, &c, &settings(12000)).unwrap();
        let final_states = post.chains[0]
            .iter()
            .map(|d| d.terminal_state[0])
            .collect::<Vec<_>>();
        assert!((mean(&final_states) - TERMINAL_MEAN).abs() < 0.025);
        assert!((covariance(&final_states, &final_states) - TERMINAL_VARIANCE).abs() < 0.025);
        let paths = post.forecast(3, None, 827).unwrap();
        for i in 0..3 {
            let a = paths.observations[0]
                .iter()
                .map(|p| p[i])
                .collect::<Vec<_>>();
            assert!((mean(&a) - TERMINAL_MEAN).abs() < 0.055);
            for j in 0..3 {
                let b = paths.observations[0]
                    .iter()
                    .map(|p| p[j])
                    .collect::<Vec<_>>();
                let expected = TERMINAL_VARIANCE
                    + 0.3 * (i.min(j) + 1) as f64
                    + if i == j { 0.7 } else { 0.0 };
                assert!((covariance(&a, &b) - expected).abs() < 0.065);
            }
        }
        let saved = post.to_json().unwrap();
        let loaded = StructuralPosterior::from_json(&saved).unwrap();
        assert!(
            paths == loaded.forecast(3, None, 827).unwrap(),
            "JSON persistence must preserve seeded predictions exactly"
        );
    }
    #[test]
    fn harmonic_damping_regression_components_add_and_retain_static_parameters() {
        let c = StructuralConfig {
            components: vec![
                Component::trend(
                    "trend".into(),
                    0.8,
                    fixed(0.1),
                    fixed(0.01),
                    vec![1.0, 0.2],
                    vec![1.0, 0.0, 0.0, 0.1],
                )
                .unwrap(),
                Component::seasonal("weekly".into(), 7.2, 2, fixed(0.0), 0.3).unwrap(),
                Component::seasonal("yearly".into(), 365.25, 1, fixed(0.002), 0.1).unwrap(),
                Component::regression("static".into(), vec![2.0], vec![0.3], vec![fixed(0.0)]),
                Component::regression("dynamic".into(), vec![-1.0], vec![0.2], vec![fixed(0.05)]),
                Component::ar(
                    "residual".into(),
                    vec![0.5, -0.2],
                    fixed(0.2),
                    vec![0.0; 2],
                    vec![1.0, 0.0, 0.0, 1.0],
                )
                .unwrap(),
            ],
            observation_variance: fixed(0.2),
            student_df: None,
        };
        let exog = vec![vec![1.0, 2.0]; 5];
        let p = c.prior_predict(5, Some(&exog), 200, 8).unwrap();
        for draw in 0..200 {
            for t in 0..5 {
                assert!(
                    (p.components[0][draw][t].iter().sum::<f64>() - p.means[0][draw][t]).abs()
                        < 1e-12
                );
                assert_eq!(p.states[0][draw][t][8], p.states[0][draw][0][8]);
            }
        }
        let posterior = fit(&[1.0, 0.5, 0.4, 1.2, 2.0], Some(&exog), &c, &settings(5)).unwrap();
        assert_eq!(posterior.historical_components().unwrap()[0][0].len(), 5);
    }
    #[test]
    fn student_mixture_resists_an_outlier_and_has_heavy_predictive_tails() {
        // The bulk of the series sits at 2.0, not at 0.0. With a bulk of zero
        // the robust check below was `|mean| < 0.15` around a location prior of
        // Normal(0, 2), whose mean is 0: a Student branch that ignored its
        // observations outright passed it, since the average of 1200 prior
        // draws lands inside that window with probability 0.9998.
        let mut c = level(0.0, 1.0);
        let mut y = vec![2.0; 20];
        y[9] = 37.0;
        let gaussian = fit(&y, None, &c, &settings(1200)).unwrap();
        c.student_df = Some(4.0);
        let robust = fit(&y, None, &c, &settings(1200)).unwrap();
        let average = |p: &StructuralPosterior| {
            p.chains[0].iter().map(|d| d.terminal_state[0]).sum::<f64>() / 1200.0
        };
        // The Gaussian fit is dragged well above the bulk by the outlier; the
        // Student fit stays on it. Both bounds exclude the prior mean of 0.
        assert!(average(&gaussian) > 3.0, "{}", average(&gaussian));
        assert!(
            (average(&robust) - 2.0).abs() < 0.15,
            "{}",
            average(&robust)
        );
        let p = c.prior_predict(1, None, 18000, 942).unwrap();
        let residuals = p.observations[0]
            .iter()
            .zip(&p.means[0])
            .map(|(y, m)| y[0] - m[0])
            .collect::<Vec<_>>();
        assert!((covariance(&residuals, &residuals) - 2.0).abs() < 0.2);
        assert!(residuals.iter().filter(|x| x.abs() > 4.0).count() > 140);
    }
    #[test]
    fn inverse_gamma_prior_prediction_integrates_parameter_uncertainty() {
        let mut c = level(0.0, 1.0);
        c.components[0].innovations[0] = VarianceParameter::InverseGamma {
            shape: 5.0,
            scale: 2.0,
        };
        c.observation_variance = VarianceParameter::InverseGamma {
            shape: 4.0,
            scale: 3.0,
        };
        let paths = c.prior_predict(2, None, 120000, 48).unwrap();
        let a = paths.observations[0]
            .iter()
            .map(|p| p[0])
            .collect::<Vec<_>>();
        let b = paths.observations[0]
            .iter()
            .map(|p| p[1])
            .collect::<Vec<_>>();
        // These three are linear in q and r, so they equal 2 + E[q] + E[r],
        // 2 + E[q] and 2 + 2 E[q] + E[r] whether the variances are drawn from
        // their priors or pinned at their means (1/2 and 1). On their own they
        // do not test what the name claims.
        assert!((covariance(&a, &a) - 3.5).abs() < 0.14);
        assert!((covariance(&a, &b) - 2.5).abs() < 0.14);
        assert!((covariance(&b, &b) - 4.0).abs() < 0.14);
        // The statistic that separates the two is any nonlinear one. The latent
        // increment between the two steps is exactly Normal(0, q), so
        //
        //   E|dx| = sqrt(2/pi) E[sqrt q] = sqrt(2/pi) sqrt(b) G(a - 1/2)/G(a)
        //         = (2/sqrt pi)(105/16) sqrt(pi) / 24 = 35/64 = 0.546875,
        //
        // against sqrt(E[q] 2/pi) = 1/sqrt(pi) = 0.564190 if q were pinned at
        // its prior mean of 1/2. The window below excludes the pinned value by
        // 1.9 tolerance-widths, and is 4.6 Monte Carlo standard errors wide at
        // this draw count. The fourth moment separates them further but its own
        // eighth moment is 70, so it cannot be calibrated this tightly.
        let increments = paths.means[0]
            .iter()
            .map(|m| m[1] - m[0])
            .collect::<Vec<_>>();
        let absolute = increments.iter().map(|d| d.abs()).sum::<f64>() / increments.len() as f64;
        assert!(
            (absolute - 35.0 / 64.0).abs() < 0.006,
            "mean absolute increment {absolute} does not separate an integrated q from one \
             pinned at its prior mean, which would give 0.564190"
        );
    }
    #[test]
    fn static_regression_posterior_matches_analytic_normal_update() {
        let c = StructuralConfig {
            components: vec![Component::regression(
                "beta".into(),
                vec![0.0],
                vec![4.0],
                vec![fixed(0.0)],
            )],
            observation_variance: fixed(1.0),
            student_df: None,
        };
        let x = vec![vec![1.0], vec![2.0], vec![3.0]];
        let p = fit(&[2.0, 4.0, 6.0], Some(&x), &c, &settings(7000)).unwrap();
        let beta = p.chains[0]
            .iter()
            .map(|d| d.terminal_state[0])
            .collect::<Vec<_>>();
        assert!((mean(&beta) - 28.0 / 14.25).abs() < 0.015);
        assert!((covariance(&beta, &beta) - 1.0 / 14.25).abs() < 0.004);
    }
    #[test]
    fn inferred_variance_matches_independent_marginal_quadrature() {
        // One observation lets us integrate out the latent initial/terminal state:
        // y ~ Normal(0, initial_variance + q + r). Integrate the remaining
        // inverse-gamma variance in log coordinates without using the sampler.
        //
        // The observation is 4.0 rather than 2.0 because at 2.0 the quadrature
        // answers were 0.760 and 0.751 against an InverseGamma(3, 1.5) prior
        // whose mean is 0.75: both sat inside the +/- 0.045 window below, so a
        // Gibbs step that ignored the observation entirely would have passed.
        // At 4.0 they are 1.082 and 0.985. The negative control below keeps it
        // that way.
        for infer_process in [false, true] {
            let mut c = level(0.0, 0.4);
            let prior = VarianceParameter::InverseGamma {
                shape: 3.0,
                scale: 1.5,
            };
            let known = if infer_process {
                c.components[0].innovations[0] = prior;
                2.4
            } else {
                c.observation_variance = prior;
                2.0
            };
            let mut weights = 0.0;
            let mut moment = 0.0;
            for k in 0..20000 {
                let logv = -12.0 + 20.0 * k as f64 / 19999.0;
                let v = logv.exp();
                let logw =
                    -3.0 * logv - 1.5 / v - 0.5 * (known + v).ln() - 16.0 / (2.0 * (known + v));
                let w = logw.exp();
                weights += w;
                moment += w * v;
            }
            let mut sampling = settings(18000);
            sampling.warmup = 500;
            let p = fit(&[4.0], None, &c, &sampling).unwrap();
            let values = p.chains[0]
                .iter()
                .map(|d| {
                    if infer_process {
                        d.variances[0]
                    } else {
                        d.observation_variance
                    }
                })
                .collect::<Vec<_>>();
            let reference = moment / weights;
            let prior_mean = 1.5 / (3.0 - 1.0);
            assert!(
                (reference - prior_mean).abs() > 2.0 * 0.045,
                "infer_process={infer_process}: the quadrature reference {reference} is within \
                 two tolerances of the prior mean {prior_mean}, so the check below would pass \
                 on a sampler that ignored the observation"
            );
            assert!(
                (mean(&values) - reference).abs() < 0.045,
                "infer_process={infer_process}, mean={}, expected={reference}",
                mean(&values),
            );
        }
    }
    #[test]
    fn dynamic_regression_tracks_simulated_coefficients_and_chains_ignore_pool_size() {
        let c = StructuralConfig {
            components: vec![Component::regression(
                "dynamic".into(),
                vec![0.0],
                vec![0.2],
                vec![fixed(0.015)],
            )],
            observation_variance: fixed(0.02),
            student_df: None,
        };
        // The series and the truth it is scored against used to come from
        // `StructuralConfig::prior_predict`, so the module was being compared
        // against its own forward simulator: a config misread shared by both
        // would have cancelled out. The generative model is three lines, so it
        // is written out here instead. `Component::regression` above declares a
        // coefficient starting at N(0, 0.2) and random-walking with innovation
        // variance 0.015, observed through a design column of ones with
        // observation variance 0.02.
        const STEPS: usize = 120;
        let mut rng = ChaCha8Rng::seed_from_u64(908);
        let mut coefficient = standard_normal(&mut rng) * 0.2_f64.sqrt();
        let mut truth = Vec::with_capacity(STEPS);
        let mut series = Vec::with_capacity(STEPS);
        for _ in 0..STEPS {
            coefficient += standard_normal(&mut rng) * 0.015_f64.sqrt();
            truth.push(coefficient);
            series.push(coefficient + standard_normal(&mut rng) * 0.02_f64.sqrt());
        }
        let x = vec![vec![1.0]; STEPS];
        let y = &series;
        let mut sampling = settings(200);
        sampling.chains = 2;
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| fit(y, Some(&x), &c, &sampling))
            .unwrap();
        let two = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap()
            .install(|| fit(y, Some(&x), &c, &sampling))
            .unwrap();
        assert!(one.to_json().unwrap() == two.to_json().unwrap());
        let smoothed = (0..STEPS)
            .map(|t| {
                one.chains
                    .iter()
                    .flatten()
                    .map(|d| d.states.as_ref().unwrap()[t + 1][0])
                    .sum::<f64>()
                    / 400.0
            })
            .collect::<Vec<_>>();
        let rmse = |estimates: &[f64]| {
            (estimates
                .iter()
                .zip(&truth)
                .map(|(e, t)| (e - t).powi(2))
                .sum::<f64>()
                / STEPS as f64)
                .sqrt()
        };
        let error = rmse(&smoothed);
        // Negative control: a fit that ignored the series would report the
        // coefficient's prior mean of zero at every step. The smoother has to
        // keep well under a quarter of that error, so the bound below cannot be
        // met without reading the data.
        let uninformed = rmse(&vec![0.0; STEPS]);
        assert!(
            error < 0.15 && error < 0.25 * uninformed,
            "state RMSE {error} against an uninformed RMSE of {uninformed}"
        );
    }
    #[test]
    fn validation_rejects_aliases_invalid_variances_and_corrupt_persistence() {
        assert!(Component::seasonal("s".into(), 4.0, 2, fixed(0.0), 1.0).is_err());
        assert!(Component::ar("ar".into(), vec![1.2], fixed(1.0), vec![0.0], vec![1.0]).is_err());
        let c = level(0.1, 1.0);
        let mut p = fit(&[0.0], None, &c, &settings(2)).unwrap();
        p.chains[0][0].variances[0] = 0.2;
        assert!(p.forecast(1, None, 1).is_err());
        assert!(StructuralConfig::from_json(
            &c.to_json()
                .unwrap()
                .replace("\"version\":1", "\"version\":2")
        )
        .is_err());
    }
    #[test]
    fn persistence_records_the_fit_seed_and_still_reads_version_one() {
        let c = level(0.1, 1.0);
        let posterior = fit(&[0.0, 0.3, 0.1], None, &c, &settings(3)).unwrap();
        assert_eq!(posterior.seed, Some(491));
        let saved = posterior.to_json().unwrap();
        let header = "\"version\":3,\"chains\":1,\"draws\":3";
        assert!(saved.contains(header) && saved.contains("\"seed\":491"));
        assert_eq!(
            StructuralPosterior::from_json(&saved).unwrap().seed,
            Some(491)
        );
        // A version 2 artifact has the seed but no counts, and is written back
        // as version 3.
        let uncounted = saved.replace(header, "\"version\":2");
        let loaded = StructuralPosterior::from_json(&uncounted).unwrap();
        assert_eq!(loaded.to_json().unwrap(), saved);
        // A version 1 artifact has no seed, loads without one and is written
        // back as version 1, so a reader that predates the seed still loads it.
        assert!(!saved.contains("first_observation"));
        let unchecked = StructuralPosterior {
            initial_state: None,
            ..posterior
        };
        let old = unchecked
            .to_json()
            .unwrap()
            .replace(header, "\"version\":1")
            .replace(",\"seed\":491", "")
            .replace(",\"states_integrated_out\":true", "");
        assert!(!old.contains("states_integrated_out"));
        let loaded = StructuralPosterior::from_json(&old).unwrap();
        assert_eq!(loaded.seed, None);
        assert_eq!(loaded.to_json().unwrap(), old);
        // Each version must agree with whether a seed and the counts are recorded.
        for version in ["\"version\":1", "\"version\":2", "\"version\":4"] {
            let counted = saved.replace("\"version\":3", version);
            assert!(
                StructuralPosterior::from_json(&counted).is_err(),
                "{version}"
            );
        }
        for version in ["\"version\":2", header] {
            let seedless = old.replace("\"version\":1", version);
            assert!(
                StructuralPosterior::from_json(&seedless).is_err(),
                "{version}"
            );
        }
        for header in [
            "\"version\":1",
            "\"version\":3",
            "\"version\":3,\"chains\":1",
            "\"version\":3,\"draws\":3",
            "\"version\":3,\"chains\":null,\"draws\":null",
        ] {
            let uncounted = uncounted.replace("\"version\":2", header);
            assert!(
                StructuralPosterior::from_json(&uncounted).is_err(),
                "{header}"
            );
        }
        // A null count is not an absent one, and neither is a null seed.
        for field in ["chains", "draws"] {
            let null =
                uncounted.replace("\"version\":2", &format!("\"version\":2,\"{field}\":null"));
            assert!(StructuralPosterior::from_json(&null).is_err(), "{field}");
        }
        for version in ["\"version\":1", "\"version\":2", header] {
            let null = saved
                .replace(header, version)
                .replace("\"seed\":491", "\"seed\":null");
            assert!(StructuralPosterior::from_json(&null).is_err(), "{version}");
        }
    }
    #[test]
    fn a_saved_posterior_with_missing_or_extra_draws_is_refused() {
        let mut sampling = settings(4);
        sampling.chains = 2;
        let posterior = fit(&[0.0, 0.3, 0.1], None, &level(0.1, 1.0), &sampling).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&posterior.to_json().unwrap()).unwrap();
        type Edit = fn(&mut Vec<serde_json::Value>);
        let edits: [Edit; 4] = [
            |chains| {
                chains.pop();
            },
            |chains| chains.push(chains[0].clone()),
            |chains| {
                for chain in chains {
                    chain.as_array_mut().unwrap().pop();
                }
            },
            |chains| {
                for chain in chains {
                    let draws = chain.as_array_mut().unwrap();
                    draws.push(draws[0].clone());
                }
            },
        ];
        for (edit, held) in edits.iter().zip(["1 x 4", "3 x 4", "2 x 3", "2 x 5"]) {
            let mut edited = saved.clone();
            edit(edited["posterior"]["chains"].as_array_mut().unwrap());
            let error = StructuralPosterior::from_json(&edited.to_string())
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("records 2 x 4 draws") && error.contains(held),
                "{error}"
            );
        }
        let mut recorded = saved.clone();
        recorded["chains"] = 1.into();
        assert!(StructuralPosterior::from_json(&recorded.to_string()).is_err());
    }
    #[test]
    fn student_static_location_matches_independent_likelihood_quadrature() {
        let mut c = level(0.0, 0.8);
        let df = 3.5;
        c.student_df = Some(df);
        let y = [0.0, 1.0, 4.0, 10.0];
        let mut mass = 0.;
        let mut first = 0.;
        let mut second = 0.;
        for i in 0..20001 {
            let x = -10. + i as f64 * 0.001;
            let log_weight = -x * x / 4.
                - y.iter()
                    .map(|value| 0.5 * (df + 1.) * ((value - x).powi(2) / (df * 0.8)).ln_1p())
                    .sum::<f64>();
            let weight = log_weight.exp();
            mass += weight;
            first += weight * x;
            second += weight * x * x;
        }
        let expected_mean = first / mass;
        let expected_variance = second / mass - expected_mean.powi(2);
        let mut sampling = settings(25000);
        sampling.warmup = 1000;
        let posterior = fit(&y, None, &c, &sampling).unwrap();
        let values: Vec<_> = posterior.chains[0]
            .iter()
            .map(|d| d.terminal_state[0])
            .collect();
        assert!((mean(&values) - expected_mean).abs() < 0.03);
        assert!((covariance(&values, &values) - expected_variance).abs() < 0.035);
        assert_eq!(posterior.diagnostics().params.len(), 3);
    }
    #[test]
    fn oversized_structural_requests_and_undefined_student_means_are_rejected() {
        assert!(Component::seasonal("large".into(), 1e20, 1 << 20, fixed(0.1), 1.).is_err());
        assert!(Component::ar("large".into(), vec![0.; 4000], fixed(0.1), vec![], vec![]).is_err());
        let mut c = level(0.1, 1.);
        for df in [0., 0.5, 1., f64::INFINITY] {
            c.student_df = Some(df);
            assert!(c.validate().is_err());
        }
        c.student_df = Some(1.01);
        assert!(c.validate().is_ok());
        assert!(c.prior_predict(usize::MAX, None, 2, 1).is_err());
        let mut sampling = settings(usize::MAX);
        sampling.warmup = 0;
        assert!(fit(&[0.], None, &c, &sampling).is_err());
        let posterior = fit(&[0.], None, &c, &settings(2)).unwrap();
        assert!(posterior.forecast(usize::MAX, None, 1).is_err());
    }

    fn inverse_gamma(prior: InverseGammaPrior) -> VarianceParameter {
        VarianceParameter::InverseGamma {
            shape: prior.shape,
            scale: prior.scale,
        }
    }

    /// Every inferred variance, then every terminal state.
    fn named_draws(
        posterior: &StructuralPosterior,
        inferred: &[usize],
    ) -> crate::exact_reference::Draws {
        let collect = |name: String, pick: &dyn Fn(&StructuralDraw) -> f64| {
            let chains = posterior
                .chains
                .iter()
                .map(|chain| chain.iter().map(pick).collect())
                .collect();
            (name, chains)
        };
        let mut all: Vec<_> = inferred
            .iter()
            .map(|&i| collect(format!("innovation {i}"), &|d| d.variances[i]))
            .collect();
        all.push(collect("observation variance".into(), &|d| {
            d.observation_variance
        }));
        for i in 0..posterior.config.dimension() {
            all.push(collect(format!("terminal state {i}"), &|d| {
                d.terminal_state[i]
            }));
        }
        all
    }

    fn long_run(seed: u64, store_states: bool) -> SamplingConfig {
        SamplingConfig {
            chains: 4,
            draws: if store_states { 12_000 } else { 25_000 },
            warmup: 1000,
            thinning: 1,
            seed: seed + crate::exact_reference::seed_offset(),
            store_states,
        }
    }

    /// Moments of a damped trend beside a coefficient that drifts with a fixed
    /// variance, against quadrature over the three log variances from the model
    /// as written, with no filter or state-space matrices. Fits that keep their
    /// states draw whole paths instead of the terminal state alone, so both are
    /// checked.
    #[test]
    fn draws_match_the_exact_posterior_of_a_trend_with_a_drifting_coefficient() {
        use crate::exact_reference::TermVariance::{Fixed, Inferred};
        use crate::exact_reference::{
            assert_matches, exact_posterior, Axis, Linear, LinearGaussianModel,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(3301);
        let steps = 15;
        let damping = 0.9;
        let design: Vec<Vec<f64>> = (0..steps).map(|t| vec![(0.9 * t as f64).sin()]).collect();
        let (mut level, mut slope) = (0.4, 0.3);
        let mut y = Vec::with_capacity(steps);
        for row in &design {
            level += damping * slope + standard_normal(&mut rng) * 0.6;
            slope = damping * slope + standard_normal(&mut rng) * 0.4;
            y.push(level - row[0] + standard_normal(&mut rng) * 0.4);
        }
        y[5] = f64::NAN;
        y[steps - 1] = f64::NAN;
        let ig = |shape, scale| InverseGammaPrior { shape, scale };
        let priors = [ig(3.0, 0.6), ig(4.0, 0.6), ig(5.0, 1.5)];
        let config = StructuralConfig {
            components: vec![
                Component::regression("x".into(), vec![-0.5], vec![1.2], vec![fixed(0.05)]),
                Component::trend(
                    "trend".into(),
                    damping,
                    inverse_gamma(priors[0]),
                    inverse_gamma(priors[1]),
                    vec![0.2, 0.1],
                    vec![1.5, 0.0, 0.0, 0.5],
                )
                .unwrap(),
            ],
            observation_variance: inverse_gamma(priors[2]),
            student_df: None,
        };

        // Terms: the three initial states, then per step one coefficient, one
        // level and one slope innovation and one error.
        let mut terms = vec![Fixed(1.2), Fixed(1.5), Fixed(0.5)];
        terms.extend((0..steps).map(|_| Fixed(0.05)));
        for variance in 0..3 {
            terms.extend((0..steps).map(|_| Inferred(variance)));
        }
        let count = terms.len();
        let start = |index, constant| Linear {
            constant,
            ..Linear::term(index, count)
        };
        let (mut coefficient, mut level, mut slope) =
            (start(0, -0.5), start(1, 0.2), start(2, 0.1));
        let mut observed = Vec::new();
        for t in 0..steps {
            let term = |kind: usize| Linear::term(3 + kind * steps + t, count);
            coefficient = coefficient.plus(&term(0));
            level = level.scaled_plus(damping, &slope).plus(&term(1));
            let still = Linear {
                constant: 0.0,
                coefficients: vec![0.0; count],
            };
            slope = still.scaled_plus(damping, &slope).plus(&term(2));
            if y[t].is_finite() {
                let mean = level.scaled_plus(design[t][0], &coefficient);
                observed.push((mean.plus(&term(3)), y[t]));
            }
        }
        let model = LinearGaussianModel {
            terms,
            observed,
            latents: vec![coefficient, level, slope],
        };
        let axis = |low, high, points| Axis { low, high, points };
        let exact = exact_posterior(
            &model,
            &priors,
            &[
                axis(-7.0, 4.0, 67),
                axis(-7.0, 3.0, 61),
                axis(-5.0, 3.0, 55),
            ],
        );
        for store_states in [false, true] {
            let posterior = fit(&y, Some(&design), &config, &long_run(3302, store_states)).unwrap();
            assert_matches(&named_draws(&posterior, &[1, 2]), &exact, &priors);
        }
    }

    /// Moments of a level beside one harmonic whose two variances have
    /// different priors, against the same kind of reference: the sampler also
    /// updates how those two split their sum. The period is longer than the
    /// series, so the second coordinate acts as a slope and the data say much
    /// about the split, against the priors: a split step that ignored them fails.
    #[test]
    fn draws_match_the_exact_posterior_of_a_harmonic() {
        use crate::exact_reference::TermVariance::{Fixed, Inferred};
        use crate::exact_reference::{
            assert_matches, exact_posterior, Axis, Linear, LinearGaussianModel,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(4401);
        let steps = 16;
        let (sine, cosine) = (2.0 * std::f64::consts::PI / 24.0).sin_cos();
        let (mut a, mut b) = (1.0, -0.5);
        let mut y = Vec::with_capacity(steps);
        for _ in 0..steps {
            (a, b) = (cosine * a + sine * b, cosine * b - sine * a);
            a += standard_normal(&mut rng) * 0.2;
            b += standard_normal(&mut rng) * 1.2;
            y.push(0.7 + a + standard_normal(&mut rng) * 0.4);
        }
        y[7] = f64::NAN;
        y[steps - 1] = f64::NAN;
        let ig = |shape, scale| InverseGammaPrior { shape, scale };
        let priors = [ig(3.0, 0.7), ig(4.0, 0.4), ig(5.0, 1.0)];
        let mut season =
            Component::seasonal("season".into(), 24.0, 1, inverse_gamma(priors[0]), 1.3).unwrap();
        season.innovations[1] = inverse_gamma(priors[1]);
        let config = StructuralConfig {
            components: vec![
                Component::level("level".into(), fixed(0.02), 0.5, 0.8),
                season,
            ],
            observation_variance: inverse_gamma(priors[2]),
            student_df: None,
        };

        let mut terms = vec![Fixed(0.8), Fixed(1.3), Fixed(1.3)];
        terms.extend((0..steps).map(|_| Fixed(0.02)));
        for variance in 0..3 {
            terms.extend((0..steps).map(|_| Inferred(variance)));
        }
        let count = terms.len();
        let mut level = Linear {
            constant: 0.5,
            ..Linear::term(0, count)
        };
        let (mut a, mut b) = (Linear::term(1, count), Linear::term(2, count));
        let mut observed = Vec::new();
        for (t, &value) in y.iter().enumerate() {
            let term = |kind: usize| Linear::term(3 + kind * steps + t, count);
            let still = Linear {
                constant: 0.0,
                coefficients: vec![0.0; count],
            };
            level = level.plus(&term(0));
            (a, b) = (
                still
                    .scaled_plus(cosine, &a)
                    .scaled_plus(sine, &b)
                    .plus(&term(1)),
                still
                    .scaled_plus(cosine, &b)
                    .scaled_plus(-sine, &a)
                    .plus(&term(2)),
            );
            if value.is_finite() {
                observed.push((level.plus(&a).plus(&term(3)), value));
            }
        }
        let model = LinearGaussianModel {
            terms,
            observed,
            latents: vec![level, a, b],
        };
        let axis = |low, high, points| Axis { low, high, points };
        let exact = exact_posterior(
            &model,
            &priors,
            &[
                axis(-7.0, 4.0, 67),
                axis(-8.0, 4.5, 77),
                axis(-6.0, 3.0, 61),
            ],
        );
        let posterior = fit(&y, None, &config, &long_run(4402, false)).unwrap();
        assert_matches(&named_draws(&posterior, &[1, 2]), &exact, &priors);
    }

    /// Student-t observations around a level with both variances inferred,
    /// against importance sampling from the prior: variances, then the level's
    /// path, weighted by the Student-t density of the data. It uses neither the
    /// Gamma precisions nor a filter.
    #[test]
    fn student_draws_match_prior_importance_sampling() {
        use rayon::prelude::*;
        let y = [0.5, 2.4, f64::NAN, -1.3, 1.6, 3.4];
        let df: f64 = 3.0;
        let priors =
            [(4.0, 1.5), (5.0, 2.0)].map(|(shape, scale)| InverseGammaPrior { shape, scale });
        let mut config = level(0.0, 1.0);
        config.components[0].innovations[0] = inverse_gamma(priors[0]);
        config.observation_variance = inverse_gamma(priors[1]);
        config.student_df = Some(df);
        // q, r, the terminal level, and products that carry their dependence.
        let quantities = |q: f64, r: f64, x: f64| [q, r, x, q * q, r * r, x * x, q * x * x, r * x];
        const COUNT: usize = 8;

        // The weights' own spread gives the reference's standard error.
        let blocks: Vec<[f64; COUNT + 1]> = (0..200_u64)
            .into_par_iter()
            .map(|block| {
                let mut rng = ChaCha8Rng::seed_from_u64(90_000 + block);
                let gammas = priors.map(|p| Gamma::new(p.shape, 1.0 / p.scale).unwrap());
                let mut sums = [0.0; COUNT + 1];
                for _ in 0..40_000 {
                    let [q, r] = [0, 1].map(|k| 1.0 / gammas[k].sample(&mut rng));
                    let mut x = standard_normal(&mut rng) * 2.0_f64.sqrt();
                    let mut log_weight = 0.0;
                    for value in y {
                        x += standard_normal(&mut rng) * q.sqrt();
                        if value.is_finite() {
                            let e = value - x;
                            log_weight -=
                                0.5 * r.ln() + 0.5 * (df + 1.0) * (e * e / (df * r)).ln_1p();
                        }
                    }
                    let weight = f64::exp(log_weight);
                    sums[0] += weight;
                    for (sum, value) in sums[1..].iter_mut().zip(quantities(q, r, x)) {
                        *sum += weight * value;
                    }
                }
                sums
            })
            .collect();
        let total = |k: usize| blocks.iter().map(|b| b[k]).sum::<f64>();

        for store_states in [false, true] {
            let posterior = fit(&y, None, &config, &long_run(5502, store_states)).unwrap();
            for k in 0..COUNT {
                let expected = total(k + 1) / total(0);
                let reference_error = blocks
                    .iter()
                    .map(|b| (b[k + 1] - expected * b[0]).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    / total(0);
                // `[chain][draw][parameter]`, with one parameter.
                let samples: Vec<Vec<Vec<f64>>> = posterior
                    .chains
                    .iter()
                    .map(|chain| {
                        chain
                            .iter()
                            .map(|d| {
                                let (q, r) = (d.variances[0], d.observation_variance);
                                vec![quantities(q, r, d.terminal_state[0])[k]]
                            })
                            .collect()
                    })
                    .collect();
                let report = crate::forecast_diagnostics::parameter_diagnostics(
                    &samples,
                    &["quantity".to_string()],
                );
                let summary = &report.params[0];
                let error = summary.mcse_mean.hypot(reference_error);
                let z = (summary.mean - expected) / error;
                assert!(
                    z.abs() < 4.5,
                    "quantity {k}: {} against {expected}, {z:.1} standard errors",
                    summary.mean
                );
                // Neither the prior's variances nor its level at 0 would pass.
                let prior = [0.5, 0.5, 0.0];
                if k < 3 {
                    assert!(
                        (prior[k] - expected).abs() > 10.0 * error,
                        "quantity {k}: {expected} is too close to its prior mean"
                    );
                }
            }
        }
    }
}
