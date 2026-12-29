//! Joint latent-Gaussian dynamic regressions, with block elliptical slice inference.
//! Gaussian prior scales and NB dispersion are fixed model specifications.
//! Group coefficients equal an uncertain population coefficient plus a Gaussian
//! deviation; group random walks can additionally share a common random walk.
use crate::autodiff::softplus;
use crate::data::check_column_names;
use crate::forecast_common::BayesianForecastError as Error;
use crate::forecast_common::{
    check_iterations, checked_value_count, forecast_seed as keyed_forecast_seed, invalid_config,
    numerical, retains, run_chains, standard_normal, DrawValues,
    DYNAMIC_GLM_FIT_SEED_DOMAIN as FIT_SEED_DOMAIN,
    DYNAMIC_GLM_FORECAST_SEED_DOMAIN as FORECAST_SEED_DOMAIN,
    DYNAMIC_GLM_PRIOR_FORECAST_SEED_DOMAIN as PRIOR_FORECAST_SEED_DOMAIN,
    DYNAMIC_GLM_PRIOR_SEED_DOMAIN as PRIOR_SEED_DOMAIN, MAX_MATERIALIZED_VALUES,
};
use crate::graph::ObsFamily;
use crate::observation::sigmoid;
use crate::seeding::data_seed;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

mod approximation;
use approximation::Approximation;

pub type Panel = Vec<Vec<f64>>;
pub type Design = Vec<Vec<Vec<f64>>>;
pub type Paths = Vec<Vec<Panel>>;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Family {
    Poisson,
    NegativeBinomial,
    HurdleLogNormal,
    Gaussian,
}

/// `Family` above is left alone deliberately: all its variants are unit
/// variants, so `deny_unknown_fields` is inert on it, and serde already refuses
/// an unrecognised family name.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicGlmConfig {
    pub family: Family,
    pub initial_mean: f64,
    pub occurrence_initial_mean: f64,
    pub coefficient_sd: f64,
    pub group_sd: f64,
    pub process_sd: f64,
    pub shared_process_sd: f64,
    pub observation_sd: f64,
    pub dispersion: f64,
    pub chains: usize,
    pub draws: usize,
    pub warmup: usize,
    pub thin: usize,
    pub seed: u64,
}
impl Default for DynamicGlmConfig {
    fn default() -> Self {
        Self {
            family: Family::Poisson,
            initial_mean: 0.,
            occurrence_initial_mean: 0.,
            coefficient_sd: 1.,
            group_sd: 0.5,
            process_sd: 0.1,
            shared_process_sd: 0.,
            observation_sd: 1.,
            dispersion: 5.,
            chains: 4,
            draws: 1000,
            warmup: 1000,
            thin: 1,
            seed: 42,
        }
    }
}
impl DynamicGlmConfig {
    pub fn validate(&self) -> Result<(), Error> {
        for (name, x) in [
            ("coefficient_sd", self.coefficient_sd),
            ("observation_sd", self.observation_sd),
            ("dispersion", self.dispersion),
        ] {
            if !x.is_finite() || x <= 0. {
                return Err(invalid_config(format!(
                    "{name} must be finite and positive"
                )));
            }
        }
        for (name, x) in [
            ("group_sd", self.group_sd),
            ("process_sd", self.process_sd),
            ("shared_process_sd", self.shared_process_sd),
        ] {
            if !x.is_finite() || x < 0. {
                return Err(invalid_config(format!(
                    "{name} must be finite and nonnegative"
                )));
            }
        }
        if !self.initial_mean.is_finite()
            || !self.occurrence_initial_mean.is_finite()
            || self.chains == 0
            || self.draws == 0
            || self.thin == 0
        {
            return Err(invalid_config(
                "finite initial means and positive chains/draws/thin required",
            ));
        }
        self.draws
            .checked_mul(self.thin)
            .and_then(|n| n.checked_add(self.warmup))
            .ok_or_else(|| invalid_config("iteration count overflow"))?;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicGlmDraw {
    /// [component][coefficient], including intercept at column zero.
    pub population_coefficients: Vec<Vec<f64>>,
    /// [component][group][coefficient].
    pub coefficients: Vec<Panel>,
    /// [component][group][training time], excludes regression contribution.
    pub states: Vec<Panel>,
}

impl DrawValues for DynamicGlmDraw {
    fn values(&self) -> Vec<f64> {
        self.population_coefficients
            .iter()
            .chain(self.coefficients.iter().flatten())
            .flatten()
            .chain(self.states.iter().flatten().filter_map(|path| path.last()))
            .copied()
            .collect()
    }
}
/// The steps a chain took for one component of the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Steps {
    /// Independent draws: the component's posterior is Gaussian.
    Exact,
    /// Elliptical slices from a Gaussian approximation of the posterior.
    Approximation,
    /// Elliptical slices from the prior, because factoring an approximation of
    /// a model this large would take too long.
    PriorTooLarge,
    /// Elliptical slices from the prior, because the search for the mode
    /// failed or the numbers are too far apart to factor.
    PriorNoApproximation,
}

impl Steps {
    /// The name in `sampler_stats`. The last is what 0.16.0 calls its only
    /// sampler, which is the same one.
    fn name(self) -> &'static str {
        match self {
            Steps::Exact => "independent_gaussian",
            Steps::Approximation => "approximation_elliptical_slice",
            Steps::PriorTooLarge | Steps::PriorNoApproximation => "block_elliptical_slice",
        }
    }
    fn description(self) -> &'static str {
        match self {
            Steps::Exact => "independent draws from a Gaussian posterior",
            Steps::Approximation => {
                "block elliptical slice around a Gaussian approximation of the posterior"
            }
            Steps::PriorTooLarge | Steps::PriorNoApproximation => {
                "block elliptical slice with steps from the prior"
            }
        }
    }
    /// Why the steps came from the prior, if they did.
    fn fallback(self) -> Option<&'static str> {
        match self {
            Steps::Exact | Steps::Approximation => None,
            Steps::PriorTooLarge => Some("too large to factor an approximation"),
            Steps::PriorNoApproximation => Some("no usable approximation"),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicGlmPosterior {
    pub config: DynamicGlmConfig,
    pub chains: Vec<Vec<DynamicGlmDraw>>,
    pub groups: usize,
    pub time_count: usize,
    pub features: usize,
    /// Includes warmup and all thinning transitions.
    pub likelihood_evaluations: Vec<usize>,
    pub observed_count: usize,
    /// Whether the fit was given exposure, in which case its rate is per unit
    /// of exposure and [`forecast`](Self::forecast) needs the future exposure.
    /// `None` when unknown: a version 1 artifact did not record it, and a
    /// count forecast from one must be given exposure too.
    #[serde(
        default,
        deserialize_with = "recorded",
        skip_serializing_if = "Option::is_none"
    )]
    pub fitted_with_exposure: Option<bool>,
    /// The names of the training design's columns, if it had any, to compare
    /// with those of a future design. [`fit_dynamic_glm`] is given none, so
    /// its caller sets them, and [`forecast`](Self::forecast) cannot check them.
    #[serde(
        default,
        deserialize_with = "recorded",
        skip_serializing_if = "Option::is_none"
    )]
    pub exog_columns: Option<Vec<String>>,
    /// The steps the chains took, by component. `None` for a posterior saved
    /// by an earlier version, whose steps came from the prior.
    #[serde(
        default,
        deserialize_with = "recorded",
        skip_serializing_if = "Option::is_none"
    )]
    pub steps: Option<Vec<Steps>>,
}
/// A stored optional field holds a value when present. Without this, a null
/// would read as an absent field, and one for `fitted_with_exposure` would pass
/// as a version 1 posterior, which has none.
fn recorded<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicGlmForecast {
    /// All arrays are [chain][draw][group][horizon].
    pub mean_paths: Paths,
    pub observation_paths: Paths,
    /// Hurdle only; other families return empty arrays.
    pub occurrence_paths: Paths,
    pub positive_mean_paths: Paths,
}

/// One elliptical-slice block and the likelihood terms it can move.
struct Block {
    range: std::ops::Range<usize>,
    component: usize,
    /// `None` for the population and shared-walk blocks, which touch every
    /// group; a group's own blocks touch only that group's observations.
    group: Option<usize>,
    /// Random-walk innovations rather than coefficients.
    walk: bool,
}

impl Block {
    /// The prior scale that multiplies this block's coordinates in
    /// [`Layout::decode`]. A block whose scale is zero cannot move the
    /// likelihood or the decoded draw.
    fn scale(&self, cfg: &DynamicGlmConfig) -> f64 {
        match (self.walk, self.group) {
            (false, None) => cfg.coefficient_sd,
            (false, Some(_)) => cfg.group_sd,
            (true, None) => cfg.shared_process_sd,
            (true, Some(_)) => cfg.process_sd,
        }
    }
}

struct Layout {
    groups: usize,
    times: usize,
    k: usize,
    components: usize,
}
impl Layout {
    fn checked(groups: usize, times: usize, k: usize, components: usize) -> Result<Self, Error> {
        groups
            .checked_add(1)
            .and_then(|blocks| {
                k.checked_add(times)
                    .and_then(|width| width.checked_mul(blocks))
            })
            .and_then(|width| width.checked_mul(components))
            .ok_or_else(|| invalid_config("latent layout dimension overflow"))?;
        Ok(Self {
            groups,
            times,
            k,
            components,
        })
    }
    fn width(&self) -> usize {
        self.k * (1 + self.groups) + self.times * (1 + self.groups)
    }
    fn size(&self) -> usize {
        self.width() * self.components
    }
    /// Per component: the population coefficients, each group's coefficient
    /// deviations, the shared walk's innovations, then each group's.
    fn blocks(&self) -> Vec<Block> {
        let mut out = Vec::new();
        for component in 0..self.components {
            let mut offset = component * self.width();
            for (width, walk) in [(self.k, false), (self.times, true)] {
                for slot in 0..=self.groups {
                    out.push(Block {
                        range: offset..offset + width,
                        component,
                        group: slot.checked_sub(1),
                        walk,
                    });
                    offset += width;
                }
            }
        }
        out
    }
    fn decode(&self, z: &[f64], cfg: &DynamicGlmConfig) -> DynamicGlmDraw {
        let mut population_coefficients = Vec::new();
        let mut coefficients = Vec::new();
        let mut states = Vec::new();
        for c in 0..self.components {
            let base = c * self.width();
            let mut population: Vec<f64> = z[base..base + self.k]
                .iter()
                .map(|x| x * cfg.coefficient_sd)
                .collect();
            population[0] += if c == 1 {
                cfg.occurrence_initial_mean
            } else {
                cfg.initial_mean
            };
            let group_beta = (0..self.groups)
                .map(|g| {
                    (0..self.k)
                        .map(|j| population[j] + cfg.group_sd * z[base + self.k * (g + 1) + j])
                        .collect()
                })
                .collect();
            let rw = base + self.k * (1 + self.groups);
            let group_states = (0..self.groups)
                .map(|g| {
                    let mut level = 0.;
                    (0..self.times)
                        .map(|t| {
                            level += cfg.shared_process_sd * z[rw + t]
                                + cfg.process_sd * z[rw + (g + 1) * self.times + t];
                            level
                        })
                        .collect()
                })
                .collect();
            population_coefficients.push(population);
            coefficients.push(group_beta);
            states.push(group_states);
        }
        DynamicGlmDraw {
            population_coefficients,
            coefficients,
            states,
        }
    }
}

/// `seed` keyed to the panel's shape and counts.
fn panel_seed(seed: u64, y: &Panel) -> u64 {
    let groups = std::iter::once(y.len() as f64);
    data_seed(seed, groups.chain(y.iter().flatten().copied()))
}

pub fn fit_dynamic_glm(
    y: &Panel,
    exog: Option<&Design>,
    exposure: Option<&Panel>,
    config: &DynamicGlmConfig,
) -> Result<DynamicGlmPosterior, Error> {
    config.validate()?;
    // Not in `validate`, which loading a saved fit also runs.
    check_iterations(config.chains, config.warmup + config.draws * config.thin)
        .map_err(invalid_config)?;
    let groups = y.len();
    let times = y.first().map_or(0, Vec::len);
    if groups == 0 || times == 0 || y.iter().any(|row| row.len() != times) {
        return Err(invalid_config(
            "y must be a nonempty rectangular group-by-time panel",
        ));
    }
    let features = exog.and_then(|x| x.first()?.first()).map_or(0, Vec::len);
    validate_design(exog, exposure, groups, times, features, config)?;
    let count = matches!(config.family, Family::Poisson | Family::NegativeBinomial);
    let mut observed_count = 0;
    for (g, row) in y.iter().enumerate() {
        for (t, &value) in row.iter().enumerate() {
            if value.is_nan() {
                continue;
            }
            if !supported_observation(value, config.family) {
                return Err(invalid_config("observations must be supported finite values or NaN; counts must be exact nonnegative integers below 2^53"));
            }
            if count && exposure.is_some_and(|e| e[g][t] == 0.) && value != 0. {
                return Err(invalid_config(
                    "positive counts are impossible at zero exposure",
                ));
            }
            observed_count += 1;
        }
    }
    let layout = Layout::checked(
        groups,
        times,
        features
            .checked_add(1)
            .ok_or_else(|| invalid_config("feature count overflow"))?,
        if config.family == Family::HurdleLogNormal {
            2
        } else {
            1
        },
    )?;
    allocation(&[config.chains, config.draws, layout.size()])?;
    let panel = PanelLikelihood {
        y,
        exog,
        exposure,
        config,
        layout: &layout,
    };
    let approximations: Vec<_> = (0..layout.components)
        .map(|component| Approximation::new(&panel, component))
        .collect();
    // The chain's start is drawn from its sampling stream, not from a separate
    // start stream as in `run_gibbs_chains`.
    let seed = panel_seed(config.seed, y);
    let results = run_chains(config.chains, seed, FIT_SEED_DOMAIN, |_, _, rng| {
        sample_chain(&panel, &approximations, rng)
    })?;
    let (chains, likelihood_evaluations) = results.into_iter().unzip();
    let posterior = DynamicGlmPosterior {
        config: config.clone(),
        chains,
        groups,
        time_count: times,
        features,
        likelihood_evaluations,
        observed_count,
        fitted_with_exposure: Some(exposure.is_some()),
        exog_columns: None,
        steps: Some(approximations.iter().map(steps).collect()),
    };
    posterior.validate()?;
    Ok(posterior)
}

fn steps(approximation: &Result<Approximation, Steps>) -> Steps {
    match approximation {
        Ok(approximation) if approximation.is_exact() => Steps::Exact,
        Ok(_) => Steps::Approximation,
        Err(steps) => *steps,
    }
}

/// One chain, and the likelihood evaluations it took. The components are
/// independent given the data, so each has a chain of its own: around its
/// approximation, or from the prior where it has none.
fn sample_chain(
    panel: &PanelLikelihood,
    approximations: &[Result<Approximation, Steps>],
    rng: &mut ChaCha8Rng,
) -> Result<(Vec<DynamicGlmDraw>, usize), Error> {
    let config = panel.config;
    let mut chains = Vec::with_capacity(approximations.len());
    let mut evaluations = 0;
    for (component, approximation) in approximations.iter().enumerate() {
        let (chain, count) = match approximation {
            Ok(approximation) => {
                let (chain, count) = ApproximationChain::new(approximation, rng)?;
                (ComponentChain::Approximation(chain), count)
            }
            Err(_) => {
                let (chain, count) = PriorChain::new(panel, component, rng)?;
                (ComponentChain::Prior(chain), count)
            }
        };
        chains.push(chain);
        evaluations += count;
    }
    let mut samples = Vec::with_capacity(config.draws);
    for iteration in 0..config.warmup + config.draws * config.thin {
        for chain in &mut chains {
            evaluations += match chain {
                ComponentChain::Approximation(chain) => chain.sweep(rng)?,
                ComponentChain::Prior(chain) => chain.sweep(rng)?,
            };
        }
        if retains(config.warmup, config.thin, iteration) {
            let mut draw = DynamicGlmDraw {
                population_coefficients: Vec::new(),
                coefficients: Vec::new(),
                states: Vec::new(),
            };
            for chain in &chains {
                match chain {
                    ComponentChain::Approximation(chain) => chain.record(&mut draw),
                    ComponentChain::Prior(chain) => chain.record(&mut draw)?,
                }
            }
            samples.push(draw);
        }
    }
    Ok((samples, evaluations))
}

enum ComponentChain<'a> {
    Approximation(ApproximationChain<'a>),
    Prior(PriorChain<'a>),
}

/// How often a start may be halved: after this many a standard normal is zero.
const MAX_START_HALVINGS: usize = 1100;

/// Predictors past this are refused, and the scales of their coefficients. A
/// product of the two could overflow, and a sum that has overflowed says
/// nothing about its sign. Scales and their ratios past this could overflow
/// when an approximation multiplies them together and squares them.
const MAX_MAGNITUDE: f64 = 1e50;

/// A slice from the prior compares log likelihoods that differ by about 1.
/// Doubles past this are 1/64 apart or more. At 7e14 the draws of an intercept
/// were 4% too wide and at 7e15 20%, with nothing in R-hat to show it.
const MAX_LOG_LIKELIHOOD: f64 = 1e14;

/// A chain in the coordinates of a Gaussian approximation of the posterior. A
/// sweep updates the population coefficients with the shared walk, then each
/// group's coefficients with its own walk, by elliptical slice sampling, and
/// last the population coefficients alone. The slice likelihood is the ratio of
/// the posterior to the approximation. Where that is nearly flat updates take
/// large steps, and where the approximation is the posterior the draws are
/// independent.
struct ApproximationChain<'a> {
    approximation: &'a Approximation,
    blocks: Vec<(Option<usize>, std::ops::Range<usize>)>,
    /// Standard normal under the approximation.
    z: Vec<f64>,
    /// `z` in natural units, and each group's log ratio there.
    latent: approximation::Latent,
    log_ratio: Vec<f64>,
}

impl<'a> ApproximationChain<'a> {
    /// Start at a draw from the approximation, pulled toward its mode if the
    /// posterior density underflows there; also returns the likelihood
    /// evaluations that took.
    fn new(approximation: &'a Approximation, rng: &mut ChaCha8Rng) -> Result<(Self, usize), Error> {
        let mut chain = Self {
            approximation,
            blocks: approximation.blocks(),
            z: vec![0.; approximation.coordinates()],
            latent: approximation.latent(),
            log_ratio: vec![0.; approximation.groups()],
        };
        chain.redraw(rng);
        // Zero maps to the mode.
        for evaluations in 1..=MAX_START_HALVINGS {
            for (g, log_ratio) in chain.log_ratio.iter_mut().enumerate() {
                *log_ratio = approximation.log_ratio(g, &chain.latent);
            }
            if chain.log_ratio.iter().all(|x| x.is_finite()) {
                return Ok((chain, evaluations));
            }
            chain.z.iter_mut().for_each(|z| *z *= 0.5);
            approximation.decode(&chain.z, &mut chain.latent);
        }
        Err(numerical(
            "initial likelihood is not finite; review data and prior scales",
        ))
    }

    /// An independent draw from the approximation.
    fn redraw(&mut self, rng: &mut ChaCha8Rng) {
        for (_, range) in &self.blocks {
            self.z[range.clone()].fill_with(|| standard_normal(rng));
        }
        self.approximation.decode(&self.z, &mut self.latent);
    }

    /// Update every block once; returns the likelihood evaluations it took, or
    /// one for an independent draw, which takes none.
    fn sweep(&mut self, rng: &mut ChaCha8Rng) -> Result<usize, Error> {
        if self.approximation.is_exact() {
            self.redraw(rng);
            return Ok(1);
        }
        let mut evaluations = 0;
        for (group, range) in &self.blocks {
            let groups = group.map_or(0..self.log_ratio.len(), |g| g..g + 1);
            let current = self.log_ratio[groups.clone()].iter().sum();
            let (approximation, latent) = (self.approximation, &mut self.latent);
            let log_ratio = &mut self.log_ratio;
            // The accepted point is the last one evaluated, so `latent` and
            // `log_ratio` end at it.
            let (_, count) = crate::elliptical_slice::update(
                &mut self.z,
                range.clone(),
                current,
                |z| {
                    if group.is_none() {
                        approximation.decode_top(z, latent);
                    }
                    for g in groups.clone() {
                        approximation.decode_group(z, g, latent);
                        log_ratio[g] = approximation.log_ratio(g, latent);
                    }
                    log_ratio[groups.clone()].iter().sum()
                },
                rng,
            )
            .map_err(|e| numerical(e.to_string()))?;
            evaluations += count;
        }
        self.approximation
            .redraw_population(&mut self.z, &mut self.latent, rng);
        Ok(evaluations)
    }

    fn record(&self, draw: &mut DynamicGlmDraw) {
        let latent = &self.latent;
        let rows =
            |values: &[f64], width: usize| values.chunks(width).map(<[f64]>::to_vec).collect();
        draw.population_coefficients.push(latent.population.clone());
        draw.coefficients
            .push(rows(&latent.coefficients, latent.population.len()));
        draw.states.push(rows(&latent.states, latent.shared.len()));
    }
}

/// A chain in the independent standard-normal coordinates of the prior, for a
/// component without a usable approximation.
struct PriorChain<'a> {
    panel: &'a PanelLikelihood<'a>,
    blocks: Vec<Block>,
    /// Laid out for every component; only this one's coordinates are used.
    z: Vec<f64>,
    cache: PanelCache,
}

impl<'a> PriorChain<'a> {
    /// Start near the prior mean, pulled toward it if the likelihood
    /// underflows there; also returns the likelihood evaluations that took.
    fn new(
        panel: &'a PanelLikelihood<'a>,
        component: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<(Self, usize), Error> {
        let layout = panel.layout;
        // A block whose prior scale is zero (the default shared walk, or group
        // deviations or walks switched off) is multiplied by zero in `decode`,
        // so its coordinates never reach the likelihood or a draw. Updating it
        // would cost a likelihood pass over every group it touches and consume
        // random numbers for nothing; it keeps its start value instead.
        let blocks = (layout.blocks().into_iter())
            .filter(|block| block.component == component && block.scale(panel.config) != 0.0)
            .collect();
        // Close starts. A block the data say nothing about is not at its prior
        // yet: each sweep halves what its variance lacks.
        let mut z = vec![0.; layout.size()];
        let own = component * layout.width()..(component + 1) * layout.width();
        z[own].fill_with(|| standard_normal(rng) * 0.1);
        let mut cache = PanelCache::new(panel, component, &z);
        let mut evaluations = 1;
        if !cache.log_likelihood().is_finite() {
            let mean = PanelCache::new(panel, component, &vec![0.; z.len()]);
            evaluations += 1;
            if !mean.log_likelihood().is_finite() {
                return Err(numerical(
                    "initial likelihood is not finite, not even at the prior mean; review data and prior scales",
                ));
            }
        }
        // Halved often enough, the start is the prior mean.
        while !cache.log_likelihood().is_finite() {
            z.iter_mut().for_each(|z| *z *= 0.5);
            cache = PanelCache::new(panel, component, &z);
            evaluations += 1;
        }
        let chain = Self {
            panel,
            blocks,
            z,
            cache,
        };
        Ok((chain, evaluations))
    }

    fn sweep(&mut self, rng: &mut ChaCha8Rng) -> Result<usize, Error> {
        let mut evaluations = 0;
        for block in &self.blocks {
            evaluations += self.cache.update(self.panel, &mut self.z, block, rng)?;
        }
        Ok(evaluations)
    }

    fn record(&self, draw: &mut DynamicGlmDraw) -> Result<(), Error> {
        let log_likelihood = self.cache.log_likelihood();
        if log_likelihood.abs() > MAX_LOG_LIKELIHOOD {
            return Err(numerical(format!(
                "the log likelihood is {log_likelihood:.1e}, too large for double precision to resolve the differences of about 1 that sampling needs; review data and prior scales"
            )));
        }
        let layout = self.panel.layout;
        let mut all = layout.decode(&self.z, self.panel.config);
        let c = self.cache.component;
        let population = all.population_coefficients.swap_remove(c);
        draw.population_coefficients.push(population);
        draw.coefficients.push(all.coefficients.swap_remove(c));
        draw.states.push(all.states.swap_remove(c));
        Ok(())
    }
}

/// The observation model over the training panel, evaluated one group at a
/// time: every latent block moves either one group's linear predictor or all
/// of them, so a block's slice evaluations need only the groups it touches.
struct PanelLikelihood<'a> {
    y: &'a Panel,
    exog: Option<&'a Design>,
    exposure: Option<&'a Panel>,
    config: &'a DynamicGlmConfig,
    layout: &'a Layout,
}

impl PanelLikelihood<'_> {
    /// Linear predictor of one component for one group at every training
    /// time, read straight from the latent vector with the arithmetic
    /// [`Layout::decode`] and [`predictor`] use.
    fn fill_predictor(
        &self,
        z: &[f64],
        component: usize,
        group: usize,
        beta: &mut [f64],
        eta: &mut [f64],
    ) {
        let (layout, cfg) = (self.layout, self.config);
        let base = component * layout.width();
        let initial = if component == 1 {
            cfg.occurrence_initial_mean
        } else {
            cfg.initial_mean
        };
        let deviations = base + layout.k * (group + 1);
        for (j, b) in beta.iter_mut().enumerate() {
            let mut population = z[base + j] * cfg.coefficient_sd;
            if j == 0 {
                population += initial;
            }
            *b = population + cfg.group_sd * z[deviations + j];
        }
        let shared = base + layout.k * (1 + layout.groups);
        let own = shared + (group + 1) * layout.times;
        let mut level = 0.;
        for (t, out) in eta.iter_mut().enumerate() {
            level += cfg.shared_process_sd * z[shared + t] + cfg.process_sd * z[own + t];
            *out = predictor(beta, self.exog.map(|x| &x[group][t]), level);
        }
    }

    /// What `eta`, one component's predictors, adds for one group.
    fn group_log_likelihood(&self, component: usize, group: usize, eta: &[f64]) -> f64 {
        let mut lp = 0.;
        for (t, &value) in self.y[group].iter().enumerate() {
            if value.is_nan() {
                continue;
            }
            let exposure = self.exposure.map_or(1., |e| e[group][t]);
            lp += log_likelihood(value, component, eta[t], exposure, self.config);
        }
        lp
    }
}

/// One component's linear predictors and per-group log likelihoods at the
/// chain's current latent state, kept in step with it block by block.
struct PanelCache {
    component: usize,
    /// [group * times + time].
    eta: Vec<f64>,
    group_lp: Vec<f64>,
    proposed_eta: Vec<f64>,
    proposed_lp: Vec<f64>,
    beta: Vec<f64>,
}

impl PanelCache {
    fn new(panel: &PanelLikelihood, component: usize, z: &[f64]) -> Self {
        let layout = panel.layout;
        let times = layout.times;
        let mut beta = vec![0.; layout.k];
        let mut eta = vec![0.; layout.groups * times];
        let group_lp = (eta.chunks_mut(times).enumerate())
            .map(|(g, row)| {
                panel.fill_predictor(z, component, g, &mut beta, row);
                panel.group_log_likelihood(component, g, row)
            })
            .collect();
        Self {
            component,
            eta,
            group_lp,
            proposed_eta: vec![0.; layout.groups * times],
            proposed_lp: vec![0.; layout.groups],
            beta,
        }
    }

    fn log_likelihood(&self) -> f64 {
        self.group_lp.iter().sum()
    }

    /// One elliptical slice update of `block`; returns the likelihood
    /// evaluations it took. The slice sees only the touched groups' terms,
    /// which differ from the full panel log likelihood by a constant.
    fn update<R: Rng + ?Sized>(
        &mut self,
        panel: &PanelLikelihood,
        z: &mut [f64],
        block: &Block,
        rng: &mut R,
    ) -> Result<usize, Error> {
        let layout = panel.layout;
        let times = layout.times;
        let groups = block.group.map_or(0..layout.groups, |g| g..g + 1);
        let current = groups.clone().map(|g| self.group_lp[g]).sum::<f64>();
        let c = self.component;
        debug_assert_eq!(block.component, c);
        let Self {
            proposed_eta,
            proposed_lp,
            beta,
            ..
        } = self;
        let (_, evaluations) = crate::elliptical_slice::update(
            z,
            block.range.clone(),
            current,
            |z| {
                let mut lp = 0.;
                for g in groups.clone() {
                    let row = &mut proposed_eta[g * times..(g + 1) * times];
                    panel.fill_predictor(z, c, g, beta, row);
                    proposed_lp[g] = panel.group_log_likelihood(c, g, row);
                    lp += proposed_lp[g];
                }
                lp
            },
            rng,
        )
        .map_err(|e| numerical(e.to_string()))?;
        // The accepted point was the last one evaluated.
        let rows = groups.start * times..groups.end * times;
        self.eta[rows.clone()].copy_from_slice(&self.proposed_eta[rows]);
        self.group_lp[groups.clone()].copy_from_slice(&self.proposed_lp[groups]);
        Ok(evaluations)
    }
}

fn predictor(beta: &[f64], x: Option<&Vec<f64>>, state: f64) -> f64 {
    beta[0] + state + x.map_or(0., |x| x.iter().zip(&beta[1..]).map(|(x, b)| x * b).sum())
}

/// Independent Gaussian prior draws, followed by recursive predictive simulation.
///
/// The simulation noise comes from its own seed domain: a posterior forecast
/// called with the same seed must not replay the prior predictive's noise.
pub fn prior_predictive(
    config: &DynamicGlmConfig,
    groups: usize,
    steps: usize,
    exog: Option<&Design>,
    exposure: Option<&Panel>,
) -> Result<DynamicGlmForecast, Error> {
    prior_draws(config, groups, steps, exog, exposure)?.forecast_in_domain(
        steps,
        exog,
        exposure,
        config.seed,
        PRIOR_FORECAST_SEED_DOMAIN,
    )
}

/// The prior draws `prior_predictive` simulates from, as a one-time posterior.
fn prior_draws(
    config: &DynamicGlmConfig,
    groups: usize,
    steps: usize,
    exog: Option<&Design>,
    exposure: Option<&Panel>,
) -> Result<DynamicGlmPosterior, Error> {
    config.validate()?;
    if groups == 0 || steps == 0 {
        return Err(invalid_config("groups and steps must be positive"));
    }
    let features = exog.and_then(|x| x.first()?.first()).map_or(0, Vec::len);
    validate_design(exog, exposure, groups, steps, features, config)?;
    allocation(&[config.chains, config.draws, groups, steps, 4])?;
    let layout = Layout::checked(
        groups,
        1,
        features
            .checked_add(1)
            .ok_or_else(|| invalid_config("feature count overflow"))?,
        if config.family == Family::HurdleLogNormal {
            2
        } else {
            1
        },
    )?;
    allocation(&[config.chains, config.draws, layout.size()])?;
    let chains = run_chains(
        config.chains,
        config.seed,
        PRIOR_SEED_DOMAIN,
        |_, _, rng| {
            Ok::<_, Error>(
                (0..config.draws)
                    .map(|_| {
                        let z = (0..layout.size())
                            .map(|_| standard_normal(rng))
                            .collect::<Vec<_>>();
                        let mut draw = layout.decode(&z, config);
                        for component in &mut draw.states {
                            for group in component {
                                group[0] = 0.;
                            }
                        }
                        draw
                    })
                    .collect(),
            )
        },
    )?;
    Ok(DynamicGlmPosterior {
        config: config.clone(),
        chains,
        groups,
        time_count: 1,
        features,
        likelihood_evaluations: vec![0; config.chains],
        observed_count: 0,
        fitted_with_exposure: Some(exposure.is_some()),
        exog_columns: None,
        steps: None,
    })
}
/// The log likelihood of `y` that depends on `component`'s predictor `eta`: all
/// of it, or for a hurdle that of the positive amount (component 0) or of its
/// occurrence (component 1).
fn log_likelihood(
    y: f64,
    component: usize,
    eta: f64,
    exposure: f64,
    cfg: &DynamicGlmConfig,
) -> f64 {
    match cfg.family {
        Family::Poisson | Family::NegativeBinomial => {
            // No exposure, or a level so far below zero that it overflowed.
            if exposure == 0. || eta == f64::NEG_INFINITY {
                return if y == 0. { 0. } else { f64::NEG_INFINITY };
            }
            let log_mu = eta + exposure.ln();
            if cfg.family == Family::Poisson {
                return crate::count_sampling::log_mass_from_log_rate(y, log_mu);
            }
            crate::negative_binomial::log_mass(y, log_mu, cfg.dispersion)
        }
        Family::Gaussian => {
            -0.5 * ((y - eta) / cfg.observation_sd).powi(2)
                - cfg.observation_sd.ln()
                - 0.5 * std::f64::consts::TAU.ln()
        }
        Family::HurdleLogNormal if component == 1 => {
            if y == 0. {
                -softplus(eta)
            } else {
                -softplus(-eta)
            }
        }
        Family::HurdleLogNormal if y == 0. => 0.,
        Family::HurdleLogNormal => {
            -y.ln()
                - cfg.observation_sd.ln()
                - 0.5 * std::f64::consts::TAU.ln()
                - 0.5 * ((y.ln() - eta) / cfg.observation_sd).powi(2)
        }
    }
}

/// The first dynamic GLM artifact version to record whether the fit had exposure.
const EXPOSURE_RECORDED_VERSION: u32 = 2;

impl DynamicGlmPosterior {
    /// Versioned fitted state with missing observations encoded as JSON null:
    /// version 2, which records whether the fit had exposure and the names of
    /// the training design's columns, if it had any, or version 1 for a
    /// posterior loaded from a version 1 artifact, which knows neither.
    pub fn to_json(&self, observations: &Panel) -> Result<String, Error> {
        self.validate()?;
        validate_saved_observations(observations, self)?;
        serde_json::to_string(&Artifact {
            version: if self.fitted_with_exposure.is_some() {
                EXPOSURE_RECORDED_VERSION
            } else {
                1
            },
            posterior: self.clone(),
            observations: observations
                .iter()
                .map(|g| g.iter().map(|x| x.is_finite().then_some(*x)).collect())
                .collect(),
        })
        .map_err(|e| invalid_config(e.to_string()))
    }
    /// Load a version 1 or 2 artifact. Version 2 must record whether the fit
    /// had exposure and version 1 must not.
    pub fn from_json(json: &str) -> Result<(Self, Panel), Error> {
        let artifact: Artifact =
            serde_json::from_str(json).map_err(|e| invalid_config(e.to_string()))?;
        if !matches!(artifact.version, 1 | EXPOSURE_RECORDED_VERSION) {
            return Err(invalid_config("unsupported dynamic GLM artifact version"));
        }
        if (artifact.version == EXPOSURE_RECORDED_VERSION)
            != artifact.posterior.fitted_with_exposure.is_some()
        {
            return Err(invalid_config(
                "a version 2 dynamic GLM artifact records fitted_with_exposure and a version 1 one does not",
            ));
        }
        artifact.posterior.validate()?;
        let observations = artifact
            .observations
            .into_iter()
            .map(|g| g.into_iter().map(|x| x.unwrap_or(f64::NAN)).collect())
            .collect();
        validate_saved_observations(&observations, &artifact.posterior)?;
        Ok((artifact.posterior, observations))
    }
    fn validate(&self) -> Result<(), Error> {
        self.config.validate()?;
        if self.groups == 0
            || self.time_count == 0
            || self.chains.len() != self.config.chains
            || self.likelihood_evaluations.len() != self.chains.len()
            || self.features == usize::MAX
        {
            return Err(invalid_config("invalid posterior dimensions"));
        }
        if self.fitted_with_exposure == Some(true) && !takes_exposure(self.config.family) {
            return Err(invalid_config(
                "exposure is supported only for count families",
            ));
        }
        if let Some(names) = &self.exog_columns {
            if self.fitted_with_exposure.is_none() {
                return Err(invalid_config(
                    "column names need dynamic GLM artifact version 2",
                ));
            }
            check_column_names("exog", names, self.features)
                .map_err(|error| invalid_config(error.to_string()))?;
        }
        let components = if self.config.family == Family::HurdleLogNormal {
            2
        } else {
            1
        };
        if self.steps.as_ref().is_some_and(|s| s.len() != components) {
            return Err(invalid_config("steps need one entry per component"));
        }
        if self.steps.is_some() && self.fitted_with_exposure.is_none() {
            return Err(invalid_config("steps need dynamic GLM artifact version 2"));
        }
        allocation(&[
            self.groups,
            self.time_count,
            self.config.chains,
            self.config.draws,
            components,
        ])?;
        allocation(&[
            self.groups,
            self.features + 1,
            self.config.chains,
            self.config.draws,
            components,
        ])?;
        for chain in &self.chains {
            if chain.len() != self.config.draws {
                return Err(invalid_config("invalid posterior draw count"));
            }
            for d in chain {
                if d.population_coefficients.len() != components
                    || d.coefficients.len() != components
                    || d.states.len() != components
                {
                    return Err(invalid_config("invalid component count"));
                }
                for c in 0..components {
                    if d.population_coefficients[c].len() != self.features + 1
                        || d.population_coefficients[c].iter().any(|x| !x.is_finite())
                        || d.coefficients[c].len() != self.groups
                        || d.states[c].len() != self.groups
                    {
                        return Err(invalid_config("invalid population/group shape or values"));
                    }
                    for g in 0..self.groups {
                        if d.coefficients[c][g].len() != self.features + 1
                            || d.states[c][g].len() != self.time_count
                            || d.coefficients[c][g]
                                .iter()
                                .chain(&d.states[c][g])
                                .any(|x| !x.is_finite())
                        {
                            return Err(invalid_config(
                                "invalid coefficients/state shape or values",
                            ));
                        }
                        if self.config.group_sd == 0.0
                            && d.coefficients[c][g] != d.population_coefficients[c]
                        {
                            return Err(invalid_config("zero group_sd requires group coefficients to equal population coefficients"));
                        }
                        if self.config.process_sd == 0.0 {
                            if self.config.shared_process_sd == 0.0
                                && d.states[c][g].iter().any(|v| *v != 0.0)
                            {
                                return Err(invalid_config(
                                    "zero process scales require identically zero states",
                                ));
                            }
                            if d.states[c][g] != d.states[c][0] {
                                return Err(invalid_config("zero group process_sd requires identical shared state paths across groups"));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
    pub fn parameter_names(&self) -> Vec<String> {
        let components = if self.config.family == Family::HurdleLogNormal {
            2
        } else {
            1
        };
        let mut names = Vec::new();
        for c in 0..components {
            for j in 0..=self.features {
                names.push(format!("population_beta[{c},{j}]"));
            }
            for g in 0..self.groups {
                for j in 0..=self.features {
                    names.push(format!("beta[{c},{g},{j}]"));
                }
                names.push(format!("terminal_state[{c},{g}]"));
            }
        }
        names
    }
    pub fn parameter_samples(&self) -> Vec<Vec<Vec<f64>>> {
        self.chains
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|d| {
                        let mut values = Vec::new();
                        for c in 0..d.coefficients.len() {
                            values.extend_from_slice(&d.population_coefficients[c]);
                            for g in 0..self.groups {
                                values.extend_from_slice(&d.coefficients[c][g]);
                                values.push(d.states[c][g][self.time_count - 1]);
                            }
                        }
                        values
                    })
                    .collect()
            })
            .collect()
    }
    pub fn diagnostics(&self) -> crate::diagnostics::DiagnosticsReport {
        crate::forecast_diagnostics::parameter_diagnostics(
            &self.parameter_samples(),
            &self.parameter_names(),
        )
    }
    /// Each component's steps in words, `severity` and `occurrence` told apart
    /// where they differ.
    fn describe_steps(&self, describe: impl Fn(Steps) -> String, separator: &str) -> String {
        let steps = self.steps.as_deref().unwrap_or(&[]);
        let words: Vec<String> = steps.iter().map(|&steps| describe(steps)).collect();
        match words.as_slice() {
            [] => describe(Steps::PriorNoApproximation),
            [severity, occurrence] if severity != occurrence => {
                format!("severity {severity}{separator}occurrence {occurrence}")
            }
            [same, ..] => same.clone(),
        }
    }
    /// The sampler that ran, as `sampler_stats` and warnings name it.
    pub fn sampler_name(&self) -> String {
        self.describe_steps(|steps| steps.name().into(), ", ")
    }
    /// The sampler that ran, for the line under the summary table.
    pub fn sampler_description(&self) -> String {
        let describe = |steps: Steps| {
            // A saved posterior without a record has one reason, not its steps'.
            let reason = match self.steps {
                Some(_) => steps.fallback(),
                None => self.fallback_reason(),
            };
            match reason {
                Some(reason) => format!("{} ({reason})", steps.description()),
                None => steps.description().into(),
            }
        };
        self.describe_steps(describe, "; ")
    }
    /// Why chains took their steps from the prior, which mixes slowly unless
    /// counts are small and series short; `None` if none did.
    pub fn fallback_reason(&self) -> Option<&'static str> {
        match &self.steps {
            Some(steps) => steps.iter().find_map(|steps| steps.fallback()),
            None => Some("saved by an earlier version"),
        }
    }
    /// Every failed or unavailable check of this fit (see
    /// [`crate::diagnostics::fit_warnings`]). With both process scales zero
    /// the states are identically zero, so the terminal states are declared
    /// constant; `coefficient_sd` is positive, so coefficients always vary.
    pub fn warnings(&self) -> Vec<crate::diagnostics::FitWarning> {
        let constant: Vec<String> =
            if self.config.process_sd == 0.0 && self.config.shared_process_sd == 0.0 {
                self.parameter_names()
                    .into_iter()
                    .filter(|name| name.starts_with("terminal_state["))
                    .collect()
            } else {
                Vec::new()
            };
        crate::diagnostics::fit_warnings(
            &self.diagnostics(),
            crate::diagnostics::SamplerTelemetry::NonHamiltonian {
                sampler: &self.sampler_name(),
                constant: &constant,
            },
        )
    }
    /// Posterior predictive paths for the next `steps` steps. A count fit made
    /// with exposure needs the future exposure. One made without it has a rate
    /// per step, which exposure scales and which is used as is when omitted.
    pub fn forecast(
        &self,
        steps: usize,
        exog: Option<&Design>,
        exposure: Option<&Panel>,
        forecast_seed: u64,
    ) -> Result<DynamicGlmForecast, Error> {
        let seed = keyed_forecast_seed(forecast_seed, &self.chains);
        self.forecast_in_domain(steps, exog, exposure, seed, FORECAST_SEED_DOMAIN)
    }

    fn forecast_in_domain(
        &self,
        steps: usize,
        exog: Option<&Design>,
        exposure: Option<&Panel>,
        seed: u64,
        domain: u64,
    ) -> Result<DynamicGlmForecast, Error> {
        self.validate()?;
        if steps == 0 {
            return Err(invalid_config("steps must be positive"));
        }
        validate_design(
            exog,
            exposure,
            self.groups,
            steps,
            self.features,
            &self.config,
        )?;
        if exposure.is_none() && takes_exposure(self.config.family) {
            match self.fitted_with_exposure {
                Some(false) => {}
                Some(true) => return Err(invalid_config(
                    "this model was fitted with exposure, so its rate is per unit of exposure: pass exposure of shape [group,time] for the forecast steps",
                )),
                None => return Err(invalid_config(
                    "this fit does not record whether it was fitted with exposure (version 1 artifacts do not): pass exposure of shape [group,time] for the forecast steps, or all ones if it had none",
                )),
            }
        }
        allocation(&[self.chains.len(), self.config.draws, self.groups, steps, 4])?;
        // Each chain has its own stream, so the result does not depend on how
        // rayon schedules chains; errors are reported in chain order for the
        // same reason.
        let chains = run_chains(self.chains.len(), seed, domain, |chain, _, rng| {
            self.forecast_chain(&self.chains[chain], steps, exog, exposure, rng)
        })?;
        let hurdle = self.config.family == Family::HurdleLogNormal;
        let mut out = DynamicGlmForecast {
            mean_paths: Vec::new(),
            observation_paths: Vec::new(),
            occurrence_paths: Vec::new(),
            positive_mean_paths: Vec::new(),
        };
        for (means, observations, occurrences, positives) in chains {
            out.mean_paths.push(means);
            out.observation_paths.push(observations);
            if hurdle {
                out.occurrence_paths.push(occurrences);
                out.positive_mean_paths.push(positives);
            }
        }
        Ok(out)
    }

    fn forecast_chain(
        &self,
        draws: &[DynamicGlmDraw],
        steps: usize,
        exog: Option<&Design>,
        exposure: Option<&Panel>,
        rng: &mut ChaCha8Rng,
    ) -> Result<ChainPaths, Error> {
        let hurdle = self.config.family == Family::HurdleLogNormal;
        let mut means = Vec::new();
        let mut observations = Vec::new();
        let mut occurrences = Vec::new();
        let mut positives = Vec::new();
        for draw in draws {
            let mut levels: Vec<Vec<f64>> = draw
                .states
                .iter()
                .map(|groups| groups.iter().map(|s| s[self.time_count - 1]).collect())
                .collect();
            let mut mean = vec![vec![0.; steps]; self.groups];
            let mut observation = mean.clone();
            let mut occurrence = mean.clone();
            let mut positive = mean.clone();
            for t in 0..steps {
                for component in &mut levels {
                    let shared = self.config.shared_process_sd * standard_normal(rng);
                    for level in component {
                        *level += shared + self.config.process_sd * standard_normal(rng);
                    }
                }
                for g in 0..self.groups {
                    let eta = predictor(
                        &draw.coefficients[0][g],
                        exog.map(|x| &x[g][t]),
                        levels[0][g],
                    );
                    let e = exposure.map_or(1., |e| e[g][t]);
                    match self.config.family {
                        Family::Gaussian => {
                            mean[g][t] = eta;
                            observation[g][t] =
                                eta + self.config.observation_sd * standard_normal(rng);
                        }
                        Family::Poisson | Family::NegativeBinomial => {
                            let log_mu = eta + e.ln();
                            let mu = if e == 0. { 0. } else { log_mu.exp() };
                            if e > 0. && mu == 0. {
                                return Err(numerical(
                                    "positive count mean underflowed; no draws clipped or removed",
                                ));
                            }
                            mean[g][t] = mu;
                            observation[g][t] = if mu == 0. || self.config.family == Family::Poisson
                            {
                                poisson(mu, rng)?
                            } else {
                                crate::observation::sample(
                                    ObsFamily::NegativeBinomialLog,
                                    log_mu,
                                    Some(self.config.dispersion),
                                    rng,
                                )
                                .map_err(|e| {
                                    numerical(format!("{e}; no draws clipped or removed"))
                                })?
                            };
                        }
                        Family::HurdleLogNormal => {
                            let p = sigmoid(predictor(
                                &draw.coefficients[1][g],
                                exog.map(|x| &x[g][t]),
                                levels[1][g],
                            ));
                            let positive_mean =
                                (eta + 0.5 * self.config.observation_sd.powi(2)).exp();
                            occurrence[g][t] = p;
                            positive[g][t] = positive_mean;
                            mean[g][t] = p * positive_mean;
                            observation[g][t] = if rng.gen::<f64>() < p {
                                let amount =
                                    (eta + self.config.observation_sd * standard_normal(rng)).exp();
                                if amount == 0. {
                                    return Err(numerical("positive severity underflowed; no draws clipped or removed"));
                                }
                                amount
                            } else {
                                0.
                            };
                            if !positive_mean.is_finite() || positive_mean == 0. {
                                return Err(numerical("positive predictive mean overflowed; no draws clipped or removed"));
                            }
                        }
                    }
                    if !mean[g][t].is_finite() || !observation[g][t].is_finite() {
                        return Err(numerical(
                            "predictive value overflowed; no draws clipped or removed",
                        ));
                    }
                }
            }
            means.push(mean);
            observations.push(observation);
            if hurdle {
                occurrences.push(occurrence);
                positives.push(positive);
            }
        }
        Ok((means, observations, occurrences, positives))
    }
}

/// One chain's mean, observation, occurrence and positive-mean paths.
type ChainPaths = (Vec<Panel>, Vec<Panel>, Vec<Panel>, Vec<Panel>);

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    version: u32,
    posterior: DynamicGlmPosterior,
    observations: Vec<Vec<Option<f64>>>,
}
fn takes_exposure(family: Family) -> bool {
    matches!(family, Family::Poisson | Family::NegativeBinomial)
}
fn supported_observation(value: f64, family: Family) -> bool {
    value.is_finite()
        && (family == Family::Gaussian || value >= 0.0)
        && (!matches!(family, Family::Poisson | Family::NegativeBinomial)
            || (value.fract() == 0.0 && value <= 9_007_199_254_740_991.0))
}
fn validate_saved_observations(y: &Panel, p: &DynamicGlmPosterior) -> Result<(), Error> {
    if y.len() != p.groups
        || y.iter()
            .any(|g| g.len() != p.time_count || g.iter().any(|x| x.is_infinite()))
        || y.iter().flatten().filter(|x| x.is_finite()).count() != p.observed_count
        || y.iter()
            .flatten()
            .any(|&x| !x.is_nan() && !supported_observation(x, p.config.family))
    {
        return Err(invalid_config(
            "saved observations do not match fitted metadata",
        ));
    }
    Ok(())
}

fn validate_design(
    exog: Option<&Design>,
    exposure: Option<&Panel>,
    groups: usize,
    times: usize,
    features: usize,
    config: &DynamicGlmConfig,
) -> Result<(), Error> {
    if features > 0 && exog.is_none() {
        return Err(invalid_config(
            "future exog required for every fitted feature",
        ));
    }
    if exog.is_some_and(|x| {
        x.len() != groups
            || x.iter().any(|g| {
                g.len() != times
                    || g.iter()
                        .any(|r| r.len() != features || r.iter().any(|x| !x.is_finite()))
            })
    }) {
        return Err(invalid_config(
            "exog must have shape [group,time,feature] with finite values",
        ));
    }
    if let Some(x) = exog.filter(|_| features > 0) {
        let too_large = |x: &f64| x.abs() > MAX_MAGNITUDE;
        for (g, rows) in x.iter().enumerate() {
            for (t, row) in rows.iter().enumerate() {
                if let Some(j) = row.iter().position(too_large) {
                    return Err(invalid_config(format!(
                        "exog is {:e} at group {g}, time {t}, feature {j}, beyond the limit of {MAX_MAGNITUDE:e}; scale predictors to a standard deviation near 1",
                        row[j]
                    )));
                }
            }
        }
        for (name, sd) in [
            ("coefficient_sd", config.coefficient_sd),
            ("group_sd", config.group_sd),
        ] {
            if too_large(&sd) {
                return Err(invalid_config(format!(
                    "{name} is {sd:e}, beyond the limit of {MAX_MAGNITUDE:e} for a model with predictors"
                )));
            }
        }
    }
    if let Some(e) = exposure {
        if !takes_exposure(config.family) {
            return Err(invalid_config(
                "exposure is supported only for count families",
            ));
        }
        if e.len() != groups
            || e.iter()
                .any(|g| g.len() != times || g.iter().any(|x| !x.is_finite() || *x < 0.))
        {
            return Err(invalid_config(
                "exposure must have shape [group,time] with finite nonnegative values",
            ));
        }
    }
    Ok(())
}
/// One Poisson count over the shared sampler's exact range, `[0, 2^53 - 1]`,
/// the same range the likelihood and the runoff model support. A rate or
/// draw outside it is an error, never a clipped count.
fn poisson<R: Rng + ?Sized>(rate: f64, rng: &mut R) -> Result<f64, Error> {
    crate::count_sampling::poisson(rate, rng)
        .map_err(|e| numerical(format!("{e}; no draws clipped or removed")))
}
fn allocation(factors: &[usize]) -> Result<(), Error> {
    checked_value_count("dynamic GLM", factors, MAX_MATERIALIZED_VALUES)
        .map(|_| ())
        .map_err(|error| invalid_config(error.to_string()))
}

#[cfg(test)]
mod incremental_likelihood_tests {
    use super::*;
    use crate::seeding::chain_seed;
    use rand::SeedableRng;

    /// The full-panel log likelihood through the nested draw, which is how the
    /// sampler evaluated every slice proposal before it went group by group.
    fn full_log_likelihood(panel: &PanelLikelihood, z: &[f64]) -> f64 {
        let draw = panel.layout.decode(z, panel.config);
        let mut lp = 0.;
        for (g, row) in panel.y.iter().enumerate() {
            for (t, &value) in row.iter().enumerate() {
                if value.is_nan() {
                    continue;
                }
                let x = panel.exog.map(|x| &x[g][t]);
                let exposure = panel.exposure.map_or(1., |e| e[g][t]);
                for c in 0..panel.layout.components {
                    let eta = predictor(&draw.coefficients[c][g], x, draw.states[c][g][t]);
                    lp += log_likelihood(value, c, eta, exposure, panel.config);
                }
            }
        }
        lp
    }

    /// Run every block update on `panel` and compare the caches with a fresh
    /// evaluation after each one.
    fn assert_block_updates_keep_the_cache_fresh(panel: &PanelLikelihood, seed: u64) {
        let layout = panel.layout;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut z: Vec<f64> = (0..layout.size())
            .map(|_| standard_normal(&mut rng))
            .collect();
        let fresh = |z: &[f64]| -> Vec<PanelCache> {
            let components = 0..layout.components;
            components.map(|c| PanelCache::new(panel, c, z)).collect()
        };
        let mut caches = fresh(&z);
        let blocks = layout.blocks();
        let mut covered: Vec<usize> = blocks.iter().flat_map(|b| b.range.clone()).collect();
        covered.sort_unstable();
        assert_eq!(covered, (0..layout.size()).collect::<Vec<_>>());
        for _ in 0..10 {
            for block in &blocks {
                let cache = &mut caches[block.component];
                cache.update(panel, &mut z, block, &mut rng).unwrap();
                // A block that moved a group or a component it does not
                // declare would leave the cached terms stale.
                for (cache, fresh) in caches.iter().zip(fresh(&z)) {
                    assert_eq!(cache.eta, fresh.eta);
                    assert_eq!(cache.group_lp, fresh.group_lp);
                }
                let full = full_log_likelihood(panel, &z);
                let cached = (caches.iter().flat_map(|c| &c.group_lp)).sum::<f64>();
                assert!(full.is_finite());
                assert!(
                    (cached - full).abs() <= 1e-12 * full.abs(),
                    "{cached} vs {full}"
                );
            }
        }
    }

    #[test]
    fn block_updates_keep_the_cache_equal_to_a_fresh_full_panel_evaluation() {
        let exog: Design = (0..3)
            .map(|g| {
                (0..6)
                    .map(|t| vec![(g * 6 + t) as f64 * 0.1 - 0.8])
                    .collect()
            })
            .collect();
        let layout = Layout::checked(3, 6, 2, 1).unwrap();
        // Counts with missing cells, and exposures that vary by cell,
        // including zero exposure at an observed zero and at a missing count.
        let counts = vec![
            vec![0., 1., f64::NAN, 2., 3., 0.],
            vec![1., 0., 0., 4., f64::NAN, 0.],
            vec![0., 0., 2., 1., 1., 7.],
        ];
        let exposure = vec![
            vec![0.5, 2., 0., 0.8, 3.7, 0.],
            vec![1.25, 0., 0.1, 8., 0., 1.],
            vec![0., 4., 2.5, 0.3, 1., 12.],
        ];
        for family in [Family::Poisson, Family::NegativeBinomial] {
            let config = DynamicGlmConfig {
                family,
                group_sd: 0.4,
                process_sd: 0.2,
                shared_process_sd: 0.3,
                ..Default::default()
            };
            assert!(validate_design(Some(&exog), Some(&exposure), 3, 6, 1, &config).is_ok());
            let panel = PanelLikelihood {
                y: &counts,
                exog: Some(&exog),
                exposure: Some(&exposure),
                config: &config,
                layout: &layout,
            };
            assert_block_updates_keep_the_cache_fresh(&panel, 5);
        }

        // Hurdle updates move the occurrence component too; exposure does
        // not apply to it.
        let config = DynamicGlmConfig {
            family: Family::HurdleLogNormal,
            group_sd: 0.4,
            process_sd: 0.2,
            shared_process_sd: 0.3,
            ..Default::default()
        };
        let amounts = vec![
            vec![0., 1.5, f64::NAN, 2.5, 3., 0.],
            vec![1., 0., 0., 4., f64::NAN, 0.5],
            vec![0., 0., 2., 1., 1., 7.],
        ];
        let layout = Layout::checked(3, 6, 2, 2).unwrap();
        let panel = PanelLikelihood {
            y: &amounts,
            exog: Some(&exog),
            exposure: None,
            config: &config,
            layout: &layout,
        };
        assert_block_updates_keep_the_cache_fresh(&panel, 3);
    }

    /// A fit with its chains replaced by ones whose steps come from the prior.
    fn fit_from_prior(panel: &PanelLikelihood) -> DynamicGlmPosterior {
        fit_with_prior_steps(panel, |_| true)
    }

    /// The same with steps from the prior in the components `from_prior` says.
    fn fit_with_prior_steps(
        panel: &PanelLikelihood,
        from_prior: impl Fn(usize) -> bool,
    ) -> DynamicGlmPosterior {
        let config = panel.config;
        let mut fit = fit_dynamic_glm(panel.y, panel.exog, panel.exposure, config).unwrap();
        let seed = panel_seed(config.seed, panel.y);
        let approximations: Vec<_> = (0..panel.layout.components)
            .map(|c| match from_prior(c) {
                true => Err(Steps::PriorNoApproximation),
                false => Approximation::new(panel, c),
            })
            .collect();
        let results = run_chains(config.chains, seed, FIT_SEED_DOMAIN, |_, _, rng| {
            sample_chain(panel, &approximations, rng)
        });
        fit.steps = Some(approximations.iter().map(steps).collect());
        (fit.chains, fit.likelihood_evaluations) = results.unwrap().into_iter().unzip();
        fit
    }

    /// Same target, different random numbers: every posterior mean agrees
    /// within four Monte Carlo standard errors of the difference, and every
    /// standard deviation to a tolerance of the same order.
    fn assert_same_posterior(a: &DynamicGlmPosterior, b: &DynamicGlmPosterior) {
        let (a, b) = (a.diagnostics(), b.diagnostics());
        for (a, b) in a.params.iter().zip(&b.params) {
            assert_eq!(a.name, b.name);
            let error = (a.std.powi(2) / a.ess_bulk + b.std.powi(2) / b.ess_bulk).sqrt();
            assert!(
                (a.mean - b.mean).abs() < 4.0 * error,
                "{}: {} vs {} (se {error})",
                a.name,
                a.mean,
                b.mean
            );
            let tolerance = 5.0 * (1.0 / a.ess_bulk + 1.0 / b.ess_bulk).sqrt();
            assert!(
                (a.std / b.std).ln().abs() < tolerance,
                "{}: sd {} vs {}",
                a.name,
                a.std,
                b.std
            );
        }
    }

    #[test]
    fn zero_scale_blocks_are_skipped_without_changing_the_posterior() {
        let y: Panel = (0..2)
            .map(|g| {
                (0..10)
                    .map(|t| g as f64 * 0.5 + (t as f64 * 0.4).sin())
                    .collect()
            })
            .collect();
        // The default shared walk has scale zero, so its block is skipped.
        let skipped = DynamicGlmConfig {
            family: Family::Gaussian,
            observation_sd: 0.5,
            chains: 2,
            draws: 800,
            warmup: 200,
            seed: 31,
            ..Default::default()
        };
        assert_eq!(skipped.shared_process_sd, 0.0);
        // A scale this small moves nothing representable, but is updated.
        let updated = DynamicGlmConfig {
            shared_process_sd: 1e-300,
            ..skipped.clone()
        };
        let layout = Layout::checked(2, 10, 1, 1).unwrap();
        let [skipped, updated] = [&skipped, &updated].map(|config| {
            fit_from_prior(&PanelLikelihood {
                y: &y,
                exog: None,
                exposure: None,
                config,
                layout: &layout,
            })
        });
        for (fewer, more) in skipped
            .likelihood_evaluations
            .iter()
            .zip(&updated.likelihood_evaluations)
        {
            assert!(fewer < more, "{fewer} vs {more}");
        }
        assert_same_posterior(&skipped, &updated);
    }

    /// The two samplers share no code past the likelihood's definition. Small
    /// counts keep the one from the prior usable as a reference.
    #[test]
    fn both_samplers_have_the_same_posterior() {
        let exog: Design = (0..3)
            .map(|g| {
                (0..4)
                    .map(|t| vec![(g * 4 + t) as f64 * 0.2 - 1.0])
                    .collect()
            })
            .collect();
        let y = vec![
            vec![0., 1., f64::NAN, 2.],
            vec![1., 0., 0., f64::NAN],
            vec![0., 0., 2., 1.],
        ];
        let exposure = vec![vec![0.5, 2., 0., 0.8], vec![1.2, 0., 0.1, 3.], vec![1.; 4]];
        for (family, components) in [
            (Family::Poisson, 1),
            (Family::NegativeBinomial, 1),
            (Family::Gaussian, 1),
            (Family::HurdleLogNormal, 2),
        ] {
            let config = DynamicGlmConfig {
                family,
                process_sd: 0.3,
                shared_process_sd: 0.4,
                draws: 10_000,
                ..Default::default()
            };
            let exposure =
                matches!(family, Family::Poisson | Family::NegativeBinomial).then_some(&exposure);
            let panel = PanelLikelihood {
                y: &y,
                exog: Some(&exog),
                exposure,
                config: &config,
                layout: &Layout::checked(3, 4, 2, components).unwrap(),
            };
            let reference = fit_from_prior(&panel);
            let fit = fit_dynamic_glm(&y, Some(&exog), exposure, &config).unwrap();
            let expected = match family {
                Family::Gaussian => vec![Steps::Exact],
                Family::HurdleLogNormal => vec![Steps::Exact, Steps::Approximation],
                _ => vec![Steps::Approximation],
            };
            assert_eq!(fit.steps, Some(expected));
            // Two runs of one sampler from one seed are equal. A fit that took
            // its steps from the prior in one component would equal the one
            // told to. That one has the same posterior too, whichever steps the
            // other component takes.
            for c in 0..components {
                let told = fit_with_prior_steps(&panel, |component| component == c);
                assert!(fit.chains[0] != told.chains[0], "{family:?} {c}");
                assert_same_posterior(&told, &reference);
            }
            assert_same_posterior(&fit, &reference);
        }
    }

    /// The occurrence predictor is too far out for an approximation, which
    /// must not cost the severity its independent draws.
    #[test]
    fn a_hurdle_component_without_an_approximation_leaves_the_other_its_own() {
        let y = vec![vec![2.0, 3.5, 1.0, f64::NAN, 40.0]; 2];
        let config = DynamicGlmConfig {
            family: Family::HurdleLogNormal,
            occurrence_initial_mean: 2e9,
            ..Default::default()
        };
        let fit = fit_dynamic_glm(&y, None, None, &config).unwrap();
        let steps = vec![Steps::Exact, Steps::PriorNoApproximation];
        assert_eq!(fit.steps, Some(steps));
        assert_eq!(
            fit.sampler_name(),
            "severity independent_gaussian, occurrence block_elliptical_slice"
        );
        assert_eq!(fit.fallback_reason(), Some("no usable approximation"));
        // The severity alone is a Gaussian model of the log amounts.
        let logs: Panel = (y.iter())
            .map(|row| row.iter().map(|y| y.ln()).collect())
            .collect();
        let config = DynamicGlmConfig {
            family: Family::Gaussian,
            seed: 7,
            ..config
        };
        let gaussian = fit_dynamic_glm(&logs, None, None, &config).unwrap();
        let severity = DynamicGlmPosterior {
            chains: (fit.chains.iter())
                .map(|chain| {
                    let first = |draw: &DynamicGlmDraw| DynamicGlmDraw {
                        population_coefficients: draw.population_coefficients[..1].to_vec(),
                        coefficients: draw.coefficients[..1].to_vec(),
                        states: draw.states[..1].to_vec(),
                    };
                    chain.iter().map(first).collect()
                })
                .collect(),
            ..gaussian.clone()
        };
        assert_same_posterior(&severity, &gaussian);
        // A mean too large for one component does not cost the other its
        // approximation either.
        for (initial_mean, occurrence_initial_mean) in [(0.0, 1e60), (1e60, 0.0)] {
            let config = DynamicGlmConfig {
                family: Family::HurdleLogNormal,
                initial_mean,
                occurrence_initial_mean,
                ..config.clone()
            };
            let layout = Layout::checked(2, 5, 1, 2).unwrap();
            let panel = PanelLikelihood {
                y: &y,
                exog: None,
                exposure: None,
                config: &config,
                layout: &layout,
            };
            for (component, mean) in [initial_mean, occurrence_initial_mean].iter().enumerate() {
                assert_eq!(Approximation::new(&panel, component).is_ok(), *mean == 0.0);
            }
        }
        // Every period has an amount, so the occurrence is all but certain
        // and its coefficients keep their prior.
        let occurrence: Vec<f64> = (fit.chains.iter().flatten())
            .map(|d| d.population_coefficients[1][0] - 2e9)
            .collect();
        let n = occurrence.len() as f64;
        let mean = occurrence.iter().sum::<f64>() / n;
        let variance = occurrence.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        assert!(mean.abs() < 0.1, "{mean}");
        assert!((variance - 1.0).abs() < 0.12, "{variance}");
    }

    /// A start a tenth of a prior standard deviation out can already overflow
    /// a rate when a predictor is large.
    #[test]
    fn steps_from_the_prior_start_where_the_likelihood_is_finite() {
        let y = vec![vec![110_000.0, 100_000.0, 100_000.0, 1_000_000.0, 0.0]];
        let exog = vec![[0.0, 0.0, 0.0, 20.0, 10_000.0]
            .iter()
            .map(|&x| vec![x])
            .collect()];
        let config = DynamicGlmConfig {
            group_sd: 0.0,
            process_sd: 0.0,
            ..Default::default()
        };
        let panel = PanelLikelihood {
            y: &y,
            exog: Some(&exog),
            exposure: None,
            config: &config,
            layout: &Layout::checked(1, 5, 2, 1).unwrap(),
        };
        let mut moved = 0;
        for seed in 0..20 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let (mut chain, evaluations) = PriorChain::new(&panel, 0, &mut rng).unwrap();
            assert!(chain.cache.group_lp[0].is_finite());
            let first = 0.1 * standard_normal(&mut ChaCha8Rng::seed_from_u64(seed));
            let halvings = (first / chain.z[0]).log2() as usize;
            // The start, and if it moved the prior mean and every halving.
            let expected = 1 + halvings + usize::from(halvings > 0);
            assert_eq!(evaluations, expected, "{seed}");
            moved += usize::from(halvings > 0);
            chain.sweep(&mut rng).unwrap();
        }
        assert!((1..20).contains(&moved), "{moved}");
    }

    /// Every evaluation is counted, those before the first sweep too.
    #[test]
    fn halving_the_start_is_counted() {
        let config = DynamicGlmConfig {
            group_sd: 0.0,
            process_sd: 0.0,
            chains: 10,
            draws: 1,
            warmup: 0,
            ..Default::default()
        };
        // The rate overflows unless the slope is negative or below 1e-37, more
        // than a hundred halvings from the start of about half the chains.
        let fit = fit_from_prior(&PanelLikelihood {
            y: &vec![vec![0.0]],
            exog: Some(&vec![vec![vec![1e40]]]),
            exposure: None,
            config: &config,
            layout: &Layout::checked(1, 1, 2, 1).unwrap(),
        });
        let counts = &fit.likelihood_evaluations;
        let halved = counts.iter().filter(|n| **n > 100).count();
        assert!((1..10).contains(&halved), "{counts:?}");
    }

    /// An overflowed product hides the sign of the sum it is in, so a rate
    /// could be zero or infinite for the wrong draws.
    #[test]
    fn predictors_and_scales_whose_products_could_overflow_are_refused() {
        let fits = |x: f64, config: &DynamicGlmConfig| {
            let exog = vec![vec![vec![1.0, 1.0], vec![0.5, x]]];
            let y = vec![vec![0.0, 0.0]];
            let results = [
                fit_dynamic_glm(&y, Some(&exog), None, config).map(|_| ()),
                prior_predictive(config, 1, 2, Some(&exog), None).map(|_| ()),
            ];
            let [fit, prior] = results.map(|result| result.err().map(|e| e.to_string()));
            (fit, prior)
        };
        for family in [
            Family::Gaussian,
            Family::Poisson,
            Family::NegativeBinomial,
            Family::HurdleLogNormal,
        ] {
            let config = DynamicGlmConfig {
                family,
                draws: 20,
                warmup: 20,
                ..Default::default()
            };
            // At the limit the fit runs. A Gaussian one is then stopped by its
            // log likelihood, which is near -1e100 for most slopes.
            let error = fits(MAX_MAGNITUDE, &config).0;
            match family {
                Family::Gaussian => assert!(error.unwrap().contains("log likelihood is")),
                _ => assert_eq!(error, None),
            }
            for x in [1.1e50, -6e307, f64::MAX] {
                let (fit, prior) = fits(x, &config);
                let expected = format!("exog is {x:e} at group 0, time 1, feature 1");
                let fit = fit.unwrap();
                assert!(fit.contains(&expected) && fit.contains("scale"), "{fit}");
                assert_eq!(prior, Some(fit));
            }
            let exog = vec![vec![vec![1.0, 1.0]; 2]];
            let y = vec![vec![1.0, 2.0]];
            let fit = fit_dynamic_glm(&y, Some(&exog), None, &config).unwrap();
            let future = vec![vec![vec![1.0, -1e200]]];
            let error = fit.forecast(1, Some(&future), None, 1).unwrap_err();
            let expected = "exog is -1e200 at group 0, time 0, feature 1";
            assert!(error.to_string().contains(expected), "{error}");
            for config in [
                DynamicGlmConfig {
                    coefficient_sd: 1e300,
                    ..config.clone()
                },
                DynamicGlmConfig {
                    group_sd: 1e300,
                    ..config.clone()
                },
            ] {
                let error = fits(1.0, &config).0.unwrap();
                assert!(error.contains("_sd is 1e300"), "{error}");
            }
        }
    }

    /// With products that cannot overflow, a predictor of minus infinity is a
    /// level that did, and its rate is zero.
    #[test]
    fn a_level_below_every_double_has_a_rate_of_zero() {
        for family in [Family::Poisson, Family::NegativeBinomial] {
            let config = DynamicGlmConfig {
                family,
                initial_mean: f64::MIN,
                group_sd: 0.0,
                process_sd: 1e300,
                draws: 200,
                ..Default::default()
            };
            let fit = fit_dynamic_glm(&vec![vec![0.0]], None, None, &config).unwrap();
            // The zero says nothing, so the walk goes up or down alike.
            let draws = fit.chains.iter().flatten();
            let up = draws.filter(|d| d.states[0][0][0] > 0.0).count();
            assert!((200..600).contains(&up), "{up}");
        }
    }

    /// Counts have no `observation_sd`, so it cannot cost them their
    /// approximation.
    #[test]
    fn the_noise_scale_of_another_family_changes_nothing() {
        let y = vec![vec![1000.0, 990.0, 1020.0]; 2];
        for family in [Family::Poisson, Family::NegativeBinomial] {
            let [ordinary, huge, tiny] = [1.0, 1e60, 1e-60].map(|observation_sd| {
                let config = DynamicGlmConfig {
                    family,
                    observation_sd,
                    draws: 20,
                    warmup: 20,
                    ..Default::default()
                };
                fit_dynamic_glm(&y, None, None, &config).unwrap()
            });
            assert_eq!(ordinary.steps, Some(vec![Steps::Approximation]));
            for other in [huge, tiny] {
                assert_eq!(other.steps, ordinary.steps);
                assert!(other.chains == ordinary.chains);
            }
        }
    }

    /// The first period's exposure makes its rate about 1e300 times too small
    /// for its count, so the log likelihood is about -700 times the count
    /// everywhere the posterior has mass. The posterior's standard deviation is
    /// one over the square root of the count.
    #[test]
    fn a_log_likelihood_too_large_to_resolve_a_slice_is_an_error() {
        let fit = |count: f64| {
            let config = DynamicGlmConfig {
                coefficient_sd: 1e4,
                group_sd: 0.0,
                process_sd: 0.0,
                ..Default::default()
            };
            let y = vec![vec![count, 0.0]];
            let exposure = vec![vec![1e-300, count]];
            fit_dynamic_glm(&y, None, Some(&exposure), &config)
        };
        let good = fit(1e11).unwrap();
        assert_eq!(good.steps, Some(vec![Steps::PriorNoApproximation]));
        let sd = good.diagnostics().params[0].std * 1e11f64.sqrt();
        assert!((sd - 1.0).abs() < 0.06, "{sd}");
        let error = fit(1e15).unwrap_err().to_string();
        assert!(error.contains("log likelihood is -7."), "{error}");
    }

    #[test]
    fn a_posterior_without_an_approximation_is_sampled_from_the_prior() {
        let config = DynamicGlmConfig {
            group_sd: 1e-15,
            draws: 50,
            warmup: 50,
            ..Default::default()
        };
        let y = vec![vec![2.0, 3.0, 1.0]; 2];
        let layout = Layout::checked(2, 3, 1, 1).unwrap();
        let panel = PanelLikelihood {
            y: &y,
            exog: None,
            exposure: None,
            config: &config,
            layout: &layout,
        };
        let fit = fit_dynamic_glm(&y, None, None, &config).unwrap();
        assert_eq!(fit.steps, Some(vec![Steps::PriorNoApproximation]));
        let reference = fit_from_prior(&panel);
        assert_eq!(
            fit.chains[3][49].coefficients,
            reference.chains[3][49].coefficients
        );
    }

    #[test]
    fn seed_domains_separate_fit_forecast_and_prior_streams() {
        let seeds = [
            FIT_SEED_DOMAIN,
            FORECAST_SEED_DOMAIN,
            PRIOR_SEED_DOMAIN,
            PRIOR_FORECAST_SEED_DOMAIN,
        ]
        .map(|domain| chain_seed(42, 0, domain));
        for (i, a) in seeds.iter().enumerate() {
            assert_ne!(*a, 42);
            assert!(seeds[i + 1..].iter().all(|b| a != b));
        }
    }

    #[test]
    fn prior_predictive_noise_is_not_a_posterior_forecast_stream() {
        // A posterior forecast with the prior predictive's seed used to draw
        // the same innovations, so the two simulations were not independent.
        let config = DynamicGlmConfig {
            family: Family::Gaussian,
            chains: 2,
            draws: 5,
            seed: 12,
            ..Default::default()
        };
        let prior = prior_predictive(&config, 2, 3, None, None).unwrap();
        let draws = prior_draws(&config, 2, 3, None, None).unwrap();
        let same_seed_forecast = draws.forecast(3, None, None, config.seed).unwrap();
        assert_eq!(prior.mean_paths[0][0][0].len(), 3);
        for (chain, paths) in prior.observation_paths.iter().enumerate() {
            for (draw, groups) in paths.iter().enumerate() {
                for (group, path) in groups.iter().enumerate() {
                    for (step, value) in path.iter().enumerate() {
                        let other = same_seed_forecast.observation_paths[chain][draw][group][step];
                        assert_ne!(*value, other, "{chain} {draw} {group} {step}");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod poisson_density_tests {
    use super::*;

    /// A one-group, one-draw Poisson posterior whose forecast rate is `rate`.
    fn posterior_at_rate(rate: f64) -> DynamicGlmPosterior {
        let config = DynamicGlmConfig {
            family: Family::Poisson,
            process_sd: 0.0,
            chains: 1,
            draws: 1,
            ..Default::default()
        };
        DynamicGlmPosterior {
            config,
            chains: vec![vec![DynamicGlmDraw {
                population_coefficients: vec![vec![rate.ln()]],
                coefficients: vec![vec![vec![rate.ln()]]],
                states: vec![vec![vec![0.0]]],
            }]],
            groups: 1,
            time_count: 1,
            features: 0,
            likelihood_evaluations: vec![0],
            observed_count: 0,
            fitted_with_exposure: Some(false),
            exog_columns: None,
            steps: None,
        }
    }

    #[test]
    fn forecasts_sample_every_rate_the_count_sampler_supports() {
        // Rates in (1e15, 2^53 - 1] used to be refused by a local cap, although
        // the likelihood fits counts there and the shared sampler draws them.
        let forecast = posterior_at_rate(5e15).forecast(2, None, None, 3).unwrap();
        for count in &forecast.observation_paths[0][0][0] {
            assert_eq!(count.fract(), 0.0);
            assert!((count - 5e15).abs() < 1e9, "{count}");
        }
        let error = posterior_at_rate(1e16)
            .forecast(1, None, None, 3)
            .unwrap_err()
            .to_string();
        assert!(error.contains("exact-count range"), "{error}");
        assert!(error.contains("no draws clipped or removed"), "{error}");
    }

    #[test]
    fn poisson_large_count_curvature_is_preserved_with_exposure() {
        let config = DynamicGlmConfig::default();
        for count in [1e14_f64, 1e15, 8e15] {
            let expected_mode = -0.5 * (std::f64::consts::TAU.ln() + count.ln());
            for exposure in [0.5_f64, 1.0, 10.0] {
                for z in [-1.0, 0.0, 1.0] {
                    let eta = count.ln() - exposure.ln() + z / count.sqrt();
                    let actual = log_likelihood(count, 0, eta, exposure, &config);
                    assert!((actual - expected_mode + 0.5 * z * z).abs() < 3e-6);
                }
            }
        }
    }
}

#[cfg(test)]
mod negative_binomial_density_tests {
    use super::*;

    #[test]
    fn large_dispersion_likelihood_preserves_local_curvature() {
        let config = DynamicGlmConfig {
            family: Family::NegativeBinomial,
            dispersion: 1e14,
            ..Default::default()
        };
        let eta = 1e14_f64.ln();
        let center = log_likelihood(1e14, 0, eta, 1.0, &config);
        let upper = log_likelihood(1e14, 0, eta + 1e-7, 1.0, &config);
        let lower = log_likelihood(1e14, 0, eta - 1e-7, 1.0, &config);
        assert!((center + 17.383607774442968).abs() < 2e-8);
        assert!((upper + lower - 2.0 * center + 0.5).abs() < 5e-8);
    }
}
