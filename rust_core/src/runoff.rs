//! Integer-event payment development with prefix censoring and an explicit tail.
//!
//! One shared `p ~ Dirichlet(alpha)` pools cohort lag probabilities. Known ultimate
//! counts give multinomial allocations (Dirichlet-multinomial after integrating p).
//! Unknown ultimates use independent `lambda ~ Gamma(shape, rate)` and independent
//! `count[lag] ~ Poisson(lambda * p[lag])`. Currency is not a count observation.
//! The final category is an unscheduled tail, never a dated calendar payment.

use rand::{distributions::Open01, Rng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Beta, Binomial, Distribution, Gamma};

use crate::count_sampling::MAX_EXACT_COUNT;
use crate::forecast_common::{
    check_iterations, checked_value_count, run_chains, slice_step, MAX_MATERIALIZED_VALUES,
    RUNOFF_FIT_SEED_DOMAIN as FIT_SEED_DOMAIN,
};
use crate::numerics::softplus;
use crate::seeding::data_seed;

/// Why a runoff fit or query failed. The message is the whole explanation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunoffError {
    /// The triangle, prior, sampler settings or request are invalid; nothing
    /// was sampled.
    InvalidInput(String),
    /// A draw left the range the sampler represents exactly; no draw was
    /// clipped or removed.
    NumericalFailure(String),
}

impl std::fmt::Display for RunoffError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(message) | Self::NumericalFailure(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for RunoffError {}

fn invalid(message: impl Into<String>) -> RunoffError {
    RunoffError::InvalidInput(message.into())
}

fn numerical(message: impl Into<String>) -> RunoffError {
    RunoffError::NumericalFailure(message.into())
}

fn validate_allocation(factors: &[usize]) -> Result<(), RunoffError> {
    checked_value_count("runoff", factors, MAX_MATERIALIZED_VALUES)
        .map(|_| ())
        .map_err(|error| invalid(error.to_string()))
}

#[derive(Debug, Clone)]
pub struct RunoffConfig {
    pub alpha: Vec<f64>,
    /// Gamma prior shape for each unknown ultimate's Poisson intensity.
    pub total_shape: f64,
    /// Gamma prior rate, not scale.
    pub total_rate: f64,
    pub draws: usize,
    pub warmup: usize,
    pub chains: usize,
    pub seed: u64,
}

#[derive(Debug, Clone)]
pub struct PaymentTriangle {
    /// Incremental counts. None means unobserved; Some(0) is observed zero.
    pub counts: Vec<Vec<Option<u64>>>,
    /// Integer periods on one common calendar; development zero is origin.
    pub origins: Vec<i64>,
    pub valuation: i64,
    /// None infers an uncertain ultimate under the Gamma-Poisson prior.
    pub known_totals: Vec<Option<u64>>,
}

impl PaymentTriangle {
    /// `seed` keyed to the triangle's shape, counts and known totals.
    fn data_seed(&self, seed: u64) -> u64 {
        let cohorts = std::iter::once(self.counts.len() as f64);
        let values = self.counts.iter().flatten().chain(&self.known_totals);
        data_seed(
            seed,
            cohorts.chain(values.map(|n| n.map_or(f64::NAN, |n| n as f64))),
        )
    }
}

#[derive(Debug, Clone)]
pub struct RunoffDraw {
    pub lag_probabilities: Vec<f64>,
    /// Complete allocations, including the unchanged observed cells.
    pub counts: Vec<Vec<u64>>,
    pub totals: Vec<u64>,
    /// None for known-total cohorts.
    pub intensities: Vec<Option<f64>>,
}

#[derive(Debug, Clone)]
pub struct RunoffPosterior {
    pub triangle: PaymentTriangle,
    pub chains: Vec<Vec<RunoffDraw>>,
    /// Exact independent conjugate draws when every ultimate is known.
    pub exact: bool,
}

impl PaymentTriangle {
    pub fn validate(&self, categories: usize) -> Result<(), RunoffError> {
        if categories < 2 {
            return Err(invalid(
                "alpha needs at least one regular lag and a final tail category",
            ));
        }
        if self.counts.is_empty()
            || self.origins.len() != self.counts.len()
            || self.known_totals.len() != self.counts.len()
        {
            return Err(invalid(
                "counts, origins, and totals must have the same nonzero cohort count",
            ));
        }
        for (i, row) in self.counts.iter().enumerate() {
            if row.len() != categories {
                return Err(invalid(format!(
                    "cohort {i}: count columns must match alpha including tail"
                )));
            }
            let mut sum = 0_u64;
            for (lag, count) in row.iter().enumerate() {
                let date = self.origins[i]
                    .checked_add(lag as i64)
                    .ok_or_else(|| invalid("origin plus development overflows calendar"))?;
                if lag + 1 < categories && count.is_some() != (date <= self.valuation) {
                    return Err(invalid(format!("cohort {i}, lag {lag}: elapsed regular cells must be observed and future cells unobserved")));
                }
                if lag + 1 == categories && count.is_some() && date > self.valuation {
                    return Err(invalid(format!(
                        "cohort {i}: tail cannot close before its first possible period"
                    )));
                }
                if let Some(n) = count {
                    if *n > MAX_EXACT_COUNT {
                        return Err(invalid("counts must not exceed 2**53 - 1"));
                    }
                    sum = sum
                        .checked_add(*n)
                        .ok_or_else(|| invalid("observed count sum overflow"))?;
                }
            }
            if sum > MAX_EXACT_COUNT {
                return Err(invalid("cohort observed total must not exceed 2**53 - 1"));
            }
            if let Some(total) = self.known_totals[i] {
                if total > MAX_EXACT_COUNT || sum > total {
                    return Err(invalid(format!(
                        "cohort {i}: known total must cover observed counts and be <= 2**53 - 1"
                    )));
                }
                if row.iter().all(Option::is_some) && sum != total {
                    return Err(invalid(format!(
                        "cohort {i}: closed row must sum to its known total"
                    )));
                }
            }
        }
        Ok(())
    }
}

fn validate_config(config: &RunoffConfig) -> Result<(), RunoffError> {
    if config.alpha.len() < 2
        || config.alpha.iter().any(|a| !a.is_finite() || *a <= 0.0)
        || !config.alpha.iter().sum::<f64>().is_finite()
    {
        return Err(invalid(
            "alpha must contain at least two finite positive concentrations",
        ));
    }
    if !config.total_shape.is_finite()
        || config.total_shape <= 0.0
        || !config.total_rate.is_finite()
        || config.total_rate <= 0.0
    {
        return Err(invalid(
            "total_shape and total_rate must be finite and positive",
        ));
    }
    if config.draws == 0 || config.chains == 0 || config.draws.checked_add(config.warmup).is_none()
    {
        return Err(invalid(
            "draws and chains must be positive and draws + warmup must not overflow",
        ));
    }
    validate_allocation(&[config.draws, config.chains])?;
    Ok(())
}

fn beta_draw(a: f64, b: f64, rng: &mut ChaCha8Rng) -> Result<f64, RunoffError> {
    let q = Beta::new(a, b)
        .map_err(|e| numerical(e.to_string()))?
        .sample(rng);
    if !q.is_finite() {
        return Err(numerical(
            "nonfinite Beta draw; rescale extreme prior or counts",
        ));
    }
    Ok(q)
}

fn dirichlet(alpha: &[f64], rng: &mut ChaCha8Rng) -> Result<Vec<f64>, RunoffError> {
    let mut remaining = 1.0;
    let mut p = Vec::with_capacity(alpha.len());
    for lag in 0..alpha.len() - 1 {
        let q = beta_draw(alpha[lag], alpha[lag + 1..].iter().sum(), rng)?;
        p.push(remaining * q);
        remaining *= 1.0 - q;
    }
    p.push(remaining);
    Ok(p)
}

fn binomial(n: u64, probability: f64, rng: &mut ChaCha8Rng) -> Result<u64, RunoffError> {
    let probability = probability.clamp(0.0, 1.0);
    let p = probability.min(1.0 - probability);
    // rand_distr 0.4's BINV uses powi(i32), so it incorrectly dispatches sparse
    // n > i32::MAX cases to BTPE, whose rejection envelope can be invalid.
    // Exact geometric waiting times handle these rare-event binomials in O(np).
    if n > i32::MAX as u64 && n as f64 * p < 10.0 && p > 0.0 {
        let mut remaining = n;
        let mut events = 0_u64;
        let log_failure = (-p).ln_1p();
        while remaining > 0 {
            let uniform: f64 = rng.sample(Open01);
            let failures = (uniform.ln() / log_failure).floor();
            if failures >= remaining as f64 {
                break;
            }
            remaining -= failures as u64 + 1;
            events += 1;
        }
        return Ok(if probability <= 0.5 {
            events
        } else {
            n - events
        });
    }
    Ok(Binomial::new(n, probability)
        .map_err(|e| numerical(e.to_string()))?
        .sample(rng))
}

fn poisson(mean: f64, rng: &mut ChaCha8Rng) -> Result<u64, RunoffError> {
    crate::count_sampling::poisson(mean, rng)
        .map(|value| value as u64)
        .map_err(|e| numerical(e.to_string()))
}

/// Independent posterior stick-breaking hazards under known-total prefix censoring.
/// A cohort contributes successes x_l and failures N - sum_{j<=l} x_j only at
/// elapsed lags. The prior hazards are independent Beta(alpha_l, sum_{j>l} alpha_j).
fn known_total_hazard_posterior(
    triangle: &PaymentTriangle,
    alpha: &[f64],
) -> Result<Vec<(f64, f64)>, RunoffError> {
    triangle.validate(alpha.len())?;
    if alpha.iter().any(|a| !a.is_finite() || *a <= 0.0) || !alpha.iter().sum::<f64>().is_finite() {
        return Err(invalid("alpha must be finite and positive"));
    }
    let mut params = (0..alpha.len() - 1)
        .map(|l| (alpha[l], alpha[l + 1..].iter().sum::<f64>()))
        .collect::<Vec<_>>();
    for (cohort, row) in triangle.counts.iter().enumerate() {
        let mut remaining =
            triangle.known_totals[cohort].ok_or_else(|| invalid("all totals must be known"))?;
        for (lag, cell) in row.iter().take(alpha.len() - 1).enumerate() {
            if let Some(n) = cell {
                remaining -= n;
                params[lag].0 += *n as f64;
                params[lag].1 += remaining as f64;
            }
        }
    }
    Ok(params)
}

/// `ln(sum(exp(values)))`, for probabilities too small to add directly.
fn log_sum_exp(values: &[f64]) -> f64 {
    let largest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    largest + values.iter().map(|v| (v - largest).exp()).sum::<f64>().ln()
}

/// `ln((old + change) / old)`, where `new` is `old + change` summed without
/// cancellation. Small changes go through `ln_1p`, which keeps their relative
/// precision when a large exponent multiplies the result.
fn log_ratio(old: f64, new: f64, change: f64) -> f64 {
    if change.abs() < 0.5 * old {
        (change / old).ln_1p()
    } else {
        (new / old).ln()
    }
}

/// The posterior of the lag probabilities `p` when some total is unknown, with
/// the missing counts and the intensities integrated out.
///
/// Write `E(m) = p[0] + .. + p[m - 1]` for a cohort whose first `m` lags are
/// observed, holding `n` events. Summing over the missing Poisson counts of an
/// unknown total gives one, and integrating its intensity over the Gamma prior
/// leaves `prod_l p[l]^x[l] * (rate + E(m))^-(shape + n)`. Summing over the
/// allocations of the rest of a known total `N` leaves
/// `prod_l p[l]^x[l] * (1 - E(m))^(N - n)`. The last factor of either is
/// constant when nothing or everything is observed. The Dirichlet prior
/// multiplies in `prod_l p[l]^(alpha[l] - 1)`.
///
/// Alternating draws of `p` and the missing counts targets the same posterior,
/// but where the data leave much of the total open, its steps in `p` shrink as
/// counts grow and the posterior does not.
struct CollapsedLags {
    /// `alpha[l]` plus the events observed at lag `l`.
    concentration: Vec<f64>,
    rate: f64,
    /// Entry `m` sums `shape + n` over unknown-total cohorts with `m` observed
    /// lags.
    unknown: Vec<f64>,
    /// Entry `m` sums `N - n` over known-total cohorts with `m` observed lags.
    known: Vec<f64>,
    /// The steps of one sweep. Step `[low, middle, high]` moves probability
    /// between lags `low..middle` and `middle..high`.
    transfers: Vec<[usize; 3]>,
}

impl CollapsedLags {
    fn new(triangle: &PaymentTriangle, config: &RunoffConfig) -> Self {
        let categories = config.alpha.len();
        let mut concentration = config.alpha.clone();
        let mut unknown = vec![0.0; categories];
        let mut known = vec![0.0; categories];
        for (row, total) in triangle.counts.iter().zip(&triangle.known_totals) {
            let observed = row.iter().flatten().sum::<u64>();
            for (c, n) in concentration.iter_mut().zip(row.iter().flatten()) {
                *c += *n as f64;
            }
            // Observed cells are a prefix of the lags; see `validate`.
            let depth = row.iter().flatten().count();
            if (1..categories).contains(&depth) {
                match total {
                    Some(total) => known[depth] += (total - observed) as f64,
                    None => unknown[depth] += config.total_shape + observed as f64,
                }
            }
        }
        let mut transfers = Vec::new();
        for lag in 1..categories {
            // Where the data fix the first lags' probabilities, moving a lag
            // against all later ones mixes well. Where they fix only the
            // ratios among a cohort's observed lags, moving a lag against all
            // earlier ones does, since it rescales those together.
            transfers.push([lag - 1, lag, categories]);
            transfers.push([0, lag, lag + 1]);
            // With both, the first lags stay fixed while the later ones an
            // unknown total has observed rescale together. How many stay fixed
            // depends on all the data, and a chain can stall without the right
            // step, so take one for every depth where the data of some cohort
            // end with events that may be missing. The others need none: where
            // no such cohort ends, the split of the two lags on either side is
            // an independent Beta.
            if unknown[lag] > 0.0 {
                let ends = (1..lag - 1).filter(|&low| unknown[low] + known[low] > 0.0);
                transfers.extend(ends.map(|low| [low, lag, categories]));
            }
        }
        Self {
            concentration,
            rate: config.total_rate,
            unknown,
            known,
            transfers,
        }
    }

    /// The log of a draw from the prior with one more event at every lag, which
    /// keeps a small `alpha` from starting a chain at a probability of zero.
    fn start(&self, alpha: &[f64], rng: &mut ChaCha8Rng) -> Result<Vec<f64>, RunoffError> {
        let mut log_p = alpha
            .iter()
            .map(|a| Ok(Gamma::new(a + 1.0, 1.0)?.sample(rng).ln()))
            .collect::<Result<Vec<_>, rand_distr::GammaError>>()
            .map_err(|e| numerical(e.to_string()))?;
        let total = log_sum_exp(&log_p);
        log_p.iter_mut().for_each(|value| *value -= total);
        Ok(log_p)
    }

    /// One sweep of slice steps, each of which leaves the posterior invariant.
    fn sweep(&self, log_p: &mut [f64], rng: &mut ChaCha8Rng) -> Result<(), RunoffError> {
        for &blocks in &self.transfers {
            self.transfer(log_p, blocks, rng)?;
        }
        // Take out the rounding error the steps add to the total.
        let total = log_sum_exp(log_p);
        log_p.iter_mut().for_each(|value| *value -= total);
        Ok(())
    }

    /// Moves probability between two adjacent blocks of lags, keeping their
    /// sum and each lag's share of its block, by one slice step on the log
    /// ratio of the blocks' probabilities `a` and `b`.
    ///
    /// In those coordinates `prod_l p[l]^(c[l] - 1)` becomes
    /// `a^C_a * b^C_b`, where `C_a` and `C_b` sum `c` over each block and the
    /// Jacobian of the log ratio is included. The step works on the change in
    /// the log ratio, and each term of the log density is the change from the
    /// current point, which loses far less precision at large counts than the
    /// difference of two log densities would.
    fn transfer(
        &self,
        log_p: &mut [f64],
        [low, middle, high]: [usize; 3],
        rng: &mut ChaCha8Rng,
    ) -> Result<(), RunoffError> {
        let log_a = log_sum_exp(&log_p[low..middle]);
        let log_b = log_sum_exp(&log_p[middle..high]);
        let log_both = log_sum_exp(&[log_a, log_b]);
        let (a, b, start) = (log_a.exp(), log_b.exp(), log_a - log_b);
        // Minus the logs of the blocks' shares of their sum, and the shares.
        let (cost_a, cost_b) = (softplus(-start), softplus(start));
        let (share_a, share_b) = ((-cost_a).exp(), (-cost_b).exp());
        // Changes in `ln a` and `ln b`, the new `a` and `b`, and the change in
        // `a`, which is minus the change in `b`.
        let change = |delta: f64| {
            let (new_cost_a, new_cost_b) = (softplus(-start - delta), softplus(start + delta));
            let (gain_a, gain_b) = if delta.abs() < 1.0 {
                (
                    -(share_b * (-delta).exp_m1()).ln_1p(),
                    -(share_a * delta.exp_m1()).ln_1p(),
                )
            } else {
                (cost_a - new_cost_a, cost_b - new_cost_b)
            };
            let new_a = (log_both - new_cost_a).exp();
            let new_b = (log_both - new_cost_b).exp();
            // The smaller block has the more precise change.
            let moved = match (delta.abs() < 1.0, a < b) {
                (true, true) => a * gain_a.exp_m1(),
                (true, false) => -b * gain_b.exp_m1(),
                (false, true) => new_a - a,
                (false, false) => b - new_b,
            };
            (gain_a, gain_b, new_a, new_b, moved)
        };

        // Only cohorts whose observed lags end inside the blocks have a factor
        // that changes. Each is a power of `rest + of_a * a + of_b * b`, with
        // the unobserved lags summed for a known total, since `1 - E(m)` would
        // lose precision when it is small.
        let before = log_p[..low].iter().map(|v| v.exp()).sum::<f64>();
        let after = log_p[high..].iter().map(|v| v.exp()).sum::<f64>();
        let shares = (low..high)
            .map(|lag| (log_p[lag] - if lag < middle { log_a } else { log_b }).exp())
            .collect::<Vec<_>>();
        // The share of its block that a cohort of each depth has not observed,
        // and `head` below the share it has, for the block its lags end in.
        let mut tails = vec![0.0; high - low + 1];
        for lag in (low + 1..high).rev() {
            if lag != middle {
                tails[lag - low] = tails[lag + 1 - low] + shares[lag - low];
            }
        }
        let mut head = 0.0;
        let mut factors = Vec::new();
        for depth in low + 1..high {
            if depth == middle + 1 {
                head = 0.0;
            }
            head += shares[depth - 1 - low];
            let tail = tails[depth - low];
            if self.unknown[depth] == 0.0 && self.known[depth] == 0.0 {
                continue;
            }
            let (seen, unseen) = if depth <= middle {
                ([head, 0.0], [tail, 1.0])
            } else {
                ([1.0, head], [0.0, tail])
            };
            // How much `E(m)` rises as `a` takes from `b`.
            let slope = if depth <= middle { seen[0] } else { unseen[1] };
            if self.unknown[depth] > 0.0 {
                factors.push((-self.unknown[depth], self.rate + before, seen, slope));
            }
            if self.known[depth] > 0.0 {
                factors.push((self.known[depth], after, unseen, -slope));
            }
        }
        let weight_a = self.concentration[low..middle].iter().sum::<f64>();
        let weight_b = self.concentration[middle..high].iter().sum::<f64>();
        let log_density = |delta: f64| {
            let (gain_a, gain_b, new_a, new_b, moved) = change(delta);
            factors.iter().fold(
                weight_a * gain_a + weight_b * gain_b,
                |total, &(power, rest, [of_a, of_b], slope)| {
                    let old = rest + of_a * a + of_b * b;
                    let new = rest + of_a * new_a + of_b * new_b;
                    total + power * log_ratio(old, new, slope * moved)
                },
            )
        };
        // A block with weight below 1 has a log probability spread over about
        // `1 / weight`, so the slice's first bracket is that wide. The cap
        // keeps the bracket within reach of the shrinkage limit.
        let width = 1.0 / weight_a.min(weight_b).clamp(1e-8, 1.0);
        let delta = width
            * slice_step(0.0, |x| log_density(x * width), rng)
                .map_err(|e| numerical(e.to_string()))?;
        let (gain_a, gain_b, ..) = change(delta);
        for value in &mut log_p[low..middle] {
            *value += gain_a;
        }
        for value in &mut log_p[middle..high] {
            *value += gain_b;
        }
        Ok(())
    }
}

/// Fit native runoff, preserving chain/draw/cohort/lag alignment.
/// Known-only fits use exact conjugate sampling. Other fits slice-sample the
/// lag probabilities with missing counts and intensities integrated out, then
/// draw those given the probabilities for each retained draw.
pub fn fit_runoff(
    triangle: &PaymentTriangle,
    config: &RunoffConfig,
) -> Result<RunoffPosterior, RunoffError> {
    validate_config(config)?;
    triangle.validate(config.alpha.len())?;
    validate_allocation(&[
        config.chains,
        config.draws,
        triangle
            .counts
            .len()
            .checked_add(1)
            .ok_or_else(|| invalid("cohort count overflow"))?,
        config
            .alpha
            .len()
            .checked_add(3)
            .ok_or_else(|| invalid("lag count overflow"))?,
    ])?;
    let exact = triangle.known_totals.iter().all(Option::is_some);
    let warmup = if exact { 0 } else { config.warmup };
    check_iterations(config.chains, warmup + config.draws).map_err(invalid)?;
    let hazards = if exact {
        Some(known_total_hazard_posterior(triangle, &config.alpha)?)
    } else {
        None
    };
    let lags = (!exact).then(|| CollapsedLags::new(triangle, config));
    let categories = config.alpha.len();
    let observed_sums = triangle
        .counts
        .iter()
        .map(|r| r.iter().flatten().sum::<u64>())
        .collect::<Vec<_>>();
    // Each chain owns its stream, so how rayon schedules chains cannot change
    // a draw, and the first failing chain in chain order is the one reported.
    let seed = triangle.data_seed(config.seed);
    let chains = run_chains(config.chains, seed, FIT_SEED_DOMAIN, |_, _, rng| {
        let mut p = dirichlet(&config.alpha, rng)?;
        let mut log_p = match &lags {
            Some(lags) => lags.start(&config.alpha, rng)?,
            None => Vec::new(),
        };
        let mut retained = Vec::with_capacity(config.draws);
        for iteration in 0..warmup + config.draws {
            let mut exact_hazards = Vec::new();
            if let Some(params) = &hazards {
                let mut rest = 1.0;
                for (lag, (a, b)) in params.iter().enumerate() {
                    let q = beta_draw(*a, *b, rng)?;
                    exact_hazards.push(q);
                    p[lag] = rest * q;
                    rest *= 1.0 - q;
                }
                p[categories - 1] = rest;
            }
            if let Some(lags) = &lags {
                lags.sweep(&mut log_p, rng)?;
                if iteration < warmup {
                    continue;
                }
                for (p, log_p) in p.iter_mut().zip(&log_p) {
                    *p = log_p.exp();
                }
            }
            let mut counts = Vec::with_capacity(triangle.counts.len());
            let mut totals = Vec::with_capacity(triangle.counts.len());
            let mut intensities = Vec::with_capacity(triangle.counts.len());
            for (i, row) in triangle.counts.iter().enumerate() {
                let mut full = row.iter().map(|v| v.unwrap_or(0)).collect::<Vec<_>>();
                if let Some(total) = triangle.known_totals[i] {
                    let mut remaining = total - observed_sums[i];
                    for lag in 0..categories {
                        if row[lag].is_none() {
                            if lag + 1 == categories {
                                full[lag] = remaining;
                            } else {
                                let q = if exact {
                                    exact_hazards[lag]
                                } else {
                                    let mass: f64 = p[lag..].iter().sum();
                                    if mass == 0.0 && remaining > 0 {
                                        return Err(numerical("unobserved lag probability underflow; use less extreme priors"));
                                    }
                                    if mass == 0.0 {
                                        0.0
                                    } else {
                                        p[lag] / mass
                                    }
                                };
                                full[lag] = binomial(remaining, q, rng)?;
                            }
                            remaining -= full[lag];
                        }
                    }
                    intensities.push(None);
                } else {
                    // The intensity given p and the observed cells, then the
                    // missing counts given both.
                    let exposure: f64 = row.iter().zip(&p).filter_map(|(n, p)| n.map(|_| p)).sum();
                    let intensity = Gamma::new(
                        config.total_shape + observed_sums[i] as f64,
                        1.0 / (config.total_rate + exposure),
                    )
                    .map_err(|e| numerical(e.to_string()))?
                    .sample(rng);
                    if !intensity.is_finite() {
                        return Err(numerical("nonfinite ultimate intensity draw"));
                    }
                    for lag in 0..categories {
                        if row[lag].is_none() {
                            full[lag] = poisson(intensity * p[lag], rng)?;
                        }
                    }
                    intensities.push(Some(intensity));
                }
                let total = full
                    .iter()
                    .try_fold(0_u64, |sum, n| sum.checked_add(*n))
                    .ok_or_else(|| numerical("ultimate count overflow"))?;
                if total > MAX_EXACT_COUNT {
                    return Err(numerical("ultimate count exceeds 2**53 - 1"));
                }
                totals.push(total);
                counts.push(full);
            }
            retained.push(RunoffDraw {
                lag_probabilities: p.clone(),
                counts,
                totals,
                intensities,
            });
        }
        Ok::<_, RunoffError>(retained)
    })?;
    Ok(RunoffPosterior {
        triangle: triangle.clone(),
        chains,
        exact,
    })
}

impl RunoffPosterior {
    /// Parameter diagnostics cover the shared lag vector and each unknown cohort's
    /// ultimate intensity and count. Observed cells and fixed known totals are excluded.
    pub fn diagnostics(&self) -> crate::diagnostics::DiagnosticsReport {
        let mut names = (0..self.triangle.counts[0].len())
            .map(|lag| format!("lag_probability[{lag}]"))
            .collect::<Vec<_>>();
        for (i, total) in self.triangle.known_totals.iter().enumerate() {
            if total.is_none() {
                names.push(format!("intensity[{i}]"));
                names.push(format!("ultimate[{i}]"));
            }
        }
        let samples = self
            .chains
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|draw| {
                        let mut values = draw.lag_probabilities.clone();
                        for (i, intensity) in draw.intensities.iter().enumerate() {
                            if let Some(intensity) = intensity {
                                values.push(*intensity);
                                values.push(draw.totals[i] as f64);
                            }
                        }
                        values
                    })
                    .collect()
            })
            .collect::<Vec<_>>();
        crate::forecast_diagnostics::parameter_diagnostics(&samples, &names)
    }

    /// Future calendar counts for valuation+1,...,valuation+steps. This excludes
    /// tail and regular cells beyond the requested horizon; no tail timing is assumed.
    pub fn calendar_samples(&self, steps: usize) -> Result<Vec<Vec<Vec<u64>>>, RunoffError> {
        if steps == 0
            || steps > i64::MAX as usize
            || self.triangle.valuation.checked_add(steps as i64).is_none()
        {
            return Err(invalid(
                "steps must be positive and fit the integer calendar",
            ));
        }
        validate_allocation(&[
            self.chains.len(),
            self.chains.first().map_or(0, Vec::len),
            steps,
        ])?;
        self.chains
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|draw| {
                        let mut calendar = vec![0_u64; steps];
                        for (i, row) in draw.counts.iter().enumerate() {
                            for (lag, n) in row.iter().take(row.len() - 1).enumerate() {
                                let date = self.triangle.origins[i] + lag as i64;
                                let offset = date as i128 - self.triangle.valuation as i128 - 1;
                                if offset >= 0 && offset < steps as i128 {
                                    calendar[offset as usize] = calendar[offset as usize]
                                        .checked_add(*n)
                                        .ok_or_else(|| numerical("calendar count overflow"))?;
                                }
                            }
                        }
                        Ok(calendar)
                    })
                    .collect()
            })
            .collect()
    }

    /// Unobserved tail counts, preserving cohorts. Closed observed tails return zero.
    pub fn tail_samples(&self) -> Vec<Vec<Vec<u64>>> {
        self.chains
            .iter()
            .map(|chain| {
                chain
                    .iter()
                    .map(|draw| {
                        draw.counts
                            .iter()
                            .enumerate()
                            .map(|(i, row)| {
                                if self.triangle.counts[i].last().unwrap().is_none() {
                                    *row.last().unwrap()
                                } else {
                                    0
                                }
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seeding::chain_seed;
    use rand::SeedableRng;

    fn config(alpha: Vec<f64>) -> RunoffConfig {
        RunoffConfig {
            alpha,
            total_shape: 4.0,
            total_rate: 0.2,
            draws: 5000,
            warmup: 300,
            chains: 2,
            seed: 182,
        }
    }

    fn mean_var(values: &[f64]) -> (f64, f64) {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        (
            mean,
            values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / values.len() as f64,
        )
    }

    #[test]
    fn triangles_of_other_shapes_have_other_streams() {
        // Both hold 2, 1, 3 and three unknowns, read row by row.
        let two = PaymentTriangle {
            counts: vec![vec![Some(2), Some(1)], vec![Some(3), None]],
            origins: vec![0, 1],
            valuation: 1,
            known_totals: vec![None, None],
        };
        let one = PaymentTriangle {
            counts: vec![vec![Some(2), Some(1), Some(3), None, None]],
            origins: vec![0],
            valuation: 2,
            known_totals: vec![None],
        };
        assert!(two.validate(2).is_ok() && one.validate(5).is_ok());
        assert_ne!(two.data_seed(42), one.data_seed(42));
    }

    #[test]
    fn complete_triangle_matches_dirichlet_moments() {
        let triangle = PaymentTriangle {
            counts: vec![
                vec![Some(8), Some(3), Some(1)],
                vec![Some(4), Some(5), Some(3)],
            ],
            origins: vec![0, 1],
            valuation: 5,
            known_totals: vec![Some(12), Some(12)],
        };
        let fit = fit_runoff(&triangle, &config(vec![2.0, 3.0, 1.0])).unwrap();
        assert!(fit.exact);
        let posterior = [14.0, 11.0, 5.0];
        for (lag, a) in posterior.iter().enumerate() {
            let samples = fit
                .chains
                .iter()
                .flatten()
                .map(|d| d.lag_probabilities[lag])
                .collect::<Vec<_>>();
            let (mean, variance) = mean_var(&samples);
            assert!((mean - a / 30.0).abs() < 0.003);
            assert!((variance - a * (30.0 - a) / (30.0_f64.powi(2) * 31.0)).abs() < 0.0004);
        }
        assert!(fit
            .tail_samples()
            .iter()
            .flatten()
            .flatten()
            .all(|n| *n == 0));
    }

    #[test]
    fn immature_zero_updates_exposure_and_future_is_beta_binomial() {
        let triangle = PaymentTriangle {
            counts: vec![vec![Some(0), None, None]],
            origins: vec![0],
            valuation: 0,
            known_totals: vec![Some(10)],
        };
        let cfg = config(vec![2.0, 3.0, 5.0]);
        assert_eq!(
            known_total_hazard_posterior(&triangle, &cfg.alpha).unwrap(),
            vec![(2.0, 18.0), (3.0, 5.0)]
        );
        let fit = fit_runoff(&triangle, &cfg).unwrap();
        let samples = fit
            .chains
            .iter()
            .flatten()
            .map(|d| d.counts[0][1] as f64)
            .collect::<Vec<_>>();
        let (mean, variance) = mean_var(&samples);
        assert!((mean - 10.0 * 3.0 / 8.0).abs() < 0.07);
        let expected_variance = 10.0 * 3.0 * 5.0 * 18.0 / (64.0 * 9.0);
        assert!((variance - expected_variance).abs() < 0.2);
        let p0 = fit
            .chains
            .iter()
            .flatten()
            .map(|d| d.lag_probabilities[0])
            .sum::<f64>()
            / 10000.0;
        assert!((p0 - 0.1).abs() < 0.003);
    }

    fn immature_triangle() -> PaymentTriangle {
        PaymentTriangle {
            counts: vec![vec![Some(4), None, None], vec![None, None, None]],
            origins: vec![0, 1],
            valuation: 0,
            known_totals: vec![Some(9), None],
        }
    }

    /// The first exact draw of a chain whose generator was seeded with `seed`.
    fn first_exact_draw(triangle: &PaymentTriangle, alpha: &[f64], seed: u64) -> Vec<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        dirichlet(alpha, &mut rng).unwrap();
        let mut rest = 1.0;
        let mut p = Vec::new();
        for (a, b) in known_total_hazard_posterior(triangle, alpha).unwrap() {
            let q = beta_draw(a, b, &mut rng).unwrap();
            p.push(rest * q);
            rest *= 1.0 - q;
        }
        p.push(rest);
        p
    }

    /// Chain zero used to run on the caller's raw seed, the stream any other
    /// stage seeded with the same integer also gets.
    #[test]
    fn chains_run_on_domain_separated_streams() {
        let triangle = PaymentTriangle {
            counts: vec![vec![Some(4), Some(3), None]],
            origins: vec![0],
            valuation: 1,
            known_totals: vec![Some(9)],
        };
        let mut cfg = config(vec![3.0, 2.0, 1.0]);
        cfg.draws = 1;
        let fit = fit_runoff(&triangle, &cfg).unwrap();
        for (chain, draws) in fit.chains.iter().enumerate() {
            let seed = chain_seed(triangle.data_seed(cfg.seed), chain, FIT_SEED_DOMAIN);
            assert_eq!(
                draws[0].lag_probabilities,
                first_exact_draw(&triangle, &cfg.alpha, seed)
            );
        }
        assert_ne!(
            fit.chains[0][0].lag_probabilities,
            first_exact_draw(&triangle, &cfg.alpha, cfg.seed)
        );
    }

    #[test]
    fn chains_are_thread_invariant() {
        let mut cfg = config(vec![3.0, 2.0, 1.0]);
        cfg.chains = 4;
        cfg.draws = 30;
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| fit_runoff(&immature_triangle(), &cfg).unwrap())
        };
        let (one, many) = (run(1), run(4));
        assert_eq!(one.chains.len(), 4);
        assert_eq!(
            one.chains.iter().map(Vec::len).collect::<Vec<_>>(),
            many.chains.iter().map(Vec::len).collect::<Vec<_>>()
        );
        for (a, b) in one
            .chains
            .iter()
            .flatten()
            .zip(many.chains.iter().flatten())
        {
            assert_eq!(a.lag_probabilities, b.lag_probabilities);
            assert_eq!(a.counts, b.counts);
            assert_eq!(a.intensities, b.intensities);
        }
    }

    #[test]
    fn errors_are_typed_and_keep_their_messages() {
        let mut cfg = config(vec![3.0, 2.0, 1.0]);
        cfg.chains = 0;
        assert_eq!(
            fit_runoff(&immature_triangle(), &cfg).unwrap_err(),
            RunoffError::InvalidInput(
                "draws and chains must be positive and draws + warmup must not overflow".into()
            )
        );
        let fit = fit_runoff(&immature_triangle(), &config(vec![3.0, 2.0, 1.0])).unwrap();
        assert_eq!(
            fit.calendar_samples(0).unwrap_err().to_string(),
            "steps must be positive and fit the integer calendar"
        );
    }

    #[test]
    fn masks_totals_seed_and_calendar_alignment() {
        let triangle = PaymentTriangle {
            counts: vec![vec![Some(4), None, None], vec![None, None, None]],
            origins: vec![0, 1],
            valuation: 0,
            known_totals: vec![Some(9), Some(6)],
        };
        let mut cfg = config(vec![3.0, 2.0, 1.0]);
        cfg.draws = 20;
        let fit = fit_runoff(&triangle, &cfg).unwrap();
        let repeat = fit_runoff(&triangle, &cfg).unwrap();
        let calendar = fit.calendar_samples(2).unwrap();
        let tails = fit.tail_samples();
        for c in 0..cfg.chains {
            for d in 0..cfg.draws {
                let draw = &fit.chains[c][d];
                assert_eq!(draw.counts, repeat.chains[c][d].counts);
                assert_eq!(
                    draw.lag_probabilities,
                    repeat.chains[c][d].lag_probabilities
                );
                assert_eq!(draw.totals, vec![9, 6]);
                assert_eq!(draw.counts[0][0], 4);
                assert_eq!(calendar[c][d][0], draw.counts[0][1] + draw.counts[1][0]);
                assert_eq!(calendar[c][d][1], draw.counts[1][1]);
                assert_eq!(
                    calendar[c][d].iter().sum::<u64>() + tails[c][d].iter().sum::<u64>() + 4,
                    15
                );
            }
        }
        assert_ne!(
            fit.chains[0][0].lag_probabilities,
            fit.chains[1][0].lag_probabilities
        );
        let mut invalid = triangle.clone();
        invalid.counts[0][1] = Some(0);
        assert!(fit_runoff(&invalid, &cfg).is_err());
        invalid = triangle.clone();
        invalid.counts[0][0] = None;
        assert!(fit_runoff(&invalid, &cfg).is_err());
        invalid = triangle.clone();
        invalid.known_totals[0] = Some(3);
        assert!(fit_runoff(&invalid, &cfg).is_err());
    }

    #[test]
    fn unknown_unobserved_ultimate_matches_gamma_poisson_prior() {
        let triangle = PaymentTriangle {
            counts: vec![vec![None, None, None]],
            origins: vec![2],
            valuation: 0,
            known_totals: vec![None],
        };
        let fit = fit_runoff(&triangle, &config(vec![2.0, 3.0, 5.0])).unwrap();
        assert!(!fit.exact);
        let (mean, variance) = mean_var(
            &fit.chains
                .iter()
                .flatten()
                .map(|d| d.totals[0] as f64)
                .collect::<Vec<_>>(),
        );
        // Gamma-Poisson mean a/b, variance a/b + a/b^2.
        assert!((mean - 20.0).abs() < 0.4);
        assert!((variance - 120.0).abs() < 7.0);
        let p = fit
            .chains
            .iter()
            .flatten()
            .map(|d| d.lag_probabilities[0])
            .sum::<f64>()
            / 10000.0;
        assert!((p - 0.2).abs() < 0.015);
    }

    #[test]
    fn large_sparse_binomial_is_exact_and_bounded_allocations_reject_oversize() {
        let mut rng = ChaCha8Rng::seed_from_u64(31);
        let samples = (0..20000)
            .map(|_| binomial(10_000_000_000, 2e-10, &mut rng).unwrap() as f64)
            .collect::<Vec<_>>();
        let (mean, variance) = mean_var(&samples);
        assert!((mean - 2.0).abs() < 0.03);
        assert!((variance - 2.0).abs() < 0.07);
        let complements = (0..20000)
            .map(|_| {
                (10_000_000_000 - binomial(10_000_000_000, 1.0 - 2e-10, &mut rng).unwrap()) as f64
            })
            .collect::<Vec<_>>();
        assert!((mean_var(&complements).0 - 2.0).abs() < 0.03);
        let triangle = PaymentTriangle {
            counts: vec![vec![Some(0), None], vec![None, None]],
            origins: vec![0, 1],
            valuation: 0,
            known_totals: vec![Some(10_000_000_000); 2],
        };
        let mut cfg = config(vec![1.0, 1.0]);
        cfg.draws = 10;
        let fit = fit_runoff(&triangle, &cfg).unwrap();
        assert!(fit
            .chains
            .iter()
            .flatten()
            .all(|d| d.totals == vec![10_000_000_000; 2]));
        assert!(fit.calendar_samples(usize::MAX / 8).is_err());
        cfg.chains = usize::MAX;
        assert!(fit_runoff(&triangle, &cfg).is_err());
        cfg.chains = 1;
        cfg.draws = MAX_MATERIALIZED_VALUES;
        assert!(fit_runoff(&triangle, &cfg).is_err());
    }

    #[test]
    fn known_and_unknown_cohorts_recover_shared_lags() {
        let mut rng = ChaCha8Rng::seed_from_u64(612);
        let truth = [0.5, 0.3, 0.15, 0.05];
        let mut triangle = PaymentTriangle {
            counts: vec![],
            origins: vec![],
            valuation: 5,
            known_totals: vec![],
        };
        for i in 0..120 {
            let total = poisson(200.0, &mut rng).unwrap();
            let mut remaining = total;
            let mut row = Vec::new();
            let origin = i % 7;
            for lag in 0..4 {
                let n = if lag == 3 {
                    remaining
                } else {
                    binomial(
                        remaining,
                        truth[lag] / truth[lag..].iter().sum::<f64>(),
                        &mut rng,
                    )
                    .unwrap()
                };
                remaining -= n;
                row.push(if origin + lag <= 5 { Some(n) } else { None });
            }
            triangle.counts.push(row);
            triangle.origins.push(origin as i64);
            triangle
                .known_totals
                .push(if i % 3 == 0 { Some(total) } else { None });
        }
        let mut cfg = config(vec![1.0; 4]);
        cfg.total_shape = 20.0;
        cfg.total_rate = 0.1;
        cfg.draws = 700;
        let fit = fit_runoff(&triangle, &cfg).unwrap();
        for (lag, expected) in truth.iter().enumerate() {
            let mean = fit
                .chains
                .iter()
                .flatten()
                .map(|d| d.lag_probabilities[lag])
                .sum::<f64>()
                / (cfg.chains * cfg.draws) as f64;
            assert!(
                (mean - expected).abs() < 0.015,
                "lag {lag}: {mean} vs {expected}"
            );
        }
        for draw in fit.chains.iter().flatten() {
            for (i, row) in triangle.counts.iter().enumerate() {
                for (lag, n) in row.iter().enumerate() {
                    if let Some(n) = n {
                        assert_eq!(draw.counts[i][lag], *n);
                    }
                }
                assert_eq!(draw.counts[i].iter().sum::<u64>(), draw.totals[i]);
            }
        }
    }

    /// A triangle valued at period 0 from each cohort's observed prefix of
    /// regular lags and known total. `categories` counts the open tail.
    fn prefix_triangle(categories: usize, cohorts: &[(&[u64], Option<u64>)]) -> PaymentTriangle {
        PaymentTriangle {
            counts: cohorts
                .iter()
                .map(|(prefix, _)| (0..categories).map(|l| prefix.get(l).copied()).collect())
                .collect(),
            origins: cohorts.iter().map(|(p, _)| 1 - p.len() as i64).collect(),
            valuation: 0,
            known_totals: cohorts.iter().map(|(_, total)| *total).collect(),
        }
    }

    /// The events still to come from cohorts whose totals are unknown.
    fn open_reserve(triangle: &PaymentTriangle, draw: &RunoffDraw) -> f64 {
        (0..triangle.counts.len())
            .filter(|&i| triangle.known_totals[i].is_none())
            .map(|i| draw.totals[i] - triangle.counts[i].iter().flatten().sum::<u64>())
            .sum::<u64>() as f64
    }

    fn quantity(fit: &RunoffPosterior, f: impl Fn(&RunoffDraw) -> f64) -> Vec<Vec<f64>> {
        fit.chains
            .iter()
            .map(|chain| chain.iter().map(&f).collect())
            .collect()
    }

    /// What the references below give moments of: the tail probability, the
    /// open reserve, their product, and the missing events of the unknown totals
    /// at each regular lag.
    fn quantities(triangle: &PaymentTriangle, fit: &RunoffPosterior) -> Vec<Vec<Vec<f64>>> {
        let tail = triangle.counts[0].len() - 1;
        let missing = |d: &RunoffDraw, lag: usize| {
            (0..triangle.counts.len())
                .filter(|&i| triangle.known_totals[i].is_none())
                .filter(|&i| triangle.counts[i][lag].is_none())
                .map(|i| d.counts[i][lag])
                .sum::<u64>() as f64
        };
        let mut all = vec![
            quantity(fit, |d| d.lag_probabilities[tail]),
            quantity(fit, |d| open_reserve(triangle, d)),
            quantity(fit, |d| {
                d.lag_probabilities[tail] * open_reserve(triangle, d)
            }),
        ];
        all.extend((0..tail).map(|lag| quantity(fit, |d| missing(d, lag))));
        all
    }

    /// A reference mean and variance with their own standard errors, which
    /// are zero for quadrature.
    #[derive(Clone, Copy, Debug)]
    struct Reference {
        mean: f64,
        variance: f64,
        mean_error: f64,
        variance_error: f64,
    }

    /// How far the draws' mean and variance are from `exact`, in standard
    /// errors, or infinity when either rests on an ESS below 400. Without that
    /// floor a chain that barely moves would pass by having a huge error bar.
    fn standardized_errors(chains: &[Vec<f64>], exact: Reference) -> [f64; 2] {
        let error = |chains: &[Vec<f64>], expected: f64, reference_error: f64| {
            let ess = crate::diagnostics::ess_raw(chains);
            if ess.is_nan() || ess < 400.0 {
                return f64::INFINITY;
            }
            let (mean, variance) = mean_var(&chains.concat());
            (mean - expected).abs() / (variance / ess + reference_error.powi(2)).sqrt()
        };
        let squares = chains
            .iter()
            .map(|c| c.iter().map(|x| (x - exact.mean).powi(2)).collect())
            .collect::<Vec<Vec<f64>>>();
        [
            error(chains, exact.mean, exact.mean_error),
            error(&squares, exact.variance, exact.variance_error),
        ]
    }

    /// The largest standardized error a correct sampler may show. A normal
    /// error exceeds it 7 times in a million.
    const ERROR_LIMIT: f64 = 4.5;

    /// The reference here is the model itself: draw everything from the prior,
    /// forward through the Gamma-Poisson and multinomial definitions, and keep
    /// the simulations whose observed cells match the data. It uses no formula
    /// for the posterior, so it also checks the integration over missing
    /// counts and intensities that the sampler relies on. The payments of the
    /// next three periods check that missing events land on the right dates.
    #[test]
    fn small_counts_match_simulations_that_reproduce_the_data() {
        let alpha = [1.2, 0.8, 0.9, 0.6];
        let (shape, rate) = (2.0, 0.4);
        let cohorts: [(&[u64], Option<u64>); 5] = [
            (&[1, 1, 0], None),
            (&[2], None),
            (&[1, 0], None),
            (&[2], Some(5)),
            (&[], None),
        ];
        let simulate = |rng: &mut ChaCha8Rng| -> Option<[f64; 11]> {
            let gammas = alpha.map(|a| Gamma::new(a, 1.0).unwrap().sample(rng));
            let p = gammas.map(|g| g / gammas.iter().sum::<f64>());
            let (mut reserve, mut tail, mut first_intensity) = (0.0, 0.0, f64::NAN);
            let (mut missing, mut calendar) = ([0.0; 3], [0.0; 3]);
            for (prefix, total) in &cohorts {
                let mut left = total.unwrap_or(0);
                let mut mass = 1.0;
                let intensity = Gamma::new(shape, 1.0 / rate).unwrap().sample(rng);
                if first_intensity.is_nan() {
                    first_intensity = intensity;
                }
                for (lag, &q) in p.iter().enumerate() {
                    let n = if total.is_none() {
                        rand_distr::Poisson::new(intensity * q).map_or(0.0, |d| d.sample(rng))
                            as u64
                    } else if lag == 3 {
                        left
                    } else {
                        let n = Binomial::new(left, (q / mass).min(1.0))
                            .unwrap()
                            .sample(rng);
                        (left, mass) = (left - n, mass - q);
                        n
                    };
                    if prefix.get(lag).is_some_and(|observed| *observed != n) {
                        return None;
                    }
                    if lag >= prefix.len() && total.is_none() {
                        reserve += n as f64;
                    }
                    if lag >= prefix.len() && lag < 3 {
                        calendar[lag - prefix.len()] += n as f64;
                        missing[lag] += if total.is_none() { n as f64 } else { 0.0 };
                    }
                    tail += if lag == 3 { n as f64 } else { 0.0 };
                }
            }
            let mut all = [p[3], reserve, p[3] * reserve].to_vec();
            all.extend(missing.iter().chain(&[tail, first_intensity]));
            all.extend(calendar);
            all.try_into().ok()
        };
        let kept: Vec<[f64; 11]> = run_chains(64, 90, 0x5245_4A45_4354, |_, _, rng| {
            Ok::<Vec<_>, RunoffError>((0..800_000).filter_map(|_| simulate(rng)).collect())
        })
        .unwrap()
        .concat();
        assert!(kept.len() > 5000, "only {} simulations match", kept.len());

        let triangle = prefix_triangle(4, &cohorts);
        let mut cfg = config(alpha.to_vec());
        (cfg.total_shape, cfg.total_rate, cfg.chains) = (shape, rate, 4);
        cfg.seed += crate::exact_reference::seed_offset();
        let fit = fit_runoff(&triangle, &cfg).unwrap();
        let tail_count = |d: &RunoffDraw| d.counts.iter().map(|row| row[3]).sum::<u64>() as f64;
        let mut draws = quantities(&triangle, &fit);
        draws.push(quantity(&fit, tail_count));
        draws.push(quantity(&fit, |d| d.intensities[0].unwrap()));
        let calendar = fit.calendar_samples(3).unwrap();
        draws.extend((0..3).map(|step| {
            calendar
                .iter()
                .map(|chain| chain.iter().map(|payments| payments[step] as f64).collect())
                .collect()
        }));
        let names = [
            "tail",
            "reserve",
            "tail x reserve",
            "missing at lag 0",
            "missing at lag 1",
            "missing at lag 2",
            "tail count",
            "intensity",
            "payments in period 1",
            "payments in period 2",
            "payments in period 3",
        ];
        for (k, name) in names.iter().enumerate() {
            let values = kept.iter().map(|q| q[k]).collect::<Vec<_>>();
            let count = values.len() as f64;
            let (mean, variance) = mean_var(&values);
            let squares = values
                .iter()
                .map(|x| (x - mean).powi(2))
                .collect::<Vec<_>>();
            let exact = Reference {
                mean,
                variance,
                mean_error: (variance / count).sqrt(),
                variance_error: (mean_var(&squares).1 / count).sqrt(),
            };
            let errors = standardized_errors(&draws[k], exact);
            assert!(
                errors.iter().all(|e| *e < ERROR_LIMIT),
                "{name}: {errors:?} standard errors from {exact:?}"
            );
        }
    }

    /// Posterior moments of `quantities` by sums over `points`, values of `p`
    /// on an even grid whose edges carry no weight. Its axes are log odds that
    /// split the lags in two, then each part in two, and so on, for which the
    /// Jacobian is `prod_l p[l]`.
    fn quadrature(
        triangle: &PaymentTriangle,
        cfg: &RunoffConfig,
        points: impl Iterator<Item = Vec<f64>>,
    ) -> Vec<Reference> {
        let tail = cfg.alpha.len() - 1;
        let mut largest = f64::NEG_INFINITY;
        let mut total = 0.0;
        let mut sums = vec![[0.0; 2]; 3 + tail];
        let mut moments = sums.clone();
        for p in points {
            let mut log_weight = (0..=tail).map(|l| cfg.alpha[l] * p[l].ln()).sum::<f64>();
            // The mean and variance of the reserve and of the missing events at
            // each lag, given `p`.
            let mut reserve = [0.0; 2];
            moments[3..].fill([0.0; 2]);
            for (row, total) in triangle.counts.iter().zip(&triangle.known_totals) {
                let (mut n, mut seen, mut unseen) = (0.0, 0.0, 0.0);
                for (p, x) in p.iter().zip(row) {
                    if let Some(x) = x {
                        n += *x as f64;
                        seen += p;
                        log_weight += *x as f64 * p.ln();
                    } else {
                        unseen += p;
                    }
                }
                if let Some(total) = total {
                    log_weight += (*total as f64 - n) * unseen.ln();
                    continue;
                }
                // The intensity is Gamma(shape, rate) given p and the observed
                // cells, and the missing counts are Poisson.
                let (shape, rate) = (cfg.total_shape + n, cfg.total_rate + seen);
                log_weight -= shape * rate.ln();
                let add = |to: &mut [f64; 2], p: f64| {
                    to[0] += shape / rate * p;
                    to[1] += shape / rate * p * (1.0 + p / rate);
                };
                add(&mut reserve, unseen);
                for lag in (0..tail).filter(|&lag| row[lag].is_none()) {
                    add(&mut moments[3 + lag], p[lag]);
                }
            }
            for [mean, second] in &mut moments[3..] {
                *second += *mean * *mean;
            }
            let (t, second) = (p[tail], reserve[1] + reserve[0] * reserve[0]);
            moments[0] = [t, t * t];
            moments[1] = [reserve[0], second];
            moments[2] = [t * reserve[0], t * t * second];
            // Weights are relative to the largest so far.
            if log_weight > largest {
                let shrink = (largest - log_weight).exp();
                total *= shrink;
                sums.iter_mut().flatten().for_each(|sum| *sum *= shrink);
                largest = log_weight;
            }
            let weight = (log_weight - largest).exp();
            total += weight;
            for (sum, value) in sums.iter_mut().flatten().zip(moments.iter().flatten()) {
                *sum += weight * value;
            }
        }
        sums.iter()
            .map(|[first, second]| Reference {
                mean: first / total,
                variance: second / total - (first / total).powi(2),
                mean_error: 0.0,
                variance_error: 0.0,
            })
            .collect()
    }

    /// Even steps of log odds: their center, how far they reach on either side,
    /// and how many there are.
    type Axis = (f64, f64, usize);

    /// Twelve standard deviations on either side of the log odds of `a` events
    /// against `b`.
    fn odds_of_events(a: f64, b: f64, count: usize) -> Axis {
        ((a / b).ln(), 12.0 * (1.0 / a + 1.0 / b).sqrt(), count)
    }

    /// The probability and its complement at each step, reaching `wide` times
    /// as far in `finer` times as many steps.
    fn log_odds(
        (center, reach, count): Axis,
        wide: f64,
        finer: usize,
    ) -> impl Iterator<Item = (f64, f64)> + Clone {
        let count = count * finer;
        (0..=count).map(move |i| {
            let x = center + wide * reach * (2.0 * i as f64 / count as f64 - 1.0);
            (1.0 / (1.0 + (-x).exp()), 1.0 / (1.0 + x.exp()))
        })
    }

    /// `quadrature` on a grid that is checked against a finer one, reaching half
    /// as far again.
    fn checked_quadrature<I: Iterator<Item = Vec<f64>>>(
        triangle: &PaymentTriangle,
        cfg: &RunoffConfig,
        points: impl Fn(f64, usize) -> I,
    ) -> Vec<Reference> {
        let coarse = quadrature(triangle, cfg, points(1.0, 1));
        let fine = quadrature(triangle, cfg, points(1.5, 2));
        for (coarse, fine) in coarse.iter().zip(fine) {
            assert!((coarse.mean - fine.mean).abs() <= 1e-6 * fine.variance.sqrt());
            assert!((coarse.variance - fine.variance).abs() <= 1e-6 * fine.variance);
        }
        coarse
    }

    /// Points for two regular lags and an open tail.
    fn three_lag_points(
        triangle: &PaymentTriangle,
        wide: f64,
        finer: usize,
    ) -> impl Iterator<Item = Vec<f64>> {
        // The cohorts that observed both regular lags pin down their split.
        let both = triangle.counts.iter().filter(|row| row[1].is_some());
        let events = |lag: usize| 0.5 + both.clone().filter_map(|row| row[lag]).sum::<u64>() as f64;
        let splits = log_odds(odds_of_events(events(0), events(1), 80), wide, finer);
        log_odds((-20.0, 40.0, 1_600), wide, finer).flat_map(move |(tail, rest)| {
            let point = move |(split, other)| vec![rest * split, rest * other, tail];
            splits.clone().map(point)
        })
    }

    /// Two regular lags at about `scale` events a cohort, with 10% of events in
    /// the tail: five cohorts past both lags, one past the first and one with
    /// nothing observed, all with unknown totals. `known` adds a cohort with a
    /// known total past the first lag.
    fn scaled_triangle(scale: f64, known: Option<u64>) -> PaymentTriangle {
        let count = |share: f64| (share * scale).round() as u64;
        let rows = [0.9, 1.1, 1.0, 1.05, 0.95, 1.0].map(|m| [count(0.55 * m), count(0.35 * m)]);
        let mut cohorts = rows[..5]
            .iter()
            .map(|row| (&row[..], None))
            .collect::<Vec<_>>();
        cohorts.extend([(&rows[5][..1], None), (&[][..], None)]);
        let first = [known.unwrap_or(0) * 11 / 20];
        if known.is_some() {
            cohorts.push((&first[..], known));
        }
        prefix_triangle(3, &cohorts)
    }

    /// Means and spreads from 5 to 100,000 events a cohort. The sampler
    /// that alternated missing counts with lag probabilities took steps in the
    /// tail that shrank as counts grew while the posterior stayed wide; at
    /// 2,000 events its bulk ESS was 5 to 7 of 4,000 draws.
    #[test]
    fn tail_and_reserve_match_quadrature_at_small_and_large_counts() {
        for (scale, alpha, known) in [
            (5.0, [5.5, 3.5, 1.0], None),
            (5.0, [0.3, 0.3, 0.3], Some(20)),
            (200.0, [5.5, 3.5, 1.0], None),
            (2_000.0, [5.5, 3.5, 1.0], None),
            (2_000.0, [0.3, 0.3, 0.3], Some(300)),
            (100_000.0, [5.5, 3.5, 1.0], None),
            (100_000.0, [0.3, 0.3, 0.3], Some(300)),
        ] {
            let triangle = scaled_triangle(scale, known);
            let mut cfg = config(alpha.to_vec());
            (cfg.total_rate, cfg.chains) = (4.0 / scale, 4);
            cfg.seed += crate::exact_reference::seed_offset();
            let points = |wide, finer| three_lag_points(&triangle, wide, finer);
            let exact = checked_quadrature(&triangle, &cfg, points);
            let fit = fit_runoff(&triangle, &cfg).unwrap();
            let draws = quantities(&triangle, &fit);
            let worst = |exact: &[Reference]| {
                draws
                    .iter()
                    .zip(exact)
                    .flat_map(|(chains, exact)| standardized_errors(chains, *exact))
                    .fold(0.0, f64::max)
            };
            assert!(
                worst(&exact) < ERROR_LIMIT,
                "{scale} events, alpha {alpha:?}, known {known:?}: {} standard errors from {exact:?}",
                worst(&exact)
            );
            // The comparison must be able to fail: the same draws are not a
            // sample of the posterior under a prior shape of 5 instead of 4.
            cfg.total_shape += 1.0;
            let other = quadrature(&triangle, &cfg, points(1.0, 1));
            assert!(worst(&other) > 2.0 * ERROR_LIMIT);
        }
    }

    /// Steps that move two blocks and leave the lags before them alone. In the
    /// first triangle the first cohort fixes the first lag's probability and the
    /// last ties the next two together, so the step that moves those two against
    /// the tail does most of the work: without it, the ESS of the reserve is
    /// below the 400 that `standardized_errors` requires. In the second, a known
    /// total and an unknown one have data that end inside the later block.
    #[test]
    fn steps_that_keep_the_first_lags_fixed_match_quadrature() {
        let lopsided: &[(&[u64], _)] = &[
            (&[1000], Some(1_000_000_000)),
            (&[0, 0], Some(665)),
            (&[], None),
            (&[1, 1000, 200_000], None),
        ];
        let ordinary: &[(&[u64], _)] = &[
            (&[6], Some(20)),
            (&[4, 3], None),
            (&[3, 2, 4], Some(15)),
            (&[5, 3, 2], None),
            (&[], None),
        ];
        // The axes are the log odds of the first lag against the rest, the tail
        // against the other two, and the second lag against the third.
        for (cohorts, rate, [first, tail, second]) in [
            (
                lopsided,
                0.000002,
                [
                    odds_of_events(1000.5, 1e9, 40),
                    (-10.0, 30.0, 400),
                    odds_of_events(1000.5, 200_000.5, 40),
                ],
            ),
            (
                ordinary,
                0.1,
                [
                    odds_of_events(19.0, 30.0, 40),
                    odds_of_events(7.0, 16.0, 40),
                    odds_of_events(9.0, 7.0, 40),
                ],
            ),
        ] {
            let triangle = prefix_triangle(4, cohorts);
            let mut cfg = config(vec![1.0; 4]);
            (cfg.total_shape, cfg.total_rate, cfg.chains) = (2.0, rate, 4);
            cfg.seed += crate::exact_reference::seed_offset();
            assert!(CollapsedLags::new(&triangle, &cfg)
                .transfers
                .contains(&[1, 3, 4]));
            let points = |wide: f64, finer: usize| {
                let later = log_odds(tail, wide, finer).flat_map(move |tail| {
                    log_odds(second, wide, finer).map(move |second| (tail, second))
                });
                log_odds(first, wide, finer).flat_map(move |(first, others)| {
                    later.clone().map(move |((tail, rest), (second, third))| {
                        let rest = others * rest;
                        vec![first, rest * second, rest * third, others * tail]
                    })
                })
            };
            let exact = checked_quadrature(&triangle, &cfg, points);
            let fit = fit_runoff(&triangle, &cfg).unwrap();
            for (k, (chains, exact)) in quantities(&triangle, &fit).iter().zip(exact).enumerate() {
                let errors = standardized_errors(chains, exact);
                assert!(
                    errors.iter().all(|e| *e < ERROR_LIMIT),
                    "rate {rate}, quantity {k}: {errors:?} standard errors from {exact:?}"
                );
            }
        }
    }

    /// R-hat below 1.01 and bulk ESS above 400 for parameters named `prefix..`.
    fn assert_mixed(fit: &RunoffPosterior, prefix: &str, case: &str) {
        // Written so that an unavailable (NaN) diagnostic fails.
        let report = fit.diagnostics();
        let poor = report
            .params
            .iter()
            .filter(|p| p.name.starts_with(prefix) && !(p.r_hat < 1.01 && p.ess_bulk > 400.0))
            .map(|p| (&p.name, p.r_hat, p.ess_bulk))
            .collect::<Vec<_>>();
        assert!(poor.is_empty(), "{case}: R-hat and bulk ESS {poor:?}");
    }

    /// Expected ultimates of 5 to 1,000,000 events and up to 24 categories. The
    /// cases with a known total need moves the others do not: it fixes the
    /// probabilities of the lags it has observed while the later ones and the
    /// tail stay free.
    #[test]
    fn lag_probabilities_mix_at_large_counts_and_many_lags() {
        for (categories, scale, alpha, known) in [
            (3, 2_000.0, 1.0, None),
            (3, 100_000.0, 1.0, None),
            (12, 2_000.0, 0.2, None),
            (24, 5.0, 0.2, None),
            (24, 100_000.0, 1.0, None),
            (12, 1_000.0, 1.0, Some(1_000_000)),
            (24, 1_000.0, 0.2, Some(1_000_000)),
        ] {
            // Regular lags decay by a fifth each; the tail holds 10%.
            let decay = (0..categories - 1).map(|l| 0.8_f64.powi(l as i32));
            let mass: f64 = decay.clone().sum();
            let p = decay.map(|d| 0.9 * d / mass).collect::<Vec<_>>();
            let row = |n: f64| p.iter().map(|q| (n * q).round() as u64).collect::<Vec<_>>();
            let (unknown, large) = (row(scale), row(known.unwrap_or(0) as f64));
            let mut cohorts = if known.is_some() {
                vec![(&unknown[..], None), (&unknown[..categories / 2], None)]
            } else {
                (0..categories).map(|m| (&unknown[..m], None)).collect()
            };
            if known.is_some() {
                cohorts.push((&large[..1], known));
            }
            let triangle = prefix_triangle(categories, &cohorts);
            let mut cfg = config(vec![alpha; categories]);
            (cfg.total_rate, cfg.chains) = (4.0 / scale, 4);
            (cfg.draws, cfg.warmup) = (1000, 500);
            cfg.seed += crate::exact_reference::seed_offset();
            assert_mixed(
                &fit_runoff(&triangle, &cfg).unwrap(),
                "",
                &format!("{categories} categories, {scale} events, alpha {alpha}, known {known:?}"),
            );
        }
        // Here the lags that are fixed end somewhere inside the last cohort,
        // whose later lags have to be rescaled together. Which depth that is
        // depends on the other cohorts: the second of two known totals with
        // nearly the same rest, the last of twelve equal ones, many small
        // unknown totals, those and a cohort that ties one more lag to them,
        // several depths, each held less firmly than the one before, the first
        // of two known totals though the second has events left too, or the
        // first of a cohort at every depth.
        let ones = [[1; 12].as_slice(), &[4000, 3000]].concat();
        let two = |first| {
            vec![
                (&[0][..], Some(first)),
                (&[0, 5000], Some(1_000_000)),
                (&[0, 10, 800, 600], None),
            ]
        };
        let mut twelve = (1..=12)
            .map(|m| (&[100; 12][..m], Some(1_000_000)))
            .collect::<Vec<_>>();
        twelve.push((&ones, None));
        let mut many = vec![(&[10][..], None); 96];
        let mut tied = vec![(&[5, 5][..], None); 100];
        many.extend([(&[0, 1, 0][..], Some(1)), (&[10, 40_000, 30_000], None)]);
        tied.extend([
            (&[3000, 3000, 3000][..], None),
            (&[20, 20, 20, 4000, 3000, 2000], None),
        ]);
        let mut several = (0..150)
            .map(|i| (&[100; 15][..1 + i % 15], None))
            .collect::<Vec<_>>();
        let late = [[5; 15].as_slice(), &[1000; 3]].concat();
        several.push((&late, None));
        let empty = vec![
            (&[1000][..], Some(1_000_000_000)),
            (&[0, 0], Some(665)),
            (&[1, 1000, 200_000], None),
        ];
        let fifties = [[0].as_slice(), &[50; 22]].concat();
        let mut every = (2..24).map(|m| (&fifties[..m], None)).collect::<Vec<_>>();
        every.push((&[1000], Some(1_000_000_000)));
        for (name, categories, alpha, rate, cohorts) in [
            ("known total 995,000", 5, 1.0, 0.002, two(995_000)),
            ("known total 995,001", 5, 1.0, 0.002, two(995_001)),
            ("twelve known totals", 15, 1.0, 0.0004, twelve),
            ("many unknown totals", 4, 1.0, 0.00004, many),
            ("tied third lag", 7, 1.0, 0.00004, tied),
            ("several depths", 20, 0.1, 0.00004, several),
            ("known total without events", 4, 1.0, 0.000004, empty),
            ("a cohort at every depth", 24, 1.0, 0.000004, every),
        ] {
            let mut cfg = config(vec![alpha; categories]);
            (cfg.total_rate, cfg.chains) = (rate, 4);
            (cfg.draws, cfg.warmup) = (1000, 500);
            cfg.seed += crate::exact_reference::seed_offset();
            let triangle = prefix_triangle(categories, &cohorts);
            assert_mixed(&fit_runoff(&triangle, &cfg).unwrap(), "", name);
        }
    }

    /// Settings where the terms of the log density are up to `1e18` and cancel to
    /// about one, or where a prior weight is too small to invert, each with
    /// moments known in closed form.
    #[test]
    fn extreme_counts_and_priors_match_closed_forms() {
        type Case<'a> = (
            &'a str,
            Vec<(&'a [u64], Option<u64>)>,
            [f64; 2],
            [f64; 2],
            [f64; 2],
            bool,
        );
        // With `z = (1 + rate) p0 / (rate + p0)`, `M` events at lag 0 and shapes
        // adding to 2, `z` is Beta(M + 1, 1) and the reserve is geometric.
        let geometric = [1000.0, 1000.0 * 1001.0];
        // `(1 + p0 / rate)^-shape` tends to `exp(-50 p0)`.
        let exponential = [0.02, 0.0004];
        // The known total's one event is in the tail, which leaves a density
        // proportional to `(rate + p0)^-2`.
        let square = {
            let (rate, log) = (0.1_f64, 11.0_f64.ln());
            let mass = 1.0 / rate - 1.0 / (1.0 + rate);
            let mean = (log + rate / (1.0 + rate) - 1.0) / mass;
            let second = (1.0 - 2.0 * rate * log + rate * rate * mass) / mass;
            [mean, second - mean * mean]
        };
        let cases: Vec<Case> = vec![
            (
                "counts near the limit",
                vec![(&[9_000_000_000_000_000], None); 16],
                [1.0, 1.0],
                [0.125, 0.001],
                geometric,
                true,
            ),
            (
                "large shape and rate",
                vec![(&[0], None)],
                [1.0, 1.0],
                [1e16, 2e14],
                exponential,
                false,
            ),
            (
                "large concentrations",
                vec![(&[0, 0], None)],
                [1e20, 1e20],
                [2.0, 0.1],
                [0.5, 1.0 / 8e20],
                false,
            ),
            // With every cell seen, the posterior is the Beta(1, 0.01) prior.
            (
                "concentration of 0.01",
                vec![(&[0, 0], None)],
                [1.0, 0.01],
                [2.0, 0.1],
                [1.0 / 1.01, 0.01 / (1.01 * 1.01 * 2.01)],
                false,
            ),
            (
                "small tail concentration",
                vec![(&[0], Some(1)), (&[0], None)],
                [1.0, 1e-40],
                [2.0, 0.1],
                square,
                false,
            ),
            (
                "subnormal tail concentration",
                vec![(&[0], Some(1)), (&[0], None)],
                [1.0, 1e-310],
                [2.0, 0.1],
                square,
                false,
            ),
        ];
        for (name, cohorts, alpha, [shape, rate], [mean, variance], reserve) in cases {
            let triangle = prefix_triangle(2, &cohorts);
            let mut cfg = config(alpha.to_vec());
            (cfg.total_shape, cfg.total_rate, cfg.chains) = (shape, rate, 4);
            cfg.seed += crate::exact_reference::seed_offset();
            let fit = fit_runoff(&triangle, &cfg).unwrap_or_else(|e| panic!("{name}: {e}"));
            // A complete cohort's total never varies, so it has no R-hat.
            assert_mixed(&fit, "lag_probability", name);
            let draws = quantity(&fit, |d| {
                if reserve {
                    open_reserve(&triangle, d)
                } else {
                    d.lag_probabilities[0]
                }
            });
            let exact = Reference {
                mean,
                variance,
                mean_error: 0.0,
                variance_error: 0.0,
            };
            let errors = standardized_errors(&draws, exact);
            assert!(
                errors.iter().all(|e| *e < ERROR_LIMIT),
                "{name}: {errors:?} standard errors from {exact:?}"
            );
        }
    }
}
