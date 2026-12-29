//! Whether the data contradict the prior of a state-space model's initial state.
//!
//! A series that starts far outside `Normal(initial_mean, initial_variance)`
//! leaves two explanations: an initial state the prior nearly rules out, or a
//! process variance large enough to jump there. The posterior of the variances
//! can then have a mode for each, and chains that all sit in one agree with
//! each other, so R-hat and ESS say nothing. The variances of the fit cannot say
//! either, because a large process variance hides the very jump it was
//! inflated to explain.
//!
//! The check therefore learns the variances without that prior and then asks
//! what the prior says of the data. It refits the model briefly with the
//! initial covariance widened to cover the data, and at each of those draws
//! computes, under the model's own prior,
//!
//! ```text
//! z[j] = (best[j] - prior mean) / se(best[j])
//! ```
//!
//! for each coordinate `j` of the initial state, where `best[j]` is the prior
//! mean of that coordinate that fits the data best with the rest of the model
//! as it is: its generalized least squares estimate. At the variances that
//! generated the data `z[j]` is exactly standard normal, and the log
//! likelihood gains `z[j]^2 / 2` from the move. The reported distance is the normal
//! quantile of the two-sided tail probability averaged over the draws, at the
//! coordinate where it is largest. The refit's variances are not the generating
//! ones, so its false alarm rate is measured rather than derived:
//! `benchmarks/prior_conflict.py`.

use crate::diagnostics::warnings::prior_conflict;
use crate::diagnostics::FitWarning;
use crate::forecast_common::dot;
use crate::marginal_filter::InitialStateFilter;
use crate::numerics::erfcx_nonnegative;
use crate::seeding::chain_seed;
use crate::state_space::LinearGaussianStateSpace;
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_PI, SQRT_2};

/// A distance above this fails. A standard normal value is this far out with
/// probability 6e-5.
pub const PRIOR_CONFLICT_THRESHOLD: f64 = 4.0;

/// The length of a refit, which has one chain.
#[derive(Clone, Copy)]
pub(crate) struct Sweeps {
    pub warmup: usize,
    pub draws: usize,
}

/// The refit of every checked fit.
const BRIEF: Sweeps = Sweeps {
    warmup: 20,
    draws: 80,
};

/// The refit that decides where the brief one is past the threshold. With
/// six observations and heavy-tailed variance priors the brief chain can sit in
/// one corner of the posterior and raise a false alarm.
const LONGER: Sweeps = Sweeps {
    warmup: 100,
    draws: 400,
};

/// The widened prior's standard deviation is this many times the largest
/// distance of an observation from its prior mean.
const WIDENING: f64 = 10.0;

/// The most a standard deviation is widened by, so that its square is finite
/// where the data hardly depend on the coordinate.
const WIDEST: f64 = 1e100;

/// The seed of the refits, apart from the fit's own.
pub(crate) fn check_seed(seed: u64) -> u64 {
    chain_seed(
        seed,
        0,
        crate::forecast_common::PRIOR_CONFLICT_CHECK_SEED_DOMAIN,
    )
}

/// How far the data put the initial state from its prior, at the coordinate
/// where that is largest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialStateCheck {
    /// The coordinate of the initial state, coefficients after states.
    pub state: usize,
    /// The distance in standard deviations of what the model predicts, which
    /// [`PRIOR_CONFLICT_THRESHOLD`] is compared with.
    pub distance: f64,
    pub prior_mean: f64,
    pub prior_sd: f64,
    /// The prior mean that fits the data best with the rest of the model as it
    /// is, over all the draws together, for a distance past the threshold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate: Option<f64>,
    /// The first observed value, for a distance past the threshold. An
    /// artifact leaves it out, because a saved fit does not hold its
    /// observations.
    #[serde(skip)]
    pub first_observation: Option<f64>,
}

/// One draw of a refit. The observation at time `t` has variance
/// `noise / precision(t)`.
pub(crate) struct Drawn {
    /// The variance of each inferred innovation.
    pub variances: Vec<f64>,
    pub noise: f64,
    pub precisions: Precisions,
}

pub(crate) enum Precisions {
    One,
    /// This at time 0 and 1 after it.
    First(f64),
    Each(Vec<f64>),
}

impl Drawn {
    pub(crate) fn precision(&self, t: usize) -> f64 {
        match &self.precisions {
            Precisions::First(first) if t == 0 => *first,
            Precisions::Each(precisions) => precisions[t],
            _ => 1.0,
        }
    }
}

/// What a warning calls one coordinate and the arguments that set its prior.
pub(crate) struct StateLabel {
    /// Such as `initial level`.
    pub state: String,
    /// The argument that sets its mean, if the model has one.
    pub mean: Option<String>,
    /// The argument that sets its variance.
    pub variance: String,
    /// What else a new mean needs, such as `, keeping the sum at 0,`.
    pub caveat: &'static str,
}

impl StateLabel {
    pub(crate) fn new(state: &str, mean: &str, variance: &str) -> Self {
        Self {
            state: state.into(),
            mean: Some(mean.into()),
            variance: variance.into(),
            caveat: "",
        }
    }

    /// Entry `index` of the initial moments of `owner`, such as
    /// `" of component 'x'"`.
    pub(crate) fn entry(owner: &str, index: usize) -> Self {
        Self::new(
            &format!("initial state {index}{owner}"),
            &format!("initial_mean[{index}]"),
            &format!("initial_covariance[{index}][{index}]"),
        )
    }

    /// Coefficient `index` of an exog regression. In Python an assignment to an
    /// entry of the prior changes only a copy, so the advice is a new prior.
    pub(crate) fn coefficient(index: usize) -> Self {
        Self::new(
            &format!("coefficient[{index}]"),
            &format!("coefficient_prior.mean[{index}]"),
            &format!(
                "coefficient_prior.covariance[{index}][{index}], in a new GaussianCoefficientPrior"
            ),
        )
    }
}

/// `value` without an exponent unless it is very large or small.
fn plain(value: f64) -> String {
    if value == 0.0 || (1e-4..1e7).contains(&value.abs()) {
        format!("{value}")
    } else {
        format!("{value:e}")
    }
}

/// `value` rounded to the decimal place of the leading digit of `scale`.
fn round_to(value: f64, scale: f64) -> f64 {
    let place = scale.log10().floor() as i32;
    let rounded = if place > 0 {
        let step = 10_f64.powi(place);
        (value / step).round() * step
    } else {
        // Through decimal text, so that 0.1 is not 0.1000000001.
        let digits = place.unsigned_abs() as usize;
        format!("{value:.digits$}").parse().unwrap_or(value)
    };
    // Not a negative zero.
    rounded + 0.0
}

/// `value` to six significant digits.
fn six_digits(value: f64) -> f64 {
    format!("{value:.5e}").parse().unwrap_or(value)
}

/// The record a fit's `check` earns, if any. `observation` names what the
/// model saw first, such as `first observation`.
pub(crate) fn conflict_warning(
    check: Option<&InitialStateCheck>,
    observation: &str,
    label: impl FnOnce(usize) -> StateLabel,
) -> Option<FitWarning> {
    let Some(check) = check else {
        return Some(prior_conflict(
            None,
            f64::NAN,
            PRIOR_CONFLICT_THRESHOLD,
            format!(
                "the initial state is not checked against its prior: the fit has no record of \
                 it, because an earlier version saved the fit or the check itself failed \
                 (where it runs it fails above {PRIOR_CONFLICT_THRESHOLD})"
            ),
        ));
    };
    let estimate = check.estimate?;
    let StateLabel {
        state,
        mean,
        variance,
        caveat,
    } = label(check.state);
    let prior_mean = plain(check.prior_mean);
    // Under a prior that correlates it with others, a mean can be off by less
    // than its own standard deviation.
    let digit = |value: f64, unit: f64| round_to(value, unit.max(f64::MIN_POSITIVE));
    let off = (estimate - check.prior_mean).abs();
    let sds = off / check.prior_sd;
    let sds = plain(digit(six_digits(sds), sds.min(1.0)));
    let estimate = plain(digit(estimate, off.min(check.prior_sd)));
    let (from, remedy) = match mean {
        Some(mean) => (
            format!("{mean}={prior_mean}"),
            format!("set {mean} near {estimate}{caveat} or raise {variance}"),
        ),
        None => (
            format!("its prior mean {prior_mean}"),
            format!("raise {variance}"),
        ),
    };
    let article = if state.starts_with("initial") {
        "the "
    } else {
        ""
    };
    let first = check.first_observation.map_or(String::new(), |v| {
        format!("the {observation} is {}, and ", plain(six_digits(v)))
    });
    Some(prior_conflict(
        Some(&state),
        check.distance,
        PRIOR_CONFLICT_THRESHOLD,
        format!(
            "{first}the data put {article}{state} near {estimate}, {sds} prior standard \
             deviations from {from}; {remedy}. The variances and forecast intervals of this fit \
             can be wrong while R-hat looks fine (distance {:.2}, above the \
             {PRIOR_CONFLICT_THRESHOLD} threshold)",
            check.distance,
        ),
    ))
}

/// Check the first `states` coordinates of `model`'s initial state.
///
/// `refit` samples the model with the initial covariance `widened`, which
/// [`widened_covariance`] gives, for that many sweeps. Its draws hold the
/// innovation variances of the coordinates `inferred`; the rest are `model`'s.
/// `None` if a refit fails or a result is not finite.
pub(crate) fn check_initial_state(
    y: &[f64],
    model: &LinearGaussianStateSpace,
    widened: &[f64],
    inferred: &[usize],
    states: usize,
    refit: impl Fn(Sweeps) -> Option<Vec<Drawn>>,
) -> Option<InitialStateCheck> {
    let entry = |j: usize| j * model.dimension() + j;
    let own = model.initial_covariance();
    // Moving the mean of a coordinate that reaches no observation, such as the
    // coefficient of a predictor that is always 0, would change nothing.
    let reached: Vec<usize> = (0..states)
        .filter(|&j| widened[entry(j)] > own[entry(j)])
        .collect();
    let mut filter = InitialStateFilter::new(model, inferred).ok()?;
    let mut furthest = |draws: &[Drawn]| furthest(y, draws, &reached, &mut filter);
    let mut draws = refit(BRIEF)?;
    let (mut state, mut distance) = furthest(&draws)?;
    if distance > PRIOR_CONFLICT_THRESHOLD {
        // A long Student-t series fills hundreds of megabytes a time.
        drop(draws);
        draws = refit(LONGER)?;
        (state, distance) = furthest(&draws)?;
    }
    let prior_mean = model.initial_mean()[state];
    let mut check = InitialStateCheck {
        state,
        distance,
        prior_mean,
        prior_sd: own[entry(state)].sqrt(),
        estimate: None,
        first_observation: None,
    };
    if distance > PRIOR_CONFLICT_THRESHOLD {
        // The one move that raises the draws' mean log likelihood the most.
        let (mut total, mut curvature) = (0.0, 0.0);
        for draw in &draws {
            let (score, information) = scores(y, draw, &mut filter)[state];
            total += score;
            curvature += information * information;
        }
        let estimate = prior_mean + ratio(total, curvature);
        check.estimate = Some(estimate).filter(|v| v.is_finite());
        check.estimate?;
        check.first_observation = y.iter().copied().find(|v| !v.is_nan());
    }
    Some(check)
}

fn scores(y: &[f64], draw: &Drawn, filter: &mut InitialStateFilter) -> Vec<(f64, f64)> {
    filter.mean_scores(y, &draw.variances, draw.noise, |t| draw.precision(t))
}

/// `value / scale`, or 0 where the data say nothing, so that both are 0.
fn ratio(value: f64, scale: f64) -> f64 {
    if scale == 0.0 {
        0.0
    } else {
        value / scale
    }
}

/// The coordinate among `candidates` with the largest distance at the variances
/// of `draws`, and that distance.
fn furthest(
    y: &[f64],
    draws: &[Drawn],
    candidates: &[usize],
    filter: &mut InitialStateFilter,
) -> Option<(usize, f64)> {
    let mut log_tails = vec![Vec::with_capacity(draws.len()); candidates.len()];
    for draw in draws {
        let scores = scores(y, draw, filter);
        for (tails, &j) in log_tails.iter_mut().zip(candidates) {
            let (score, information) = scores[j];
            tails.push(log_two_sided_tail(ratio(score, information).abs()));
        }
    }
    let mut furthest = (0, 0.0);
    for (tails, &j) in log_tails.iter().zip(candidates) {
        let distance = distance(tails);
        if !distance.is_finite() {
            return None;
        }
        if distance > furthest.1 {
            furthest = (j, distance);
        }
    }
    Some(furthest)
}

/// Nonzero entries of a row-major square matrix, by row.
fn sparse_rows(matrix: &[f64], d: usize) -> Vec<Vec<(usize, f64)>> {
    matrix
        .chunks(d)
        .map(|row| {
            let entries = row.iter().copied().enumerate();
            entries.filter(|(_, v)| *v != 0.0).collect()
        })
        .collect()
}

/// `rows * matrix`.
fn apply(rows: &[Vec<(usize, f64)>], matrix: &[f64], d: usize) -> Vec<f64> {
    let mut product = vec![0.0; d * d];
    for (row, out) in rows.iter().zip(product.chunks_mut(d)) {
        for &(k, value) in row {
            for (o, m) in out.iter_mut().zip(&matrix[k * d..(k + 1) * d]) {
                *o += value * m;
            }
        }
    }
    product
}

fn observation_row(model: &LinearGaussianStateSpace, t: usize) -> &[f64] {
    model
        .observation_rows()
        .map_or(model.observation(), |rows| &rows[t])
}

/// `model`'s initial covariance with a variance added to each of the first
/// `states` coordinates, large enough for the prior to cover the data whichever
/// one has to explain them. Adding variances widens every combination of the
/// coordinates, however correlated they are.
///
/// A coordinate's reach is its effect on the observation at time `t`, over
/// `t + 1` so that a slope's effect on a late observation does not make a
/// small slope look enough for an early one. Nothing is added to a coordinate
/// that reaches no observation.
pub(crate) fn widened_covariance(
    y: &[f64],
    model: &LinearGaussianStateSpace,
    states: usize,
) -> Vec<f64> {
    let d = model.dimension();
    let transition = sparse_rows(model.transition(), d);
    // The transition's powers, whose rows give each observation's
    // sensitivity to the initial state.
    let mut power: Vec<f64> = (0..d * d)
        .map(|i| f64::from(u8::from(i / d == i % d)))
        .collect();
    let mut reach = vec![0.0_f64; d];
    let mut spread = 0.0_f64;
    for (t, &value) in y.iter().enumerate() {
        power = apply(&transition, &power, d);
        if value.is_nan() {
            continue;
        }
        // A quarter turn of a cycle takes a coordinate through zero, which the
        // power misses by a rounding error. That grows by about an epsilon of
        // the rest of its column with each product.
        let rounding = 4.0 * d as f64 * f64::EPSILON * (t + 1) as f64;
        let mut size = vec![0.0_f64; d];
        for row in power.chunks(d) {
            for (size, p) in size.iter_mut().zip(row) {
                *size = size.max(p.abs());
            }
        }
        let mut effect = vec![0.0; d];
        for (h, row) in observation_row(model, t).iter().zip(power.chunks(d)) {
            for ((e, p), size) in effect.iter_mut().zip(row).zip(&size) {
                if p.abs() > rounding * size {
                    *e += h * p;
                }
            }
        }
        spread = spread.max((value - dot(&effect, model.initial_mean())).abs());
        for (r, e) in reach.iter_mut().zip(&effect) {
            *r = r.max(e.abs() / (t + 1) as f64);
        }
    }
    let mut covariance = model.initial_covariance().to_vec();
    for (j, &reach) in reach.iter().enumerate().take(states) {
        if reach > 0.0 {
            covariance[j * d + j] += (WIDENING * spread / reach).min(WIDEST).powi(2);
        }
    }
    covariance
}

/// The log of the probability that a standard normal is at least `z >= 0`
/// from zero, finite where the probability itself underflows.
fn log_two_sided_tail(z: f64) -> f64 {
    erfcx_nonnegative(z * FRAC_1_SQRT_2).ln() - 0.5 * z * z
}

/// The `z` whose [`log_two_sided_tail`] is the log of the mean probability.
fn distance(log_tails: &[f64]) -> f64 {
    let largest = log_tails.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = log_tails.iter().map(|v| (v - largest).exp()).sum();
    let target = largest + (sum / log_tails.len() as f64).ln();
    // The tail is at most exp(-z^2 / 2), so this starts at or above the
    // answer, and Newton's steps on a concave function descend to it.
    let mut z = (-target).max(0.0).sqrt() * SQRT_2;
    for _ in 0..50 {
        let slope = -FRAC_2_PI.sqrt() / erfcx_nonnegative(z * FRAC_1_SQRT_2);
        let next = z - (log_two_sided_tail(z) - target) / slope;
        // Not `max`, which would turn a NaN into a distance of 0.
        let next = if next < 0.0 { 0.0 } else { next };
        if (next - z).abs() <= 1e-12 * z {
            return next;
        }
        z = next;
    }
    z
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Solve `a x = b` for a positive definite `a` by elimination.
    fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
        let n = b.len();
        for i in 0..n {
            let pivot = a[i].clone();
            for j in 0..n {
                if j != i {
                    let factor = a[j][i] / pivot[i];
                    for (entry, p) in a[j].iter_mut().zip(&pivot) {
                        *entry -= factor * p;
                    }
                    b[j] -= factor * b[i];
                }
            }
        }
        (0..n).map(|i| b[i] / a[i][i]).collect()
    }

    /// The recursion against the regression of the initial state on the whole
    /// series, from the joint covariance the model's definition gives.
    #[test]
    fn the_scores_match_the_joint_gaussian() {
        let y = [1.5, f64::NAN, -2.0, 4.0, 0.5];
        let rows: Vec<Vec<f64>> = (0..5).map(|t| vec![1.0, 0.3 * f64::from(t)]).collect();
        let noise = [0.4, 1.0, 2.5, 0.7, 0.1];
        let model = LinearGaussianStateSpace::new(
            2,
            vec![1.0, 0.8, -0.2, 0.9],
            vec![1.0, 0.0],
            vec![0.0; 4],
            1.0,
            vec![0.5, -1.0],
            vec![2.0, 0.7, 0.7, 1.5],
        )
        .and_then(|m| m.with_observation_rows(rows.clone()))
        .unwrap();
        let p0 = [2.0, 0.7, 0.7, 1.5];
        let multiply = |a: &[f64], b: &[f64]| -> Vec<f64> {
            (0..4)
                .map(|i| a[i / 2 * 2] * b[i % 2] + a[i / 2 * 2 + 1] * b[2 + i % 2])
                .collect()
        };
        // Each observation's loading on x[-1] and on each innovation.
        let f = [1.0, 0.8, -0.2, 0.9];
        let loading = |t: usize, power: usize| -> Vec<f64> {
            let mut m = vec![1.0, 0.0, 0.0, 1.0];
            for _ in 0..power {
                m = multiply(&m, &f);
            }
            let h = &rows[t];
            vec![h[0] * m[0] + h[1] * m[2], h[0] * m[1] + h[1] * m[3]]
        };
        let seen: Vec<usize> = (0..5).filter(|&t| !y[t].is_nan()).collect();
        let form = |a: &[f64], m: &[f64], b: &[f64]| -> f64 {
            (0..4).map(|i| a[i / 2] * m[i] * b[i % 2]).sum()
        };
        let joint: Vec<Vec<f64>> = (seen.iter())
            .map(|&t| {
                (seen.iter())
                    .map(|&u| {
                        let mut c = form(&loading(t, t + 1), &p0, &loading(u, u + 1));
                        for s in 0..=t.min(u) {
                            let q = [0.6, 0.0, 0.0, 0.2];
                            c += form(&loading(t, t - s), &q, &loading(u, u - s));
                        }
                        c + if t == u { noise[t] } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let errors: Vec<f64> = (seen.iter())
            .map(|&t| y[t] - dot(&loading(t, t + 1), &[0.5, -1.0]))
            .collect();
        let mut filter = InitialStateFilter::new(&model, &[0, 1]).unwrap();
        let scores = filter.mean_scores(&y, &[0.6, 0.2], 3.0, |t| 3.0 / noise[t]);
        for (j, (score, information)) in scores.into_iter().enumerate() {
            let effect: Vec<f64> = seen.iter().map(|&t| loading(t, t + 1)[j]).collect();
            let weights = solve(joint.clone(), effect.clone());
            assert!((score - dot(&weights, &errors)).abs() < 1e-10);
            assert!((information * information - dot(&weights, &effect)).abs() < 1e-10);
        }
    }

    /// `y` observes a level through `rows`, without innovations.
    fn standardized(rows: &[[f64; 2]], y: &[f64], prior: [f64; 4], noise: f64) -> Vec<f64> {
        let model = LinearGaussianStateSpace::new(
            2,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![0.0; 2],
            vec![0.0; 4],
            1.0,
            vec![0.0; 2],
            prior.to_vec(),
        )
        .and_then(|m| m.with_observation_rows(rows.iter().map(|r| r.to_vec()).collect()))
        .unwrap();
        let mut filter = InitialStateFilter::new(&model, &[]).unwrap();
        let scores = filter.mean_scores(y, &[], noise, |_| 1.0);
        scores.into_iter().map(|(a, b)| ratio(a, b)).collect()
    }

    #[test]
    fn extreme_scales_keep_the_distance() {
        // The first observation fixes the first coefficient to 1e-9, whose
        // variance of 1e-18 still adds 1 to the variance of the second.
        let unit = [1.0, 0.0, 0.0, 1.0];
        let z = standardized(&[[1e9, 0.0], [1e9, 1.0]], &[0.0, 6.0], unit, 1.0);
        assert!((z[1] - 12.0_f64.sqrt()).abs() < 1e-6, "{z:?}");
        // y ~ Normal(0, 2 v), so z = y / sqrt(2 v), with v^2 out of range.
        for (v, y) in [(1e-200, 1e-99), (1e200, 1e101)] {
            let z = standardized(&[[1.0, 0.0]], &[y], unit.map(|p| p * v), v);
            assert!((z[0] - 50.0_f64.sqrt()).abs() < 1e-9, "{z:?}");
        }
        // Precise observations leave a variance of 1e-18 that the later ones
        // still have to explain.
        let level = [[1.0, 0.0]; 3];
        let z = standardized(&level[..2], &[0.0, 10.0], unit, 1e-18);
        assert!((z[0] - 5.0).abs() < 1e-9, "{z:?}");
        let z = standardized(&level, &[10.0, 0.0, -10.0], unit, 1e-18);
        assert!(z[0].abs() < 1e-6, "{z:?}");
        // No mean of either would help. The second has an effect of 1e-17,
        // less than the rounding of what the first explains of it.
        let rows = [[1.0, 0.0], [2.0, 0.0], [0.0, 1e-17]];
        let z = standardized(&rows, &[20.0, -10.0, 0.0], [1.0, 0.1, 0.1, 1.0], 1.0);
        assert!(z.iter().all(|z| z.abs() < 1e-12), "{z:?}");
    }

    #[test]
    fn widening_never_narrows_and_stays_finite() {
        // A level and slope whose sum the prior holds more tightly than either.
        let trend = LinearGaussianStateSpace::new(
            2,
            vec![1.0, 1.0, 0.0, 1.0],
            vec![1.0, 0.0],
            vec![0.0; 4],
            1.0,
            vec![0.0; 2],
            vec![100.0, -9.999_99, -9.999_99, 1.0],
        )
        .unwrap();
        let wide = widened_covariance(&[200.0, 200.0], &trend, 2);
        assert_eq!(wide[1..3], [-9.999_99; 2]);
        assert!((wide[0] - 4_000_100.0).abs() < 1e-6 && (wide[3] - 4_000_001.0).abs() < 1e-6);
        // Only the first coordinate is widened when asked for one.
        assert_eq!(widened_covariance(&[200.0, 200.0], &trend, 1)[3], 1.0);
        // A quarter turn, whose cosine is not quite 0, never brings the second
        // coordinate to the observations of every other quarter.
        let cosine = std::f64::consts::FRAC_PI_2.cos();
        let harmonic = LinearGaussianStateSpace::new(
            2,
            vec![cosine, 1.0, -1.0, cosine],
            vec![1.0, 0.0],
            vec![0.0; 4],
            1.0,
            vec![0.0; 2],
            vec![1.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let y = [f64::NAN, 5.0, f64::NAN, -5.0, f64::NAN, 5.0];
        let wide = widened_covariance(&y, &harmonic, 2);
        assert!(wide[0] > 100.0 && wide[3] == 1.0, "{wide:?}");
        // An observation that a fading state reaches by 1e-161.
        let mut y = vec![f64::NAN; 160];
        y.push(10.0);
        let fading = LinearGaussianStateSpace::new(
            1,
            vec![0.1],
            vec![1.0],
            vec![0.0],
            1.0,
            vec![0.0],
            vec![1.0],
        )
        .unwrap();
        assert!(widened_covariance(&y, &fading, 1)[0].is_finite());
    }

    #[test]
    fn a_longer_refit_decides_only_where_the_brief_one_is_past_the_threshold() {
        let model = LinearGaussianStateSpace::local_level(1.0, 1.0, 0.0, 1.0).unwrap();
        let y = [50.0, 50.0];
        let widened = widened_covariance(&y, &model, 1);
        // Little noise makes 50 a conflict, much noise does not.
        let (conflict, none) = (1.0, 1e6);
        for (brief, longer, lengths, fails) in [
            (none, conflict, vec![100], false),
            (conflict, none, vec![100, 500], false),
            (conflict, conflict, vec![100, 500], true),
        ] {
            let seen = std::cell::RefCell::new(Vec::new());
            let refit = |sweeps: Sweeps| {
                seen.borrow_mut().push(sweeps.warmup + sweeps.draws);
                Some(vec![Drawn {
                    variances: vec![1.0],
                    noise: if sweeps.draws == 80 { brief } else { longer },
                    precisions: Precisions::One,
                }])
            };
            let check = check_initial_state(&y, &model, &widened, &[0], 1, refit).unwrap();
            assert_eq!(*seen.borrow(), lengths);
            assert_eq!(check.distance > PRIOR_CONFLICT_THRESHOLD, fails);
            assert_eq!(check.estimate.is_some(), fails);
            assert_eq!(check.first_observation, fails.then_some(50.0));
        }
        let failed = check_initial_state(&y, &model, &widened, &[0], 1, |_| None);
        assert_eq!(failed, None);
    }

    #[test]
    fn a_message_takes_any_observation() {
        let mut check = InitialStateCheck {
            state: 0,
            distance: 7.0,
            prior_mean: 10.0,
            prior_sd: 1.0,
            estimate: Some(0.0),
            first_observation: Some(1e-320),
        };
        let label = |_| StateLabel::new("initial level", "initial_mean", "initial_variance");
        let message = |check: &InitialStateCheck| {
            let warning = conflict_warning(Some(check), "first observation", label);
            warning.unwrap().message
        };
        assert!(message(&check).starts_with("the first observation is 1e-320, and the data put"));
        check.first_observation = None;
        assert!(message(&check).starts_with("the data put the initial level near 0, 10 prior"));
        assert!(message(&check).contains("set initial_mean near 0 or raise initial_variance"));
    }

    #[test]
    fn the_estimate_moves_one_mean_that_reaches_the_data() {
        let check = |rows: &[[f64; 3]], prior: [f64; 9], y: &[f64]| {
            let unit = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            let model = LinearGaussianStateSpace::new(
                3,
                unit.to_vec(),
                vec![0.0; 3],
                vec![0.0; 9],
                1.0,
                vec![0.0; 3],
                prior.to_vec(),
            )
            .and_then(|m| m.with_observation_rows(rows.iter().map(|r| r.to_vec()).collect()))
            .unwrap();
            let widened = widened_covariance(y, &model, 3);
            let refit = |_| {
                Some(vec![Drawn {
                    variances: vec![],
                    noise: 1.0,
                    precisions: Precisions::One,
                }])
            };
            check_initial_state(y, &model, &widened, &[], 3, refit).unwrap()
        };
        // A level of 51 and a slope of -21 fit best together. With the slope's
        // prior as it is, generalized least squares puts the level at 30.
        let unit = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let level = check(&[[1.0, 1.0, 0.0], [1.0, 2.0, 0.0]], unit, &[30.0, 9.0]);
        assert_eq!(level.state, 0);
        assert!((level.distance - 300f64.sqrt()).abs() < 1e-9, "{level:?}");
        assert!((level.estimate.unwrap() - 30.0).abs() < 1e-9, "{level:?}");
        // The third coefficient reaches nothing. Its correlation with the
        // others puts it 5 out, but no mean of it would change the data.
        let prior = [1.0, 0.0, 0.5, 0.0, 1.0, 0.5, 0.5, 0.5, 1.0];
        let unseen = check(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], prior, &[5.0, 5.0]);
        assert!(unseen.state < 2, "{unseen:?}");
        assert!(
            (unseen.distance - 12.5f64.sqrt()).abs() < 1e-9,
            "{unseen:?}"
        );
    }

    #[test]
    fn the_estimate_maximizes_the_mean_log_likelihood_of_the_draws() {
        // Two unit normal coefficients; the noise decides what the second
        // observation says of the first.
        let (rows, y) = ([vec![1.0, 1.0], vec![0.2, 0.0]], [1.0, 50.0]);
        let unit = vec![1.0, 0.0, 0.0, 1.0];
        let zeros = vec![0.0; 2];
        let model = LinearGaussianStateSpace::new(
            2,
            unit.clone(),
            zeros.clone(),
            vec![0.0; 4],
            1.0,
            zeros,
            unit,
        )
        .and_then(|m| m.with_observation_rows(rows.to_vec()))
        .unwrap();
        let widened = widened_covariance(&y, &model, 2);
        let noises = [0.5, 1.0, 3.0];
        let draw = |noise| Drawn {
            variances: vec![],
            noise,
            precisions: Precisions::One,
        };
        let refit = |_| Some(noises.map(draw).into());
        let check = check_initial_state(&y, &model, &widened, &[], 2, refit).unwrap();
        assert_eq!(check.state, 0);
        let (mut score, mut information) = (0.0, 0.0);
        for noise in noises {
            let covariance = vec![vec![2.0 + noise, 0.2], vec![0.2, 0.04 + noise]];
            let weights = solve(covariance, vec![1.0, 0.2]);
            score += dot(&weights, &y);
            information += dot(&weights, &[1.0, 0.2]);
        }
        let best = score / information;
        assert!(
            (check.estimate.unwrap() - best).abs() < 1e-9,
            "{check:?} {best}"
        );
    }

    #[test]
    fn the_distance_is_the_quantile_of_the_mean_tail_probability() {
        for z in [0.0, 1e-3, 1.0, 4.0, 40.0, 1e6, 1.4e154] {
            let same = distance(&[log_two_sided_tail(z); 3]);
            assert!((same - z).abs() <= 1e-9 * z.max(1.0), "{z}: {same}");
        }
        // P(|Z| >= 1.959964) = 0.05 and P(|Z| >= 2.575829) = 0.01, whose mean
        // is P(|Z| >= 2.170090).
        let mixed = distance(&[1.959_963_985, 2.575_829_304].map(log_two_sided_tail));
        assert!((mixed - 2.170_090_378).abs() < 1e-6, "{mixed}");
        // Past the range of a square there is no answer, rather than 0.
        assert!(!distance(&[log_two_sided_tail(1e200)]).is_finite());
    }

    #[test]
    fn numbers_in_messages_are_plain_and_as_fine_as_the_prior() {
        for (value, scale, text) in [
            (200.3, 10.0, "200"),
            (199.987, 1.0, "200"),
            (1_000_050.0, 10.0, "1000050"),
            (1005.04, 0.1, "1005"),
            (1005.06, 0.1, "1005.1"),
            (-0.2, 1.0, "0"),
            (0.012_345, 0.002, "0.012"),
            (3.000_4e16, 1e14, "3e16"),
            (2.04e-9, 3e-10, "2e-9"),
        ] {
            assert_eq!(plain(round_to(value, scale)), text);
        }
        assert_eq!(plain(0.1), "0.1");
    }
}
