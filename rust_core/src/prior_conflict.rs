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
//! z[j] = (E[x[-1, j] | y] - prior mean) / sd(E[x[-1, j] | y])
//! ```
//!
//! for each coordinate `j` of the initial state, where the standard deviation
//! is over series drawn from the model. At the variances that generated the
//! data `z[j]` is exactly standard normal. The reported distance is the normal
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
    /// Whether the prior ties the coordinate to other initial states, whose
    /// means then have to move with its own.
    pub correlated: bool,
    /// Where the data put the coordinate when its prior is widened, for a
    /// distance past the threshold.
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

    /// Coefficient `index` of an exog regression.
    pub(crate) fn coefficient(index: usize) -> Self {
        Self::new(
            &format!("coefficient[{index}]"),
            &format!("coefficient_prior.mean[{index}]"),
            &format!("coefficient_prior.covariance[{index}][{index}]"),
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
    let caveat = match (check.correlated, caveat) {
        (true, "") => ", along with the initial means its prior is correlated with,",
        _ => caveat,
    };
    let prior_mean = plain(check.prior_mean);
    let sds = (estimate - check.prior_mean).abs() / check.prior_sd;
    let sds = plain(six_digits(sds).round());
    let estimate = plain(round_to(estimate, check.prior_sd));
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
             can be wrong while R-hat looks fine (distance {:.1}, above the \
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
        draws = refit(LONGER)?;
        (state, distance) = furthest(&draws)?;
    }
    let prior_mean = model.initial_mean()[state];
    let mut check = InitialStateCheck {
        state,
        distance,
        prior_mean,
        prior_sd: own[entry(state)].sqrt(),
        correlated: (0..states).any(|k| k != state && own[entry(state) - state + k] != 0.0),
        estimate: None,
        first_observation: None,
    };
    if distance > PRIOR_CONFLICT_THRESHOLD {
        let free = model.clone().with_initial_covariance(widened.to_vec());
        let mut filter = InitialStateFilter::new(&free, inferred).ok()?;
        let shifts = draws
            .iter()
            .map(|draw| shift(y, draw, &mut filter)[state].0);
        let estimate = prior_mean + shifts.sum::<f64>() / draws.len() as f64;
        check.estimate = Some(estimate).filter(|v| v.is_finite());
        check.estimate?;
        check.first_observation = y.iter().copied().find(|v| !v.is_nan());
    }
    Some(check)
}

fn shift(y: &[f64], draw: &Drawn, filter: &mut InitialStateFilter) -> Vec<(f64, f64)> {
    filter.shift(y, &draw.variances, draw.noise, |t| draw.precision(t))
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
        let shift = shift(y, draw, filter);
        for (tails, &j) in log_tails.iter_mut().zip(candidates) {
            let (shift, sd) = shift[j];
            // Data that do not inform a coordinate leave it at its prior.
            let z = if sd == 0.0 { 0.0 } else { shift.abs() / sd };
            tails.push(log_two_sided_tail(z));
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
/// small slope look enough for an early one.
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
        let mut effect = vec![0.0; d];
        for (h, row) in observation_row(model, t).iter().zip(power.chunks(d)) {
            for (e, p) in effect.iter_mut().zip(row) {
                *e += h * p;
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
    fn the_shift_and_its_variance_match_the_joint_gaussian() {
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
        let shift = filter.shift(&y, &[0.6, 0.2], 3.0, |t| 3.0 / noise[t]);
        for (j, (actual, sd)) in shift.into_iter().enumerate() {
            let cross: Vec<f64> = (seen.iter())
                .map(|&t| {
                    let a = loading(t, t + 1);
                    p0[j * 2] * a[0] + p0[j * 2 + 1] * a[1]
                })
                .collect();
            let weights = solve(joint.clone(), cross.clone());
            assert!((actual - dot(&weights, &errors)).abs() < 1e-10);
            assert!((sd * sd - dot(&weights, &cross)).abs() < 1e-10);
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
        let shift = filter.shift(y, &[], noise, |_| 1.0);
        let z = |(shift, sd)| if sd == 0.0 { 0.0 } else { shift / sd };
        shift.into_iter().map(z).collect()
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
        // The second coefficient is independent of both observations.
        let rows = [[1.0, -0.5]; 2];
        let z = standardized(&rows, &[0.0, 8.0], [1.0, 0.5, 0.5, 1.0], 1.0);
        assert!((z[0] - 3.577_708_764).abs() < 1e-8 && z[1] == 0.0, "{z:?}");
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
            correlated: false,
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
        check.correlated = true;
        let advice = "set initial_mean near 0, along with the initial means its prior is \
                      correlated with, or raise";
        assert!(message(&check).contains(advice));
    }

    #[test]
    fn correlated_and_unobserved_coordinates() {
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
        // A level and a slope, whose means only fit together: at 0 the slope
        // is 4.49 out, and moving its mean alone makes that worse.
        let tied = [1.0, -0.9, 0.0, -0.9, 1.0, 0.0, 0.0, 0.0, 1.0];
        let rows = [[1.0, 1.0, 0.0], [1.0, 2.0, 0.0]];
        let tied = check(&rows, tied, &[30.0, 9.0]);
        assert_eq!((tied.state, tied.correlated), (1, true));
        assert!((tied.distance - 4.492).abs() < 1e-3, "{tied:?}");
        let free = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert!(!check(&rows, free, &[30.0, 9.0]).correlated);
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
