//! A Gaussian approximation of one component's posterior, and the exact
//! correction for it, for the elliptical slice sampler in the parent module.
//!
//! In unit-scale coordinates the component's linear predictor is
//!
//! ```text
//! eta[g][t] = x[g][t] . (m + a p + s d[g]) + h w[t] + q v[g][t]
//! ```
//!
//! with `x` including the intercept, `m` the prior mean, `p` and `d[g]`
//! standard normal and `w` and `v[g]` random walks with unit innovations
//! started at zero; `a`, `s`, `h` and `q` are the model's fixed scales.
//! Replacing every log likelihood term by a quadratic with the same slope at
//! the posterior mode turns it into a Gaussian pseudo-observation, a `target`
//! with precision `curvature`, so prior times quadratics is a Gaussian with
//! that mode.
//! It factors into `(p, w)` and, given those, an independent `(d[g], v[g])` for
//! each group, whose walk has a tridiagonal precision.
//!
//! [`Approximation`] maps independent standard normals to that Gaussian. The
//! map is affine, so a density in the normals differs from one in the latent
//! coordinates by a constant, and the prior cancels from the ratio of the
//! posterior to the approximation. What is left is each term minus its
//! quadratic, [`Approximation::log_ratio`]. Sampling the normals with that
//! ratio as the likelihood targets the exact posterior, however rough the
//! approximation is; a good one only makes the ratio flat. The approximation
//! depends on the data alone and a chain never changes it.
use super::{Family, PanelLikelihood, Steps, MAX_MAGNITUDE};
use crate::forecast_common::{cholesky, solve_lower, standard_normal};
use crate::numerics::{softplus, stable_sigmoid};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Most work, in units of one multiplication of a dense factorization, to spend
/// at each step of the search for the mode: a factor with 1500 rows.
const MAX_FACTOR_WORK: f64 = 1500.0 * 1500.0 * 1500.0;
/// Linear predictors past this do not resolve the small steps from the center
/// that the ratio is computed from.
const MAX_CENTER: f64 = 1e9;
/// Least share of its curvature at the mode that a widened quadratic keeps. It
/// keeps the targets finite. With a predictor of 1e6, a share of 1e-3 still
/// holds a slope that only a zero count informs to a tenth of its range.
const MIN_CURVATURE: f64 = 1e-10;

/// The part of an observation's log likelihood that depends on `eta`.
#[derive(Clone, Copy, Debug)]
enum Term {
    /// A missing or uninformative observation: zero.
    None,
    /// `-weight (value - eta)^2 / 2`.
    Normal { value: f64, weight: f64 },
    /// `value eta - exp(eta + offset)`.
    Poisson { value: f64, offset: f64 },
    /// `value eta - (value + failures) softplus(eta + offset)`: a Bernoulli
    /// logit, or a negative binomial with `failures` its dispersion and `offset`
    /// the log of exposure over dispersion.
    Binomial {
        value: f64,
        failures: f64,
        offset: f64,
    },
}

impl Term {
    /// Whether the term is not its own expansion.
    fn is_curved(self) -> bool {
        matches!(self, Term::Poisson { .. } | Term::Binomial { .. })
    }
    fn log_likelihood(self, eta: f64) -> f64 {
        match self {
            Term::None => 0.0,
            Term::Normal { value, weight } => -0.5 * weight * (value - eta).powi(2),
            Term::Poisson { value, offset } => value * eta - (eta + offset).exp(),
            Term::Binomial {
                value,
                failures,
                offset,
            } => value * eta - (value + failures) * softplus(eta + offset),
        }
    }
    /// Where the search for the mode starts: near the observation itself.
    fn start(self, prior_mean: f64) -> f64 {
        match self {
            Term::None => prior_mean,
            Term::Normal { value, .. } => value,
            Term::Poisson { value, offset } => (value + 0.5).ln() - offset,
            Term::Binomial {
                value,
                failures,
                offset,
            } => ((value + 0.5) / (failures + 0.5)).ln() - offset,
        }
    }
    /// This term's tangent and curvature at `center`.
    fn expand(self, center: f64) -> Expansion {
        let (gradient, curvature, rate) = match self {
            Term::None => (0.0, 0.0, 0.0),
            Term::Normal { value, weight } => (weight * (value - center), weight, 0.0),
            Term::Poisson { value, offset } => {
                let mean = (center + offset).exp();
                (value - mean, mean, mean)
            }
            Term::Binomial {
                value,
                failures,
                offset,
            } => {
                let success = stable_sigmoid(center + offset);
                let failure = stable_sigmoid(-center - offset);
                let curvature = (value + failures) * success * failure;
                let gradient = value * failure - failures * success;
                (gradient, curvature, success.min(failure))
            }
        };
        Expansion {
            center,
            gradient,
            curvature,
            rate,
        }
    }
    /// This term `step` from the center less its tangent there. Large counts
    /// multiply a difference of nearly equal numbers here, so each form is used
    /// only where it keeps its digits, and none overflows before the term does.
    fn beyond_tangent(self, at: &Expansion, step: f64) -> f64 {
        match self {
            Term::None => 0.0,
            Term::Normal { weight, .. } => -0.5 * weight * step * step,
            Term::Poisson { offset, .. } => {
                if step < 1.0 {
                    -at.rate * (step.exp_m1() - step)
                } else {
                    at.rate + at.rate * step - (at.center + offset + step).exp()
                }
            }
            Term::Binomial {
                value,
                failures,
                offset,
            } => {
                // `softplus(x) = x + softplus(-x)`, and a line has no part
                // beyond its tangent, so take the side with the small values.
                let logit = at.center + offset;
                let step = if logit > 0.0 { -step } else { step };
                let excess = if step.abs() < 1.0 {
                    (at.rate * step.exp_m1()).ln_1p() - at.rate * step
                } else {
                    let logit = -logit.abs();
                    softplus(logit + step) - softplus(logit) - at.rate * step
                };
                -(value + failures) * excess
            }
        }
    }
}

/// A term near `center`, approximated by the quadratic with the same gradient
/// there and curvature `-curvature`.
#[derive(Clone, Copy, Debug)]
struct Expansion {
    center: f64,
    gradient: f64,
    curvature: f64,
    /// The Poisson mean, or the smaller of the binomial's two probabilities.
    rate: f64,
}

impl Expansion {
    /// Where the quadratic peaks: a pseudo-observation of the predictor, with
    /// the curvature as its precision.
    fn target(&self) -> f64 {
        if self.gradient == 0.0 {
            self.center
        } else {
            self.center + self.gradient / self.curvature
        }
    }
}

/// One group's `(d, v)` given `(p, w)`.
struct Group {
    /// Reciprocal pivots of the walk's tridiagonal precision, and their roots.
    pivots: Vec<f64>,
    deviations: Vec<f64>,
    /// Row `t` is column `t` of `(I + s^2 X'KX)^-1 X'K`, with `K` the
    /// precision of the targets given `(p, w, d)`.
    gain: Vec<f64>,
    /// Lower Cholesky factor of `I + s^2 X'KX`, the precision of `d`.
    factor: Vec<f64>,
}

pub(super) struct Approximation {
    groups: usize,
    times: usize,
    /// Coefficients per group, including the intercept.
    k: usize,
    initial_mean: f64,
    coefficient_sd: f64,
    group_sd: f64,
    process_sd: f64,
    shared_sd: f64,
    /// `[group * times + time][coefficient]`, flattened.
    design: Vec<f64>,
    terms: Vec<Term>,
    expansions: Vec<Expansion>,
    /// The expansions' pseudo-observations.
    targets: Vec<f64>,
    group: Vec<Group>,
    /// Mean and lower Cholesky factor of the precision of `(p, w)`, or of `p`
    /// alone without a shared walk.
    top_mean: Vec<f64>,
    top_factor: Vec<f64>,
}

/// The latent coordinates in their natural units, and the linear predictor.
#[derive(Clone)]
pub(super) struct Latent {
    pub population: Vec<f64>,
    pub shared: Vec<f64>,
    /// `[group][coefficient]`, flattened.
    pub coefficients: Vec<f64>,
    /// Shared plus own walk, `[group][time]`, flattened, as is `eta`.
    pub states: Vec<f64>,
    pub eta: Vec<f64>,
}

impl Approximation {
    /// Approximate `component` of `panel`'s posterior at its mode, or give the
    /// steps to take instead when the search does not get there or the system
    /// is too large or its numbers too far apart to factor.
    pub(super) fn new(panel: &PanelLikelihood, component: usize) -> Result<Self, Steps> {
        let (layout, cfg) = (panel.layout, panel.config);
        let (groups, times, k) = (layout.groups, layout.times, layout.k);
        let shared = if cfg.shared_process_sd > 0.0 {
            times
        } else {
            0
        };
        let cube = |rows: usize| (rows as f64).powi(3);
        // Measured in the same units: a walk solve per period and predictor,
        // and a pair of predictors per period.
        let solves = 30.0 * (groups * k) as f64 * (shared as f64).powi(2);
        let products = 5.0 * (groups * times) as f64 * (k as f64).powi(2);
        if groups as f64 * cube(k) + cube(k + shared) + solves + products > MAX_FACTOR_WORK {
            return Err(Steps::PriorTooLarge);
        }
        let pooling = if cfg.group_sd > 0.0 {
            cfg.coefficient_sd / cfg.group_sd
        } else {
            0.0
        };
        // A hurdle's occurrence has its own prior mean. It has no noise scale,
        // and neither have counts.
        let initial_mean = if component == 1 {
            cfg.occurrence_initial_mean
        } else {
            cfg.initial_mean
        };
        let observation_sd = match cfg.family {
            Family::Gaussian => cfg.observation_sd,
            Family::HurdleLogNormal if component == 0 => cfg.observation_sd,
            _ => 1.0,
        };
        let scales = [
            initial_mean,
            cfg.coefficient_sd,
            cfg.group_sd,
            cfg.process_sd,
            cfg.shared_process_sd,
            observation_sd,
            1.0 / observation_sd,
            pooling,
        ];
        let mut design = Vec::with_capacity(groups * times * k);
        let mut terms = Vec::with_capacity(groups * times);
        for g in 0..groups {
            for t in 0..times {
                let exposure = panel.exposure.map_or(1.0, |e| e[g][t]);
                terms.push(term(panel.y[g][t], exposure, component, panel));
                design.push(1.0);
                match panel.exog {
                    // Nothing depends on the predictors here.
                    Some(_) if matches!(terms.last(), Some(Term::None)) => {
                        design.resize(design.len() + k - 1, 0.0);
                    }
                    Some(x) => design.extend_from_slice(&x[g][t]),
                    None => {}
                }
            }
        }
        if !scales.iter().all(|x| x.abs() < MAX_MAGNITUDE) {
            return Err(Steps::PriorNoApproximation);
        }
        let expansions = (terms.iter())
            .map(|term| term.expand(term.start(initial_mean)))
            .collect();
        let mut approximation = Self {
            groups,
            times,
            k,
            initial_mean,
            coefficient_sd: cfg.coefficient_sd,
            group_sd: cfg.group_sd,
            process_sd: cfg.process_sd,
            shared_sd: cfg.shared_process_sd,
            design,
            terms,
            expansions,
            targets: Vec::new(),
            group: Vec::new(),
            top_mean: Vec::new(),
            top_factor: Vec::new(),
        };
        if approximation.find_mode() && approximation.widen() && approximation.is_accurate() {
            Ok(approximation)
        } else {
            Err(Steps::PriorNoApproximation)
        }
    }

    /// Whether prior times quadratics is, up to a constant, the standard normal
    /// density of the coordinates the map reads. Rounding breaks that when the
    /// precisions span too many orders of magnitude, and the correction would
    /// then be for a different Gaussian than the one the chains use.
    fn is_accurate(&mut self) -> bool {
        let far = |(term, e): (&Term, &Expansion)| term.is_curved() && e.center.abs() > MAX_CENTER;
        if self.terms.iter().zip(&self.expansions).any(far) {
            return false;
        }
        let (peak, peak_eta) = self.unit_scale(&vec![0.0; self.coordinates()]);
        let draws: Vec<_> = (0..4u64)
            .map(|seed| {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let mut z = vec![0.0; self.coordinates()];
                for (_, range) in self.blocks() {
                    z[range].fill_with(|| standard_normal(&mut rng));
                }
                let mapped = self.unit_scale(&z);
                (z, mapped)
            })
            .collect();
        // Without its constant parts the map gives the steps from the peak to
        // more digits. The full map has to agree with them to a small part of
        // a posterior standard deviation.
        let constants = (
            self.targets.clone(),
            self.top_mean.clone(),
            self.initial_mean,
        );
        self.targets.fill(0.0);
        self.top_mean.fill(0.0);
        self.initial_mean = 0.0;
        let accurate = draws.iter().all(|(z, (mapped, mapped_eta))| {
            let (point, eta) = self.unit_scale(z);
            let mut slope = -self.prior_product(&point, &peak);
            let mut square = self.prior_product(&point, &point);
            let lost: Vec<f64> = (mapped.iter().zip(&peak).zip(&point))
                .map(|((mapped, peak), step)| mapped - peak - step)
                .collect();
            let mut rounding = self.prior_product(&lost, &lost);
            for (cell, e) in self.expansions.iter().enumerate() {
                let (step, peak) = (eta[cell], peak_eta[cell]);
                slope += (e.gradient - e.curvature * (peak - e.center)) * step;
                square += e.curvature * step * step;
                rounding += e.curvature * (mapped_eta[cell] - peak - step).powi(2);
            }
            slope.abs() < 1e-3 && (square - dot(z, z)).abs() < 1e-3 && rounding < 1e-6
        });
        (self.targets, self.top_mean, self.initial_mean) = constants;
        accurate
    }

    /// Lower each quadratic's curvature to the term's smallest within one
    /// approximate posterior standard deviation of the mode, keeping its slope
    /// there. Zero counts carry no information about how low a rate is, so the
    /// curvature at the mode would give the approximation a lighter tail than
    /// the posterior, and a chain that got into that tail would leave it
    /// slowly. Where the data are informative this changes little.
    fn widen(&mut self) -> bool {
        if self.is_exact() {
            return true;
        }
        let variances = self.predictor_variances();
        for ((term, e), variance) in (self.terms.iter().zip(&mut self.expansions)).zip(variances) {
            let reach = variance.sqrt();
            e.curvature = (term.expand(e.center - reach).curvature)
                .min(term.expand(e.center + reach).curvature)
                .clamp(MIN_CURVATURE * e.curvature, e.curvature);
        }
        self.factor()
    }

    /// Variance of each linear predictor under the approximation: the squared
    /// change in it for every coordinate of the map, in closed form for the
    /// groups' own walks.
    fn predictor_variances(&self) -> Vec<f64> {
        let (k, times, width) = (self.k, self.times, self.k + self.times);
        let mut z = vec![0.0; self.coordinates()];
        let mut latent = self.latent();
        self.decode(&z, &mut latent);
        let mean = latent.eta.clone();
        let mut variances = vec![0.0; mean.len()];
        let shared = (0..self.top_mean.len()).map(|j| vec![j]);
        let own = (0..k).map(|j| (1..=self.groups).map(|slot| slot * width + j).collect());
        for coordinates in shared.chain(own) {
            coordinates.iter().for_each(|&i| z[i] = 1.0);
            self.decode(&z, &mut latent);
            coordinates.iter().for_each(|&i| z[i] = 0.0);
            for ((variance, eta), mean) in variances.iter_mut().zip(&latent.eta).zip(&mean) {
                *variance += (eta - mean).powi(2);
            }
        }
        for (group, variances) in self.group.iter().zip(variances.chunks_mut(times)) {
            let mut next = 0.0;
            for (variance, pivot) in variances.iter_mut().zip(&group.pivots).rev() {
                next = pivot + pivot * pivot * next;
                *variance += self.process_sd * self.process_sd * next;
            }
        }
        variances
    }

    /// Newton's method on the log posterior, halving a step that lowers it.
    /// Returns true with every term expanded at the mode.
    fn find_mode(&mut self) -> bool {
        if self.is_exact() {
            return self.factor();
        }
        let origin = vec![0.0; self.coordinates()];
        let mut best: Option<(Vec<f64>, Vec<f64>, f64)> = None;
        for _ in 0..200 {
            if !self.factor() {
                return false;
            }
            let (mut point, mut eta) = self.unit_scale(&origin);
            let mut objective = self.log_posterior(&point, &eta);
            // The first quadratics are centered at the observations, and a
            // rate can overflow at their joint peak.
            let restart = best.is_none() && !objective.is_finite();
            if let Some((old_point, old_eta, old_objective)) = &best {
                let floor = old_objective - 1e-10 * old_objective.abs().max(1.0);
                let mut halvings = 0;
                while objective.is_nan() || objective < floor {
                    if halvings == 40 {
                        return false;
                    }
                    halvings += 1;
                    for (new, old) in point.iter_mut().zip(old_point) {
                        *new = 0.5 * (*new + old);
                    }
                    for (new, old) in eta.iter_mut().zip(old_eta) {
                        *new = 0.5 * (*new + old);
                    }
                    objective = self.log_posterior(&point, &eta);
                }
            }
            if restart {
                // From the prior mean a step that overflows can be halved.
                point = origin.clone();
                eta = vec![self.initial_mean; self.terms.len()];
                objective = self.log_posterior(&point, &eta);
            }
            if !objective.is_finite() {
                return false;
            }
            // The predictors have to settle, not just the density: below a
            // zero count it is nearly flat, and the curvature still falls by a
            // factor of e per unit there.
            let settled = |(e, eta): (&Expansion, &f64)| (eta - e.center).abs() < 1e-4;
            if !restart && self.expansions.iter().zip(&eta).all(settled) {
                return true;
            }
            for ((term, e), &eta) in self.terms.iter().zip(&mut self.expansions).zip(&eta) {
                *e = term.expand(eta);
            }
            best = Some((point, eta, objective));
        }
        false
    }

    pub(super) fn groups(&self) -> usize {
        self.groups
    }

    /// Independent standard normals the map reads: `(p, w)`, then `(d, v)` for
    /// each group. `w` is unused without a shared walk.
    pub(super) fn coordinates(&self) -> usize {
        (self.groups + 1) * (self.k + self.times)
    }

    /// The coordinates that matter, block by block: `(p, w)`, then each group.
    pub(super) fn blocks(&self) -> Vec<(Option<usize>, std::ops::Range<usize>)> {
        let width = self.k + self.times;
        let mut blocks = vec![(None, 0..self.top_mean.len())];
        for g in 0..self.groups {
            let start = (g + 1) * width + if self.group_sd > 0.0 { 0 } else { self.k };
            let end = (g + 1) * width + self.k + if self.process_sd > 0.0 { self.times } else { 0 };
            if start < end {
                blocks.push((Some(g), start..end));
            }
        }
        blocks
    }

    /// Whether the approximation is the posterior.
    pub(super) fn is_exact(&self) -> bool {
        !self.terms.iter().any(|term| term.is_curved())
    }

    /// Log ratio of group `g`'s likelihood to its quadratics at `latent`, up to
    /// a constant.
    pub(super) fn log_ratio(&self, g: usize, latent: &Latent) -> f64 {
        (g * self.times..(g + 1) * self.times)
            .filter(|&cell| self.terms[cell].is_curved())
            .map(|cell| {
                let expansion = &self.expansions[cell];
                let step = latent.eta[cell] - expansion.center;
                self.terms[cell].beyond_tangent(expansion, step)
                    + 0.5 * expansion.curvature * step * step
            })
            .sum()
    }

    fn row(&self, cell: usize) -> &[f64] {
        &self.design[cell * self.k..(cell + 1) * self.k]
    }

    /// Precision of unit walk coordinate `t`, whose neighbors enter as -1.
    fn walk_precision(&self, t: usize) -> f64 {
        if t + 1 == self.times {
            1.0
        } else {
            2.0
        }
    }

    /// Factor the Gaussian the expansions define; false when it is not
    /// representable.
    fn factor(&mut self) -> bool {
        let (k, times) = (self.k, self.times);
        self.targets = self.expansions.iter().map(Expansion::target).collect();
        if !self.targets.iter().all(|x| x.is_finite()) {
            return false;
        }
        let shared = self.shared_sd > 0.0;
        let n = k + if shared { times } else { 0 };
        let mut precision = vec![0.0; n * n];
        for j in 0..k {
            precision[j * n + j] = 1.0;
        }
        if shared {
            for t in 0..times {
                let i = k + t;
                precision[i * n + i] = self.walk_precision(t);
                if t > 0 {
                    precision[i * n + i - 1] = -1.0;
                }
            }
        }
        let mut linear = vec![0.0; n];
        self.group.clear();
        for g in 0..self.groups {
            let Some(group) = self.factor_group(g, n, &mut precision, &mut linear) else {
                return false;
            };
            self.group.push(group);
        }
        let Ok(factor) = cholesky(&precision, n) else {
            return false;
        };
        let mut mean = solve_lower(&factor, n, &linear);
        solve_transpose(&factor, n, &mut mean);
        self.top_mean = mean;
        self.top_factor = factor;
        self.top_mean.iter().all(|x| x.is_finite())
    }

    /// Factor group `g` given `(p, w)`, and add what it says about them to
    /// the lower triangle of their `n x n` precision and to its linear term.
    fn factor_group(
        &self,
        g: usize,
        n: usize,
        precision: &mut [f64],
        linear: &mut [f64],
    ) -> Option<Group> {
        let (k, times, first) = (self.k, self.times, g * self.times);
        let cells = &self.expansions[first..first + times];
        let targets = &self.targets[first..first + times];
        let (s, q) = (self.group_sd, self.process_sd);
        let mut pivots = Vec::with_capacity(times);
        let mut previous = 0.0;
        for (t, cell) in cells.iter().enumerate() {
            previous = 1.0 / (self.walk_precision(t) + q * q * cell.curvature - previous);
            pivots.push(previous);
        }
        // `K r`: the targets' precision given `(p, w, d)`, with the walk
        // integrated out, times a residual.
        let mut walk = vec![0.0; times];
        let mut weigh = |residual: &dyn Fn(usize) -> f64, out: &mut dyn FnMut(usize, f64)| {
            let mut carry = 0.0;
            for t in 0..times {
                carry = pivots[t] * (carry - q * cells[t].curvature * residual(t));
                walk[t] = carry;
            }
            let mut next = 0.0;
            for t in (0..times).rev() {
                next = walk[t] + pivots[t] * next;
                out(t, cells[t].curvature * (residual(t) + q * next));
            }
        };
        let mut weighed = vec![0.0; times * k];
        for j in 0..k {
            weigh(&|t| self.row(first + t)[j], &mut |t, value| {
                weighed[t * k + j] = value;
            });
        }
        let mut coefficient_precision = vec![0.0; k * k];
        for t in 0..times {
            for (i, x) in self.row(first + t).iter().enumerate() {
                for j in 0..k {
                    coefficient_precision[i * k + j] += s * s * x * weighed[t * k + j];
                }
            }
        }
        for i in 0..k {
            coefficient_precision[i * k + i] += 1.0;
        }
        let factor = cholesky(&coefficient_precision, k).ok()?;
        let mut gain = Vec::with_capacity(times * k);
        for t in 0..times {
            let mut row = solve_lower(&factor, k, &weighed[t * k..(t + 1) * k]);
            solve_transpose(&factor, k, &mut row);
            gain.extend_from_slice(&row);
        }
        // With `d` integrated out as well the precision of the targets is
        // `K - s^2 K X gain'`, and `X'` times it is `gain'`.
        let (a, h) = (self.coefficient_sd, self.shared_sd);
        let residual = |t: usize| targets[t] - self.initial_mean;
        for t in 0..times {
            let r = residual(t);
            for (i, x) in self.row(first + t).iter().enumerate() {
                linear[i] += a * gain[t * k + i] * r;
                for j in 0..=i {
                    precision[i * n + j] += a * a * x * gain[t * k + j];
                }
                if n > k {
                    precision[(k + t) * n + i] += a * h * gain[t * k + i];
                }
            }
        }
        if n > k {
            for t in 0..times {
                weigh(&|i| if i == t { 1.0 } else { 0.0 }, &mut |i, value| {
                    if i <= t {
                        let explained: f64 =
                            (0..k).map(|j| weighed[t * k + j] * gain[i * k + j]).sum();
                        precision[(k + t) * n + k + i] += h * h * (value - s * s * explained);
                    }
                });
            }
            let mut projected = vec![0.0; k];
            for t in 0..times {
                for j in 0..k {
                    projected[j] += gain[t * k + j] * residual(t);
                }
            }
            weigh(&residual, &mut |t, value| {
                let explained: f64 = (0..k).map(|j| weighed[t * k + j] * projected[j]).sum();
                linear[k + t] += h * (value - s * s * explained);
            });
        }
        let deviations = pivots.iter().map(|p| p.sqrt()).collect();
        Some(Group {
            pivots,
            deviations,
            gain,
            factor,
        })
    }

    pub(super) fn latent(&self) -> Latent {
        Latent {
            population: vec![0.0; self.k],
            shared: vec![0.0; self.times],
            coefficients: vec![0.0; self.groups * self.k],
            states: vec![0.0; self.groups * self.times],
            eta: vec![0.0; self.groups * self.times],
        }
    }

    /// Map all of `z`.
    pub(super) fn decode(&self, z: &[f64], latent: &mut Latent) {
        self.decode_top(z, latent);
        for g in 0..self.groups {
            self.decode_group(z, g, latent);
        }
    }

    /// Map the first block of `z` to `(p, w)`.
    fn top(&self, z: &[f64]) -> Vec<f64> {
        let n = self.top_mean.len();
        let mut top = z[..n].to_vec();
        solve_transpose(&self.top_factor, n, &mut top);
        for (value, mean) in top.iter_mut().zip(&self.top_mean) {
            *value += mean;
        }
        top
    }

    /// Map the first block of `z` to the population coefficients and the
    /// shared walk.
    pub(super) fn decode_top(&self, z: &[f64], latent: &mut Latent) {
        let top = self.top(z);
        for (j, value) in latent.population.iter_mut().enumerate() {
            let mean = if j == 0 { self.initial_mean } else { 0.0 };
            *value = mean + self.coefficient_sd * top[j];
        }
        for (value, top) in latent.shared.iter_mut().zip(&top[self.k..]) {
            *value = self.shared_sd * top;
        }
    }

    /// Mean of group `g`'s `d` given the first block.
    fn deviation_mean(&self, g: usize, population: &[f64], shared: &[f64]) -> Vec<f64> {
        let first = g * self.times;
        let mut mean = vec![0.0; self.k];
        for (t, gain) in self.group[g].gain.chunks(self.k).enumerate() {
            let fitted = dot(self.row(first + t), population) + shared[t];
            let residual = self.group_sd * (self.targets[first + t] - fitted);
            for (mean, gain) in mean.iter_mut().zip(gain) {
                *mean += gain * residual;
            }
        }
        mean
    }

    /// Draw the population coefficients from their exact Gaussian conditional
    /// given every group's coefficients, and move `z` to where it maps to the
    /// new point. Everything the likelihood reads stays where it is, so this
    /// changes no ratio. With many groups the ratios of all of them together
    /// hold the first block's own update to short steps; this one is not
    /// affected.
    pub(super) fn redraw_population(
        &self,
        z: &mut [f64],
        latent: &mut Latent,
        rng: &mut ChaCha8Rng,
    ) {
        let (k, n) = (self.k, self.top_mean.len());
        let (a, s) = (self.coefficient_sd, self.group_sd);
        if s == 0.0 {
            return;
        }
        let ratio = a / s;
        let precision = 1.0 + self.groups as f64 * ratio * ratio;
        let mut top = vec![0.0; n];
        for j in 0..k {
            let prior_mean = if j == 0 { self.initial_mean } else { 0.0 };
            let sum: f64 = (latent.coefficients.chunks(k))
                .map(|beta| (beta[j] - prior_mean) / s)
                .sum();
            let p = ratio * sum / precision + standard_normal(rng) / precision.sqrt();
            latent.population[j] = prior_mean + a * p;
            top[j] = p - self.top_mean[j];
        }
        let shared = latent.shared.iter().zip(&self.top_mean[k..]);
        for (top, (state, mean)) in top[k..].iter_mut().zip(shared) {
            *top = state / self.shared_sd - mean;
        }
        multiply_transpose(&self.top_factor, n, &top, &mut z[..n]);
        for (g, beta) in latent.coefficients.chunks(k).enumerate() {
            let mean = self.deviation_mean(g, &latent.population, &latent.shared);
            let noise: Vec<f64> = (0..k)
                .map(|j| (beta[j] - latent.population[j]) / s - mean[j])
                .collect();
            let start = (g + 1) * (k + self.times);
            multiply_transpose(&self.group[g].factor, k, &noise, &mut z[start..start + k]);
        }
    }

    /// Map group `g`'s block of `z`, given the decoded first block, to its
    /// coefficients, states and linear predictor.
    pub(super) fn decode_group(&self, z: &[f64], g: usize, latent: &mut Latent) {
        let (k, times, first) = (self.k, self.times, g * self.times);
        let start = (g + 1) * (k + times);
        let (d, v) = z[start..start + k + times].split_at(k);
        let group = &self.group[g];
        let cells = &self.expansions[first..first + times];
        let targets = &self.targets[first..first + times];
        let beta = &mut latent.coefficients[g * k..(g + 1) * k];
        beta.copy_from_slice(&latent.population);
        if self.group_sd > 0.0 {
            let mean = self.deviation_mean(g, &latent.population, &latent.shared);
            let mut noise = d.to_vec();
            solve_transpose(&group.factor, k, &mut noise);
            for j in 0..k {
                beta[j] += self.group_sd * (mean[j] + noise[j]);
            }
        }
        let states = &mut latent.states[first..first + times];
        let eta = &mut latent.eta[first..first + times];
        let q = self.process_sd;
        let mut carry = 0.0;
        for t in 0..times {
            eta[t] = dot(self.row(first + t), beta) + latent.shared[t];
            if q > 0.0 {
                let residual = targets[t] - eta[t];
                carry = group.pivots[t] * (carry + q * cells[t].curvature * residual);
                states[t] = carry;
            }
        }
        let mut next = 0.0;
        for t in (0..times).rev() {
            if q > 0.0 {
                next = states[t] + group.pivots[t] * next + group.deviations[t] * v[t];
            }
            states[t] = latent.shared[t] + q * next;
            eta[t] += q * next;
        }
    }

    /// The unit-scale coordinates `z` maps to, laid out as `z` is, and the
    /// linear predictor.
    fn unit_scale(&self, z: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (k, times) = (self.k, self.times);
        let mut latent = self.latent();
        self.decode(z, &mut latent);
        let mut point = self.top(z);
        point.resize(k + times, 0.0);
        let unit = |difference: f64, scale: f64| {
            if scale > 0.0 {
                difference / scale
            } else {
                0.0
            }
        };
        for g in 0..self.groups {
            for j in 0..k {
                let difference = latent.coefficients[g * k + j] - latent.population[j];
                point.push(unit(difference, self.group_sd));
            }
            for t in 0..times {
                let difference = latent.states[g * times + t] - latent.shared[t];
                point.push(unit(difference, self.process_sd));
            }
        }
        (point, latent.eta)
    }

    /// Log posterior density of a unit-scale point, up to a constant.
    fn log_posterior(&self, point: &[f64], eta: &[f64]) -> f64 {
        let log_likelihood: f64 = (self.terms.iter().zip(eta))
            .map(|(term, &eta)| term.log_likelihood(eta))
            .sum();
        self.log_prior(point) + log_likelihood
    }

    fn log_prior(&self, point: &[f64]) -> f64 {
        -0.5 * self.prior_product(point, point)
    }

    /// `a' P b`, with `P` the prior precision of a unit-scale point.
    fn prior_product(&self, a: &[f64], b: &[f64]) -> f64 {
        let width = self.k + self.times;
        let mut total = 0.0;
        for (a, b) in a.chunks(width).zip(b.chunks(width)) {
            let ((a, walk_a), (b, walk_b)) = (a.split_at(self.k), b.split_at(self.k));
            total += dot(a, b);
            let mut previous = (0.0, 0.0);
            for (&a, &b) in walk_a.iter().zip(walk_b) {
                total += (a - previous.0) * (b - previous.1);
                previous = (a, b);
            }
        }
        total
    }
}

fn term(y: f64, exposure: f64, component: usize, panel: &PanelLikelihood) -> Term {
    let cfg = panel.config;
    if y.is_nan() {
        return Term::None;
    }
    let weight = 1.0 / (cfg.observation_sd * cfg.observation_sd);
    match cfg.family {
        Family::Poisson | Family::NegativeBinomial if exposure == 0.0 => Term::None,
        Family::Poisson => Term::Poisson {
            value: y,
            offset: exposure.ln(),
        },
        Family::NegativeBinomial => Term::Binomial {
            value: y,
            failures: cfg.dispersion,
            offset: exposure.ln() - cfg.dispersion.ln(),
        },
        Family::Gaussian => Term::Normal { value: y, weight },
        Family::HurdleLogNormal if component == 1 => Term::Binomial {
            value: if y > 0.0 { 1.0 } else { 0.0 },
            failures: if y > 0.0 { 0.0 } else { 1.0 },
            offset: 0.0,
        },
        Family::HurdleLogNormal if y > 0.0 => Term::Normal {
            value: y.ln(),
            weight,
        },
        Family::HurdleLogNormal => Term::None,
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `L' x`, reading the row-major lower triangle.
fn multiply_transpose(lower: &[f64], n: usize, x: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    for (row, x) in lower.chunks(n).zip(x) {
        for (out, l) in out.iter_mut().zip(row) {
            *out += l * x;
        }
    }
}

/// Solve `L' x = b` in place, reading the row-major lower triangle by rows.
fn solve_transpose(lower: &[f64], n: usize, b: &mut [f64]) {
    for i in (0..n).rev() {
        let row = &lower[i * n..i * n + i + 1];
        let (head, tail) = b.split_at_mut(i);
        tail[0] /= row[i];
        let value = tail[0];
        for (b, l) in head.iter_mut().zip(row) {
            *b -= l * value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{log_likelihood, Design, DynamicGlmConfig, Layout, Panel};
    use super::*;

    /// Panels of three groups and six times that switch every scale off and
    /// on, in every family, with a missing group, missing cells, predictors
    /// and zero exposures.
    fn panels(check: impl Fn(&PanelLikelihood)) {
        let nan = f64::NAN;
        let counts = vec![
            vec![0., 1., nan, 2., 900., 0.],
            vec![nan; 6],
            vec![0., 0., 2., 1., 1., 7.],
        ];
        let exposure = vec![
            vec![0.5, 2., 0., 0.8, 350.0, 0.],
            vec![1.25, 0., 0.1, 8., 0., 1.],
            vec![0., 4., 2.5, 0.3, 1., 12.],
        ];
        let exog: Design = (0..3)
            .map(|g| {
                (0..6)
                    .map(|t| vec![(g * 6 + t) as f64 * 0.1 - 0.8, (t as f64).cos()])
                    .collect()
            })
            .collect();
        for family in [
            Family::Poisson,
            Family::NegativeBinomial,
            Family::Gaussian,
            Family::HurdleLogNormal,
        ] {
            let count = matches!(family, Family::Poisson | Family::NegativeBinomial);
            for scales in 0..8 {
                let scale =
                    |bit: usize, value: f64| if scales >> bit & 1 == 1 { value } else { 0. };
                let config = DynamicGlmConfig {
                    family,
                    initial_mean: 0.7,
                    occurrence_initial_mean: -0.4,
                    coefficient_sd: 1.3,
                    group_sd: scale(0, 0.6),
                    process_sd: scale(1, 0.4),
                    shared_process_sd: scale(2, 0.3),
                    observation_sd: 0.8,
                    ..Default::default()
                };
                for exog in [None, Some(&exog)] {
                    let components = if family == Family::HurdleLogNormal {
                        2
                    } else {
                        1
                    };
                    let k = exog.map_or(1, |_| 3);
                    check(&PanelLikelihood {
                        y: &counts,
                        exog,
                        exposure: count.then_some(&exposure as &Panel),
                        config: &config,
                        layout: &Layout::checked(3, 6, k, components).unwrap(),
                    });
                }
            }
        }
    }

    /// Log posterior density of the decoded coordinates, up to a constant,
    /// from the model's own likelihood and prior scales.
    fn log_target(panel: &PanelLikelihood, latents: &[Latent]) -> f64 {
        let (cfg, k, times) = (panel.config, panel.layout.k, panel.layout.times);
        let square = |difference: f64, scale: f64| {
            if scale == 0.0 {
                assert_eq!(difference, 0.0);
                return 0.0;
            }
            (difference / scale).powi(2)
        };
        let mut total = 0.0;
        for (component, latent) in latents.iter().enumerate() {
            let initial = [cfg.initial_mean, cfg.occurrence_initial_mean][component];
            assert_eq!(latent.population.len(), k);
            for (j, value) in latent.population.iter().enumerate() {
                let mean = if j == 0 { initial } else { 0.0 };
                total -= 0.5 * square(value - mean, cfg.coefficient_sd);
            }
            let innovation = |walk: &dyn Fn(usize) -> f64, t: usize| {
                walk(t) - if t == 0 { 0.0 } else { walk(t - 1) }
            };
            for t in 0..times {
                let shared = innovation(&|t| latent.shared[t], t);
                total -= 0.5 * square(shared, cfg.shared_process_sd);
            }
            for g in 0..panel.layout.groups {
                for j in 0..k {
                    let deviation = latent.coefficients[g * k + j] - latent.population[j];
                    total -= 0.5 * square(deviation, cfg.group_sd);
                }
                for t in 0..times {
                    let own = |t: usize| latent.states[g * times + t] - latent.shared[t];
                    total -= 0.5 * square(innovation(&own, t), cfg.process_sd);
                }
            }
        }
        for (g, row) in panel.y.iter().enumerate() {
            for (t, &y) in row.iter().enumerate().filter(|(_, y)| !y.is_nan()) {
                let eta = |component: usize| {
                    let latent = &latents[component];
                    let beta = &latent.coefficients[g * k..(g + 1) * k];
                    let slopes = panel.exog.map_or(0.0, |x| dot(&x[g][t], &beta[1..]));
                    beta[0] + slopes + latent.states[g * times + t]
                };
                let exposure = panel.exposure.map_or(1.0, |e| e[g][t]);
                for component in 0..latents.len() {
                    let eta = eta(component);
                    total += log_likelihood(y, component, eta, exposure, panel.config);
                }
            }
        }
        total
    }

    /// The density the chains sample in the coordinates they read, a standard
    /// normal times the ratio, is the posterior's, up to a constant.
    #[test]
    fn standard_normal_times_the_ratio_is_the_posterior() {
        panels(|panel| {
            let approximations: Vec<_> = (0..panel.layout.components)
                .map(|component| Approximation::new(panel, component).expect("usable"))
                .collect();
            let mut rng = ChaCha8Rng::seed_from_u64(11);
            let difference = |scale: f64, rng: &mut ChaCha8Rng| {
                let mut sampled = 0.0;
                let latents: Vec<_> = (approximations.iter())
                    .map(|approximation| {
                        let mut z = vec![0.0; approximation.coordinates()];
                        for (_, range) in approximation.blocks() {
                            z[range].fill_with(|| scale * standard_normal(rng));
                        }
                        let mut latent = approximation.latent();
                        approximation.decode(&z, &mut latent);
                        sampled -= 0.5 * dot(&z, &z);
                        sampled += (0..panel.layout.groups)
                            .map(|g| approximation.log_ratio(g, &latent))
                            .sum::<f64>();
                        latent
                    })
                    .collect();
                sampled - log_target(panel, &latents)
            };
            let constant = difference(0.0, &mut rng);
            for scale in [0.1, 1.0, 1.0, 2.0] {
                let error = difference(scale, &mut rng) - constant;
                assert!(error.abs() < 1e-7, "{:?}: {error}", panel.config);
            }
        });
    }

    /// Every term equals its tangent plus what lies beyond it, for steps short
    /// and long, on both sides of zero and from centers where the mean or the
    /// failure probability underflows.
    #[test]
    fn a_term_is_its_tangent_plus_the_rest() {
        let binomial = |value, failures, offset| Term::Binomial {
            value,
            failures,
            offset,
        };
        let normal = Term::Normal {
            value: 1.3,
            weight: 2.0,
        };
        let poisson = |value, offset| Term::Poisson { value, offset };
        for (term, centers) in [
            (normal, [-2.0, 0.0, 5.0]),
            (poisson(3.0, 0.4), [-3.0, 0.5, 2.0]),
            (poisson(0.0, 0.0), [-750.0, -736.4, -20.0]),
            (binomial(4.0, 2.5, -0.3), [-6.0, 0.2, 9.0]),
            (binomial(0.0, 1.0, 0.0), [-750.0, -30.0, 3.0]),
            (binomial(1.0, 0.0, 0.0), [-3.0, 30.0, 750.0]),
        ] {
            for center in centers {
                let e = term.expand(center);
                let base = term.log_likelihood(center);
                for step in [-740.0, -20.0, -1.5, -0.7, 1e-3, 0.7, 1.5, 6.0, 720.0] {
                    let exact = term.log_likelihood(center + step) - base;
                    let split = e.gradient * step + term.beyond_tangent(&e, step);
                    let scale = 1.0 + base.abs() + exact.abs();
                    assert!(
                        exact == split || (exact - split).abs() < 1e-12 * scale,
                        "{term:?} at {center} + {step}: {exact} vs {split}"
                    );
                }
            }
        }
    }

    /// At these counts a difference of log likelihoods has no digits left, and
    /// within one posterior standard deviation of the center the curvature
    /// term is all there is.
    #[test]
    fn large_counts_keep_their_curvature() {
        for (value, failures) in [(2e15, 5.0), (4e15, 4e15), (1e12, 0.5), (3.0, 4e15)] {
            let offset = -f64::ln(failures);
            let term = Term::Binomial {
                value,
                failures,
                offset,
            };
            let center = value.ln();
            let curvature = value / (value + failures) * failures;
            let e = term.expand(center);
            assert!((e.curvature / curvature - 1.0).abs() < 1e-6);
            for step in [-1e-3, 1e-3].map(|step| step / curvature.sqrt()) {
                let ratio = term.beyond_tangent(&e, step) / (-0.5 * curvature * step * step);
                assert!((ratio - 1.0).abs() < 2e-3, "{value} {failures}: {ratio}");
            }
        }
    }

    /// Redrawing the population leaves the point the likelihood reads alone.
    #[test]
    fn redrawing_the_population_moves_only_the_population() {
        panels(|panel| {
            for component in 0..panel.layout.components {
                let approximation = Approximation::new(panel, component).unwrap();
                let mut rng = ChaCha8Rng::seed_from_u64(5);
                let mut z = vec![0.0; approximation.coordinates()];
                for (_, range) in approximation.blocks() {
                    z[range].fill_with(|| standard_normal(&mut rng));
                }
                let mut before = approximation.latent();
                approximation.decode(&z, &mut before);
                let mut moved = before.clone();
                approximation.redraw_population(&mut z, &mut moved, &mut rng);
                assert_eq!(
                    moved.population != before.population,
                    panel.config.group_sd > 0.0
                );
                let mut after = approximation.latent();
                approximation.decode(&z, &mut after);
                for (a, b) in [
                    (&moved.population, &after.population),
                    (&before.shared, &after.shared),
                    (&before.coefficients, &after.coefficients),
                    (&before.states, &after.states),
                    (&before.eta, &after.eta),
                ] {
                    assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-9));
                }
            }
        });
    }

    /// Given the groups' coefficients the data say nothing more about the
    /// population's: each is the mean of a normal prior and `groups` normal
    /// observations of it.
    #[test]
    fn the_population_is_redrawn_from_its_conditional() {
        const DRAWS: usize = 20_000;
        panels(|panel| {
            let cfg = panel.config;
            // Three scales are enough to reach every branch.
            if cfg.group_sd == 0.0 || cfg.process_sd == 0.0 {
                return;
            }
            for component in 0..panel.layout.components {
                let approximation = Approximation::new(panel, component).unwrap();
                let mut rng = ChaCha8Rng::seed_from_u64(17);
                let mut z = vec![0.0; approximation.coordinates()];
                for (_, range) in approximation.blocks() {
                    z[range].fill_with(|| standard_normal(&mut rng));
                }
                let mut latent = approximation.latent();
                approximation.decode(&z, &mut latent);
                let k = panel.layout.k;
                let mut sums = vec![[0.0; 2]; k];
                let mut products = vec![0.0; k * k];
                for _ in 0..DRAWS {
                    approximation.redraw_population(&mut z, &mut latent, &mut rng);
                    for (j, p) in latent.population.iter().enumerate() {
                        sums[j][0] += p;
                        sums[j][1] += p * p;
                        for (i, other) in latent.population.iter().enumerate() {
                            products[j * k + i] += p * other;
                        }
                    }
                }
                let n = DRAWS as f64;
                let precision = 1.0 / cfg.coefficient_sd.powi(2)
                    + panel.layout.groups as f64 / cfg.group_sd.powi(2);
                for j in 0..k {
                    let prior_mean = match (j, component) {
                        (0, 0) => cfg.initial_mean,
                        (0, _) => cfg.occurrence_initial_mean,
                        _ => 0.0,
                    };
                    let groups: f64 = latent.coefficients.chunks(k).map(|beta| beta[j]).sum();
                    let expected = (prior_mean / cfg.coefficient_sd.powi(2)
                        + groups / cfg.group_sd.powi(2))
                        / precision;
                    let mean = sums[j][0] / n;
                    let error = (mean - expected) * (n * precision).sqrt();
                    assert!(error.abs() < 4.5, "{cfg:?} {component} {j}: {error}");
                    let variance = sums[j][1] / n - mean * mean;
                    assert!(
                        (variance * precision - 1.0).abs() < 0.05,
                        "{cfg:?} {component} {j}: {variance}"
                    );
                    for i in 0..j {
                        let covariance = products[j * k + i] / n - mean * sums[i][0] / n;
                        assert!((covariance * precision).abs() < 0.04, "{covariance}");
                    }
                }
            }
        });
    }

    /// Prices, or money, beside counts: the quadratics around the counts peak
    /// where the last period's rate is exp(750). The exposure moves the levels
    /// to 700 below zero, too far from it for Newton's method to arrive in time.
    #[test]
    fn a_first_step_that_overflows_starts_over_from_the_prior_mean() {
        let y = vec![vec![110_000.0, 100_000.0, 100_000.0, 1_000_000.0, 0.0]];
        let exog = vec![[0.0, 0.0, 0.0, 20.0, 10_000.0]
            .iter()
            .map(|&x| vec![x])
            .collect()];
        for initial_mean in [0.0, -700.0f64] {
            let exposure = vec![vec![(-initial_mean).exp(); 5]];
            let config = DynamicGlmConfig {
                initial_mean,
                group_sd: 0.0,
                process_sd: 0.0,
                ..Default::default()
            };
            let panel = PanelLikelihood {
                y: &y,
                exog: Some(&exog),
                exposure: Some(&exposure),
                config: &config,
                layout: &Layout::checked(1, 5, 2, 1).unwrap(),
            };
            let approximation = Approximation::new(&panel, 0).unwrap();
            // At the mode the gradient of the log posterior is zero.
            let mut latent = approximation.latent();
            approximation.decode(&vec![0.0; approximation.coordinates()], &mut latent);
            let [level, slope] = latent.population[..] else {
                panic!("two coefficients")
            };
            let mut gradient = [initial_mean - level, -slope];
            let mut information = [1.0f64; 2];
            for (y, x) in y[0].iter().zip(&exog[0]) {
                let rate = (level - initial_mean + slope * x[0]).exp();
                for (j, x) in [1.0, x[0]].into_iter().enumerate() {
                    gradient[j] += (y - rate) * x;
                    information[j] += rate * x * x;
                }
            }
            for (gradient, information) in gradient.iter().zip(information) {
                assert!(
                    gradient.abs() < 0.01 * information.sqrt(),
                    "{gradient} {information}"
                );
            }
        }
    }

    /// Curvatures only ever go down from the mode's, so the approximation is
    /// at least as wide as the Laplace approximation, and it is the posterior
    /// for a Gaussian likelihood.
    #[test]
    fn only_curved_terms_are_widened() {
        panels(|panel| {
            for component in 0..panel.layout.components {
                let approximation = Approximation::new(panel, component).unwrap();
                let gaussian = panel.config.family == Family::Gaussian
                    || panel.config.family == Family::HurdleLogNormal && component == 0;
                assert_eq!(approximation.is_exact(), gaussian);
                for (term, e) in approximation.terms.iter().zip(&approximation.expansions) {
                    let mode = term.expand(e.center);
                    assert_eq!(e.gradient, mode.gradient);
                    assert!(e.curvature <= mode.curvature);
                    assert_eq!(
                        e.curvature == mode.curvature,
                        gaussian || mode.curvature == 0.0
                    );
                }
            }
        });
    }

    /// Scales this far apart, or a squared one that overflows, cannot be
    /// factored to working precision, and a large dense factor takes too long.
    #[test]
    fn a_map_that_lost_its_precision_is_refused() {
        let config = DynamicGlmConfig {
            group_sd: 1e-15,
            initial_mean: 3.0,
            ..Default::default()
        };
        let panel = PanelLikelihood {
            y: &vec![vec![20.0, 25.0, 15.0]; 2],
            exog: None,
            exposure: None,
            config: &config,
            layout: &Layout::checked(2, 3, 1, 1).unwrap(),
        };
        let refused = |panel: &PanelLikelihood| Approximation::new(panel, 0).err();
        assert_eq!(refused(&panel), Some(Steps::PriorNoApproximation));
        let long = PanelLikelihood {
            y: &vec![vec![20.0; 1500]],
            config: &DynamicGlmConfig {
                shared_process_sd: 0.1,
                ..Default::default()
            },
            layout: &Layout::checked(1, 1500, 1, 1).unwrap(),
            ..panel
        };
        assert_eq!(refused(&long), Some(Steps::PriorTooLarge));
        let exog = vec![vec![vec![0.1; 1500]]];
        let wide = PanelLikelihood {
            y: &vec![vec![20.0]],
            exog: Some(&exog),
            config: &DynamicGlmConfig::default(),
            layout: &Layout::checked(1, 1, 1501, 1).unwrap(),
            ..panel
        };
        assert_eq!(refused(&wide), Some(Steps::PriorTooLarge));
        let exog = vec![vec![vec![0.0; 1000]; 3000]];
        let long_and_wide = PanelLikelihood {
            y: &vec![vec![0.0; 3000]],
            exog: Some(&exog),
            layout: &Layout::checked(1, 3000, 1001, 1).unwrap(),
            ..wide
        };
        assert_eq!(refused(&long_and_wide), Some(Steps::PriorTooLarge));
        let gaussian = DynamicGlmConfig {
            family: Family::Gaussian,
            ..Default::default()
        };
        // Neighboring numbers of this size are eight apart, and the posterior
        // standard deviation is one.
        let huge = PanelLikelihood {
            y: &vec![vec![5e16]],
            config: &DynamicGlmConfig {
                initial_mean: 5e16,
                coefficient_sd: 10.0,
                process_sd: 1.0,
                observation_sd: 0.1,
                ..gaussian.clone()
            },
            layout: &Layout::checked(1, 1, 1, 1).unwrap(),
            ..panel
        };
        assert_eq!(refused(&huge), Some(Steps::PriorNoApproximation));
        for config in [
            DynamicGlmConfig {
                observation_sd: 1.4e154,
                ..gaussian.clone()
            },
            DynamicGlmConfig {
                observation_sd: 1e-60,
                ..gaussian.clone()
            },
            DynamicGlmConfig {
                coefficient_sd: 1e60,
                ..Default::default()
            },
            // The mode's log rate is too large to resolve small steps from.
            DynamicGlmConfig {
                initial_mean: -1e35,
                coefficient_sd: 1e35,
                ..Default::default()
            },
        ] {
            let extreme = PanelLikelihood {
                y: &vec![vec![0.0; 3]; 2],
                config: &config,
                ..panel
            };
            let steps = Some(Steps::PriorNoApproximation);
            assert_eq!(refused(&extreme), steps, "{config:?}");
        }
    }
}
