//! Pareto-smoothed importance sampling (PSIS).
//!
//! Vehtari, Simpson, Gelman, Yao and Gabry, "Pareto smoothed importance
//! sampling", JMLR 25 (2024). The `M` largest importance ratios are replaced
//! by the quantiles of a generalized Pareto distribution fitted to them, at
//! probabilities `(i - 1/2) / M`, as loo and ArviZ do (the paper calls these
//! expected order statistics; they are not the exact expectations), and
//! truncated at the largest raw ratio. The shape estimate of that fit, k-hat,
//! says how far the ratios can be trusted.
//!
//! The fit is the empirical Bayes estimator of Zhang and Stephens (2009,
//! Technometrics 51(3)) with the weakly informative prior the loo R package
//! (`gpdfit`, `adjust_k_wip`) and ArviZ (`_gpdfit`) apply: a grid of
//! `30 + floor(sqrt(n))` points, prior strength 3 on the grid and the shape
//! shrunk toward 0.5 as if from 10 extra observations. Unlike ArviZ, grid
//! weights below 10 machine epsilons are kept. The tail holds the
//! `ceil(min(0.2 S, 3 sqrt(S)))` largest ratios, as in loo and ArviZ with a
//! relative efficiency of one (independent draws, such as those from a
//! normal approximation); Stan's Pathfinder rounds this down instead.

/// The shape `k` and scale `sigma` of a generalized Pareto distribution with
/// location zero fitted to `sorted`, which must be ascending and positive.
///
/// Returns `None` when the fit is undefined: no values, a largest value that
/// is not finite, or a first quartile that is not positive, where the grid
/// cannot be built; or when the profile likelihood is not finite anywhere on
/// the grid, or the estimates are not finite.
pub fn gpd_fit(sorted: &[f64]) -> Option<(f64, f64)> {
    let n = sorted.len();
    if n == 0 {
        return None;
    }
    const PRIOR: f64 = 3.0;
    const MIN_GRID_POINTS: usize = 30;
    let grid_points = MIN_GRID_POINTS + (n as f64).sqrt().floor() as usize;
    // First quartile: loo's `x[floor(N / 4 + 0.5)]`, 1-based.
    let quartile_index = ((n as f64) / 4.0 + 0.5).floor() as usize;
    let quartile = sorted[quartile_index.max(1) - 1];
    let largest = sorted[n - 1];
    if !(largest.is_finite() && quartile > 0.0) {
        return None;
    }
    let theta: Vec<f64> = (1..=grid_points)
        .map(|j| {
            1.0 / largest
                + (1.0 - (grid_points as f64 / (j as f64 - 0.5)).sqrt()) / PRIOR / quartile
        })
        .collect();
    // Profile log likelihood of each grid point, times n.
    let profile: Vec<f64> = theta
        .iter()
        .map(|&t| {
            let k = sorted.iter().map(|&x| (-t * x).ln_1p()).sum::<f64>() / n as f64;
            n as f64 * ((-t / k).ln() - k - 1.0)
        })
        .collect();
    let max = profile
        .iter()
        .copied()
        .filter(|v| !v.is_nan())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return None;
    }
    let weights: Vec<f64> = profile
        .iter()
        .map(|&l| if l.is_nan() { 0.0 } else { (l - max).exp() })
        .collect();
    let total: f64 = weights.iter().sum();
    let theta_hat = theta.iter().zip(&weights).map(|(t, w)| t * w).sum::<f64>() / total;
    let k = sorted
        .iter()
        .map(|&x| (-theta_hat * x).ln_1p())
        .sum::<f64>()
        / n as f64;
    let sigma = -k / theta_hat;
    // Weakly informative prior: shrink toward 0.5 as if from 10 more values.
    const PRIOR_K_WEIGHT: f64 = 10.0;
    let k = (k * n as f64 + PRIOR_K_WEIGHT * 0.5) / (n as f64 + PRIOR_K_WEIGHT);
    (k.is_finite() && sigma.is_finite()).then_some((k, sigma))
}

/// The quantile function of a generalized Pareto distribution with location
/// zero, shape `k` and scale `sigma`.
fn gpd_quantile(p: f64, k: f64, sigma: f64) -> f64 {
    if k.abs() < f64::EPSILON {
        -sigma * (-p).ln_1p()
    } else {
        sigma * (-k * (-p).ln_1p()).exp_m1() / k
    }
}

/// The number of largest ratios the generalized Pareto distribution is fitted
/// to among `draws` independent draws.
pub fn tail_length(draws: usize) -> usize {
    let s = draws as f64;
    (0.2 * s).min(3.0 * s.sqrt()).ceil() as usize
}

/// The k-hat above which PSIS estimates are unreliable for `draws` draws:
/// `min(1 - 1 / log10(S), 0.7)` (Vehtari et al. 2024, section 3) for
/// `S > 10`, and 0 for `S <= 10`, where the formula is zero or negative
/// (about -0.43 at `S = 5`). With 0, every fitted k-hat above 0 is flagged.
pub fn pareto_k_threshold(draws: usize) -> f64 {
    let s = draws as f64;
    if s <= 10.0 {
        // log10(S) <= 1 leaves no usable range; nothing is reliable.
        return 0.0;
    }
    (1.0 - 1.0 / s.log10()).min(0.7)
}

/// What happened to the right tail of the importance ratios.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailFit {
    /// A generalized Pareto distribution was fitted and the tail smoothed.
    Fitted,
    /// No ratio lies above the cutoff: the largest ratios are all equal, so
    /// there is no tail to be heavy. This is what an approximation that
    /// matches the target produces.
    NoTail,
    /// Between one and four ratios lie above the cutoff, too few to fit
    /// (ArviZ and loo report k-hat as infinite here).
    TooShort,
    /// The tail fit gave no estimate (a first quartile of tail excess that
    /// is not positive, or a non-finite largest value). The `log(tiny)`
    /// floor on the cutoff makes this rare.
    FitFailed,
}

impl TailFit {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fitted => "fitted",
            Self::NoTail => "no_tail",
            Self::TooShort => "too_short",
            Self::FitFailed => "fit_failed",
        }
    }
}

/// Pareto-smoothed log weights and the k-hat of the fit.
#[derive(Debug, Clone, PartialEq)]
pub struct PsisResult {
    /// Smoothed log weights, normalized to sum to one on the natural scale.
    /// A ratio of `-inf` (a draw outside the target's support) keeps weight 0.
    pub log_weights: Vec<f64>,
    /// The fitted shape, `Some` exactly when `tail` is [`TailFit::Fitted`].
    /// Otherwise the weights are the raw, unsmoothed ones.
    pub pareto_k: Option<f64>,
    /// Why there is or is not a k-hat.
    pub tail: TailFit,
}

/// Pareto-smooth the log importance ratios `log_ratios`, as ArviZ 0.16's
/// `psislw` does with `reff = 1`: the tail is the ratios strictly above the
/// `S - M - 1`-th smallest, `M = ceil(min(S / 5, 3 sqrt(S)))`, with the
/// cutoff floored at `log` of the smallest normal float.
///
/// Equal ratios inside the tail get consecutive quantiles in index order, so
/// they end up with different weights. ArviZ orders such ties with NumPy's
/// default sort, which is not stable, so the weights of individual tied
/// draws can differ from ArviZ's even though their total does not.
///
/// Every non-finite ratio, `+inf` included, is treated as `-inf` (zero
/// weight): a ratio is `log p - log q` for a proposal `q` that is positive
/// wherever it draws, so a non-finite ratio marks a draw the target cannot
/// evaluate. Returns `None` when no ratio is finite, since then there is
/// nothing to weight.
pub fn psis(log_ratios: &[f64]) -> Option<PsisResult> {
    psis_with_tie_tolerance(log_ratios, 0.0)
}

/// [`psis`], reporting [`TailFit::NoTail`] when the largest ratio is within
/// `tolerance` of the cutoff, so rounding noise in ratios that are equal in
/// exact arithmetic does not make a tail. When the largest ratio is further
/// above the cutoff, the tail is exactly the one [`psis`] fits: `tolerance`
/// decides only whether there is a tail, never which ratios are in it.
pub fn psis_with_tie_tolerance(log_ratios: &[f64], tolerance: f64) -> Option<PsisResult> {
    let max = log_ratios
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return None;
    }
    let mut x: Vec<f64> = log_ratios
        .iter()
        .map(|&v| {
            if v.is_finite() {
                v - max
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let s = x.len();
    let nominal = tail_length(s);
    let mut pareto_k = None;
    let mut fit = TailFit::TooShort;
    if nominal < s {
        let mut order: Vec<usize> = (0..s).collect();
        // Ascending by value; ties keep index order so the result is stable.
        order.sort_by(|&a, &b| x[a].total_cmp(&x[b]).then(a.cmp(&b)));
        let cutoff = x[order[s - nominal - 1]].max(f64::MIN_POSITIVE.ln());
        let tail: Vec<usize> = order.iter().copied().filter(|&i| x[i] > cutoff).collect();
        let tail_len = tail.len();
        // After the shift the largest ratio is 0.
        if tail_len == 0 || -cutoff <= tolerance {
            fit = TailFit::NoTail;
        } else if tail_len >= 5 {
            let exp_cutoff = cutoff.exp();
            let excess: Vec<f64> = tail.iter().map(|&i| x[i].exp() - exp_cutoff).collect();
            match gpd_fit(&excess) {
                Some((k, sigma)) => {
                    fit = TailFit::Fitted;
                    pareto_k = Some(k);
                    for (rank, &index) in tail.iter().enumerate() {
                        let p = (rank as f64 + 0.5) / tail_len as f64;
                        x[index] = (gpd_quantile(p, k, sigma) + exp_cutoff).ln();
                    }
                    // Truncate at the largest raw weight, 0 after the shift.
                    for value in &mut x {
                        if *value > 0.0 {
                            *value = 0.0;
                        }
                    }
                }
                None => fit = TailFit::FitFailed,
            }
        }
    }
    let total = log_sum_exp(&x);
    for value in &mut x {
        *value -= total;
    }
    Some(PsisResult {
        log_weights: x,
        pareto_k,
        tail: fit,
    })
}

fn log_sum_exp(values: &[f64]) -> f64 {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return max;
    }
    max + values.iter().map(|v| (v - max).exp()).sum::<f64>().ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference values below come from ArviZ 0.16.0 with NumPy 1.26.4
    // (`arviz.stats.stats._gpdfit` and `arviz.psislw` with `reff=1`), run
    // outside this crate on the same deterministic inputs and pasted in:
    //
    //     def q(n, k, s):
    //         u = (np.arange(1, n + 1) - 0.5) / n
    //         return np.sort(((1 - u) ** -k - 1) / k * s)
    //     _gpdfit(q(200, 0.4, 1.5)); _gpdfit(q(50, -0.2, 1.0)); _gpdfit(q(95, 0.9, 0.3))
    //     lr = np.sin(np.arange(1000) * 0.37) * 2 + np.log1p(np.arange(1000) % 17)
    //     az.psislw(lr.copy())
    //     u = ((np.arange(400) * 0.6180339887498949) % 1) * 0.998 + 0.001
    //     az.psislw(1.25 * np.log((1 - u) ** -0.8))
    //
    // ArviZ drops grid weights below 10 machine epsilons before normalizing,
    // which loo does not; the difference is below 1e-12 here.

    /// The `n` quantiles of a generalized Pareto distribution at the plotting
    /// positions `(i - 0.5) / n`.
    fn gpd_quantiles(n: usize, k: f64, sigma: f64) -> Vec<f64> {
        (1..=n)
            .map(|i| {
                let u = (i as f64 - 0.5) / n as f64;
                ((1.0 - u).powf(-k) - 1.0) / k * sigma
            })
            .collect()
    }

    #[test]
    fn tail_lengths_follow_loo() {
        assert_eq!(tail_length(1000), 95); // ceil(3 * sqrt(1000)) = ceil(94.87)
        assert_eq!(tail_length(100), 20); // min(20, 30)
        assert_eq!(tail_length(4000), 190);
        assert!((pareto_k_threshold(1000) - (1.0 - 1.0 / 3.0)).abs() < 1e-15);
        assert_eq!(pareto_k_threshold(100_000), 0.7);
    }

    #[test]
    fn quantile_function_inverts_the_cdf() {
        for &(k, sigma) in &[(0.5, 2.0), (-0.3, 1.0), (0.0, 1.5)] {
            for &p in &[0.01, 0.3, 0.9] {
                let x: f64 = gpd_quantile(p, k, sigma);
                let cdf = if k == 0.0 {
                    1.0 - (-x / sigma).exp()
                } else {
                    1.0 - (1.0 + k * x / sigma).powf(-1.0 / k)
                };
                assert!((cdf - p).abs() < 1e-12, "{k} {sigma} {p}: {cdf}");
            }
        }
    }

    #[test]
    fn gpd_fit_handles_degenerate_input() {
        assert_eq!(gpd_fit(&[]), None);
        assert_eq!(gpd_fit(&[0.0, 0.0, 0.0, 0.0, 1.0]), None);
        assert!(psis(&[f64::NEG_INFINITY; 4]).is_none());
        // Too few draws for a tail: raw weights, no k-hat.
        let small = psis(&[0.0, 1.0, 2.0]).unwrap();
        assert_eq!(small.pareto_k, None);
        let total: f64 = small.log_weights.iter().map(|w| w.exp()).sum();
        assert!((total - 1.0).abs() < 1e-12);
    }

    fn close(actual: f64, expected: f64, tolerance: f64) -> bool {
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0)
    }

    #[test]
    fn gpd_fit_matches_arviz() {
        let cases = [
            ((200, 0.4, 1.5), (0.40863404827794, 1.4903305216436062)),
            ((50, -0.2, 1.0), (-0.04036530865001831, 0.9474638971358549)),
            ((95, 0.9, 0.3), (0.8530178672106324, 0.30086344772657897)),
        ];
        for ((n, k, sigma), (k_ref, sigma_ref)) in cases {
            let (k_hat, sigma_hat) = gpd_fit(&gpd_quantiles(n, k, sigma)).unwrap();
            assert!(close(k_hat, k_ref, 1e-10), "{n} {k}: k {k_hat} vs {k_ref}");
            assert!(
                close(sigma_hat, sigma_ref, 1e-10),
                "{n} {k}: sigma {sigma_hat} vs {sigma_ref}"
            );
        }
    }

    #[test]
    fn psis_matches_arviz_on_a_light_tail() {
        let ratios: Vec<f64> = (0..1000)
            .map(|i| (i as f64 * 0.37).sin() * 2.0 + ((i % 17) as f64).ln_1p())
            .collect();
        let result = psis(&ratios).unwrap();
        assert!(close(result.pareto_k.unwrap(), -0.45790638028903574, 1e-9));
        let expected = [
            (0, -9.413537850662085),
            (1, -7.997159806172216),
            (2, -6.966349738737685),
            (3, -6.235846118182099),
            (16, -7.290831626581955),
            (500, -6.640853948793698),
            (999, -8.536444013551609),
            (5, -5.6992279754834305),
        ];
        for (index, value) in expected {
            assert!(
                close(result.log_weights[index], value, 1e-10),
                "{index}: {} vs {value}",
                result.log_weights[index]
            );
        }
    }

    #[test]
    fn psis_matches_arviz_on_a_heavy_tail() {
        let ratios: Vec<f64> = (0..400)
            .map(|i| {
                let u = ((i as f64 * 0.6180339887498949) % 1.0) * 0.998 + 0.001;
                1.25 * (1.0 - u).powf(-0.8).ln()
            })
            .collect();
        let result = psis(&ratios).unwrap();
        let k = result.pareto_k.unwrap();
        assert!(close(k, 0.8600001630863593, 1e-9), "{k}");
        assert!(k > pareto_k_threshold(400));
        for (index, value) in [
            (0, -7.871087848666279),
            (1, -6.910282541965053),
            (7, -7.476694190103696),
            (377, -1.7454310560581663),
        ] {
            assert!(
                close(result.log_weights[index], value, 1e-10),
                "{index}: {} vs {value}",
                result.log_weights[index]
            );
        }
    }

    #[test]
    fn draws_outside_the_support_keep_zero_weight() {
        let mut ratios: Vec<f64> = (0..200).map(|i| (i as f64 * 0.1).sin()).collect();
        ratios[3] = f64::NEG_INFINITY;
        ratios[4] = f64::NAN;
        let result = psis(&ratios).unwrap();
        assert_eq!(result.log_weights[3], f64::NEG_INFINITY);
        assert_eq!(result.log_weights[4], f64::NEG_INFINITY);
        let total: f64 = result.log_weights.iter().map(|w| w.exp()).sum();
        assert!((total - 1.0).abs() < 1e-12);
    }

    #[test]
    fn ratios_tied_at_the_cutoff_stay_out_of_the_tail_as_in_arviz() {
        // 90 zeros then 1..=10: the nominal 20-value tail would include ten
        // zeros tied with the cutoff; ArviZ fits only the ten above it.
        // ArviZ 0.16.0 / NumPy 1.26.4 `psislw`.
        let ratios: Vec<f64> = (0..100)
            .map(|i| if i < 90 { 0.0 } else { (i - 89) as f64 })
            .collect();
        let result = psis(&ratios).unwrap();
        assert_eq!(result.tail, TailFit::Fitted);
        assert!(close(result.pareto_k.unwrap(), 1.5745223861878537, 1e-10));
        for (index, value) in [
            (0, -8.952396623775783),
            (89, -8.952396623775783),
            (90, -7.276771004109023),
            (95, -4.078177036952353),
            (99, -0.3004011215989997),
        ] {
            assert!(
                close(result.log_weights[index], value, 1e-10),
                "{index}: {} vs {value}",
                result.log_weights[index]
            );
        }
    }

    #[test]
    fn rounding_noise_is_not_a_tail() {
        let noisy: Vec<f64> = (0..100).map(|i| 3.0 + (i % 7) as f64 * 1e-15).collect();
        assert_eq!(psis(&noisy).unwrap().tail, TailFit::Fitted);
        let result = psis_with_tie_tolerance(&noisy, 1e-12).unwrap();
        assert_eq!((result.tail, result.pareto_k), (TailFit::NoTail, None));
    }

    #[test]
    fn a_tolerance_does_not_trim_a_real_tail() {
        // A real tail (1 to 10 above a run of zeros) with one ratio a hair
        // above the cutoff: the tolerance must not drop it, or the fit would
        // differ from psis() and from ArviZ on the same ratios.
        let mut ratios = vec![0.0; 89];
        ratios.push(1e-13);
        ratios.extend((1..=10).map(f64::from));
        let exact = psis(&ratios).unwrap();
        assert_eq!(exact.tail, TailFit::Fitted);
        assert_eq!(psis_with_tie_tolerance(&ratios, 1e-12).unwrap(), exact);
    }

    #[test]
    fn missing_k_hat_says_why() {
        // Equal ratios: ArviZ reports k = inf; there is no tail at all.
        let flat = psis(&[0.5; 100]).unwrap();
        assert_eq!((flat.tail, flat.pareto_k), (TailFit::NoTail, None));
        assert!(flat
            .log_weights
            .iter()
            .all(|w| (w + 100f64.ln()).abs() < 1e-12));
        // 20 draws give a nominal tail of 4.
        let few: Vec<f64> = (0..20).map(|i| i as f64 * 0.1).collect();
        assert_eq!(psis(&few).unwrap().tail, TailFit::TooShort);
        // Three values above a tie: too short as well.
        let mut tied = vec![0.0; 97];
        tied.extend([1.0, 2.0, 3.0]);
        assert_eq!(psis(&tied).unwrap().tail, TailFit::TooShort);
        // Ratios more than 708 below the largest sit under the floored
        // cutoff, so one dominant draw leaves a tail of one.
        let mut extreme = vec![-1e6; 99];
        extreme.push(0.0);
        assert_eq!(psis(&extreme).unwrap().tail, TailFit::TooShort);
    }
}
