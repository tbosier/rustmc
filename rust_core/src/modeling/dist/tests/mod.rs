//! Tests of `modeling::dist`: values against mpmath, partials against
//! finite differences, vectorization and broadcasting against sums of
//! scalar calls, and seeded draws against exact moments and distribution
//! functions (`sampling.rs`).

use super::*;
use crate::ad::{self, Real};

mod discrete;
mod reference_values;
mod sampling;

use reference_values::*;

/// Wraps a distribution function as a function of one slice (each element
/// one argument) and of a slice of columns (each column one argument,
/// broadcast if it has one element), both generic over `R`.
macro_rules! wrap {
    ($scalar:ident, $columns:ident, $f:path, $($i:literal)+) => {
        #[allow(dead_code)]
        fn $scalar<R: Real>(a: &[R]) -> R {
            $f($(a[$i]),+)
        }
        #[allow(dead_code)]
        fn $columns<R: Real>(c: &[&[R]]) -> R {
            $f($(c[$i]),+)
        }
    };
}

wrap!(normal_lpdf, normal_lpdf_cols, Normal::lpdf, 0 1 2);
wrap!(normal_lcdf, normal_lcdf_cols, Normal::lcdf, 0 1 2);
wrap!(normal_lccdf, normal_lccdf_cols, Normal::lccdf, 0 1 2);
wrap!(student_t_lpdf, student_t_lpdf_cols, StudentT::lpdf, 0 1 2 3);
wrap!(student_t_lcdf, student_t_lcdf_cols, StudentT::lcdf, 0 1 2 3);
wrap!(student_t_lccdf, student_t_lccdf_cols, StudentT::lccdf, 0 1 2 3);
wrap!(cauchy_lpdf, cauchy_lpdf_cols, Cauchy::lpdf, 0 1 2);
wrap!(cauchy_lcdf, cauchy_lcdf_cols, Cauchy::lcdf, 0 1 2);
wrap!(cauchy_lccdf, cauchy_lccdf_cols, Cauchy::lccdf, 0 1 2);
wrap!(laplace_lpdf, laplace_lpdf_cols, Laplace::lpdf, 0 1 2);
wrap!(laplace_lcdf, laplace_lcdf_cols, Laplace::lcdf, 0 1 2);
wrap!(laplace_lccdf, laplace_lccdf_cols, Laplace::lccdf, 0 1 2);
wrap!(logistic_lpdf, logistic_lpdf_cols, Logistic::lpdf, 0 1 2);
wrap!(logistic_lcdf, logistic_lcdf_cols, Logistic::lcdf, 0 1 2);
wrap!(logistic_lccdf, logistic_lccdf_cols, Logistic::lccdf, 0 1 2);
wrap!(gumbel_lpdf, gumbel_lpdf_cols, Gumbel::lpdf, 0 1 2);
wrap!(gumbel_lcdf, gumbel_lcdf_cols, Gumbel::lcdf, 0 1 2);
wrap!(gumbel_lccdf, gumbel_lccdf_cols, Gumbel::lccdf, 0 1 2);
wrap!(skew_normal_lpdf, skew_normal_lpdf_cols, SkewNormal::lpdf, 0 1 2 3);
wrap!(half_normal_lpdf, half_normal_lpdf_cols, HalfNormal::lpdf, 0 1);
wrap!(half_normal_lcdf, half_normal_lcdf_cols, HalfNormal::lcdf, 0 1);
wrap!(half_normal_lccdf, half_normal_lccdf_cols, HalfNormal::lccdf, 0 1);
wrap!(half_cauchy_lpdf, half_cauchy_lpdf_cols, HalfCauchy::lpdf, 0 1);
wrap!(half_cauchy_lcdf, half_cauchy_lcdf_cols, HalfCauchy::lcdf, 0 1);
wrap!(half_cauchy_lccdf, half_cauchy_lccdf_cols, HalfCauchy::lccdf, 0 1);
wrap!(half_student_t_lpdf, half_student_t_lpdf_cols, HalfStudentT::lpdf, 0 1 2);
wrap!(half_student_t_lcdf, half_student_t_lcdf_cols, HalfStudentT::lcdf, 0 1 2);
wrap!(half_student_t_lccdf, half_student_t_lccdf_cols, HalfStudentT::lccdf, 0 1 2);
wrap!(exponential_lpdf, exponential_lpdf_cols, Exponential::lpdf, 0 1);
wrap!(exponential_lcdf, exponential_lcdf_cols, Exponential::lcdf, 0 1);
wrap!(exponential_lccdf, exponential_lccdf_cols, Exponential::lccdf, 0 1);
wrap!(gamma_lpdf, gamma_lpdf_cols, Gamma::lpdf, 0 1 2);
wrap!(gamma_lcdf, gamma_lcdf_cols, Gamma::lcdf, 0 1 2);
wrap!(gamma_lccdf, gamma_lccdf_cols, Gamma::lccdf, 0 1 2);
wrap!(inverse_gamma_lpdf, inverse_gamma_lpdf_cols, InverseGamma::lpdf, 0 1 2);
wrap!(inverse_gamma_lcdf, inverse_gamma_lcdf_cols, InverseGamma::lcdf, 0 1 2);
wrap!(inverse_gamma_lccdf, inverse_gamma_lccdf_cols, InverseGamma::lccdf, 0 1 2);
wrap!(weibull_lpdf, weibull_lpdf_cols, Weibull::lpdf, 0 1 2);
wrap!(weibull_lcdf, weibull_lcdf_cols, Weibull::lcdf, 0 1 2);
wrap!(weibull_lccdf, weibull_lccdf_cols, Weibull::lccdf, 0 1 2);
wrap!(lognormal_lpdf, lognormal_lpdf_cols, LogNormal::lpdf, 0 1 2);
wrap!(lognormal_lcdf, lognormal_lcdf_cols, LogNormal::lcdf, 0 1 2);
wrap!(lognormal_lccdf, lognormal_lccdf_cols, LogNormal::lccdf, 0 1 2);
wrap!(beta_lpdf, beta_lpdf_cols, Beta::lpdf, 0 1 2);
wrap!(beta_lcdf, beta_lcdf_cols, Beta::lcdf, 0 1 2);
wrap!(beta_lccdf, beta_lccdf_cols, Beta::lccdf, 0 1 2);
wrap!(uniform_lpdf, uniform_lpdf_cols, Uniform::lpdf, 0 1 2);
wrap!(uniform_lcdf, uniform_lcdf_cols, Uniform::lcdf, 0 1 2);
wrap!(uniform_lccdf, uniform_lccdf_cols, Uniform::lccdf, 0 1 2);

/// The error of `value` against `reference`, as `|value - reference| /
/// max(|reference|, floor)`; 0 for equal infinities, infinite for any other
/// mismatch in finiteness.
///
/// For a log density or log mass the floor is 1: an absolute error `e` in
/// `ln f` is a relative error of about `e` in `f` itself, which is what
/// accuracy means for a density, so a log density near 0 (a density near 1)
/// is held to an absolute error rather than to a relative error that its
/// O(1) terms cannot deliver. For `lcdf` and `lccdf` the floor is 0
/// (strictly relative): a value like `-2e-18` carries the small complement
/// probability, and only a relative error keeps it. Below that floor sits
/// the smallest normal number: a subnormal value has fewer significant bits
/// the smaller it is (6.4e-311 has 47), so it is held to an absolute error
/// on the scale of 2.2e-308.
fn error(value: f64, reference: f64, floor: f64) -> f64 {
    if !reference.is_finite() || !value.is_finite() {
        return if value == reference {
            0.0
        } else {
            f64::INFINITY
        };
    }
    (value - reference).abs() / reference.abs().max(floor).max(f64::MIN_POSITIVE)
}

/// Every reference table, its function, and the largest relative error
/// allowed for it. The tolerances are set just above the worst error the
/// test measured, rounded up to a power of ten, and the measured errors
/// are printed (`--nocapture`).
macro_rules! reference_cases {
    ($($table:ident => $f:ident, $tol:expr;)*) => {
        vec![$((stringify!($f), $table.iter().map(|r| r.as_slice()).collect::<Vec<_>>(),
                $f::<f64> as fn(&[f64]) -> f64,
                (|row: &[f64]| ad::value_and_gradient(|v| $f(v), row).0) as fn(&[f64]) -> f64,
                $tol)),*]
    };
}

type ReferenceCase = (
    &'static str,
    Vec<&'static [f64]>,
    fn(&[f64]) -> f64,
    fn(&[f64]) -> f64,
    f64,
);

fn continuous_reference_cases() -> Vec<ReferenceCase> {
    reference_cases! {
        NORMAL_LPDF => normal_lpdf, 1e-15;
        NORMAL_LCDF => normal_lcdf, 1e-14;
        NORMAL_LCCDF => normal_lccdf, 1e-14;
        STUDENT_T_LPDF => student_t_lpdf, 1e-14;
        STUDENT_T_LCDF => student_t_lcdf, 5e-14;
        STUDENT_T_LCCDF => student_t_lccdf, 5e-14;
        CAUCHY_LPDF => cauchy_lpdf, 1e-15;
        CAUCHY_LCDF => cauchy_lcdf, 1e-15;
        CAUCHY_LCCDF => cauchy_lccdf, 1e-15;
        LAPLACE_LPDF => laplace_lpdf, 1e-15;
        LAPLACE_LCDF => laplace_lcdf, 1e-15;
        LAPLACE_LCCDF => laplace_lccdf, 1e-15;
        LOGISTIC_LPDF => logistic_lpdf, 1e-15;
        LOGISTIC_LCDF => logistic_lcdf, 1e-15;
        LOGISTIC_LCCDF => logistic_lccdf, 1e-15;
        GUMBEL_LPDF => gumbel_lpdf, 1e-15;
        // ln(1 - exp(-e^-z)) has relative condition number about
        // e^-z in the rounding of e^-z (1 ulp): 148 at z = -5, 403 at z = -6.
        GUMBEL_LCDF => gumbel_lcdf, 1e-15;
        GUMBEL_LCCDF => gumbel_lccdf, 1e-13;
        SKEW_NORMAL_LPDF => skew_normal_lpdf, 1e-15;
        HALF_NORMAL_LPDF => half_normal_lpdf, 1e-15;
        HALF_NORMAL_LCDF => half_normal_lcdf, 1e-15;
        HALF_NORMAL_LCCDF => half_normal_lccdf, 1e-14;
        HALF_CAUCHY_LPDF => half_cauchy_lpdf, 1e-15;
        HALF_CAUCHY_LCDF => half_cauchy_lcdf, 1e-15;
        HALF_CAUCHY_LCCDF => half_cauchy_lccdf, 1e-15;
        HALF_STUDENT_T_LPDF => half_student_t_lpdf, 1e-14;
        HALF_STUDENT_T_LCDF => half_student_t_lcdf, 2e-14;
        HALF_STUDENT_T_LCCDF => half_student_t_lccdf, 2e-14;
        EXPONENTIAL_LPDF => exponential_lpdf, 1e-15;
        EXPONENTIAL_LCDF => exponential_lcdf, 1e-15;
        EXPONENTIAL_LCCDF => exponential_lccdf, 1e-15;
        GAMMA_LPDF => gamma_lpdf, 1e-14;
        // A shape of 0.01 at x = 0.9: ln Γ(1 + a), just above where
        // `special::ln_gamma_1p` switches to its series, carries about
        // 1e-14 absolute, and ln P is only -2.6e-3 (3.5e-12 relative).
        GAMMA_LCDF => gamma_lcdf, 5e-12;
        GAMMA_LCCDF => gamma_lccdf, 3e-12;
        INVERSE_GAMMA_LPDF => inverse_gamma_lpdf, 1e-14;
        INVERSE_GAMMA_LCDF => inverse_gamma_lcdf, 2e-13;
        INVERSE_GAMMA_LCCDF => inverse_gamma_lccdf, 2e-13;
        WEIBULL_LPDF => weibull_lpdf, 1e-14;
        // At alpha = 50 the rounding of ln(x / sigma) (1 ulp) is multiplied
        // by alpha w in ln(1 - e^-w): about 6e-14 at the tested point.
        WEIBULL_LCDF => weibull_lcdf, 1e-13;
        WEIBULL_LCCDF => weibull_lccdf, 1e-14;
        // z = (ln x - mu) / sigma carries the rounding of ln x divided by
        // sigma: at sigma = 1e-3 that is 7e-14 in z, and the deep lower tail
        // (z = 22) squares its relative error into ln Φ.
        LOGNORMAL_LPDF => lognormal_lpdf, 1e-13;
        LOGNORMAL_LCDF => lognormal_lcdf, 1e-13;
        LOGNORMAL_LCCDF => lognormal_lccdf, 1e-13;
        BETA_LPDF => beta_lpdf, 1e-14;
        // Shapes of 1e6 (3.5e-13): rounding over the continued fraction.
        BETA_LCDF => beta_lcdf, 5e-13;
        // Shapes 1e6 and 1e-3 with x 1e-10 from 1 (8.2e-13).
        BETA_LCCDF => beta_lccdf, 1e-12;
        UNIFORM_LPDF => uniform_lpdf, 1e-15;
        UNIFORM_LCDF => uniform_lcdf, 1e-15;
        UNIFORM_LCCDF => uniform_lccdf, 1e-15;
    }
}

/// Check every case, print the worst error per function, and fail listing
/// every function over its tolerance.
fn check_reference_cases(cases: Vec<ReferenceCase>) {
    let mut failures = Vec::new();
    println!(
        "{:<22} {:>6} {:>12} {:>10}",
        "function", "points", "worst error", "tolerance"
    );
    for (name, rows, value_only, on_tape, tol) in cases {
        let mut worst = (0.0, &[][..]);
        for row in &rows {
            let (args, reference) = row.split_at(row.len() - 1);
            let value = value_only(args);
            let taped = on_tape(args);
            assert!(
                value == taped || (value.is_nan() && taped.is_nan()),
                "{name}{args:?}: {value} without a tape, {taped} on one"
            );
            let floor = if name.ends_with("cdf") { 0.0 } else { 1.0 };
            let e = error(value, reference[0], floor);
            if e.is_nan() || e > worst.0 {
                worst = (e, row);
            }
            if e.is_nan() || e > tol {
                failures.push(format!(
                    "{name}{args:?} = {value:e}, reference {:e}, error {e:e} (tolerance {tol:e})",
                    reference[0]
                ));
            }
        }
        println!(
            "{name:<22} {:>6} {:>12.2e} {tol:>10.0e}   worst at {:?}",
            rows.len(),
            worst.0,
            worst.1
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn continuous_values_match_mpmath() {
    check_reference_cases(continuous_reference_cases());
}

/// A table of mpmath partials (`mp.diff` at 60 digits): each row is the
/// counts, the real arguments, then the partial with respect to each real
/// argument. With the function taking (counts, reals) and returning the
/// taped gradient, and the largest relative error allowed.
type GradientCase = (
    &'static str,
    Vec<&'static [f64]>,
    usize,
    fn(&[f64], &[f64]) -> Vec<f64>,
    f64,
);

/// Compares every taped partial with mpmath's, as elasticities: the
/// partial with respect to `x_i` times `s_i = |x_i|` (1 where `x_i` is 0,
/// a location at the origin), which is the change in the log probability
/// per relative change in `x_i`. The error at a point is the
/// largest error in any elasticity, relative to the largest elasticity
/// there. That is the gradient's error as a sampler sees it, and it is
/// scale-free, so a log probability of -1e-40 is held to the same relative
/// standard as one of -5.
///
/// A partial whose elasticity is tiny next to the others is held only to
/// that standard, not to its own relative error. That matters near the
/// limits where a distribution stops depending on a parameter: the
/// negative binomial's `phi` partial at `phi = 1e6` is 4e-15, the
/// difference of two terms of order `1 / phi`, and its error of 5e-16 is
/// 11% of it but 2e-11 of the gradient. The componentwise worst is printed
/// too, so those points stay visible.
fn check_gradient_tables(cases: Vec<GradientCase>) {
    let mut failures = Vec::new();
    println!(
        "{:<22} {:>6} {:>12} {:>10} {:>14}",
        "partials of", "points", "worst error", "tolerance", "componentwise"
    );
    for (name, rows, counts, gradient, tol) in cases {
        let mut worst = (0.0f64, &[][..]);
        let mut componentwise = (0.0f64, &[][..], 0);
        for row in &rows {
            let reals = (row.len() - counts) / 2;
            let (c, rest) = row.split_at(counts);
            let (args, reference) = rest.split_at(reals);
            let g = gradient(c, args);
            // |argument|, or 1 at an argument of 0 (a location at 0), divided
            // by the largest so that no product overflows. Flooring each at 1
            // instead let a partial at x = 1e-200 outweigh one at
            // sigma = 1e200 with the same elasticity, and a zeroed sigma
            // partial pass.
            let raw: Vec<f64> = args
                .iter()
                .map(|x| if *x == 0.0 { 1.0 } else { x.abs() })
                .collect();
            let top = raw.iter().fold(0.0f64, |m, s| m.max(*s));
            let scale: Vec<f64> = raw.iter().map(|s| s / top).collect();
            // Over the finite partials: an infinite one (x = 1e-310 in a
            // beta lcdf) would scale every other error in the row to zero.
            let largest = reference
                .iter()
                .zip(&scale)
                .filter(|(r, _)| r.is_finite())
                .fold(0.0f64, |m, (r, s)| m.max((r * s).abs()));
            for (i, (&got, &want)) in g.iter().zip(reference).enumerate() {
                // A partial too large for an f64 is infinite on both sides,
                // and must match exactly.
                let difference = if got == want { 0.0 } else { (got - want).abs() };
                let e = if largest == 0.0 {
                    difference
                } else {
                    difference * scale[i] / largest
                };
                if want != 0.0 && difference / want.abs() > componentwise.0 {
                    componentwise = (difference / want.abs(), row, i);
                }
                if e.is_nan() || e > worst.0 {
                    worst = (e, row);
                }
                if e.is_nan() || e > tol {
                    failures.push(format!(
                        "{name}{c:?}{args:?}: partial {i} is {got:e}, mpmath {want:e}, error {e:e} (tolerance {tol:e})"
                    ));
                }
            }
        }
        println!(
            "{name:<22} {:>6} {:>12.2e} {tol:>10.0e} {:>14.2e}   worst at {:?}; componentwise, partial {} at {:?}",
            rows.len(),
            worst.0,
            componentwise.0,
            worst.1,
            componentwise.2,
            componentwise.1
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

macro_rules! gradient_tables {
    ($($table:ident => $f:ident, $tol:expr;)*) => {
        vec![$((
            stringify!($f),
            $table.iter().map(|r| r.as_slice()).collect::<Vec<_>>(),
            0,
            (|_: &[f64], a: &[f64]| ad::value_and_gradient(|v| $f(v), a).1)
                as fn(&[f64], &[f64]) -> Vec<f64>,
            $tol,
        )),*]
    };
}

/// A distribution function with only its first real argument on the tape
/// and the rest constants. That is the path of a censored model with
/// fixed shapes: the shape derivatives are not wanted, and the series and
/// continued fractions stop on the value alone, which the tables above
/// (every argument on the tape) do not reach.
macro_rules! fixed_parameters {
    ($name:ident, $f:path, [$($i:literal)*]) => {
        fn $name(a: &[f64]) -> f64 {
            ad::value_and_gradient(|v| $f(v[0], $(a[$i]),*), &a[..1]).0
        }
    };
}

fixed_parameters!(student_t_lcdf_fixed, StudentT::lcdf, [1 2 3]);
fixed_parameters!(student_t_lccdf_fixed, StudentT::lccdf, [1 2 3]);
fixed_parameters!(half_student_t_lcdf_fixed, HalfStudentT::lcdf, [1 2]);
fixed_parameters!(half_student_t_lccdf_fixed, HalfStudentT::lccdf, [1 2]);
fixed_parameters!(gamma_lcdf_fixed, Gamma::lcdf, [1 2]);
fixed_parameters!(gamma_lccdf_fixed, Gamma::lccdf, [1 2]);
fixed_parameters!(inverse_gamma_lcdf_fixed, InverseGamma::lcdf, [1 2]);
fixed_parameters!(inverse_gamma_lccdf_fixed, InverseGamma::lccdf, [1 2]);
fixed_parameters!(beta_lcdf_fixed, Beta::lcdf, [1 2]);
fixed_parameters!(beta_lccdf_fixed, Beta::lccdf, [1 2]);

fn negative_binomial_lcdf_fixed(a: &[f64]) -> f64 {
    ad::value_and_gradient(|v| NegativeBinomial::lcdf(a[0], v[0], a[2]), &a[1..2]).0
}

fn negative_binomial_lccdf_fixed(a: &[f64]) -> f64 {
    ad::value_and_gradient(|v| NegativeBinomial::lccdf(a[0], v[0], a[2]), &a[1..2]).0
}

/// A table name, its rows, the function with the shapes held fixed, and
/// the tolerance.
type FixedCase = (&'static str, Vec<&'static [f64]>, fn(&[f64]) -> f64, f64);

#[test]
fn fixed_parameter_cdfs_match_mpmath() {
    fn rows<const N: usize>(table: &'static [[f64; N]]) -> Vec<&'static [f64]> {
        table.iter().map(|r| &r[..]).collect()
    }
    // The same tolerances as the tables with every argument on the tape.
    let cases: Vec<FixedCase> = vec![
        (
            "student_t_lcdf",
            rows(STUDENT_T_LCDF),
            student_t_lcdf_fixed,
            5e-14,
        ),
        (
            "student_t_lccdf",
            rows(STUDENT_T_LCCDF),
            student_t_lccdf_fixed,
            5e-14,
        ),
        (
            "half_student_t_lcdf",
            rows(HALF_STUDENT_T_LCDF),
            half_student_t_lcdf_fixed,
            2e-14,
        ),
        (
            "half_student_t_lccdf",
            rows(HALF_STUDENT_T_LCCDF),
            half_student_t_lccdf_fixed,
            2e-14,
        ),
        ("gamma_lcdf", rows(GAMMA_LCDF), gamma_lcdf_fixed, 5e-12),
        ("gamma_lccdf", rows(GAMMA_LCCDF), gamma_lccdf_fixed, 3e-12),
        (
            "inverse_gamma_lcdf",
            rows(INVERSE_GAMMA_LCDF),
            inverse_gamma_lcdf_fixed,
            2e-13,
        ),
        (
            "inverse_gamma_lccdf",
            rows(INVERSE_GAMMA_LCCDF),
            inverse_gamma_lccdf_fixed,
            2e-13,
        ),
        ("beta_lcdf", rows(BETA_LCDF), beta_lcdf_fixed, 5e-13),
        ("beta_lccdf", rows(BETA_LCCDF), beta_lccdf_fixed, 1e-12),
        (
            "negative_binomial_lcdf",
            rows(NEGATIVE_BINOMIAL_LCDF),
            negative_binomial_lcdf_fixed,
            2e-12,
        ),
        (
            "negative_binomial_lccdf",
            rows(NEGATIVE_BINOMIAL_LCCDF),
            negative_binomial_lccdf_fixed,
            4e-13,
        ),
    ];
    let mut failures = Vec::new();
    for (name, rows, f, tol) in cases {
        let mut worst = (0.0f64, &[][..]);
        for row in rows {
            let (args, reference) = row.split_at(row.len() - 1);
            let e = error(f(args), reference[0], 0.0);
            if e.is_nan() || e > worst.0 {
                worst = (e, args);
            }
            if e.is_nan() || e > tol {
                failures.push(format!("{name}{args:?}: error {e:e} (tolerance {tol:e})"));
            }
        }
        println!(
            "{name:<24} fixed parameters, worst {:.2e} at {:?}",
            worst.0, worst.1
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn continuous_cdf_partials_match_mpmath() {
    check_gradient_tables(gradient_tables! {
        // Each partial's error times its argument (at least 1), relative to
        // the largest such product at the point. The worst cases are the
        // ends of the shape range, as for the values: a = 0.01 for the gamma
        // lccdf (3.5e-12), a = 1e6 for the inverse gamma (4.4e-13).
        GAMMA_LCDF_GRAD => gamma_lcdf, 1e-12;
        GAMMA_LCCDF_GRAD => gamma_lccdf, 5e-12;
        INVERSE_GAMMA_LCDF_GRAD => inverse_gamma_lcdf, 1e-12;
        INVERSE_GAMMA_LCCDF_GRAD => inverse_gamma_lccdf, 1e-12;
        BETA_LCDF_GRAD => beta_lcdf, 2e-12;
        BETA_LCCDF_GRAD => beta_lccdf, 2e-12;
        STUDENT_T_LCDF_GRAD => student_t_lcdf, 3e-13;
        STUDENT_T_LCCDF_GRAD => student_t_lccdf, 3e-13;
        HALF_STUDENT_T_LCDF_GRAD => half_student_t_lcdf, 5e-14;
        HALF_STUDENT_T_LCCDF_GRAD => half_student_t_lccdf, 5e-14;
    });
}

/// Points inside each support (away from kinks and boundaries, where a
/// finite difference has nothing to estimate), including tails.
macro_rules! gradient_cases {
    ($failures:ident; $($f:ident: [$($point:expr),* $(,)?];)*) => {
        $(
            for point in [$($point),*] {
                let point: &[f64] = &point;
                if let Err(e) = ad::check_gradient(|v| $f(v), point, 1e-6) {
                    $failures.push(format!("{}: {e}", stringify!($f)));
                }
            }
        )*
    };
}

#[test]
fn continuous_partials_match_finite_differences() {
    let mut failures: Vec<String> = Vec::new();
    gradient_cases! {
        failures;
        normal_lpdf: [[0.3, -0.2, 1.5], [12.0, 1.0, 0.5], [-3.0, 2.0, 40.0]];
        normal_lcdf: [[0.3, -0.2, 1.5], [-30.0, 1.0, 1.5], [8.0, 0.0, 1.0], [-2.0, 0.5, 0.7]];
        normal_lccdf: [[0.3, -0.2, 1.5], [30.0, 1.0, 1.5], [-8.0, 0.0, 1.0], [2.0, 0.5, 0.7]];
        student_t_lpdf: [[0.3, 3.0, -0.2, 1.5], [12.0, 0.7, 1.0, 0.5], [-3.0, 40.0, 2.0, 4.0], [1.0, 1e4, 0.0, 1.0]];
        student_t_lcdf: [[0.3, 3.0, -0.2, 1.5], [12.0, 0.7, 1.0, 0.5], [-3.0, 40.0, 2.0, 4.0], [-40.0, 4.0, 0.0, 1.0]];
        student_t_lccdf: [[0.3, 3.0, -0.2, 1.5], [12.0, 0.7, 1.0, 0.5], [-3.0, 40.0, 2.0, 4.0], [40.0, 4.0, 0.0, 1.0]];
        cauchy_lpdf: [[0.3, -0.2, 1.5], [12.0, 1.0, 0.5], [-300.0, 2.0, 4.0]];
        cauchy_lcdf: [[0.3, -0.2, 1.5], [-300.0, 1.0, 0.5], [40.0, 2.0, 4.0]];
        cauchy_lccdf: [[0.3, -0.2, 1.5], [300.0, 1.0, 0.5], [-40.0, 2.0, 4.0]];
        laplace_lpdf: [[0.3, -0.2, 1.5], [-12.0, 1.0, 0.5]];
        laplace_lcdf: [[0.3, -0.2, 1.5], [-12.0, 1.0, 0.5], [9.0, 1.0, 0.5]];
        laplace_lccdf: [[0.3, -0.2, 1.5], [-12.0, 1.0, 0.5], [9.0, 1.0, 0.5]];
        logistic_lpdf: [[0.3, -0.2, 1.5], [-12.0, 1.0, 0.5], [30.0, 0.0, 1.0]];
        logistic_lcdf: [[0.3, -0.2, 1.5], [-12.0, 1.0, 0.5], [30.0, 0.0, 1.0]];
        logistic_lccdf: [[0.3, -0.2, 1.5], [-12.0, 1.0, 0.5], [30.0, 0.0, 1.0]];
        gumbel_lpdf: [[0.3, -0.2, 1.5], [-2.0, 1.0, 0.5], [30.0, 0.0, 1.0]];
        gumbel_lcdf: [[0.3, -0.2, 1.5], [-2.0, 1.0, 0.5], [30.0, 0.0, 1.0]];
        gumbel_lccdf: [[0.3, -0.2, 1.5], [-2.0, 1.0, 0.5], [30.0, 0.0, 1.0]];
        skew_normal_lpdf: [[0.3, -0.2, 1.5, 2.0], [-2.0, 1.0, 0.5, 4.0], [3.0, 0.0, 1.0, -6.0], [0.1, 0.0, 1.0, 0.0]];
        half_normal_lpdf: [[0.3, 1.5], [12.0, 0.5]];
        half_normal_lcdf: [[0.3, 1.5], [6.0, 0.5], [1e-3, 1.0]];
        half_normal_lccdf: [[0.3, 1.5], [6.0, 0.5], [1e-3, 1.0]];
        half_cauchy_lpdf: [[0.3, 1.5], [12.0, 0.5]];
        half_cauchy_lcdf: [[0.3, 1.5], [120.0, 0.5], [1e-3, 1.0]];
        half_cauchy_lccdf: [[0.3, 1.5], [120.0, 0.5], [1e-3, 1.0]];
        half_student_t_lpdf: [[0.3, 3.0, 1.5], [12.0, 0.7, 0.5], [2.0, 300.0, 1.0]];
        half_student_t_lcdf: [[0.3, 3.0, 1.5], [12.0, 0.7, 0.5], [2.0, 300.0, 1.0], [1e-3, 3.0, 1.0]];
        half_student_t_lccdf: [[0.3, 3.0, 1.5], [12.0, 0.7, 0.5], [2.0, 300.0, 1.0], [1e-3, 3.0, 1.0]];
        exponential_lpdf: [[0.3, 1.5], [12.0, 0.5]];
        exponential_lcdf: [[0.3, 1.5], [12.0, 0.5], [1e-4, 2.0]];
        exponential_lccdf: [[0.3, 1.5], [12.0, 0.5]];
        gamma_lpdf: [[0.3, 1.5, 2.0], [12.0, 0.5, 0.2], [80.0, 90.0, 1.1], [0.01, 0.3, 4.0]];
        gamma_lcdf: [[0.3, 1.5, 2.0], [12.0, 0.5, 0.2], [80.0, 90.0, 1.1], [0.01, 0.3, 4.0], [30.0, 3.0, 1.0]];
        gamma_lccdf: [[0.3, 1.5, 2.0], [12.0, 0.5, 0.2], [80.0, 90.0, 1.1], [0.01, 0.3, 4.0], [30.0, 3.0, 1.0]];
        inverse_gamma_lpdf: [[0.3, 1.5, 2.0], [12.0, 0.5, 0.2], [0.8, 90.0, 70.0]];
        inverse_gamma_lcdf: [[0.3, 1.5, 2.0], [12.0, 0.5, 0.2], [0.8, 90.0, 70.0]];
        inverse_gamma_lccdf: [[0.3, 1.5, 2.0], [12.0, 0.5, 0.2], [0.8, 90.0, 70.0]];
        weibull_lpdf: [[0.3, 1.5, 2.0], [12.0, 0.5, 0.2], [1.2, 9.0, 1.1]];
        weibull_lcdf: [[0.3, 1.5, 2.0], [12.0, 0.5, 0.2], [0.2, 9.0, 1.1]];
        weibull_lccdf: [[0.3, 1.5, 2.0], [12.0, 0.5, 0.2], [1.2, 9.0, 1.1]];
        lognormal_lpdf: [[0.3, -0.2, 1.5], [12.0, 1.0, 0.5]];
        lognormal_lcdf: [[0.3, -0.2, 1.5], [1e-5, 1.0, 0.5], [500.0, 0.0, 1.0]];
        lognormal_lccdf: [[0.3, -0.2, 1.5], [1e-5, 1.0, 0.5], [500.0, 0.0, 1.0]];
        beta_lpdf: [[0.3, 1.5, 2.0], [0.01, 0.5, 0.2], [0.6, 90.0, 70.0], [0.999, 3.0, 2.5]];
        beta_lcdf: [[0.3, 1.5, 2.0], [0.01, 0.5, 0.2], [0.6, 90.0, 70.0], [0.95, 3.0, 2.5]];
        beta_lccdf: [[0.3, 1.5, 2.0], [0.01, 0.5, 0.2], [0.6, 90.0, 70.0], [0.95, 3.0, 2.5]];
        uniform_lpdf: [[0.3, -0.2, 1.5]];
        uniform_lcdf: [[0.3, -0.2, 1.5], [1.49, -0.2, 1.5]];
        uniform_lccdf: [[0.3, -0.2, 1.5], [-0.19, -0.2, 1.5]];
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Calling with columns gives the sum of the scalar calls, and its
/// gradient (each column's elements are separate variables) matches finite
/// differences. Three layouts: every argument a vector; the variate a
/// vector and the parameters single elements broadcast; the variate one
/// element broadcast against vector parameters.
macro_rules! vectorized_cases {
    ($failures:ident; $($scalar:ident, $cols:ident: [$($point:expr),+ $(,)?];)*) => {
        $({
            let points: Vec<Vec<f64>> = vec![$($point.to_vec()),+];
            let k = points[0].len();
            let n = points.len();
            for layout in 0..3 {
                // Column j's values, by layout.
                let columns: Vec<Vec<f64>> = (0..k)
                    .map(|j| match (layout, j) {
                        (0, _) | (1, 0) => points.iter().map(|p| p[j]).collect(),
                        (2, 0) => vec![points[0][0]],
                        _ if layout == 1 => vec![points[0][j]],
                        _ => points.iter().map(|p| p[j]).collect(),
                    })
                    .collect();
                let flat: Vec<f64> = columns.concat();
                let lengths: Vec<usize> = columns.iter().map(Vec::len).collect();
                let expected: f64 = (0..n)
                    .map(|i| {
                        let row: Vec<f64> = columns.iter().map(|c| c[if c.len() == 1 { 0 } else { i }]).collect();
                        $scalar::<f64>(&row)
                    })
                    .sum();
                let split = |v: &[f64]| -> f64 {
                    let mut cols: Vec<&[f64]> = Vec::new();
                    let mut start = 0;
                    for len in &lengths {
                        cols.push(&v[start..start + len]);
                        start += len;
                    }
                    $cols::<f64>(&cols)
                };
                let got = split(&flat);
                assert!(
                    (got - expected).abs() <= 1e-13 * expected.abs().max(1.0),
                    "{} layout {layout}: {got} against the scalar sum {expected}",
                    stringify!($cols)
                );
                let result = ad::check_gradient(
                    |v| {
                        let mut cols = Vec::new();
                        let mut start = 0;
                        for len in &lengths {
                            cols.push(&v[start..start + len]);
                            start += len;
                        }
                        $cols(&cols)
                    },
                    &flat,
                    1e-6,
                );
                if let Err(e) = result {
                    $failures.push(format!("{} layout {layout}: {e}", stringify!($cols)));
                }
            }
        })*
    };
}

#[test]
fn continuous_vectorized_calls_are_sums_with_matching_gradients() {
    let mut failures: Vec<String> = Vec::new();
    vectorized_cases! {
        failures;
        normal_lpdf, normal_lpdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        normal_lcdf, normal_lcdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        normal_lccdf, normal_lccdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        student_t_lpdf, student_t_lpdf_cols: [[0.3, 3.0, -0.2, 1.5], [2.0, 0.7, 1.0, 0.5], [-3.0, 40.0, 2.0, 4.0]];
        student_t_lcdf, student_t_lcdf_cols: [[0.3, 3.0, -0.2, 1.5], [2.0, 0.7, 1.0, 0.5], [-3.0, 40.0, 2.0, 4.0]];
        student_t_lccdf, student_t_lccdf_cols: [[0.3, 3.0, -0.2, 1.5], [2.0, 0.7, 1.0, 0.5], [-3.0, 40.0, 2.0, 4.0]];
        cauchy_lpdf, cauchy_lpdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        cauchy_lcdf, cauchy_lcdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        cauchy_lccdf, cauchy_lccdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        laplace_lpdf, laplace_lpdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        laplace_lcdf, laplace_lcdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        laplace_lccdf, laplace_lccdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        logistic_lpdf, logistic_lpdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        logistic_lcdf, logistic_lcdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        logistic_lccdf, logistic_lccdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        gumbel_lpdf, gumbel_lpdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        gumbel_lcdf, gumbel_lcdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        gumbel_lccdf, gumbel_lccdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [-3.0, 2.0, 4.0]];
        skew_normal_lpdf, skew_normal_lpdf_cols: [[0.3, -0.2, 1.5, 2.0], [2.0, 1.0, 0.5, -1.0], [-1.0, 2.0, 4.0, 0.5]];
        half_normal_lpdf, half_normal_lpdf_cols: [[0.3, 1.5], [2.0, 0.5], [3.0, 4.0]];
        half_normal_lcdf, half_normal_lcdf_cols: [[0.3, 1.5], [2.0, 0.5], [3.0, 4.0]];
        half_normal_lccdf, half_normal_lccdf_cols: [[0.3, 1.5], [2.0, 0.5], [3.0, 4.0]];
        half_cauchy_lpdf, half_cauchy_lpdf_cols: [[0.3, 1.5], [2.0, 0.5], [3.0, 4.0]];
        half_cauchy_lcdf, half_cauchy_lcdf_cols: [[0.3, 1.5], [2.0, 0.5], [3.0, 4.0]];
        half_cauchy_lccdf, half_cauchy_lccdf_cols: [[0.3, 1.5], [2.0, 0.5], [3.0, 4.0]];
        half_student_t_lpdf, half_student_t_lpdf_cols: [[0.3, 3.0, 1.5], [2.0, 0.7, 0.5], [3.0, 40.0, 4.0]];
        half_student_t_lcdf, half_student_t_lcdf_cols: [[0.3, 3.0, 1.5], [2.0, 0.7, 0.5], [3.0, 40.0, 4.0]];
        half_student_t_lccdf, half_student_t_lccdf_cols: [[0.3, 3.0, 1.5], [2.0, 0.7, 0.5], [3.0, 40.0, 4.0]];
        exponential_lpdf, exponential_lpdf_cols: [[0.3, 1.5], [2.0, 0.5], [3.0, 4.0]];
        exponential_lcdf, exponential_lcdf_cols: [[0.3, 1.5], [2.0, 0.5], [3.0, 4.0]];
        exponential_lccdf, exponential_lccdf_cols: [[0.3, 1.5], [2.0, 0.5], [3.0, 4.0]];
        gamma_lpdf, gamma_lpdf_cols: [[0.3, 1.5, 2.0], [2.0, 0.5, 0.2], [3.0, 9.0, 1.1]];
        gamma_lcdf, gamma_lcdf_cols: [[0.3, 1.5, 2.0], [2.0, 0.5, 0.2], [3.0, 9.0, 1.1]];
        gamma_lccdf, gamma_lccdf_cols: [[0.3, 1.5, 2.0], [2.0, 0.5, 0.2], [3.0, 9.0, 1.1]];
        inverse_gamma_lpdf, inverse_gamma_lpdf_cols: [[0.3, 1.5, 2.0], [2.0, 0.5, 0.2], [3.0, 9.0, 1.1]];
        inverse_gamma_lcdf, inverse_gamma_lcdf_cols: [[0.3, 1.5, 2.0], [2.0, 0.5, 0.2], [3.0, 9.0, 1.1]];
        inverse_gamma_lccdf, inverse_gamma_lccdf_cols: [[0.3, 1.5, 2.0], [2.0, 0.5, 0.2], [3.0, 9.0, 1.1]];
        weibull_lpdf, weibull_lpdf_cols: [[0.3, 1.5, 2.0], [2.0, 0.5, 0.2], [1.2, 9.0, 1.1]];
        weibull_lcdf, weibull_lcdf_cols: [[0.3, 1.5, 2.0], [2.0, 0.5, 0.2], [1.2, 9.0, 1.1]];
        weibull_lccdf, weibull_lccdf_cols: [[0.3, 1.5, 2.0], [2.0, 0.5, 0.2], [1.2, 9.0, 1.1]];
        lognormal_lpdf, lognormal_lpdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [3.0, 2.0, 4.0]];
        lognormal_lcdf, lognormal_lcdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [3.0, 2.0, 4.0]];
        lognormal_lccdf, lognormal_lccdf_cols: [[0.3, -0.2, 1.5], [2.0, 1.0, 0.5], [3.0, 2.0, 4.0]];
        beta_lpdf, beta_lpdf_cols: [[0.3, 1.5, 2.0], [0.2, 0.5, 0.7], [0.7, 9.0, 3.1]];
        beta_lcdf, beta_lcdf_cols: [[0.3, 1.5, 2.0], [0.2, 0.5, 0.7], [0.7, 9.0, 3.1]];
        beta_lccdf, beta_lccdf_cols: [[0.3, 1.5, 2.0], [0.2, 0.5, 0.7], [0.7, 9.0, 3.1]];
        uniform_lpdf, uniform_lpdf_cols: [[0.3, -0.2, 1.5], [0.4, -1.0, 2.5], [0.5, 0.1, 4.0]];
        uniform_lcdf, uniform_lcdf_cols: [[0.3, -0.2, 1.5], [0.4, -1.0, 2.5], [0.5, 0.1, 4.0]];
        uniform_lccdf, uniform_lccdf_cols: [[0.3, -0.2, 1.5], [0.4, -1.0, 2.5], [0.5, 0.1, 4.0]];
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The same variable in two places, or twice in one slice, gets the sum of
/// its partials.
#[test]
fn duplicate_inputs_add_their_partials() {
    // x and mu the same variable: ln N(m | m, s) does not depend on m.
    let (_, g) = ad::value_and_gradient(|v| Normal::lpdf(v[0], v[0], v[1]), &[0.7, 2.0]);
    assert_eq!(g[0], 0.0);
    assert!((g[1] + 0.5).abs() < 1e-15, "{g:?}");
    // A slice holding one variable three times, against finite differences.
    ad::check_gradient(
        |v| Gamma::lpdf(&[v[0], v[0], v[1]], v[1], v[2]),
        &[0.8, 1.7, 2.5],
        1e-7,
    )
    .unwrap();
    ad::check_gradient(
        |v| StudentT::lpdf(vec![v[0], v[1], v[0]], v[2], &[v[0], v[1], v[2]], 1.3),
        &[0.4, -0.6, 3.5],
        1e-7,
    )
    .unwrap();
}

/// Constant arguments (`f64` and `&[f64]`) mix with variables, and record
/// nothing.
#[test]
fn constants_mix_with_variables_and_record_nothing() {
    let y = [0.3, -1.2, 2.2, 0.9];
    let data: Vec<f64> = y.to_vec();
    let (value, g) = ad::value_and_gradient(|v| Normal::lpdf(&y, v[0], 1.5), &[0.4]);
    let expected: f64 = y.iter().map(|&x| normal_lpdf::<f64>(&[x, 0.4, 1.5])).sum();
    assert!((value - expected).abs() < 1e-14);
    let dmu: f64 = y.iter().map(|x| (x - 0.4) / (1.5 * 1.5)).sum();
    assert!((g[0] - dmu).abs() < 1e-14);
    ad::check_gradient(|v| Normal::lpdf(&data, v[0], v[1].exp()), &[0.4, 0.2], 1e-7).unwrap();
    ad::check_gradient(|v| Gamma::lpdf(v[0], 2.0, &[1.0, 3.0]), &[0.4], 1e-7).unwrap();
    // Everything constant: a constant result, so an empty tape.
    let mut tape = ad::Tape::new();
    let mut grad = [0.0];
    tape.gradient(&[1.0], &mut grad, |v| {
        let lp: ad::Var = Normal::lpdf(&y, 0.1, 2.0);
        v[0] * 0.0 + lp
    });
    assert_eq!(grad[0], 0.0);
}

/// A vectorized density is one node on the tape, however many elements.
#[test]
fn a_vectorized_density_records_one_node() {
    let y: Vec<f64> = (0..1000).map(|i| (i as f64 * 0.37).sin()).collect();
    let mut tape = ad::Tape::new();
    let mut grad = [0.0; 2];
    tape.gradient(&[0.1, 0.3], &mut grad, |v| Normal::lpdf(&y, v[0], v[1]));
    // The two inputs and the one density node.
    assert_eq!(tape.len(), 3);
}

#[test]
#[should_panic(expected = "Normal::lpdf: argument 1 has 3 elements, but an earlier argument has 2")]
fn mismatched_lengths_panic_with_the_lengths() {
    let _: f64 = normal_lpdf_cols::<f64>(&[&[0.0, 1.0], &[0.0, 1.0, 2.0], &[1.0]]);
}

#[test]
fn empty_arguments_give_zero() {
    let empty: [f64; 0] = [];
    assert_eq!(normal_lpdf_cols::<f64>(&[&empty, &[0.0], &[1.0]]), 0.0);
}

#[test]
fn invalid_parameters_give_nan_and_values_outside_the_support_minus_infinity() {
    assert!(normal_lpdf::<f64>(&[0.0, 0.0, -1.0]).is_nan());
    assert!(normal_lpdf::<f64>(&[0.0, 0.0, 0.0]).is_nan());
    assert!(normal_lpdf::<f64>(&[0.0, f64::NAN, 1.0]).is_nan());
    assert!(gamma_lpdf::<f64>(&[1.0, 0.0, 1.0]).is_nan());
    assert!(uniform_lpdf::<f64>(&[0.5, 1.0, 1.0]).is_nan());
    assert_eq!(gamma_lpdf::<f64>(&[-1.0, 2.0, 1.0]), f64::NEG_INFINITY);
    assert_eq!(beta_lpdf::<f64>(&[1.5, 2.0, 1.0]), f64::NEG_INFINITY);
    assert_eq!(uniform_lpdf::<f64>(&[2.0, 0.0, 1.0]), f64::NEG_INFINITY);
    assert_eq!(exponential_lcdf::<f64>(&[-1.0, 2.0]), f64::NEG_INFINITY);
    assert_eq!(exponential_lccdf::<f64>(&[-1.0, 2.0]), 0.0);
    // A gradient through an invalid point is zero, not NaN.
    let (value, g) = ad::value_and_gradient(|v| Normal::lpdf(v[0], 0.0, v[1]), &[0.0, -1.0]);
    assert!(value.is_nan());
    assert_eq!(g, vec![0.0, 0.0]);
}

/// The binomial saddle-point form behind the beta density (and the
/// Poisson form behind the gamma density) at arguments that once lost it,
/// against mpmath at 50 digits:
///
/// - one shape far larger than the other, where `n - x` loses the smaller
///   count (`1e6 + 0.001` keeps 0.001 to 6e-8);
/// - a count just below the total, where `ln_1p(-x / n)` magnifies the
///   rounding of `x / n` by `n / (n - x)`;
/// - a mean `n p` below the smallest normal number, where `x / m`
///   overflowed `bd0`.
///
/// The first, second and fourth beta cases failed before (1.9e-13, 1.7e-13
/// and `-inf`); the `5e19` beta case and the gamma case passed already and
/// are kept as neighbors.
#[test]
fn saddle_point_forms_keep_lopsided_and_subnormal_arguments() {
    type Case = (&'static str, fn(&[f64]) -> f64, [f64; 3], f64);
    let cases: [Case; 5] = [
        (
            "beta",
            beta_lpdf::<f64>,
            [0.999999, 1e6, 2.001],
            12.815088952729669,
        ),
        (
            "beta",
            beta_lpdf::<f64>,
            [0.999998, 1000001.0, 2.5],
            12.57055083333761,
        ),
        (
            "beta",
            beta_lpdf::<f64>,
            [0.3, 5e19, 2.5],
            -6.01986402162968e19,
        ),
        (
            "beta",
            beta_lpdf::<f64>,
            [1e-310, 3.0, 4.0],
            -1423.5084130940863,
        ),
        (
            "gamma",
            gamma_lpdf::<f64>,
            [1e-310, 3.0, 1.0],
            -1428.2959048368682,
        ),
    ];
    let mut failures = Vec::new();
    for (name, f, args, want) in cases {
        let got = f(&args);
        let e = error(got, want, 1.0);
        if e.is_nan() || e >= 1e-14 {
            failures.push(format!(
                "{name}{args:?} = {got:e}, mpmath {want:e}, error {e:e}"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Identities with exact answers, out to shapes where mpmath is slow:
/// `I_{1/2}(a, a) = 1/2` at every shape, and a gamma with shape 1 is the
/// exponential. Near the mean the continued fractions take more steps as
/// the shape grows and their rounding accumulates, so the bound grows with
/// the shape; these are the bounds the module documents.
#[test]
fn incomplete_functions_meet_exact_identities() {
    let half = 0.5f64.ln();
    let mut worst = Vec::new();
    for e in 0..=10 {
        let a = 10f64.powi(e);
        let lower = beta_lcdf::<f64>(&[0.5, a, a]);
        let upper = beta_lccdf::<f64>(&[0.5, a, a]);
        let err = ((lower - half).abs()).max((upper - half).abs()) / half.abs();
        worst.push((a, err));
        let bound = if a <= 1e6 {
            1e-13
        } else if a <= 1e7 {
            2e-12
        } else {
            3e-11
        };
        assert!(
            err <= bound,
            "I_0.5({a}, {a}): error {err:e} over {bound:e}"
        );
    }
    println!("I_0.5(a, a) relative errors: {worst:?}");
    for x in [1e-8, 0.3, 1.0, 2.5, 30.0, 700.0] {
        for (gamma, exponential) in [
            (
                gamma_lcdf::<f64>(&[x, 1.0, 2.0]),
                exponential_lcdf::<f64>(&[x, 2.0]),
            ),
            (
                gamma_lccdf::<f64>(&[x, 1.0, 2.0]),
                exponential_lccdf::<f64>(&[x, 2.0]),
            ),
        ] {
            assert!(
                (gamma - exponential).abs() <= 1e-14 * exponential.abs(),
                "Gamma(1, 2) at {x}: {gamma} against the exponential's {exponential}"
            );
        }
    }
    // Student's t with one degree of freedom is the Cauchy.
    for x in [-1e6, -30.0, -1.0, 0.2, 4.0, 1e8] {
        for (t, cauchy) in [
            (
                student_t_lcdf::<f64>(&[x, 1.0, 0.5, 2.0]),
                cauchy_lcdf::<f64>(&[x, 0.5, 2.0]),
            ),
            (
                student_t_lccdf::<f64>(&[x, 1.0, 0.5, 2.0]),
                cauchy_lccdf::<f64>(&[x, 0.5, 2.0]),
            ),
        ] {
            assert!(
                (t - cauchy).abs() <= 1e-14 * cauchy.abs(),
                "StudentT(1) at {x}: {t} against the Cauchy's {cauchy}"
            );
        }
    }
}

/// The ends of the supports for the distribution functions built on the
/// incomplete gamma and beta functions, and invalid parameters.
#[test]
fn incomplete_cdfs_at_the_ends() {
    let ninf = f64::NEG_INFINITY;
    for (lcdf, lccdf) in [
        (
            gamma_lcdf::<f64> as fn(&[f64]) -> f64,
            gamma_lccdf::<f64> as fn(&[f64]) -> f64,
        ),
        (inverse_gamma_lcdf::<f64>, inverse_gamma_lccdf::<f64>),
    ] {
        assert_eq!(lcdf(&[0.0, 2.0, 1.0]), ninf);
        assert_eq!(lccdf(&[0.0, 2.0, 1.0]), 0.0);
        assert_eq!(lcdf(&[-1.0, 2.0, 1.0]), ninf);
        assert_eq!(lcdf(&[f64::INFINITY, 2.0, 1.0]), 0.0);
        assert_eq!(lccdf(&[f64::INFINITY, 2.0, 1.0]), ninf);
        assert!(lcdf(&[1.0, 0.0, 1.0]).is_nan());
        assert!(lccdf(&[1.0, 2.0, -1.0]).is_nan());
    }
    assert_eq!(beta_lcdf::<f64>(&[0.0, 2.0, 3.0]), ninf);
    assert_eq!(beta_lcdf::<f64>(&[1.0, 2.0, 3.0]), 0.0);
    assert_eq!(beta_lccdf::<f64>(&[1.0, 2.0, 3.0]), ninf);
    assert_eq!(beta_lccdf::<f64>(&[-0.5, 2.0, 3.0]), 0.0);
    assert!(beta_lcdf::<f64>(&[0.5, 2.0, f64::INFINITY]).is_nan());
    assert_eq!(
        student_t_lcdf::<f64>(&[f64::NEG_INFINITY, 3.0, 0.0, 1.0]),
        ninf
    );
    assert_eq!(
        student_t_lccdf::<f64>(&[f64::INFINITY, 3.0, 0.0, 1.0]),
        ninf
    );
    assert_eq!(student_t_lcdf::<f64>(&[f64::INFINITY, 3.0, 0.0, 1.0]), 0.0);
    assert_eq!(
        student_t_lcdf::<f64>(&[2.0, 3.0, 2.0, 1.0]),
        -std::f64::consts::LN_2
    );
    assert!(student_t_lcdf::<f64>(&[2.0, -3.0, 2.0, 1.0]).is_nan());
    assert_eq!(half_student_t_lcdf::<f64>(&[0.0, 3.0, 1.0]), ninf);
    assert_eq!(half_student_t_lccdf::<f64>(&[0.0, 3.0, 1.0]), 0.0);
    assert_eq!(
        half_student_t_lccdf::<f64>(&[f64::INFINITY, 3.0, 1.0]),
        ninf
    );
    // The two tails are complements.
    for row in [[0.4, 3.0, 1.0], [7.0, 0.5, 2.0], [0.05, 40.0, 1.0]] {
        let (a, b) = (
            half_student_t_lcdf::<f64>(&row),
            half_student_t_lccdf::<f64>(&row),
        );
        assert!((a.exp() + b.exp() - 1.0).abs() < 1e-15, "{row:?}");
        let (a, b) = (gamma_lcdf::<f64>(&row), gamma_lccdf::<f64>(&row));
        assert!((a.exp() + b.exp() - 1.0).abs() < 1e-15, "{row:?}");
    }
}

#[test]
fn boundary_values_follow_the_density_limits() {
    // x = 0 for shapes below, at and above 1.
    assert_eq!(gamma_lpdf::<f64>(&[0.0, 0.5, 2.0]), f64::INFINITY);
    assert_eq!(gamma_lpdf::<f64>(&[0.0, 1.0, 2.0]), 2.0f64.ln());
    assert_eq!(gamma_lpdf::<f64>(&[0.0, 1.5, 2.0]), f64::NEG_INFINITY);
    assert_eq!(beta_lpdf::<f64>(&[1.0, 3.0, 1.0]), 3.0f64.ln());
    assert_eq!(exponential_lpdf::<f64>(&[0.0, 2.0]), 2.0f64.ln());
    assert_eq!(normal_lcdf::<f64>(&[f64::INFINITY, 0.0, 1.0]), 0.0);
    assert_eq!(
        normal_lccdf::<f64>(&[f64::INFINITY, 0.0, 1.0]),
        f64::NEG_INFINITY
    );
    assert_eq!(
        normal_lpdf::<f64>(&[f64::INFINITY, 0.0, 1.0]),
        f64::NEG_INFINITY
    );
}

/// An unbounded censoring limit: at `x = +inf` or `-inf` each distribution
/// function is 0 or `-inf`, and nothing moves it, so every partial is 0.
/// The scale partials were `0 * inf`, a NaN gradient that the sampler
/// rejects at every state.
#[test]
fn distribution_functions_at_an_infinite_variate_have_zero_partials() {
    let mut failures = Vec::new();
    macro_rules! check {
        ($($f:ident: [$($p:expr),+];)+) => {$(
            for x in [f64::INFINITY, f64::NEG_INFINITY] {
                let row = [x, $($p),+];
                let (value, g) = ad::value_and_gradient(|v| $f(v), &row);
                let limit = value == 0.0 || value == f64::NEG_INFINITY;
                if !limit || g.iter().any(|d| *d != 0.0) {
                    failures.push(format!("{}{row:?} = {value}, gradient {g:?}", stringify!($f)));
                }
            }
        )+};
    }
    check! {
        normal_lcdf: [0.5, 2.0];
        normal_lccdf: [0.5, 2.0];
        cauchy_lcdf: [0.5, 2.0];
        cauchy_lccdf: [0.5, 2.0];
        laplace_lcdf: [0.5, 2.0];
        laplace_lccdf: [0.5, 2.0];
        logistic_lcdf: [0.5, 2.0];
        logistic_lccdf: [0.5, 2.0];
        gumbel_lcdf: [0.5, 2.0];
        gumbel_lccdf: [0.5, 2.0];
        half_normal_lcdf: [2.0];
        half_normal_lccdf: [2.0];
        half_cauchy_lcdf: [2.0];
        half_cauchy_lccdf: [2.0];
        exponential_lcdf: [2.0];
        exponential_lccdf: [2.0];
        weibull_lcdf: [1.5, 2.0];
        weibull_lccdf: [1.5, 2.0];
        lognormal_lcdf: [0.5, 2.0];
        lognormal_lccdf: [0.5, 2.0];
        uniform_lcdf: [-1.0, 3.0];
        uniform_lccdf: [-1.0, 3.0];
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A NaN variate (a missing value passed by mistake) gives a value that is
/// not finite. The uniform density returned its usual `-ln(width)` for it,
/// because both of its support comparisons are false for NaN.
#[test]
fn a_nan_variate_gives_a_value_that_is_not_finite() {
    let nan = f64::NAN;
    let mut failures = Vec::new();
    macro_rules! check {
        ($($f:ident: [$($p:expr),+];)+) => {$(
            let row = [nan, $($p),+];
            let value = $f::<f64>(&row);
            if value.is_finite() {
                failures.push(format!("{}{row:?} = {value}", stringify!($f)));
            }
        )+};
    }
    check! {
        normal_lpdf: [0.5, 2.0];
        normal_lcdf: [0.5, 2.0];
        normal_lccdf: [0.5, 2.0];
        student_t_lpdf: [3.0, 0.5, 2.0];
        cauchy_lpdf: [0.5, 2.0];
        cauchy_lcdf: [0.5, 2.0];
        cauchy_lccdf: [0.5, 2.0];
        laplace_lpdf: [0.5, 2.0];
        laplace_lcdf: [0.5, 2.0];
        laplace_lccdf: [0.5, 2.0];
        logistic_lpdf: [0.5, 2.0];
        logistic_lcdf: [0.5, 2.0];
        logistic_lccdf: [0.5, 2.0];
        gumbel_lpdf: [0.5, 2.0];
        gumbel_lcdf: [0.5, 2.0];
        gumbel_lccdf: [0.5, 2.0];
        skew_normal_lpdf: [0.5, 2.0, 1.5];
        half_normal_lpdf: [2.0];
        half_normal_lcdf: [2.0];
        half_normal_lccdf: [2.0];
        half_cauchy_lpdf: [2.0];
        half_cauchy_lcdf: [2.0];
        half_cauchy_lccdf: [2.0];
        half_student_t_lpdf: [3.0, 2.0];
        exponential_lpdf: [2.0];
        exponential_lcdf: [2.0];
        exponential_lccdf: [2.0];
        gamma_lpdf: [1.5, 2.0];
        inverse_gamma_lpdf: [1.5, 2.0];
        weibull_lpdf: [1.5, 2.0];
        weibull_lcdf: [1.5, 2.0];
        weibull_lccdf: [1.5, 2.0];
        lognormal_lpdf: [0.5, 2.0];
        lognormal_lcdf: [0.5, 2.0];
        lognormal_lccdf: [0.5, 2.0];
        beta_lpdf: [1.5, 2.0];
        uniform_lpdf: [-1.0, 3.0];
        uniform_lcdf: [-1.0, 3.0];
        uniform_lccdf: [-1.0, 3.0];
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// At shape 1 a density `x^(shape - 1) ...` is finite at `x = 0`, and its
/// other partials are those of the limit there. Zero survival times under
/// an exponential-shaped gamma, Weibull or beta reach it. They were
/// recorded as 0, which turned the rate gradient of `Gamma(1, 2)` at
/// `[0, 0, 1]` from +0.5 to -0.5.
#[test]
fn a_zero_variate_at_shape_one_keeps_its_partials() {
    let close = |got: &[f64], want: &[f64]| {
        got.len() == want.len()
            && got
                .iter()
                .zip(want)
                .all(|(g, w)| (g - w).abs() <= 1e-15 * w.abs().max(1.0))
    };
    let y = [0.0, 0.0, 1.0];
    // 3 ln(beta) - beta: d/d beta = 3 / beta - 1.
    let (value, g) = ad::value_and_gradient(|v| Gamma::lpdf(&y, 1.0, v[0]), &[2.0]);
    assert!(
        close(&[value], &[3.0 * 2.0f64.ln() - 2.0]) && close(&g, &[0.5]),
        "{value} {g:?}"
    );
    // ln beta - beta x at x = 0: d/dx = -beta, d/d beta = 1 / beta.
    let (_, g) = ad::value_and_gradient(|v| Gamma::lpdf(v[0], 1.0, v[1]), &[0.0, 2.0]);
    assert!(close(&g, &[-2.0, 0.5]), "Gamma {g:?}");
    // -ln sigma - x / sigma: d/dx = -1 / sigma, d/d sigma = -1 / sigma.
    let (_, g) = ad::value_and_gradient(|v| Weibull::lpdf(v[0], 1.0, v[1]), &[0.0, 2.0]);
    assert!(close(&g, &[-0.5, -0.5]), "Weibull {g:?}");
    // ln b + (b - 1) ln(1 - x): d/dx = -(b - 1), d/db = 1 / b.
    let (_, g) = ad::value_and_gradient(|v| Beta::lpdf(v[0], 1.0, v[1]), &[0.0, 4.0]);
    assert!(close(&g, &[-3.0, 0.25]), "Beta at 0 {g:?}");
    // ln a + (a - 1) ln x at x = 1: d/dx = a - 1, d/da = 1 / a.
    let (_, g) = ad::value_and_gradient(|v| Beta::lpdf(v[0], v[1], 1.0), &[1.0, 4.0]);
    assert!(close(&g, &[3.0, 0.25]), "Beta at 1 {g:?}");
    // The shape partial does not exist there (the value jumps from +inf
    // below 1 to -inf above), so it is NaN.
    let (value, g) = ad::value_and_gradient(|v| Gamma::lpdf(0.0, v[0], 2.0), &[1.0]);
    assert!(value == 2.0f64.ln() && g[0].is_nan(), "{value} {g:?}");
}
