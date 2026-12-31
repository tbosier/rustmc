//! Discrete distributions: values against mpmath, partials against finite
//! differences, broadcasting, and seeded draws.

use super::super::*;
use super::reference_values::*;
use super::{check_gradient_tables, check_reference_cases, ReferenceCase};
use crate::ad::{self, Real};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Wraps a discrete distribution function as a function of its counts and
/// its real arguments, and of columns of each.
macro_rules! wrap {
    ($scalar:ident, $columns:ident, $f:path, [$($c:literal)+], [$($i:literal)+]) => {
        #[allow(dead_code)]
        fn $scalar<R: Real>(c: &[f64], a: &[R]) -> R {
            $f($(c[$c],)+ $(a[$i]),+)
        }
        #[allow(dead_code)]
        fn $columns<R: Real>(c: &[&[f64]], a: &[&[R]]) -> R {
            $f($(c[$c],)+ $(a[$i]),+)
        }
    };
}

wrap!(
    bernoulli_lpmf,
    bernoulli_lpmf_cols,
    Bernoulli::lpmf,
    [0],
    [0]
);
wrap!(
    bernoulli_lcdf,
    bernoulli_lcdf_cols,
    Bernoulli::lcdf,
    [0],
    [0]
);
wrap!(
    bernoulli_lccdf,
    bernoulli_lccdf_cols,
    Bernoulli::lccdf,
    [0],
    [0]
);
wrap!(
    bernoulli_logit_lpmf,
    bernoulli_logit_lpmf_cols,
    BernoulliLogit::lpmf,
    [0],
    [0]
);
wrap!(
    bernoulli_logit_lcdf,
    bernoulli_logit_lcdf_cols,
    BernoulliLogit::lcdf,
    [0],
    [0]
);
wrap!(
    bernoulli_logit_lccdf,
    bernoulli_logit_lccdf_cols,
    BernoulliLogit::lccdf,
    [0],
    [0]
);
wrap!(binomial_lpmf, binomial_lpmf_cols, Binomial::lpmf, [0 1], [0]);
wrap!(binomial_lcdf, binomial_lcdf_cols, Binomial::lcdf, [0 1], [0]);
wrap!(binomial_lccdf, binomial_lccdf_cols, Binomial::lccdf, [0 1], [0]);
wrap!(binomial_logit_lpmf, binomial_logit_lpmf_cols, BinomialLogit::lpmf, [0 1], [0]);
wrap!(binomial_logit_lcdf, binomial_logit_lcdf_cols, BinomialLogit::lcdf, [0 1], [0]);
wrap!(binomial_logit_lccdf, binomial_logit_lccdf_cols, BinomialLogit::lccdf, [0 1], [0]);
wrap!(poisson_lpmf, poisson_lpmf_cols, Poisson::lpmf, [0], [0]);
wrap!(poisson_lcdf, poisson_lcdf_cols, Poisson::lcdf, [0], [0]);
wrap!(poisson_lccdf, poisson_lccdf_cols, Poisson::lccdf, [0], [0]);
wrap!(
    poisson_log_lcdf,
    poisson_log_lcdf_cols,
    PoissonLog::lcdf,
    [0],
    [0]
);
wrap!(
    poisson_log_lccdf,
    poisson_log_lccdf_cols,
    PoissonLog::lccdf,
    [0],
    [0]
);
wrap!(
    poisson_log_lpmf,
    poisson_log_lpmf_cols,
    PoissonLog::lpmf,
    [0],
    [0]
);
wrap!(negative_binomial_lpmf, negative_binomial_lpmf_cols, NegativeBinomial::lpmf, [0], [0 1]);
wrap!(negative_binomial_lcdf, negative_binomial_lcdf_cols, NegativeBinomial::lcdf, [0], [0 1]);
wrap!(negative_binomial_lccdf, negative_binomial_lccdf_cols, NegativeBinomial::lccdf, [0], [0 1]);
wrap!(beta_binomial_lpmf, beta_binomial_lpmf_cols, BetaBinomial::lpmf, [0 1], [0 1]);
wrap!(
    geometric_lpmf,
    geometric_lpmf_cols,
    Geometric::lpmf,
    [0],
    [0]
);
wrap!(
    geometric_lcdf,
    geometric_lcdf_cols,
    Geometric::lcdf,
    [0],
    [0]
);
wrap!(
    geometric_lccdf,
    geometric_lccdf_cols,
    Geometric::lccdf,
    [0],
    [0]
);

macro_rules! reference_cases {
    ($($table:ident => $f:ident[$nc:literal], $tol:expr;)*) => {
        vec![$((
            stringify!($f),
            $table.iter().map(|r| r.as_slice()).collect::<Vec<_>>(),
            (|a: &[f64]| $f::<f64>(&a[..$nc], &a[$nc..])) as fn(&[f64]) -> f64,
            (|a: &[f64]| ad::value_and_gradient(|v| $f(&a[..$nc], v), &a[$nc..]).0)
                as fn(&[f64]) -> f64,
            $tol,
        )),*]
    };
}

fn discrete_reference_cases() -> Vec<ReferenceCase> {
    reference_cases! {
        BERNOULLI_LPMF => bernoulli_lpmf[1], 1e-15;
        BERNOULLI_LCDF => bernoulli_lcdf[1], 1e-15;
        BERNOULLI_LCCDF => bernoulli_lccdf[1], 1e-15;
        BERNOULLI_LOGIT_LPMF => bernoulli_logit_lpmf[1], 1e-15;
        BERNOULLI_LOGIT_LCDF => bernoulli_logit_lcdf[1], 1e-15;
        BERNOULLI_LOGIT_LCCDF => bernoulli_logit_lccdf[1], 1e-15;
        BINOMIAL_LPMF => binomial_lpmf[2], 1e-14;
        BINOMIAL_LOGIT_LPMF => binomial_logit_lpmf[2], 1e-14;
        BINOMIAL_LCDF => binomial_lcdf[2], 5e-14;
        BINOMIAL_LCCDF => binomial_lccdf[2], 5e-14;
        BINOMIAL_LOGIT_LCDF => binomial_logit_lcdf[2], 5e-14;
        BINOMIAL_LOGIT_LCCDF => binomial_logit_lccdf[2], 5e-14;
        POISSON_LPMF => poisson_lpmf[1], 1e-14;
        POISSON_LOG_LPMF => poisson_log_lpmf[1], 1e-14;
        POISSON_LCDF => poisson_lcdf[1], 7e-14;
        POISSON_LCCDF => poisson_lccdf[1], 7e-14;
        POISSON_LOG_LCDF => poisson_log_lcdf[1], 6e-14;
        POISSON_LOG_LCCDF => poisson_log_lccdf[1], 6e-14;
        NEGATIVE_BINOMIAL_LPMF => negative_binomial_lpmf[1], 1e-14;
        // A size of 1e-3 (1.1e-12).
        NEGATIVE_BINOMIAL_LCDF => negative_binomial_lcdf[1], 2e-12;
        NEGATIVE_BINOMIAL_LCCDF => negative_binomial_lccdf[1], 4e-13;
        // At n = a = b = 1e5 the Stirling corrections of the saddle-point form
        // are each about 1e4 and cancel to about 1e-12 absolute (2e-13
        // relative); the direct form loses about 1e-11 there.
        BETA_BINOMIAL_LPMF => beta_binomial_lpmf[2], 1e-12;
        GEOMETRIC_LPMF => geometric_lpmf[1], 1e-15;
        GEOMETRIC_LCDF => geometric_lcdf[1], 1e-14;
        GEOMETRIC_LCCDF => geometric_lccdf[1], 1e-15;
    }
}

#[test]
fn discrete_values_match_mpmath() {
    check_reference_cases(discrete_reference_cases());
}

macro_rules! gradient_tables {
    ($($table:ident => $f:ident[$nc:literal], $tol:expr;)*) => {
        vec![$((
            stringify!($f),
            $table.iter().map(|r| r.as_slice()).collect::<Vec<_>>(),
            $nc,
            (|c: &[f64], a: &[f64]| ad::value_and_gradient(|v| $f(c, v), a).1)
                as fn(&[f64], &[f64]) -> Vec<f64>,
            $tol,
        )),*]
    };
}

#[test]
fn discrete_cdf_partials_match_mpmath() {
    check_gradient_tables(gradient_tables! {
        POISSON_LCDF_GRAD => poisson_lcdf[1], 1.5e-13;
        POISSON_LCCDF_GRAD => poisson_lccdf[1], 1.5e-13;
        POISSON_LOG_LCDF_GRAD => poisson_log_lcdf[1], 1e-13;
        POISSON_LOG_LCCDF_GRAD => poisson_log_lccdf[1], 1e-13;
        BINOMIAL_LCDF_GRAD => binomial_lcdf[2], 6e-14;
        BINOMIAL_LCCDF_GRAD => binomial_lccdf[2], 6e-14;
        BINOMIAL_LOGIT_LCDF_GRAD => binomial_logit_lcdf[2], 5e-14;
        BINOMIAL_LOGIT_LCCDF_GRAD => binomial_logit_lccdf[2], 5e-14;
        // A size of 1e-3 with a mean of 1e3 (1.1e-12).
        NEGATIVE_BINOMIAL_LCDF_GRAD => negative_binomial_lcdf[1], 3e-12;
        NEGATIVE_BINOMIAL_LCCDF_GRAD => negative_binomial_lccdf[1], 3e-12;
    });
}

macro_rules! gradient_cases {
    ($failures:ident; $($f:ident: [$(($c:expr, $a:expr)),* $(,)?];)*) => {
        $(
            for (counts, point) in [$(($c.to_vec(), $a.to_vec())),*] {
                let counts: Vec<f64> = counts;
                if let Err(e) = ad::check_gradient(|v| $f(&counts, v), &point, 1e-6) {
                    $failures.push(format!("{}{counts:?}: {e}", stringify!($f)));
                }
            }
        )*
    };
}

#[test]
fn discrete_partials_match_finite_differences() {
    let mut failures: Vec<String> = Vec::new();
    gradient_cases! {
        failures;
        bernoulli_lpmf: [([0.0], [0.3]), ([1.0], [0.3]), ([1.0], [1e-4])];
        bernoulli_lcdf: [([0.0], [0.3])];
        bernoulli_lccdf: [([0.0], [0.3])];
        bernoulli_logit_lpmf: [([0.0], [0.3]), ([1.0], [-12.0]), ([0.0], [20.0])];
        bernoulli_logit_lcdf: [([0.0], [0.3])];
        bernoulli_logit_lccdf: [([0.0], [0.3])];
        binomial_lpmf: [([3.0, 10.0], [0.3]), ([0.0, 10.0], [0.3]), ([10.0, 10.0], [0.3]), ([400.0, 1000.0], [0.41])];
        binomial_logit_lpmf: [([3.0, 10.0], [-0.8]), ([0.0, 10.0], [2.0]), ([10.0, 10.0], [2.0]), ([1.0, 1000.0], [-9.0])];
        poisson_lpmf: [([0.0], [1.5]), ([3.0], [2.5]), ([1000.0], [950.0])];
        poisson_log_lpmf: [([0.0], [0.5]), ([3.0], [0.9]), ([1000.0], [6.9]), ([2.0], [-20.0])];
        negative_binomial_lpmf: [([0.0], [2.0, 1.0]), ([3.0], [2.0, 0.5]), ([10.0], [3.5, 7.0]), ([200.0], [180.0, 3e3]), ([5.0], [40.0, 0.05])];
        beta_binomial_lpmf: [([3.0, 10.0], [2.0, 3.0]), ([0.0, 10.0], [0.5, 0.5]), ([40.0, 100.0], [30.0, 70.0]), ([1.0, 30.0], [0.01, 2.0])];
        geometric_lpmf: [([0.0], [0.3]), ([5.0], [0.3]), ([200.0], [0.01])];
        poisson_lcdf: [([0.0], [1.5]), ([3.0], [2.5]), ([1000.0], [950.0]), ([2.0], [30.0])];
        poisson_lccdf: [([0.0], [1.5]), ([3.0], [2.5]), ([1000.0], [950.0]), ([30.0], [2.0])];
        poisson_log_lcdf: [([0.0], [0.5]), ([3.0], [0.9]), ([1000.0], [6.9])];
        poisson_log_lccdf: [([0.0], [0.5]), ([3.0], [0.9]), ([1000.0], [6.9])];
        binomial_lcdf: [([3.0, 10.0], [0.3]), ([0.0, 10.0], [0.3]), ([9.0, 10.0], [0.3]), ([400.0, 1000.0], [0.41])];
        binomial_lccdf: [([3.0, 10.0], [0.3]), ([0.0, 10.0], [0.3]), ([9.0, 10.0], [0.3]), ([400.0, 1000.0], [0.41])];
        binomial_logit_lcdf: [([3.0, 10.0], [-0.8]), ([0.0, 10.0], [2.0]), ([9.0, 10.0], [2.0])];
        binomial_logit_lccdf: [([3.0, 10.0], [-0.8]), ([0.0, 10.0], [2.0]), ([9.0, 10.0], [2.0])];
        negative_binomial_lcdf: [([0.0], [2.0, 1.0]), ([3.0], [2.0, 0.5]), ([10.0], [3.5, 7.0]), ([200.0], [180.0, 3e3]), ([5.0], [40.0, 0.05])];
        negative_binomial_lccdf: [([0.0], [2.0, 1.0]), ([3.0], [2.0, 0.5]), ([10.0], [3.5, 7.0]), ([200.0], [180.0, 3e3]), ([5.0], [40.0, 0.05])];
        geometric_lcdf: [([0.0], [0.3]), ([5.0], [0.3]), ([200.0], [0.01]), ([2.0], [1e-4])];
        geometric_lccdf: [([0.0], [0.3]), ([5.0], [0.3]), ([200.0], [0.01])];
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Counts and real arguments broadcast against each other: vector counts
/// with scalar parameters, vector counts with vector parameters, and one
/// count with vector parameters. Each call is the sum of the scalar calls,
/// and its gradient matches finite differences.
macro_rules! vectorized_cases {
    ($failures:ident; $($scalar:ident, $cols:ident: [$(($c:expr, $a:expr)),+ $(,)?];)*) => {
        $({
            let rows: Vec<(Vec<f64>, Vec<f64>)> = vec![$(($c.to_vec(), $a.to_vec())),+];
            let (nc, nr, n) = (rows[0].0.len(), rows[0].1.len(), rows.len());
            for layout in 0..3 {
                let count_cols: Vec<Vec<f64>> = (0..nc)
                    .map(|j| if layout == 2 { vec![rows[0].0[j]] } else { rows.iter().map(|r| r.0[j]).collect() })
                    .collect();
                let real_cols: Vec<Vec<f64>> = (0..nr)
                    .map(|j| if layout == 0 { vec![rows[0].1[j]] } else { rows.iter().map(|r| r.1[j]).collect() })
                    .collect();
                let pick = |col: &Vec<f64>, i: usize| col[if col.len() == 1 { 0 } else { i }];
                let expected: f64 = (0..n)
                    .map(|i| {
                        let c: Vec<f64> = count_cols.iter().map(|col| pick(col, i)).collect();
                        let a: Vec<f64> = real_cols.iter().map(|col| pick(col, i)).collect();
                        $scalar::<f64>(&c, &a)
                    })
                    .sum();
                let counts: Vec<&[f64]> = count_cols.iter().map(Vec::as_slice).collect();
                let flat: Vec<f64> = real_cols.concat();
                let lengths: Vec<usize> = real_cols.iter().map(Vec::len).collect();
                let got = {
                    let reals: Vec<&[f64]> = real_cols.iter().map(Vec::as_slice).collect();
                    $cols::<f64>(&counts, &reals)
                };
                assert!(
                    (got - expected).abs() <= 1e-13 * expected.abs().max(1.0),
                    "{} layout {layout}: {got} against the scalar sum {expected}",
                    stringify!($cols)
                );
                let result = ad::check_gradient(
                    |v| {
                        let mut reals = Vec::new();
                        let mut start = 0;
                        for len in &lengths {
                            reals.push(&v[start..start + len]);
                            start += len;
                        }
                        $cols(&counts, &reals)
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
fn discrete_vectorized_calls_are_sums_with_matching_gradients() {
    let mut failures: Vec<String> = Vec::new();
    vectorized_cases! {
        failures;
        bernoulli_lpmf, bernoulli_lpmf_cols: [([0.0], [0.3]), ([1.0], [0.6]), ([1.0], [0.2])];
        bernoulli_logit_lpmf, bernoulli_logit_lpmf_cols: [([0.0], [0.3]), ([1.0], [-1.6]), ([1.0], [2.2])];
        binomial_lpmf, binomial_lpmf_cols: [([3.0, 10.0], [0.3]), ([0.0, 4.0], [0.6]), ([7.0, 9.0], [0.2])];
        binomial_logit_lpmf, binomial_logit_lpmf_cols: [([3.0, 10.0], [0.3]), ([0.0, 4.0], [-1.6]), ([7.0, 9.0], [2.2])];
        poisson_lpmf, poisson_lpmf_cols: [([3.0], [2.3]), ([0.0], [0.6]), ([17.0], [12.0])];
        poisson_log_lpmf, poisson_log_lpmf_cols: [([3.0], [0.3]), ([0.0], [-1.6]), ([17.0], [2.2])];
        negative_binomial_lpmf, negative_binomial_lpmf_cols: [([3.0], [2.3, 1.5]), ([0.0], [0.6, 4.0]), ([17.0], [12.0, 0.7])];
        beta_binomial_lpmf, beta_binomial_lpmf_cols: [([3.0, 10.0], [2.3, 1.5]), ([0.0, 4.0], [0.6, 4.0]), ([7.0, 9.0], [12.0, 0.7])];
        geometric_lpmf, geometric_lpmf_cols: [([3.0], [0.3]), ([0.0], [0.6]), ([17.0], [0.05])];
        geometric_lcdf, geometric_lcdf_cols: [([3.0], [0.3]), ([0.0], [0.6]), ([17.0], [0.05])];
        geometric_lccdf, geometric_lccdf_cols: [([3.0], [0.3]), ([0.0], [0.6]), ([17.0], [0.05])];
        poisson_lcdf, poisson_lcdf_cols: [([3.0], [2.3]), ([0.0], [0.6]), ([17.0], [12.0])];
        poisson_lccdf, poisson_lccdf_cols: [([3.0], [2.3]), ([0.0], [0.6]), ([17.0], [12.0])];
        poisson_log_lcdf, poisson_log_lcdf_cols: [([3.0], [0.3]), ([0.0], [-1.6]), ([17.0], [2.2])];
        poisson_log_lccdf, poisson_log_lccdf_cols: [([3.0], [0.3]), ([0.0], [-1.6]), ([17.0], [2.2])];
        binomial_lcdf, binomial_lcdf_cols: [([3.0, 10.0], [0.3]), ([0.0, 4.0], [0.6]), ([7.0, 9.0], [0.2])];
        binomial_lccdf, binomial_lccdf_cols: [([3.0, 10.0], [0.3]), ([0.0, 4.0], [0.6]), ([7.0, 9.0], [0.2])];
        binomial_logit_lcdf, binomial_logit_lcdf_cols: [([3.0, 10.0], [0.3]), ([0.0, 4.0], [-1.6]), ([7.0, 9.0], [2.2])];
        binomial_logit_lccdf, binomial_logit_lccdf_cols: [([3.0, 10.0], [0.3]), ([0.0, 4.0], [-1.6]), ([7.0, 9.0], [2.2])];
        negative_binomial_lcdf, negative_binomial_lcdf_cols: [([3.0], [2.3, 1.5]), ([0.0], [0.6, 4.0]), ([17.0], [12.0, 0.7])];
        negative_binomial_lccdf, negative_binomial_lccdf_cols: [([3.0], [2.3, 1.5]), ([0.0], [0.6, 4.0]), ([17.0], [12.0, 0.7])];
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Each discrete distribution function is the running sum of its mass
/// function, from both ends: `P(K <= k)` from the bottom and `P(K > k)` as
/// one minus it, over the counts that carry the mass.
#[test]
fn discrete_cdfs_are_running_sums_of_the_mass() {
    type Mass = fn(&[f64], &[f64]) -> f64;
    // Name, lpmf, lcdf, lccdf, the count arguments other than k, and the
    // real parameters.
    type Case = (&'static str, Mass, Mass, Mass, Vec<f64>, Vec<f64>);
    let cases: [Case; 6] = [
        (
            "Poisson",
            poisson_lpmf::<f64>,
            poisson_lcdf::<f64>,
            poisson_lccdf::<f64>,
            vec![],
            vec![3.7],
        ),
        (
            "PoissonLog",
            poisson_log_lpmf::<f64>,
            poisson_log_lcdf::<f64>,
            poisson_log_lccdf::<f64>,
            vec![],
            vec![1.2],
        ),
        (
            "Binomial",
            binomial_lpmf::<f64>,
            binomial_lcdf::<f64>,
            binomial_lccdf::<f64>,
            vec![30.0],
            vec![0.37],
        ),
        (
            "BinomialLogit",
            binomial_logit_lpmf::<f64>,
            binomial_logit_lcdf::<f64>,
            binomial_logit_lccdf::<f64>,
            vec![30.0],
            vec![-0.4],
        ),
        (
            "NegativeBinomial",
            negative_binomial_lpmf::<f64>,
            negative_binomial_lcdf::<f64>,
            negative_binomial_lccdf::<f64>,
            vec![],
            vec![4.5, 2.2],
        ),
        (
            "NegativeBinomial",
            negative_binomial_lpmf::<f64>,
            negative_binomial_lcdf::<f64>,
            negative_binomial_lccdf::<f64>,
            vec![],
            vec![0.8, 0.3],
        ),
    ];
    for (name, lpmf, lcdf, lccdf, trials, params) in cases {
        let mut total = 0.0;
        for k in 0..30 {
            let mut counts = vec![k as f64];
            counts.extend(&trials);
            total += lpmf(&counts, &params).exp();
            let cdf = lcdf(&counts, &params).exp();
            assert!(
                (cdf - total).abs() <= 1e-14,
                "{name} P(K <= {k}): {cdf} against the sum {total}"
            );
            let ccdf = lccdf(&counts, &params).exp();
            assert!(
                (ccdf - (1.0 - total)).abs() <= 1e-14,
                "{name} P(K > {k}): {ccdf} against {}",
                1.0 - total
            );
            // A count that is not whole counts as its floor.
            counts[0] += 0.5;
            assert_eq!(
                lcdf(&counts, &params),
                lcdf(
                    &[k as f64]
                        .iter()
                        .chain(&trials)
                        .copied()
                        .collect::<Vec<_>>(),
                    &params
                )
            );
        }
    }
}

/// The ends: counts below zero and at or above the number of trials, rates
/// and probabilities at the edges of their ranges, and invalid arguments.
#[test]
fn discrete_cdfs_at_the_ends() {
    let ninf = f64::NEG_INFINITY;
    assert_eq!(poisson_lcdf::<f64>(&[-1.0], &[2.0]), ninf);
    assert_eq!(poisson_lccdf::<f64>(&[-1.0], &[2.0]), 0.0);
    assert_eq!(poisson_lcdf::<f64>(&[3.0], &[0.0]), 0.0);
    assert_eq!(poisson_lccdf::<f64>(&[3.0], &[0.0]), ninf);
    assert!(poisson_lcdf::<f64>(&[f64::NAN], &[2.0]).is_nan());
    assert!(poisson_lcdf::<f64>(&[1.0], &[-2.0]).is_nan());
    // P(K <= 0) = exp(-lambda), out to rates where the incomplete gamma
    // function's shape is small and its argument large.
    for lambda in [1e-3, 1.5, 40.0, 700.0, 1e6] {
        let v = poisson_lcdf::<f64>(&[0.0], &[lambda]);
        assert!((v + lambda).abs() <= 1e-14 * lambda, "{lambda}: {v}");
    }
    // d ln P(K <= 0) / d lambda = -1 at lambda = 0, as everywhere.
    let (_, g) = ad::value_and_gradient(|v| poisson_lcdf(&[0.0], v), &[0.0]);
    assert_eq!(g, vec![-1.0]);
    assert_eq!(poisson_log_lcdf::<f64>(&[2.0], &[f64::NEG_INFINITY]), 0.0);
    assert_eq!(poisson_log_lccdf::<f64>(&[2.0], &[f64::NEG_INFINITY]), ninf);
    // Where exp(eta) underflows, ln P(K > k) keeps its leading term.
    let deep = poisson_log_lccdf::<f64>(&[2.0], &[-800.0]);
    assert!((deep - (-2400.0 - 6.0f64.ln())).abs() < 1e-12, "{deep}");
    assert_eq!(binomial_lcdf::<f64>(&[10.0, 10.0], &[0.3]), 0.0);
    assert_eq!(binomial_lccdf::<f64>(&[10.0, 10.0], &[0.3]), ninf);
    assert_eq!(binomial_lcdf::<f64>(&[-1.0, 10.0], &[0.3]), ninf);
    assert_eq!(binomial_lcdf::<f64>(&[2.0, 10.0], &[0.0]), 0.0);
    assert_eq!(binomial_lccdf::<f64>(&[2.0, 10.0], &[0.0]), ninf);
    assert_eq!(binomial_lcdf::<f64>(&[2.0, 10.0], &[1.0]), ninf);
    assert_eq!(binomial_lccdf::<f64>(&[2.0, 10.0], &[1.0]), 0.0);
    assert!(binomial_lcdf::<f64>(&[2.0, 10.5], &[0.3]).is_nan());
    // The partials at the ends of [0, 1] are the one-sided limits.
    let (_, g) = ad::value_and_gradient(|v| binomial_lcdf(&[0.0, 10.0], v), &[0.0]);
    assert_eq!(g, vec![-10.0]);
    let (_, g) = ad::value_and_gradient(|v| binomial_lccdf(&[9.0, 10.0], v), &[1.0]);
    assert_eq!(g, vec![10.0]);
    assert_eq!(negative_binomial_lcdf::<f64>(&[-1.0], &[2.0, 1.0]), ninf);
    assert_eq!(negative_binomial_lccdf::<f64>(&[-1.0], &[2.0, 1.0]), 0.0);
    assert!(negative_binomial_lcdf::<f64>(&[1.0], &[2.0, 0.0]).is_nan());
}

/// Concretely-f64 calls with an `f64` argument need a generic function
/// around them (see `Arg`).
fn poisson<R: Real, C: Counts>(k: C, lambda: f64) -> R {
    Poisson::lpmf(k, lambda)
}

fn binomial<R: Real, C: Counts, D: Counts>(k: C, n: D, p: f64) -> R {
    Binomial::lpmf(k, n, p)
}

/// The negative binomial mass with a size that is not a whole number and
/// is much larger than the count, against mpmath at 50 digits: `k + phi`
/// rounds to the spacing of `phi`, so a `k` recovered from it loses digits.
#[test]
fn negative_binomial_keeps_a_count_far_below_a_fractional_size() {
    let cases = [
        // k + phi - phi is 3.0000000000001137, 2.9999999998835847 and
        // 7.00000000372529 for these three.
        (3.0, 0.5, 1023.9, -4.369616005867094),
        (3.0, 0.5, 1048575.9, -4.37119946118895),
        (7.0, 2.0, 33554431.7, -5.673130828924924),
    ];
    let mut failures = Vec::new();
    for (k, mu, phi, want) in cases {
        let got = negative_binomial_lpmf::<f64>(&[k], &[mu, phi]);
        let e = (got - want).abs() / want.abs().max(1.0);
        if e.is_nan() || e >= 1e-14 {
            failures.push(format!(
                "({k}, {mu}, {phi}) = {got:e}, mpmath {want:e}, error {e:e}"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn counts_take_integer_types_and_reject_fractions() {
    let k_u64: [u64; 3] = [0, 3, 7];
    let k_i32 = vec![0i32, 3, 7];
    let k_f64 = [0.0, 3.0, 7.0];
    let a: f64 = poisson(&k_u64, 2.5);
    let b: f64 = poisson(&k_i32, 2.5);
    let c: f64 = poisson(k_f64.as_slice(), 2.5);
    assert_eq!(a, b);
    assert_eq!(a, c);
    let d: f64 = poisson(&[0.5f64][..], 2.5);
    assert_eq!(d, f64::NEG_INFINITY);
    let e: f64 = poisson(-1i64, 2.5);
    assert_eq!(e, f64::NEG_INFINITY);
    // Trials that are not whole are an invalid parameter.
    let f: f64 = binomial(1u32, 2.5f64, 0.3);
    assert!(f.is_nan());
    // A count above 2^53 is not representable exactly.
    let g: f64 = poisson(u64::MAX, 2.5);
    assert_eq!(g, f64::NEG_INFINITY);
    // Including just above it, where the integer would round to 2^53 if
    // converted before the check; 2^53 itself is exact and allowed.
    let limit = 1u64 << 53;
    let above: f64 = poisson(limit + 1, 2.5);
    assert_eq!(above, f64::NEG_INFINITY);
    let at: f64 = poisson(limit, 2.5);
    assert!(at.is_finite());
    let trials_above: f64 = binomial(limit, limit + 1, 1.0);
    assert!(trials_above.is_nan());
    let signed_above: f64 = poisson(limit as i64 + 1, 2.5);
    assert_eq!(signed_above, f64::NEG_INFINITY);
}

#[test]
#[should_panic(
    expected = "Binomial::lpmf: argument 1 has 2 elements, but an earlier argument has 3"
)]
fn mismatched_count_lengths_panic() {
    let _: f64 = binomial(&[1u32, 2, 3], &[4u32, 5], 0.3);
}

// ---------------------------------------------------------------------------
// Draws. As in `sampling.rs`: the mean within 4.5 MCSE of the exact mean,
// the mean squared deviation within 4.5 MCSE of the exact variance, and a
// Kolmogorov-Smirnov distance against the exact distribution function
// (summed from the mass function, which the tests above check) below
// 1.95 / sqrt(N). For a discrete distribution the KS test is conservative:
// its false-alarm rate is below the continuous one.
// ---------------------------------------------------------------------------

const N: usize = 200_000;
const Z: f64 = 4.5;

fn draws(seed: u64, mut draw: impl FnMut(&mut ChaCha8Rng) -> Result<u64, String>) -> Vec<u64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..N).map(|_| draw(&mut rng).unwrap()).collect()
}

fn check(name: &str, x: &[u64], mean: f64, variance: f64, lpmf: impl Fn(u64) -> f64) {
    let values: Vec<f64> = x.iter().map(|&k| k as f64).collect();
    let n = values.len() as f64;
    let stats = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / n;
        let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        (m, sd / n.sqrt())
    };
    let (m, mcse) = stats(&values);
    let squared: Vec<f64> = values.iter().map(|v| (v - mean).powi(2)).collect();
    let (ms, mcse_s) = stats(&squared);
    let (zm, zv) = ((m - mean) / mcse, (ms - variance) / mcse_s);
    // KS over the support up to the largest draw.
    let max = *x.iter().max().unwrap();
    let mut counts = vec![0usize; max as usize + 1];
    for &k in x {
        counts[k as usize] += 1;
    }
    let (mut empirical, mut exact, mut d) = (0.0, 0.0, 0.0f64);
    for (k, c) in counts.iter().enumerate() {
        empirical += *c as f64 / n;
        exact += lpmf(k as u64).exp();
        d = d.max((empirical - exact).abs());
    }
    let ks = d * n.sqrt();
    println!("{name}: mean {zm:+.2} MCSE, variance {zv:+.2} MCSE, sqrt(N) KS {ks:.3}");
    assert!(zm.abs() < Z, "{name}: mean {zm:.2} MCSE from {mean}");
    assert!(
        zv.abs() < Z,
        "{name}: variance {zv:.2} MCSE from {variance}"
    );
    assert!(ks < 1.95, "{name}: sqrt(N) KS distance {ks:.3}");
}

#[test]
fn discrete_draws_match_exact_moments_and_distribution_functions() {
    let x = draws(40, |r| Bernoulli::sample(0.3, r));
    check("Bernoulli", &x, 0.3, 0.21, |k| {
        bernoulli_lpmf::<f64>(&[k as f64], &[0.3])
    });

    let x = draws(41, |r| BernoulliLogit::sample(-0.4, r));
    let p = 1.0 / (1.0 + 0.4f64.exp());
    check("BernoulliLogit", &x, p, p * (1.0 - p), |k| {
        bernoulli_logit_lpmf::<f64>(&[k as f64], &[-0.4])
    });

    let x = draws(42, |r| Binomial::sample(30, 0.35, r));
    check("Binomial", &x, 10.5, 30.0 * 0.35 * 0.65, |k| {
        binomial_lpmf::<f64>(&[k as f64, 30.0], &[0.35])
    });

    let x = draws(43, |r| BinomialLogit::sample(12, 1.1, r));
    let p = 1.0 / (1.0 + (-1.1f64).exp());
    check("BinomialLogit", &x, 12.0 * p, 12.0 * p * (1.0 - p), |k| {
        binomial_logit_lpmf::<f64>(&[k as f64, 12.0], &[1.1])
    });

    for (seed, lambda) in [(44, 3.2), (45, 250.0)] {
        let x = draws(seed, |r| Poisson::sample(lambda, r));
        check(&format!("Poisson({lambda})"), &x, lambda, lambda, |k| {
            poisson_lpmf::<f64>(&[k as f64], &[lambda])
        });
    }

    let x = draws(46, |r| PoissonLog::sample(1.5, r));
    let rate = 1.5f64.exp();
    check("PoissonLog", &x, rate, rate, |k| {
        poisson_log_lpmf::<f64>(&[k as f64], &[1.5])
    });

    for (seed, mu, phi) in [(47, 4.0, 1.5), (48, 30.0, 200.0), (49, 2.0, 0.3)] {
        let x = draws(seed, |r| NegativeBinomial::sample(mu, phi, r));
        check(
            &format!("NegativeBinomial({mu}, {phi})"),
            &x,
            mu,
            mu + mu * mu / phi,
            |k| negative_binomial_lpmf::<f64>(&[k as f64], &[mu, phi]),
        );
    }

    let (n, a, b) = (20.0, 2.0, 3.5);
    let x = draws(50, |r| BetaBinomial::sample(20, a, b, r));
    let mean = n * a / (a + b);
    let variance = n * a * b * (a + b + n) / ((a + b).powi(2) * (a + b + 1.0));
    check("BetaBinomial", &x, mean, variance, |k| {
        beta_binomial_lpmf::<f64>(&[k as f64, n], &[a, b])
    });

    let x = draws(51, |r| Geometric::sample(0.2, r));
    check("Geometric", &x, 0.8 / 0.2, 0.8 / 0.04, |k| {
        geometric_lpmf::<f64>(&[k as f64], &[0.2])
    });
}

#[test]
fn discrete_samplers_reject_invalid_parameters() {
    let mut rng = ChaCha8Rng::seed_from_u64(2);
    assert!(Bernoulli::sample(1.5, &mut rng).is_err());
    assert!(Poisson::sample(-1.0, &mut rng).is_err());
    assert!(NegativeBinomial::sample(1.0, 0.0, &mut rng).is_err());
    assert!(Geometric::sample(0.0, &mut rng).is_err());
    assert!(BetaBinomial::sample(5, -1.0, 1.0, &mut rng)
        .unwrap_err()
        .starts_with("BetaBinomial::sample"));
}

/// Log masses against mpmath at 60 digits, to 2e-14 relative above 1 in
/// size and absolute below (the beta-binomial at `a = 0.01` subtracts two
/// log-gammas near 4.6 and is off by 1.5e-14 with or without the change):
///
/// - The negative binomial with a size far above the count, where
///   `ln Γ(k + phi) - ln Γ(phi) - k ln phi` was taken as
///   `ln_1p(k (k - 1) / (2 phi))`. The sum is `k (k - 1) / (2 phi)` itself
///   less `k (k - 1) (2k - 1) / (12 phi^2)`, and the `ln_1p` was off by
///   about the square of its argument: 1.3e-11 at k = 1e6, phi = 1e17, and
///   a factor of 3.6e-10 in the mass at k = 1e12, phi = 2e22.
/// - The beta-binomial with a small shape, where `ln Γ(k + a)` was formed
///   as `ln Γ((k + 1) + (a - 1))`, which rounds `a` away at `k = 0`. At
///   `a = 1e-17` the mass was `+inf`.
#[test]
fn log_masses_keep_a_large_size_and_a_small_shape() {
    let mut failures = Vec::new();
    let mut compare = |name: String, got: f64, want: f64| {
        let e = (got - want).abs() / want.abs().max(1.0);
        if e.is_nan() || e >= 2e-14 {
            failures.push(format!("{name} = {got:e}, mpmath {want:e}, error {e:e}"));
        }
    };
    for (k, mu, phi, want) in [
        (1e5, 1e5, 1e16, -6.67540209902812),
        (1e6, 1e6, 1e17, -7.826693895525143),
        (1e12, 1e12, 2e22, -14.73444909119403),
        (40.0, 30.0, 1e12, -4.27274444824118),
    ] {
        let got = negative_binomial_lpmf::<f64>(&[k], &[mu, phi]);
        compare(format!("NegativeBinomial({k}; {mu}, {phi})"), got, want);
    }
    for (k, n, a, b, want) in [
        (0.0, 10.0, 1e-9, 1.0, -2.92896825319337e-9),
        (0.0, 10.0, 1e-17, 1e-17, -std::f64::consts::LN_2),
        (0.0, 20.0, 0.01, 2.0, -0.02642373229369872),
        (3.0, 50.0, 1e-3, 0.5, -7.979963151483723),
        (10.0, 10.0, 0.5, 1e-6, -4.26650864287929e-6),
    ] {
        let got = beta_binomial_lpmf::<f64>(&[k, n], &[a, b]);
        compare(format!("BetaBinomial({k}, {n}; {a}, {b})"), got, want);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// More than `2^31 - 1` trials with a mean below 10: rand_distr leaves its
/// inversion sampler above `i32::MAX` trials, and its BTPE sampler is not
/// valid there (at `n = 2^31`, `p = 2^-31` a region area is negative and
/// it panics). The draws must match the moments and the mass.
#[test]
fn binomial_draws_with_many_trials_and_a_small_mean() {
    let n = 1u64 << 31;
    let tiny = 2f64.powi(-31);
    for (seed, p) in [(52, tiny), (53, 7.0 * tiny)] {
        let x = draws(seed, |r| Binomial::sample(n, p, r));
        let (nf, mean) = (n as f64, n as f64 * p);
        check(
            &format!("Binomial({n}, {p:e})"),
            &x,
            mean,
            mean * (1.0 - p),
            |k| binomial_lpmf::<f64>(&[k as f64, nf], &[p]),
        );
    }
    // p near 1: the failures are the small-mean count.
    let x = draws(54, |r| Binomial::sample(n, 1.0 - 3.0 * tiny, r));
    let failures: Vec<u64> = x.iter().map(|&k| n - k).collect();
    let q = 3.0 * tiny;
    check(
        "Binomial failures",
        &failures,
        n as f64 * q,
        n as f64 * q * (1.0 - q),
        |j| binomial_lpmf::<f64>(&[j as f64, n as f64], &[q]),
    );
}

/// Draws whose uniform is above nearly all of the mass. rand_distr's inversion
/// never returned here, because its masses add up to 1 - 5e-8. The exact quantile
/// at 1 - 2^-26 is 14; at 1 - 2^-53, the largest uniform, it is 22 but rests on
/// rounding. At `n = 1000` it is above all of the masses for some of these `p`,
/// and the draw needs a second uniform, here 1/2.
#[test]
fn a_binomial_draw_ends_whatever_the_uniform() {
    let draw = |n, p, bits: u64| {
        let mut uniforms = rand::rngs::mock::StepRng::new(bits, 1 << 63);
        Binomial::sample(n, p, &mut uniforms).unwrap()
    };
    let (n, p, high) = (1_000_000_000, 2e-9, u64::MAX << 38);
    assert_eq!((draw(n, p, high), n - draw(n, 1.0 - p, high)), (14, 14));
    assert!(draw(n, p, u64::MAX) < 30);
    for i in 1..100 {
        assert!(draw(1000, f64::from(i) * 1e-4, u64::MAX) < 60);
    }

    // A certain outcome leaves the generator, and so later draws, alone.
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    assert_eq!(Binomial::sample(8, 0.0, &mut rng), Ok(0));
    assert_eq!(Binomial::sample(8, 1.0, &mut rng), Ok(8));
    assert_eq!(rng, ChaCha8Rng::seed_from_u64(1));
}

/// Odd counts come up half the time however large the count, also where `n p`
/// has no bits left for a fraction or, above 2^53, for every whole number.
#[test]
fn large_binomial_draws_are_odd_half_the_time() {
    for n in [1u64 << 40, 1 << 52, (1 << 53) - 1, u64::MAX] {
        for p in [0.5, 0.3, 0.7] {
            let mut rng = ChaCha8Rng::seed_from_u64(80);
            let (mean, sd) = (n as f64 * p, (n as f64 * p * (1.0 - p)).sqrt());
            let (mut odd, mut sum, mut squares) = ([0.0; 2], 0.0, 0.0);
            for _ in 0..100_000 {
                let x = Binomial::sample(n, p, &mut rng).unwrap();
                let z = (x as f64 - mean) / sd;
                odd[usize::from(z > 0.0)] += (x % 2) as f64;
                sum += z;
                squares += z * z;
            }
            // Five standard errors each: 25,000 odd counts on either side.
            for count in odd {
                assert!((count - 25_000.0).abs() < 700.0, "n {n}, p {p}: {odd:?}");
            }
            assert!(sum.abs() < 1_600.0, "n {n}, p {p}: {sum}");
            assert!((squares - 1e5).abs() < 2_300.0, "n {n}, p {p}: {squares}");
        }
    }
}

/// Every outcome against its exact probability by chi-square, on both sides of
/// a mean of 10, where the method changes, and up to the largest counts a runoff
/// fit takes. rand_distr gave no successes twice their probability above a mean
/// of 10, and was off by more than sampling error from about 1e14 trials.
#[test]
fn binomial_draws_match_every_probability() {
    const DRAWS: usize = 2_000_000;
    for (case, (n, mean)) in [
        (20u64, 5.0),
        (20, 9.9),
        (20, 10.0),
        (1_000_000, 9.9),
        (1_000_000, 10.1),
        (100, 40.0),
        (1_000_000_000, 40.0),
        (9_000_000_000_000_000, 9.9),
        (9_000_000_000_000_000, 1000.0),
    ]
    .into_iter()
    .enumerate()
    {
        let p = mean / n as f64;
        for flip in [false, true] {
            // Next to 1, `1 - p` rounds, and `p` with it.
            let (asked, p) = if flip {
                (1.0 - p, 1.0 - (1.0 - p))
            } else {
                (p, p)
            };
            let mut rng = ChaCha8Rng::seed_from_u64(60 + 2 * case as u64 + u64::from(flip));
            let mut counts = [0.0; 1300];
            for _ in 0..DRAWS {
                let x = Binomial::sample(n, asked, &mut rng).unwrap();
                counts[if flip { n - x } else { x }.min(1299) as usize] += 1.0;
            }
            // Outcomes expected fewer than 20 times are pooled.
            let (mut chi_square, mut cells) = (0.0, -1.0);
            let (mut rare, mut rare_expected) = (0.0, 0.0);
            for (k, count) in counts.into_iter().enumerate() {
                let mass = binomial_lpmf::<f64>(&[k as f64, n as f64], &[p]).exp();
                let expected = DRAWS as f64 * mass;
                if expected < 20.0 {
                    rare += count;
                    rare_expected += expected;
                } else {
                    chi_square += (count - expected).powi(2) / expected;
                    cells += 1.0;
                }
            }
            chi_square += (rare - rare_expected).powi(2) / rare_expected;
            cells += 1.0;
            let z = (chi_square - cells) / f64::sqrt(2.0 * cells);
            println!("n {n}, mean {mean}, flip {flip}: chi-square {chi_square:.1} on {cells}");
            assert!(
                z < 6.0,
                "n {n}, mean {mean}, flip {flip}: {chi_square} on {cells}"
            );
        }
    }
}
