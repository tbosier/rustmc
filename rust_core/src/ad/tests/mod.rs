//! Tests of the `ad` module: every operator and function against finite
//! differences, the special functions and their derivatives against mpmath,
//! and the tape's bookkeeping.

use super::*;
use crate::numerics;

mod reference_values;
use reference_values::{ERF, GAMMA, LOGISTIC, NORMAL, TANH};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// A function of one argument, applicable to any `Real`.
#[derive(Clone, Copy, Debug)]
enum Unary {
    Neg,
    Exp,
    Ln,
    Ln1p,
    ExpM1,
    Sqrt,
    Abs,
    Sin,
    Cos,
    Tanh,
    Sigmoid,
    LogSigmoid,
    Softplus,
    LnGamma,
    Digamma,
    Erf,
    Erfc,
    NormalCdf,
    NormalLogCdf,
    Powi(i32),
    /// `x^c` with a constant exponent.
    PowConstExponent(f64),
    /// `c^x` with a constant base.
    PowConstBase(f64),
}

impl Unary {
    fn apply<R: Real>(self, x: R) -> R {
        match self {
            Unary::Neg => -x,
            Unary::Exp => x.exp(),
            Unary::Ln => x.ln(),
            Unary::Ln1p => x.ln_1p(),
            Unary::ExpM1 => x.exp_m1(),
            Unary::Sqrt => x.sqrt(),
            Unary::Abs => x.abs(),
            Unary::Sin => x.sin(),
            Unary::Cos => x.cos(),
            Unary::Tanh => x.tanh(),
            Unary::Sigmoid => x.sigmoid(),
            Unary::LogSigmoid => x.log_sigmoid(),
            Unary::Softplus => x.softplus(),
            Unary::LnGamma => x.ln_gamma(),
            Unary::Digamma => x.digamma(),
            Unary::Erf => x.erf(),
            Unary::Erfc => x.erfc(),
            Unary::NormalCdf => x.std_normal_cdf(),
            Unary::NormalLogCdf => x.std_normal_log_cdf(),
            Unary::Powi(n) => x.powi(n),
            Unary::PowConstExponent(c) => x.powf(R::from_f64(c)),
            Unary::PowConstBase(c) => R::from_f64(c).powf(x),
        }
    }

    /// Points where the function is smooth over a finite-difference step,
    /// including each function's far tails where a step still resolves
    /// them. The extreme tails are checked against mpmath below instead.
    fn smooth_points(self) -> Vec<f64> {
        match self {
            Unary::Neg => vec![-2.0, 0.0, 3.0],
            Unary::Exp | Unary::ExpM1 => vec![-30.0, -1.0, -1e-8, 0.0, 1e-8, 0.5, 3.0, 30.0],
            Unary::Ln => vec![0.05, 0.5, 1.0, 10.0, 1e3, 1e8],
            Unary::Ln1p => vec![-0.9, -0.5, -1e-8, 0.0, 1e-8, 1.0, 100.0],
            Unary::Sqrt => vec![0.05, 0.5, 1.0, 4.0, 1e6],
            Unary::Abs => vec![-3.0, -0.5, 0.5, 3.0],
            Unary::Sin | Unary::Cos => vec![-10.0, -1.0, 0.0, 0.3, 2.0, 100.0],
            Unary::Tanh => vec![-20.0, -5.0, -0.5, 0.0, 0.7, 5.0, 20.0],
            Unary::Sigmoid | Unary::LogSigmoid | Unary::Softplus => {
                vec![-40.0, -5.0, -0.5, 0.0, 0.5, 5.0, 40.0]
            }
            Unary::LnGamma => vec![0.05, 0.3, 1.0, 1.4616, 2.5, 10.0, 1e3, 1e6],
            Unary::Digamma => vec![0.05, 0.3, 1.0, 2.5, 7.9, 8.1, 10.0, 1e3, -0.5, -2.7],
            // Both sides of each of Cody's branch points, 0.46875 and 4.
            Unary::Erf | Unary::Erfc => vec![
                -5.0, -2.0, -0.47, -0.3, 0.0, 0.3, 0.46, 0.47, 1.0, 3.99, 4.01, 6.0,
            ],
            // 0.6629 is the branch point 0.46875 * sqrt(2).
            Unary::NormalCdf => vec![-37.0, -10.0, -3.0, -0.67, -0.66, 0.0, 0.66, 0.67, 3.0, 10.0],
            Unary::NormalLogCdf => vec![
                -1e3, -100.0, -40.0, -10.0, -1.0, -0.67, -0.66, 0.0, 0.66, 0.67, 1.0, 5.0, 10.0,
                40.0,
            ],
            Unary::Powi(_) => vec![-2.0, -0.5, 0.5, 3.0],
            Unary::PowConstExponent(_) => vec![0.2, 1.0, 7.0],
            Unary::PowConstBase(_) => vec![-3.0, 0.0, 2.5],
        }
    }
}

const UNARY: [Unary; 34] = [
    Unary::Neg,
    Unary::Exp,
    Unary::Ln,
    Unary::Ln1p,
    Unary::ExpM1,
    Unary::Sqrt,
    Unary::Abs,
    Unary::Sin,
    Unary::Cos,
    Unary::Tanh,
    Unary::Sigmoid,
    Unary::LogSigmoid,
    Unary::Softplus,
    Unary::LnGamma,
    Unary::Digamma,
    Unary::Erf,
    Unary::Erfc,
    Unary::NormalCdf,
    Unary::NormalLogCdf,
    Unary::Powi(-3),
    Unary::Powi(-1),
    Unary::Powi(0),
    Unary::Powi(1),
    Unary::Powi(2),
    Unary::Powi(5),
    Unary::PowConstExponent(0.5),
    Unary::PowConstExponent(-1.5),
    Unary::PowConstExponent(2.5),
    Unary::PowConstExponent(0.0),
    Unary::PowConstBase(0.3),
    Unary::PowConstBase(2.0),
    Unary::PowConstBase(10.0),
    Unary::PowConstBase(1.0),
    Unary::PowConstBase(std::f64::consts::E),
];

/// Value and derivative of `op` at `x` through the tape.
fn on_tape(op: Unary, x: f64) -> (f64, f64) {
    let (value, grad) = value_and_gradient(|v| op.apply(v[0]), &[x]);
    (value, grad[0])
}

/// The spacing of subnormal floats, 2^-1074.
const SUBNORMAL_ULP: f64 = 5e-324;

/// Whether `actual` is within `rel` of `expected`, relative. Equal values
/// (infinities included) pass; so do two NaNs; an infinity against anything
/// else fails. Where `expected` is subnormal, relative precision is not
/// available to anyone, so the bound is two subnormal ulps, and a nonzero
/// expected value must not come back as zero or with the other sign.
fn close(actual: f64, expected: f64, rel: f64) -> bool {
    if actual == expected || (actual.is_nan() && expected.is_nan()) {
        return true;
    }
    if !actual.is_finite() || !expected.is_finite() {
        return false;
    }
    let error = (actual - expected).abs();
    if expected.abs() < f64::MIN_POSITIVE {
        let same_sign = expected == 0.0 || actual * expected.signum() > 0.0;
        return same_sign && error <= 2.0 * SUBNORMAL_ULP;
    }
    error <= rel * expected.abs()
}

/// The relative error, except where `expected` is subnormal: there it is
/// the error in subnormal ulps times 1e-16, so a one-ulp miss reads as
/// 1e-16 rather than as a relative error near 1.
fn relative_error(actual: f64, expected: f64) -> f64 {
    if actual == expected {
        0.0
    } else if expected.abs() < f64::MIN_POSITIVE {
        (actual - expected).abs() / SUBNORMAL_ULP * 1e-16
    } else {
        (actual - expected).abs() / expected.abs()
    }
}

/// Assert `actual` against `expected` and return the relative error, so a
/// test can report the worst one it saw.
fn check(what: &str, x: f64, actual: f64, expected: f64, rel: f64) -> f64 {
    assert!(
        close(actual, expected, rel),
        "{what} at {x}: {actual:e} against the reference {expected:e} \
         (relative error {:e}, bound {rel:e})",
        relative_error(actual, expected)
    );
    relative_error(actual, expected)
}

// ---------------------------------------------------------------------------
// Finite-difference checks of every operator and function
// ---------------------------------------------------------------------------

#[test]
fn every_unary_function_matches_finite_differences() {
    for op in UNARY {
        // `numerics::digamma` steps its argument up to 8 and truncates its
        // series there, an error of about 2.4e-10 that changes with the
        // number of steps taken, so its value jumps by about 1e-10 wherever
        // `x + k` crosses 8 (at every integer). A finite difference across a
        // jump is only good to about 1e-8. Every other function here agrees
        // with Ridders' estimate to 1e-9 (and to 1e-10 except ln_gamma at 1,
        // where `digamma(1)` is itself 2.4e-10 from -0.5772156649015329).
        let tol = if matches!(op, Unary::Digamma) {
            1e-7
        } else {
            1e-9
        };
        for x in op.smooth_points() {
            check_gradient(|v| op.apply(v[0]), &[x], tol).unwrap_or_else(|e| panic!("{op:?}: {e}"));
        }
    }
}

/// A function of two arguments, through each spelling of each operator:
/// `Var op Var`, `Var op f64`, `f64 op Var` and the compound assignments.
#[derive(Clone, Copy, Debug)]
enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Powf,
    Max,
    Min,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
}

const BINARY: [Binary; 11] = [
    Binary::Add,
    Binary::Sub,
    Binary::Mul,
    Binary::Div,
    Binary::Powf,
    Binary::Max,
    Binary::Min,
    Binary::AddAssign,
    Binary::SubAssign,
    Binary::MulAssign,
    Binary::DivAssign,
];

impl Binary {
    fn apply<R: Real>(self, a: R, b: R) -> R {
        match self {
            Binary::Add => a + b,
            Binary::Sub => a - b,
            Binary::Mul => a * b,
            Binary::Div => a / b,
            Binary::Powf => a.powf(b),
            Binary::Max => a.max(b),
            Binary::Min => a.min(b),
            Binary::AddAssign => {
                let mut c = a;
                c += b;
                c
            }
            Binary::SubAssign => {
                let mut c = a;
                c -= b;
                c
            }
            Binary::MulAssign => {
                let mut c = a;
                c *= b;
                c
            }
            Binary::DivAssign => {
                let mut c = a;
                c /= b;
                c
            }
        }
    }

    /// `a op c` with the constant on the right.
    fn apply_f64_right<R: Real>(self, a: R, c: f64) -> R {
        match self {
            Binary::Add => a + c,
            Binary::Sub => a - c,
            Binary::Mul => a * c,
            Binary::Div => a / c,
            Binary::Powf => a.powf(R::from_f64(c)),
            Binary::Max => a.max(R::from_f64(c)),
            Binary::Min => a.min(R::from_f64(c)),
            Binary::AddAssign => {
                let mut b = a;
                b += c;
                b
            }
            Binary::SubAssign => {
                let mut b = a;
                b -= c;
                b
            }
            Binary::MulAssign => {
                let mut b = a;
                b *= c;
                b
            }
            Binary::DivAssign => {
                let mut b = a;
                b /= c;
                b
            }
        }
    }
}

/// `c op v` with the constant on the left, which exists for the concrete
/// `Var` type only.
fn f64_left<'t>(op: Binary, c: f64, v: Var<'t>) -> Var<'t> {
    match op {
        Binary::Add | Binary::AddAssign => c + v,
        Binary::Sub | Binary::SubAssign => c - v,
        Binary::Mul | Binary::MulAssign => c * v,
        Binary::Div | Binary::DivAssign => c / v,
        Binary::Powf => Var::from_f64(c).powf(v),
        Binary::Max => Var::from_f64(c).max(v),
        Binary::Min => Var::from_f64(c).min(v),
    }
}

/// Pairs away from ties (for max and min) and with a positive base where the
/// exponent varies (for powf).
const PAIRS: [(f64, f64); 6] = [
    (0.7, -2.5),
    (0.3, 1.2),
    (1.5, 3.0),
    (2.5, -0.9),
    (1e3, 2e-2),
    (4e-2, 7.0),
];

#[test]
fn every_operator_matches_finite_differences_in_every_spelling() {
    for op in BINARY {
        for (a, b) in PAIRS {
            check_gradient(|v| op.apply(v[0], v[1]), &[a, b], 1e-9)
                .unwrap_or_else(|e| panic!("{op:?} Var, Var: {e}"));
            check_gradient(|v| op.apply_f64_right(v[0], b), &[a], 1e-9)
                .unwrap_or_else(|e| panic!("{op:?} Var, f64: {e}"));
            check_gradient(|v| f64_left(op, a, v[0]), &[b], 1e-9)
                .unwrap_or_else(|e| panic!("{op:?} f64, Var: {e}"));
            // The same variable on both sides: its partials add. (Except
            // 1000^1000, which overflows.)
            if op.apply(a, a).is_finite() {
                check_gradient(|v| op.apply(v[0], v[0]), &[a], 1e-9)
                    .unwrap_or_else(|e| panic!("{op:?} x op x: {e}"));
            }
        }
    }
}

/// Each spelling of each operator gives the same value and derivative as
/// plain `f64` arithmetic and as its exact derivative, to the bit where the
/// formula is the same.
#[test]
fn operator_values_and_derivatives_are_exact_for_arithmetic() {
    let (a, b) = (1.7, -0.3);
    let cases: [(Binary, f64, [f64; 2]); 4] = [
        (Binary::Add, a + b, [1.0, 1.0]),
        (Binary::Sub, a - b, [1.0, -1.0]),
        (Binary::Mul, a * b, [b, a]),
        (Binary::Div, a / b, [1.0 / b, -a / (b * b)]),
    ];
    for (op, value, grad) in cases {
        for compound in [false, true] {
            let op = match (op, compound) {
                (Binary::Add, true) => Binary::AddAssign,
                (Binary::Sub, true) => Binary::SubAssign,
                (Binary::Mul, true) => Binary::MulAssign,
                (Binary::Div, true) => Binary::DivAssign,
                (op, _) => op,
            };
            let (v, g) = value_and_gradient(|v| op.apply(v[0], v[1]), &[a, b]);
            assert_eq!((v, g.as_slice()), (value, &grad[..]), "{op:?}");
            assert_eq!(op.apply(a, b), value, "{op:?} on f64");
            let (v, g) = value_and_gradient(|v| op.apply_f64_right(v[0], b), &[a]);
            assert_eq!((v, g[0]), (value, grad[0]), "{op:?} Var, f64");
            let (v, g) = value_and_gradient(|v| f64_left(op, a, v[0]), &[b]);
            assert_eq!((v, g[0]), (value, grad[1]), "{op:?} f64, Var");
        }
    }
    let (v, g) = value_and_gradient(|v| -v[0], &[a]);
    assert_eq!((v, g[0]), (-a, -1.0));
}

#[test]
fn reductions_match_finite_differences() {
    let x = [0.3, -1.2, 2.5, 0.0, -0.7];
    let w = [1.5, -0.5, 0.25, 3.0, -2.0];
    check_gradient(|v| sum(v), &x, 1e-8).unwrap();
    check_gradient(|v| dot(v, &w), &x, 1e-8).unwrap();
    check_gradient(|v| dot_rr(&v[..2], &v[2..4]), &x[..4], 1e-8).unwrap();
    // Overlapping operands: d/dx sum(x_i^2) = 2 x.
    check_gradient(|v| dot_rr(v, v), &x, 1e-8).unwrap();
    let (value, grad) = value_and_gradient(|v| dot_rr(v, v), &x);
    assert_eq!(value, x.iter().map(|x| x * x).sum::<f64>());
    assert_eq!(grad, x.iter().map(|x| 2.0 * x).collect::<Vec<_>>());
    for xs in [
        vec![-1.0, 0.5, 2.0],
        vec![-1000.0, -999.0, -1001.0],
        vec![700.0, 0.0, -700.0],
        vec![3.0],
    ] {
        check_gradient(|v| Var::log_sum_exp(v), &xs, 1e-8).unwrap();
    }
}

#[test]
fn reductions_on_f64_match_the_tape_values() {
    let x = [0.3, -1.2, 2.5, 0.0, -0.7];
    let w = [1.5, -0.5, 0.25, 3.0, -2.0];
    assert_eq!(sum(&x), value_and_gradient(|v| sum(v), &x).0);
    assert_eq!(dot(&x, &w), value_and_gradient(|v| dot(v, &w), &x).0);
    assert_eq!(dot_rr(&x, &x), value_and_gradient(|v| dot_rr(v, v), &x).0);
    assert_eq!(
        f64::log_sum_exp(&x),
        value_and_gradient(|v| Var::log_sum_exp(v), &x).0
    );
}

#[test]
fn log_sum_exp_handles_empty_and_infinite_inputs() {
    assert_eq!(f64::log_sum_exp(&[]), f64::NEG_INFINITY);
    assert_eq!(
        f64::log_sum_exp(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
        f64::NEG_INFINITY
    );
    assert_eq!(f64::log_sum_exp(&[1.0, f64::INFINITY]), f64::INFINITY);
    assert!(f64::log_sum_exp(&[1.0, f64::NAN]).is_nan());
    // One -inf among finite values contributes nothing and gets weight 0.
    let (value, grad) = value_and_gradient(
        |v| Var::log_sum_exp(&[v[0], v[1], Var::from_f64(f64::NEG_INFINITY)]),
        &[0.0, 0.0],
    );
    assert_eq!(value, std::f64::consts::LN_2);
    assert_eq!(grad, vec![0.5, 0.5]);
    // No inputs: a constant -inf with a zero gradient.
    let (value, grad) = value_and_gradient(|v| Var::log_sum_exp(&v[..0]) + v[0] * 0.0, &[1.0]);
    assert_eq!(value, f64::NEG_INFINITY);
    assert_eq!(grad, vec![0.0]);
    // The softmax weights stay accurate far from zero, where the value's own
    // rounding (1e-13 at 1000) would otherwise reach them: at (a, b) they are
    // 1 / (1 + e^(b - a)) and its complement, with b - a exact here.
    let (a, b) = (1000.0, 1000.0 + 3f64.ln());
    let first = 1.0 / (1.0 + (b - a).exp());
    let (_, grad) = value_and_gradient(|v| Var::log_sum_exp(v), &[a, b]);
    assert!(close(grad[0], first, 4e-16), "{} against {first}", grad[0]);
    assert!(
        close(grad[1], 1.0 - first, 4e-16),
        "{} against {}",
        grad[1],
        1.0 - first
    );
}

/// A small model written as a user would write it, through every kind of
/// node at once.
fn composite<R: Real>(t: &[R]) -> R {
    let (a, b, c) = (t[0], t[1], t[2]);
    let mut lp = R::from_f64(0.0);
    lp += (a * b).exp() / (c * c + 1.0);
    lp -= (b - a).softplus() * 0.5;
    lp += R::log_sum_exp(&[a, b * 2.0, c]);
    lp += (c / 3.0).std_normal_log_cdf() + (a + 2.0).ln_gamma();
    lp *= 0.75;
    lp += dot(t, &[1.0, -2.0, 0.5]) + dot_rr(&t[..2], &t[1..]);
    lp += (a * 0.5).tanh() * b.sigmoid() - c.abs().sqrt();
    lp /= 1.5;
    lp
}

#[test]
fn a_composite_model_matches_finite_differences_and_its_f64_value() {
    for x in [[0.3, -0.4, 1.2], [-1.1, 0.9, -2.5], [0.05, 0.6, 3.0]] {
        check_gradient(|v| composite(v), &x, 1e-7).unwrap();
        let (value, _) = value_and_gradient(|v| composite(v), &x);
        assert_eq!(value, composite(&x));
    }
}

// ---------------------------------------------------------------------------
// Values and derivatives against mpmath, including the far tails
// ---------------------------------------------------------------------------

/// The f64 path and the tape compute the same value to the bit, for every
/// function at every point tested here.
#[test]
fn f64_and_tape_values_agree_to_the_bit() {
    let mut points: Vec<f64> = vec![-745.0, -700.0, -40.0, -1e-300, 1e-300, 700.0, 745.0];
    for row in ERF {
        points.push(row[0]);
    }
    for row in NORMAL {
        points.push(row[0]);
    }
    for row in GAMMA {
        points.push(row[0]);
    }
    for op in UNARY {
        for &x in points.iter().chain(&op.smooth_points()) {
            let plain = op.apply(x);
            let (taped, _) = on_tape(op, x);
            assert!(
                plain.to_bits() == taped.to_bits() || (plain.is_nan() && taped.is_nan()),
                "{op:?} at {x}: f64 {plain} against tape {taped}"
            );
        }
    }
}

#[test]
fn erf_and_erfc_match_mpmath_to_a_few_ulp() {
    let mut worst = [0.0f64; 3];
    for row in ERF {
        let x = row[0];
        let (erf, d_erf) = on_tape(Unary::Erf, x);
        let (erfc, d_erfc) = on_tape(Unary::Erfc, x);
        worst[0] = worst[0].max(check("erf", x, erf, row[1], 4e-16));
        worst[1] = worst[1].max(check("erfc", x, erfc, row[2], 5e-16));
        worst[2] = worst[2].max(check("d erf", x, d_erf, row[3], 4e-16));
        assert_eq!(d_erfc, -d_erf);
    }
    println!(
        "erf worst relative errors: value {:e}, erfc {:e}, derivative {:e}",
        worst[0], worst[1], worst[2]
    );
}

#[test]
fn the_normal_distribution_function_matches_mpmath_in_both_tails() {
    let mut worst = [0.0f64; 4];
    for row in NORMAL {
        let x = row[0];
        let (cdf, pdf) = on_tape(Unary::NormalCdf, x);
        let (log_cdf, mills) = on_tape(Unary::NormalLogCdf, x);
        worst[0] = worst[0].max(check("Phi", x, cdf, row[1], 5e-16));
        worst[1] = worst[1].max(check("ln Phi", x, log_cdf, row[2], 5e-16));
        worst[2] = worst[2].max(check("phi", x, pdf, row[3], 5e-16));
        worst[3] = worst[3].max(check("phi / Phi", x, mills, row[4], 5e-16));
    }
    println!(
        "normal worst relative errors: Phi {:e}, ln Phi {:e}, phi {:e}, phi / Phi {:e}",
        worst[0], worst[1], worst[2], worst[3]
    );
}

#[test]
fn trigamma_matches_mpmath_and_the_gamma_family_is_within_its_documented_accuracy() {
    let mut worst = [0.0f64; 3];
    for row in GAMMA {
        let x = row[0];
        let (digamma, trigamma) = on_tape(Unary::Digamma, x);
        worst[2] = worst[2].max(check("trigamma", x, trigamma, row[3], 3e-15));
        // numerics::digamma truncates its series after the x^-6 term at
        // x >= 8: up to 2.4e-10 absolute (scaled by max(1, |psi|)).
        let scale = row[2].abs().max(1.0);
        let digamma_error = (digamma - row[2]).abs() / scale;
        assert!(
            digamma_error < 3e-10,
            "digamma at {x}: {digamma} against {}",
            row[2]
        );
        worst[1] = worst[1].max(digamma_error);
        if x > 0.0 {
            // numerics::ln_gamma (Lanczos) is +inf at and below 0 by design.
            let (ln_gamma, d_ln_gamma) = on_tape(Unary::LnGamma, x);
            let scale = row[1].abs().max(1.0);
            let error = (ln_gamma - row[1]).abs() / scale;
            assert!(
                error < 1e-12,
                "ln_gamma at {x}: {ln_gamma} against {}",
                row[1]
            );
            worst[0] = worst[0].max(error);
            assert_eq!(d_ln_gamma.to_bits(), digamma.to_bits());
        }
    }
    println!(
        "gamma family worst errors (relative above 1, absolute below): ln_gamma {:e}, \
         digamma {:e}, trigamma {:e}",
        worst[0], worst[1], worst[2]
    );
}

#[test]
fn the_logistic_family_is_exact_in_its_tails() {
    for row in LOGISTIC {
        let x = row[0];
        let (sigmoid, d_sigmoid) = on_tape(Unary::Sigmoid, x);
        let (softplus, d_softplus) = on_tape(Unary::Softplus, x);
        let (log_sigmoid, d_log_sigmoid) = on_tape(Unary::LogSigmoid, x);
        check("sigmoid", x, sigmoid, row[1], 4e-16);
        check("d sigmoid", x, d_sigmoid, row[2], 8e-16);
        check("softplus", x, softplus, row[3], 4e-16);
        check("d softplus", x, d_softplus, row[1], 4e-16);
        check("log_sigmoid", x, log_sigmoid, row[4], 4e-16);
        check("d log_sigmoid", x, d_log_sigmoid, row[5], 4e-16);
    }
    for row in TANH {
        let x = row[0];
        let (tanh, d_tanh) = on_tape(Unary::Tanh, x);
        check("tanh", x, tanh, row[1], 4e-16);
        check("d tanh", x, d_tanh, row[2], 4e-15);
    }
}

/// Analytic derivatives where a finite difference cannot resolve the
/// answer: in tails where the value has rounded flat, and at kinks.
#[test]
fn derivatives_survive_where_the_value_has_rounded_flat() {
    // exp and ln_1p at the edges of their ranges.
    assert_eq!(on_tape(Unary::Exp, -745.0).1, (-745.0f64).exp());
    assert_eq!(on_tape(Unary::ExpM1, -40.0).1, (-40.0f64).exp());
    assert_eq!(on_tape(Unary::Ln1p, 1e-300).1, 1.0);
    // ln and digamma near 0, and ln_gamma's derivative far out.
    assert_eq!(on_tape(Unary::Ln, 1e-300).1, 1.0 / 1e-300);
    let (_, d) = on_tape(Unary::LnGamma, 1e-300);
    assert!(close(d, -1e300, 1e-15), "{d}");
    let (_, d) = on_tape(Unary::LnGamma, 1e15);
    assert!(close(d, 34.538776394910684, 1e-14), "{d}");
    // erfc at 26: the value is 5.7e-296 and its slope 2.9e-294, both exact.
    let (value, d) = on_tape(Unary::Erfc, 26.0);
    assert!(close(value, 5.663192408856143e-296, 1e-15));
    assert!(close(d, -2.9470349932662697e-294, 1e-15));
    // ln Phi at -40 and 40: the slope tends to -x below, and underflows to
    // zero above, where the exact value 1.8e-349 is below the subnormals.
    let (_, d) = on_tape(Unary::NormalLogCdf, -40.0);
    assert!(close(d, 40.02496884720726, 1e-15), "{d}");
    assert_eq!(on_tape(Unary::NormalLogCdf, 40.0), (0.0, 0.0));
    let (value, d) = on_tape(Unary::NormalLogCdf, -1e200);
    assert_eq!(value, f64::NEG_INFINITY);
    assert!(close(d, 1e200, 1e-15), "{d}");
    // The kinks: abs at 0, max and min at a tie take the first argument.
    assert_eq!(on_tape(Unary::Abs, 0.0), (0.0, 0.0));
    let (_, g) = value_and_gradient(|v| v[0].max(v[1]), &[1.0, 1.0]);
    assert_eq!(g, vec![1.0, 0.0]);
    let (_, g) = value_and_gradient(|v| v[0].min(v[1]), &[1.0, 1.0]);
    assert_eq!(g, vec![1.0, 0.0]);
    // A NaN loses max and min, as with f64::max.
    let (value, g) = value_and_gradient(|v| v[0].sqrt().max(v[1]), &[-1.0, 2.0]);
    assert_eq!((value, g), (2.0, vec![0.0, 1.0]));
    // x^0 is constant even at 0, and 0^y has no derivative in y for y > 0.
    let (value, g) = value_and_gradient(|v| v[0].powf(v[1]), &[0.0, 0.0]);
    assert_eq!((value, g), (1.0, vec![0.0, f64::NEG_INFINITY]));
    let (value, g) = value_and_gradient(|v| v[0].powf(v[1]), &[0.0, 2.0]);
    assert_eq!((value, g), (0.0, vec![0.0, 0.0]));
    // A negative base with a constant exponent is differentiable; with a
    // recorded exponent the exponent's derivative is NaN (ln of a negative).
    let (value, g) = value_and_gradient(|v| v[0].powf(Var::from_f64(3.0)), &[-2.0]);
    assert_eq!((value, g), (-8.0, vec![12.0]));
    let (_, g) = value_and_gradient(|v| v[0].powf(v[1]), &[-2.0, 3.0]);
    assert_eq!(g[0], 12.0);
    assert!(g[1].is_nan());
}

// ---------------------------------------------------------------------------
// from_parts
// ---------------------------------------------------------------------------

#[test]
fn from_parts_adds_the_partials_of_duplicate_inputs_and_skips_constants() {
    let (value, grad) = value_and_gradient(
        |v| {
            let c = Var::from_f64(9.0);
            Var::from_parts(42.0, &[v[0], c, v[1], v[0]], &[1.5, 100.0, -2.0, 0.25])
        },
        &[1.0, 2.0],
    );
    assert_eq!(value, 42.0);
    assert_eq!(grad, vec![1.75, -2.0]);
    // The same through the iterator form.
    let (value, grad) = value_and_gradient(
        |v| {
            let c = Var::from_f64(9.0);
            Var::from_parts_iter(42.0, [(c, 100.0), (v[0], 1.5), (v[1], -2.0), (v[0], 0.25)])
        },
        &[1.0, 2.0],
    );
    assert_eq!((value, grad), (42.0, vec![1.75, -2.0]));
    // Only constants: a constant.
    let c = Var::from_f64(1.0);
    assert!(Var::from_parts(3.0, &[c, c], &[1.0, 1.0]).is_constant());
    assert!(Var::from_parts_iter(3.0, [(c, 1.0)]).is_constant());
    assert_eq!(f64::from_parts(3.0, &[1.0, 2.0], &[0.5, 0.5]), 3.0);
}

/// A vectorized normal log density over many observations, recorded as one
/// node with two parents, gives the same gradient as the scalar loop.
#[test]
fn a_vectorized_likelihood_is_one_node() {
    let y: Vec<f64> = (0..10_000)
        .map(|i| ((i * 7919) % 1000) as f64 / 250.0 - 2.0)
        .collect();
    fn looped<R: Real>(t: &[R], y: &[f64]) -> R {
        let (mu, sigma) = (t[0], t[1].exp());
        let mut lp = R::from_f64(0.0);
        for &yi in y {
            let z = (mu * -1.0 + yi) / sigma;
            lp += z * z * -0.5 - sigma.ln();
        }
        lp
    }
    fn fused<R: Real>(t: &[R], y: &[f64]) -> R {
        let (mu, log_sigma) = (t[0].value(), t[1].value());
        let sigma = log_sigma.exp();
        let n = y.len() as f64;
        let (mut sum_z, mut sum_z2) = (0.0, 0.0);
        for &yi in y {
            let z = (yi - mu) / sigma;
            sum_z += z;
            sum_z2 += z * z;
        }
        let value = -0.5 * sum_z2 - n * log_sigma;
        R::from_parts(value, &t[..2], &[sum_z / sigma, sum_z2 - n])
    }
    let x = [0.2, -0.3];
    let mut tape = Tape::new();
    let mut fused_grad = [0.0; 2];
    let fused_value = tape.gradient(&x, &mut fused_grad, |t| fused(t, &y));
    assert_eq!(tape.len(), 3, "two inputs and one node");
    let mut looped_grad = [0.0; 2];
    let looped_value = tape.gradient(&x, &mut looped_grad, |t| looped(t, &y));
    assert!(close(fused_value, looped_value, 1e-12));
    for i in 0..2 {
        assert!(
            close(fused_grad[i], looped_grad[i], 1e-10),
            "{fused_grad:?} {looped_grad:?}"
        );
    }
    check_gradient(|t| fused(t, &y), &x, 1e-7).unwrap();
}

#[test]
#[should_panic(expected = "cannot record onto a tape inside the iterator")]
fn recording_inside_from_parts_iter_panics_with_a_clear_message() {
    value_and_gradient(
        |v| Var::from_parts_iter(1.0, v.iter().map(|&x| (x.exp(), 1.0))),
        &[1.0, 2.0],
    );
}

#[test]
#[should_panic(expected = "one partial per input")]
fn from_parts_rejects_mismatched_lengths() {
    value_and_gradient(|v| Var::from_parts(1.0, v, &[1.0]), &[1.0, 2.0]);
}

// ---------------------------------------------------------------------------
// The tape
// ---------------------------------------------------------------------------

#[test]
fn a_reused_tape_gives_identical_gradients_and_stops_allocating() {
    let x: Vec<f64> = (0..50).map(|i| (i as f64 * 0.37).sin()).collect();
    // A closure bound to a name first would not get the higher-ranked
    // signature `gradient` needs; a function item does.
    fn f<R: Real>(v: &[R]) -> R {
        let mut lp = R::from_f64(0.0);
        for w in v.windows(2) {
            lp += (w[0] * w[1]).tanh() + w[1].softplus();
        }
        lp + sum(v)
    }
    let mut tape = Tape::new();
    let mut first = vec![0.0; x.len()];
    let first_value = tape.gradient(&x, &mut first, |v| f(v));
    let buffers = tape.buffers();
    assert!(buffers.iter().all(|&(_, c)| c > 0), "{buffers:?}");
    for _ in 0..5 {
        let mut again = vec![0.0; x.len()];
        let value = tape.gradient(&x, &mut again, |v| f(v));
        assert_eq!(value.to_bits(), first_value.to_bits());
        assert!(first
            .iter()
            .zip(&again)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(tape.buffers(), buffers, "the tape reallocated");
    }
    tape.clear();
    assert!(tape.is_empty());
    assert_eq!(tape.buffers(), buffers, "clear released memory");
}

#[test]
fn constant_and_input_outputs_have_the_obvious_gradients() {
    let (value, grad) = value_and_gradient(|_| Var::from_f64(3.5), &[1.0, 2.0]);
    assert_eq!((value, grad), (3.5, vec![0.0, 0.0]));
    let (value, grad) = value_and_gradient(|v| v[1], &[1.0, 2.0, 3.0]);
    assert_eq!((value, grad), (2.0, vec![0.0, 1.0, 0.0]));
    let (value, grad) = value_and_gradient(|v| v[0], &[1.0, 2.0, 3.0]);
    assert_eq!((value, grad), (1.0, vec![1.0, 0.0, 0.0]));
    // Constants combine without recording anything.
    let mut tape = Tape::new();
    let mut grad = [0.0];
    tape.gradient(&[1.0], &mut grad, |v| {
        let c = Var::from_f64(2.0);
        let folded = (c * c + 1.0).exp().ln() / c;
        assert!(folded.is_constant());
        assert_eq!(folded.value(), 2.5);
        v[0] * folded
    });
    assert_eq!(tape.len(), 2, "one input and one node");
    assert_eq!(grad, [2.5]);
}

#[test]
fn nodes_recorded_after_the_output_do_not_reach_the_gradient() {
    let (value, grad) = value_and_gradient(
        |v| {
            let y = v[0] * 2.0;
            let _unused = v[1].exp() * v[0];
            y
        },
        &[1.0, 2.0],
    );
    assert_eq!((value, grad), (2.0, vec![2.0, 0.0]));
}

#[test]
fn a_nan_partial_on_a_zero_weight_path_does_not_poison_the_gradient() {
    // sqrt(-1) has a NaN value and a NaN partial; multiplying its node by a
    // constant zero gives it adjoint 0, so the sweep never reads the NaN.
    let (_, grad) = value_and_gradient(|v| v[0].sqrt() * 0.0 * v[1] + v[1], &[-1.0, 2.0]);
    assert_eq!(grad[0], 0.0);
    // On a path that does reach the result it propagates.
    let (_, grad) = value_and_gradient(|v| v[0].sqrt() + v[1], &[-1.0, 2.0]);
    assert!(grad[0].is_nan());
    assert_eq!(grad[1], 1.0);
}

#[test]
fn check_gradient_reports_a_wrong_gradient() {
    // x^2 through from_parts, with a deliberately wrong partial and then
    // the right one.
    fn square<R: Real>(v: &[R], slope: f64) -> R {
        let x = v[0].value();
        R::from_parts(x * x, &v[..1], &[slope * x])
    }
    let error = check_gradient(|v| square(v, 3.0), &[1.5], 1e-6).unwrap_err();
    assert!(error.contains("coordinate 0"), "{error}");
    check_gradient(|v| square(v, 2.0), &[1.5], 1e-9).unwrap();
    // A non-finite value is an error, not a pass.
    assert!(check_gradient(|v| v[0].ln(), &[-1.0], 1e-6).is_err());
}

#[test]
fn comparisons_read_values() {
    let mut tape = Tape::new();
    let mut grad = [0.0; 2];
    tape.gradient(&[1.0, 2.0], &mut grad, |v| {
        assert!(v[0] < v[1] && v[1] > v[0] && v[0] != v[1]);
        assert!(v[0] < 1.5 && v[0] == 1.0 && 1.5 < v[1] && 2.0 == v[1]);
        assert!(v[0] <= Var::from_f64(1.0));
        v[0]
    });
}

#[test]
fn debug_output_names_values_and_nodes() {
    let mut tape = Tape::new();
    let mut grad = [0.0];
    tape.gradient(&[1.5], &mut grad, |v| {
        assert_eq!(format!("{:?}", v[0]), "Var(1.5 @ node 0)");
        assert_eq!(format!("{:?}", Var::from_f64(2.0)), "Var(2 constant)");
        v[0] * 2.0
    });
    assert_eq!(format!("{tape:?}"), "Tape { nodes: 2, edges: 1 }");
}

/// The special functions added to `numerics` agree with each other where
/// they overlap.
#[test]
fn special_function_identities_hold() {
    for x in [-30.0, -5.0, -1.0, -0.3, 0.0, 0.2, 0.7, 2.0, 6.0, 30.0] {
        let sum = numerics::erf(x) + numerics::erfc(x);
        assert!(
            (sum - 1.0).abs() <= 2.0 * f64::EPSILON,
            "erf + erfc at {x}: {sum}"
        );
        assert_eq!(numerics::erf(-x), -numerics::erf(x));
        // Phi(x) = erfc(-x / sqrt(2)) / 2, away from where the argument's
        // rounding is amplified.
        if x.abs() <= 6.0 {
            let via_erfc = 0.5 * numerics::erfc(-x * std::f64::consts::FRAC_1_SQRT_2);
            assert!(
                close(numerics::std_normal_cdf(x), via_erfc, 1e-14),
                "Phi at {x}"
            );
        }
        // Phi(x) + Phi(-x) = 1.
        let total = numerics::std_normal_cdf(x) + numerics::std_normal_cdf(-x);
        assert!(
            (total - 1.0).abs() <= 2.0 * f64::EPSILON,
            "Phi symmetry at {x}"
        );
    }
    // trigamma's reflection and recurrence agree with its series.
    for x in [0.3, 1.7, 5.5, 11.5, 30.0] {
        let recurrence = numerics::trigamma(x + 1.0) + 1.0 / (x * x);
        assert!(
            close(numerics::trigamma(x), recurrence, 4e-15),
            "trigamma at {x}"
        );
    }
    assert!(numerics::trigamma(0.0).is_nan() && numerics::trigamma(-3.0).is_nan());
    assert_eq!(numerics::trigamma(f64::INFINITY), 0.0);
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let (erf, erfc) = (numerics::erf(x), numerics::erfc(x));
        let cdf = numerics::std_normal_cdf(x);
        let log_cdf = numerics::std_normal_log_cdf(x);
        if x.is_nan() {
            assert!(erf.is_nan() && erfc.is_nan() && cdf.is_nan() && log_cdf.is_nan());
        } else if x > 0.0 {
            assert_eq!((erf, erfc, cdf, log_cdf), (1.0, 0.0, 1.0, 0.0));
            assert_eq!(numerics::std_normal_log_cdf_derivative(x), 0.0);
        } else {
            assert_eq!(
                (erf, erfc, cdf, log_cdf),
                (-1.0, 2.0, 0.0, f64::NEG_INFINITY)
            );
            assert_eq!(numerics::std_normal_log_cdf_derivative(x), f64::INFINITY);
        }
    }
}

// ---------------------------------------------------------------------------
// Regressions found in review
// ---------------------------------------------------------------------------

#[test]
fn a_panic_while_recording_a_node_leaves_no_stray_edges() {
    // The model catches a panic from inside from_parts_iter's iterator after
    // one edge was pushed; that edge must not attach to the next node.
    let (value, grad) = value_and_gradient(
        |v| {
            let first = v[0];
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Var::from_parts_iter(
                    0.0,
                    [(first, 7.0), (first, 1.0)]
                        .into_iter()
                        .enumerate()
                        .map(|(i, part)| {
                            if i == 1 {
                                panic!("a partial failed");
                            }
                            part
                        }),
                )
            }));
            assert!(caught.is_err());
            v[1] * 2.0
        },
        &[1.0, 3.0],
    );
    assert_eq!(value, 6.0);
    assert_eq!(grad, vec![0.0, 2.0]);
}

#[test]
fn a_tape_can_move_to_another_thread() {
    fn assert_send<T: Send>() {}
    assert_send::<Tape>();
    let mut tape = Tape::new();
    let mut grad = [0.0];
    tape.gradient(&[2.0], &mut grad, |v| v[0] * v[0]);
    let grad = std::thread::spawn(move || {
        let mut grad = [0.0];
        tape.gradient(&[3.0], &mut grad, |v| v[0] * v[0]);
        grad
    })
    .join()
    .unwrap();
    assert_eq!(grad, [6.0]);
}

#[test]
fn check_gradient_is_not_fooled_by_coarse_steps_that_agree_exactly() {
    // x exp(-(x / 0.001)^2) at 0 has derivative 1, but the first steps of
    // 0.1 and 0.05 both land where the function is exactly 0.
    fn bump<R: Real>(v: &[R], slope: f64) -> R {
        let x = v[0].value();
        let s = x / 0.001;
        R::from_parts(x * (-s * s).exp(), &v[..1], &[slope])
    }
    check_gradient(|v| bump(v, 1.0), &[0.0], 1e-7).unwrap();
    assert!(check_gradient(|v| bump(v, 0.0), &[0.0], 1e-7).is_err());
    // A function that really is flat in a coordinate still checks.
    check_gradient(|v| v[0] * 0.0 + v[1], &[1.0, 2.0], 1e-12).unwrap();
}

#[test]
fn log_sum_exp_keeps_tiny_terms_and_has_limiting_weights_at_infinity() {
    assert_eq!(f64::log_sum_exp(&[0.0, -40.0]), 4.248354255291589e-18);
    assert_eq!(f64::log_sum_exp(&[-40.0, 0.0]), 4.248354255291589e-18);
    let (value, grad) = value_and_gradient(|v| Var::log_sum_exp(v), &[0.0, -40.0]);
    assert_eq!(value, 4.248354255291589e-18);
    assert!(close(
        grad[1],
        (-40.0f64).exp() / (1.0 + (-40.0f64).exp()),
        4e-16
    ));
    let (value, grad) = value_and_gradient(|v| Var::log_sum_exp(v), &[f64::INFINITY, 0.0]);
    assert_eq!((value, grad), (f64::INFINITY, vec![1.0, 0.0]));
    let (_, grad) = value_and_gradient(
        |v| Var::log_sum_exp(v),
        &[f64::INFINITY, 0.0, f64::INFINITY],
    );
    assert_eq!(grad, vec![0.5, 0.0, 0.5]);
    // A single entry is the identity, with slope 1 even at the infinities.
    for x in [f64::INFINITY, f64::NEG_INFINITY] {
        let (value, grad) = value_and_gradient(|v| Var::log_sum_exp(v), &[x]);
        assert_eq!(value, x);
        assert_eq!(grad, vec![1.0]);
    }
    let (value, grad) = value_and_gradient(|v| Var::log_sum_exp(v), &[1.0, f64::NAN]);
    assert!(value.is_nan() && grad.iter().all(|g| g.is_nan()));
}

#[test]
fn the_gamma_family_is_accurate_next_to_its_poles_and_at_the_ends_of_its_domain() {
    // References from mpmath at 50 digits.
    for (x, trigamma, digamma) in [
        (
            -0.9999999999999999,
            8.112963841460668e31,
            -9007199254740992.0,
        ),
        (-1000000.1, 103.35583815680549, 23.4843391508346),
        (-2.5000000000000004, 9.539246644989124, 1.1031566406452389),
    ] {
        check("trigamma", x, numerics::trigamma(x), trigamma, 1e-13);
        // digamma's own series error (about 2.4e-10 absolute) still applies.
        check("digamma", x, numerics::digamma(x), digamma, 3e-10);
    }
    let (value, grad) = value_and_gradient(|v| v[0].ln_gamma(), &[1e-307]);
    check("ln_gamma", 1e-307, value, 706.893623549172, 1e-15);
    check("digamma", 1e-307, grad[0], -1.0000000000000001e307, 1e-15);
    assert_eq!(Real::ln_gamma(f64::INFINITY), f64::INFINITY);
}

#[test]
fn pow_derivatives_survive_where_an_intermediate_power_does_not() {
    // d/da a^b = b a^(b-1), and a^(b-1) overflows here although the
    // derivative does not.
    let (_, grad) = value_and_gradient(|v| v[0].powf(Var::from_f64(1e-10)), &[1e-310]);
    check("d/da a^b", 1e-310, grad[0], 9.999999286198678e299, 1e-12);
    let (_, grad) = value_and_gradient(|v| v[0].powf(v[1]), &[1e-310, 1e-10]);
    check("d/da a^b", 1e-310, grad[0], 9.999999286198678e299, 1e-12);
    // i32::MIN - 1 would overflow.
    let (value, grad) = value_and_gradient(|v| v[0].powi(i32::MIN), &[2.0]);
    assert_eq!((value, grad[0]), (0.0, 0.0));
}

#[test]
fn the_error_and_normal_functions_saturate_at_finite_extremes() {
    for x in [1e308, f64::MAX] {
        for (name, op, expected) in [
            ("erf", Unary::Erf, 1.0),
            ("erfc", Unary::Erfc, 0.0),
            ("normal cdf", Unary::NormalCdf, 1.0),
            ("normal log cdf", Unary::NormalLogCdf, 0.0),
        ] {
            assert_eq!(on_tape(op, x), (expected, 0.0), "{name} at {x}");
            let low = match name {
                "erf" => (-1.0, 0.0),
                "erfc" => (2.0, 0.0),
                "normal cdf" => (0.0, 0.0),
                _ => (f64::NEG_INFINITY, x),
            };
            assert_eq!(on_tape(op, -x), low, "{name} at {}", -x);
        }
    }
    // The inverse Mills ratio tends to -x; it must not overflow before then.
    assert_eq!(numerics::std_normal_log_cdf_derivative(-f64::MAX), f64::MAX);
    assert_eq!(numerics::std_normal_log_cdf_derivative(-1e300), 1e300);
    // erf' at 27.299 is 5e-324, the smallest subnormal.
    check(
        "erf'",
        27.299,
        numerics::erf_derivative(27.299),
        5e-324,
        0.0,
    );
    // Points away from the reference tables, at the documented 1e-15.
    check(
        "erfc",
        2.18,
        numerics::erfc(2.18),
        0.002049350947341164,
        1e-15,
    );
    check(
        "cdf",
        -3.082,
        numerics::std_normal_cdf(-3.082),
        0.0010280741872488346,
        1e-15,
    );
    check(
        "log cdf",
        3.082,
        numerics::std_normal_log_cdf(3.082),
        -0.001028603017998643,
        1e-15,
    );
}

#[test]
fn the_test_tolerance_helper_does_not_accept_lost_tails_or_infinities() {
    assert!(!close(0.0, f64::INFINITY, 1e-15));
    assert!(!close(1e300, f64::INFINITY, 1e-15));
    assert!(!close(0.0, 5e-324, 1e-15));
    assert!(!close(-5e-324, 5e-324, 1e-15));
    assert!(close(1e-323, 5e-324, 1e-15));
    assert!(!close(2e-323, 5e-324, 1e-15));
}

#[test]
fn check_gradient_fails_where_the_probes_cannot_resolve_the_slope() {
    // Every probe of 1e16 + x rounds to 1e16, so the differences say
    // nothing: neither a wrong partial (0) nor the right one (1) may pass.
    fn offset<R: Real>(v: &[R], slope: f64) -> R {
        R::from_parts(1e16 + v[0].value(), &v[..1], &[slope])
    }
    for slope in [0.0, 1.0] {
        let error = check_gradient(|v| offset(v, slope), &[0.0], 1e-9).unwrap_err();
        assert!(error.contains("cannot resolve"), "{error}");
    }
    // A nearly flat function under a large constant: the slope (5.5e-89)
    // is far below the rounding noise of 1e12 at every step.
    let error = check_gradient(|v| (v[0] * 0.01).tanh() + 1e12, &[1e4], 1e-7).unwrap_err();
    assert!(error.contains("cannot resolve"), "{error}");
}

#[test]
fn check_gradient_does_not_compare_against_an_estimate_that_never_settled() {
    // x sqrt(|x|) has slope 0 at 0 but infinite curvature there, so no
    // extrapolation is stable. An earlier version compared the gradient
    // with the least bad estimate anyway, passing 0.000363 and failing 0.
    fn root<R: Real>(v: &[R], slope: f64) -> R {
        let x = v[0].value();
        R::from_parts(x * x.abs().sqrt(), &v[..1], &[slope])
    }
    for slope in [0.000363, 0.0] {
        let error = check_gradient(|v| root(v, slope), &[0.0], 1e-6).unwrap_err();
        assert!(error.contains("did not converge"), "{error}");
    }
    // Every step crosses sqrt's domain at 1e-8: the message says so, not
    // that the values were too noisy.
    let error = check_gradient(|v| v[0].sqrt(), &[1e-8], 1e-6).unwrap_err();
    assert!(error.contains("not finite"), "{error}");
}

#[test]
fn check_gradient_keeps_a_fine_estimate_over_a_coarse_one_that_skipped_a_feature() {
    // 100 + 1e-8 sin(20 pi x) at 0: the first steps land on zeros of the
    // sine and read as flat. An earlier version widened the band around the
    // fine-step anchor by its rounding noise (about 9e-7), which let the
    // coarse estimate of exactly 0 in and win.
    fn sine<R: Real>(v: &[R], slope: f64) -> R {
        let w = 20.0 * std::f64::consts::PI;
        R::from_parts(100.0 + 1e-8 * (w * v[0].value()).sin(), &v[..1], &[slope])
    }
    assert!(check_gradient(|v| sine(v, 0.0), &[0.0], 1e-9).is_err());
    let slope = 1e-8 * 20.0 * std::f64::consts::PI;
    check_gradient(|v| sine(v, slope), &[0.0], 1e-9).unwrap();
}

#[test]
fn check_gradient_is_not_thrown_by_a_large_constant() {
    // Every central difference of 10_000_000 + x is exactly 1. An earlier
    // version took the rounding noise of the values for an unresolved slope
    // and failed this.
    check_gradient(|v| v[0] + 10_000_000.0, &[10.0], 1e-9).unwrap();
    check_gradient(|v| v[0] * v[0] + 1e10, &[10.0], 1e-9).unwrap();
    // The narrow bump again, under a constant. An earlier version passed a
    // gradient of 0 here and failed the right one: the noise filter dropped
    // the fine steps and left the coarse ones that jump over the bump.
    fn bump<R: Real>(v: &[R], slope: f64) -> R {
        let x = v[0].value();
        let s = x / 0.001;
        R::from_parts(10000.0 + x * (-s * s).exp(), &v[..1], &[slope])
    }
    for tol in [1e-7, 1e-9] {
        assert!(check_gradient(|v| bump(v, 0.0), &[0.0], tol).is_err());
    }
    check_gradient(|v| bump(v, 1.0), &[0.0], 1e-7).unwrap();
    // At 1e-9 the right gradient still fails: resolving a bump 0.001 wide
    // takes steps near 1e-4, where the rounding of 10000 is about 2e-8 of
    // the slope. The message says so rather than calling it wrong.
    let error = check_gradient(|v| bump(v, 1.0), &[0.0], 1e-9).unwrap_err();
    assert!(error.contains("uncertainty"), "{error}");
}

#[test]
fn powi_keeps_a_derivative_whose_intermediate_power_underflows() {
    // d/dx x^-1023 at 2 is -1023 * 2^-1024, a normal f64, but 2^-1024 alone
    // is formed as 1 / 2^1024, which overflows.
    let (value, grad) = value_and_gradient(|v| v[0].powi(-1023), &[2.0]);
    assert_eq!(value, 2f64.powi(-1023));
    check(
        "d/dx x^-1023",
        2.0,
        grad[0],
        -5.6906263931321675e-306,
        1e-15,
    );
    // One further, x^n itself comes out 0 from `powi` as well, although
    // 2^-1024 is a subnormal; the derivative -1024 * 2^-1025 = -2^-1015 is
    // still normal.
    let (_, grad) = value_and_gradient(|v| v[0].powi(-1024), &[2.0]);
    assert_eq!(grad[0], -2f64.powi(-1015));
    // A derivative that really overflows stays infinite.
    let (_, grad) = value_and_gradient(|v| v[0].powi(-1), &[1e-300]);
    assert_eq!(grad[0], f64::NEG_INFINITY);
    // The sign of the base derivative above 2^53 (fixed in numerics).
    let b = 9007199254740994.0;
    let (_, grad) = value_and_gradient(|v| v[0].powf(Var::from_f64(b)), &[-1.0]);
    assert_eq!(grad[0], -b);
    // Ordinary cases still match n x^(n - 1) to the bit.
    for (x, n) in [(1.7f64, 3), (-2.5, 4), (0.3, -2), (10.0, 7)] {
        let (_, grad) = value_and_gradient(|v| v[0].powi(n), &[x]);
        assert_eq!(grad[0].to_bits(), (f64::from(n) * x.powi(n - 1)).to_bits());
    }
}

#[test]
fn ln_gamma_has_no_slope_outside_its_domain() {
    for x in [-0.5, 0.0, -3.0] {
        let (value, grad) = value_and_gradient(|v| v[0].ln_gamma(), &[x]);
        assert_eq!(value, f64::INFINITY);
        assert!(grad[0].is_nan(), "{x}: {}", grad[0]);
    }
}

#[test]
fn the_slope_of_ln_phi_is_right_to_the_last_bit_past_its_cutoff() {
    // mpmath at 50 or more digits. Past -1e8, -x alone is one ulp low, and
    // the erfcx quotient was one ulp low just above -1e8.
    for (x, expected) in [
        (-100000000.00000001, 100000000.00000003),
        (-100000000.0, 100000000.00000001),
        (-99999999.0, 99999999.00000001),
        (-300000000.0, 300000000.0),
        (-300.5, 300.5033277133208),
        // One ulp high when the series stopped at 10/x^5.
        (-303.672, 303.67529295527123),
        (-1234.5, 1234.5008100434893),
        (-54321.0, 54321.00001840909),
    ] {
        assert_eq!(numerics::std_normal_log_cdf_derivative(x), expected, "{x}");
    }
}

#[test]
fn log_sum_exp_keeps_many_small_terms_beside_two_large_ones() {
    // ln(2 e^(-ln 2) + 1e6 e^-40), with -ln 2 rounded: 4.248377445750703e-12
    // from mpmath. Added one at a time to 1, each e^-40 term rounds away.
    // The answer is a difference of terms near ln 2, so a few ulp of ln 2
    // is the accuracy available.
    let mut xs = vec![-std::f64::consts::LN_2; 2];
    xs.extend(std::iter::repeat_n(-40.0, 1_000_000));
    let value = f64::log_sum_exp(&xs);
    assert!(
        (value - 4.248377445750703e-12).abs() <= 4.0 * f64::EPSILON,
        "{value}"
    );
    let (tape_value, grad) = value_and_gradient(|v| Var::log_sum_exp(v), &xs);
    assert_eq!(tape_value, value);
    // The two large entries share nearly all the weight; each small one has
    // e^(-40 + ln 2) / 2 of it.
    let small = (-40.0 + std::f64::consts::LN_2).exp() / 2.0;
    assert!(
        close(grad[0], 0.5, 1e-11) && close(grad[1], 0.5, 1e-11),
        "{grad:?}"
    );
    assert!(grad[2..].iter().all(|&w| close(w, small, 1e-11)));
    // All entries -inf: the weights are shared equally, the limit along
    // equal approach and the identity's slope for one entry.
    let (_, grad) = value_and_gradient(
        |v| Var::log_sum_exp(v),
        &[f64::NEG_INFINITY, f64::NEG_INFINITY],
    );
    assert_eq!(grad, vec![0.5, 0.5]);
}

#[test]
fn log_sum_exp_adds_the_tail_to_tied_maxima_not_to_one_of_them() {
    // Two entries of -ln 2 and a million of -52. An earlier version added
    // the tail (2.6e-17 in all) to the 1 of one maximum, where it rounded
    // away, and returned 0. Now the tail is divided among the ties:
    // ln 2 + ln_1p(tail / 2) - ln 2. The reference for these inputs is
    // 4.9293258835140045e-17; the other 2.3e-17 is the rounding of ln 2 in
    // -ln 2 + ln(2.0), half an ulp of ln 2, which this does not recover.
    let mut xs = vec![-std::f64::consts::LN_2; 2];
    xs.extend(std::iter::repeat_n(-52.0, 1_000_000));
    let tail = 1e6 * (-52.0 + std::f64::consts::LN_2).exp();
    let value = f64::log_sum_exp(&xs);
    assert!(close(value, tail / 2.0, 1e-9), "{value}");
    let (tape_value, _) = value_and_gradient(|v| Var::log_sum_exp(v), &xs);
    assert_eq!(tape_value, value);
    // Ties alone: ln(3 e^1.5) = 1.5 + ln 3.
    assert_eq!(f64::log_sum_exp(&[1.5, 1.5, 1.5]), 1.5 + 3f64.ln());
}

#[test]
fn from_parts_iter_does_not_reserve_for_a_long_run_of_constants() {
    let mut tape = Tape::new();
    let mut grad = [0.0];
    tape.gradient(&[1.0], &mut grad, |v| {
        let constant = Var::from_f64(2.0);
        let parts =
            std::iter::once((v[0], 3.0)).chain(std::iter::repeat_n((constant, 1.0), 1_000_000));
        Var::from_parts_iter(0.0, parts)
    });
    assert_eq!(grad, [3.0]);
    let [_, (_, parents), (_, partials), _] = tape.buffers();
    assert!(
        parents < 10_000 && partials < 10_000,
        "{parents} {partials}"
    );
    // A reused tape with room for exactly the edges recorded: the one real
    // edge fits, so the buffers must not be replaced. An earlier version
    // reserved 4097 slots here, which doubled them.
    let mut tape = Tape::with_capacity(8, 2);
    let [_, before_parents, before_partials, _] = tape.buffers();
    tape.gradient(&[1.0], &mut grad, |v| {
        let constant = Var::from_f64(2.0);
        let doubled = v[0] * 2.0;
        let parts =
            std::iter::once((doubled, 3.0)).chain(std::iter::repeat_n((constant, 1.0), 1_000_000));
        Var::from_parts_iter(0.0, parts)
    });
    assert_eq!(grad, [6.0]);
    let [_, parents, partials, _] = tape.buffers();
    assert_eq!((parents, partials), (before_parents, before_partials));
}
