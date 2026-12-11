//! Every constrained transform of `modeling::Params`, checked through the
//! public `NativeTarget` path:
//!
//! - its log Jacobian against the log absolute determinant of a
//!   finite-difference Jacobian of the transform itself (`constrain`), which
//!   knows nothing of the analytic formula;
//! - the gradient of a model using it, from `ad`, against finite differences
//!   (`ad::check_gradient`);
//! - the round trip constrained -> unconstrained -> constrained, where an
//!   inverse exists, and back to the same unconstrained point;
//! - its precision far into the tails, where a naive formula rounds to
//!   `ln 0`.
//!
//! Then the errors a model's declarations can raise.

use rustmc_core::ad::{self, Real};
use rustmc_core::modeling::{self, Constrained, ConstrainedParam, Model, NativeTarget, Params};
use rustmc_core::sampler::SamplerConfig;
use rustmc_core::target::LogDensity;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug)]
enum Decl {
    Real,
    Positive,
    Lower(f64),
    Upper(f64),
    Bounded(f64, f64),
    Vector(usize),
    PositiveVector(usize),
    BoundedVector(usize, f64, f64),
    Ordered(usize),
    PositiveOrdered(usize),
    Simplex(usize),
    UnitVector(usize),
    CholeskyCorr(usize),
    CholeskyCov(usize),
    CovMatrix(usize),
}

const ALL: [Decl; 22] = [
    Decl::Real,
    Decl::Positive,
    Decl::Lower(2.0),
    Decl::Upper(-1.0),
    Decl::Bounded(-1.0, 3.0),
    Decl::Vector(3),
    Decl::PositiveVector(3),
    Decl::BoundedVector(3, 0.5, 2.0),
    Decl::Ordered(1),
    Decl::Ordered(4),
    Decl::PositiveOrdered(4),
    Decl::Simplex(2),
    Decl::Simplex(5),
    Decl::UnitVector(2),
    Decl::UnitVector(3),
    Decl::CholeskyCorr(2),
    Decl::CholeskyCorr(4),
    Decl::CholeskyCov(1),
    Decl::CholeskyCov(3),
    Decl::CovMatrix(1),
    Decl::CovMatrix(2),
    Decl::CovMatrix(3),
];

impl Decl {
    fn declare<R: Real>(self, p: &mut Params<R>) -> Vec<R> {
        match self {
            Decl::Real => vec![p.real("x")],
            Decl::Positive => vec![p.positive("x")],
            Decl::Lower(lo) => vec![p.lower("x", lo)],
            Decl::Upper(hi) => vec![p.upper("x", hi)],
            Decl::Bounded(lo, hi) => vec![p.bounded("x", lo, hi)],
            Decl::Vector(n) => p.vector("x", n),
            Decl::PositiveVector(n) => p.positive_vector("x", n),
            Decl::BoundedVector(n, lo, hi) => p.bounded_vector("x", n, lo, hi),
            Decl::Ordered(n) => p.ordered("x", n),
            Decl::PositiveOrdered(n) => p.positive_ordered("x", n),
            Decl::Simplex(k) => p.simplex("x", k),
            Decl::UnitVector(n) => p.unit_vector("x", n),
            Decl::CholeskyCorr(k) => p.cholesky_corr("x", k),
            Decl::CholeskyCov(k) => p.cholesky_cov("x", k),
            Decl::CovMatrix(k) => p.cov_matrix("x", k),
        }
    }

    /// The constrained elements the Jacobian is taken with respect to: as
    /// many as there are unconstrained coordinates, determining the rest.
    /// `None` for a unit vector, which has no square Jacobian.
    fn free_elements(self) -> Option<Vec<usize>> {
        let lower = |k: usize, strict: bool| -> Vec<usize> {
            (0..k * k)
                .filter(|e| {
                    let (i, j) = (e / k, e % k);
                    if strict {
                        j < i
                    } else {
                        j <= i
                    }
                })
                .collect()
        };
        Some(match self {
            Decl::Real | Decl::Positive | Decl::Lower(_) | Decl::Upper(_) | Decl::Bounded(..) => {
                vec![0]
            }
            Decl::Vector(n)
            | Decl::PositiveVector(n)
            | Decl::BoundedVector(n, ..)
            | Decl::Ordered(n)
            | Decl::PositiveOrdered(n) => (0..n).collect(),
            Decl::Simplex(k) => (0..k - 1).collect(),
            Decl::UnitVector(_) => return None,
            Decl::CholeskyCorr(k) => lower(k, true),
            Decl::CholeskyCov(k) | Decl::CovMatrix(k) => lower(k, false),
        })
    }
}

/// One parameter. Unweighted, the log density is the log Jacobian alone;
/// weighted, it adds a smooth function of every constrained value, so a
/// gradient check reaches every value's derivative.
struct One {
    decl: Decl,
    weighted: bool,
}

impl Model for One {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let x = self.decl.declare(p);
        let mut lp = R::from_f64(0.0);
        if self.weighted {
            for (e, &v) in x.iter().enumerate() {
                let w = (e as f64 + 1.0).sin();
                lp += v * w + (v * 0.7).sin() * 0.3;
            }
        }
        lp
    }
}

/// Points spread over the unconstrained space, the origin included.
fn points(dimension: usize) -> Vec<Vec<f64>> {
    let mut points = vec![vec![0.0; dimension]];
    for t in 0..5 {
        points.push(
            (0..dimension)
                .map(|c| 2.5 * (1.3 * c as f64 + 0.7 * t as f64 + 0.4).sin())
                .collect(),
        );
    }
    points
}

fn constrained(target: &NativeTarget<One>, y: &[f64]) -> Vec<f64> {
    target.constrain(y).unwrap().params[0].values.clone()
}

/// `ln |det J|` of `y -> x[free]` by fourth-order central differences.
fn finite_difference_log_det(target: &NativeTarget<One>, y: &[f64], free: &[usize]) -> f64 {
    let d = y.len();
    let h = 1e-3;
    let mut jacobian = vec![0.0; d * d];
    for c in 0..d {
        let at = |offset: f64| {
            let mut point = y.to_vec();
            point[c] += offset;
            constrained(target, &point)
        };
        let (p2, p1, m1, m2) = (at(2.0 * h), at(h), at(-h), at(-2.0 * h));
        for (r, &e) in free.iter().enumerate() {
            jacobian[r * d + c] = (-p2[e] + 8.0 * p1[e] - 8.0 * m1[e] + m2[e]) / (12.0 * h);
        }
    }
    log_abs_det(&mut jacobian, d)
}

/// `ln |det A|` by Gaussian elimination with partial pivoting.
fn log_abs_det(a: &mut [f64], n: usize) -> f64 {
    let mut log_det = 0.0;
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i * n + col].abs().total_cmp(&a[j * n + col].abs()))
            .unwrap();
        for k in 0..n {
            a.swap(col * n + k, pivot * n + k);
        }
        let p = a[col * n + col];
        log_det += p.abs().ln();
        for row in col + 1..n {
            let factor = a[row * n + col] / p;
            for k in col..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
        }
    }
    log_det
}

#[test]
fn log_jacobians_match_finite_difference_determinants() {
    for decl in ALL {
        let Some(free) = decl.free_elements() else {
            continue;
        };
        let target = NativeTarget::new(One {
            decl,
            weighted: false,
        })
        .unwrap();
        for y in points(target.dimension()) {
            let analytic: f64 = target.log_density(&y).unwrap();
            let numeric = finite_difference_log_det(&target, &y, &free);
            assert!(
                (analytic - numeric).abs() < 1e-7,
                "{decl:?} at {y:?}: log Jacobian {analytic}, finite-difference \
                 log determinant {numeric}"
            );
        }
    }
}

/// The unit vector adds `-|y|^2 / 2` and nothing else.
#[test]
fn unit_vector_adds_the_radial_normal_term() {
    for n in [2, 3] {
        let target = NativeTarget::new(One {
            decl: Decl::UnitVector(n),
            weighted: false,
        })
        .unwrap();
        for y in points(n).into_iter().skip(1) {
            let r2: f64 = y.iter().map(|v| v * v).sum();
            let value: f64 = target.log_density(&y).unwrap();
            assert!((value + 0.5 * r2).abs() < 1e-14 * r2.max(1.0));
            let x = constrained(&target, &y);
            let norm: f64 = x.iter().map(|v| v * v).sum();
            assert!((norm - 1.0).abs() < 1e-15);
        }
    }

    // Where the direction is undefined (0) or the squared length under- or
    // overflows, the point is outside the support: the density is -inf for
    // the sampler, and constrain is an error rather than NaN values.
    let target = NativeTarget::new(One {
        decl: Decl::UnitVector(2),
        weighted: false,
    })
    .unwrap();
    for y in [[0.0, 0.0], [1e-200, 0.0], [1e200, 1e200]] {
        let value: f64 = target.log_density(&y).unwrap();
        assert_eq!(value, f64::NEG_INFINITY, "{y:?}");
        let mut gradient = [0.0; 2];
        let value = target.log_density_gradient(&y, &mut gradient).unwrap();
        assert!(!value.is_finite(), "{y:?}: {value}");
        let error = target.constrain(&y).unwrap_err();
        assert!(error.contains("outside the support"), "{y:?}: {error}");
    }
}

#[test]
fn gradients_match_finite_differences() {
    for decl in ALL {
        let target = NativeTarget::new(One {
            decl,
            weighted: true,
        })
        .unwrap();
        for y in points(target.dimension()) {
            if matches!(decl, Decl::UnitVector(_)) && y.iter().all(|&v| v == 0.0) {
                continue;
            }
            ad::check_gradient(|x| target.log_density(x).unwrap(), &y, 1e-6)
                .unwrap_or_else(|e| panic!("{decl:?}: {e}"));
            // The sampler's entry point agrees with the generic one, value
            // and gradient, and the generic gradient is the one checked
            // against finite differences above.
            let mut gradient = vec![0.0; y.len()];
            let value = target.log_density_gradient(&y, &mut gradient).unwrap();
            assert_eq!(value, target.log_density(&y).unwrap());
            let mut generic = vec![0.0; y.len()];
            ad::Tape::default().gradient(&y, &mut generic, |x| target.log_density(x).unwrap());
            assert_eq!(gradient, generic, "{decl:?} at {y:?}");
        }
    }
}

#[test]
fn constrained_values_round_trip() {
    for decl in ALL {
        let target = NativeTarget::new(One {
            decl,
            weighted: false,
        })
        .unwrap();
        for y in points(target.dimension()) {
            if matches!(decl, Decl::UnitVector(_)) && y.iter().all(|&v| v == 0.0) {
                continue;
            }
            let x = target.constrain(&y).unwrap();
            let back = target.unconstrain(&x).unwrap();
            let again = target.constrain(&back).unwrap();
            for (a, b) in x.params[0].values.iter().zip(&again.params[0].values) {
                assert!(
                    (a - b).abs() <= 1e-12 * a.abs().max(1.0),
                    "{decl:?} at {y:?}: {x:?} came back as {again:?}"
                );
            }
            if matches!(decl, Decl::UnitVector(_)) {
                // Not invertible: the point returned is the value itself.
                assert_eq!(back, x.params[0].values);
                continue;
            }
            for (a, b) in y.iter().zip(&back) {
                assert!(
                    (a - b).abs() <= 1e-9 * a.abs().max(1.0),
                    "{decl:?}: {y:?} came back as {back:?}"
                );
            }
        }
    }
}

/// Fixed values at the origin, which put each transform where Stan puts it.
#[test]
fn the_origin_maps_to_the_center_of_each_support() {
    let at_origin = |decl: Decl| {
        let target = NativeTarget::new(One {
            decl,
            weighted: false,
        })
        .unwrap();
        constrained(&target, &vec![0.0; target.dimension()])
    };
    for v in at_origin(Decl::Simplex(5)) {
        assert!((v - 0.2).abs() < 1e-15);
    }
    assert_eq!(at_origin(Decl::Bounded(-1.0, 3.0)), [1.0]);
    let identity: Vec<f64> = (0..16)
        .map(|e| if e / 4 == e % 4 { 1.0 } else { 0.0 })
        .collect();
    assert_eq!(at_origin(Decl::CholeskyCorr(4)), identity);
    assert_eq!(at_origin(Decl::CovMatrix(4)), identity);
    assert_eq!(at_origin(Decl::Ordered(3)), [0.0, 1.0, 2.0]);
    assert_eq!(at_origin(Decl::PositiveOrdered(3)), [1.0, 2.0, 3.0]);
}

/// Far into the tails, values stay inside the support where they can and
/// the log Jacobian stays finite and accurate.
#[test]
fn transforms_keep_their_precision_in_the_tails() {
    let target = |decl| {
        NativeTarget::new(One {
            decl,
            weighted: false,
        })
        .unwrap()
    };
    // ln(1 - tanh(25)^2) = 2 ln 2 - 50 - 2 ln(1 + e^-50); `1 - tanh^2` in
    // floating point would be 0. The diagonal is sech(25), not 0.
    let corr = target(Decl::CholeskyCorr(2));
    let value: f64 = corr.log_density(&[25.0]).unwrap();
    let exact = 2.0 * std::f64::consts::LN_2 - 50.0 - 2.0 * (-50.0_f64).exp().ln_1p();
    assert!((value - exact).abs() < 1e-12, "{value} against {exact}");
    let l = constrained(&corr, &[25.0]);
    // The inverse recovers 25 although the off-diagonal entry rounds to 1:
    // it reads the coordinate from the ratio to the diagonal.
    let back = corr.unconstrain(&corr.constrain(&[25.0]).unwrap()).unwrap();
    assert!((back[0] - 25.0).abs() < 1e-12 * 25.0, "{back:?}");
    let sech = 1.0 / 25.0_f64.cosh();
    assert!(
        (l[3] - sech).abs() < 1e-14 * sech,
        "{} against {sech}",
        l[3]
    );

    // A simplex whose first element takes almost all the mass keeps the
    // rest positive and its density finite.
    let simplex = target(Decl::Simplex(3));
    let x = constrained(&simplex, &[40.0, 0.0]);
    assert!(x.iter().all(|&v| v > 0.0), "{x:?}");
    assert!(simplex.log_density(&[40.0, 0.0]).unwrap().is_finite());
    assert!(simplex.log_density(&[-40.0, 30.0]).unwrap().is_finite());

    // A bounded value near its upper bound keeps the distance to it.
    let bounded = target(Decl::Bounded(-1.0, 3.0));
    let x = constrained(&bounded, &[30.0]);
    let gap = 4.0 / (1.0 + 30.0_f64.exp());
    assert!(((3.0 - x[0]) - gap).abs() < 1e-3 * gap);
    assert!(bounded.log_density(&[700.0]).unwrap().is_finite());

    // With a width near f64::MAX, the value far in the lower tail is the
    // product of the width and a logistic that underflows on its own, and
    // the gradient of a density linear in the value is finite.
    struct Wide;
    impl Model for Wide {
        fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
            p.bounded("x", 0.0, 1e308) * -2.0
        }
    }
    let wide = NativeTarget::new(Wide).unwrap();
    let x = wide.constrain(&[-746.0]).unwrap().params[0].values[0];
    let exact = (1e308_f64.ln() - 746.0).exp();
    assert!((x - exact).abs() < 1e-12 * exact, "{x} against {exact}");
    let mut gradient = [0.0];
    wide.log_density_gradient(&[0.0], &mut gradient).unwrap();
    // d/dy of -2 * 1e308 * logistic(y) at 0 is -5e307; the log Jacobian
    // adds 0 there.
    assert!(
        (gradient[0] + 5e307).abs() < 1e-12 * 5e307,
        "{}",
        gradient[0]
    );
}

// ---------------------------------------------------------------------------
// Declarations.

struct Mixed;

impl Model for Mixed {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let mu = p.real("mu");
        let theta = p.simplex("theta", 3);
        let l = p.cholesky_corr("L", 3);
        let sigma = p.positive("sigma");
        mu * -0.5 * mu + theta[0].ln() + l[4].ln() - sigma
    }
}

#[test]
fn coordinates_are_named_in_the_graph_style() {
    let target = NativeTarget::new(Mixed).unwrap();
    assert_eq!(
        target.parameter_names(),
        ["mu", "theta[0]", "theta[1]", "L[0]", "L[1]", "L[2]", "sigma"]
    );
    let specs = target.parameters();
    assert_eq!(specs[1].name(), "theta");
    assert_eq!(specs[1].shape(), [3]);
    assert_eq!(specs[1].unconstrained_range(), 1..3);
    assert_eq!(specs[2].shape(), [3, 3]);
    assert_eq!(specs[2].unconstrained_range(), 3..6);
    assert_eq!(specs[3].shape(), Vec::<usize>::new());
}

fn discovery_error<M: Model>(model: M) -> String {
    match NativeTarget::new(model) {
        Ok(_) => panic!("expected an error"),
        Err(e) => e,
    }
}

#[test]
fn invalid_declarations_are_errors() {
    struct Twice;
    impl Model for Twice {
        fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
            p.real("a") + p.positive("a")
        }
    }
    assert!(discovery_error(Twice).contains("more than once"));

    struct Bounds(f64, f64);
    impl Model for Bounds {
        fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
            p.bounded("b", self.0, self.1)
        }
    }
    assert!(discovery_error(Bounds(1.0, 1.0)).contains("not below"));
    assert!(discovery_error(Bounds(0.0, f64::INFINITY)).contains("not finite"));
    assert!(discovery_error(Bounds(f64::NAN, 1.0)).contains("not finite"));

    struct Empty;
    impl Model for Empty {
        fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
            let _ = p.simplex("s", 1);
            R::from_f64(0.0)
        }
    }
    assert!(discovery_error(Empty).contains("no unconstrained"));

    struct Collide;
    impl Model for Collide {
        fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
            p.real("a[0]") + p.vector("a", 2)[0]
        }
    }
    assert!(discovery_error(Collide).contains("share"));

    struct Unnamed;
    impl Model for Unnamed {
        fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
            p.real("")
        }
    }
    assert!(discovery_error(Unnamed).contains("empty"));

    // Sizes a transform cannot take (including matrices too large to
    // index), and bounds that are not finite or whose width overflows, for
    // every kind that takes them.
    let invalid: [(Decl, &str); 15] = [
        (Decl::CholeskyCorr(usize::MAX / 2), "too large"),
        (Decl::CholeskyCov(usize::MAX / 2), "too large"),
        (Decl::CovMatrix(usize::MAX / 2), "too large"),
        (Decl::UnitVector(0), "two elements"),
        (Decl::UnitVector(1), "two elements"),
        (Decl::Simplex(0), "at least 1"),
        (Decl::CholeskyCorr(0), "at least 1"),
        (Decl::CholeskyCov(0), "at least 1"),
        (Decl::CovMatrix(0), "at least 1"),
        (Decl::Lower(f64::NEG_INFINITY), "not finite"),
        (Decl::Upper(f64::NAN), "not finite"),
        (Decl::BoundedVector(2, 0.0, f64::INFINITY), "not finite"),
        (Decl::BoundedVector(2, 1.0, 0.0), "not below"),
        (Decl::Bounded(-1e308, 1e308), "overflows"),
        (Decl::Bounded(f64::NAN, 1.0), "not finite"),
    ];
    for (decl, message) in invalid {
        let error = discovery_error(One {
            decl,
            weighted: false,
        });
        assert!(error.contains(message), "{decl:?}: {error}");
    }

    // A simplex of three elements has coordinates s[0] and s[1] but
    // elements s[0], s[1] and s[2]; a scalar named s[2] collides with the
    // last element only.
    struct ElementCollision;
    impl Model for ElementCollision {
        fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
            p.simplex("s", 3)[0] + p.real("s[2]")
        }
    }
    assert!(discovery_error(ElementCollision).contains("element name `s[2]`"));
}

/// Away from the origin, each transform gives the values and log Jacobian
/// of Stan's formulas, written here independently in their textbook form
/// (`1 - sum of squares`, not the running logs the library uses). This pins
/// the order in which coordinates fill a matrix, which the finite-difference
/// and round-trip tests cannot see.
#[test]
fn transforms_match_stans_formulas_away_from_the_origin() {
    let at = |decl: Decl, y: &[f64]| {
        let target = NativeTarget::new(One {
            decl,
            weighted: false,
        })
        .unwrap();
        let jacobian: f64 = target.log_density(y).unwrap();
        (constrained(&target, y), jacobian)
    };
    let close = |a: &[f64], b: &[f64]| {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-13, "{a:?} against {b:?}");
        }
    };
    let logistic = |v: f64| 1.0 / (1.0 + (-v).exp());

    // cholesky_corr with k = 4, where row-major order ((1,0), (2,0), (2,1),
    // (3,0), ...) and column-major order ((1,0), (2,0), (3,0), (2,1), ...)
    // differ; for k = 3 below they coincide. Stan fills row by row.
    let y = [0.3, -0.2, 0.5, 0.1, -0.4, 0.25];
    let mut expected = [0.0; 16];
    let mut jacobian = 0.0;
    let mut next = 0;
    expected[0] = 1.0;
    for i in 1..4 {
        let mut used = 0.0;
        for j in 0..i {
            let z = f64::tanh(y[next]);
            next += 1;
            jacobian += (1.0 - z * z).ln();
            if j > 0 {
                jacobian += 0.5 * (1.0 - used).ln();
            }
            expected[i * 4 + j] = z * (1.0 - used).sqrt();
            used += expected[i * 4 + j] * expected[i * 4 + j];
        }
        expected[i * 4 + i] = (1.0 - used).sqrt();
    }
    let (values, log_jacobian) = at(Decl::CholeskyCorr(4), &y);
    close(&values, &expected);
    close(&[log_jacobian], &[jacobian]);

    // cholesky_corr (Stan's cholesky_corr_constrain): z = tanh(y) row by row.
    let y = [0.3, -0.2, 0.5];
    let z: Vec<f64> = y.iter().map(|v| v.tanh()).collect();
    let l20 = z[1];
    let l21 = z[2] * (1.0 - l20 * l20).sqrt();
    let expected = [
        1.0,
        0.0,
        0.0,
        z[0],
        (1.0 - z[0] * z[0]).sqrt(),
        0.0,
        l20,
        l21,
        (1.0 - l20 * l20 - l21 * l21).sqrt(),
    ];
    let jacobian = z.iter().map(|z| (1.0 - z * z).ln()).sum::<f64>() + 0.5 * (1.0 - l20 * l20).ln();
    let (values, log_jacobian) = at(Decl::CholeskyCorr(3), &y);
    close(&values, &expected);
    close(&[log_jacobian], &[jacobian]);

    // cholesky_cov and cov_matrix: each row's off-diagonal entries, then the
    // log of its diagonal entry.
    let y = [0.2, -0.4, 0.1, 0.7, -0.3, -0.5];
    let l = [
        y[0].exp(),
        0.0,
        0.0,
        y[1],
        y[2].exp(),
        0.0,
        y[3],
        y[4],
        y[5].exp(),
    ];
    let (values, log_jacobian) = at(Decl::CholeskyCov(3), &y);
    close(&values, &l);
    close(&[log_jacobian], &[y[0] + y[2] + y[5]]);
    let mut s = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            s[i * 3 + j] = (0..3).map(|m| l[i * 3 + m] * l[j * 3 + m]).sum();
        }
    }
    let (values, log_jacobian) = at(Decl::CovMatrix(3), &y);
    close(&values, &s);
    let stan = 3.0 * std::f64::consts::LN_2 + 4.0 * y[0] + 3.0 * y[2] + 2.0 * y[5];
    close(&[log_jacobian], &[stan]);

    // simplex (Stan 2.36's stick-breaking): z_k = logistic(y_k - ln(K - k - 1)).
    let y = [0.4, -0.7];
    let z0 = logistic(y[0] - 2f64.ln());
    let z1 = logistic(y[1]);
    let x0 = z0;
    let x1 = (1.0 - x0) * z1;
    let (values, log_jacobian) = at(Decl::Simplex(3), &y);
    close(&values, &[x0, x1, 1.0 - x0 - x1]);
    let stan = (z0 * (1.0 - z0)).ln() + (z1 * (1.0 - z1) * (1.0 - x0)).ln();
    close(&[log_jacobian], &[stan]);

    // ordered, positive_ordered and bounded.
    let y = [0.5, -1.0, 0.2];
    let (values, _) = at(Decl::Ordered(3), &y);
    close(
        &values,
        &[
            0.5,
            0.5 + (-1.0f64).exp(),
            0.5 + (-1.0f64).exp() + 0.2f64.exp(),
        ],
    );
    let (values, _) = at(Decl::PositiveOrdered(3), &y);
    let first = 0.5f64.exp();
    close(
        &values,
        &[
            first,
            first + (-1.0f64).exp(),
            first + (-1.0f64).exp() + 0.2f64.exp(),
        ],
    );
    let (values, log_jacobian) = at(Decl::Bounded(-1.0, 3.0), &[0.8]);
    close(&values, &[-1.0 + 4.0 * logistic(0.8)]);
    close(
        &[log_jacobian],
        &[(4.0 * logistic(0.8) * (1.0 - logistic(0.8))).ln()],
    );
}

/// `ln(1 - tanh(y)^2) = -2 ln cosh y`, accurate for large `|y|`.
fn log_sech2(y: f64) -> f64 {
    let a = y.abs();
    -2.0 * (a + (-2.0 * a).exp().ln_1p() - std::f64::consts::LN_2)
}

/// A correlation factor's third row far in the tails, where `1 - sum of
/// squares` is 0 in floating point: the entries and the log Jacobian keep
/// their relative precision, including the running remaining-length term.
#[test]
fn cholesky_corr_rows_keep_their_precision_in_the_tails() {
    let target = NativeTarget::new(One {
        decl: Decl::CholeskyCorr(3),
        weighted: false,
    })
    .unwrap();
    let y = [20.0, -18.0, 22.0];
    let l = constrained(&target, &y);
    let sech = |v: f64| 1.0 / v.cosh();
    let expected_21 = 22.0f64.tanh() * sech(-18.0);
    let expected_22 = sech(-18.0) * sech(22.0);
    assert!((l[7] - expected_21).abs() < 1e-14 * expected_21.abs());
    assert!(
        (l[8] - expected_22).abs() < 1e-12 * expected_22,
        "{} against {expected_22}",
        l[8]
    );
    let value: f64 = target.log_density(&y).unwrap();
    let exact = log_sech2(20.0) + log_sech2(-18.0) + log_sech2(22.0) + 0.5 * log_sech2(-18.0);
    assert!(
        (value - exact).abs() < 1e-12 * exact.abs(),
        "{value} against {exact}"
    );
    let back = target.unconstrain(&target.constrain(&y).unwrap()).unwrap();
    for (a, b) in y.iter().zip(&back) {
        assert!(
            (a - b).abs() < 1e-12 * a.abs(),
            "{y:?} came back as {back:?}"
        );
    }
}

/// Gradients far from the origin: |y| = 8 for the transforms that saturate
/// (bounded, simplex, correlation factor, unit vector), where the logistic
/// and tanh terms are in their tails, and |y| = 3 for those that grow like
/// `exp(y)`.
#[test]
fn gradients_match_finite_differences_in_the_tails() {
    for decl in ALL {
        let target = NativeTarget::new(One {
            decl,
            weighted: true,
        })
        .unwrap();
        let magnitude = match decl {
            Decl::Bounded(..)
            | Decl::BoundedVector(..)
            | Decl::Simplex(_)
            | Decl::CholeskyCorr(_)
            | Decl::UnitVector(_) => 8.0,
            _ => 3.0,
        };
        for sign in [1.0, -1.0] {
            let y: Vec<f64> = (0..target.dimension())
                .map(|c| sign * magnitude * if c % 2 == 0 { 1.0 } else { -0.9 })
                .collect();
            ad::check_gradient(|x| target.log_density(x).unwrap(), &y, 1e-6)
                .unwrap_or_else(|e| panic!("{decl:?} at {y:?}: {e}"));
        }
    }
}

/// A model whose declarations change after the first evaluation.
struct Shifty {
    calls: AtomicUsize,
    change: fn(usize) -> bool,
}

impl Model for Shifty {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let call = self.calls.fetch_add(1, Ordering::Relaxed);
        let x = p.vector("x", 2);
        if (self.change)(call) {
            return x[0] + p.positive("extra");
        }
        x[0] * x[0] * -0.5 + x[1] * x[1] * -0.5
    }
}

#[test]
fn changing_declarations_end_the_fit_with_an_error() {
    let config = SamplerConfig {
        num_chains: 1,
        num_draws: 20,
        num_warmup: 20,
        show_progress: false,
        ..Default::default()
    };
    let model = Shifty {
        calls: AtomicUsize::new(0),
        change: |call| call >= 30,
    };
    let error = modeling::fit(&model, config).unwrap_err();
    assert!(error.contains("one more than the first"), "{error}");

    let shape = Shifty {
        calls: AtomicUsize::new(0),
        change: |call| call >= 1,
    };
    let target = NativeTarget::new(&shape).unwrap();
    assert!(target.log_density(&[0.1, 0.2]).is_err());
    let mut gradient = [0.0; 2];
    assert!(target
        .log_density_gradient(&[0.1, 0.2], &mut gradient)
        .is_err());
    assert!(target.constrain(&[0.1, 0.2]).is_err());
    assert!(target
        .log_density(&[0.1])
        .unwrap_err()
        .contains("coordinates"));
    let mut short = [0.0; 1];
    let error = target
        .log_density_gradient(&[0.1, 0.2], &mut short)
        .unwrap_err();
    assert!(error.contains("gradient buffer"), "{error}");
}

/// After its first evaluation, declares `x` with another shape (`Reshape`)
/// or declares nothing (`Vanish`).
struct Morph {
    calls: AtomicUsize,
    reshape: bool,
}

impl Model for Morph {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let first = self.calls.fetch_add(1, Ordering::Relaxed) == 0;
        if first {
            return p.vector("x", 2)[0];
        }
        if self.reshape {
            p.positive_vector("x", 2)[0]
        } else {
            R::from_f64(0.0)
        }
    }
}

#[test]
fn a_different_kind_or_fewer_declarations_are_errors() {
    let reshape = NativeTarget::new(Morph {
        calls: AtomicUsize::new(0),
        reshape: true,
    })
    .unwrap();
    let error = reshape.log_density(&[0.1, 0.2]).unwrap_err();
    assert!(error.contains("declared `x` as Vector(2) there"), "{error}");
    let vanish = NativeTarget::new(Morph {
        calls: AtomicUsize::new(0),
        reshape: false,
    })
    .unwrap();
    let error = vanish.log_density(&[0.1, 0.2]).unwrap_err();
    assert!(
        error.contains("declared 0 parameters, but its first evaluation declared 1"),
        "{error}"
    );
}

#[test]
fn unconstrain_rejects_values_outside_the_support() {
    let target = NativeTarget::new(Mixed).unwrap();
    let good = target
        .constrain(&[0.3, 0.1, -0.2, 0.4, 0.5, -0.6, 0.2])
        .unwrap();
    target.unconstrain(&good).unwrap();
    let with = |name: &str, values: Vec<f64>| {
        let mut c = good.clone();
        let param = c.params.iter_mut().find(|p| p.name == name).unwrap();
        param.values = values;
        target.unconstrain(&c)
    };
    assert!(with("theta", vec![0.5, 0.4, 0.2])
        .unwrap_err()
        .contains("sum to 1"));
    assert!(with("theta", vec![1.2, -0.1, -0.1]).is_err());
    assert!(with("sigma", vec![0.0]).unwrap_err().contains("positive"));
    assert!(with("sigma", vec![f64::NAN])
        .unwrap_err()
        .contains("non-finite"));
    let not_unit = vec![1.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 1.0];
    assert!(with("L", not_unit)
        .unwrap_err()
        .contains("unit squared length"));
    let upper = vec![1.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert!(with("L", upper).unwrap_err().contains("above the diagonal"));

    let missing = Constrained {
        params: good.params[..2].to_vec(),
    };
    assert!(target
        .unconstrain(&missing)
        .unwrap_err()
        .contains("no value"));
    let mut reshaped = good.clone();
    reshaped.params[2] = ConstrainedParam {
        shape: vec![9],
        ..reshaped.params[2].clone()
    };
    assert!(target.unconstrain(&reshaped).unwrap_err().contains("shape"));
    let mut extra = good.clone();
    extra.params.push(ConstrainedParam {
        name: "nu".into(),
        shape: vec![],
        values: vec![1.0],
    });
    assert!(target
        .unconstrain(&extra)
        .unwrap_err()
        .contains("no parameter `nu`"));
    let mut twice = good.clone();
    twice.params.push(good.params[0].clone());
    assert!(target
        .unconstrain(&twice)
        .unwrap_err()
        .contains("given twice"));

    // Finite values whose unconstrained coordinates would not be: the
    // distance to a bound or between neighbors overflows.
    let one = |decl: Decl, values: Vec<f64>| {
        let target = NativeTarget::new(One {
            decl,
            weighted: false,
        })
        .unwrap();
        let shape = target.parameters()[0].shape();
        target.unconstrain(&Constrained {
            params: vec![ConstrainedParam {
                name: "x".into(),
                shape,
                values,
            }],
        })
    };
    for (decl, values) in [
        (Decl::Lower(-1e308), vec![1e308]),
        (Decl::Upper(1e308), vec![-1e308]),
        (Decl::Ordered(2), vec![-1e308, 1e308]),
    ] {
        let error = one(decl, values).unwrap_err();
        assert!(error.contains("too far"), "{decl:?}: {error}");
    }

    // Values outside the support of the other kinds.
    for (decl, values, message) in [
        (Decl::Ordered(3), vec![0.0, 0.0, 1.0], "strictly increasing"),
        (
            Decl::BoundedVector(3, 0.5, 2.0),
            vec![0.5, 1.0, 1.5],
            "between the bounds",
        ),
        (Decl::UnitVector(3), vec![1.0, 1.0, 0.0], "unit length"),
        (
            Decl::CholeskyCov(2),
            vec![1.0, 0.0, 0.3, -1.0],
            "diagonal must be positive",
        ),
    ] {
        let error = one(decl, values).unwrap_err();
        assert!(error.contains(message), "{decl:?}: {error}");
    }
    // The right shape with the wrong number of values.
    let vector = NativeTarget::new(One {
        decl: Decl::Vector(3),
        weighted: false,
    })
    .unwrap();
    let error = vector
        .unconstrain(&Constrained {
            params: vec![ConstrainedParam {
                name: "x".into(),
                shape: vec![3],
                values: vec![1.0, 2.0],
            }],
        })
        .unwrap_err();
    assert!(error.contains("needs 3 values"), "{error}");

    struct Cov;
    impl Model for Cov {
        fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
            p.cov_matrix("S", 2)[0]
        }
    }
    let cov = NativeTarget::new(Cov).unwrap();
    let matrix = |values: Vec<f64>| Constrained {
        params: vec![ConstrainedParam {
            name: "S".into(),
            shape: vec![2, 2],
            values,
        }],
    };
    assert!(cov
        .unconstrain(&matrix(vec![1.0, 0.5, 0.4, 1.0]))
        .unwrap_err()
        .contains("symmetric"));
    // Asymmetry is measured against the matrix's own scale, so a small
    // matrix is held to the same relative standard.
    assert!(cov
        .unconstrain(&matrix(vec![1e-12, 1e-9, 0.0, 1e-12]))
        .unwrap_err()
        .contains("symmetric"));
    assert!(cov
        .unconstrain(&matrix(vec![1.0, 2.0, 2.0, 1.0]))
        .unwrap_err()
        .contains("positive definite"));
}

/// A result within the sampler's value limit whose constrained draws are
/// not: a 600 x 600 covariance factor has 180,300 coordinates but 360,000
/// constrained values, and 3,000 draws of it hold 1.08 billion. The check
/// runs before anything is constrained, so the draws here are empty.
#[test]
fn constrained_draws_beyond_the_value_limit_are_an_error() {
    use rustmc_core::modeling::NativeFit;
    use rustmc_core::sampler::SampleResult;
    struct Big;
    impl Model for Big {
        fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
            p.cholesky_cov("L", 600)[0]
        }
    }
    let target = NativeTarget::new(Big).unwrap();
    let result = SampleResult {
        samples: vec![vec![Vec::new(); 3000]],
        unconstrained_samples: None,
        accept_rates: vec![0.8],
        step_sizes: vec![0.1],
        divergences: vec![0],
        transitions: vec![Vec::new()],
        param_names: target.parameter_names(),
        max_tree_depth: None,
    };
    let error = NativeFit::new(&target, result).unwrap_err();
    assert!(error.contains("safety limit"), "{error}");
}
