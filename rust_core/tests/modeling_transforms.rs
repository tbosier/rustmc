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
}

const ALL: [Decl; 11] = [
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
        }
    }

    /// The constrained elements the Jacobian is taken with respect to: one
    /// per unconstrained coordinate.
    fn free_elements(self) -> Vec<usize> {
        match self {
            Decl::Real | Decl::Positive | Decl::Lower(_) | Decl::Upper(_) | Decl::Bounded(..) => {
                vec![0]
            }
            Decl::Vector(n)
            | Decl::PositiveVector(n)
            | Decl::BoundedVector(n, ..)
            | Decl::Ordered(n)
            | Decl::PositiveOrdered(n) => (0..n).collect(),
        }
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
        let free = decl.free_elements();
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

#[test]
fn gradients_match_finite_differences() {
    for decl in ALL {
        let target = NativeTarget::new(One {
            decl,
            weighted: true,
        })
        .unwrap();
        for y in points(target.dimension()) {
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
            let x = target.constrain(&y).unwrap();
            let back = target.unconstrain(&x).unwrap();
            let again = target.constrain(&back).unwrap();
            for (a, b) in x.params[0].values.iter().zip(&again.params[0].values) {
                assert!(
                    (a - b).abs() <= 1e-12 * a.abs().max(1.0),
                    "{decl:?} at {y:?}: {x:?} came back as {again:?}"
                );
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
    assert_eq!(at_origin(Decl::Bounded(-1.0, 3.0)), [1.0]);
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
        let cuts = p.ordered("c", 3);
        let probs = p.bounded_vector("q", 2, 0.0, 1.0);
        let sigma = p.positive("sigma");
        mu * -0.5 * mu + cuts[0] + probs[1].ln() - sigma
    }
}

#[test]
fn coordinates_are_named_in_the_graph_style() {
    let target = NativeTarget::new(Mixed).unwrap();
    assert_eq!(
        target.parameter_names(),
        ["mu", "c[0]", "c[1]", "c[2]", "q[0]", "q[1]", "sigma"]
    );
    let specs = target.parameters();
    assert_eq!(specs[1].name(), "c");
    assert_eq!(specs[1].shape(), [3]);
    assert_eq!(specs[1].unconstrained_range(), 1..4);
    assert_eq!(specs[2].shape(), [2]);
    assert_eq!(specs[2].unconstrained_range(), 4..6);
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
            let _ = p.vector("v", 0);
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

    // Bounds that are not finite or whose width overflows, for every kind
    // that takes them.
    let invalid: [(Decl, &str); 6] = [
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
}

/// Away from the origin, each transform gives the values and log Jacobian
/// of Stan's formulas, written here independently in their textbook form.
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

    // ordered, positive_ordered and bounded.
    let y = [0.5, -1.0, 0.2];
    let (values, log_jacobian) = at(Decl::Ordered(3), &y);
    close(
        &values,
        &[
            0.5,
            0.5 + (-1.0f64).exp(),
            0.5 + (-1.0f64).exp() + 0.2f64.exp(),
        ],
    );
    close(&[log_jacobian], &[-1.0 + 0.2]);
    let (values, log_jacobian) = at(Decl::PositiveOrdered(3), &y);
    let first = 0.5f64.exp();
    close(
        &values,
        &[
            first,
            first + (-1.0f64).exp(),
            first + (-1.0f64).exp() + 0.2f64.exp(),
        ],
    );
    close(&[log_jacobian], &[0.5 - 1.0 + 0.2]);
    let (values, log_jacobian) = at(Decl::Bounded(-1.0, 3.0), &[0.8]);
    close(&values, &[-1.0 + 4.0 * logistic(0.8)]);
    close(
        &[log_jacobian],
        &[(4.0 * logistic(0.8) * (1.0 - logistic(0.8))).ln()],
    );
}

/// Gradients far from the origin: |y| = 8 for the bounded transforms, where
/// the logistic terms are in their tails, and |y| = 3 for those that grow
/// like `exp(y)`.
#[test]
fn gradients_match_finite_differences_in_the_tails() {
    for decl in ALL {
        let target = NativeTarget::new(One {
            decl,
            weighted: true,
        })
        .unwrap();
        let magnitude = match decl {
            Decl::Bounded(..) | Decl::BoundedVector(..) => 8.0,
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
    assert!(with("c", vec![0.0, 0.0, 1.0])
        .unwrap_err()
        .contains("strictly increasing"));
    assert!(with("q", vec![0.5, 1.0])
        .unwrap_err()
        .contains("between the bounds"));
    assert!(with("sigma", vec![0.0]).unwrap_err().contains("positive"));
    assert!(with("q", vec![0.5]).unwrap_err().contains("needs 2 values"));
    assert!(with("sigma", vec![f64::NAN])
        .unwrap_err()
        .contains("non-finite"));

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
}
