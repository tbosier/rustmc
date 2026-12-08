//! A log density written with `rustmc_core::ad`, sampled end to end by NUTS
//! through `target::sample_target` and held to the exactness gate.
//!
//! The model is the gate's conjugate regression (10 coefficients with
//! `Normal(0, 2)` priors, 100 rows, known noise scale 1), whose posterior is
//! Gaussian with moments computed in closed form by `exactness_support`. It
//! is written twice: as a user would write it first, each arithmetic
//! operation its own node (a handful per row), and with the likelihood fused
//! into one `from_parts` node.
//! Each is fitted at the shipped defaults and checked as `exactness.rs`
//! checks its fits: no divergences, bulk ESS at least 400, every mean and
//! variance within 4 MCSE of the exact one, and the whitened squared norm
//! within 4 MCSE of the dimension.
//!
//! The adapter below is a test fixture, not the library's: one tape per
//! worker thread, since `LogDensity` takes `&self` and a tape is not `Sync`.
#[path = "exactness_support/mod.rs"]
mod exactness_support;

use exactness_support::{check, default_config, GaussianTarget, RegressionData};
use rustmc_core::ad::{self, Real, Tape};
use rustmc_core::target::{sample_target, LogDensity};
use std::cell::RefCell;

const HALF_LN_TAU: f64 = 0.918_938_533_204_672_8;

/// `ln Normal(x | 0, scale)`, constants included.
fn normal_lpdf<R: Real>(x: R, scale: f64) -> R {
    let z = x / scale;
    z * z * -0.5 - (scale.ln() + HALF_LN_TAU)
}

#[derive(Clone, Copy)]
enum Style {
    /// One node per arithmetic operation, as a user writes it first.
    Scalar,
    /// The likelihood as one node with analytic partials.
    Fused,
}

struct Regression {
    data: RegressionData,
    style: Style,
}

impl Regression {
    fn log_density<R: Real>(&self, beta: &[R]) -> R {
        let d = &self.data;
        let mut lp = R::from_f64(0.0);
        for &b in beta {
            lp += normal_lpdf(b, d.tau);
        }
        match self.style {
            Style::Scalar => {
                for (row, &y) in d.x.chunks(d.p).zip(&d.y) {
                    let mu = ad::dot(beta, row);
                    lp += normal_lpdf(mu - y, d.sigma);
                }
                lp
            }
            Style::Fused => {
                // sum_i ln Normal(y_i | x_i beta, sigma) and its gradient
                // X'(y - X beta) / sigma^2, in plain f64.
                let values: Vec<f64> = beta.iter().map(|b| b.value()).collect();
                let mut value = 0.0;
                let mut partials = vec![0.0; d.p];
                for (row, &y) in d.x.chunks(d.p).zip(&d.y) {
                    let mu: f64 = row.iter().zip(&values).map(|(x, b)| x * b).sum();
                    let r = (y - mu) / d.sigma;
                    value += -0.5 * r * r - d.sigma.ln() - HALF_LN_TAU;
                    for (g, x) in partials.iter_mut().zip(row) {
                        *g += r / d.sigma * x;
                    }
                }
                lp + R::from_parts(value, beta, &partials)
            }
        }
    }
}

thread_local! {
    static TAPE: RefCell<Tape> = RefCell::new(Tape::new());
}

impl LogDensity for Regression {
    fn dimension(&self) -> usize {
        self.data.p
    }

    fn log_density_gradient(&self, position: &[f64], gradient: &mut [f64]) -> Result<f64, String> {
        Ok(TAPE.with(|tape| {
            tape.borrow_mut()
                .gradient(position, gradient, |beta| self.log_density(beta))
        }))
    }
}

/// The ad density differs from the gate's own `-|A beta - c|^2 / 2` by a
/// constant only, so their gradients agree and their differences between
/// two points agree.
fn assert_matches_the_closed_form(model: &Regression, target: &GaussianTarget) {
    let p = model.data.p;
    let points: Vec<Vec<f64>> = (0..4)
        .map(|k| (0..p).map(|j| ((k * p + j) as f64 * 0.73).sin()).collect())
        .collect();
    let mut offsets = Vec::new();
    for point in &points {
        let mut ad_grad = vec![0.0; p];
        let mut exact_grad = vec![0.0; p];
        let ad_value = model.log_density_gradient(point, &mut ad_grad).unwrap();
        let exact_value = target.log_density_gradient(point, &mut exact_grad).unwrap();
        offsets.push(ad_value - exact_value);
        for (a, e) in ad_grad.iter().zip(&exact_grad) {
            assert!(
                (a - e).abs() <= 1e-10 * e.abs().max(1.0),
                "gradient {a} against the closed form {e}"
            );
        }
        assert_eq!(ad_value, model.log_density(point.as_slice()));
    }
    for offset in &offsets {
        assert!((offset - offsets[0]).abs() < 1e-9 * offsets[0].abs());
    }
}

fn gate(style: Style, seed: u64) {
    let target = GaussianTarget::conjugate_regression();
    let model = Regression {
        data: RegressionData::conjugate(),
        style,
    };
    assert_matches_the_closed_form(&model, &target);
    let fit = sample_target(&model, default_config(seed), None).expect("sampling failed");
    let label = match style {
        Style::Scalar => "conjugate regression written with ad, one node per operation",
        Style::Fused => "conjugate regression written with ad, fused likelihood",
    };
    let outcome = check(label, &fit, &target);
    println!("{}", outcome.summary());
    outcome.assert_passed();
}

#[test]
fn nuts_on_an_ad_log_density_matches_the_exact_conjugate_posterior() {
    gate(Style::Scalar, 2401);
}

#[test]
fn nuts_on_a_fused_ad_log_density_matches_the_exact_conjugate_posterior() {
    gate(Style::Fused, 2402);
}

/// The gate over more seeds than the two above, both styles, printing every
/// fit's summary and the number that failed. If every standardized error
/// were an independent standard normal, a correct sampler would fail a
/// 10-dimensional fit's moment checks with probability about 0.13%
/// (`nominal_false_alarm_rate(10)`), so more than 2 failures in 20 fails the
/// study.
///
/// ```text
/// cargo test --release -p rustmc_core --test ad_sampler -- --ignored --nocapture
/// ```
#[test]
#[ignore = "measurement: forty fits; run by hand"]
fn the_ad_gate_over_twenty_seeds_per_style() {
    let target = GaussianTarget::conjugate_regression();
    for style in [Style::Scalar, Style::Fused] {
        let model = Regression {
            data: RegressionData::conjugate(),
            style,
        };
        let mut failed = 0;
        for seed in 10_000..10_020 {
            let fit = sample_target(&model, default_config(seed), None).expect("sampling failed");
            let outcome = check(&format!("seed {seed}"), &fit, &target);
            println!("{}", outcome.summary());
            failed += usize::from(!outcome.passed());
        }
        println!("{failed} of 20 fits failed");
        assert!(failed <= 2, "{failed} of 20 fits failed the gate");
    }
}
