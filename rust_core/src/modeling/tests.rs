use super::*;
use crate::sampler::SamplerConfig;
use crate::target::sample_target;
use std::time::Instant;

/// A normal likelihood over `n` observations written one node per
/// operation, heavy enough that a gradient takes tens of microseconds.
struct Heavy {
    y: Vec<f64>,
}

impl Heavy {
    fn new(n: usize) -> Self {
        Self {
            y: (0..n)
                .map(|i| (i as f64 * 0.37).sin() * 2.0 + 1.0)
                .collect(),
        }
    }
}

impl Model for Heavy {
    fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
        let mu = p.real("mu");
        let sigma = p.positive("sigma");
        let ln_sigma = sigma.ln();
        let mut lp = mu * mu * -0.005 - sigma;
        for &y in &self.y {
            let z = (mu - y) / sigma;
            lp += z * z * -0.5 - ln_sigma;
        }
        lp
    }
}

fn config(threads: usize) -> SamplerConfig {
    SamplerConfig {
        num_chains: 4,
        num_draws: 300,
        num_warmup: 300,
        num_threads: threads,
        show_progress: false,
        seed: 11,
        ..Default::default()
    }
}

/// One thread runs one evaluation at a time and so needs one tape; four
/// threads running four chains overlap their evaluations, each on its own
/// tape, so the pool ends with more than one. A pool that serialized
/// evaluations (a lock held across the gradient) would end with one.
///
/// This depends on timing but not on the number of cores: a thread that the
/// scheduler preempts in the middle of an evaluation still holds the tape it
/// took, so on one core it takes a single preemption, over thousands of
/// evaluations that occupy most of the run, for a second tape to be made.
#[test]
fn chains_on_several_threads_evaluate_at_the_same_time() {
    let serial = NativeTarget::new(Heavy::new(200)).unwrap();
    let serial_result = sample_target(&serial, config(1), None).unwrap();
    assert_eq!(serial.pooled_tapes(), 1);
    let parallel = NativeTarget::new(Heavy::new(200)).unwrap();
    let parallel_result = sample_target(&parallel, config(4), None).unwrap();
    assert!(parallel.pooled_tapes() >= 2, "{}", parallel.pooled_tapes());
    assert!(parallel.pooled_tapes() <= 4);
    assert_eq!(serial_result.samples, parallel_result.samples);
}

/// Wall-clock time of four chains on one thread and on four, and the tapes
/// the pool ended with. Measured on a shared machine, so the times are
/// contended; the speedup bounds what serialization could be hiding.
///
/// ```text
/// cargo test --release -p rustmc_core --lib modeling::tests::tape_pool_timing -- --ignored --nocapture
/// ```
#[test]
#[ignore = "measurement: run by hand"]
fn tape_pool_timing() {
    for threads in [1, 4, 1, 4] {
        let target = NativeTarget::new(Heavy::new(2000)).unwrap();
        let start = Instant::now();
        let result = sample_target(&target, config(threads), None).unwrap();
        let elapsed = start.elapsed();
        let steps: usize = result
            .transitions
            .iter()
            .flatten()
            .map(|t| t.num_leapfrog_steps)
            .sum();
        println!(
            "{threads} thread(s): {:.3} s for {steps} leapfrog steps ({:.1} us per step), \
             {} tapes pooled",
            elapsed.as_secs_f64(),
            elapsed.as_secs_f64() * 1e6 / steps as f64,
            target.pooled_tapes()
        );
    }
}

/// Discovery evaluates once, at the origin for every transform but the
/// unit vector, which is undefined there and is read at all ones, so a
/// model that checks its values are finite does not fail in discovery. The
/// values the model sees there are recorded and checked.
#[test]
fn discovery_evaluates_once_at_finite_values() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    struct Count(AtomicUsize, Mutex<Vec<f64>>);
    impl Model for Count {
        fn log_density<R: Real>(&self, p: &mut Params<R>) -> R {
            let first = self.0.fetch_add(1, Ordering::Relaxed) == 0;
            let x = p.bounded("x", 0.0, 4.0);
            let u = p.unit_vector("u", 4);
            assert!(x.value().is_finite());
            assert!(u.iter().all(|v| v.value().is_finite()));
            if first {
                let mut seen = self.1.lock().unwrap();
                seen.push(x.value());
                seen.extend(u.iter().map(|v| v.value()));
            }
            x + u[0]
        }
    }
    let target = NativeTarget::new(Count(AtomicUsize::new(0), Mutex::new(Vec::new()))).unwrap();
    assert_eq!(target.model().0.load(Ordering::Relaxed), 1);
    assert_eq!(*target.model().1.lock().unwrap(), [2.0, 0.5, 0.5, 0.5, 0.5]);
    let values = target.constrain(&[0.0, 1.0, 1.0, 1.0, 1.0]).unwrap();
    assert_eq!(values.get("x").unwrap().values, [2.0]);
    assert_eq!(values.get("u").unwrap().values, [0.5; 4]);
}
