//! Power controls for the modeling gate in `modeling_exactness.rs`: the same
//! fits, at the gate's seed and the two after it, with one term of a
//! transform's log Jacobian removed on purpose. The gate must fail each of
//! them on a moment
//! (a mean or variance 4 MCSE or more from the exact value), not merely on
//! the ESS floor or a divergence.
//!
//! - Without the simplex's `ln(remaining stick)` terms, the density of the
//!   Dirichlet-multinomial posterior is multiplied by
//!   `1 / ((1 - theta_0) (1 - theta_0 - theta_1))`.
//! - Without the correlation factor's `0.5 ln(remaining length)` terms, the
//!   LKJ density loses a factor that depends on the off-diagonal entries of
//!   rows 2 and 3.
//!
//! The faults come from `rustmc_core::fault_injection`, compiled in only
//! with the `fault-injection` feature:
//!
//! ```text
//! cargo test --release -p rustmc_core --features fault-injection --test modeling_power -- --nocapture
//! ```
//!
//! The selected fault is process-wide, so each test takes [`LOCK`] and
//! restores the correct transforms when it finishes, even by panicking.
//! Nothing else runs in this test binary.
#![cfg(feature = "fault-injection")]

#[path = "modeling_support/mod.rs"]
mod modeling_support;

use modeling_support::*;
use rustmc_core::fault_injection::{self, Fault};
use std::sync::Mutex;

static LOCK: Mutex<()> = Mutex::new(());

struct Injected<'a> {
    _lock: std::sync::MutexGuard<'a, ()>,
}

impl Injected<'_> {
    fn new(fault: Fault) -> Self {
        let lock = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        fault_injection::set(fault);
        Self { _lock: lock }
    }
}

impl Drop for Injected<'_> {
    fn drop(&mut self) {
        fault_injection::set(Fault::None);
    }
}

/// The gate failed the fit, and on a finite moment error of at least 4
/// MCSE: both, so that a gate that stopped recording its moment failures
/// would not pass this test on the numbers alone.
fn caught(outcome: &Outcome) {
    println!("{}", outcome.report());
    assert!(
        !outcome.passed() && outcome.failed_on_a_moment(),
        "the gate missed the fault: {}",
        outcome.report()
    );
}

/// Seeds per fault: the gate's own seed and the two after it.
const SEEDS: u64 = 3;

#[test]
fn the_gate_catches_a_simplex_without_its_stick_terms() {
    let _fault = Injected::new(Fault::DropSimplexStickJacobian);
    for seed in 3102..3102 + SEEDS {
        caught(&dirichlet_multinomial(default_config(seed)));
    }
}

#[test]
fn the_gate_catches_a_correlation_factor_without_its_length_terms() {
    let _fault = Injected::new(Fault::DropCholeskyCorrJacobian);
    for seed in 3103..3103 + SEEDS {
        caught(&lkj(default_config(seed), 4, 2.0));
    }
}

/// The hooks are inert once the fault is cleared: each case passes at its
/// gate seed.
#[test]
fn without_a_fault_the_same_fits_pass() {
    let _fault = Injected::new(Fault::None);
    let outcome = dirichlet_multinomial(default_config(3102));
    println!("{}", outcome.report());
    outcome.assert_passed();
    let outcome = lkj(default_config(3103), 4, 2.0);
    println!("{}", outcome.report());
    outcome.assert_passed();
}
