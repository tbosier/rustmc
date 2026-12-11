//! What a distribution accepts as an argument: one value or many, constant
//! or differentiable.

use crate::ad::Real;

/// Marks an argument of the model's own scalar type `R` (or a slice of
/// them): its partial derivatives are recorded.
#[derive(Debug, Clone, Copy)]
pub struct Same;

/// Marks a constant argument, an `f64` or a slice of them: nothing is
/// recorded for it.
#[derive(Debug, Clone, Copy)]
pub struct Const;

/// An argument a distribution accepts in place of a scalar: `R`, `f64`,
/// `&[R]`, `&[f64]`, `&Vec<R>`, `&Vec<f64>`, `Vec<R>`, `Vec<f64>`, `&[R; N]`
/// and `&[f64; N]`.
///
/// You do not implement or name this trait; it is what lets
/// `Normal::lpdf(&y, mu, 1.0)` take a slice of data, a parameter and a
/// constant in the same call. `M` is [`Same`] or [`Const`]. It exists only
/// so that both `R` and `f64` can be accepted in code generic over `R`, and
/// the compiler infers it.
///
/// One case it cannot infer: in code that is concretely `f64` (not generic
/// over `R`), an `f64` argument fits both markers, and the call fails with
/// "type annotations needed". Write the density in a function generic over
/// `R: Real`, as a model's `log_density` is, and call that with `f64`.
pub trait Arg<R: Real, M>: sealed::Sealed<M> {
    #[doc(hidden)]
    fn operand(&self) -> Operand<'_, R>;
}

/// The view of an argument the kernels read.
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub enum Operand<'a, R> {
    /// One value, broadcast to every element, with the input it came from
    /// if it is differentiable.
    Scalar(f64, Option<R>),
    /// Constant values, one per element.
    Values(&'a [f64]),
    /// Differentiable values, one per element.
    Inputs(&'a [R]),
}

impl<R: Real> Operand<'_, R> {
    /// The number of elements, or `None` for a scalar.
    pub(crate) fn len(&self) -> Option<usize> {
        match self {
            Operand::Scalar(..) => None,
            Operand::Values(v) => Some(v.len()),
            Operand::Inputs(v) => Some(v.len()),
        }
    }
}

mod sealed {
    pub trait Sealed<M> {}
    pub trait SealedCounts {}
}

impl<R: Real> sealed::Sealed<Same> for R {}
impl<R: Real> Arg<R, Same> for R {
    #[inline]
    fn operand(&self) -> Operand<'_, R> {
        Operand::Scalar(self.value(), Some(*self))
    }
}

impl sealed::Sealed<Const> for f64 {}
impl<R: Real> Arg<R, Const> for f64 {
    #[inline]
    fn operand(&self) -> Operand<'_, R> {
        Operand::Scalar(*self, None)
    }
}

macro_rules! slice_args {
    ($($ty:ty),*) => {$(
        impl<R: Real> sealed::Sealed<Same> for $ty {}
        impl<R: Real> Arg<R, Same> for $ty {
            #[inline]
            fn operand(&self) -> Operand<'_, R> {
                Operand::Inputs(&self[..])
            }
        }
    )*};
}
slice_args!(&[R], &Vec<R>, Vec<R>);

impl<R: Real, const N: usize> sealed::Sealed<Same> for &[R; N] {}
impl<R: Real, const N: usize> Arg<R, Same> for &[R; N] {
    #[inline]
    fn operand(&self) -> Operand<'_, R> {
        Operand::Inputs(&self[..])
    }
}

macro_rules! const_slice_args {
    ($($ty:ty),*) => {$(
        impl sealed::Sealed<Const> for $ty {}
        impl<R: Real> Arg<R, Const> for $ty {
            #[inline]
            fn operand(&self) -> Operand<'_, R> {
                Operand::Values(&self[..])
            }
        }
    )*};
}
const_slice_args!(&[f64], &Vec<f64>, Vec<f64>);

impl<const N: usize> sealed::Sealed<Const> for &[f64; N] {}
impl<R: Real, const N: usize> Arg<R, Const> for &[f64; N] {
    #[inline]
    fn operand(&self) -> Operand<'_, R> {
        Operand::Values(&self[..])
    }
}

/// Counts a discrete distribution accepts: one count or a slice of them, as
/// unsigned or signed integers or as `f64`.
///
/// A count that is negative or not a whole number is outside every support
/// here, and its log mass is `-inf`. So is an integer count above `2^53`
/// (the largest an `f64` holds exactly), which the conversion would round.
/// An `f64` count is taken as given: every `f64` above `2^53` is a whole
/// number, and the distributions treat it as one. Counts are data: nothing
/// is recorded for them.
pub trait Counts: sealed::SealedCounts {
    /// The number of counts, or `None` for a single count broadcast to
    /// every element.
    #[doc(hidden)]
    fn count_len(&self) -> Option<usize>;
    /// Count `i` as an `f64`, NaN where it is not representable exactly.
    #[doc(hidden)]
    fn count(&self, i: usize) -> f64;
}

/// Above this a count is not held exactly by an `f64`.
const MAX_EXACT: u64 = 1 << 53;

// The bound is checked on the integer: converted first, 2^53 + 1 would
// round to 2^53 and pass.
fn exact_unsigned(c: u64) -> f64 {
    if c > MAX_EXACT {
        f64::NAN
    } else {
        c as f64
    }
}

fn exact_signed(c: i64) -> f64 {
    if c.unsigned_abs() > MAX_EXACT {
        f64::NAN
    } else {
        c as f64
    }
}

macro_rules! count_types {
    ($convert:ident: $($int:ty),*) => {$(
        impl sealed::SealedCounts for $int {}
        impl Counts for $int {
            #[inline]
            fn count_len(&self) -> Option<usize> {
                None
            }
            #[inline]
            fn count(&self, _: usize) -> f64 {
                $convert(*self as _)
            }
        }
        impl sealed::SealedCounts for &[$int] {}
        impl Counts for &[$int] {
            #[inline]
            fn count_len(&self) -> Option<usize> {
                Some(self.len())
            }
            #[inline]
            fn count(&self, i: usize) -> f64 {
                $convert(self[i] as _)
            }
        }
        impl sealed::SealedCounts for &Vec<$int> {}
        impl Counts for &Vec<$int> {
            #[inline]
            fn count_len(&self) -> Option<usize> {
                Some(self.len())
            }
            #[inline]
            fn count(&self, i: usize) -> f64 {
                $convert(self[i] as _)
            }
        }
        impl<const N: usize> sealed::SealedCounts for &[$int; N] {}
        impl<const N: usize> Counts for &[$int; N] {
            #[inline]
            fn count_len(&self) -> Option<usize> {
                Some(N)
            }
            #[inline]
            fn count(&self, i: usize) -> f64 {
                $convert(self[i] as _)
            }
        }
    )*};
}
count_types!(exact_unsigned: u64, u32, usize);
count_types!(exact_signed: i64, i32);

fn exact_float(c: f64) -> f64 {
    c
}
count_types!(exact_float: f64);
