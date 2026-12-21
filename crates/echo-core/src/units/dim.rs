//! Compile-time SI dimension.

use core::marker::PhantomData;

/// A compile-time SI dimension: the integer exponents of the seven SI base quantities.
///
/// The parameters are, in order, the exponents of length (m), mass (kg), time (s),
/// electric current (A), thermodynamic temperature (K), amount of substance (mol)
/// and luminous intensity (cd). Each parameter is a `typenum` integer such as
/// `typenum::consts::P1` or `typenum::consts::N2`, so the exponents are resolved
/// entirely at compile time. `Dim` is a zero-sized marker and is never instantiated.
///
/// Dimensional analysis (dimensionless ratios, products of powers) is performed
/// through the `typenum::Sum` and `typenum::Diff` of the exponents.
///
/// Terms: PH-01-040
pub struct Dim<L, M, Ti, I, Th, N, J>(PhantomData<(L, M, Ti, I, Th, N, J)>);
