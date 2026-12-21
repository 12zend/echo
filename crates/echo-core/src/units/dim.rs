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

/// Runtime signature of a dimension: the seven SI base exponents in the order
/// (m, kg, s, A, K, mol, cd).
///
/// Used where the dimension is only known at run time, e.g. unit strings in
/// `params/**/*.toml` (T-0005) and field specs in the state store (T-0010).
///
/// Terms: PH-01-040
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DimSig(pub [i8; 7]);

impl DimSig {
    /// The dimensionless signature (all exponents zero).
    pub const DIMENSIONLESS: DimSig = DimSig([0; 7]);
}

impl core::fmt::Display for DimSig {
    /// Formats as an SI unit string such as `m^2 kg s^-2`, or `1` if dimensionless.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        const SYMBOLS: [&str; 7] = ["m", "kg", "s", "A", "K", "mol", "cd"];
        let mut first = true;
        for (sym, &e) in SYMBOLS.iter().zip(self.0.iter()) {
            if e == 0 {
                continue;
            }
            if !first {
                f.write_str(" ")?;
            }
            first = false;
            if e == 1 {
                f.write_str(sym)?;
            } else {
                write!(f, "{sym}^{e}")?;
            }
        }
        if first {
            f.write_str("1")?;
        }
        Ok(())
    }
}

/// A compile-time dimension whose exponents can be read at run time.
///
/// Implemented for every [`Dim`] whose parameters are `typenum` integers.
///
/// Terms: PH-01-040
pub trait Dimension: 'static {
    /// The runtime signature of this dimension.
    const SIG: DimSig;
}

impl<L, M, Ti, I, Th, N, J> Dimension for Dim<L, M, Ti, I, Th, N, J>
where
    L: typenum::Integer + 'static,
    M: typenum::Integer + 'static,
    Ti: typenum::Integer + 'static,
    I: typenum::Integer + 'static,
    Th: typenum::Integer + 'static,
    N: typenum::Integer + 'static,
    J: typenum::Integer + 'static,
{
    const SIG: DimSig = DimSig([L::I8, M::I8, Ti::I8, I::I8, Th::I8, N::I8, J::I8]);
}
