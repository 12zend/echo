//! Bessel functions `J₀` and `J₁` of complex argument, by power series.
//!
//! Used for the eddy-current field in a solid cylinder, `H(r) = H₀ J₀(κr)/J₀(κa)`.
//! The series loses about one digit per unit of `|z|²/4` in cancellation, so
//! the argument is limited to `|z| ≤ 12` (relative error about 10⁻¹²). Larger
//! arguments are refused with [`CircuitError::OutOfRange`] rather than computed inaccurately.
//!
//! Terms: PH-07-016, PH-07-036

use super::CircuitError;
use super::complex::Complex;

/// Largest `|z|` for which the power series is accurate.
pub const MAX_ARGUMENT: f64 = 12.0;

/// Iteration limit; the series converges well inside this for `|z| ≤ 12`.
const MAX_TERMS: usize = 200;

fn check(z: Complex) -> Result<(), CircuitError> {
    if z.re.is_finite() && z.im.is_finite() && z.abs() <= MAX_ARGUMENT {
        Ok(())
    } else {
        Err(CircuitError::OutOfRange(
            "Bessel argument must be finite with |z| ≤ 12",
        ))
    }
}

/// `J₀(z) = Σ_k (−z²/4)^k / (k!)²`.
///
/// Terms: PH-07-016
pub fn j0(z: Complex) -> Result<Complex, CircuitError> {
    check(z)?;
    let q = -(z * z).scale(0.25);
    let mut term = Complex::real(1.0);
    let mut sum = term;
    for k in 1..MAX_TERMS {
        term = term * q.scale(1.0 / ((k * k) as f64));
        sum = sum + term;
        if term.abs() <= 1e-18 * sum.abs().max(f64::MIN_POSITIVE) {
            break;
        }
    }
    Ok(sum)
}

/// `J₁(z) = (z/2) Σ_k (−z²/4)^k / (k! (k+1)!)`.
///
/// Terms: PH-07-016
pub fn j1(z: Complex) -> Result<Complex, CircuitError> {
    check(z)?;
    let q = -(z * z).scale(0.25);
    let mut term = Complex::real(1.0);
    let mut sum = term;
    for k in 1..MAX_TERMS {
        term = term * q.scale(1.0 / ((k * (k + 1)) as f64));
        sum = sum + term;
        if term.abs() <= 1e-18 * sum.abs().max(f64::MIN_POSITIVE) {
            break;
        }
    }
    Ok(sum * z.scale(0.5))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_values_at_one() {
        // Tabulated values (Abramowitz & Stegun, Table 9.1): J₀(1), J₁(1).
        let j0_1 = j0(Complex::real(1.0)).unwrap().re;
        let j1_1 = j1(Complex::real(1.0)).unwrap().re;
        assert!((j0_1 - 0.765_197_686_557_966_6).abs() < 1e-14);
        assert!((j1_1 - 0.440_050_585_744_933_5).abs() < 1e-14);
    }
}
