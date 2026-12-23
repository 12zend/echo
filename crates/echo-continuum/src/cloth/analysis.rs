//! Closed-form reference relations for cloth and thin-sheet wrinkling.
//!
//! Terms: PH-04-062

use echo_core::units::{Dimensionless, Length};

use crate::cloth::material::{BendingRigidity, LineTension};

/// Cerda–Mahadevan (PRL 90, 074302, 2003) Eq. (5) wrinkle wavelength for a
/// stretched sheet with effective foundation stiffness `K = T / L^2`:
///
/// ```text
/// λ = 2 sqrt(π) (B / T)^(1/4) L^(1/2)
/// ```
///
/// `bending` is the plate bending rigidity `B` (N·m), `tension` is the
/// uniaxial membrane tension per unit width `T` (N/m), and `length` is the
/// stretched sheet length `L` (m). The coefficient and exponent were checked
/// against the published text of Cerda & Mahadevan (2003), Eq. (5):
/// `λ = 2√π (B/T)^{1/4} L^{1/2}`; the same paper also prints the equivalent
/// strained-sheet form below.
///
/// Terms: PH-04-062
pub fn cerda_mahadevan_wavelength(
    bending: BendingRigidity,
    tension: LineTension,
    length: Length,
) -> Length {
    let b = bending.value();
    let t = tension.value();
    let l = length.value();
    Length::new(2.0 * core::f64::consts::PI.sqrt() * (b / t).powf(0.25) * l.sqrt())
}

/// Strained-sheet form of Cerda & Mahadevan (2003), Eq. (5):
///
/// ```text
/// λ = (2 π L t)^(1/2) / [3 (1 - ν^2) γ]^(1/4)
/// ```
///
/// For a sheet of thickness `t`, length `L`, Poisson ratio `ν` and applied
/// longitudinal strain `γ`, with `B = E t^3 / (12 (1 - ν^2))` and
/// `T = E t γ` (Eq. (5) text uses `T ~ E h γ`). The two expressions are
/// algebraically identical; the test compares them.
///
/// Terms: PH-04-062
pub fn cerda_mahadevan_strained_wavelength(
    poisson: Dimensionless,
    thickness: Length,
    strain: Dimensionless,
    length: Length,
) -> Length {
    let nu = poisson.value();
    let t = thickness.value();
    let gamma = strain.value();
    let l = length.value();
    let nu_factor = 1.0 - nu * nu;
    let value = (2.0 * core::f64::consts::PI * l * t).sqrt() / (3.0 * nu_factor * gamma).powf(0.25);
    Length::new(value)
}
