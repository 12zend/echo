//! Age hardening: LSW coarsening, precipitate spacing and Orowan strengthening.
//!
//! Terms: PH-04-038

use echo_core::units::{Dimensionless, Length, Pressure, Time, Velocity};

use super::{MetallurgyError, Result, positive};

/// LSW coarsening law `r(t) = (r_0^3 + K t)^(1/3)` (m).
///
/// `k_lsw` is the coarsening rate constant K in m³ s^-1.
///
/// Terms: PH-04-038
pub fn lsw_radius(initial_radius: Length, k_lsw: f64, time: Time) -> Result<Length> {
    let r0 = initial_radius.value();
    let t = time.value();
    if !(positive(r0) && positive(k_lsw)) || t < 0.0 {
        return Err(MetallurgyError::InvalidInput(
            "LSW needs r_0 > 0, K > 0 and t ≥ 0",
        ));
    }
    Ok(Length::new((r0.powi(3) + k_lsw * t).cbrt()))
}

/// LSW coarsening rate `dr/dt = K/(3 r²)` (m s^-1).
///
/// Terms: PH-04-038
pub fn lsw_rate(radius: Length, k_lsw: f64) -> Result<Velocity> {
    let r = radius.value();
    if !(positive(r) && positive(k_lsw)) {
        return Err(MetallurgyError::InvalidInput(
            "LSW rate needs r > 0 and K > 0",
        ));
    }
    Ok(Velocity::new(k_lsw / (3.0 * r * r)))
}

/// Mean interparticle spacing from the volume fraction `f` and particle radius
/// `r`, `λ = (3 f / (4 π r³))^(-1/3) = r (4 π / (3 f))^(1/3)` (m).
///
/// Terms: PH-04-038
pub fn interparticle_spacing(volume_fraction: Dimensionless, radius: Length) -> Result<Length> {
    let f = volume_fraction.value();
    let r = radius.value();
    if !(positive(f) && f <= 1.0 && positive(r)) {
        return Err(MetallurgyError::OutOfRange(
            "spacing needs 0 < f ≤ 1 and r > 0",
        ));
    }
    let spacing = r * (4.0 * std::f64::consts::PI / (3.0 * f)).cbrt();
    Ok(Length::new(spacing))
}

/// Orowan strengthening increment
/// `Δσ = M G b / (2 π λ) · ln(d / (2 r_core))` (Pa).
///
/// `taylor` is the Taylor factor M, `shear_modulus` G in Pa, `burgers` b in m,
/// `spacing` λ in m, `diameter` d in m and `core_radius` the dislocation core
/// cutoff r_core in m. Requires `d > 2 r_core` so the logarithm is positive.
///
/// Terms: PH-04-038
pub fn orowan_increment(
    taylor: f64,
    shear_modulus: Pressure,
    burgers: Length,
    spacing: Length,
    diameter: Length,
    core_radius: Length,
) -> Result<Pressure> {
    let lambda = spacing.value();
    let d = diameter.value();
    let r0 = core_radius.value();
    let g = shear_modulus.value();
    let b = burgers.value();
    if !(positive(taylor) && positive(g) && positive(b) && positive(lambda) && positive(r0)) {
        return Err(MetallurgyError::InvalidInput(
            "Orowan strengthening needs positive M, G, b, λ and r_core",
        ));
    }
    if d <= 2.0 * r0 {
        return Err(MetallurgyError::OutOfRange(
            "Orowan logarithm requires particle diameter d > 2 r_core",
        ));
    }
    Ok(Pressure::new(
        taylor * g * b / (2.0 * std::f64::consts::PI * lambda) * (d / (2.0 * r0)).ln(),
    ))
}

/// Dissolved solute concentration after a fraction `f` has precipitated from an
/// initial concentration `c_0` into a precipitate containing fraction `c_p` of
/// the solute: `c = c_0 − f c_p`.
///
/// Terms: PH-04-038
pub fn dissolved_solute(
    initial: f64,
    precipitate_fraction: Dimensionless,
    precipitate_composition: f64,
) -> Result<f64> {
    let f = precipitate_fraction.value();
    if !(0.0..=1.0).contains(&f) || initial < 0.0 || precipitate_composition < 0.0 {
        return Err(MetallurgyError::OutOfRange(
            "solute balance needs 0 ≤ f ≤ 1 and non-negative concentrations",
        ));
    }
    let c = initial - f * precipitate_composition;
    if c < 0.0 {
        return Err(MetallurgyError::OutOfRange(
            "precipitated solute exceeds the initial concentration",
        ));
    }
    Ok(c)
}
