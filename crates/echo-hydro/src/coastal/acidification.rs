//! Ocean acidification: carbonate-system equilibrium from DIC and total alkalinity,
//! air-sea CO2 exchange and the pH definition (PH-10-026 T0/T1).
//!
//! Equilibrium with K1, K2 (in mol m^-3, converted from mol kg^-1 by density):
//! `[H2CO3*] = [H+]^2 DIC / D`, `[HCO3-] = K1 [H+] DIC / D`,
//! `[CO3^2-] = K1 K2 DIC / D`, `D = [H+]^2 + K1 [H+] + K1 K2`;
//! total alkalinity `TA = [HCO3-] + 2 [CO3^2-] + K_w/[H+] - [H+]`.
//! The dissociation constants and solubility are inputs (Lueker et al. 2000; Weiss 1974;
//! unverified against the papers).
//!
//! Terms: PH-10-026

/// pH from hydrogen-ion concentration `[H+]` in mol m^-3.
///
/// Terms: PH-10-026
pub fn ph_from_concentration(h_mol_m3: f64) -> f64 {
    -(h_mol_m3 * 1.0e-3).log10()
}

/// Hydrogen-ion concentration in mol m^-3 from pH.
///
/// Terms: PH-10-026
pub fn concentration_from_ph(ph: f64) -> f64 {
    10.0_f64.powf(-ph) * 1.0e3
}

/// Carbonate state from DIC and total alkalinity (mol m^-3) at fixed K1, K2, Kw.
///
/// Terms: PH-10-026
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarbonateState {
    /// Hydrogen-ion concentration (mol m^-3).
    pub h: f64,
    /// CO2(aq) concentration (mol m^-3).
    pub co2: f64,
    /// Bicarbonate (mol m^-3).
    pub hco3: f64,
    /// Carbonate (mol m^-3).
    pub co3: f64,
    /// pH.
    pub ph: f64,
}

/// Solves the carbonate equilibrium for `h` by bisection on total alkalinity.
///
/// Terms: PH-10-026
#[allow(clippy::too_many_arguments)]
pub fn carbonate_equilibrium(
    dic: f64,
    ta: f64,
    k1: f64,
    k2: f64,
    kw: f64,
) -> Option<CarbonateState> {
    if !(dic > 0.0 && ta > 0.0 && k1 > 0.0 && k2 > 0.0 && kw > 0.0) {
        return None;
    }
    let species = |h: f64| -> (f64, f64, f64) {
        let d = h * h + k1 * h + k1 * k2;
        (h * h * dic / d, k1 * h * dic / d, k1 * k2 * dic / d)
    };
    let alk = |h: f64| -> f64 {
        let (co2, hco3, co3) = species(h);
        let _ = co2;
        hco3 + 2.0 * co3 + kw / h - h
    };
    let mut lo = 1.0e-9;
    let mut hi = 1.0e-2;
    if alk(lo) <= ta || alk(hi) >= ta {
        return None;
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if alk(mid) > ta {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let h = 0.5 * (lo + hi);
    let (co2, hco3, co3) = species(h);
    Some(CarbonateState {
        h,
        co2,
        hco3,
        co3,
        ph: ph_from_concentration(h),
    })
}

/// Sea-air CO2 flux `F = k (pCO2_w - pCO2_a)` in mol m^-2 s^-1, positive into the ocean.
///
/// Terms: PH-10-026
pub fn co2_flux(k: f64, pco2_water: f64, pco2_air: f64) -> f64 {
    k * (pco2_air - pco2_water)
}

/// Gas transfer velocity `k = 0.251 <u^2> (Sc/660)^(-1/2)` (Wanninkhof 2014; unverified).
///
/// `wind_speed` in m s^-1, `schmidt` dimensionless; returns m s^-1.
///
/// Terms: PH-10-026
pub fn gas_transfer_velocity(wind_speed: f64, schmidt: f64) -> f64 {
    // Wanninkhof's coefficient is in cm h^-1; convert to m s^-1.
    0.251 * wind_speed * wind_speed * (schmidt / 660.0).powf(-0.5) / 360_000.0
}
