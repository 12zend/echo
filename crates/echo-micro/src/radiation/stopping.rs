//! Ionizing-radiation stopping power (PH-02-051) and Bragg peak (PH-02-052).
//!
//! T0 Bethe–Bloch mass stopping power without shell or density corrections:
//! `S = K z² (Z/A) (1/β²) [½ ln(2 m_e c² β² γ² T_max / I²) − β²]`
//! with `T_max = 2 m_e c² β² γ² / [1 + 2γ m_e/M + (m_e/M)²]`.
//! `K = 4π N_A r_e² m_e c²`; all public energies are joules, masses kg,
//! stopping power is returned as SI `f64` in J m² kg⁻¹
//! (1 MeV cm² g⁻¹ = 1.602176634e-14 J m² kg⁻¹).
//!
//! Terms: PH-02-051, PH-02-052

use echo_core::units::{Density, Energy, Mass};

use crate::radiation::{ELECTRON_MASS, MEV_IN_J, SPEED_OF_LIGHT, classical_electron_radius};

/// Conversion from MeV cm² g⁻¹ to SI J m² kg⁻¹.
///
/// Terms: PH-02-051
pub const MEV_CM2_G_TO_SI: f64 = 1.602_176_634e-14;

/// Target medium data used by the stopping model.
///
/// Terms: PH-02-051, PH-02-052
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Medium {
    /// Atomic number `Z` of the effective mixture.
    pub z: f64,
    /// Atomic weight `A` in g mol⁻¹.
    pub a_g_per_mol: f64,
    /// Mean excitation energy `I` (J).
    pub i_mean: Energy,
    /// Mass density (kg m⁻³), for converting mass depth to length.
    pub density: Density,
}

impl Medium {
    /// Liquid water at standard density (`Z_eff = 10`, `A = 18.01528`,
    /// `I = 75 eV` from the cards, not checked against ICRU).
    ///
    /// Terms: PH-02-051, PH-02-052
    pub fn water() -> Self {
        Self {
            z: 10.0,
            a_g_per_mol: 18.015_28,
            i_mean: Energy::new(75.0 * 1.602_176_634e-19),
            density: Density::new(1000.0),
        }
    }
}

/// Converts SI stopping power (J m² kg⁻¹) to MeV cm² g⁻¹.
///
/// Terms: PH-02-051, PH-02-052
pub fn si_to_mev_cm2_g(s: f64) -> f64 {
    s / MEV_CM2_G_TO_SI
}

/// Converts MeV cm² g⁻¹ to SI stopping power (J m² kg⁻¹).
///
/// Terms: PH-02-051, PH-02-052
pub fn mev_cm2_g_to_si(s: f64) -> f64 {
    s * MEV_CM2_G_TO_SI
}

/// Bethe constant `K = 4π N_A r_e² m_e c²` in J m² mol⁻¹.
///
/// The card value is 0.307075 MeV mol⁻¹ cm²; the SI form equals that value.
///
/// Terms: PH-02-051
pub fn bethe_k_si() -> f64 {
    let c = SPEED_OF_LIGHT.value();
    let me_c2 = ELECTRON_MASS.value() * c * c;
    4.0 * std::f64::consts::PI
        * crate::radiation::AVOGADRO
        * classical_electron_radius().powi(2)
        * me_c2
}

/// Maximum kinetic energy transferred in one collision `T_max` (J).
///
/// Returns zero when the projectile is not moving (`β² <= 0`).
///
/// Terms: PH-02-051
pub fn max_transfer_energy(kinetic: Energy, projectile_mass: Mass) -> Energy {
    let c = SPEED_OF_LIGHT.value();
    let mc2 = projectile_mass.value() * c * c;
    let total = kinetic.value() + mc2;
    let gamma = total / mc2;
    let beta2 = 1.0 - 1.0 / (gamma * gamma);
    if beta2.is_nan() || beta2 <= 0.0 {
        return Energy::new(0.0);
    }
    let me_c2 = ELECTRON_MASS.value() * c * c;
    let ratio = ELECTRON_MASS.value() / projectile_mass.value();
    let t_max = 2.0 * me_c2 * beta2 * gamma * gamma / (1.0 + 2.0 * gamma * ratio + ratio * ratio);
    Energy::new(t_max)
}

/// Bethe–Bloch mass stopping power in SI J m² kg⁻¹ (T0, no corrections).
///
/// Returns zero outside the region where the logarithmic bracket is positive
/// (the Bethe formula is not valid there; the lab warns about its range).
///
/// Terms: PH-02-051
pub fn bethe_bloch(kinetic: Energy, projectile_mass: Mass, charge: f64, medium: &Medium) -> f64 {
    let c = SPEED_OF_LIGHT.value();
    let mc2 = projectile_mass.value() * c * c;
    let total = kinetic.value() + mc2;
    let gamma = total / mc2;
    let beta2 = 1.0 - 1.0 / (gamma * gamma);
    if beta2.is_nan() || beta2 <= 0.0 {
        return 0.0;
    }
    let me_c2 = ELECTRON_MASS.value() * c * c;
    let t_max = max_transfer_energy(kinetic, projectile_mass).value();
    let i = medium.i_mean.value();
    let arg = 2.0 * me_c2 * beta2 * gamma * gamma * t_max / (i * i);
    if arg.is_nan() || arg <= 0.0 {
        return 0.0;
    }
    let bracket = 0.5 * arg.ln() - beta2;
    if bracket <= 0.0 {
        return 0.0;
    }
    let z_over_a_mol_per_kg = medium.z / (medium.a_g_per_mol * 1.0e-3);
    bethe_k_si() * charge * charge * z_over_a_mol_per_kg * (1.0 / beta2) * bracket
}

/// Simpson integral of `f` on `[a, b]` with an even number `steps >= 2`.
///
/// Terms: PH-02-051, PH-02-052
fn simpson(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, steps: usize) -> f64 {
    let n = if steps < 2 { 2 } else { steps + (steps % 2) };
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(a + i as f64 * h);
    }
    sum * h / 3.0
}

/// CSDA mass range `R = ∫_0.5MeV^E dE / S(E)` in kg m⁻².
///
/// The lower limit is 0.5 MeV as in the card (the contribution below it is
/// negligible for the 100 MeV benchmark). Returns zero when `kinetic <= 0.5 MeV`.
///
/// Terms: PH-02-051, PH-02-052
pub fn csda_range_mass(
    kinetic: Energy,
    projectile_mass: Mass,
    charge: f64,
    medium: &Medium,
    steps: usize,
) -> f64 {
    let low = 0.5 * MEV_IN_J;
    let high = kinetic.value();
    if high <= low {
        return 0.0;
    }
    simpson(
        |e| {
            let s = bethe_bloch(Energy::new(e), projectile_mass, charge, medium);
            if s > 0.0 { 1.0 / s } else { 0.0 }
        },
        low,
        high,
        steps,
    )
}

/// Energy deposition profile along mass depth for a monoenergetic ion.
///
/// `dose_si` is the local mass stopping power in J m² kg⁻¹ at each layer
/// boundary; `depth_mass_kg_m2` is the cumulative mass depth. The residual
/// energy below 0.5 MeV is deposited in the final layer so that the total
/// deposited energy equals the incident kinetic energy.
///
/// Terms: PH-02-052
#[derive(Debug, Clone, PartialEq)]
pub struct BraggProfile {
    /// Cumulative mass depth in kg m⁻² (starting at 0).
    pub depth_mass_kg_m2: Vec<f64>,
    /// Local energy deposition per mass thickness in SI J m² kg⁻¹.
    pub dose_si: Vec<f64>,
    /// Depth of maximum dose in kg m⁻².
    pub peak_depth_mass_kg_m2: f64,
    /// Depth of maximum dose in metres (using the medium density).
    pub peak_depth_m: f64,
}

/// Builds the Bragg depth–dose profile on a log-spaced energy grid.
///
/// `energy_bins` is the number of energy bins between 0.5 MeV and `kinetic`.
///
/// Terms: PH-02-052
pub fn bragg_profile(
    kinetic: Energy,
    projectile_mass: Mass,
    charge: f64,
    medium: &Medium,
    energy_bins: usize,
) -> BraggProfile {
    let n = energy_bins.max(2);
    let e_low = 0.5 * MEV_IN_J;
    let e_high = kinetic.value();
    let mut edges = Vec::with_capacity(n + 1);
    if e_high > e_low {
        let ratio = (e_high / e_low).powf(1.0 / n as f64);
        for i in 0..=n {
            edges.push(e_low * ratio.powi(i as i32));
        }
    } else {
        edges.push(e_low);
        edges.push(e_low.max(e_high));
    }

    let mut depth_masses = Vec::new();
    let mut doses = Vec::new();
    let mut depth = 0.0;
    // Walk from the highest energy toward the lowest energy (increasing depth).
    for i in (0..n).rev() {
        let e0 = edges[i];
        let e1 = edges[i + 1];
        let de = e1 - e0;
        let mid = 0.5 * (e0 + e1);
        let s = bethe_bloch(Energy::new(mid), projectile_mass, charge, medium);
        if s.is_nan() || s <= 0.0 {
            continue;
        }
        let dz = de / s;
        depth_masses.push(depth);
        doses.push(s);
        depth += dz;
    }
    // Residual below the lower edge: deposit it in a final thin layer.
    let residual = if e_high > e_low {
        e_low
    } else {
        e_high.max(0.0)
    };
    let s_low = bethe_bloch(Energy::new(e_low), projectile_mass, charge, medium);
    if residual > 0.0 && s_low > 0.0 {
        depth_masses.push(depth);
        doses.push(s_low);
        depth += residual / s_low;
    }
    depth_masses.push(depth);

    let mut peak_index = 0;
    for (i, d) in doses.iter().enumerate() {
        if *d > doses[peak_index] {
            peak_index = i;
        }
    }
    let peak_depth_mass = depth_masses.get(peak_index).copied().unwrap_or(0.0);
    let peak_depth_m = peak_depth_mass / medium.density.value();
    BraggProfile {
        depth_mass_kg_m2: depth_masses,
        dose_si: doses,
        peak_depth_mass_kg_m2: peak_depth_mass,
        peak_depth_m,
    }
}

/// Total deposited energy per unit area from a Bragg profile (J kg m⁻²?).
///
/// The integral `Σ dose_si · Δ(depth_mass)` equals the incident kinetic energy
/// when the residual below 0.5 MeV is included (J per particle).
///
/// Terms: PH-02-052
pub fn deposited_energy(profile: &BraggProfile) -> f64 {
    let profiles_len = profile.depth_mass_kg_m2.len();
    if profiles_len < 2 || profile.dose_si.len() + 1 != profiles_len {
        return 0.0;
    }
    let mut sum = 0.0;
    for (i, dose) in profile.dose_si.iter().enumerate() {
        let dz = profile.depth_mass_kg_m2[i + 1] - profile.depth_mass_kg_m2[i];
        sum += dose * dz;
    }
    sum
}
