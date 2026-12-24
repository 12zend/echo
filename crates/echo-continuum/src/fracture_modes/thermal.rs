//! Thermal shock and thermal fatigue (`PH-04-047`, `PH-04-048`).
//!
//! Terms: PH-04-047 PH-04-048

use echo_core::units::{Dimensionless, Length, Pressure, Temperature, Time};

use crate::inelastic::plasticity::{IsotropicHardening, J2Model};

use super::{FractureError, Result};

/// Fully constrained equibiaxial (plane-stress) thermal stress:
/// `σ_th = −E α ΔT / (1 − ν)`.
///
/// `linear_expansion_per_k` is α in K⁻¹; `delta_t` is the temperature change
/// (K, positive heating). The result is negative in compression for heating.
///
/// Terms: PH-04-047
pub fn constrained_thermal_stress(
    youngs: Pressure,
    poisson: Dimensionless,
    linear_expansion_per_k: f64,
    delta_t: Temperature,
) -> Result<Pressure> {
    let e = youngs.value();
    let nu = poisson.value();
    if e <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "Young's modulus must be positive",
        ));
    }
    if !(-1.0 < nu && nu < 0.5) {
        return Err(FractureError::OutOfRange(
            "Poisson's ratio must lie in (-1, 0.5)",
        ));
    }
    if !(linear_expansion_per_k > 0.0 && linear_expansion_per_k.is_finite()) {
        return Err(FractureError::InvalidParameter(
            "linear expansion coefficient must be positive",
        ));
    }
    let sigma = -e * linear_expansion_per_k * delta_t.value() / (1.0 - nu);
    if !sigma.is_finite() {
        return Err(FractureError::InvalidParameter(
            "thermal stress is not finite",
        ));
    }
    Ok(Pressure::new(sigma))
}

/// Critical temperature difference for thermal shock fracture:
/// `ΔT_c = σ_f (1 − ν) / (E α)`.
///
/// Returns the positive magnitude in K.
///
/// Terms: PH-04-047
pub fn critical_temperature_difference(
    fracture_strength: Pressure,
    youngs: Pressure,
    poisson: Dimensionless,
    linear_expansion_per_k: f64,
) -> Result<Temperature> {
    let sf = fracture_strength.value();
    let e = youngs.value();
    let nu = poisson.value();
    if sf <= 0.0 || e <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "strength and Young's modulus must be positive",
        ));
    }
    if !(-1.0 < nu && nu < 0.5) {
        return Err(FractureError::OutOfRange(
            "Poisson's ratio must lie in (-1, 0.5)",
        ));
    }
    if !(linear_expansion_per_k > 0.0 && linear_expansion_per_k.is_finite()) {
        return Err(FractureError::InvalidParameter(
            "linear expansion coefficient must be positive",
        ));
    }
    Ok(Temperature::new(
        sf * (1.0 - nu) / (e * linear_expansion_per_k),
    ))
}

/// Result of a one-dimensional quench simulation of a plate.
///
/// Terms: PH-04-047
#[derive(Debug, Clone, PartialEq)]
pub struct QuenchResult {
    /// Times of the recorded surface samples (s).
    pub sample_times: Vec<Time>,
    /// Surface temperature at the recorded samples (K).
    pub surface_temperature: Vec<Temperature>,
    /// Temperature of each cell (from the quenched face to the insulated back)
    /// at the recorded snapshots (K).
    pub snapshots: Vec<Vec<Temperature>>,
    /// Initial stored thermal energy per unit area (J m⁻²).
    pub initial_energy_j_per_m2: f64,
    /// Final stored thermal energy per unit area (J m⁻²).
    pub final_energy_j_per_m2: f64,
    /// Time-integrated heat removed through the surface per unit area (J m⁻²).
    pub heat_lost_j_per_m2: f64,
    /// Final temperature profile (K).
    pub final_profile: Vec<Temperature>,
}

/// Explicit conservative finite-volume quench of a plate of thickness `L`:
///
/// - `cells` uniform cells; face `x = 0` exchanges heat by `q = h (T_env − T_0)`;
/// - the back face `x = L` is insulated;
/// - interior conduction uses `k` and volumetric heat capacity `k / κ`.
///
/// `steps` must satisfy the explicit stability bounds (thermal diffusion number
/// and surface-exchange number below 0.4); otherwise `OutOfRange` is returned.
/// `snapshots` is the number of evenly spaced recorded profiles including the
/// final state.
///
/// Terms: PH-04-047
#[allow(clippy::too_many_arguments)]
pub fn quench_1d(
    cells: usize,
    thickness: Length,
    diffusivity_m2_per_s: f64,
    conductivity_w_per_m_k: f64,
    heat_transfer_w_per_m2_k: f64,
    initial_temperature: Temperature,
    ambient_temperature: Temperature,
    duration: Time,
    steps: usize,
    snapshots: usize,
) -> Result<QuenchResult> {
    let l = thickness.value();
    let kappa = diffusivity_m2_per_s;
    let k = conductivity_w_per_m_k;
    let h = heat_transfer_w_per_m2_k;
    let t_end = duration.value();
    if cells == 0 || l <= 0.0 || !kappa.is_finite() || kappa <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "quench needs positive cells, thickness and diffusivity",
        ));
    }
    if !(k > 0.0 && k.is_finite()) || h < 0.0 || !h.is_finite() {
        return Err(FractureError::InvalidParameter(
            "conductivity must be positive and heat transfer non-negative",
        ));
    }
    if t_end <= 0.0 || steps == 0 || snapshots == 0 {
        return Err(FractureError::InvalidParameter(
            "duration, steps and snapshots must be positive",
        ));
    }
    let dx = l / cells as f64;
    let dt = t_end / steps as f64;
    let diffusion_limit = 0.4 * dx * dx / kappa;
    let c_vol = k / kappa;
    let exchange_limit = if h > 0.0 {
        0.4 * c_vol * dx / h
    } else {
        f64::INFINITY
    };
    if dt > diffusion_limit.min(exchange_limit) {
        return Err(FractureError::OutOfRange(
            "explicit quench time step exceeds the stability limit",
        ));
    }
    let t0 = initial_temperature.value();
    let tenv = ambient_temperature.value();
    let mut temp = vec![t0; cells];
    let mut energy = c_vol * dx * temp.iter().sum::<f64>();
    let initial_energy = energy;
    let mut heat_lost = 0.0_f64;
    let mut sample_times = Vec::with_capacity(snapshots);
    let mut surface_temperature = Vec::with_capacity(snapshots);
    let mut profiles = Vec::with_capacity(snapshots);
    let sample_stride = (steps as f64 / snapshots as f64).ceil().max(1.0) as usize;
    sample_times.push(Time::new(0.0));
    surface_temperature.push(Temperature::new(temp[0]));
    profiles.push(temp.iter().map(|v| Temperature::new(*v)).collect());
    for step in 0..steps {
        let q_in = h * (tenv - temp[0]);
        let mut next = temp.clone();
        // Fluxes at cell faces: positive to the right (toward the back).
        let mut flux = vec![0.0_f64; cells + 1];
        flux[0] = q_in;
        for i in 0..cells - 1 {
            flux[i + 1] = -k * (temp[i + 1] - temp[i]) / dx;
        }
        flux[cells] = 0.0;
        for i in 0..cells {
            next[i] = temp[i] - dt * (flux[i + 1] - flux[i]) / (c_vol * dx);
        }
        temp = next;
        let new_energy = c_vol * dx * temp.iter().sum::<f64>();
        heat_lost -= new_energy - energy;
        energy = new_energy;
        if (step + 1) % sample_stride == 0 || step + 1 == steps {
            sample_times.push(Time::new((step + 1) as f64 * dt));
            surface_temperature.push(Temperature::new(temp[0]));
            profiles.push(temp.iter().map(|v| Temperature::new(*v)).collect());
        }
    }
    Ok(QuenchResult {
        sample_times,
        surface_temperature,
        snapshots: profiles,
        initial_energy_j_per_m2: initial_energy,
        final_energy_j_per_m2: energy,
        heat_lost_j_per_m2: heat_lost,
        final_profile: temp.iter().map(|v| Temperature::new(*v)).collect(),
    })
}

/// Coffin–Manson low-cycle fatigue life:
/// `Δε_p / 2 = ε_f' (2 N_f)^c` solved for `N_f`:
/// `N_f = ½ (Δε_p / (2 ε_f'))^{1/c}`.
///
/// `fatigue_ductility` is `ε_f' > 0`, `exponent` is `c < 0`.
///
/// Terms: PH-04-048
pub fn coffin_manson_cycles(
    plastic_strain_range: Dimensionless,
    fatigue_ductility: Dimensionless,
    exponent: Dimensionless,
) -> Result<Dimensionless> {
    let deps = plastic_strain_range.value();
    let ef = fatigue_ductility.value();
    let c = exponent.value();
    if deps <= 0.0 || !deps.is_finite() {
        return Err(FractureError::InvalidParameter(
            "plastic strain range must be positive",
        ));
    }
    if ef <= 0.0 || !ef.is_finite() {
        return Err(FractureError::InvalidParameter(
            "fatigue ductility coefficient must be positive",
        ));
    }
    if c >= 0.0 || !c.is_finite() {
        return Err(FractureError::OutOfRange(
            "Coffin-Manson exponent must be negative",
        ));
    }
    let n = 0.5 * (deps / (2.0 * ef)).powf(1.0 / c);
    if !(n.is_finite() && n > 0.0) {
        return Err(FractureError::OutOfRange(
            "Coffin-Manson life is not positive",
        ));
    }
    Ok(Dimensionless::new(n))
}

/// Plastic strain range of a fully constrained thermal cycle with
/// elastic-perfectly-plastic material:
/// `Δε_p = max(0, α ΔT − 2 σ_y / E)`.
///
/// `delta_t` is the peak-to-peak temperature range (K). Returns the range in K
/// units value; a non-positive result means the cycle stays elastic.
///
/// Terms: PH-04-048
pub fn constrained_cyclic_plastic_strain_range(
    linear_expansion_per_k: f64,
    delta_t: Temperature,
    youngs: Pressure,
    yield_stress: Pressure,
) -> Result<Dimensionless> {
    let alpha = linear_expansion_per_k;
    let dt = delta_t.value().abs();
    let e = youngs.value();
    let sy = yield_stress.value();
    if !(alpha > 0.0 && alpha.is_finite()) {
        return Err(FractureError::InvalidParameter(
            "linear expansion coefficient must be positive",
        ));
    }
    if e <= 0.0 || sy <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "modulus and yield stress must be positive",
        ));
    }
    let range = alpha * dt - 2.0 * sy / e;
    Ok(Dimensionless::new(range.max(0.0)))
}

/// Simulates symmetric strain-controlled uniaxial cycles with the crate's J2
/// material point (elastic-perfectly-plastic, `σ_Y = yield_stress`) and returns
/// the axial plastic strain range of the last cycle.
///
/// `mechanical_strain_range` is the peak-to-peak axial mechanical strain range
/// (dimensionless). This numerical driver is independent of the closed-form
/// constrained-cycle formula and is used to validate it.
///
/// Terms: PH-04-048
pub fn cyclic_plastic_strain_range_j2(
    youngs: Pressure,
    poisson: Dimensionless,
    yield_stress: Pressure,
    mechanical_strain_range: Dimensionless,
    cycles: usize,
    steps_per_cycle: usize,
) -> Result<Dimensionless> {
    if cycles == 0 || steps_per_cycle < 4 {
        return Err(FractureError::InvalidParameter(
            "need at least one cycle and four steps per cycle",
        ));
    }
    let model = J2Model::from_elastic_constants(
        youngs,
        poisson,
        yield_stress,
        IsotropicHardening::None,
        Pressure::new(0.0),
    )
    .map_err(|_| FractureError::InvalidParameter("invalid J2 material"))?;
    let mut state = model.initial_state();
    let amp = 0.5 * mechanical_strain_range.value();
    let e = youngs.value();
    let mut last_min = f64::INFINITY;
    let mut last_max = f64::NEG_INFINITY;
    for cycle in 0..cycles {
        let mut min_p = f64::INFINITY;
        let mut max_p = f64::NEG_INFINITY;
        for step in 0..=steps_per_cycle {
            let s = step as f64 / steps_per_cycle as f64;
            // Triangle wave: -amp -> +amp -> -amp.
            let strain = if s <= 0.5 {
                -amp + 4.0 * amp * s
            } else {
                amp - 4.0 * amp * (s - 0.5)
            };
            let eps = Dimensionless::new(strain);
            let stress = model
                .uniaxial_stress_step(&mut state, eps)
                .map_err(|_| FractureError::NoConvergence("J2 uniaxial step failed"))?;
            let plastic = strain - stress.value() / e;
            min_p = min_p.min(plastic);
            max_p = max_p.max(plastic);
        }
        if cycle + 1 == cycles {
            last_min = min_p;
            last_max = max_p;
        }
    }
    Ok(Dimensionless::new(last_max - last_min))
}
