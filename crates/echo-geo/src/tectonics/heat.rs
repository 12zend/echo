//! One-dimensional crustal heat flow and steady temperature profiles.
//!
//! Terms: PH-13-040

use echo_core::units::{Length, Temperature};

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn non_negative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

/// Fourier heat flow `q = k dT/dz` in W m^-2.
///
/// `conductivity` is in W m^-1 K^-1 and `gradient` in K m^-1 (positive downward,
/// so positive `q` is upward toward the surface).
///
/// Terms: PH-13-040
pub fn fourier_heat_flow(conductivity: f64, gradient: f64) -> f64 {
    conductivity * gradient
}

/// Surface heat flow from bottom heat flow and internally generated heat:
/// `q_s = q_b + A H` in W m^-2.
///
/// Terms: PH-13-040
pub fn surface_heat_flow(
    bottom_heat_flow_w_m2: f64,
    heat_production_w_m3: f64,
    thickness: Length,
) -> f64 {
    bottom_heat_flow_w_m2 + heat_production_w_m3 * thickness.value()
}

/// Bottom heat flow for a given surface heat flow and internal heating:
/// `q_b = q_s - A H`.
///
/// Terms: PH-13-040
pub fn bottom_heat_flow(
    surface_heat_flow_w_m2: f64,
    heat_production_w_m3: f64,
    thickness: Length,
) -> Result<f64, &'static str> {
    if !non_negative(thickness.value()) {
        return Err("thickness must be non-negative");
    }
    Ok(surface_heat_flow_w_m2 - heat_production_w_m3 * thickness.value())
}

/// Steady 1D crustal temperature with constant conductivity and uniform
/// radioactive heating `A`:
/// `T(z) = T_s + (q_s z - A z^2 / 2) / k` with `z` downward from the surface.
///
/// `surface_heat_flow_w_m2` is the surface heat flow (W m^-2),
/// `conductivity` is W m^-1 K^-1 and `heat_production` is W m^-3.
///
/// Terms: PH-13-040
pub fn steady_temperature(
    depth: Length,
    thickness: Length,
    surface_temp: Temperature,
    surface_heat_flow_w_m2: f64,
    conductivity: f64,
    heat_production_w_m3: f64,
) -> Result<Temperature, &'static str> {
    let z = depth.value();
    let h = thickness.value();
    if !positive(conductivity) || !positive(h) {
        return Err("conductivity and thickness must be positive");
    }
    if !z.is_finite() || z < 0.0 || z > h {
        return Err("depth must lie between 0 and the crustal thickness");
    }
    let t = surface_temp.value()
        + (surface_heat_flow_w_m2 * z - 0.5 * heat_production_w_m3 * z * z) / conductivity;
    Ok(Temperature::new(t))
}

/// Steady temperature profile sampled uniformly from the surface to the base.
///
/// Terms: PH-13-040
pub fn steady_temperature_profile(
    thickness: Length,
    samples: usize,
    surface_temp: Temperature,
    surface_heat_flow_w_m2: f64,
    conductivity: f64,
    heat_production_w_m3: f64,
) -> Result<Vec<(Length, Temperature)>, &'static str> {
    if samples < 2 {
        return Err("need at least two samples");
    }
    let h = thickness.value();
    let mut out = Vec::with_capacity(samples);
    for i in 0..samples {
        let z = h * i as f64 / (samples - 1) as f64;
        let t = steady_temperature(
            Length::new(z),
            thickness,
            surface_temp,
            surface_heat_flow_w_m2,
            conductivity,
            heat_production_w_m3,
        )?;
        out.push((Length::new(z), t));
    }
    Ok(out)
}
