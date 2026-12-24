//! Lithosphere loading: Airy isostasy, flexure of an elastic plate, Boussinesq
//! half-space displacement, Maxwell relaxation and postglacial rebound.
//!
//! Terms: PH-13-003, PH-13-006, PH-13-024, PH-13-025

use echo_core::units::{Acceleration, Density, Force, Length, Pressure, Time};

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn non_negative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

/// Airy local isostasy root depth: `r = h rho_c / (rho_m - rho_c)`.
///
/// Terms: PH-13-003, PH-13-024
pub fn airy_root(
    load_height: Length,
    crust_density: Density,
    mantle_density: Density,
) -> Result<Length, &'static str> {
    let delta = mantle_density.value() - crust_density.value();
    if !positive(crust_density.value()) || !positive(mantle_density.value()) || !positive(delta) {
        return Err("densities must be positive with mantle denser than crust");
    }
    Ok(Length::new(
        load_height.value() * crust_density.value() / delta,
    ))
}

/// Crustal thickness under a load: `H_c = H_0 + h + r`.
///
/// Terms: PH-13-003, PH-13-024
pub fn crustal_thickness(base: Length, load_height: Length, root: Length) -> Length {
    Length::new(base.value() + load_height.value() + root.value())
}

/// Pratt local isostasy density at load height `h`: `rho(h) = rho_0 D / (D + h)`.
///
/// Terms: PH-13-024
pub fn pratt_density(
    load_height: Length,
    reference_density: Density,
    compensation_depth: Length,
) -> Result<Density, &'static str> {
    let d = compensation_depth.value();
    if !positive(d) || !positive(reference_density.value()) {
        return Err("compensation depth and reference density must be positive");
    }
    let denom = d + load_height.value();
    if denom <= 0.0 {
        return Err("load height exceeds the compensation depth");
    }
    Ok(Density::new(reference_density.value() * d / denom))
}

/// Flexural rigidity of an elastic plate: `D = E T_e^3 / (12 (1 - nu^2))`.
///
/// Returned in N m (kg m^2 s^-2).
///
/// Terms: PH-13-003, PH-13-006, PH-13-024
pub fn flexural_rigidity(
    youngs_modulus: Pressure,
    elastic_thickness: Length,
    poisson_ratio: f64,
) -> Result<f64, &'static str> {
    if !positive(youngs_modulus.value())
        || !positive(elastic_thickness.value())
        || !poisson_ratio.is_finite()
        || poisson_ratio.abs() >= 1.0
    {
        return Err("invalid elastic plate parameters");
    }
    let te = elastic_thickness.value();
    Ok(youngs_modulus.value() * te * te * te / (12.0 * (1.0 - poisson_ratio * poisson_ratio)))
}

/// Flexural parameter `alpha = (4 D / (delta_rho g))^(1/4)`.
///
/// Terms: PH-13-003, PH-13-006, PH-13-024
pub fn flexural_parameter(
    rigidity_n_m: f64,
    density_contrast: Density,
    gravity: Acceleration,
) -> Result<Length, &'static str> {
    if !positive(rigidity_n_m) || !positive(density_contrast.value()) || !positive(gravity.value())
    {
        return Err("invalid flexural parameters");
    }
    let ratio = 4.0 * rigidity_n_m / (density_contrast.value() * gravity.value());
    Ok(Length::new(ratio.sqrt().sqrt()))
}

/// Solves `D w'''' + delta_rho g w = q` on a periodic 1D grid of spacing `spacing`
/// by a discrete Fourier transform. Loads and deflections are positive downward.
///
/// Terms: PH-13-003, PH-13-006, PH-13-024
pub fn flexure_profile(
    load: &[Pressure],
    spacing: Length,
    rigidity_n_m: f64,
    density_contrast: Density,
    gravity: Acceleration,
) -> Result<Vec<Length>, &'static str> {
    let n = load.len();
    let dx = spacing.value();
    if n < 2 || !positive(dx) {
        return Err("flexure grid needs at least two samples with positive spacing");
    }
    if !positive(rigidity_n_m) || !positive(density_contrast.value()) || !positive(gravity.value())
    {
        return Err("invalid flexural parameters");
    }
    let restoring = density_contrast.value() * gravity.value();
    let length = n as f64 * dx;
    let q: Vec<f64> = load.iter().map(|p| p.value()).collect();

    let mut w = vec![0.0_f64; n];
    let two_pi = std::f64::consts::TAU;
    // Sum over wavenumbers k; inverse transform at each x_j.
    // Coefficient for each k is computed from the forward transform.
    for k in 0..n {
        let m = if k <= n / 2 {
            k as f64
        } else {
            (k as f64) - n as f64
        };
        let wavenumber = two_pi * m / length;
        let stiffness = rigidity_n_m * wavenumber.powi(4) + restoring;
        let mut re = 0.0;
        let mut im = 0.0;
        for (j, &qj) in q.iter().enumerate() {
            let angle = -two_pi * (k * j) as f64 / n as f64;
            re += qj * angle.cos();
            im += qj * angle.sin();
        }
        let coeff_re = re / n as f64 / stiffness;
        let coeff_im = im / n as f64 / stiffness;
        for (j, wj) in w.iter_mut().enumerate() {
            let angle = two_pi * (k * j) as f64 / n as f64;
            *wj += coeff_re * angle.cos() - coeff_im * angle.sin();
        }
    }
    Ok(w.into_iter().map(Length::new).collect())
}

/// Boussinesq vertical surface displacement due to a point load on a half-space:
/// `w(r) = (1 - nu^2) P / (pi E r)`, positive downward.
///
/// Terms: PH-13-006
pub fn boussinesq_point_displacement(
    load: Force,
    distance: Length,
    youngs_modulus: Pressure,
    poisson_ratio: f64,
) -> Result<Length, &'static str> {
    if !positive(distance.value())
        || !positive(youngs_modulus.value())
        || !poisson_ratio.is_finite()
        || poisson_ratio.abs() >= 1.0
    {
        return Err("invalid Boussinesq parameters");
    }
    let w = (1.0 - poisson_ratio * poisson_ratio) * load.value()
        / (std::f64::consts::PI * youngs_modulus.value() * distance.value());
    Ok(Length::new(w))
}

/// Maxwell relaxation time `tau = eta / mu` from viscosity (Pa s) and shear
/// modulus (Pa).
///
/// Terms: PH-13-006, PH-13-025
pub fn maxwell_time(viscosity_pa_s: f64, shear_modulus: Pressure) -> Result<Time, &'static str> {
    if !positive(viscosity_pa_s) || !positive(shear_modulus.value()) {
        return Err("viscosity and shear modulus must be positive");
    }
    Ok(Time::new(viscosity_pa_s / shear_modulus.value()))
}

/// Integrates the Maxwell relaxation `du/dt = -u / tau` by RK4 and returns
/// `u(t)`.
///
/// Terms: PH-13-006, PH-13-025
pub fn maxwell_relaxation(
    initial: Length,
    tau: Time,
    time: Time,
    steps: usize,
) -> Result<Length, &'static str> {
    if !positive(tau.value()) || !non_negative(time.value()) {
        return Err("tau must be positive and time non-negative");
    }
    if steps == 0 {
        return Err("steps must be positive");
    }
    let dt = time.value() / steps as f64;
    let mut u = initial.value();
    for _ in 0..steps {
        let k1 = -u / tau.value();
        let k2 = -(u + 0.5 * dt * k1) / tau.value();
        let k3 = -(u + 0.5 * dt * k2) / tau.value();
        let k4 = -(u + dt * k3) / tau.value();
        u += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    Ok(Length::new(u))
}

/// Isostatic depression caused by an ice load: `w = rho_ice H_ice / rho_m`.
///
/// Terms: PH-13-025
pub fn ice_load_depression(
    ice_thickness: Length,
    ice_density: Density,
    mantle_density: Density,
) -> Result<Length, &'static str> {
    if !non_negative(ice_thickness.value())
        || !positive(ice_density.value())
        || !positive(mantle_density.value())
    {
        return Err("invalid ice load parameters");
    }
    Ok(Length::new(
        ice_density.value() * ice_thickness.value() / mantle_density.value(),
    ))
}

/// Postglacial uplift after removing a load whose initial equilibrium depression
/// was `initial_depression`, relaxing with time constant `tau`. Integrated by
/// RK4 on `du/dt = (initial_depression - u) / tau`, starting at `u = 0`.
///
/// Returns `(time, uplift)` samples at each step.
///
/// Terms: PH-13-025
pub fn postglacial_uplift_curve(
    initial_depression: Length,
    tau: Time,
    duration: Time,
    steps: usize,
) -> Result<Vec<(Time, Length)>, &'static str> {
    if !non_negative(initial_depression.value())
        || !positive(tau.value())
        || !non_negative(duration.value())
    {
        return Err("invalid rebound parameters");
    }
    if steps == 0 {
        return Err("steps must be positive");
    }
    let d0 = initial_depression.value();
    let dt = duration.value() / steps as f64;
    let mut u = 0.0;
    let mut out = vec![(Time::new(0.0), Length::new(0.0))];
    for i in 1..=steps {
        let k1 = (d0 - u) / tau.value();
        let k2 = (d0 - (u + 0.5 * dt * k1)) / tau.value();
        let k3 = (d0 - (u + 0.5 * dt * k2)) / tau.value();
        let k4 = (d0 - (u + dt * k3)) / tau.value();
        u += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        out.push((Time::new(i as f64 * dt), Length::new(u)));
    }
    Ok(out)
}

/// Postglacial uplift at a single time, integrated by RK4.
///
/// Terms: PH-13-025
pub fn postglacial_uplift(
    initial_depression: Length,
    tau: Time,
    time: Time,
    steps: usize,
) -> Result<Length, &'static str> {
    let curve = postglacial_uplift_curve(initial_depression, tau, time, steps)?;
    curve.last().map(|&(_, u)| u).ok_or("empty uplift curve")
}
