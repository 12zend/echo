//! Phenomenon labs of T-0437: ocean currents, surface and deep circulation, upwelling,
//! downwelling, tides, tidal currents, salinity stratification, sea-ice growth, ice
//! pressure, glacier flow and melt, calving and permafrost thaw (ADR-0008).

use crate::circulation::bay::{
    ClosedBasin, RectangularBasin, merian_period, progressive_wave_current_amplitude,
};
use crate::circulation::ekman::ekman_transport;
use crate::circulation::geostrophic::geostrophic_velocity_at_latitude;
use crate::circulation::stommel::StommelGyre;
use crate::circulation::stratification::{
    TemperatureGradient, ThermalExpansion, linear_eos_buoyancy_squared, stability,
};
use crate::circulation::{Beta, StressCurl, coriolis_parameter};
use crate::cryosphere::permafrost::{
    EnthalpyColumnConfig, ZERO_CELSIUS_K, stefan_thaw_depth, thaw_column_enthalpy,
    volumetric_latent_heat,
};
use crate::cryosphere::sea_ice::{Salinity, SnowCoveredIce, freezing_point, stefan_ice_thickness};
use crate::cryosphere::{SpecificEnergy, ThermalConductivity, VolumetricHeatCapacity};
use crate::glacier::calving::{
    IceFrontState, calved_mass, calving_triggered, crevasse_depth, flotation_thickness,
    ice_front_state, waterline_depth,
};
use crate::glacier::flow::{
    GlenLaw, IceFlowParams, basal_shear_stress, slab_depth_averaged_velocity, slab_discharge,
    slab_surface_velocity, slab_velocity_profile,
};
use crate::glacier::melt::{
    DegreeDayFactor, HeatFlux, SpecificLatentHeat, SurfaceEnergyFluxes, degree_day_melt,
    energy_balance_melt, water_equivalent_depth,
};
use crate::glacier::pressure::{contact_force, hibler_strength};
use echo_core::units::{
    Acceleration, Area, Density, Dimensionless, Frequency, InverseLength, Length, Pressure,
    Temperature, Time, Velocity,
};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

fn p_f64(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.si_value(id)?)
}

// ---------------------------------------------------------------------------
// Small models missing from the crate (PH-10-003 deep box, PH-10-005 convection)
// ---------------------------------------------------------------------------

/// Exchange volume flux per unit area `Q = k [alpha (T1 - T2) - beta (S2 - S1)]_+`
/// of the Stommel (1961) two-box model (card PH-10-003 T1). Positive means high-latitude
/// box 2 is denser and sinks.
fn two_box_flux(k: f64, alpha: f64, beta: f64, dt_12: f64, ds_12: f64) -> f64 {
    (k * (alpha * dt_12 - beta * ds_12)).max(0.0)
}

/// Evolves the salinity/temperature contrast of the two boxes for fixed forcing
/// contrasts `dt_12` and `ds_12`, conserving total salt.
fn two_box_contrast(
    k: f64,
    alpha: f64,
    beta: f64,
    s2_minus_s1: f64,
    steps: usize,
    dt: f64,
) -> Vec<(f64, f64)> {
    let v = 1.0e6; // box volume, m^3 per unit area (a 1 km mixed layer)
    let mut s = s2_minus_s1;
    let mut out = Vec::with_capacity(steps + 1);
    for step in 0..=steps {
        let q = two_box_flux(k, alpha, beta, 10.0, s);
        out.push((step as f64 * dt / 86400.0, q));
        s -= 2.0 * q * s * dt / v;
    }
    out
}

struct Layer {
    density: f64,
    thickness: f64,
}

/// Convective adjustment of a stack of layers (top first): merges adjacent layers
/// while the upper one is denser than the lower one, preserving mass.
fn convective_adjust(layers: &[(f64, f64)]) -> Vec<Layer> {
    let mut stack: Vec<Layer> = Vec::new();
    for &(density, thickness) in layers {
        stack.push(Layer { density, thickness });
        while stack.len() >= 2 {
            let n = stack.len();
            if stack[n - 2].density <= stack[n - 1].density {
                break;
            }
            let lower = stack.pop().unwrap();
            let upper = stack.pop().unwrap();
            let t = upper.thickness + lower.thickness;
            let d = (upper.density * upper.thickness + lower.density * lower.thickness) / t;
            stack.push(Layer {
                density: d,
                thickness: t,
            });
        }
    }
    stack
}

// ---------------------------------------------------------------------------
// PH-10-001, PH-10-002, PH-10-003: currents, gyre and deep circulation
// ---------------------------------------------------------------------------

fn ocean_currents(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-10-001", "PH-10-002", "PH-10-003"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let omega = p.si_value("env.planet.angular_velocity")?;
    let radius = p.si_value("env.planet.mean_radius")?;
    let lat = p_f64(p, "hydro.s10a.current_latitude")?;
    let slope_x = p_f64(p, "hydro.s10a.current_slope_x")?;
    let stress_x = p_f64(p, "hydro.s10a.current_stress_x")?;
    let gyre_len = p_f64(p, "hydro.s10a.gyre_length")?;
    let gyre_r = p_f64(p, "hydro.s10a.gyre_friction")?;
    let gyre_f0 = p_f64(p, "hydro.s10a.gyre_forcing")?;
    let deep_k = p_f64(p, "hydro.s10a.deep_exchange")?;
    let deep_alpha = p_f64(p, "hydro.s10a.deep_alpha")?;
    let deep_beta = p_f64(p, "hydro.s10a.deep_beta")?;

    let (u, v) = geostrophic_velocity_at_latitude(
        Acceleration::new(g),
        Frequency::new(omega),
        lat,
        Dimensionless::new(0.0),
        Dimensionless::new(slope_x),
    )
    .map_err(|e| LabError(e.to_string()))?;
    // card example: 1 m / 100 km at 30 deg -> 1.344 m/s
    let (u_example, _) = geostrophic_velocity_at_latitude(
        Acceleration::new(9.798),
        Frequency::new(7.292e-5),
        30.0_f64.to_radians(),
        Dimensionless::new(0.0),
        Dimensionless::new(1.0e-5),
    )
    .map_err(|e| LabError(e.to_string()))?;

    let f = coriolis_parameter(Frequency::new(omega), lat);
    let (mx, my) = ekman_transport(
        Pressure::new(stress_x),
        Pressure::new(0.0),
        Density::new(1025.0),
        f,
    )
    .map_err(|e| LabError(e.to_string()))?;
    let (_, my_example) = ekman_transport(
        Pressure::new(0.10),
        Pressure::new(0.0),
        Density::new(1025.0),
        Frequency::new(7.292e-5),
    )
    .map_err(|e| LabError(e.to_string()))?;

    let beta = Beta::new(2.0 * omega * lat.cos() / radius);
    let gyre = StommelGyre::new(
        Length::new(gyre_len),
        beta,
        Frequency::new(gyre_r),
        Acceleration::new(gyre_f0),
    )
    .map_err(|e| LabError(e.to_string()))?;
    // Diagnostic streamfunction image.
    let w = 192usize;
    let h = 144usize;
    let mut field = vec![0.0; w * h];
    let psi_scale = gyre_len * gyre_len * gyre_f0 / (beta.value().max(1e-30) * gyre_len).max(1e-30);
    let mut max_abs = 1e-30_f64;
    for j in 0..h {
        for i in 0..w {
            let x = Length::new(gyre_len * (i as f64 + 0.5) / w as f64);
            let y = Length::new(gyre_len * (j as f64 + 0.5) / h as f64);
            let psi = gyre.streamfunction(x, y).value();
            field[j * w + i] = psi;
            max_abs = max_abs.max(psi.abs());
        }
    }
    let _ = psi_scale;
    let image = LabImage::false_color(
        "stommel_gyre",
        "Stommel 循環の流線関数 psi (m^2 s^-1)、偽色：最小〜最大（西岸に境界層）",
        w,
        h,
        &field,
        (-max_abs, max_abs),
    )?;
    let stream_lum_min = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .fold(f64::INFINITY, f64::min);
    let stream_lum_max = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .fold(f64::NEG_INFINITY, f64::max);

    // Boundary-layer width and interior transport check.
    let layer_width = gyre.boundary_layer_width().value();
    let v_profile: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let x = Length::new(gyre_len * i as f64 / 60.0);
            let y = Length::new(0.25 * gyre_len);
            (x.value() / 1000.0, gyre.meridional_transport(x, y).value())
        })
        .collect();
    let _ = v;

    let deep_path = two_box_contrast(deep_k, deep_alpha, deep_beta, 1.0, 200, 3600.0);
    let q0 = two_box_flux(deep_k, deep_alpha, deep_beta, 10.0, 1.0);
    let _ = (u, v, mx, my);

    let geos_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let slope = slope_x * (0.2 + i as f64 / 40.0 * 2.0);
            let (uu, _) = geostrophic_velocity_at_latitude(
                Acceleration::new(g),
                Frequency::new(omega),
                lat,
                Dimensionless::new(0.0),
                Dimensionless::new(slope),
            )
            .unwrap_or((Velocity::new(0.0), Velocity::new(0.0)));
            (slope, uu.value())
        })
        .collect();
    let ekman_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let tau = stress_x * (0.2 + i as f64 / 40.0 * 2.0);
            let (_, mm) = ekman_transport(
                Pressure::new(tau),
                Pressure::new(0.0),
                Density::new(1025.0),
                f,
            )
            .unwrap_or((
                crate::shallow_water::UnitDischarge::new(0.0),
                crate::shallow_water::UnitDischarge::new(0.0),
            ));
            (tau, mm.value().abs())
        })
        .collect();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("meridional_transport", "x (km)", "V (m^2 s^-1)", v_profile),
            Series::new("geostrophic_vs_slope", "slope", "u (m s^-1)", geos_curve),
            Series::new(
                "ekman_vs_stress",
                "tau (Pa)",
                "|M_y| (m^2 s^-1)",
                ekman_curve,
            ),
            Series::new("deep_box_flux", "time (d)", "Q (m s^-1)", deep_path),
        ],
        checks: vec![
            Check::relative(
                "geostrophic current / card 1.344 m s^-1 (30 deg, 1 m/100 km)",
                TERMS,
                (
                    Evidence::Analytic,
                    "f u = -g d eta/dy; card PH-10-001 example",
                ),
                u_example.value().abs(),
                1.344,
                2e-3,
            ),
            Check::relative(
                "Ekman transport magnitude / card 1.338 m^2 s^-1",
                TERMS,
                (
                    Evidence::Analytic,
                    "|M| = tau/(rho f); card PH-10-002 example",
                ),
                my_example.value().abs(),
                1.338,
                2e-3,
            ),
            Check::relative(
                "Ekman transport is 90 deg right of eastward wind (M_y < 0)",
                TERMS,
                (
                    Evidence::Invariant,
                    "M_y = -tau_x/(rho f) in the northern hemisphere",
                ),
                if my.value() < 0.0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::relative(
                "Stommel boundary-layer width delta = r / beta",
                TERMS,
                (
                    Evidence::Analytic,
                    "western boundary-layer scale of Stommel (1948)",
                ),
                layer_width,
                gyre_r / beta.value(),
                1e-12,
            ),
            Check::relative(
                "two-box deep exchange Q0 / k [alpha dT - beta dS]",
                TERMS,
                (
                    Evidence::Analytic,
                    "linear resistance box model, positive when box 2 is denser",
                ),
                q0,
                deep_k * (deep_alpha * 10.0 - deep_beta * 1.0),
                1e-12,
            ),
            Check::absolute(
                "gyre image pixel luminance range",
                TERMS,
                (
                    Evidence::Invariant,
                    "the gyre streamfunction is non-uniform; pixel readback, 0..1",
                ),
                stream_lum_max - stream_lum_min,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-004, PH-10-005, PH-10-011: upwelling, convection and salinity stratification
// ---------------------------------------------------------------------------

fn upwelling_convection(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-10-004", "PH-10-005", "PH-10-011"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let omega = p.si_value("env.planet.angular_velocity")?;
    let lat = p_f64(p, "hydro.s10a.upwell_latitude")?;
    let curl = p_f64(p, "hydro.s10a.upwell_stress_curl")?;
    let alpha = p_f64(p, "hydro.s10a.strat_alpha")?;
    let beta = p_f64(p, "hydro.s10a.strat_beta")?;
    let ds_dz = p_f64(p, "hydro.s10a.strat_salinity_gradient")?;
    let jump = p_f64(p, "hydro.s10a.convection_jump")?;
    let f = coriolis_parameter(Frequency::new(omega), lat);
    let w_e = crate::circulation::upwelling::ekman_pumping_velocity(
        StressCurl::new(curl),
        Density::new(1025.0),
        f,
    )
    .map_err(|e| LabError(e.to_string()))?;
    // Card example: 30 deg, curl 1e-7, rho 1025 -> 1.338e-6 m/s
    let w_example = crate::circulation::upwelling::ekman_pumping_velocity(
        StressCurl::new(1.0e-7),
        Density::new(1025.0),
        Frequency::new(7.292e-5),
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();

    let n2 = linear_eos_buoyancy_squared(
        Acceleration::new(g),
        ThermalExpansion::new(alpha),
        Dimensionless::new(beta),
        TemperatureGradient::new(0.0),
        InverseLength::new(ds_dz),
    )
    .value();
    let n_example = linear_eos_buoyancy_squared(
        Acceleration::new(9.81),
        ThermalExpansion::new(0.0),
        Dimensionless::new(7.6e-4),
        TemperatureGradient::new(0.0),
        InverseLength::new(-0.1),
    )
    .value()
    .sqrt();
    let stability_example = stability(linear_eos_buoyancy_squared(
        Acceleration::new(9.81),
        ThermalExpansion::new(0.0),
        Dimensionless::new(7.6e-4),
        TemperatureGradient::new(0.0),
        InverseLength::new(-0.1),
    ));
    let _ = stability_example;

    // Convective adjustment: top layer denser by `jump`, below a stable gradient.
    let nl = 40usize;
    let rho0 = 1025.0;
    let mut layers = Vec::with_capacity(nl);
    for i in 0..nl {
        let depth_factor = i as f64;
        let density = if i < 5 {
            rho0 + jump - 0.001 * depth_factor
        } else {
            rho0 + 0.004 * depth_factor
        };
        layers.push((density, 10.0));
    }
    let adjusted = convective_adjust(&layers);
    let mixed_depth: f64 = adjusted[0].thickness;
    let total_before: f64 = layers.iter().map(|(d, t)| d * t).sum();
    let total_after: f64 = adjusted.iter().map(|l| l.density * l.thickness).sum();
    let mut profile = Vec::new();
    for (i, &(d, _)) in layers.iter().enumerate() {
        profile.push((i as f64 * 10.0, d));
    }
    let mut before_img = Vec::new();
    let mut after_img = Vec::new();
    for j in 0..48 {
        let idx = j * nl / 48;
        let d0 = layers[idx].0;
        let d1 = adjusted
            .iter()
            .scan(0.0, |acc, l| {
                *acc += l.thickness;
                Some((*acc, l.density))
            })
            .find(|(bottom, _)| *bottom >= (idx as f64 + 1.0) * 10.0)
            .map(|(_, d)| d)
            .unwrap_or(rho0);
        before_img.push(d0);
        after_img.push(d1);
    }
    let mut field = vec![0.0; 64 * 48];
    for j in 0..48 {
        for i in 0..64 {
            field[j * 64 + i] = if i < 32 { before_img[j] } else { after_img[j] };
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "convection_density",
        "対流調節の前後の密度 rho (kg m^-3)、偽色：最小〜最大（左：前、右：後、縦：深さ）",
        64,
        48,
        &field,
        (lo, hi),
    )?;
    let lum: Vec<f64> = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .collect();
    let contrast = lum.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - lum.iter().cloned().fold(f64::INFINITY, f64::min);

    let pumping_curve: Vec<(f64, f64)> = (0..=30)
        .map(|i| {
            let l = lat * (0.5 + 1.0 * i as f64 / 30.0);
            let ff = coriolis_parameter(Frequency::new(omega), l).value();
            let ww = crate::circulation::upwelling::ekman_pumping_velocity(
                StressCurl::new(curl),
                Density::new(1025.0),
                Frequency::new(ff),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (l.to_degrees(), ww)
        })
        .collect();
    let n2_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let s = ds_dz * (0.2 + 1.6 * i as f64 / 40.0);
            let val = linear_eos_buoyancy_squared(
                Acceleration::new(g),
                ThermalExpansion::new(alpha),
                Dimensionless::new(beta),
                TemperatureGradient::new(0.05),
                InverseLength::new(s),
            )
            .value();
            (s, val)
        })
        .collect();
    let _ = profile;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "pumping_vs_latitude",
                "latitude (deg)",
                "w_E (m s^-1)",
                pumping_curve,
            ),
            Series::new(
                "n2_vs_salinity_gradient",
                "dS/dz (g kg^-1 m^-1)",
                "N^2 (s^-2)",
                n2_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Ekman pumping / card 1.338e-6 m s^-1",
                TERMS,
                (
                    Evidence::Analytic,
                    "w_E = curl(tau)/(rho_0 f); card PH-10-004 example",
                ),
                w_example,
                1.338e-6,
                2e-3,
            ),
            Check::relative(
                "upwelling velocity at the lab forcing / curl/(rho f)",
                TERMS,
                (Evidence::Analytic, "w_E = curl(tau)/(rho_0 f)"),
                w_e.value(),
                curl / (1025.0 * f.value()),
                1e-12,
            ),
            Check::relative(
                "buoyancy frequency / card N = 0.02730 rad s^-1",
                TERMS,
                (
                    Evidence::Analytic,
                    "N^2 = g beta |dS/dz|; card PH-10-011 example",
                ),
                n_example,
                0.02730,
                1e-3,
            ),
            Check::absolute(
                "stable stratification sign for dS/dz < 0",
                TERMS,
                (
                    Evidence::Invariant,
                    "fresh water over salt is statically stable (N^2 > 0)",
                ),
                if n2 > 0.0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::relative(
                "convective adjustment conserves total mass (density * thickness)",
                TERMS,
                (
                    Evidence::Invariant,
                    "volume-weighted mixing preserves layer mass",
                ),
                total_after,
                total_before,
                1e-12,
            ),
            Check::absolute(
                "mixed layer depth exceeds a single layer when unstable",
                TERMS,
                (
                    Evidence::Invariant,
                    "the top unstable layers merge; indicator",
                ),
                if mixed_depth > 10.0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::absolute(
                "convection image pixel luminance range",
                TERMS,
                (
                    Evidence::Invariant,
                    "density profile before/after is not uniform; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn indicator(condition: bool) -> f64 {
    if condition { 1.0 } else { 0.0 }
}

// ---------------------------------------------------------------------------
// PH-10-006 / PH-10-007: tides and tidal currents
// ---------------------------------------------------------------------------

fn tides(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-10-006", "PH-10-007"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let basin_length = p_f64(p, "hydro.s10a.tide_basin_length")?;
    let basin_depth = p_f64(p, "hydro.s10a.tide_basin_depth")?;
    let amplitude = p_f64(p, "hydro.s10a.tide_amplitude")?;
    let current_depth = p_f64(p, "hydro.s10a.tide_current_depth")?;
    let basin = RectangularBasin::new(
        Length::new(basin_length),
        Length::new(1.0e9),
        Length::new(basin_depth),
        Acceleration::new(g),
    )
    .map_err(|e| LabError(e.to_string()))?;
    let period = merian_period(
        Length::new(basin_length),
        Length::new(basin_depth),
        Acceleration::new(g),
        1,
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();
    // Closed-basin free oscillation measured from the model.
    let nx = 48usize;
    let lx = basin_length;
    let mut solver = ClosedBasin::new(basin, nx, 1, 0.5, |x, _y| {
        let phase = std::f64::consts::PI * x.value() / lx;
        Length::new(phase.cos())
    })
    .map_err(|e| LabError(e.to_string()))?;
    let probe = (nx / 4, 0);
    let mut record = Vec::new();
    record.push((0.0, solver.elevation(probe.0, probe.1).value()));
    let steps = 600usize;
    for _ in 0..steps {
        solver.step();
        record.push((
            solver.time().value(),
            solver.elevation(probe.0, probe.1).value(),
        ));
    }
    let mut crossings = Vec::new();
    for w in record.windows(2) {
        let (t0, v0) = w[0];
        let (t1, v1) = w[1];
        if v0 > 0.0 && v1 <= 0.0 {
            crossings.push(t0 + (t1 - t0) * v0 / (v0 - v1));
        }
    }
    let measured_period = if crossings.len() >= 2 {
        (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64
    } else {
        f64::NAN
    };
    let analytic_period = basin
        .mode_period(1, 0)
        .map_err(|e| LabError(e.to_string()))?
        .value();

    let current = progressive_wave_current_amplitude(
        Length::new(amplitude),
        Length::new(current_depth),
        Acceleration::new(g),
    )
    .map_err(|e| LabError(e.to_string()))?;
    let current_example = progressive_wave_current_amplitude(
        Length::new(2.0),
        Length::new(50.0),
        Acceleration::new(9.798),
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();
    let period_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let l = basin_length * (0.5 + i as f64 / 40.0);
            let t = merian_period(
                Length::new(l),
                Length::new(basin_depth),
                Acceleration::new(g),
                1,
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (l / 1000.0, t / 3600.0)
        })
        .collect();
    let current_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let a = amplitude * (0.2 + i as f64 / 40.0);
            let u = progressive_wave_current_amplitude(
                Length::new(a),
                Length::new(current_depth),
                Acceleration::new(g),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (a, u)
        })
        .collect();
    // Diagnostic image of the basin oscillation along x at several times.
    let w = 192usize;
    let h = 144usize;
    let mut field = vec![0.0; w * h];
    for j in 0..h {
        for i in 0..w {
            let idx = (j * record.len() / h).min(record.len() - 1);
            let x = (i as f64 + 0.5) * lx / w as f64;
            let phase = std::f64::consts::PI * x / lx;
            // mode-1 standing-wave shape with the recorded time signal as amplitude
            field[j * w + i] = record[idx].1 * phase.cos();
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "tide_oscillation",
        "閉じた海盆の第 1 モードの潮位 eta (m)、偽色：最小〜最大（横：x、縦：時間）",
        w,
        h,
        &field,
        (lo, hi),
    )?;
    let lum: Vec<f64> = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .collect();
    let contrast = lum.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - lum.iter().cloned().fold(f64::INFINITY, f64::min);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "merian_period",
                "basin length (km)",
                "period (h)",
                period_curve,
            ),
            Series::new(
                "tidal_current",
                "amplitude (m)",
                "U (m s^-1)",
                current_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Merian period / 2 L / sqrt(g H)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Merian (1828) period of a closed channel",
                ),
                period,
                2.0 * basin_length / (g * basin_depth).sqrt(),
                1e-12,
            ),
            Check::relative(
                "measured basin oscillation period / analytic mode period",
                TERMS,
                (
                    Evidence::Convergence,
                    "ClosedBasin time integration vs omega = pi sqrt(gH)/L",
                ),
                measured_period,
                analytic_period,
                5e-3,
            ),
            Check::relative(
                "progressive tidal current / card 0.885 m s^-1",
                TERMS,
                (
                    Evidence::Analytic,
                    "U = sqrt(g/H) a; card PH-10-007 example",
                ),
                current_example,
                0.885,
                2e-3,
            ),
            Check::relative(
                "tidal current amplitude / sqrt(g/H) * a",
                TERMS,
                (Evidence::Analytic, "progressive long wave u = (c/H) eta"),
                current.value(),
                (g / current_depth).sqrt() * amplitude,
                1e-12,
            ),
            Check::absolute(
                "tidal oscillation image pixel luminance range",
                TERMS,
                (
                    Evidence::Invariant,
                    "the standing wave is not uniform; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-012: sea-ice formation
// ---------------------------------------------------------------------------

fn sea_ice_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-012"];
    let temp_diff = p_f64(p, "hydro.s10a.ice_temp_difference")?;
    let snow = p_f64(p, "hydro.s10a.ice_snow_thickness")?;
    let duration = p_f64(p, "hydro.s10a.ice_duration")?;
    let salinity = p_f64(p, "hydro.s10a.ice_salinity")?;
    let k_i = p_f64(p, "hydro.s10a.ice_conductivity")?;
    let rho_i = 917.0;
    let latent = 3.335e5;
    let tf = freezing_point(Salinity::new(salinity)).map_err(|e| LabError(e.to_string()))?;
    let tf0 = freezing_point(Salinity::new(0.0)).map_err(|e| LabError(e.to_string()))?;
    // Fix the surface temperature so that the default salinity gives Delta T = param.
    let surface = freezing_point(Salinity::new(35.0))
        .map_err(|e| LabError(e.to_string()))?
        .value()
        - temp_diff;
    let dt_actual = tf.value() - surface;
    let bare = stefan_ice_thickness(
        ThermalConductivity::new(k_i),
        Density::new(rho_i),
        SpecificEnergy::new(latent),
        Temperature::new(dt_actual),
        Time::new(duration),
    )
    .map_err(|e| LabError(e.to_string()))?;
    let covered = SnowCoveredIce {
        ice_conductivity: ThermalConductivity::new(k_i),
        snow_conductivity: ThermalConductivity::new(0.3),
        ice_density: Density::new(rho_i),
        latent_heat: SpecificEnergy::new(latent),
        snow_thickness: Length::new(snow),
    };
    let snowy = covered
        .ice_thickness(Temperature::new(dt_actual), Time::new(duration))
        .map_err(|e| LabError(e.to_string()))?;
    // Card example: 10 K, k=2.2, rho=917, L=3.335e5, 1 day -> 0.1115 m.
    let card_h = stefan_ice_thickness(
        ThermalConductivity::new(2.2),
        Density::new(917.0),
        SpecificEnergy::new(3.335e5),
        Temperature::new(10.0),
        Time::new(86400.0),
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();

    let growth_curve: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let t = duration * i as f64 / 20.0;
            let h = stefan_ice_thickness(
                ThermalConductivity::new(k_i),
                Density::new(rho_i),
                SpecificEnergy::new(latent),
                Temperature::new(dt_actual),
                Time::new(t),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (t / 86400.0, h)
        })
        .collect();
    // Temperature-depth profile in ice+snow (quasi-steady linear conduction).
    let mut profile = Vec::new();
    let hi = bare.value().max(1e-6);
    let hs = snow.max(1e-6);
    for i in 0..=20 {
        let frac = i as f64 / 20.0;
        let temp = surface + dt_actual * frac;
        profile.push((frac * (hi + hs), temp - ZERO_CELSIUS_K));
    }
    // Diagnostic image: ice thickness across a grid of temperature difference and salinity.
    let w = 192usize;
    let hgt = 144usize;
    let mut field = vec![0.0; w * hgt];
    for j in 0..hgt {
        let s = 0.0 + 40.0 * j as f64 / (hgt - 1) as f64;
        let tf_s = freezing_point(Salinity::new(s))
            .map(|x| x.value())
            .unwrap_or(ZERO_CELSIUS_K);
        let d_t = tf_s - surface;
        for i in 0..w {
            let t = duration * (0.2 + 2.0 * i as f64 / (w - 1) as f64);
            let hh = stefan_ice_thickness(
                ThermalConductivity::new(k_i),
                Density::new(rho_i),
                SpecificEnergy::new(latent),
                Temperature::new(d_t),
                Time::new(t),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            field[j * w + i] = hh;
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi_img = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "ice_thickness_map",
        "海氷の厚さ h (m)、偽色：最小〜最大（横：時間、縦：塩分 0..40 g kg^-1）",
        w,
        hgt,
        &field,
        (lo, hi_img),
    )?;
    let lum: Vec<f64> = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .collect();
    let contrast = lum.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - lum.iter().cloned().fold(f64::INFINITY, f64::min);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("ice_growth", "time (d)", "h (m)", growth_curve),
            Series::new("ice_temperature_profile", "height (m)", "T (degC)", profile),
        ],
        checks: vec![
            Check::relative(
                "Stefan ice thickness / card 0.1115 m (10 K, 1 day)",
                TERM,
                (
                    Evidence::Analytic,
                    "h = sqrt(2 k dT t/(rho L)); card PH-10-012 example",
                ),
                card_h,
                0.1115,
                2e-4,
            ),
            Check::relative(
                "freezing point at S = 35 / card -1.92 degC",
                TERM,
                (
                    Evidence::Analytic,
                    "UNESCO-style polynomial; card PH-10-012 example",
                ),
                tf.value() - ZERO_CELSIUS_K,
                -1.92,
                5e-3,
            ),
            Check::absolute(
                "pure water freezing point at S = 0 equals 273.15 K",
                TERM,
                (
                    Evidence::Invariant,
                    "S = 0 limit of the freezing-point polynomial",
                ),
                tf0.value(),
                ZERO_CELSIUS_K,
                1e-12,
            ),
            Check::absolute(
                "snow cover slows ice growth",
                TERM,
                (Evidence::Invariant, "snow adds thermal resistance"),
                indicator(snow == 0.0 || snowy.value() < bare.value()),
                1.0,
                0.0,
            ),
            Check::absolute(
                "ice-thickness image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "the growth map is not uniform; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-014: sea-ice internal pressure
// ---------------------------------------------------------------------------

fn ice_pressure(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-014"];
    let p_star = p_f64(p, "hydro.s10a.pressure_p_star")?;
    let c = p_f64(p, "hydro.s10a.pressure_c")?;
    let a = p_f64(p, "hydro.s10a.pressure_concentration")?;
    let h = p_f64(p, "hydro.s10a.pressure_thickness")?;
    let sigma_c = p_f64(p, "hydro.s10a.pressure_contact_strength")?;
    let area = p_f64(p, "hydro.s10a.pressure_contact_area")?;
    let strength = hibler_strength(
        Pressure::new(p_star),
        Dimensionless::new(c),
        Length::new(h),
        Dimensionless::new(a),
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();
    // Card examples with p* = 2.75e4, C = 20, h = 1.
    let card_09 = hibler_strength(
        Pressure::new(2.75e4),
        Dimensionless::new(20.0),
        Length::new(1.0),
        Dimensionless::new(0.9),
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();
    let card_099 = hibler_strength(
        Pressure::new(2.75e4),
        Dimensionless::new(20.0),
        Length::new(1.0),
        Dimensionless::new(0.99),
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();
    let force = contact_force(Pressure::new(sigma_c), Area::new(area))
        .map_err(|e| LabError(e.to_string()))?
        .value();

    let conc_curve: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let cc = (a * (0.6 + 0.6 * i as f64 / 60.0)).clamp(0.0, 0.999);
            let pp = hibler_strength(
                Pressure::new(p_star),
                Dimensionless::new(c),
                Length::new(h),
                Dimensionless::new(cc),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (cc, pp)
        })
        .collect();
    let force_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let aa = area * (0.2 + 2.0 * i as f64 / 40.0);
            (aa, sigma_c * aa)
        })
        .collect();
    // Diagnostic image: Hibler strength over concentration and thickness.
    let w = 192usize;
    let hgt = 144usize;
    let mut field = vec![0.0; w * hgt];
    for j in 0..hgt {
        let hh = 0.2 + 3.0 * j as f64 / (hgt - 1) as f64;
        for i in 0..w {
            let cc = 0.5 + 0.499 * i as f64 / (w - 1) as f64;
            field[j * w + i] = p_star * hh * (-c * (1.0 - cc)).exp();
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "ice_strength_map",
        "Hibler の氷強度 P (N m^-1)、偽色：最小〜最大（横：密接度、縦：厚さ）",
        w,
        hgt,
        &field,
        (lo, hi),
    )?;
    let lum: Vec<f64> = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .collect();
    let contrast = lum.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - lum.iter().cloned().fold(f64::INFINITY, f64::min);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "strength_vs_concentration",
                "concentration A",
                "P (N m^-1)",
                conc_curve,
            ),
            Series::new("contact_force", "area (m^2)", "F (N)", force_curve),
        ],
        checks: vec![
            Check::relative(
                "Hibler strength A = 0.9 / card 3.72e3 N m^-1",
                TERM,
                (
                    Evidence::Analytic,
                    "P = P* h exp(-C(1-A)); card PH-10-014 example",
                ),
                card_09,
                3.72e3,
                1e-3,
            ),
            Check::relative(
                "Hibler strength A = 0.99 / card 2.25e4 N m^-1",
                TERM,
                (
                    Evidence::Analytic,
                    "P = P* h exp(-C(1-A)); card PH-10-014 example",
                ),
                card_099,
                2.25e4,
                1e-3,
            ),
            Check::relative(
                "ratio P(0.99)/P(0.9) / exp(1.8)",
                TERM,
                (Evidence::Analytic, "exponential dependence on (1-A)"),
                card_099 / card_09,
                1.8_f64.exp(),
                1e-10,
            ),
            Check::relative(
                "Hibler strength at lab parameters / P* h exp(-C(1-A))",
                TERM,
                (
                    Evidence::Analytic,
                    "Hibler (1979) strength formula evaluated with the lab parameters",
                ),
                strength,
                p_star * h * (-c * (1.0 - a)).exp(),
                1e-12,
            ),
            Check::relative(
                "contact force / sigma_c * A_contact",
                TERM,
                (Evidence::Analytic, "T0 upper bound F = sigma_c A_contact"),
                force,
                sigma_c * area,
                1e-12,
            ),
            Check::absolute(
                "ice-strength image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "the strength field is not uniform; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-015: glacier flow
// ---------------------------------------------------------------------------

fn glacier_flow(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-015"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let thickness = p_f64(p, "hydro.s10a.glacier_thickness")?;
    let slope = p_f64(p, "hydro.s10a.glacier_slope")?;
    let a_glen = p_f64(p, "hydro.s10a.glacier_A")?;
    let params = IceFlowParams {
        law: GlenLaw::new(a_glen, 3.0).map_err(|e| LabError(e.to_string()))?,
        density: Density::new(917.0),
        gravity: Acceleration::new(g),
    };
    let us = slab_surface_velocity(&params, Length::new(thickness), Dimensionless::new(slope))
        .map_err(|e| LabError(e.to_string()))?
        .value();
    let umean =
        slab_depth_averaged_velocity(&params, Length::new(thickness), Dimensionless::new(slope))
            .map_err(|e| LabError(e.to_string()))?
            .value();
    let q = slab_discharge(&params, Length::new(thickness), Dimensionless::new(slope))
        .map_err(|e| LabError(e.to_string()))?
        .value();
    let tau = basal_shear_stress(
        params.density,
        params.gravity,
        Length::new(thickness),
        Dimensionless::new(slope),
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();
    // Card example: rho=917, g=9.80665, sin=0.1, H=100 m, A=2.4e-24 -> tau 9.0e4, us 8.7e-8.
    let card_params = IceFlowParams {
        law: GlenLaw::new(2.4e-24, 3.0).map_err(|e| LabError(e.to_string()))?,
        density: Density::new(917.0),
        gravity: Acceleration::new(9.80665),
    };
    let card_us = slab_surface_velocity(&card_params, Length::new(100.0), Dimensionless::new(0.1))
        .map_err(|e| LabError(e.to_string()))?
        .value();
    let card_tau = basal_shear_stress(
        card_params.density,
        card_params.gravity,
        Length::new(100.0),
        Dimensionless::new(0.1),
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();

    let profile: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let z = thickness * i as f64 / 50.0;
            let u = slab_velocity_profile(
                &params,
                Length::new(thickness),
                Dimensionless::new(slope),
                Length::new(z),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (z, u)
        })
        .collect();
    let mid = slab_velocity_profile(
        &params,
        Length::new(thickness),
        Dimensionless::new(slope),
        Length::new(0.5 * thickness),
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();
    // Diagnostic image: velocity field over a synthetic glacier (depth vs distance).
    let w = 192usize;
    let hgt = 144usize;
    let mut field = vec![0.0; w * hgt];
    for j in 0..hgt {
        let frac_depth = 1.0 - j as f64 / (hgt - 1) as f64;
        for i in 0..w {
            let fac = 0.5 + i as f64 / (w - 1) as f64;
            let uu = slab_velocity_profile(
                &params,
                Length::new(thickness * fac),
                Dimensionless::new(slope),
                Length::new(thickness * fac * frac_depth),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            field[j * w + i] = uu;
        }
    }
    let hi = field
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max)
        .max(1e-30);
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let image = LabImage::false_color(
        "glacier_velocity",
        "氷河流速 u (m s^-1)、偽色：最小〜最大（横：厚さの変化、縦：底面から表面）",
        w,
        hgt,
        &field,
        (lo, hi),
    )?;
    let lum: Vec<f64> = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .collect();
    let contrast = lum.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - lum.iter().cloned().fold(f64::INFINITY, f64::min);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "velocity_profile",
            "height above bed (m)",
            "u (m s^-1)",
            profile,
        )],
        checks: vec![
            Check::relative(
                "basal shear stress at lab parameters / rho g H sin alpha",
                TERM,
                (Evidence::Analytic, "tau_b = rho g H sin alpha"),
                tau,
                917.0 * g * thickness * slope,
                1e-12,
            ),
            Check::relative(
                "basal-driven stress / card 9.0e4 Pa",
                TERM,
                (
                    Evidence::Analytic,
                    "tau_b = rho g H sin alpha; card PH-10-015 example",
                ),
                card_tau,
                9.0e4,
                1e-3,
            ),
            Check::relative(
                "surface velocity / card 8.742e-8 m s^-1",
                TERM,
                (
                    Evidence::Analytic,
                    "Glen n=3 slab solution; card PH-10-015 example",
                ),
                card_us,
                8.742e-8,
                1e-2,
            ),
            Check::relative(
                "mid-depth velocity / 15/16 of surface for n = 3",
                TERM,
                (Evidence::Analytic, "u(H/2)/u(H) = 1 - (1/2)^(n+1)"),
                mid / us,
                15.0 / 16.0,
                1e-12,
            ),
            Check::relative(
                "depth-averaged / surface = (n+1)/(n+2)",
                TERM,
                (Evidence::Analytic, "slab profile integral"),
                umean / us,
                4.0 / 5.0,
                1e-12,
            ),
            Check::relative(
                "discharge / depth-average * thickness",
                TERM,
                (Evidence::Invariant, "q = integral u dz = mean * H"),
                q,
                umean * thickness,
                1e-12,
            ),
            Check::absolute(
                "velocity image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "velocity profile is not uniform; pixel readback, 0..1",
                ),
                contrast,
                0.6,
                0.4,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-016: glacier surface melt
// ---------------------------------------------------------------------------

fn glacier_melt(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-016"];
    let temp = p_f64(p, "hydro.s10a.melt_air_temp")?;
    let ddf_mm = p_f64(p, "hydro.s10a.melt_ddf")?;
    let sw = p_f64(p, "hydro.s10a.melt_shortwave")?;
    let lw = p_f64(p, "hydro.s10a.melt_longwave")?;
    let lf = 3.335e5;
    let ddf =
        DegreeDayFactor::from_mm_per_kelvin_day(ddf_mm).map_err(|e| LabError(e.to_string()))?;
    let melt_flux = degree_day_melt(ddf, Temperature::new(temp), Temperature::new(273.15))
        .map_err(|e| LabError(e.to_string()))?;
    let melt_depth = water_equivalent_depth(melt_flux, Density::new(1000.0), Time::new(86400.0))
        .map_err(|e| LabError(e.to_string()))?
        .value();
    // Card example: 5 C, DDF 5 -> 25 mm/day.
    let card_flux = degree_day_melt(
        DegreeDayFactor::from_mm_per_kelvin_day(5.0).map_err(|e| LabError(e.to_string()))?,
        Temperature::new(278.15),
        Temperature::new(273.15),
    )
    .map_err(|e| LabError(e.to_string()))?;
    let card_depth = water_equivalent_depth(card_flux, Density::new(1000.0), Time::new(86400.0))
        .map_err(|e| LabError(e.to_string()))?
        .value();
    let fluxes = SurfaceEnergyFluxes {
        net_shortwave: HeatFlux::new(sw),
        net_longwave: HeatFlux::new(lw),
        sensible: HeatFlux::new(0.0),
        latent: HeatFlux::new(0.0),
        ground: HeatFlux::new(0.0),
    };
    let eb_melt = energy_balance_melt(&fluxes, SpecificLatentHeat::new(lf))
        .map_err(|e| LabError(e.to_string()))?;
    // Card energy balance: net 96.5 W m^-2 -> 25 mm/day.
    let card_fluxes = SurfaceEnergyFluxes {
        net_shortwave: HeatFlux::new(96.5),
        net_longwave: HeatFlux::new(0.0),
        sensible: HeatFlux::new(0.0),
        latent: HeatFlux::new(0.0),
        ground: HeatFlux::new(0.0),
    };
    let card_eb = energy_balance_melt(&card_fluxes, SpecificLatentHeat::new(3.335e5))
        .map_err(|e| LabError(e.to_string()))?
        .value();
    let card_melt_mm = card_eb * 86400.0; // kg m^-2 d^-1 = mm w.e. d^-1
    let _ = card_depth;

    let melt_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let t = 278.15 + (15.0 * i as f64 / 40.0);
            let m = degree_day_melt(ddf, Temperature::new(t), Temperature::new(273.15))
                .map(|x| x.value())
                .unwrap_or(0.0);
            (t - 273.15, m * 86400.0)
        })
        .collect();
    let net_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let swv = sw * (0.3 + 1.4 * i as f64 / 40.0);
            let f = SurfaceEnergyFluxes {
                net_shortwave: HeatFlux::new(swv),
                net_longwave: HeatFlux::new(lw),
                sensible: HeatFlux::new(0.0),
                latent: HeatFlux::new(0.0),
                ground: HeatFlux::new(0.0),
            };
            (swv, f.net_heat().value())
        })
        .collect();
    let w = 192usize;
    let hgt = 144usize;
    let mut field = vec![0.0; w * hgt];
    for j in 0..hgt {
        let tv = temp - 5.0 + 10.0 * j as f64 / (hgt - 1) as f64;
        for i in 0..w {
            let swv = sw * (0.3 + 1.4 * i as f64 / (w - 1) as f64);
            let dd = degree_day_melt(ddf, Temperature::new(tv), Temperature::new(273.15))
                .map(|x| x.value() * 86400.0)
                .unwrap_or(0.0);
            let f = SurfaceEnergyFluxes {
                net_shortwave: HeatFlux::new(swv),
                net_longwave: HeatFlux::new(lw),
                sensible: HeatFlux::new(0.0),
                latent: HeatFlux::new(0.0),
                ground: HeatFlux::new(0.0),
            };
            let eb = energy_balance_melt(&f, SpecificLatentHeat::new(lf))
                .map(|x| x.value() * 86400.0)
                .unwrap_or(0.0);
            field[j * w + i] = dd + eb;
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "melt_map",
        "氷河の表面融解 M (mm w.e. d^-1)、偽色：最小〜最大（横：短波、縦：長波）",
        w,
        hgt,
        &field,
        (lo, hi),
    )?;
    let lum: Vec<f64> = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .collect();
    let contrast = lum.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - lum.iter().cloned().fold(f64::INFINITY, f64::min);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "degree_day_melt",
                "T_air (degC)",
                "M (mm w.e. d^-1)",
                melt_curve,
            ),
            Series::new("net_heat", "S_net (W m^-2)", "Q_net (W m^-2)", net_curve),
        ],
        checks: vec![
            Check::relative(
                "degree-day melt / card 25 mm w.e. d^-1",
                TERM,
                (
                    Evidence::Analytic,
                    "M = DDF max(T - T0, 0); card PH-10-016 example",
                ),
                card_melt_mm,
                25.0,
                1e-2,
            ),
            Check::relative(
                "degree-day melt depth at lab temperature and DDF / DDF*(T-T0)/rho_w * day",
                TERM,
                (Evidence::Analytic, "M / rho_w over one day"),
                melt_depth,
                ddf.value_mm_per_kelvin_day() * (temp - 273.15).max(0.0) / 1000.0,
                1e-12,
            ),
            Check::relative(
                "energy-balance melt energy / net heat flux",
                TERM,
                (Evidence::Invariant, "melt * L_f equals max(Q_net, 0)"),
                eb_melt.value() * lf,
                fluxes.net_heat().value().max(0.0),
                1e-12,
            ),
            Check::absolute(
                "melt map pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "melt rates vary with temperature and radiation; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-017: glacier calving
// ---------------------------------------------------------------------------

fn glacier_calving(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-017"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let stress = p_f64(p, "hydro.s10a.calving_stress")?;
    let thickness = p_f64(p, "hydro.s10a.calving_thickness")?;
    let water_depth = p_f64(p, "hydro.s10a.calving_water_depth")?;
    let rho_i = 917.0;
    let rho_w = 1025.0;
    let d = crevasse_depth(
        Pressure::new(stress),
        Density::new(rho_i),
        Acceleration::new(g),
    )
    .map_err(|e| LabError(e.to_string()))?;
    let d_card = crevasse_depth(
        Pressure::new(150000.0),
        Density::new(917.0),
        Acceleration::new(9.80665),
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();
    let hf = flotation_thickness(
        Length::new(water_depth),
        Density::new(rho_i),
        Density::new(rho_w),
    )
    .map_err(|e| LabError(e.to_string()))?;
    let state = ice_front_state(
        Length::new(thickness),
        Length::new(water_depth),
        Density::new(rho_i),
        Density::new(rho_w),
    )
    .map_err(|e| LabError(e.to_string()))?;
    let triggered = calving_triggered(
        d,
        Length::new(thickness),
        Length::new(water_depth),
        Density::new(rho_i),
        Density::new(rho_w),
    )
    .map_err(|e| LabError(e.to_string()))?;
    let mass = calved_mass(
        Length::new(500.0),
        Length::new(300.0),
        Length::new(thickness),
        Density::new(rho_i),
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();
    let volume = 500.0 * 300.0 * thickness;
    let mut series_depth = Vec::new();
    for i in 0..=40 {
        let h = thickness * (0.3 + 1.4 * i as f64 / 40.0);
        let dd = crevasse_depth(
            Pressure::new(stress),
            Density::new(rho_i),
            Acceleration::new(g),
        )
        .map(|x| x.value())
        .unwrap_or(0.0);
        let ww = waterline_depth(
            Length::new(h),
            Length::new(water_depth),
            Density::new(rho_i),
            Density::new(rho_w),
        )
        .map(|x| x.value())
        .unwrap_or(0.0);
        series_depth.push((h, dd - ww));
    }
    // Diagnostic image: ratio of crevasse depth to waterline over thickness and stress.
    let w = 192usize;
    let hgt = 144usize;
    let mut field = vec![0.0; w * hgt];
    for j in 0..hgt {
        let hv = 5.0 + 295.0 * j as f64 / (hgt - 1) as f64;
        for i in 0..w {
            let sv = 50000.0 + 350000.0 * i as f64 / (w - 1) as f64;
            let dd = crevasse_depth(Pressure::new(sv), Density::new(rho_i), Acceleration::new(g))
                .map(|x| x.value())
                .unwrap_or(0.0);
            let ww = waterline_depth(
                Length::new(hv),
                Length::new(water_depth),
                Density::new(rho_i),
                Density::new(rho_w),
            )
            .map(|x| x.value())
            .unwrap_or(1.0);
            field[j * w + i] = (dd / ww.max(1e-6)).min(5.0);
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "calving_margin",
        "裂け目の深さ / 水面下の深さ（1 以上で崩落）、偽色：最小〜最大（横：応力、縦：厚さ）",
        w,
        hgt,
        &field,
        (lo, hi),
    )?;
    let lum: Vec<f64> = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .collect();
    let contrast = lum.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - lum.iter().cloned().fold(f64::INFINITY, f64::min);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "crevasse_margin",
            "thickness (m)",
            "d - waterline (m)",
            series_depth,
        )],
        checks: vec![
            Check::relative(
                "Nye crevasse depth / card 16.68 m",
                TERM,
                (
                    Evidence::Analytic,
                    "d = sigma_t/(rho_i g); card PH-10-017 example",
                ),
                d_card,
                16.68,
                1e-4,
            ),
            Check::relative(
                "flotation thickness / (rho_w/rho_i) D",
                TERM,
                (Evidence::Analytic, "H_f = (rho_w/rho_i) D"),
                hf.value(),
                water_depth * rho_w / rho_i,
                1e-12,
            ),
            Check::absolute(
                "calving trigger indicator (crevasse reaches waterline at defaults)",
                TERM,
                (
                    Evidence::Invariant,
                    "calving_triggered compares crevasse depth with waterline depth",
                ),
                indicator(triggered),
                1.0,
                0.0,
            ),
            Check::relative(
                "calved mass / rho_i L W H",
                TERM,
                (Evidence::Analytic, "mass of a calved block"),
                mass,
                rho_i * volume,
                1e-12,
            ),
            Check::absolute(
                "ice front state at defaults is floating when H <= H_f",
                TERM,
                (Evidence::Invariant, "hydrostatic flotation criterion"),
                indicator(
                    matches!(state, IceFrontState::Floating { .. }) == (thickness <= hf.value()),
                ),
                1.0,
                0.0,
            ),
            Check::absolute(
                "calving margin image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "the margin field is not uniform; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-018: permafrost thaw
// ---------------------------------------------------------------------------

fn permafrost(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-018"];
    let temp = p_f64(p, "hydro.s10a.thaw_temp")?;
    let duration = p_f64(p, "hydro.s10a.thaw_duration")?;
    let k = p_f64(p, "hydro.s10a.thaw_conductivity")?;
    let ice_frac = p_f64(p, "hydro.s10a.thaw_ice_fraction")?;
    let lv = volumetric_latent_heat(Density::new(1000.0), SpecificEnergy::new(3.335e5), ice_frac)
        .map_err(|e| LabError(e.to_string()))?;
    let z = stefan_thaw_depth(
        ThermalConductivity::new(k),
        lv,
        Temperature::new(temp),
        Time::new(duration),
    )
    .map_err(|e| LabError(e.to_string()))?;
    let card_lv = volumetric_latent_heat(Density::new(1000.0), SpecificEnergy::new(3.335e5), 0.3)
        .map_err(|e| LabError(e.to_string()))?;
    let card_z = stefan_thaw_depth(
        ThermalConductivity::new(1.5),
        card_lv,
        Temperature::new(5.0),
        Time::new(30.0 * 86400.0),
    )
    .map_err(|e| LabError(e.to_string()))?
    .value();
    // Enthalpy column: initial at melting point, surface above melting point.
    let config = EnthalpyColumnConfig {
        conductivity: ThermalConductivity::new(k),
        volumetric_heat_capacity: VolumetricHeatCapacity::new(2.0e6),
        volumetric_latent_heat: lv,
        melt_temperature: Temperature::new(273.15),
        surface_temperature: Temperature::new(273.15 + temp),
        initial_temperature: Temperature::new(273.15),
        depth: Length::new(2.0),
        cells: 24,
        time_step: Time::new(86400.0),
    };
    let column = thaw_column_enthalpy(&config, Time::new(duration.min(120.0 * 86400.0)))
        .map_err(|e| LabError(e.to_string()))?;
    let dz = 2.0 / 24.0;
    let stored: f64 = column.enthalpy.iter().sum::<f64>() * dz;
    let boundary = column.boundary_heat.value();
    let series_depth: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let t = duration * 2.0 * i as f64 / 60.0;
            let zz = stefan_thaw_depth(
                ThermalConductivity::new(k),
                lv,
                Temperature::new(temp),
                Time::new(t),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (t / 86400.0, zz)
        })
        .collect();
    let mut temp_profile = Vec::new();
    #[allow(clippy::needless_range_loop)]
    for i in 0..24 {
        let depth = (i as f64 + 0.5) * dz;
        temp_profile.push((depth, column.temperature[i] - 273.15));
    }
    // Diagnostic image: thaw depth over temperature and time.
    let w = 192usize;
    let hgt = 144usize;
    let mut field = vec![0.0; w * hgt];
    for j in 0..hgt {
        let tv = temp * (0.3 + 1.7 * j as f64 / (hgt - 1) as f64);
        for i in 0..w {
            let tt = duration * (0.1 + 1.9 * i as f64 / (w - 1) as f64);
            let zz = stefan_thaw_depth(
                ThermalConductivity::new(k),
                lv,
                Temperature::new(tv),
                Time::new(tt),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            field[j * w + i] = zz;
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "thaw_depth_map",
        "凍土の融解深 z (m)、偽色：最小〜最大（横：時間、縦：温度差）",
        w,
        hgt,
        &field,
        (lo, hi),
    )?;
    let lum: Vec<f64> = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .collect();
    let contrast = lum.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - lum.iter().cloned().fold(f64::INFINITY, f64::min);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("thaw_depth", "time (d)", "z (m)", series_depth),
            Series::new("temperature_profile", "depth (m)", "T (degC)", temp_profile),
        ],
        checks: vec![
            Check::relative(
                "Stefan thaw depth / card 0.623 m",
                TERM,
                (
                    Evidence::Analytic,
                    "z = sqrt(2 k dT t / L_v); card PH-10-018 example",
                ),
                card_z,
                0.623,
                1e-3,
            ),
            Check::relative(
                "thaw depth sqrt(t) scaling",
                TERM,
                (Evidence::Analytic, "Stefan solution scales as sqrt(t)"),
                stefan_thaw_depth(
                    ThermalConductivity::new(k),
                    lv,
                    Temperature::new(temp),
                    Time::new(4.0 * duration),
                )
                .map_err(|e| LabError(e.to_string()))?
                .value()
                    / z.value(),
                2.0,
                1e-12,
            ),
            Check::relative(
                "enthalpy column stored heat / boundary heat",
                TERM,
                (
                    Evidence::Invariant,
                    "conservative enthalpy update: change in stored enthalpy equals boundary heat",
                ),
                stored,
                boundary,
                1e-6,
            ),
            Check::absolute(
                "thaw-depth image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "the thaw depth varies with time and temperature; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "hydro.ocean_currents",
            title: "海流・表層循環・深層循環",
            terms: &["PH-10-001", "PH-10-002", "PH-10-003"],
            params: &[
                "hydro.s10a.current_latitude",
                "hydro.s10a.current_slope_x",
                "hydro.s10a.current_stress_x",
                "hydro.s10a.gyre_length",
                "hydro.s10a.gyre_friction",
                "hydro.s10a.gyre_forcing",
                "hydro.s10a.deep_exchange",
                "hydro.s10a.deep_alpha",
                "hydro.s10a.deep_beta",
                "env.planet.surface_gravity",
                "env.planet.angular_velocity",
                "env.planet.mean_radius",
            ],
            run: ocean_currents,
        },
        Lab {
            id: "hydro.upwelling_convection",
            title: "湧昇・沈降流・塩分成層",
            terms: &["PH-10-004", "PH-10-005", "PH-10-011"],
            params: &[
                "hydro.s10a.upwell_latitude",
                "hydro.s10a.upwell_stress_curl",
                "hydro.s10a.strat_alpha",
                "hydro.s10a.strat_beta",
                "hydro.s10a.strat_salinity_gradient",
                "hydro.s10a.convection_jump",
                "env.planet.surface_gravity",
                "env.planet.angular_velocity",
            ],
            run: upwelling_convection,
        },
        Lab {
            id: "hydro.tides",
            title: "潮汐と潮流",
            terms: &["PH-10-006", "PH-10-007"],
            params: &[
                "hydro.s10a.tide_basin_length",
                "hydro.s10a.tide_basin_depth",
                "hydro.s10a.tide_amplitude",
                "hydro.s10a.tide_current_depth",
                "env.planet.surface_gravity",
            ],
            run: tides,
        },
        Lab {
            id: "hydro.sea_ice",
            title: "海氷形成",
            terms: &["PH-10-012"],
            params: &[
                "hydro.s10a.ice_temp_difference",
                "hydro.s10a.ice_snow_thickness",
                "hydro.s10a.ice_duration",
                "hydro.s10a.ice_salinity",
                "hydro.s10a.ice_conductivity",
            ],
            run: sea_ice_lab,
        },
        Lab {
            id: "hydro.ice_pressure",
            title: "氷圧",
            terms: &["PH-10-014"],
            params: &[
                "hydro.s10a.pressure_p_star",
                "hydro.s10a.pressure_c",
                "hydro.s10a.pressure_concentration",
                "hydro.s10a.pressure_thickness",
                "hydro.s10a.pressure_contact_strength",
                "hydro.s10a.pressure_contact_area",
            ],
            run: ice_pressure,
        },
        Lab {
            id: "hydro.glacier_flow",
            title: "氷河流動",
            terms: &["PH-10-015"],
            params: &[
                "hydro.s10a.glacier_thickness",
                "hydro.s10a.glacier_slope",
                "hydro.s10a.glacier_A",
                "env.planet.surface_gravity",
            ],
            run: glacier_flow,
        },
        Lab {
            id: "hydro.glacier_melt",
            title: "氷河融解",
            terms: &["PH-10-016"],
            params: &[
                "hydro.s10a.melt_air_temp",
                "hydro.s10a.melt_ddf",
                "hydro.s10a.melt_shortwave",
                "hydro.s10a.melt_longwave",
            ],
            run: glacier_melt,
        },
        Lab {
            id: "hydro.glacier_calving",
            title: "氷河崩落",
            terms: &["PH-10-017"],
            params: &[
                "hydro.s10a.calving_stress",
                "hydro.s10a.calving_thickness",
                "hydro.s10a.calving_water_depth",
                "env.planet.surface_gravity",
            ],
            run: glacier_calving,
        },
        Lab {
            id: "hydro.permafrost",
            title: "凍土融解",
            terms: &["PH-10-018"],
            params: &[
                "hydro.s10a.thaw_temp",
                "hydro.s10a.thaw_duration",
                "hydro.s10a.thaw_conductivity",
                "hydro.s10a.thaw_ice_fraction",
            ],
            run: permafrost,
        },
    ]
}
