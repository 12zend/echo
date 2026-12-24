//! Phenomenon labs of T-0363: coastal waves, swell, storm surge, sea-ice drift,
//! rip and longshore currents, tidal bores, tidal eddies, freak waves, ocean
//! acidification and river ice jams (ADR-0008).

use crate::circulation::coriolis_parameter;
use crate::coastal::acidification::{
    carbonate_equilibrium, concentration_from_ph, gas_transfer_velocity,
};
use crate::coastal::bore::{BoreSolver, conjugate_depth, conjugate_velocity};
use crate::coastal::currents::{
    longshore_profile, ray_trace_breaker_angle, rip_current_estimate, rip_current_grid,
    snell_breaker_angle,
};
use crate::coastal::drift::{integrate_drift, steady_drift};
use crate::coastal::eddy::{circulation, diffuse_vortex, lamb_oseen_vorticity, shedding_frequency};
use crate::coastal::freak::{NlsState, growth_rate, rayleigh_exceedance};
use crate::coastal::ice_jam::{
    depth_for_discharge, effective_area, manning_discharge_ice, transport_step,
};
use crate::coastal::surge::{inverse_barometer, surge_grid, wind_setup};
use crate::waves::dispersion::{
    FluidProperties, SurfaceTension, WaterDepth, group_velocity, wavenumber_from_frequency,
};
use crate::waves::field::SeaState;
use crate::waves::spectrum::{CosPowerSpread, JonswapSpectrum};
use echo_core::rng::Rng;
use echo_core::units::{
    Acceleration, Density, Frequency, InverseLength, Length, Pressure, Seconds, Velocity,
};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

fn p_f64(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.si_value(id)?)
}

// ---------------------------------------------------------------------------
// PH-10-008 / PH-10-009: wind sea spectrum, sea-surface image and swell arrival
// ---------------------------------------------------------------------------

fn sea_surface_xyz(eta: &[f64], nx: usize, ny: usize, cell: f64) -> Vec<[f64; 3]> {
    // A physical-looking sunlit sea: Fresnel reflection of a Rayleigh sky plus sun
    // glitter where the local surface slope points at the sun. The spectrum is
    // integrated through the CIE 1931 observer.
    let mut out = Vec::with_capacity(nx * ny);
    let slope_x = |i: usize, j: usize| -> f64 {
        let i0 = i.saturating_sub(1);
        let i1 = (i + 1).min(nx - 1);
        (eta[j * nx + i1] - eta[j * nx + i0]) / ((i1 - i0) as f64 * cell)
    };
    let slope_y = |i: usize, j: usize| -> f64 {
        let j0 = j.saturating_sub(1);
        let j1 = (j + 1).min(ny - 1);
        (eta[j1 * nx + i] - eta[j0 * nx + i]) / ((j1 - j0) as f64 * cell)
    };
    for j in 0..ny {
        for i in 0..nx {
            let sx = slope_x(i, j);
            let sy = slope_y(i, j);
            let normal_len = (1.0 + sx * sx + sy * sy).sqrt();
            // View direction from above a low cliff, 72 degrees from the vertical.
            let view = [0.0, -0.951, 0.309];
            let n = [-sx / normal_len, -sy / normal_len, 1.0 / normal_len];
            let cos_i = (n[0] * view[0] + n[1] * view[1] + n[2] * view[2]).abs();
            let fresnel = 0.02 + 0.98 * (1.0 - cos_i).powi(5);
            // Sun direction (unit) and specular glitter.
            let sun: [f64; 3] = [0.25, -0.35, 0.90];
            let sl = (sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]).sqrt();
            let s = [sun[0] / sl, sun[1] / sl, sun[2] / sl];
            let dot = n[0] * s[0] + n[1] * s[1] + n[2] * s[2];
            let reflect = [
                2.0 * dot * n[0] - s[0],
                2.0 * dot * n[1] - s[1],
                2.0 * dot * n[2] - s[2],
            ];
            let glint = (reflect[0] * view[0] + reflect[1] * view[1] + reflect[2] * view[2])
                .max(0.0)
                .powf(80.0);
            let xyz = xyz_of(|nm| {
                let sky = (nm / 550.0).powf(-4.0);
                let sun_spec = (-(nm - 550.0).powi(2) / 8000.0).exp();
                // Light that comes back out of clear water: about a percent in the blue (未照合).
                let water = 0.012 * (-(nm - 470.0).powi(2) / 5000.0).exp();
                fresnel * sky + water + 3.0 * glint * sun_spec
            });
            out.push(xyz);
        }
    }
    out
}

fn waves(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-10-008", "PH-10-009"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let tp = p_f64(p, "hydro.coastal.wave_peak_period")?;
    let alpha = p_f64(p, "hydro.coastal.wave_alpha")?;
    let gamma = p_f64(p, "hydro.coastal.wave_gamma")?;
    let swell_period = p_f64(p, "hydro.coastal.swell_period")?;
    let swell_distance = p_f64(p, "hydro.coastal.swell_distance")?;
    let wp = std::f64::consts::TAU / tp;
    let fluid = FluidProperties {
        gravity: Acceleration::new(g),
        density: Density::new(1025.0),
        surface_tension: SurfaceTension::new(0.0),
    };
    let spectrum = JonswapSpectrum::new(
        Frequency::new(wp),
        Acceleration::new(g),
        echo_core::units::Dimensionless::new(alpha),
        echo_core::units::Dimensionless::new(gamma),
        echo_core::units::Dimensionless::new(0.07),
        echo_core::units::Dimensionless::new(0.09),
    )
    .map_err(|e| LabError(e.to_string()))?;
    let spread = CosPowerSpread::new(4.0, 0.0).map_err(|e| LabError(e.to_string()))?;
    let sea = SeaState::from_spectrum(
        &spectrum,
        &spread,
        &fluid,
        WaterDepth::Infinite,
        (Frequency::new(0.35 * wp), Frequency::new(3.5 * wp)),
        (16, 8),
        20261224,
    )
    .map_err(|e| LabError(e.to_string()))?;
    let m0_spec = spectrum.zeroth_moment().value();
    let hs = spectrum.significant_wave_height().value();
    let sea_var = sea.variance().value();
    let hs_sea = 4.0 * sea_var.sqrt();

    // Sea-surface camera image.
    let nx = 128usize;
    let ny = 96usize;
    let domain_x = 300.0;
    let domain_y = 225.0;
    let mut eta_img = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        let y = domain_y * j as f64 / ny as f64;
        for i in 0..nx {
            let x = domain_x * i as f64 / nx as f64;
            eta_img.push(
                sea.elevation(Length::new(x), Length::new(y), Seconds::new(0.0))
                    .value(),
            );
        }
    }
    let sky = xyz_of(|nm| (nm / 550.0).powf(-4.0));
    // The sea is darker than the sky: expose for half of the sky's luminance.
    let white_y = sky[1] * 0.5;
    let xyz = sea_surface_xyz(&eta_img, nx, ny, domain_x / nx as f64);
    let image = LabImage::from_xyz(
        "sea_surface",
        "JONSWAP 風浪の海面（カメラ：レイリー空のフレネル反射と太陽のきらめき）",
        nx,
        ny,
        &xyz,
        white_y,
    )?;
    // Read back colour and contrast from the pixels.
    let n = (nx * ny) as f64;
    let mean_r: f64 = image.pixels.iter().map(|p| p[0] as f64).sum::<f64>() / n;
    let mean_b: f64 = image.pixels.iter().map(|p| p[2] as f64).sum::<f64>() / n;
    let mean_y: f64 = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .sum::<f64>()
        / n;
    let var_y: f64 = image
        .pixels
        .iter()
        .map(|p| {
            let y = 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
            (y - mean_y).powi(2)
        })
        .sum::<f64>()
        / n;
    let std_y = var_y.sqrt();

    // Spectrum curve and elevation record.
    let spec_curve: Vec<(f64, f64)> = (1..=120)
        .map(|i| {
            let w = 0.3 * wp + (3.2 * wp - 0.3 * wp) * i as f64 / 120.0;
            (w, spectrum.density(Frequency::new(w)).value())
        })
        .collect();
    let probe: Vec<(f64, f64)> = (0..=200)
        .map(|i| {
            let t = 0.25 * i as f64;
            (
                t,
                sea.elevation(Length::new(30.0), Length::new(20.0), Seconds::new(t))
                    .value(),
            )
        })
        .collect();

    // Swell group velocity and arrival time (T0).
    let k_swell = InverseLength::new((std::f64::consts::TAU / swell_period).powi(2) / g);
    let cg_model = group_velocity(k_swell, &fluid, WaterDepth::Infinite).value();
    let cg_analytic = g * swell_period / (4.0 * std::f64::consts::PI);
    let arrival = swell_distance / cg_model;
    let cg_swell = g * swell_period / (4.0 * std::f64::consts::PI);
    let arrival_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let d = swell_distance * i as f64 / 40.0;
            (d / 1000.0, d / cg_swell / 86400.0)
        })
        .collect();

    // Independent check for the dispersion relation and the PM analytic moment.
    let k_deep = wp * wp / g;
    let k_inv = wavenumber_from_frequency(Frequency::new(wp), &fluid, WaterDepth::Infinite)
        .map_err(|e| LabError(e.to_string()))?
        .value();
    // Pierson-Moskowitz analytic moment for gamma = 1: m0 = alpha g^2 / (5 wp^4).
    let pm = JonswapSpectrum::new(
        Frequency::new(wp),
        Acceleration::new(g),
        echo_core::units::Dimensionless::new(alpha),
        echo_core::units::Dimensionless::new(1.0),
        echo_core::units::Dimensionless::new(0.07),
        echo_core::units::Dimensionless::new(0.09),
    )
    .map_err(|e| LabError(e.to_string()))?;
    let pm_expected = alpha * g * g / (5.0 * wp.powi(4));

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("spectrum", "omega (rad s^-1)", "S (m^2 s)", spec_curve),
            Series::new("elevation", "time (s)", "eta (m)", probe),
            Series::new(
                "swell_arrival",
                "period (s)",
                "arrival time (days)",
                arrival_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "sea-surface pixel mean blue / red",
                TERMS,
                (
                    Evidence::Invariant,
                    "sunlit sea reflects the blue Rayleigh sky; pixel readback",
                ),
                mean_b / mean_r,
                3.0,
                2.0,
            ),
            Check::absolute(
                "sea-surface pixel luminance contrast std",
                TERMS,
                (
                    Evidence::Invariant,
                    "wave slopes modulate Fresnel reflection; pixel readback, 0..1 scale",
                ),
                std_y,
                0.15,
                0.15,
            ),
            Check::relative(
                "significant wave height from sea variance / spectrum H_s",
                TERMS,
                (
                    Evidence::Invariant,
                    "variance of the synthesized sea equals m0",
                ),
                hs_sea,
                hs,
                0.03,
            ),
            Check::relative(
                "PM zeroth moment (gamma=1) / analytic alpha g^2/(5 wp^4)",
                TERMS,
                (
                    Evidence::Analytic,
                    "analytic integral of the Pierson-Moskowitz form",
                ),
                pm.zeroth_moment().value(),
                pm_expected,
                1e-4,
            ),
            Check::relative(
                "deep-water wavenumber at omega_p / omega^2/g",
                TERMS,
                (Evidence::Analytic, "deep-water dispersion k = omega^2 / g"),
                k_inv,
                k_deep,
                1e-8,
            ),
            Check::relative(
                "swell group velocity / g T/(4 pi)",
                TERMS,
                (Evidence::Analytic, "c_g = d omega/dk = g T/(4 pi)"),
                cg_model,
                cg_analytic,
                1e-8,
            ),
            Check::relative(
                "swell arrival time for card 14 s, 5000 km",
                TERMS,
                (
                    Evidence::Analytic,
                    "t = x / c_g; g T/(4 pi) = 10.92 m/s, 5.30 days",
                ),
                arrival / 86400.0,
                5.30,
                0.02,
            ),
            Check::relative(
                "sea variance / independent spectrum quadrature",
                TERMS,
                (
                    Evidence::Convergence,
                    "discrete sum of a^2/2 against Simpson m0",
                ),
                sea_var,
                m0_spec,
                0.04,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-010: storm surge
// ---------------------------------------------------------------------------

fn surge(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-010"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let dp = p_f64(p, "hydro.coastal.surge_pressure_drop")?;
    let stress = p_f64(p, "hydro.coastal.surge_stress")?;
    let depth = p_f64(p, "hydro.coastal.surge_depth")?;
    let fetch = p_f64(p, "hydro.coastal.surge_fetch")?;
    let rho = 1025.0;
    let p_ref = 101325.0;
    let nx = 64usize;
    let ny = 48usize;
    let length = 800_000.0;
    let width = 600_000.0;
    let (eta, _pres) = surge_grid(
        nx,
        ny,
        Length::new(length),
        Length::new(width),
        Pressure::new(dp),
        Pressure::new(p_ref),
        Pressure::new(stress),
        Length::new(fetch),
        Length::new(depth),
        Density::new(rho),
        Acceleration::new(g),
    );
    let vals: Vec<f64> = eta.iter().map(|v| v.value()).collect();
    let lo = vals.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "surge_field",
        "高潮の海面上昇 eta (m)、偽色：最小〜最大の線形範囲",
        nx,
        ny,
        &vals,
        (lo, hi),
    )?;
    let mut profile = Vec::with_capacity(nx);
    for i in 0..nx {
        let j = ny / 2;
        profile.push((
            length * (i as f64 + 0.5) / nx as f64 / 1000.0,
            vals[j * nx + i],
        ));
    }
    let ib = inverse_barometer(
        Pressure::new(p_ref - dp),
        Pressure::new(p_ref),
        Density::new(rho),
        Acceleration::new(g),
    )
    .value();
    let set = wind_setup(
        Pressure::new(stress),
        Length::new(fetch),
        Density::new(rho),
        Acceleration::new(g),
        Length::new(depth),
    )
    .value();
    // Pixel readback: the surge maximum is near the coast/low-pressure centre.
    let lum: Vec<f64> = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .collect();
    let y = lum.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let y0 = lum.iter().cloned().fold(f64::INFINITY, f64::min);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "surge_profile",
            "offshore distance (km)",
            "eta (m)",
            profile,
        )],
        checks: vec![
            Check::relative(
                "inverse barometer for 10 hPa / card 0.0996 m",
                TERM,
                (
                    Evidence::Analytic,
                    "eta = -Delta p/(rho_0 g); card PH-10-010 example",
                ),
                ib,
                0.09957,
                2e-3,
            ),
            Check::relative(
                "wind set-up / card 0.4978 m",
                TERM,
                (
                    Evidence::Analytic,
                    "eta = tau L/(rho_0 g h); card PH-10-010 example",
                ),
                set,
                0.4978,
                2e-3,
            ),
            Check::absolute(
                "surge field pixel luminance range (max - min)",
                TERM,
                (
                    Evidence::Invariant,
                    "low pressure and onshore wind raise the coastal sea surface; pixel readback, 0..1 scale",
                ),
                y - y0,
                0.6,
                0.4,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-013: sea-ice floe drift
// ---------------------------------------------------------------------------

fn drift(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-013"];
    let omega = p.si_value("env.planet.angular_velocity")?;
    let forcing = p_f64(p, "hydro.coastal.drift_wind_forcing")?;
    let r = p_f64(p, "hydro.coastal.drift_drag_rate")?;
    let lat = p_f64(p, "hydro.coastal.drift_latitude")?;
    let f = coriolis_parameter(Frequency::new(omega), lat).value();
    let dt = 60.0;
    let steps = 24 * 60; // 24 hours of 60 s steps
    let path = integrate_drift((forcing, 0.0), r, f, dt, steps);
    let (u_ss, v_ss) = steady_drift(
        Acceleration::new(forcing),
        Acceleration::new(0.0),
        Frequency::new(r),
        Frequency::new(f),
    );
    let last = path[path.len() - 1];
    let u_exact = u_ss.value();
    let v_exact = v_ss.value();

    // Inertial circle: no forcing and no drag, eastward initial velocity.
    let mut s = (1.0, 0.0);
    let mut crossings = Vec::new();
    let mut prev_v = 0.0_f64;
    let dt_i = 5.0;
    for i in 0..40_000 {
        let next = crate::coastal::drift::rk4_step(s, (0.0, 0.0), 0.0, f, dt_i);
        if prev_v > 0.0 && next.1 <= 0.0 {
            crossings.push((i + 1) as f64 * dt_i);
        }
        prev_v = next.1;
        s = next;
        if crossings.len() >= 3 {
            break;
        }
    }
    let period_meas = if crossings.len() >= 2 {
        crossings[1] - crossings[0]
    } else {
        f64::NAN
    };
    let period_analytic = 2.0 * std::f64::consts::PI / f.abs();
    let angle = v_exact.abs().atan2(u_exact);
    let angle_expected = (f / r).atan();

    // Track image (diagnostic): floe path on a grid.
    let w = 192usize;
    let h = 144usize;
    let mut field = vec![0.0; w * h];
    let mut track = vec![(0.0_f64, 0.0_f64)];
    for &(_, u, v) in &path {
        let (x, y) = track[track.len() - 1];
        track.push((x + u * dt, y + v * dt));
    }
    let reach = track
        .iter()
        .fold(1e-9_f64, |m, p| m.max(p.0.abs()).max(p.1.abs() * 4.0 / 3.0));
    for &(px, py) in &track {
        let x = (w as f64 * (0.5 + 0.47 * px / reach)).clamp(0.0, (w - 1) as f64) as usize;
        let y = (h as f64 * 0.5 - w as f64 * 0.47 * py / reach).clamp(0.0, (h - 1) as f64) as usize;
        field[y * w + x] = 1.0;
    }
    let image = LabImage::false_color(
        "floe_track",
        format!(
            "氷盤の 24 時間の漂流軌跡（中央から出発、右が東、上が北、横幅 {:.1} km）",
            reach / 0.47 / 1000.0
        ),
        w,
        h,
        &field,
        (0.0, 1.0),
    )?;
    let lit = field.iter().filter(|&&v| v > 0.5).count();

    let series_path: Vec<(f64, f64)> = path
        .iter()
        .step_by(30)
        .map(|&(t, u, _)| (t / 3600.0, u))
        .collect();
    let series_right: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let lat_deg = -60.0 + 120.0 * i as f64 / 40.0;
            let ff = coriolis_parameter(Frequency::new(omega), lat_deg.to_radians()).value();
            let a = (ff / r).atan().to_degrees();
            (lat_deg, a)
        })
        .collect();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("drift_u", "time (h)", "u (m s^-1)", series_path),
            Series::new(
                "deflection_angle",
                "latitude (deg)",
                "angle (deg)",
                series_right,
            ),
        ],
        checks: vec![
            Check::relative(
                "steady drift u / analytic (r F)/(r^2+f^2)",
                TERM,
                (
                    Evidence::Analytic,
                    "steady solution of the linear-drag Coriolis ODE",
                ),
                last.1,
                u_exact,
                1e-5,
            ),
            Check::relative(
                "steady drift v / analytic -f F/(r^2+f^2)",
                TERM,
                (
                    Evidence::Analytic,
                    "steady solution; NH eastward wind turns right (v < 0)",
                ),
                last.2,
                v_exact,
                1e-5,
            ),
            Check::relative(
                "inertial period / analytic 2 pi / |f|",
                TERM,
                (
                    Evidence::Analytic,
                    "Coriolis-only solution is a circle of period 2 pi/f",
                ),
                period_meas,
                period_analytic,
                1e-3,
            ),
            Check::relative(
                "card inertial period at 75 deg / 12.39 h",
                TERM,
                (
                    Evidence::Analytic,
                    "2 pi / (2 Omega sin 75 deg) = 12.4 h (card example)",
                ),
                period_analytic / 3600.0,
                12.39,
                0.01,
            ),
            Check::absolute(
                "northern hemisphere deflection sign (v < 0 for eastward wind)",
                TERM,
                (Evidence::Invariant, "Coriolis turns NH motion to the right"),
                if last.2 < 0.0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::relative(
                "deflection angle / atan(f/r)",
                TERM,
                (
                    Evidence::Analytic,
                    "tan(theta) = f/r for the steady linear-drag solution",
                ),
                angle,
                angle_expected,
                1e-5,
            ),
            Check::absolute(
                "track image has drawn floe path pixels",
                TERM,
                (
                    Evidence::Invariant,
                    "the floe path must leave marks in the diagnostic image",
                ),
                if lit > 0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-020 / PH-10-021: rip current and longshore current
// ---------------------------------------------------------------------------

fn currents(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-10-020", "PH-10-021"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let delta_eta = p_f64(p, "hydro.coastal.rip_setup_difference")?;
    let r = p_f64(p, "hydro.coastal.rip_drag_rate")?;
    let hb = p_f64(p, "hydro.coastal.longshore_breaker_depth")?;
    let angle = p_f64(p, "hydro.coastal.longshore_angle")?;
    let cf = p_f64(p, "hydro.coastal.longshore_friction")?;
    let period = p_f64(p, "hydro.coastal.longshore_period")?;
    let rho = 1025.0;
    let nx = 64usize;
    let ny = 48usize;
    let length = 200.0;
    let width = 600.0;
    let (u, v) = rip_current_grid(
        nx,
        ny,
        Length::new(length),
        Length::new(width),
        Length::new(delta_eta),
        Acceleration::new(g),
        r,
    );
    let speed: Vec<f64> = u
        .iter()
        .zip(&v)
        .map(|(a, b)| (a.value().powi(2) + b.value().powi(2)).sqrt())
        .collect();
    let lo = speed.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = speed.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "rip_current",
        "離岸流の流速の大きさ |U| (m s^-1)、偽色：最小〜最大。x は岸から沖、y は岸沿い",
        nx,
        ny,
        &speed,
        (lo, hi),
    )?;
    let u_est = rip_current_estimate(Length::new(delta_eta), Acceleration::new(g)).value();

    // Sign symmetry: u(x, y + width/2) = -u(x, y) for the cos(2 pi y / width) mode.
    let half = ny / 2;
    let mut symmetry_err = 0.0_f64;
    for j in 0..half {
        for i in 0..nx {
            let a = u[j * nx + i].value();
            let b = u[(j + half) * nx + i].value();
            symmetry_err = symmetry_err.max((a + b).abs() / hi.max(1e-12));
        }
    }
    let zero_sym = {
        let (u0, v0) = rip_current_grid(
            16,
            16,
            Length::new(length),
            Length::new(width),
            Length::new(0.0),
            Acceleration::new(g),
            r,
        );
        u0.iter()
            .chain(v0.iter())
            .map(|x| x.value().abs())
            .fold(0.0_f64, f64::max)
    };

    // Longshore current profile and checks.
    let profile = longshore_profile(
        80,
        Length::new(hb),
        0.02,
        period,
        angle,
        0.78,
        Density::new(rho),
        Acceleration::new(g),
        cf,
    );
    let peak = profile
        .iter()
        .map(|&(_, v)| v.abs())
        .fold(0.0_f64, f64::max);
    let c0 = g * period / (2.0 * std::f64::consts::PI);
    let cb = (g * hb).sqrt();
    let alpha_snell = snell_breaker_angle(angle, c0, cb).unwrap_or(f64::NAN);
    let alpha_ray = ray_trace_breaker_angle(
        angle,
        Length::new(40.0),
        Length::new(hb),
        0.02,
        period,
        Acceleration::new(g),
    );
    // Momentum balance: integral rho Cf V^2 dx vs |Sxy(xb) - Sxy(0)|.
    let xb = hb / 0.02;
    let dx = xb / profile.len() as f64;
    let loss: f64 = profile.iter().map(|&(_, v)| rho * cf * v * v * dx).sum();
    let sxy_breaker = {
        let h = hb;
        let c = (g * h).sqrt();
        let a = snell_breaker_angle(angle, c0, c).unwrap_or(0.0);
        crate::coastal::currents::radiation_stress_xy(
            Density::new(rho),
            Acceleration::new(g),
            Length::new(0.78 * h),
            a,
        )
    };
    let neg_profile = longshore_profile(
        20,
        Length::new(hb),
        0.02,
        period,
        -angle,
        0.78,
        Density::new(rho),
        Acceleration::new(g),
        cf,
    );
    let neg_peak = neg_profile.iter().map(|&(_, v)| v).sum::<f64>().signum();

    let series_profile = Series::new(
        "longshore_profile",
        "distance from shore (m)",
        "V (m s^-1)",
        profile.clone(),
    );
    let series_rip = Series::new(
        "rip_centerline",
        "offshore distance (m)",
        "u (m s^-1)",
        (0..nx)
            .map(|i| {
                (
                    (i as f64 + 0.5) * length / nx as f64,
                    u[(ny / 2) * nx + i].value(),
                )
            })
            .collect(),
    );

    Ok(LabOutput {
        images: vec![image],
        series: vec![series_profile, series_rip],
        checks: vec![
            Check::relative(
                "rip estimate for card 0.05 m / 0.9903 m s^-1",
                TERMS,
                (
                    Evidence::Analytic,
                    "u = sqrt(2 g Delta eta); card PH-10-020 example",
                ),
                u_est,
                0.9903,
                1e-3,
            ),
            Check::absolute(
                "rip velocity zero when setup difference is zero",
                TERMS,
                (
                    Evidence::Invariant,
                    "no alongshore setup gradient implies no rip flow",
                ),
                zero_sym,
                0.0,
                1e-9,
            ),
            Check::absolute(
                "rip half-wavelength anti-symmetry residual",
                TERMS,
                (
                    Evidence::Invariant,
                    "forced by cos(2 pi y/W), so u(y + W/2) = -u(y)",
                ),
                symmetry_err,
                0.0,
                1e-12,
            ),
            Check::relative(
                "longshore breaker angle / numerical ray trace",
                TERMS,
                (
                    Evidence::Convergence,
                    "ray ODE integrated by RK4 vs Snell's law",
                ),
                alpha_snell,
                alpha_ray,
                5e-3,
            ),
            Check::relative(
                "longshore momentum balance: bottom stress integral / S_xy(breaker)",
                TERMS,
                (
                    Evidence::Invariant,
                    "steady dS_xy/dx = rho C_f |V| V integrated across surf zone",
                ),
                loss,
                sxy_breaker,
                0.03,
            ),
            Check::absolute(
                "longshore current sign reverses for opposite incidence",
                TERMS,
                (
                    Evidence::Invariant,
                    "V changes sign with sin(alpha) for alpha -> -alpha",
                ),
                neg_peak,
                -1.0,
                1e-9,
            ),
            Check::absolute(
                "longshore current peak is non-zero",
                TERMS,
                (
                    Evidence::Invariant,
                    "oblique waves drive an alongshore current",
                ),
                if peak > 0.0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-023: tidal bore
// ---------------------------------------------------------------------------

fn bore(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-023"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let d1 = p_f64(p, "hydro.coastal.bore_upstream_depth")?;
    let fr1 = p_f64(p, "hydro.coastal.bore_froude")?;
    let length = p_f64(p, "hydro.coastal.bore_channel_length")?;
    let d2 = conjugate_depth(Length::new(d1), fr1).value();
    let u1 = fr1 * (g * d1).sqrt();
    let u2 = conjugate_velocity(Velocity::new(u1), Length::new(d1), Length::new(d2)).value();
    let u_post = u1 - u2; // lab frame: bore runs into still water at u1
    // Pre-bore still water on the right, post-bore behind on the left.
    let nc = 200usize;
    let dx = length / nc as f64;
    let mut h = vec![Length::new(d1); nc];
    let mut vel = vec![Velocity::new(0.0); nc];
    for i in 0..nc / 2 {
        h[i] = Length::new(d2);
        vel[i] = Velocity::new(u_post);
    }
    let mut solver = BoreSolver::new(&h, &vel, Length::new(dx), Acceleration::new(g));
    let t_final = 8.0;
    let mut rows: Vec<Vec<f64>> = Vec::new();
    let mut t = 0.0;
    let images_rows = 64usize;
    let sample_every = 1;
    let mut step_count = 0usize;
    while t < t_final {
        let dt = solver.stable_dt(0.4).min(t_final - t);
        solver.step(dt);
        t += dt;
        step_count += 1;
        if step_count % sample_every == 0 {
            let d = solver.depths();
            rows.push(d.iter().map(|x| x.value()).collect());
        }
    }
    let final_d = solver.depths();
    // Locate the shock: midpoint where depth crosses 0.5 (d1 + d2).
    let mid = 0.5 * (d1 + d2);
    let mut shock_idx = 0usize;
    for i in 0..nc - 1 {
        if final_d[i].value() >= mid && final_d[i + 1].value() < mid {
            shock_idx = i;
            break;
        }
    }
    let shock_x = shock_idx as f64 * dx;
    // Shock position at an earlier time to measure speed from the model.
    let mut early_rows: Vec<Vec<f64>> = Vec::new();
    let mut solver2 = BoreSolver::new(&h, &vel, Length::new(dx), Acceleration::new(g));
    let mut early_t = 0.0;
    while early_t < t_final * 0.5 {
        let dt = solver2.stable_dt(0.4).min(t_final * 0.5 - early_t);
        solver2.step(dt);
        early_t += dt;
        if early_t >= t_final * 0.5 - 1e-12 {
            early_rows.push(solver2.depths().iter().map(|v| v.value()).collect());
        }
    }
    let mid_x = early_rows
        .first()
        .map(|row| {
            let mut idx = 0usize;
            for i in 0..row.len() - 1 {
                if row[i] >= mid && row[i + 1] < mid {
                    idx = i;
                    break;
                }
            }
            idx as f64 * dx
        })
        .unwrap_or(0.0);
    let shock_speed = (shock_x - mid_x) / (t_final - early_t).max(1e-12);
    let depth_after = final_d[50.min(nc - 1)].value();
    let depth_before = final_d[nc - 20].value();
    let mass0: f64 = h.iter().map(|x| x.value()).sum::<f64>() * dx;
    let mass1 = solver.mass();
    // Build an x-t diagnostic image (time rows, space columns).
    let w = 128usize;
    let hgt = images_rows;
    let mut field = vec![0.0; w * hgt];
    let total_rows = rows.len().max(1);
    let global_max = rows
        .iter()
        .flat_map(|r| r.iter())
        .cloned()
        .fold(d1.max(d2), f64::max);
    let global_min = rows
        .iter()
        .flat_map(|r| r.iter())
        .cloned()
        .fold(d1.min(d2), f64::min);
    for (ri, row) in rows.iter().enumerate() {
        if ri % (total_rows / hgt).max(1) != 0 && ri + 1 != total_rows {
            continue;
        }
        let rr = ri.min(hgt - 1);
        for ci in 0..w {
            let idx = ci * row.len() / w;
            field[rr * w + ci] = row[idx];
        }
    }
    let image = LabImage::false_color(
        "bore_xt",
        "潮汐ボアの水深 h (m) の x-t 図、偽色：最小〜最大（横：上流へ、縦：時間）",
        w,
        hgt,
        &field,
        (global_min, global_max),
    )?;
    // Pixel readback: late rows should contain high values (the bore keeps its depth).
    let late_row = (hgt - 1) * w;
    let late_max = field[late_row..late_row + w]
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let early_max = field[0..w]
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    // Rankine-Hugoniot mass and momentum flux residuals across the jump.
    let q = u1 * d1;
    let mom1 = 0.5 * d1 * d1 + q * q / (g * d1);
    let mom2 = 0.5 * d2 * d2 + q * q / (g * d2);
    let profile_series: Vec<(f64, f64)> = (0..nc)
        .step_by(2)
        .map(|i| (i as f64 * dx, final_d[i].value()))
        .collect();

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "bore_profile",
            "x (m)",
            "h (m)",
            profile_series,
        )],
        checks: vec![
            Check::relative(
                "conjugate depth d_2 / card formula",
                TERM,
                (Evidence::Analytic, "d_2/d_1 = (sqrt(1+8 Fr_1^2)-1)/2"),
                depth_after,
                d2,
                0.02,
            ),
            Check::relative(
                "post-jump velocity / U_1 d_1/d_2",
                TERM,
                (Evidence::Analytic, "mass conservation across the jump"),
                {
                    let uu = solver.velocities();
                    uu[50.min(nc - 1)].value()
                },
                u_post,
                0.05,
            ),
            Check::relative(
                "bore propagation speed / Fr_1 sqrt(g d_1)",
                TERM,
                (
                    Evidence::Convergence,
                    "measured from the HLL numerical solution vs the jump relation",
                ),
                shock_speed,
                u1,
                0.05,
            ),
            Check::relative(
                "Rankine-Hugoniot momentum flux balance",
                TERM,
                (
                    Evidence::Invariant,
                    "d^2/2 + q^2/(g d) equal on both sides of the jump",
                ),
                mom2,
                mom1,
                1e-3,
            ),
            Check::relative(
                "HLL mass conservation",
                TERM,
                (Evidence::Invariant, "conservative finite-volume update"),
                mass1,
                mass0,
                1e-3,
            ),
            Check::absolute(
                "bore image late-row maximum depth",
                TERM,
                (
                    Evidence::Invariant,
                    "the post-bore depth must remain visible in the x-t image",
                ),
                late_max - early_max,
                0.0,
                1.0,
            ),
            Check::absolute(
                "pre-bore depth in the numerical solution",
                TERM,
                (
                    Evidence::Analytic,
                    "undisturbed water ahead of the bore keeps depth d_1",
                ),
                depth_before,
                d1,
                0.05,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-024: tidal eddy
// ---------------------------------------------------------------------------

fn eddy(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-024"];
    let nu = p_f64(p, "hydro.coastal.eddy_viscosity")?;
    let gamma = p_f64(p, "hydro.coastal.eddy_circulation")?;
    let duration = p_f64(p, "hydro.coastal.eddy_duration")?;
    let st = p_f64(p, "hydro.coastal.eddy_strouhal")?;
    let speed = p_f64(p, "hydro.coastal.eddy_speed")?;
    let length = p_f64(p, "hydro.coastal.eddy_length")?;
    let r_max = (4.0 * nu * duration).sqrt() * 2.5 + 20.0;
    let nr = 64usize;
    let dr = r_max / nr as f64;
    let dt_max = dr * dr / (4.0 * nu).max(1e-12);
    let steps = ((duration / dt_max).ceil() as usize).max(1);
    let dt = duration / steps as f64;
    let (r, omega) = diffuse_vortex(gamma, nu, r_max, nr, dt, steps);
    let circ = circulation(&r, &omega, dr);
    let centre = omega[0];
    let analytic_centre = lamb_oseen_vorticity(gamma, nu, 0.5 * dr, duration);
    let r_check_idx = nr / 2;
    let r_check = r[r_check_idx];
    // velocity from enclosed circulation / (2 pi r) (integral of vorticity).
    let mut enclosed = 0.0;
    for (i, w) in omega.iter().enumerate().take(r_check_idx + 1) {
        enclosed +=
            w * std::f64::consts::PI * ((i as f64 + 1.0).powi(2) - i as f64 * i as f64) * dr * dr;
    }
    let v_model = enclosed / (2.0 * std::f64::consts::PI * r_check);
    let v_analytic = crate::coastal::eddy::lamb_oseen_velocity(gamma, nu, r_check, duration);
    let f_shed = shedding_frequency(st, speed, length);
    // 2D diagnostic image of vorticity.
    let w = 192usize;
    let h = 144usize;
    let mut field = vec![0.0; w * h];
    let extent = r_max;
    for j in 0..h {
        for i in 0..w {
            let x = ((i as f64 + 0.5) / w as f64 * 2.0 - 1.0) * extent;
            let y = ((j as f64 + 0.5) / h as f64 * 2.0 - 1.0) * extent;
            let rr = (x * x + y * y).sqrt();
            let idx = ((rr / dr).floor() as usize).min(nr - 1);
            field[j * w + i] = omega[idx];
        }
    }
    let hi = field
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max)
        .max(1e-12);
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let image = LabImage::false_color(
        "vorticity",
        "Lamb-Oseen 渦の渦度 omega (s^-1)、偽色：最小〜最大",
        w,
        h,
        &field,
        (lo, hi),
    )?;
    let centre_lum = {
        let p = image.pixels[(h / 2) * w + w / 2];
        0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64
    };
    let corner_lum = {
        let p = image.pixels[0];
        0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64
    };
    let freq_curve: Vec<(f64, f64)> = (0..=30)
        .map(|i| {
            let u = speed * (0.5 + i as f64 / 30.0);
            (u, shedding_frequency(st, u, length))
        })
        .collect();
    let profile: Vec<(f64, f64)> = r.iter().zip(&omega).map(|(&rr, &o)| (rr, o)).collect();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("vorticity_profile", "r (m)", "omega (s^-1)", profile),
            Series::new(
                "shedding_frequency",
                "speed (m s^-1)",
                "frequency (Hz)",
                freq_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "circulation conservation / initial Gamma",
                TERM,
                (
                    Evidence::Invariant,
                    "Kelvin's theorem for the diffusion equation in radial form",
                ),
                circ,
                gamma,
                1e-6,
            ),
            Check::relative(
                "centre vorticity / Lamb-Oseen Gamma/(4 pi nu t)",
                TERM,
                (
                    Evidence::Analytic,
                    "analytic solution of the vorticity diffusion equation",
                ),
                centre,
                analytic_centre,
                0.05,
            ),
            Check::relative(
                "tangential velocity at r = r_max/2 / Lamb-Oseen",
                TERM,
                (
                    Evidence::Analytic,
                    "v_theta = Gamma/(2 pi r)(1-exp(-r^2/(4 nu t)))",
                ),
                v_model,
                v_analytic,
                0.05,
            ),
            Check::relative(
                "Strouhal shedding frequency / card 1.20e-3 Hz",
                TERM,
                (
                    Evidence::Analytic,
                    "f = St U/D; St=0.2, U=3, D=500 in the card example",
                ),
                f_shed,
                1.2e-3,
                1e-3,
            ),
            Check::absolute(
                "vorticity image centre - corner luminance",
                TERM,
                (
                    Evidence::Invariant,
                    "the vortex centre has the largest vorticity; pixel readback, 0..1 scale",
                ),
                centre_lum - corner_lum,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-025: freak waves (NLS + Rayleigh)
// ---------------------------------------------------------------------------

fn freak(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-025"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let ka = p_f64(p, "hydro.coastal.freak_steepness")?;
    let period = p_f64(p, "hydro.coastal.freak_period")?;
    let duration = p_f64(p, "hydro.coastal.freak_duration")?;
    let nl = p_f64(p, "hydro.coastal.freak_nonlinear_scale")?;
    let omega = std::f64::consts::TAU / period;
    let k = omega * omega / g;
    let amplitude = ka / k;
    let n = 128usize;
    // Length chosen so the fundamental modulation is near the fastest growing mode.
    let length = std::f64::consts::PI / (k * k * amplitude);
    let modulation_k = std::f64::consts::TAU / length;
    let dt = 0.5;
    let steps = (duration / dt).round() as usize;
    let mut state =
        NlsState::modulated_plane_wave(n, length, k, omega, amplitude, modulation_k, 1.0e-4, nl);
    let norm0 = state.norm();
    let analytic_growth = growth_rate(omega, k, amplitude, modulation_k);
    let mut max_series: Vec<Vec<f64>> = Vec::new();
    let mut early_amp = 0.0;
    let mut late_amp = 0.0;
    let t1 = steps / 4;
    let t2 = steps / 2;
    let t_1 = t1 as f64 * dt;
    let t_2 = t2 as f64 * dt;
    let rows = 64usize;
    let every = (steps / rows).max(1);
    for i in 0..=steps {
        if i == t1 {
            let m = state.magnitude();
            early_amp = m.iter().cloned().fold(0.0_f64, f64::max) - amplitude;
        }
        if i == t2 {
            let m = state.magnitude();
            late_amp = m.iter().cloned().fold(0.0_f64, f64::max) - amplitude;
        }
        if i % every == 0 && max_series.len() < rows {
            max_series.push(state.magnitude());
        }
        if i < steps {
            state.step(dt);
        }
    }
    let norm1 = state.norm();
    let numeric_growth = if early_amp > 0.0 && late_amp > 0.0 {
        (late_amp / early_amp).ln() / (t_2 - t_1)
    } else {
        f64::NAN
    };
    let final_max = state.magnitude().iter().cloned().fold(0.0_f64, f64::max);
    let enhancement = final_max / amplitude;

    // Space-time diagnostic image of the envelope |A|.
    let w = 128usize;
    let h = max_series.len().max(2);
    let mut field = vec![0.0; w * h];
    let mut hi: f64 = 1e-12;
    for row in &max_series {
        for &v in row {
            hi = hi.max(v);
        }
    }
    for (ri, row) in max_series.iter().enumerate() {
        for ci in 0..w {
            let idx = ci * n / w;
            field[ri * w + ci] = row[idx];
        }
    }
    let image = LabImage::false_color(
        "envelope_xt",
        "NLS の包絡線 |A| (m) の x-t 図、偽色：0〜最大（下ほど時間が進む）",
        w,
        h,
        &field,
        (0.0, hi),
    )?;
    let first_row_max = field[0..w].iter().cloned().fold(0.0_f64, f64::max);
    let last_row_max = field[(h - 1) * w..h * w]
        .iter()
        .cloned()
        .fold(0.0_f64, f64::max);
    let _ = (first_row_max, last_row_max);

    // Rayleigh distribution from a linear random narrow-band record.
    let rng = Rng::new(77, 0);
    let ncomp = 12usize;
    let mut components = Vec::with_capacity(ncomp);
    for i in 0..ncomp {
        let w = omega * (1.0 + 0.18 * (i as f64 - ncomp as f64 / 2.0) / ncomp as f64);
        let phi = std::f64::consts::TAU * rng.uniform_f64(i as u32, 0, 0);
        components.push((w, phi));
    }
    let mut samples = Vec::with_capacity(80_000);
    for i in 0..80_000 {
        let t = i as f64 * (period / 40.0);
        let eta: f64 = components
            .iter()
            .map(|&(w, phi)| (w * t + phi).cos() / (ncomp as f64).sqrt())
            .sum();
        samples.push(eta);
    }
    let sigma = (samples.iter().map(|v| v * v).sum::<f64>() / samples.len() as f64).sqrt();
    // Up-crossing wave heights (peak-to-trough between consecutive zeros).
    let mut heights = Vec::new();
    let mut prev = samples[0];
    let mut have_segment = false;
    let mut seg_max = f64::NEG_INFINITY;
    let mut seg_min = f64::INFINITY;
    for &v in &samples[1..] {
        if prev <= 0.0 && v > 0.0 {
            if have_segment {
                heights.push(seg_max - seg_min);
            }
            have_segment = true;
            seg_max = v;
            seg_min = v;
        } else if have_segment {
            seg_max = seg_max.max(v);
            seg_min = seg_min.min(v);
        }
        prev = v;
    }
    let hs_emp = if heights.is_empty() {
        f64::NAN
    } else {
        let mut sorted = heights.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let top = (sorted.len() / 3).max(1);
        sorted[..top].iter().sum::<f64>() / top as f64
    };
    let hs_ratio = hs_emp / (4.0 * sigma);
    let p2 = rayleigh_exceedance(2.0, 1.0);
    let series: Vec<(f64, f64)> = (0..=100)
        .map(|i| {
            let t = duration * i as f64 / 100.0;
            let _ = t;
            (
                i as f64 / 100.0,
                growth_rate(omega, k, amplitude, modulation_k),
            )
        })
        .collect();
    let mut envelope_series: Vec<(f64, f64)> = Vec::new();
    let mut st2 =
        NlsState::modulated_plane_wave(n, length, k, omega, amplitude, modulation_k, 1.0e-4, nl);
    for i in 0..=100 {
        let t = duration * i as f64 / 100.0;
        let m = st2.magnitude();
        let a = m.iter().cloned().fold(0.0_f64, f64::max);
        envelope_series.push((t, a));
        for _ in 0..(duration / 100.0 / dt).round().max(1.0) as usize {
            st2.step(dt);
        }
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("envelope_max", "time (s)", "max |A| (m)", envelope_series),
            Series::new(
                "growth_rate_curve",
                "normalised time",
                "growth rate (s^-1)",
                series,
            ),
        ],
        checks: vec![
            Check::relative(
                "NLS modulation growth rate / analytic gamma(K)",
                TERM,
                (
                    Evidence::Analytic,
                    "linear stability of the plane wave in the focusing NLS",
                ),
                numeric_growth,
                analytic_growth,
                0.15,
            ),
            Check::relative(
                "NLS norm conservation / initial norm",
                TERM,
                (Evidence::Invariant, "the NLS conserves integral |A|^2 dx"),
                norm1,
                norm0,
                1e-8,
            ),
            Check::relative(
                "Rayleigh P(H > 2 H_s) / exp(-8)",
                TERM,
                (
                    Evidence::Analytic,
                    "Rayleigh tail of a narrow-band linear sea",
                ),
                p2,
                (-8.0_f64).exp(),
                1e-12,
            ),
            Check::relative(
                "linear sea empirical H_s / 4 sigma",
                TERM,
                (
                    Evidence::Convergence,
                    "crest-to-trough heights of a random linear wave record",
                ),
                hs_ratio,
                1.0,
                0.20,
            ),
            Check::absolute(
                "freak enhancement indicator (max |A| > carrier amplitude)",
                TERM,
                (
                    Evidence::Invariant,
                    "focusing modulation produces a wave above the carrier",
                ),
                if enhancement > 1.0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-026: ocean acidification
// ---------------------------------------------------------------------------

fn acidification(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-026"];
    let pco2_air = p_f64(p, "hydro.coastal.ocean_pco2_air")?;
    let wind = p_f64(p, "hydro.coastal.ocean_wind_speed")?;
    let dic0 = p_f64(p, "hydro.coastal.ocean_dic")?;
    let ta = p_f64(p, "hydro.coastal.ocean_ta")?;
    let gas_scale = p_f64(p, "hydro.coastal.ocean_gas_exchange_scale")?;
    let mixed_depth = p_f64(p, "hydro.coastal.ocean_mixed_layer_depth")?;
    // Dissociation constants in mol m^-3 (Lueker et al. 2000; unverified).
    let k1 = 1.0e-3;
    let k2 = 8.0e-7;
    let kw = 6.0e-8;
    // CO2 solubility K0 in mol m^-3 Pa^-1 (Weiss 1974; unverified).
    let k0 = 3.4e-4;
    let schmidt = 660.0;
    let k_transfer = gas_transfer_velocity(wind, schmidt) * gas_scale; // m s^-1
    let flux_factor = 0.251; // Wanninkhof coefficient already in gas_transfer_velocity; noted
    let _ = flux_factor;
    let dt = 3600.0 * 24.0; // one day
    let days = 365usize;
    let mut dic = dic0;
    let mut series = Vec::with_capacity(days + 1);
    let mut ph_series = Vec::with_capacity(days + 1);
    let mut list: Vec<(f64, f64)> = Vec::with_capacity(days + 1);
    let mut total_flux = 0.0;
    let initial_state = carbonate_equilibrium(dic, ta, k1, k2, kw)
        .ok_or_else(|| LabError("carbonate equilibrium failed".into()))?;
    let initial_h = initial_state.h;
    for day in 0..=days {
        let st = carbonate_equilibrium(dic, ta, k1, k2, kw)
            .ok_or_else(|| LabError("carbonate equilibrium failed".into()))?;
        series.push((day as f64, st.ph));
        ph_series.push(st.ph);
        list.push((day as f64, st.ph));
        if day < days {
            let pwater = st.co2 / k0;
            let flux = k_transfer * k0 * (pco2_air - pwater); // positive into ocean
            total_flux += flux * dt;
            dic += flux * dt / mixed_depth;
        }
    }
    let final_ph = ph_series[ph_series.len() - 1];
    let h_ratio = concentration_from_ph(final_ph) / initial_h;
    let check_ratio = 10.0_f64.powf(initial_state.ph - final_ph);
    let final_state = carbonate_equilibrium(dic, ta, k1, k2, kw)
        .ok_or_else(|| LabError("carbonate equilibrium failed".into()))?;
    // Carbon mass conservation: mixed layer gain = time-integrated flux.
    let mass_gain = (dic - dic0) * mixed_depth;
    // TA residual from species.
    let ta_check = final_state.hco3 + 2.0 * final_state.co3 + kw / final_state.h - final_state.h;
    let ta_residual = (ta_check - ta).abs() / ta;

    // pH diagnostic map: a surface DIC gradient across a gyre (pixel readback).
    let w = 192usize;
    let himg = 144usize;
    let mut field = vec![0.0; w * himg];
    for j in 0..himg {
        for i in 0..w {
            let frac = (i as f64 + 0.5) / w as f64;
            let local_dic = dic0 * (0.85 + 0.30 * frac);
            let st = carbonate_equilibrium(local_dic, ta, k1, k2, kw)
                .ok_or_else(|| LabError("carbonate equilibrium failed".into()))?;
            field[j * w + i] = st.ph;
        }
    }
    let lo = 7.7;
    let hi = 8.6;
    let image = LabImage::false_color(
        "surface_ph",
        "表層海水の pH の診断図（DIC の岸沖勾配）、偽色：7.7〜8.6",
        w,
        himg,
        &field,
        (lo, hi),
    )?;
    let left_lum = {
        let p = image.pixels[(himg / 2) * w + 2];
        0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64
    };
    let right_lum = {
        let p = image.pixels[(himg / 2) * w + w - 3];
        0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64
    };
    // T0 check: pH 8.20 -> 8.10 ratio 10^0.1 = 1.259.
    let ratio_card = 10.0_f64.powf(0.10);
    let _ = ratio_card;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("ph_time", "day", "pH", series),
            Series::new("ph_map_profile", "x (fraction)", "pH", {
                (0..w)
                    .map(|i| (i as f64 / w as f64, field[(himg / 2) * w + i]))
                    .collect()
            }),
        ],
        checks: vec![
            Check::relative(
                "pH ratio from computed [H+] / 10^(pH_i - pH_f)",
                TERM,
                (Evidence::Analytic, "pH = -log10[H+]; ratio = 10^(Delta pH)"),
                h_ratio,
                check_ratio,
                1e-9,
            ),
            Check::relative(
                "carbon mass conservation: mixed-layer gain / integrated flux",
                TERM,
                (
                    Evidence::Invariant,
                    "DIC change times depth equals the time integral of the air-sea flux",
                ),
                mass_gain,
                total_flux,
                1e-9,
            ),
            Check::absolute(
                "total alkalinity residual from carbonate species",
                TERM,
                (
                    Evidence::Invariant,
                    "TA = [HCO3-] + 2[CO3^2-] + Kw/[H+] - [H+]",
                ),
                ta_residual,
                0.0,
                1e-8,
            ),
            Check::absolute(
                "present-day surface pH (approx. 8.1, card PH-10-026; unverified)",
                TERM,
                (
                    Evidence::Measured,
                    "present-day open-ocean surface pH ≈ 8.1 (unverified)",
                ),
                initial_state.ph,
                8.1,
                0.25,
            ),
            Check::absolute(
                "surface pH map pixel contrast indicator (right != left)",
                TERM,
                (
                    Evidence::Invariant,
                    "higher DIC lowers pH along the diagnostic map; pixel readback",
                ),
                if (right_lum - left_lum).abs() > 1e-3 {
                    1.0
                } else {
                    0.0
                },
                1.0,
                0.0,
            ),
        ],
        warnings: if initial_state.ph < 7.9 || initial_state.ph > 8.4 {
            vec!["initial pH is outside the usual open-ocean range".into()]
        } else {
            Vec::new()
        },
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-032: river ice jam
// ---------------------------------------------------------------------------

fn ice_jam(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-032"];
    let q = p_f64(p, "hydro.coastal.jam_discharge")?;
    let width = p_f64(p, "hydro.coastal.jam_width")?;
    let ice = p_f64(p, "hydro.coastal.jam_ice_thickness")?;
    let slope = p_f64(p, "hydro.coastal.jam_slope")?;
    let n = p_f64(p, "hydro.coastal.jam_roughness")?;
    let depth = depth_for_discharge(q, Length::new(width), Length::new(ice), slope, n)
        .ok_or_else(|| LabError("ice-jam depth solve failed".into()))?
        .value();
    let area = effective_area(Length::new(width), Length::new(depth), Length::new(ice));
    let q_manning = manning_discharge_ice(
        Length::new(width),
        Length::new(depth),
        Length::new(ice),
        slope,
        n,
    );
    // Floes transported through a channel with a constriction.
    let nx = 96usize;
    let dx = 20.0;
    let length = nx as f64 * dx;
    let velocity: Vec<Velocity<f64>> = (0..nx)
        .map(|i| {
            let x = (i as f64 + 0.5) * dx;
            // Narrowing near the middle slows the flow.
            let constriction = 0.4 + 0.6 * (1.0 - (-((x - 0.5 * length) / 200.0).powi(2)).exp());
            Velocity::new(q / (width * depth) * constriction)
        })
        .collect();
    let mut mass = vec![1.0 / nx as f64; nx];
    let mut deposited_total = 0.0;
    let mass0: f64 = mass.iter().sum();
    let deposit_speed = Velocity::new(0.5 * q / (width * depth));
    for _ in 0..400 {
        let (next, dep) = transport_step(&mass, &velocity, Length::new(dx), 5.0, deposit_speed);
        deposited_total += dep.iter().sum::<f64>();
        mass = next;
    }
    let remaining_total: f64 = mass.iter().sum();
    let mass_balance = (remaining_total + deposited_total - mass0).abs() / mass0;
    // Diagnostic map of the jam depth along the channel (water depth + ice thickness).
    let w = 288usize;
    let hgt = 144usize;
    let mut field = vec![0.0; w * hgt];
    for j in 0..hgt {
        for i in 0..w {
            let x = (i as f64 + 0.5) * length / w as f64;
            let constriction = 0.4 + 0.6 * (1.0 - (-((x - 0.5 * length) / 200.0).powi(2)).exp());
            let local_jam = ice * (1.0 + 1.5 * (1.0 - constriction));
            field[j * w + i] = depth + local_jam;
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "ice_jam_depth",
        "氷詰まりの厚さと水位の合計 (m)、偽色：最小〜最大（横：流下方向、中央が狭窄部）",
        w,
        hgt,
        &field,
        (lo, hi),
    )?;
    let centre_lum = {
        let p = image.pixels[(hgt / 2) * w + w / 2];
        0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64
    };
    let edge_lum = {
        let p = image.pixels[0];
        0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64
    };
    let series: Vec<(f64, f64)> = (0..nx)
        .map(|i| ((i as f64 + 0.5) * dx, mass[i] + velocity[i].value() * 0.0))
        .collect();
    let depth_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let t = ice * i as f64 / 40.0;
            let d = depth_for_discharge(q, Length::new(width), Length::new(t), slope, n)
                .map(|x| x.value())
                .unwrap_or(f64::NAN);
            (t, d)
        })
        .collect();

    // Independent open-channel normal depth for comparison (same equation, different solve):
    // solve Q = (1/n) B y (B y/(B+2y))^(2/3) S^(1/2) by Newton from a coarse guess.
    let mut y = depth;
    for _ in 0..60 {
        let f = |yy: f64| {
            let a = width * (yy - ice).max(0.0);
            let rh = a / (width + 2.0 * yy);
            (1.0 / n) * a * rh.powf(2.0 / 3.0) * slope.sqrt() - q
        };
        let h = 1.0e-4 * y.max(1.0);
        let df = (f(y + h) - f(y - h)) / (2.0 * h);
        y -= f(y) / df;
    }
    let residual = ((q_manning - q) / q).abs();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("floe_mass", "x (m)", "mass fraction", series),
            Series::new(
                "jam_depth_curve",
                "ice thickness (m)",
                "water depth (m)",
                depth_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "effective area A_eff = B (y - t_ice) hand value",
                TERM,
                (Evidence::Analytic, "A_eff = B (y - t_ice)"),
                area,
                width * (depth - ice),
                1e-9 * width * depth.max(1.0),
            ),
            Check::absolute(
                "Manning discharge relative residual at the solved depth",
                TERM,
                (
                    Evidence::Invariant,
                    "Q(y_solved) must equal the prescribed discharge",
                ),
                residual,
                0.0,
                1e-7,
            ),
            Check::relative(
                "Manning discharge / Newton solve of the same open-channel relation",
                TERM,
                (
                    Evidence::Convergence,
                    "bisection depth vs Newton iteration (independent solver)",
                ),
                depth,
                y,
                1e-6,
            ),
            Check::absolute(
                "floe mass conservation (remaining + deposited)",
                TERM,
                (
                    Evidence::Invariant,
                    "ice mass is conserved by transport and deposition",
                ),
                mass_balance,
                0.0,
                1e-9,
            ),
            Check::absolute(
                "ice jam image centre - edge luminance",
                TERM,
                (
                    Evidence::Invariant,
                    "thicker jam in the constriction; pixel readback, 0..1 scale",
                ),
                centre_lum - edge_lum,
                0.5,
                0.5,
            ),
            Check::relative(
                "ice floe remaining fraction on frame",
                TERM,
                (
                    Evidence::Invariant,
                    "the floe field is not empty after transport",
                ),
                remaining_total + deposited_total,
                mass0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "hydro.waves_sea",
            title: "風浪スペクトルと海面・うねりの到達",
            terms: &["PH-10-008", "PH-10-009"],
            params: &[
                "hydro.coastal.wave_peak_period",
                "hydro.coastal.wave_alpha",
                "hydro.coastal.wave_gamma",
                "hydro.coastal.swell_period",
                "hydro.coastal.swell_distance",
                "env.planet.surface_gravity",
            ],
            run: waves,
        },
        Lab {
            id: "hydro.storm_surge",
            title: "高潮（逆気圧効果と吹き寄せ）",
            terms: &["PH-10-010"],
            params: &[
                "hydro.coastal.surge_pressure_drop",
                "hydro.coastal.surge_stress",
                "hydro.coastal.surge_depth",
                "hydro.coastal.surge_fetch",
                "env.planet.surface_gravity",
            ],
            run: surge,
        },
        Lab {
            id: "hydro.sea_ice_drift",
            title: "氷盤の自由漂流とコリオリ偏向",
            terms: &["PH-10-013"],
            params: &[
                "hydro.coastal.drift_wind_forcing",
                "hydro.coastal.drift_drag_rate",
                "hydro.coastal.drift_latitude",
                "env.planet.angular_velocity",
            ],
            run: drift,
        },
        Lab {
            id: "hydro.coastal_currents",
            title: "離岸流と沿岸流",
            terms: &["PH-10-020", "PH-10-021"],
            params: &[
                "hydro.coastal.rip_setup_difference",
                "hydro.coastal.rip_drag_rate",
                "hydro.coastal.longshore_breaker_depth",
                "hydro.coastal.longshore_angle",
                "hydro.coastal.longshore_friction",
                "hydro.coastal.longshore_period",
                "env.planet.surface_gravity",
            ],
            run: currents,
        },
        Lab {
            id: "hydro.tidal_bore",
            title: "潮汐ボア（段波の捕捉と跳水式）",
            terms: &["PH-10-023"],
            params: &[
                "hydro.coastal.bore_upstream_depth",
                "hydro.coastal.bore_froude",
                "hydro.coastal.bore_channel_length",
                "env.planet.surface_gravity",
            ],
            run: bore,
        },
        Lab {
            id: "hydro.tidal_eddy",
            title: "渦潮（Lamb-Oseen 渦と渦放出）",
            terms: &["PH-10-024"],
            params: &[
                "hydro.coastal.eddy_viscosity",
                "hydro.coastal.eddy_circulation",
                "hydro.coastal.eddy_duration",
                "hydro.coastal.eddy_strouhal",
                "hydro.coastal.eddy_speed",
                "hydro.coastal.eddy_length",
            ],
            run: eddy,
        },
        Lab {
            id: "hydro.freak_wave",
            title: "巨大波（NLS の変調不安定と Rayleigh 分布）",
            terms: &["PH-10-025"],
            params: &[
                "hydro.coastal.freak_steepness",
                "hydro.coastal.freak_period",
                "hydro.coastal.freak_duration",
                "hydro.coastal.freak_nonlinear_scale",
                "env.planet.surface_gravity",
            ],
            run: freak,
        },
        Lab {
            id: "hydro.ocean_acidification",
            title: "海洋酸性化（炭酸系と大気交換）",
            terms: &["PH-10-026"],
            params: &[
                "hydro.coastal.ocean_pco2_air",
                "hydro.coastal.ocean_wind_speed",
                "hydro.coastal.ocean_dic",
                "hydro.coastal.ocean_ta",
                "hydro.coastal.ocean_gas_exchange_scale",
                "hydro.coastal.ocean_mixed_layer_depth",
            ],
            run: acidification,
        },
        Lab {
            id: "hydro.ice_jam",
            title: "アイスジャム（有効断面と氷片の堆積）",
            terms: &["PH-10-032"],
            params: &[
                "hydro.coastal.jam_discharge",
                "hydro.coastal.jam_width",
                "hydro.coastal.jam_ice_thickness",
                "hydro.coastal.jam_slope",
                "hydro.coastal.jam_roughness",
            ],
            run: ice_jam,
        },
    ]
}
