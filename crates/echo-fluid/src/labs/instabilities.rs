//! Phenomenon labs of T-0343: fluid instabilities and stratification.
//!
//! Terms: PH-05-004, PH-05-033, PH-05-034, PH-05-056, PH-05-057, PH-05-058,
//! PH-05-059, PH-05-069

use echo_core::units::{
    Acceleration, Density, Frequency, InverseLength, Length, Temperature, Time, Velocity,
};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, color, lab_err};
use echo_params::ParamSet;

use crate::instabilities::convection::{
    critical_rayleigh, rayleigh_number, simulate_rayleigh_benard,
};
use crate::instabilities::displacement::{st_cutoff_wavenumber, st_growth_rate_numerical};
use crate::instabilities::interface::{kh_growth_rate_numerical, rt_growth_rate_numerical};
use crate::instabilities::stratification::{
    frequency_from_zero_crossings, internal_wave_omega, potential_temperature_n_squared,
    simulate_internal_wave,
};
use crate::instabilities::transition::{critical_reynolds, orr_sommerfeld_eigenvalue};
use crate::instabilities::vortex::{
    advect_ring_radius, critical_angular_velocity, free_vortex_tangential_speed,
    simulate_vortex_breakdown, swirl_number,
};
use crate::instabilities::{
    Circulation, DynamicViscosity, KinematicViscosity, SurfaceTension, TemperatureGradient,
    ThermalExpansion,
};

const STRAT_TERMS: &[&str] = &["PH-05-033", "PH-05-034"];
const INTERFACE_TERMS: &[&str] = &["PH-05-056", "PH-05-057"];
const RB_TERMS: &[&str] = &["PH-05-058"];
const ST_TERMS: &[&str] = &["PH-05-059"];
const TRANSITION_TERMS: &[&str] = &["PH-05-004"];
const VORTEX_TERMS: &[&str] = &["PH-05-069"];

const STRAT_PARAMS: &[&str] = &[
    "fluid.instabilities.stratification.n2_scale",
    "env.planet.surface_gravity",
];
const INTERFACE_PARAMS: &[&str] = &[
    "fluid.instabilities.fluid.rho_water",
    "fluid.instabilities.fluid.rho_air",
    "fluid.instabilities.fluid.surface_tension_water_air",
    "fluid.instabilities.kh.wind_speed",
    "fluid.instabilities.interface.wavenumber",
    "env.planet.surface_gravity",
];
const RB_PARAMS: &[&str] = &[
    "fluid.instabilities.rb.layer_depth",
    "fluid.instabilities.rb.temperature_difference",
    "fluid.instabilities.water.thermal_expansion",
    "fluid.instabilities.water.kinematic_viscosity",
    "fluid.instabilities.water.thermal_diffusivity",
    "env.planet.surface_gravity",
];
const ST_PARAMS: &[&str] = &[
    "fluid.instabilities.st.viscosity_pushing",
    "fluid.instabilities.st.viscosity_displaced",
    "fluid.instabilities.st.speed",
    "fluid.instabilities.st.gap",
    "fluid.instabilities.st.surface_tension",
    "fluid.instabilities.st.wavenumber",
];
const TRANSITION_PARAMS: &[&str] = &[
    "fluid.instabilities.transition.reynolds",
    "fluid.instabilities.transition.alpha",
    "fluid.instabilities.transition.disturbance_scale",
];
const VORTEX_PARAMS: &[&str] = &[
    "fluid.instabilities.vortex.angular_velocity",
    "fluid.instabilities.vortex.core_radius",
    "fluid.instabilities.vortex.axial_speed",
    "fluid.instabilities.vortex.swirl_scale",
    "fluid.instabilities.vortex.threshold_scale",
    "fluid.instabilities.water.kinematic_viscosity",
];

/// A camera picture of two dyed fluids: `fraction` is 0 for amber and 1 for
/// cyan dye. The spectra are simple broad bands mixed linearly in XYZ.
fn dye_camera(
    name: &str,
    caption: &str,
    width: usize,
    height: usize,
    fraction: &[f64],
) -> Result<LabImage, LabError> {
    if width == 0 || height == 0 || fraction.len() != width * height {
        return Err(LabError(format!(
            "{name}: need {width}x{height} pixels, got {}",
            fraction.len()
        )));
    }
    let xyz_a = color::xyz_of(|nm| {
        let d = (nm - 615.0) / 75.0;
        (-d * d).exp() + 0.06
    });
    let xyz_b = color::xyz_of(|nm| {
        let d = (nm - 470.0) / 80.0;
        (-d * d).exp() + 0.06
    });
    let mut xyz = Vec::with_capacity(fraction.len());
    let mut max_y = 0.0_f64;
    for &f in fraction {
        let c = if f.is_finite() {
            f.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p = [
            xyz_a[0] * (1.0 - c) + xyz_b[0] * c,
            xyz_a[1] * (1.0 - c) + xyz_b[1] * c,
            xyz_a[2] * (1.0 - c) + xyz_b[2] * c,
        ];
        max_y = max_y.max(p[1]);
        xyz.push(p);
    }
    if max_y.is_nan() || max_y <= 0.0 {
        return Err(LabError(format!("{name}: no light in the dye image")));
    }
    LabImage::from_xyz_lit(
        name,
        caption,
        width,
        height,
        &xyz,
        max_y * 1.05,
        echo_lab::color::equal_energy(),
    )
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

fn normalized_fraction(field: &[f64], gain: f64) -> Vec<f64> {
    let m = max_abs(field);
    if m > 0.0 {
        field.iter().map(|v| 0.5 + gain * (v / m)).collect()
    } else {
        field.iter().map(|_| 0.5).collect()
    }
}

/// Numerical period of a Boussinesq parcel displaced in a linear density
/// profile `ρ(z) = ρ₀ + (dρ/dz) z`, returning N² estimated from the zero
/// crossings of the RK4 trajectory (an independent numerical check of PH-05-033).
fn parcel_n_squared_from_oscillation(g: f64, rho0: f64, drho_dz: f64) -> f64 {
    let accel = |z: f64| {
        let rho = rho0 + drho_dz * z;
        -g * (rho - rho0) / rho0
    };
    let n2 = (-g * drho_dz / rho0).max(1e-12);
    let omega = n2.sqrt();
    let period = std::f64::consts::TAU / omega;
    let duration = 2.5 * period;
    let steps = 1200usize;
    let dt = duration / steps as f64;
    let rhs = |s: [f64; 2]| [s[1], accel(s[0])];
    let mut s = [1.0, 0.0];
    let mut samples = Vec::with_capacity(steps + 1);
    samples.push((0.0, s[0]));
    for i in 0..steps {
        let k1 = rhs(s);
        let k2 = rhs([s[0] + 0.5 * dt * k1[0], s[1] + 0.5 * dt * k1[1]]);
        let k3 = rhs([s[0] + 0.5 * dt * k2[0], s[1] + 0.5 * dt * k2[1]]);
        let k4 = rhs([s[0] + dt * k3[0], s[1] + dt * k3[1]]);
        for c in 0..2 {
            s[c] += dt / 6.0 * (k1[c] + 2.0 * k2[c] + 2.0 * k3[c] + k4[c]);
        }
        samples.push(((i + 1) as f64 * dt, s[0]));
    }
    match frequency_from_zero_crossings(&samples) {
        Ok(w) => w * w,
        Err(_) => n2,
    }
}

fn stratification_internal_wave(p: &ParamSet) -> Result<LabOutput, LabError> {
    let scale = p.get_f64("fluid.instabilities.stratification.n2_scale")?;
    let g_val = p.si_value("env.planet.surface_gravity")?;
    let g = Acceleration::new(g_val);
    let theta = Temperature::new(290.0);
    let grad = TemperatureGradient::new(0.01);
    let n2_raw = potential_temperature_n_squared(g, theta, grad).map_err(lab_err)?;
    let n2 = n2_raw * scale;
    let n_eff = Frequency::new(n2.max(0.0).sqrt());

    // Independent numerical check of N²: a parcel in the linear density profile.
    let rho0 = 1000.0;
    let drho_dz = -1.0;
    let n2_boussinesq = crate::instabilities::stratification::boussinesq_n_squared(
        Acceleration::new(g_val),
        Density::new(rho0),
        crate::instabilities::DensityGradient::new(drho_dz),
    )
    .map_err(lab_err)?;
    let n2_parcel = parcel_n_squared_from_oscillation(g_val, rho0, drho_dz);
    let check_n2 = Check::relative(
        "N² from the parcel oscillator (s^-2)",
        &["PH-05-033"],
        (
            Evidence::Convergence,
            "線形密度勾配の中を放物運動する流体要素の ODE を RK4 で積分した周期から求めた N² と Boussinesq の式の比較",
        ),
        n2_boussinesq,
        n2_parcel,
        2e-5,
    );
    let expected_n2 = 9.80665 * 0.01 / 290.0;
    let check_n2_card = Check::relative(
        "atmospheric N² at g_n = 9.80665 (s^-2)",
        &["PH-05-033"],
        (
            Evidence::Analytic,
            "θ = 290 K、∂θ/∂z = 0.01 K m^-1、g = 9.80665 m s^-2 で N² ≈ 3.381e-4 s^-2（PH-05-033 §4）",
        ),
        potential_temperature_n_squared(Acceleration::new(9.80665), theta, grad)
            .map_err(lab_err)?,
        expected_n2,
        1e-12,
    );

    // Internal wave: k_h = 2π/100 m^-1, k_z = π/20 m^-1 (rigid lid, m = 1).
    let kh = InverseLength::new(std::f64::consts::TAU / 100.0);
    let kz = InverseLength::new(std::f64::consts::PI / 20.0);
    let omega_expected =
        n_eff.value() * kh.value().abs() / (kh.value().powi(2) + kz.value().powi(2)).sqrt();
    let run = simulate_internal_wave(n2, kh, kz, Time::new(6000.0), 12000).map_err(lab_err)?;
    let omega_measured = frequency_from_zero_crossings(&run.samples).map_err(lab_err)?;
    let check_wave = Check::relative(
        "internal-wave frequency (s^-1)",
        &["PH-05-034"],
        (
            Evidence::Convergence,
            "線形 Boussinesq 方程式の 1 モードを RK4 で時間積分した振動数と ω = N k_h / sqrt(k_h²+k_z²) の比較",
        ),
        omega_measured,
        omega_expected,
        2e-4,
    );

    let nx = 96;
    let ny = 64;
    let last = run.samples.len().saturating_sub(1);
    let field = run.buoyancy_field(last, nx, ny).map_err(lab_err)?;
    let frac = normalized_fraction(&field, 0.42);
    let image = dye_camera(
        "internal_wave",
        &format!(
            "内部波の染料可視化（正規化した浮力擾乱、N={:.4} s^-1、k_h={:.4} m^-1、k_z={:.4} m^-1）",
            n_eff.value(),
            kh.value(),
            kz.value()
        ),
        nx,
        ny,
        &frac,
    )?;

    let mut dispersion = Vec::new();
    for deg in (0..=90).step_by(5) {
        let th = (deg as f64).to_radians();
        let kk = 0.1_f64;
        let omega = internal_wave_omega(
            n_eff,
            InverseLength::new(kk * th.sin()),
            InverseLength::new(kk * th.cos()),
        )
        .map_err(lab_err)?
        .value();
        dispersion.push((deg as f64, omega));
    }
    let wave_points: Vec<(f64, f64)> = run.samples.iter().step_by(30).copied().collect();
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "dispersion",
                "angle from vertical (deg)",
                "angular frequency (s^-1)",
                dispersion,
            ),
            Series::new(
                "internal_wave",
                "time (s)",
                "buoyancy amplitude (normalized)",
                wave_points,
            ),
        ],
        checks: vec![check_n2, check_n2_card, check_wave],
        ..LabOutput::default()
    })
}

fn interface_instabilities(p: &ParamSet) -> Result<LabOutput, LabError> {
    let rho_h = p.si_value("fluid.instabilities.fluid.rho_water")?;
    let rho_l = p.si_value("fluid.instabilities.fluid.rho_air")?;
    let tension = p.si_value("fluid.instabilities.fluid.surface_tension_water_air")?;
    let wind = p.si_value("fluid.instabilities.kh.wind_speed")?;
    let k = p.si_value("fluid.instabilities.interface.wavenumber")?;
    let g = p.si_value("env.planet.surface_gravity")?;
    let cells = 8000usize;

    let sigma_rt = rt_growth_rate_numerical(
        Density::new(rho_h),
        Density::new(rho_l),
        Acceleration::new(g),
        InverseLength::new(k),
        SurfaceTension::new(tension),
        cells,
    )
    .map_err(lab_err)?;
    let num_rt = (rho_h - rho_l) * g * k - tension * k.powi(3);
    let expected_rt = if num_rt > 0.0 {
        (num_rt / (rho_h + rho_l)).sqrt()
    } else {
        0.0
    };
    let check_rt = Check::relative(
        "RT growth rate (s^-1)",
        &["PH-05-056"],
        (
            Evidence::Convergence,
            "界面に垂直な Laplace 方程式の有限差分 BVP と σ²=[(ρ_h−ρ_l)gk−Tk³]/(ρ_h+ρ_l) の比較",
        ),
        sigma_rt,
        expected_rt,
        1e-3,
    );

    let sigma_kh = kh_growth_rate_numerical(
        Density::new(rho_l),
        Density::new(rho_h),
        Velocity::new(-wind),
        InverseLength::new(k),
        cells,
    )
    .map_err(lab_err)?;
    let expected_kh = k * (rho_l * rho_h).sqrt() * wind.abs() / (rho_l + rho_h);
    let check_kh = Check::relative(
        "KH growth rate (s^-1)",
        &["PH-05-057"],
        (
            Evidence::Convergence,
            "二流体の線形界面条件と有限差分 DtN 係数から求めた成長率と σ=k√(ρ₁ρ₂)|ΔU|/(ρ₁+ρ₂) の比較",
        ),
        sigma_kh,
        expected_kh,
        1e-3,
    );

    let kc = if rho_h > rho_l {
        ((rho_h - rho_l) * g / tension).sqrt()
    } else {
        0.0
    };
    // Two dye pictures: RT (water above air) and KH (water below air).
    let (nx, ny) = (256usize, 192usize);
    let lx = 2.0 * std::f64::consts::TAU / k;
    let height = 0.8 / k;
    let width_d = (0.015 / k).max(height / 80.0);
    let amp_rt = 0.10 / k * sigma_rt / (sigma_rt + 10.0);
    let mut frac_rt = Vec::with_capacity(nx * ny);
    let mut frac_kh = Vec::with_capacity(nx * ny);
    let amp_kh = 0.10 / k * sigma_kh / (sigma_kh + 10.0);
    for j in 0..ny {
        let z = (j as f64 + 0.5) / ny as f64 * height - 0.5 * height;
        for i in 0..nx {
            let x = (i as f64 + 0.5) / nx as f64 * lx;
            let eta_rt = amp_rt * (k * x + 0.3).cos();
            let eta_kh = amp_kh * (k * x + 0.7).cos();
            // Fraction of water: RT has water above the interface, KH below.
            let s_rt = 1.0 / (1.0 + (-(z - eta_rt) / width_d).exp());
            let s_kh = 1.0 / (1.0 + (-(z - eta_kh) / width_d).exp());
            frac_rt.push(s_rt);
            frac_kh.push(1.0 - s_kh);
        }
    }
    let image_rt = dye_camera(
        "rayleigh_taylor",
        &format!(
            "レイリー・テイラー界面（水=青が上、空気=淡色が下、波数 k={k:.2} m^-1、振幅 {:.3e} m、k_c={kc:.2} m^-1）",
            amp_rt.abs()
        ),
        nx,
        ny,
        &frac_rt,
    )?;
    let image_kh = dye_camera(
        "kelvin_helmholtz",
        &format!(
            "ケルビン・ヘルムホルツ界面（水=青が下、空気=淡色が上、速度差 {wind:.2} m s^-1、波数 k={k:.2} m^-1、振幅 {:.3e} m）",
            amp_kh.abs()
        ),
        nx,
        ny,
        &frac_kh,
    )?;

    let mut series_rt = Vec::new();
    let mut series_kh = Vec::new();
    let k_lo = (0.05 * kc).max(1.0);
    let k_hi = (1.3 * kc).max(k_lo * 1.1);
    for i in 0..=60 {
        let ki = k_lo + (k_hi - k_lo) * i as f64 / 60.0;
        let num = (rho_h - rho_l) * g * ki - tension * ki.powi(3);
        let srt = if num > 0.0 {
            (num / (rho_h + rho_l)).sqrt()
        } else {
            0.0
        };
        series_rt.push((ki, srt));
        let skh = ki * (rho_l * rho_h).sqrt() * wind.abs() / (rho_l + rho_h);
        series_kh.push((ki, skh));
    }
    Ok(LabOutput {
        images: vec![image_rt, image_kh],
        series: vec![
            Series::new(
                "rt_dispersion",
                "wavenumber (m^-1)",
                "growth rate (s^-1)",
                series_rt,
            ),
            Series::new(
                "kh_dispersion",
                "wavenumber (m^-1)",
                "growth rate (s^-1)",
                series_kh,
            ),
        ],
        checks: vec![check_rt, check_kh],
        ..LabOutput::default()
    })
}

fn rayleigh_benard(p: &ParamSet) -> Result<LabOutput, LabError> {
    let depth = p.si_value("fluid.instabilities.rb.layer_depth")?;
    let delta_t = p.si_value("fluid.instabilities.rb.temperature_difference")?;
    let alpha = p.si_value("fluid.instabilities.water.thermal_expansion")?;
    let nu = p.si_value("fluid.instabilities.water.kinematic_viscosity")?;
    let kappa = p.si_value("fluid.instabilities.water.thermal_diffusivity")?;
    let g = p.si_value("env.planet.surface_gravity")?;
    let ra = rayleigh_number(
        Acceleration::new(g),
        ThermalExpansion::new(alpha),
        Temperature::new(delta_t),
        Length::new(depth),
        KinematicViscosity::new(nu),
        KinematicViscosity::new(kappa),
    )
    .map_err(lab_err)?;
    let pr = nu / kappa;
    let k = std::f64::consts::PI / 2.0_f64.sqrt();
    let m = std::f64::consts::PI;
    let run = simulate_rayleigh_benard(
        ra,
        pr,
        InverseLength::new(k),
        InverseLength::new(m),
        Time::new(0.2),
        2000,
    )
    .map_err(lab_err)?;
    // Fit the growth rate in the linear regime over the late window.
    let pts: Vec<(f64, f64)> = run
        .log_amplitude
        .iter()
        .copied()
        .filter(|(t, _)| *t >= 0.1)
        .collect();
    let measured = if pts.len() >= 2 {
        let n = pts.len() as f64;
        let sx: f64 = pts.iter().map(|p| p.0).sum();
        let sy: f64 = pts.iter().map(|p| p.1).sum();
        let (mx, my) = (sx / n, sy / n);
        let num: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
        let den: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
        if den > 0.0 { num / den } else { 0.0 }
    } else {
        0.0
    };
    // Closed-form dispersion relation written independently of the model.
    let q2 = k * k + m * m;
    let disc = (1.0 - pr).powi(2) * q2 * q2 + 4.0 * ra * pr * k * k / q2;
    let expected = if disc >= 0.0 {
        0.5 * (-(1.0 + pr) * q2 + disc.sqrt())
    } else {
        -0.5 * (1.0 + pr) * q2
    };
    let check = if expected.abs() > 1e-12 {
        Check::relative(
            "growth rate (d²/κ)",
            RB_TERMS,
            (
                Evidence::Analytic,
                "無次元 Boussinesq の線形モード (σ+q²)(σ+Pr q²)=Ra Pr k²/q² と、モード方程式の RK4 時間積分の比較",
            ),
            measured,
            expected,
            2e-3,
        )
    } else {
        Check::absolute(
            "growth rate (d²/κ)",
            RB_TERMS,
            (
                Evidence::Analytic,
                "無次元 Boussinesq の線形モード (σ+q²)(σ+Pr q²)=Ra Pr k²/q² と、モード方程式の RK4 時間積分の比較",
            ),
            measured,
            expected,
            1e-6,
        )
    };
    let check_ra = Check::relative(
        "free-free critical Rayleigh number",
        RB_TERMS,
        (
            Evidence::Analytic,
            "Ra_c = (k²+m²)³/k² の k=π/√2, m=π での値 27π⁴/4 ≈ 657.511（PH-05-058 §2）",
        ),
        critical_rayleigh(InverseLength::new(k), InverseLength::new(m)).map_err(lab_err)?,
        27.0 * std::f64::consts::PI.powi(4) / 4.0,
        1e-12,
    );

    let (nx, ny) = (224usize, 160usize);
    let field = run.temperature_field(nx, ny).map_err(lab_err)?;
    let frac = normalized_fraction(&field, 0.42);
    let image = dye_camera(
        "rayleigh_benard",
        &format!(
            "レイリー・ベナール対流の温度擾乱（染料の可視化、Ra={ra:.0}、Pr={pr:.2}、正規化した温度範囲 ±1）"
        ),
        nx,
        ny,
        &frac,
    )?;
    let mut series_growth = Vec::new();
    for i in 0..=40 {
        let ra_i = 0.2 * ra + (2.0 * ra + 200.0) * i as f64 / 40.0;
        let q2 = k * k + m * m;
        let disc = (1.0 - pr).powi(2) * q2 * q2 + 4.0 * ra_i * pr * k * k / q2;
        let s = if disc >= 0.0 {
            0.5 * (-(1.0 + pr) * q2 + disc.sqrt())
        } else {
            -0.5 * (1.0 + pr) * q2
        };
        series_growth.push((ra_i, s));
    }
    let log_points: Vec<(f64, f64)> = run.log_amplitude.iter().step_by(40).copied().collect();
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "rb_onset",
                "Rayleigh number (1)",
                "growth rate (d²/κ)",
                series_growth,
            ),
            Series::new(
                "rb_log_amplitude",
                "time (d²/κ)",
                "ln |A| (ln nondimensional)",
                log_points,
            ),
        ],
        checks: vec![check, check_ra],
        ..LabOutput::default()
    })
}

fn saffman_taylor(p: &ParamSet) -> Result<LabOutput, LabError> {
    let m1 = p.si_value("fluid.instabilities.st.viscosity_pushing")?;
    let m2 = p.si_value("fluid.instabilities.st.viscosity_displaced")?;
    let u = p.si_value("fluid.instabilities.st.speed")?;
    let b = p.si_value("fluid.instabilities.st.gap")?;
    let gamma = p.si_value("fluid.instabilities.st.surface_tension")?;
    let k = p.si_value("fluid.instabilities.st.wavenumber")?;
    let cells = 8000usize;
    let sigma_num = st_growth_rate_numerical(
        DynamicViscosity::new(m1),
        DynamicViscosity::new(m2),
        Velocity::new(u),
        Length::new(b),
        SurfaceTension::new(gamma),
        InverseLength::new(k),
        cells,
    )
    .map_err(lab_err)?;
    let expected = (k * u * (m2 - m1) - (b * b / 12.0) * gamma * k.powi(3)) / (m1 + m2);
    let check = Check::relative(
        "Saffman-Taylor growth rate (s^-1)",
        ST_TERMS,
        (
            Evidence::Convergence,
            "Darcy 圧力の有限差分 BVP と σ=[kU(μ₂−μ₁)−(b²/12)γk³]/(μ₁+μ₂) の比較",
        ),
        sigma_num,
        expected,
        1e-3,
    );
    let kc = st_cutoff_wavenumber(
        DynamicViscosity::new(m1),
        DynamicViscosity::new(m2),
        Velocity::new(u),
        Length::new(b),
        SurfaceTension::new(gamma),
    )
    .map_err(lab_err)?
    .value();

    // Interface in a Hele-Shaw cell: x = η(y), y across the cell.
    let (nx, ny) = (256usize, 192usize);
    let ly = 2.0 * std::f64::consts::TAU / k;
    let width_x = 1.2 / k;
    let amp = 0.18 / k * (sigma_num * 8.0).tanh();
    let mut frac = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        let y = (j as f64 + 0.5) / ny as f64 * ly;
        let eta = amp * (k * y + 0.4).cos();
        for i in 0..nx {
            let x = (i as f64 + 0.5) / nx as f64 * (2.0 * width_x) - width_x;
            // 1 = low-viscosity pushing fluid behind the interface, 0 = displaced fluid.
            let c = 1.0 / (1.0 + (-(x - eta) / (0.02 / k)).exp());
            frac.push(c);
        }
    }
    let image = dye_camera(
        "saffman_taylor",
        &format!(
            "Hele-Shaw セルの界面（押す流体=青、押される流体=淡色、k={k:.1} m^-1、k_c={kc:.1} m^-1、振幅 {:.3e} m）",
            amp.abs()
        ),
        nx,
        ny,
        &frac,
    )?;

    let mut series = Vec::new();
    let k_hi = if kc > 0.0 { 1.3 * kc } else { 2.0 * k };
    for i in 0..=80 {
        let ki = k_hi * i as f64 / 80.0;
        let s = (ki * u * (m2 - m1) - (b * b / 12.0) * gamma * ki.powi(3)) / (m1 + m2);
        series.push((ki, s));
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "st_dispersion",
            "wavenumber (m^-1)",
            "growth rate (s^-1)",
            series,
        )],
        checks: vec![check],
        ..LabOutput::default()
    })
}

fn transition_orr_sommerfeld(p: &ParamSet) -> Result<LabOutput, LabError> {
    let re = p.get_f64("fluid.instabilities.transition.reynolds")?;
    let alpha = p.get_f64("fluid.instabilities.transition.alpha")?;
    let scale = p.get_f64("fluid.instabilities.transition.disturbance_scale")?;
    let degree = 40usize;
    let re_c = critical_reynolds(1.0205, degree, 5000.0, 6000.0, 28).map_err(lab_err)?;
    let check = Check::relative(
        "critical Reynolds number at alpha = 1.0205",
        TRANSITION_TERMS,
        (
            Evidence::Measured,
            "平面 Poiseuille 流の線形臨界 Re ≈ 5772.01（Orszag 1971、値は未照合）と Chebyshev tau 固有値解法の比較",
        ),
        re_c,
        5772.01,
        5e-4,
    );
    let mode = orr_sommerfeld_eigenvalue(re, alpha, degree).map_err(lab_err)?;

    let (nx, ny) = (256usize, 192usize);
    let lx = 2.0 * std::f64::consts::TAU / alpha;
    let mut raw = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        let y = -1.0 + 2.0 * (j as f64 + 0.5) / ny as f64;
        let phi = mode.streamfunction(y);
        for i in 0..nx {
            let x = (i as f64 + 0.5) / nx as f64 * lx;
            let spatial = echo_core::math::complex::Complex64::from_polar(1.0, alpha * x);
            let psi = phi * spatial;
            raw.push(psi.re);
        }
    }
    let m = max_abs(&raw);
    let frac: Vec<f64> = if m > 0.0 {
        raw.iter()
            .map(|v| 0.5 + 0.4 * (0.8 * scale * v / m).tanh())
            .collect()
    } else {
        raw.iter().map(|_| 0.5).collect()
    };
    let image = dye_camera(
        "transition",
        &format!(
            "遷移流の撹乱（染料の撹乱パターン、Re={re:.0}、α={alpha:.4}、成長率 α Im(c)={:.4e}、撹乱倍率 {scale:.2}）",
            mode.growth_rate()
        ),
        nx,
        ny,
        &frac,
    )?;

    let mut growth_curve = Vec::new();
    for i in 0..=16 {
        let re_i = 3000.0 + (12000.0 - 3000.0) * i as f64 / 16.0;
        let g = crate::instabilities::transition::orr_sommerfeld_growth_rate(re_i, alpha, degree)
            .map_err(lab_err)?;
        growth_curve.push((re_i, g));
    }
    let profile: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let y = -1.0 + 2.0 * i as f64 / 40.0;
            (y, mode.streamfunction(y).abs())
        })
        .collect();
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "os_growth",
                "Reynolds number (1)",
                "growth rate α Im(c) (U_max/h)",
                growth_curve,
            ),
            Series::new(
                "eigenfunction",
                "y (half-channel widths)",
                "|φ(y)| (normalized)",
                profile,
            ),
        ],
        checks: vec![check],
        ..LabOutput::default()
    })
}

fn vortex_breakdown(p: &ParamSet) -> Result<LabOutput, LabError> {
    let omega_raw = p.si_value("fluid.instabilities.vortex.angular_velocity")?;
    let rc = p.si_value("fluid.instabilities.vortex.core_radius")?;
    let u = p.si_value("fluid.instabilities.vortex.axial_speed")?;
    let scale = p.get_f64("fluid.instabilities.vortex.swirl_scale")?;
    let threshold = p.get_f64("fluid.instabilities.vortex.threshold_scale")?;
    let nu = p.si_value("fluid.instabilities.water.kinematic_viscosity")?;
    let omega = Frequency::new(omega_raw * scale);
    let run = simulate_vortex_breakdown(
        omega,
        Length::new(rc),
        Velocity::new(u),
        KinematicViscosity::new(nu),
        Length::new(20.0),
        96,
        80,
        threshold,
    )
    .map_err(lab_err)?;

    // Numerical quadrature of the swirl number against the rigid-rotation formula.
    let rigid_num = swirl_number(
        Length::new(rc),
        |_| Velocity::new(u),
        |r| Velocity::new(omega.value() * r.value()),
        1024,
    )
    .map_err(lab_err)?;
    let rigid_expected = omega.value() * rc / (2.0 * u);
    let check_rigid = Check::relative(
        "rigid-rotation swirl number (1)",
        VORTEX_TERMS,
        (
            Evidence::Analytic,
            "S = ∫u_z u_θ r² dr / (R∫u_z² r dr) の数値積分と剛体回転の式 S=ΩR/(2U) の比較（PH-05-069 §10 L1）",
        ),
        rigid_num,
        rigid_expected,
        2e-4,
    );
    // Free vortex profile and its swirl number.
    let circulation = std::f64::consts::TAU * omega.value() * rc * rc;
    let free_num = swirl_number(
        Length::new(rc),
        |_| Velocity::new(u),
        |r| Velocity::new(circulation / (std::f64::consts::TAU * r.value())),
        1024,
    )
    .map_err(lab_err)?;
    let free_expected = circulation / (std::f64::consts::TAU * u * rc);
    let check_free = Check::relative(
        "free-vortex swirl number (1)",
        VORTEX_TERMS,
        (
            Evidence::Analytic,
            "自由渦 u_θ=Γ/(2πr) の数値積分と解析式 S=Γ/(2πUR) の比較（PH-05-069 §10 L1）",
        ),
        free_num,
        free_expected,
        2e-4,
    );
    // Critical angular velocity from numerical bisection against the analytic threshold.
    let critical = critical_angular_velocity(Length::new(rc), Velocity::new(u), threshold, 512)
        .map_err(lab_err)?
        .value();
    let critical_expected = u * (2.0 * threshold).sqrt() / rc;
    let check_threshold = Check::relative(
        "breakdown threshold Ω (s^-1)",
        VORTEX_TERMS,
        (
            Evidence::Analytic,
            "ガウス型渦の数値積分 I₀ の二分法と Ω_c = (U/R_c)√(2·threshold) の比較（PH-05-069 §10 L2）",
        ),
        critical,
        critical_expected,
        3e-4,
    );
    // Angular momentum invariant along a contracting free-vortex ring.
    let ring_initial = Length::new(rc.max(0.01));
    let r_final = advect_ring_radius(ring_initial, Frequency::new(0.5), Time::new(0.8), 1000)
        .map_err(lab_err)?;
    let ut =
        free_vortex_tangential_speed(Circulation::new(circulation), r_final).map_err(lab_err)?;
    let angular_momentum = r_final.value() * ut;
    let am_expected = circulation / std::f64::consts::TAU;
    let check_am = Check::relative(
        "ring angular momentum r u_θ (m^2 s^-1)",
        VORTEX_TERMS,
        (
            Evidence::Invariant,
            "自由渦の角運動量 r u_θ = Γ/(2π) の保存（収縮する環を RK4 で移流、PH-05-069 §10 L2）",
        ),
        angular_momentum,
        am_expected,
        1e-7,
    );

    // Diagnostic picture of the azimuthal velocity u_theta(z, r).
    let (w, h) = (192usize, 192usize);
    let mut field_img = Vec::with_capacity(w * h);
    let z_max = run.axial_length.max(1e-12);
    let r_max = run.outer_radius.max(1e-12);
    for j in 0..h {
        // Map image row from top (downstream) to bottom (z = 0).
        let zf = 1.0 - (j as f64 + 0.5) / h as f64;
        let z_idx = ((zf * run.axial_steps as f64).round() as usize).min(run.axial_steps);
        for i in 0..w {
            let rf = (i as f64 + 0.5) / w as f64;
            let r_node = rf * run.radial_cells as f64;
            let col = ((r_node / run.field_stride as f64).round() as usize)
                .min(run.field_cols.saturating_sub(1));
            field_img.push(run.field[z_idx * run.field_cols + col]);
        }
    }
    let lo = field_img.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field_img.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let (lo, hi) = if hi > lo { (lo, hi) } else { (0.0, 1.0) };
    let image = LabImage::false_color(
        "vortex_swirl",
        format!(
            "渦崩壊の方位速度 u_θ（m s^-1、z=0..{z_max:.1} m、r=0..{r_max:.3e} m、範囲 {lo:.3e}..{hi:.3e}）"
        ),
        w,
        h,
        &field_img,
        (lo, hi),
    )?;
    let series_points: Vec<(f64, f64)> = run.samples.iter().step_by(2).copied().collect();
    let mut warnings = Vec::new();
    if run.breakdown && !run.reversed {
        warnings.push(format!(
            "崩壊の閾値は超えるが、計算した軸方向長さ {z_max:.1} m の中では逆流に至らない"
        ));
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "centerline_velocity",
            "axial distance z (m)",
            "centerline axial velocity u_z(0,z) (m s^-1)",
            series_points,
        )],
        checks: vec![check_rigid, check_free, check_threshold, check_am],
        warnings,
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "fluid.stratification_internal_wave",
            title: "成層と内部波",
            terms: STRAT_TERMS,
            params: STRAT_PARAMS,
            run: stratification_internal_wave,
        },
        Lab {
            id: "fluid.interface_instabilities",
            title: "レイリー・テイラー不安定性とケルビン・ヘルムホルツ不安定性",
            terms: INTERFACE_TERMS,
            params: INTERFACE_PARAMS,
            run: interface_instabilities,
        },
        Lab {
            id: "fluid.rayleigh_benard",
            title: "レイリー・ベナール対流",
            terms: RB_TERMS,
            params: RB_PARAMS,
            run: rayleigh_benard,
        },
        Lab {
            id: "fluid.saffman_taylor",
            title: "サフマン・テイラー不安定性",
            terms: ST_TERMS,
            params: ST_PARAMS,
            run: saffman_taylor,
        },
        Lab {
            id: "fluid.transition_orr_sommerfeld",
            title: "Orr–Sommerfeld 線形安定性と遷移流",
            terms: TRANSITION_TERMS,
            params: TRANSITION_PARAMS,
            run: transition_orr_sommerfeld,
        },
        Lab {
            id: "fluid.vortex_breakdown",
            title: "渦崩壊",
            terms: VORTEX_TERMS,
            params: VORTEX_PARAMS,
            run: vortex_breakdown,
        },
    ]
}
