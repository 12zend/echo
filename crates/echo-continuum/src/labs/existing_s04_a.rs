//! Labs of T-0421: elasticity, plasticity, viscoelasticity, fracture, buckling,
//! corrosion, peeling, surface tension and capillarity.
//!
//! Terms: PH-04-001, PH-04-002, PH-04-003, PH-04-004, PH-04-005, PH-04-006,
//! PH-04-007, PH-04-008, PH-04-010, PH-04-011, PH-04-012, PH-04-013, PH-04-016,
//! PH-04-018, PH-04-019, PH-04-020

use std::f64::consts::{FRAC_PI_2, PI};

use echo_core::units::{
    Acceleration, Density, Dimensionless, Force, InverseLength, Length, Pressure, Time, Volume,
};
use echo_fluid::capillary::washburn::DynamicViscosity;
use echo_fluid::capillary::{Liquid, SurfaceTension, sessile, wall, washburn};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::elastic::{
    BeamSection, EndCondition, cantilever_timoshenko_deflection, elastica_shape,
    euler_buckling_load, pinned_elastica_from_load, solve_cantilever_beam,
};
use crate::inelastic::SymTensor;
use crate::inelastic::beam::FiberBeam;
use crate::inelastic::fracture::{
    ParisCoefficient, SnCurve, StressIntensity, center_crack_k, critical_stress,
    energy_release_rate, is_brittle_fracture, miner_damage, paris_cycles, paris_cycles_closed_form,
};
use crate::inelastic::plasticity::{IsotropicHardening, J2Model};
use crate::inelastic::viscoelasticity::{PronyBranch, ViscoelasticModel};

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

fn white_y() -> f64 {
    xyz_of(|_| 1.0)[1]
}

fn luminance(p: [f32; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

fn bisect<F: Fn(f64) -> f64>(f: F, mut lo: f64, mut hi: f64, tol: f64) -> Result<f64, LabError> {
    let mut flo = f(lo);
    let fhi = f(hi);
    if flo == 0.0 {
        return Ok(lo);
    }
    if fhi == 0.0 || flo.signum() == fhi.signum() {
        return Err(LabError("bisection has no sign change".into()));
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if fm == 0.0 || (hi - lo) <= tol * mid.abs().max(1.0) {
            return Ok(mid);
        }
        if fm.signum() == flo.signum() {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

// ---------------------------------------------------------------------------
// PH-04-001 elastic deformation
// ---------------------------------------------------------------------------

fn elastic_beam_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-001"];
    let e_scale = p.si_value("continuum.elastic.modulus.scale")?;
    let f_scale = p.si_value("continuum.elastic.load.scale")?;
    let e = 200.0e9 * e_scale;
    let nu = 0.3;
    let (b, h, l) = (0.05, 0.1, 2.0);
    let f = 500.0 * f_scale;
    let section = BeamSection::rectangular(Pressure::new(e), nu, Length::new(b), Length::new(h))
        .map_err(lab_err)?;
    let sol = solve_cantilever_beam(&section, Length::new(l), 8, Force::new(f)).map_err(lab_err)?;
    let tip = sol.deflection[8].value();
    let ei = e * b * h * h * h / 12.0;
    // Independent Simpson quadrature of the Euler–Bernoulli tip deflection
    // delta = integral_0^L (L-x) M(x)/(EI) dx with M(x) = F (L-x).
    let n = 400usize;
    let dx = l / n as f64;
    let moment = |x: f64| f * (l - x);
    let integrand = |x: f64| (l - x) * moment(x) / ei;
    let mut sum = integrand(0.0) + integrand(l);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * integrand(i as f64 * dx);
    }
    let eb_tip = sum * dx / 3.0;
    let timoshenko_closed =
        cantilever_timoshenko_deflection(&section, Length::new(l), Force::new(f))
            .map_err(lab_err)?
            .value();

    let mut deflection_series = Vec::with_capacity(sol.deflection.len());
    for (i, w) in sol.deflection.iter().enumerate() {
        deflection_series.push((i as f64 * l / 8.0, w.value()));
    }
    let series = Series::new(
        "beam_deflection",
        "position along beam (m)",
        "deflection w (m)",
        deflection_series,
    );

    // Diagnostic image of the deflected beam drawn with vertical magnification 4.
    let width = 160usize;
    let height = 128usize;
    let mag = 4.0;
    let y_extent = 0.012_f64;
    let dxp = l / width as f64;
    let dyp = 2.0 * y_extent / height as f64;
    let mut field = vec![0.0_f64; width * height];
    for col in 0..width {
        let x = (col as f64 + 0.5) * dxp;
        let u = x / l * 8.0;
        let i0 = (u.floor() as usize).min(7);
        let frac = u - i0 as f64;
        let w = sol.deflection[i0].value() * (1.0 - frac) + sol.deflection[i0 + 1].value() * frac;
        let y = w * mag;
        let row_c = ((y + y_extent) / dyp).round() as i32;
        for off in -1..=1 {
            let row = row_c + off;
            if row >= 0 && (row as usize) < height {
                field[row as usize * width + col] = 1.0;
            }
        }
    }
    let image = LabImage::false_color(
        "beam_deflection",
        "片持ち梁のたわみ形状（縦方向 4 倍の表示、量は変位 w [m]）",
        width,
        height,
        &field,
        (0.0, 1.0),
    )?;
    // Read the tip deflection from the image pixels near the tip column.
    let tip_col = width - 5;
    let mut rows = Vec::new();
    for row in 0..height {
        if luminance(image.pixels[row * width + tip_col]) > 0.5 {
            rows.push(row as f64);
        }
    }
    let mean_row = rows.iter().sum::<f64>() / rows.len().max(1) as f64;
    let pixel_tip = (mean_row * dyp - y_extent) / mag;
    let x_col = (tip_col as f64 + 0.5) * dxp;
    let w_at_col = f * x_col * x_col * (3.0 * l - x_col) / (6.0 * ei);

    Ok(LabOutput {
        images: vec![image],
        series: vec![series],
        checks: vec![
            Check::relative(
                "cantilever tip deflection vs Timoshenko closed form",
                TERM,
                (
                    Evidence::Analytic,
                    "Timoshenko beam solution delta = F L^3/(3EI) + F L/(kappa G A) evaluated independently",
                ),
                tip,
                timoshenko_closed,
                1.0e-12,
            ),
            Check::relative(
                "FE tip deflection vs Euler-Bernoulli quadrature",
                TERM,
                (
                    Evidence::Convergence,
                    "Simpson quadrature of delta = integral (L-x) M(x)/(EI) dx, slender beam shear is O(h^2/L^2)",
                ),
                tip,
                eb_tip,
                5.0e-3,
            ),
            Check::relative(
                "tip deflection from image pixels (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "rendered beam profile with magnification 4 checked against the independent quadrature tip deflection",
                ),
                pixel_tip,
                w_at_col,
                5.0e-2,
            ),
            Check::relative(
                "strain energy / external work",
                TERM,
                (
                    Evidence::Invariant,
                    "quasi-static linear elastic energy equals one half of the tip force times tip displacement",
                ),
                sol.energy.value(),
                0.5 * f * tip,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-002, 006, 007, 029 plasticity, yield, hardening, residual stress
// ---------------------------------------------------------------------------

fn symmetric_strain(m: [[f64; 3]; 3]) -> SymTensor<Dimensionless> {
    SymTensor(std::array::from_fn(|i| {
        std::array::from_fn(|j| Dimensionless::new(m[i][j]))
    }))
}

fn elastoplastic_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_PLASTIC: &[&str] = &["PH-04-002", "PH-04-006", "PH-04-007"];
    const T_RESIDUAL: &[&str] = &["PH-04-029"];
    let yield_scale = p.si_value("continuum.plasticity.yield.scale")?;
    let hard_scale = p.si_value("continuum.plasticity.hardening.scale")?;
    let e = 200.0e9;
    let nu = 0.3;
    let sigma_y = 250.0e6 * yield_scale;
    let h = 5.0e9 * hard_scale;
    let model = J2Model::from_elastic_constants(
        Pressure::new(e),
        Dimensionless::new(nu),
        Pressure::new(sigma_y),
        IsotropicHardening::Linear {
            modulus: Pressure::new(h),
        },
        Pressure::new(0.0),
    )
    .map_err(lab_err)?;

    // Uniaxial loading to 2% strain and unloading to zero stress.
    let eps_max = 0.02;
    let steps_load = 400usize;
    let mut state = model.initial_state();
    let mut curve = Vec::with_capacity(steps_load + 300);
    let mut sigma_max = 0.0;
    for k in 1..=steps_load {
        let eps = eps_max * k as f64 / steps_load as f64;
        let s = model
            .uniaxial_stress_step(&mut state, Dimensionless::new(eps))
            .map_err(lab_err)?
            .value();
        sigma_max = s;
        curve.push((eps, s));
    }
    let eps_p_at_max = state.equivalent_plastic_strain().value();
    let eps_p_analytic = (sigma_max - sigma_y) / h;
    // Unload to zero stress by bisection on total strain using a copy of the state.
    let state_before_unload = state.clone();
    // Sequential small-decrement unloading from the loaded state.
    let mut st_unload = state_before_unload.clone();
    let eps_step = 1.0e-5;
    let mut prev_eps = eps_max;
    let mut prev_s = sigma_max;
    let mut eps_zero = f64::NAN;
    let mut crossing_step = 0.0;
    let mut max_slope_err = 0.0_f64;
    for k in 1..=2000usize {
        let eps = eps_max - eps_step * k as f64;
        let s = model
            .uniaxial_stress_step(&mut st_unload, Dimensionless::new(eps))
            .map_err(lab_err)?
            .value();
        curve.push((eps, s));
        let slope = (prev_s - s) / eps_step;
        max_slope_err = max_slope_err.max((slope - e).abs());
        if s <= 0.0 && eps_zero.is_nan() {
            let frac = prev_s / (prev_s - s);
            eps_zero = prev_eps + frac * (eps - prev_eps);
            crossing_step = prev_s.abs();
            break;
        }
        prev_eps = eps;
        prev_s = s;
        if eps < -0.002 {
            break;
        }
    }
    if eps_zero.is_nan() {
        return Err(LabError("unloading did not reach zero stress".into()));
    }
    let series = Series::new(
        "uniaxial_stress_strain",
        "axial strain (1)",
        "axial stress (Pa)",
        curve,
    );

    // Fiber beam bending and unloading for residual stress (PH-04-029).
    let (wb, hb, fibers) = (0.02, 0.04, 80usize);
    let beam =
        FiberBeam::new(Length::new(wb), Length::new(hb), fibers, model.clone()).map_err(lab_err)?;
    let ky = beam.yield_curvature().value();
    let kappa_max = 1.5 * ky;
    let mut bstates = beam.initial_states();
    let m_load = beam
        .apply_curvature(&mut bstates, InverseLength::new(kappa_max))
        .map_err(lab_err)?
        .value();
    let ei_el = e * wb * hb * hb * hb / 12.0;
    let kappa_res = kappa_max - m_load / ei_el;
    // Unload to zero curvature (elastic return in the J2 beam driver when no reverse yield).
    let m_res = beam
        .apply_curvature(&mut bstates, InverseLength::new(kappa_res))
        .map_err(lab_err)?
        .value();
    let stresses = beam.fiber_stresses(&bstates);
    let da = wb * hb / fibers as f64;
    let mut force_balance = 0.0;
    let mut moment_balance = 0.0;
    let mut max_diff = 0.0_f64;
    for (i, s) in stresses.iter().enumerate() {
        let y = beam.position(i).value();
        force_balance += s.value() * da;
        moment_balance += s.value() * y * da;
        // Independent monotonic linear-hardening stress at kappa_max, then elastic unloading.
        let strain_max = kappa_max * y;
        let stress_max = if (e * strain_max).abs() <= sigma_y {
            e * strain_max
        } else {
            let sign = strain_max.signum();
            sign * (e * h * strain_max.abs() + e * sigma_y) / (e + h)
        };
        let expected = stress_max + e * (kappa_res - kappa_max) * y;
        max_diff = max_diff.max((s.value() - expected).abs());
    }
    let stress_scale = stresses
        .iter()
        .map(|s| s.value().abs())
        .fold(0.0_f64, f64::max);
    Ok(LabOutput {
        series: vec![series],
        checks: vec![
            Check::relative(
                "equivalent plastic strain at 2% vs (sigma_max - sigma_y)/H",
                T_PLASTIC,
                (
                    Evidence::Analytic,
                    "one-dimensional linear isotropic hardening: sigma = sigma_y + H eps_p",
                ),
                eps_p_at_max,
                eps_p_analytic,
                1.0e-6,
            ),
            Check::relative(
                "residual strain after unloading to zero stress",
                T_PLASTIC,
                (
                    Evidence::Analytic,
                    "elastic unloading in the 1D linear-hardening model leaves eps_res = (E eps_max - sigma_y)/(E + H)",
                ),
                eps_zero,
                (e * eps_max - sigma_y) / (e + h),
                1.0e-8,
            ),
            Check::absolute(
                "largest elastic unloading slope error (Pa)",
                T_PLASTIC,
                (
                    Evidence::Invariant,
                    "elastic unloading modulus is E in the 1D J2 model",
                ),
                max_slope_err,
                0.0,
                1.0e-6 * e,
            ),
            Check::absolute(
                "unloading zero-crossing step residual (Pa)",
                T_PLASTIC,
                (
                    Evidence::Invariant,
                    "stress before the sign-crossing step is at most E * d_eps",
                ),
                crossing_step,
                0.5 * e * eps_step,
                0.5 * e * eps_step + 1.0,
            ),
            Check::absolute(
                "residual stress net axial force (N)",
                T_RESIDUAL,
                (
                    Evidence::Invariant,
                    "self-equilibrated residual stress integrates to zero net force",
                ),
                force_balance,
                0.0,
                1.0e-6 * stress_scale * wb * hb,
            ),
            Check::absolute(
                "residual stress net moment (N m)",
                T_RESIDUAL,
                (Evidence::Invariant, "no external moment after unloading"),
                moment_balance,
                0.0,
                5.0e-4 * sigma_y * wb * hb * hb,
            ),
            Check::absolute(
                "residual stress difference from elastic unloading (Pa)",
                T_RESIDUAL,
                (
                    Evidence::Analytic,
                    "sigma_res(y) = clamp(E kappa_max y, +/-sigma_y) + E (kappa_res - kappa_max) y",
                ),
                max_diff,
                0.0,
                2.0e-2 * stress_scale,
            ),
            Check::absolute(
                "residual bending moment after unloading (N m)",
                T_RESIDUAL,
                (
                    Evidence::Invariant,
                    "unloading to zero curvature gives zero moment",
                ),
                m_res,
                0.0,
                1.0e-3 * ei_el * ky,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-003, 004, 005 viscoelasticity, creep, relaxation
// ---------------------------------------------------------------------------

fn shear_stress(s: &SymTensor<Pressure>) -> f64 {
    s.0[0][1].value()
}

fn shear_strain(gamma: f64) -> SymTensor<Dimensionless> {
    symmetric_strain([
        [0.0, 0.5 * gamma, 0.0],
        [0.5 * gamma, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ])
}

fn viscoelastic_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_RELAX: &[&str] = &["PH-04-003", "PH-04-005"];
    const T_CREEP: &[&str] = &["PH-04-003", "PH-04-004"];
    let tau_scale = p.si_value("continuum.viscoelastic.relaxation_time.scale")?;
    let mod_scale = p.si_value("continuum.viscoelastic.modulus.scale")?;
    let k_bulk = 1.0e9 * mod_scale;
    let g_inf = 2.0e8 * mod_scale;
    let g1 = 4.0e8 * mod_scale;
    let tau = 10.0 * tau_scale;
    let model = ViscoelasticModel::new(
        Pressure::new(k_bulk),
        Pressure::new(g_inf),
        vec![PronyBranch {
            shear_modulus: Pressure::new(g1),
            relaxation_time: Time::new(tau),
        }],
    )
    .map_err(lab_err)?;

    // Constant shear-strain relaxation: linear ramp over t_ramp then hold.
    let gamma0 = 0.01;
    let t_ramp = 0.2;
    let n_ramp = 40usize;
    let mut state = model.initial_state();
    let mut relax_points = Vec::new();
    let mut t = 0.0;
    for i in 1..=n_ramp {
        let gamma = gamma0 * i as f64 / n_ramp as f64;
        let dt = t_ramp / n_ramp as f64;
        let s = model
            .step(&mut state, &shear_strain(gamma), Time::new(dt))
            .map_err(lab_err)?;
        t += dt;
        relax_points.push((t, shear_stress(&s)));
    }
    let n_hold = 120usize;
    let t_hold_end = 40.0;
    let dt_hold = t_hold_end / n_hold as f64;
    for _ in 0..n_hold {
        let s = model
            .step(&mut state, &shear_strain(gamma0), Time::new(dt_hold))
            .map_err(lab_err)?;
        t += dt_hold;
        relax_points.push((t, shear_stress(&s)));
    }
    let stress_end = relax_points.last().map(|p| p.1).unwrap_or(0.0);
    // Analytic relaxation for the ramp then hold (standard linear solid):
    let h_ramp = g1 * (gamma0 / t_ramp) * tau * (1.0 - (-t_ramp / tau).exp());
    let h_hold = h_ramp * (-(t_hold_end) / tau).exp();
    let stress_expected = g_inf * gamma0 + h_hold;
    let relax_series = Series::new(
        "shear_relaxation",
        "time (s)",
        "shear stress (Pa)",
        relax_points,
    );

    // Creep under constant shear stress.
    let tau0 = 1.0e6;
    let mut cstate = model.initial_state();
    let n_creep = 800usize;
    let t_creep_end = 30.0;
    let dt_c = t_creep_end / n_creep as f64;
    let mut creep_points = Vec::with_capacity(n_creep);
    for i in 1..=n_creep {
        let gamma = model
            .shear_stress_step(&mut cstate, Pressure::new(tau0), Time::new(dt_c))
            .map_err(lab_err)?;
        creep_points.push((i as f64 * dt_c, gamma.value()));
    }
    let creep_end = creep_points.last().map(|p| p.1).unwrap_or(0.0);
    let g0 = g_inf + g1;
    let tau_c = tau * g0 / g_inf;
    let creep_analytic = tau0 / g_inf * (1.0 - (g1 / g0) * (-t_creep_end / tau_c).exp());
    let creep_series = Series::new(
        "creep",
        "time (s)",
        "engineering shear strain (1)",
        creep_points,
    );

    Ok(LabOutput {
        series: vec![relax_series, creep_series],
        checks: vec![
            Check::relative(
                "relaxed shear stress after ramp and hold (Pa)",
                T_RELAX,
                (
                    Evidence::Analytic,
                    "standard linear solid relaxation: sigma(t) = G_inf gamma + G_1 (gamma/t_r) tau (1-e^{-t_r/tau}) e^{-(t-t_r)/tau}",
                ),
                stress_end,
                stress_expected,
                1.0e-6,
            ),
            Check::relative(
                "creep shear strain at t = 30 s (1)",
                T_CREEP,
                (
                    Evidence::Analytic,
                    "standard linear solid creep compliance J(t) = 1/G_inf - (G_1/(G_inf G_0)) e^{-t/tau_c}, tau_c = tau G_0/G_inf",
                ),
                creep_end,
                creep_analytic,
                2.0e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-008, 010, 011 fracture, fatigue, crack growth
// ---------------------------------------------------------------------------

fn paris_life_rk4(a0: f64, ac: f64, c: f64, m: f64, stress_range: f64, steps: usize) -> f64 {
    // Integrate dN/d(ln a) = a / (C (dsigma sqrt(pi a))^m).
    let f = |s: f64| {
        let a = s.exp();
        let dk = stress_range * (PI * a).sqrt();
        a / (c * dk.powf(m))
    };
    let s0 = a0.ln();
    let s1 = ac.ln();
    let h = (s1 - s0) / steps as f64;
    let mut s = s0;
    let mut n = 0.0;
    for _ in 0..steps {
        let k1 = f(s);
        let k2 = f(s + 0.5 * h);
        let k3 = f(s + 0.5 * h);
        let k4 = f(s + h);
        n += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        s += h;
    }
    n
}

fn goodman_amplitude(
    stress_mean: Pressure,
    endurance_limit: Pressure,
    ultimate_strength: Pressure,
) -> Result<Pressure, LabError> {
    let sm = stress_mean.value();
    let se = endurance_limit.value();
    let su = ultimate_strength.value();
    if !(su.is_finite() && su > 0.0) || !(se.is_finite() && se >= 0.0) || !sm.is_finite() {
        return Err(LabError("invalid Goodman parameters".into()));
    }
    Ok(Pressure::new(se * (1.0 - sm / su)))
}

fn fracture_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_BRITTLE: &[&str] = &["PH-04-008", "PH-04-011"];
    const T_FATIGUE: &[&str] = &["PH-04-010"];
    let tough_scale = p.si_value("continuum.fracture.toughness.scale")?;
    let flaw_scale = p.si_value("continuum.fracture.flaw_size.scale")?;
    let e = 200.0e9;
    let nu = 0.3;
    let k_ic = 50.0e6 * tough_scale; // Pa sqrt(m), test-scale value
    let a0 = 0.01 * flaw_scale;
    let w_width = 100.0;
    let delta_sigma = 100.0e6;
    let ac = (k_ic / delta_sigma).powi(2) / PI;
    if ac <= a0 {
        return Err(LabError(
            "critical crack is shorter than initial flaw".into(),
        ));
    }
    let c_paris = 1.0e-28_f64;
    let m_paris = 3.0;
    let coeff = ParisCoefficient::new(c_paris).map_err(lab_err)?;

    let k_center = center_crack_k(
        Pressure::new(100.0e6),
        Length::new(0.005),
        Length::new(w_width),
    )
    .map_err(lab_err)?
    .value();
    let k_inf = 100.0e6 * (PI * 0.005_f64).sqrt();
    let g_model = energy_release_rate(
        StressIntensity::new(k_center).map_err(lab_err)?,
        Pressure::new(e),
        Dimensionless::new(nu),
        false,
    )
    .map_err(lab_err)?
    .value();
    let g_analytic = PI * 100.0e6 * 100.0e6 * 0.005 / e;
    let sigma_c = critical_stress(
        StressIntensity::new(k_ic).map_err(lab_err)?,
        Length::new(0.005_f64),
    )
    .value();
    let sigma_c_analytic = k_ic / (PI * 0.005_f64).sqrt();
    let k_low =
        StressIntensity::new(sigma_c_analytic * 0.99 * (PI * 0.005_f64).sqrt()).map_err(lab_err)?;
    let k_high =
        StressIntensity::new(sigma_c_analytic * 1.01 * (PI * 0.005_f64).sqrt()).map_err(lab_err)?;
    let k_ic_s = StressIntensity::new(k_ic).map_err(lab_err)?;
    let switch_ok = !is_brittle_fracture(k_low, k_ic_s) && is_brittle_fracture(k_high, k_ic_s);

    let n_simpson = paris_cycles(
        Length::new(a0),
        Length::new(ac),
        coeff,
        m_paris,
        Pressure::new(delta_sigma),
        |_| 1.0,
        2000,
    )
    .map_err(lab_err)?
    .value();
    let n_rk4 = paris_life_rk4(a0, ac, c_paris, m_paris, delta_sigma, 4000);

    let sn = SnCurve::new(Pressure::new(900.0e6), Dimensionless::new(-0.1)).map_err(lab_err)?;
    let amp = Pressure::new(500.0e6);
    let cycles = sn.cycles_to_failure(amp).map_err(lab_err)?.value();
    let cycles_expected = 0.5 * (amp.value() / 900.0e6_f64).powf(1.0 / -0.1);
    let n_at_strength = sn
        .cycles_to_failure(Pressure::new(900.0e6))
        .map_err(lab_err)?
        .value();
    let damage = miner_damage(&[
        (
            Dimensionless::new(0.25 * 1000.0),
            Dimensionless::new(1000.0),
        ),
        (
            Dimensionless::new(0.75 * 5000.0),
            Dimensionless::new(5000.0),
        ),
    ])
    .map_err(lab_err)?
    .value();
    let goodman_zero = goodman_amplitude(
        Pressure::new(0.0),
        Pressure::new(300.0e6),
        Pressure::new(600.0e6),
    )?
    .value();
    let goodman_half = goodman_amplitude(
        Pressure::new(300.0e6),
        Pressure::new(300.0e6),
        Pressure::new(600.0e6),
    )?
    .value();

    // Crack growth series N(a) to the critical crack.
    let mut growth = Vec::with_capacity(61);
    for i in 0..=60 {
        let f = i as f64 / 60.0;
        let a = if i == 60 {
            ac * (1.0 - 1.0e-6)
        } else {
            a0 * (ac / a0).powf(f)
        };
        let n_to_fail = paris_cycles_closed_form(
            Length::new(a),
            Length::new(ac),
            coeff,
            m_paris,
            Pressure::new(delta_sigma),
            1.0,
        )
        .map_err(lab_err)?
        .value();
        growth.push((n_simpson - n_to_fail, a));
    }
    let series = Series::new(
        "crack_growth",
        "cycles N (1)",
        "half crack length a (m)",
        growth,
    );

    // Crack image at half of the total life, using an independent RK4 bisection in N.
    let n_mid = 0.5 * n_rk4;
    let a_mid = bisect(
        |a| paris_life_rk4(a0, a, c_paris, m_paris, delta_sigma, 600) - n_mid,
        a0,
        ac * 0.999999,
        1e-8,
    )?;
    let img_w = 160usize;
    let img_h = 128usize;
    let plate_w = 0.1_f64;
    let plate_h = 0.05_f64;
    let px = plate_w / img_w as f64;
    let py = plate_h / img_h as f64;
    let white = white_y();
    let steel = xyz_of(|nm| 0.35 * (1.0 - 0.15 * (nm - 550.0) / 300.0));
    let crack = xyz_of(|_| 0.02);
    let mut xyz = Vec::with_capacity(img_w * img_h);
    for row in 0..img_h {
        let y = -0.5 * plate_h + (row as f64 + 0.5) * py;
        for col in 0..img_w {
            let x = -0.5 * plate_w + (col as f64 + 0.5) * px;
            let on_crack = y.abs() < py && x.abs() <= a_mid;
            let c = if on_crack { &crack } else { &steel };
            xyz.push([c[0] / white, c[1] / white, c[2] / white]);
        }
    }
    let image = LabImage::from_xyz_lit(
        "cracked_plate",
        "中央亀裂の入った鋼板（亀裂は黒、地は灰色の反射スペクトル）",
        img_w,
        img_h,
        &xyz,
        1.0,
        echo_lab::color::equal_energy(),
    )?;
    let center_row = img_h / 2;
    let bright = luminance(image.pixels[center_row * img_w + 1]);
    let mut dark_pixels = 0usize;
    for col in 0..img_w {
        if luminance(image.pixels[center_row * img_w + col]) < 0.5 * bright {
            dark_pixels += 1;
        }
    }
    let a_pixel = 0.5 * dark_pixels as f64 * px;

    Ok(LabOutput {
        images: vec![image],
        series: vec![series],
        checks: vec![
            Check::relative(
                "center crack K vs infinite-plate sigma sqrt(pi a)",
                T_BRITTLE,
                (
                    Evidence::Analytic,
                    "a/W = 0.01 reduces the Feddersen secant correction to the infinite plate K = sigma sqrt(pi a)",
                ),
                k_center,
                k_inf,
                1.0e-6,
            ),
            Check::relative(
                "Griffith-Irwin G vs pi sigma^2 a / E",
                T_BRITTLE,
                (
                    Evidence::Analytic,
                    "plane-stress energy release rate definition G = K^2/E = pi sigma^2 a/E",
                ),
                g_model,
                g_analytic,
                1.0e-6,
            ),
            Check::relative(
                "critical stress sigma_c vs K_Ic / sqrt(pi a)",
                T_BRITTLE,
                (Evidence::Analytic, "brittle fracture condition K = K_Ic"),
                sigma_c,
                sigma_c_analytic,
                1.0e-12,
            ),
            Check::absolute(
                "brittle criterion switches at critical stress (1 = yes)",
                T_BRITTLE,
                (
                    Evidence::Invariant,
                    "K just below K_Ic is stable, K just above K_Ic fractures",
                ),
                if switch_ok { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::relative(
                "Paris life (Simpson) vs independent RK4 integration",
                T_FATIGUE,
                (
                    Evidence::Convergence,
                    "RK4 integration of dN/d(ln a) = a/(C (delta sigma sqrt(pi a))^m) over 4000 steps",
                ),
                n_simpson,
                n_rk4,
                1.0e-6,
            ),
            Check::relative(
                "Basquin fatigue life at sigma_a",
                T_FATIGUE,
                (
                    Evidence::Analytic,
                    "Basquin relation N = 0.5 (sigma_a / sigma_f')^(1/b)",
                ),
                cycles,
                cycles_expected,
                1.0e-12,
            ),
            Check::relative(
                "Basquin 2N = 1 at sigma_a = sigma_f'",
                T_FATIGUE,
                (
                    Evidence::Analytic,
                    "Basquin rule at the fatigue strength coefficient",
                ),
                n_at_strength,
                0.5,
                1.0e-12,
            ),
            Check::relative(
                "Miner cumulative damage of two blocks",
                T_FATIGUE,
                (
                    Evidence::Analytic,
                    "linear damage sum n_i / N_i = 0.25 + 0.75",
                ),
                damage,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "Goodman amplitude at zero mean stress",
                T_FATIGUE,
                (
                    Evidence::Analytic,
                    "Goodman relation sigma_a = sigma_e (1 - sigma_m/sigma_u)",
                ),
                goodman_zero,
                300.0e6,
                1.0e-12,
            ),
            Check::relative(
                "Goodman amplitude at half ultimate mean stress",
                T_FATIGUE,
                (
                    Evidence::Analytic,
                    "Goodman relation sigma_a = sigma_e (1 - sigma_m/sigma_u)",
                ),
                goodman_half,
                150.0e6,
                1.0e-12,
            ),
            Check::relative(
                "crack half-length read from image pixels (m)",
                T_BRITTLE,
                (
                    Evidence::Convergence,
                    "dark crack row length in the rendered plate matches the independent RK4 mid-life crack length",
                ),
                a_pixel,
                a_mid,
                2.0 * px / a_mid.max(1e-12),
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-012, 013 buckling and post-buckling elastica
// ---------------------------------------------------------------------------

fn agm_k_e(k: f64) -> (f64, f64) {
    let m2 = k * k;
    let mut a = 1.0_f64;
    let mut b = (1.0 - m2).sqrt();
    let mut sum = 0.5 * m2;
    let mut power = 1.0_f64;
    for _ in 0..80 {
        let c = 0.5 * (a - b);
        sum += power * c * c;
        let an = 0.5 * (a + b);
        let bn = (a * b).sqrt();
        a = an;
        b = bn;
        power *= 2.0;
        if c.abs() <= 1e-15 * a {
            break;
        }
    }
    (FRAC_PI_2 / a, FRAC_PI_2 / a * (1.0 - sum))
}

fn buckling_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_BUCKLE: &[&str] = &["PH-04-012"];
    const T_POST: &[&str] = &["PH-04-013"];
    let load_ratio = p.si_value("continuum.buckling.load_ratio")?;
    let stiff_scale = p.si_value("continuum.buckling.stiffness.scale")?;
    let e = 200.0e9 * stiff_scale;
    let nu = 0.3;
    let (b, h, l) = (0.02, 0.01, 1.0);
    let section = BeamSection::rectangular(Pressure::new(e), nu, Length::new(b), Length::new(h))
        .map_err(lab_err)?;
    let pcr = euler_buckling_load(&section, Length::new(l), EndCondition::PinnedPinned)
        .map_err(lab_err)?
        .value();
    let pcr_fixed_free = euler_buckling_load(&section, Length::new(l), EndCondition::FixedFree)
        .map_err(lab_err)?
        .value();
    let pcr_base = PI * PI * 200.0e9 * b * h * h * h / 12.0 / (l * l);
    let p_apply = pcr_base * load_ratio;
    if p_apply <= pcr {
        return Err(LabError(
            "applied load is below the critical load for the given stiffness".into(),
        ));
    }
    let state = pinned_elastica_from_load(
        Force::new(p_apply),
        section.flexural_rigidity(),
        Length::new(l),
    )
    .map_err(lab_err)?;
    let k_param = state.parameter;
    let y_mid = state.midspan_deflection.value();
    let delta = state.end_shortening.value();
    let (kk, ee) = agm_k_e(k_param);
    let p_ratio_expected = (2.0 * kk / PI).powi(2);
    let p_ratio_model = state.load.value() / pcr;
    let y_expected = k_param * l / kk;
    let delta_expected = 2.0 * l * (1.0 - ee / kk);

    // Independent eigenvalue root: pinned column requires sin(k L) = 0 with k = sqrt(P/EI).
    let k_wave = bisect(|k| (k * l).sin(), 2.5 / l, 3.5 / l, 1e-12)?;
    let pcr_root = section.flexural_rigidity().value() * k_wave * k_wave;

    let shape = elastica_shape(&state, 61).map_err(lab_err)?;
    let mut arc = 0.0;
    for w in shape.windows(2) {
        let dx = w[1].0.value() - w[0].0.value();
        let dy = w[1].1.value() - w[0].1.value();
        arc += (dx * dx + dy * dy).sqrt();
    }
    let shape_mid = shape[30].1.value();

    let mut shape_points = Vec::with_capacity(shape.len());
    for (x, y) in &shape {
        shape_points.push((x.value(), y.value()));
    }
    let series = Series::new(
        "buckled_shape",
        "x (m)",
        "lateral deflection y (m)",
        shape_points,
    );

    // Camera image of the deflected pinned beam, grey on dark background.
    let img_w = 160usize;
    let img_h = 128usize;
    let x_domain = l;
    let y_domain = 1.05 * y_mid.abs().max(0.05);
    let px = x_domain / img_w as f64;
    let py = 2.0 * y_domain / img_h as f64;
    let white = white_y();
    let steel = xyz_of(|_| 0.55);
    let back = xyz_of(|_| 0.02);
    let mut xyz = Vec::with_capacity(img_w * img_h);
    for row in 0..img_h {
        let y = -y_domain + (row as f64 + 0.5) * py;
        for col in 0..img_w {
            let x = (col as f64 + 0.5) * px;
            let mut on = false;
            if let Some(w) = shape.windows(2).find(|w| {
                let x0 = w[0].0.value();
                let x1 = w[1].0.value();
                x >= x0.min(x1) && x <= x0.max(x1)
            }) {
                let y0 = w[0].1.value();
                let y1 = w[1].1.value();
                if (y - 0.5 * (y0 + y1)).abs() < 1.6 * py {
                    on = true;
                }
            }
            let s = if on { &steel } else { &back };
            xyz.push([s[0] / white, s[1] / white, s[2] / white]);
        }
    }
    let image = LabImage::from_xyz_lit(
        "buckled_column",
        "両端ピンの座屈後の梁（灰色 = 梁、暗い背景）",
        img_w,
        img_h,
        &xyz,
        1.0,
        echo_lab::color::equal_energy(),
    )?;
    let mid_col = ((shape[30].0.value() + 0.5 * px) / px)
        .round()
        .clamp(0.0, (img_w - 1) as f64) as usize;
    let bright = image
        .pixels
        .iter()
        .map(|p| luminance(*p))
        .fold(0.0_f64, f64::max);
    let mut row_sum = 0.0;
    let mut row_w = 0.0;
    for row in 0..img_h {
        let lval = luminance(image.pixels[row * img_w + mid_col]);
        if lval > 0.5 * bright {
            row_sum += row as f64 * lval;
            row_w += lval;
        }
    }
    let measured_y = (row_sum / row_w.max(1e-12)) * py - y_domain;

    Ok(LabOutput {
        images: vec![image],
        series: vec![series],
        checks: vec![
            Check::relative(
                "Euler critical load vs root of sin(kL)=0",
                T_BUCKLE,
                (
                    Evidence::Convergence,
                    "bisection root of the pinned eigenfunction sin(k L) = 0 with P = EI k^2",
                ),
                pcr,
                pcr_root,
                1.0e-8,
            ),
            Check::relative(
                "effective length factor K = 2 for fixed-free",
                T_BUCKLE,
                (
                    Evidence::Analytic,
                    "P_cr(FixedFree) / P_cr(PinnedPinned) = (1/2)^2",
                ),
                pcr_fixed_free / pcr,
                0.25,
                1.0e-12,
            ),
            Check::relative(
                "post-buckling load ratio P/P_cr from elliptic modulus k",
                T_POST,
                (
                    Evidence::Analytic,
                    "pinned elastica P/P_cr = (2 K(k)/pi)^2 with K evaluated by AGM independently",
                ),
                p_ratio_model,
                p_ratio_expected,
                1.0e-9,
            ),
            Check::relative(
                "midspan deflection y_mid = k L / K(k)",
                T_POST,
                (
                    Evidence::Analytic,
                    "elastica relation with independent AGM complete elliptic integral",
                ),
                y_mid,
                y_expected,
                1.0e-9,
            ),
            Check::relative(
                "end shortening Delta = 2 L (1 - E/K)",
                T_POST,
                (
                    Evidence::Analytic,
                    "elastica shortening with independent AGM E and K",
                ),
                delta,
                delta_expected,
                1.0e-9,
            ),
            Check::relative(
                "sampled shape arc length / L",
                T_POST,
                (
                    Evidence::Invariant,
                    "inextensible elastica retains its arc length",
                ),
                arc,
                l,
                1.0e-3,
            ),
            Check::relative(
                "sampled midspan shape deflection / y_mid",
                T_POST,
                (
                    Evidence::Invariant,
                    "sampled elastica profile passes through the analytic midspan",
                ),
                shape_mid,
                y_mid,
                1.0e-3,
            ),
            Check::relative(
                "midspan deflection read from image pixels (m)",
                T_POST,
                (
                    Evidence::Analytic,
                    "grey beam centroid in the rendered image matches the independent AGM y_mid",
                ),
                measured_y,
                y_expected,
                5.0e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-016 corrosion (Faraday and Tafel relations added in the lab)
// ---------------------------------------------------------------------------

/// Faraday mass loss and penetration depth for uniform corrosion.
///
/// `molar_mass` in kg mol^-1, `valence` z, `current_density` i_corr in A m^-2,
/// `faraday` in C mol^-1, `density` in kg m^-3. Terms: PH-04-016
fn faraday_corrosion(
    molar_mass: f64,
    valence: f64,
    current_density: f64,
    faraday: f64,
    density: f64,
    time: f64,
) -> (f64, f64) {
    let velocity = molar_mass * current_density / (valence * faraday * density);
    (velocity * time, velocity)
}

/// Tafel current density `i = i_corr (exp(eta/b_a) - exp(-eta/b_c))`.
///
/// Overpotential `eta` and Tafel slopes `b_a`, `b_c` are in V (natural-log
/// slopes). Terms: PH-04-016
fn tafel_current(eta_v: f64, i_corr: f64, b_a: f64, b_c: f64) -> f64 {
    i_corr * ((eta_v / b_a).exp() - (-eta_v / b_c).exp())
}

fn corrosion_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-016"];
    let rate_scale = p.si_value("continuum.corrosion.rate.scale")?;
    let exposure_scale = p.si_value("continuum.corrosion.exposure.scale")?;
    let faraday = p.si_value("const.e")? * p.si_value("const.N_A")?;
    let molar_mass = 0.055_845; // Fe, kg mol^-1 (standard value, unverified)
    let valence = 2.0;
    let density = 7874.0; // Fe, kg m^-3 (standard value, unverified)
    let i_corr = 0.01 * rate_scale; // A m^-2, lab corrosion current density (unverified)
    let b_a = 0.04;
    let b_c = 0.05;
    let exposure = 30.0 * 365.25 * 86_400.0 * exposure_scale;
    let (depth, velocity) =
        faraday_corrosion(molar_mass, valence, i_corr, faraday, density, exposure);
    let thickness = 0.002_f64;

    let mut depth_points = Vec::with_capacity(61);
    for i in 0..=60 {
        let t = exposure * i as f64 / 60.0;
        let (d, _) = faraday_corrosion(molar_mass, valence, i_corr, faraday, density, t);
        depth_points.push((t, d));
    }
    let depth_series = Series::new(
        "corrosion_depth",
        "time (s)",
        "penetration depth (m)",
        depth_points,
    );
    let mut tafel_points = Vec::with_capacity(81);
    for i in 0..=80 {
        let eta = -0.15 + 0.3 * i as f64 / 80.0;
        tafel_points.push((eta, tafel_current(eta, i_corr, b_a, b_c)));
    }
    let tafel_series = Series::new(
        "tafel_polarisation",
        "overpotential eta (V)",
        "current density i (A m^-2)",
        tafel_points,
    );

    // Camera cross-section: rust layer above remaining steel.
    let img_w = 160usize;
    let img_h = 128usize;
    let white = white_y();
    let steel = xyz_of(|nm| 0.35 * (1.0 - 0.8 * (nm - 550.0) / 300.0));
    let rust = xyz_of(|nm| 0.30 * (0.1 + 1.2 * ((nm - 400.0) / 400.0).clamp(0.0, 1.0)));
    let rust_fraction = (depth / thickness).clamp(0.0, 1.0);
    let rust_rows = (rust_fraction * img_h as f64).round() as usize;
    let mut xyz = Vec::with_capacity(img_w * img_h);
    for row in 0..img_h {
        let c = if row < rust_rows { &rust } else { &steel };
        for _col in 0..img_w {
            xyz.push([c[0] / white, c[1] / white, c[2] / white]);
        }
    }
    let image = LabImage::from_xyz_lit(
        "corroded_section",
        "腐食した鋼板の断面（上側の褐色層 = さび、下側の灰色 = 残った鋼、板厚 2 mm）",
        img_w,
        img_h,
        &xyz,
        1.0,
        echo_lab::color::equal_energy(),
    )?;
    let center_col = img_w / 2;
    let mut rust_pixels = 0usize;
    for row in 0..img_h {
        let p = image.pixels[row * img_w + center_col];
        if p[0] > 1.5 * p[2] {
            rust_pixels += 1;
        }
    }
    let depth_from_pixels = rust_pixels as f64 / img_h as f64 * thickness;

    Ok(LabOutput {
        images: vec![image],
        series: vec![depth_series, tafel_series],
        checks: vec![
            Check::relative(
                "corrosion penetration depth vs Faraday law (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "depth v t = M i t / (z F rho), evaluated with F = e N_A from params/core/constants.toml",
                ),
                depth,
                molar_mass * i_corr * exposure / (valence * faraday * density),
                1.0e-12,
            ),
            Check::relative(
                "corrosion velocity v_c (m s^-1)",
                TERM,
                (Evidence::Analytic, "penetration rate M i_corr / (z F rho)"),
                velocity,
                molar_mass * i_corr / (valence * faraday * density),
                1.0e-12,
            ),
            Check::relative(
                "Tafel current derivative at eta = 0 (A m^-2 V^-1)",
                TERM,
                (
                    Evidence::Analytic,
                    "d i / d eta at 0 is i_corr (1/b_a + 1/b_c) from the Tafel formula",
                ),
                (tafel_current(1e-6, i_corr, b_a, b_c) - tafel_current(-1e-6, i_corr, b_a, b_c))
                    / 2e-6,
                i_corr * (1.0 / b_a + 1.0 / b_c),
                1.0e-8,
            ),
            Check::absolute(
                "Tafel current at eta = 0 (A m^-2)",
                TERM,
                (
                    Evidence::Invariant,
                    "anodic and cathodic branches cancel at equilibrium",
                ),
                tafel_current(0.0, i_corr, b_a, b_c),
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "rust layer depth read from image pixels (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "brown-pixel row count in the cross-section equals the Faraday depth / plate thickness to one image row",
                ),
                depth_from_pixels,
                depth,
                thickness / img_h as f64,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-018 delamination (Kendall peel relation added in the lab)
// ---------------------------------------------------------------------------

/// Kendall peel energy release rate `G = (F/b)(1 - cos theta) + F^2/(2 b^2 E h)`
/// (J m^-2). Terms: PH-04-018
fn kendall_energy_release(
    force_n: f64,
    width_m: f64,
    peel_angle: f64,
    film_modulus: f64,
    thickness_m: f64,
) -> f64 {
    force_n / width_m * (1.0 - peel_angle.cos())
        + force_n * force_n / (2.0 * width_m * width_m * film_modulus * thickness_m)
}

fn peeling_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-018"];
    let toughness_scale = p.si_value("continuum.delamination.toughness.scale")?;
    let force_scale = p.si_value("continuum.peel.force.scale")?;
    let gc = 20.0 * toughness_scale;
    let (b, h, e_f) = (0.02, 5.0e-5, 1.0e9);
    let theta = 90.0_f64.to_radians();
    let force = 1.0 * force_scale;

    let g90 = kendall_energy_release(force, b, theta, e_f, h);
    let g90_expected = force / b + force * force / (2.0 * b * b * e_f * h);
    let g180_limit = kendall_energy_release(force, b, PI, 1.0e18, h);
    let g180_expected = 2.0 * force / b;
    let g0 = kendall_energy_release(force, b, 0.0, e_f, h);
    let g0_expected = force * force / (2.0 * b * b * e_f * h);
    let root = bisect(
        |f| kendall_energy_release(f, b, theta, e_f, h) - gc,
        0.0,
        1.0e4,
        1e-12,
    )?;
    let residual = kendall_energy_release(root, b, theta, e_f, h) - gc;

    let mut ratio_points = Vec::with_capacity(91);
    for i in 0..=90 {
        let th = PI * i as f64 / 90.0;
        let g = kendall_energy_release(force, b, th, e_f, h);
        ratio_points.push((th, g / gc));
    }
    let series = Series::new(
        "peel_energy_release_ratio",
        "peel angle theta (rad)",
        "G / G_c (1)",
        ratio_points,
    );

    Ok(LabOutput {
        series: vec![series],
        checks: vec![
            Check::relative(
                "Kendall G at 90 deg",
                TERM,
                (
                    Evidence::Analytic,
                    "G = F/b + F^2/(2 b^2 E h) for theta = 90 degrees",
                ),
                g90,
                g90_expected,
                1.0e-12,
            ),
            Check::relative(
                "Kendall G at 180 deg in the inextensible limit",
                TERM,
                (
                    Evidence::Analytic,
                    "theta = 180 deg and E h -> infinity give G = 2 F / b",
                ),
                g180_limit,
                g180_expected,
                1.0e-10,
            ),
            Check::relative(
                "Kendall G at 0 deg",
                TERM,
                (
                    Evidence::Analytic,
                    "theta = 0 removes the work term and leaves the film elastic term F^2/(2 b^2 E h)",
                ),
                g0,
                g0_expected,
                1.0e-12,
            ),
            Check::absolute(
                "root of G(F, 90 deg) = G_c residual (J m^-2)",
                TERM,
                (
                    Evidence::Convergence,
                    "bisection root of the energy balance G(F) = G_c",
                ),
                residual,
                0.0,
                1.0e-10,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-019, 020 surface tension and capillarity
// ---------------------------------------------------------------------------

fn capillary_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_TENSION: &[&str] = &["PH-04-019"];
    const T_CAPILLARY: &[&str] = &["PH-04-020"];
    let gamma_scale = p.si_value("continuum.surface_tension.scale")?;
    let radius_scale = p.si_value("continuum.capillary.radius.scale")?;
    let gamma = 0.0728 * gamma_scale;
    let rho = 998.0;
    let g = p.si_value("env.planet.surface_gravity")?;
    let liquid = Liquid::new(
        SurfaceTension::new(gamma),
        Density::new(rho),
        Acceleration::new(g),
    );
    let radius = 0.3e-3 * radius_scale;
    let theta = 0.3_f64;
    let mu = 1.0e-3;

    let lc = liquid.capillary_length().value();
    let wall = wall::wall_height(&liquid, Dimensionless::new(theta))
        .map_err(lab_err)?
        .value();
    let wall_expected = lc * (2.0 * (1.0 - theta.sin())).sqrt();
    let jurin = echo_fluid::capillary::tube::jurin_height(
        &liquid,
        Length::new(radius),
        Dimensionless::new(theta),
    )
    .map_err(lab_err)?
    .value();
    let jurin_expected = 2.0 * gamma * theta.cos() / (rho * g * radius);

    // Sessile hemisphere drop: small Bond number sphere-cap limit on PH-04-019.
    let drop_volume = 1.0e-10;
    let theta_drop = FRAC_PI_2;
    let drop = sessile::sessile_drop(
        &liquid,
        Dimensionless::new(theta_drop),
        Volume::new(drop_volume),
    )
    .map_err(lab_err)?;
    let cap_radius = (3.0 * drop_volume / (2.0 * PI)).cbrt();
    let cap_beta = drop.bond_number;

    // Capillary rise history.
    let eq_rise =
        washburn::equilibrium_rise(&liquid, Length::new(radius), Dimensionless::new(theta))
            .map_err(lab_err)?
            .value();
    let t_scale = 2.0 * mu * eq_rise * eq_rise / (gamma * radius * theta.cos());
    let t_end = 6.0 * t_scale;
    let dt = t_scale / 800.0;
    let history = washburn::rise_history(
        &liquid,
        Length::new(radius),
        DynamicViscosity::new(mu),
        Dimensionless::new(theta),
        Time::new(t_end),
        Time::new(dt),
    )
    .map_err(lab_err)?;
    let history_last = history.last().map(|p| p.1.value()).unwrap_or(0.0);
    let mut rise_points = Vec::with_capacity(history.len() / 2 + 1);
    for (i, (t, l)) in history.iter().enumerate() {
        if i % 2 == 0 || i + 1 == history.len() {
            rise_points.push((t.value(), l.value()));
        }
    }
    let rise_series = Series::new(
        "capillary_rise",
        "time (s)",
        "rise length L (m)",
        rise_points,
    );

    // Camera image of the water column in a tube above the bath.
    let img_w = 160usize;
    let img_h = 160usize;
    let white = white_y();
    let water = xyz_of(|nm| 0.10 + 0.35 * (-((nm - 470.0) / 90.0).powi(2)).exp());
    let air = xyz_of(|_| 0.72);
    let glass = xyz_of(|_| 0.45);
    let h_top = 0.30_f64; // display height scales 0..0.30 m
    let column_top = (eq_rise / h_top).clamp(0.0, 1.0);
    let bath_top = 0.12_f64; // bath occupies bottom 12% of the display
    let tube_half = 0.08_f64;
    let mut xyz = Vec::with_capacity(img_w * img_h);
    for row in 0..img_h {
        let z = (1.0 - (row as f64 + 0.5) / img_h as f64) * h_top;
        for col in 0..img_w {
            let xn = ((col as f64 + 0.5) / img_w as f64 - 0.5).abs();
            let in_tube = xn < tube_half;
            let in_wall = (xn - tube_half).abs() < 0.015;
            let water_level = bath_top * h_top;
            let c = if in_wall {
                &glass
            } else if z < water_level || (in_tube && z < column_top * h_top) {
                &water
            } else {
                &air
            };
            xyz.push([c[0] / white, c[1] / white, c[2] / white]);
        }
    }
    let image = LabImage::from_xyz_lit(
        "capillary_tube",
        "細管を昇る水（青 = 水、灰色 = 管、明るい灰 = 空気、表示高さ 0〜0.30 m）",
        img_w,
        img_h,
        &xyz,
        1.0,
        echo_lab::color::equal_energy(),
    )?;
    // Read water column top from the center column pixels.
    let center_col = img_w / 2;
    let mut top_row = img_h as f64;
    for row in 0..img_h {
        let p = image.pixels[row * img_w + center_col];
        let blue = p[2] > p[0] * 1.2;
        if blue {
            top_row = row as f64;
            break;
        }
    }
    let h_pixel = (1.0 - top_row / img_h as f64) * h_top;

    Ok(LabOutput {
        images: vec![image],
        series: vec![rise_series],
        checks: vec![
            Check::relative(
                "capillary length sqrt(gamma/(rho g)) (m)",
                T_TENSION,
                (
                    Evidence::Analytic,
                    "capillary length definition l_c = sqrt(gamma/(rho g))",
                ),
                lc,
                (gamma / (rho * g)).sqrt(),
                1.0e-12,
            ),
            Check::relative(
                "small sessile hemisphere apex radius / sphere-cap radius",
                T_TENSION,
                (
                    Evidence::Analytic,
                    "leading sphere cap V = 2 pi R^3/3 with gravity correction O(beta), beta = b^2/l_c^2",
                ),
                drop.apex_radius.value(),
                cap_radius,
                5.0e-2 + 2.0 * cap_beta,
            ),
            Check::relative(
                "small sessile hemisphere height / sphere-cap radius",
                T_TENSION,
                (
                    Evidence::Analytic,
                    "sphere cap height h = R (1 - cos theta) = R at theta = 90 deg",
                ),
                drop.height.value(),
                cap_radius,
                5.0e-2 + 2.0 * cap_beta,
            ),
            Check::relative(
                "2-D wall meniscus height vs first integral",
                T_CAPILLARY,
                (
                    Evidence::Analytic,
                    "cos psi_w = sin theta and first integral of the 2-D Young-Laplace ODE give h = l_c sqrt(2(1 - sin theta))",
                ),
                wall,
                wall_expected,
                1.0e-12,
            ),
            Check::relative(
                "Jurin height 2 gamma cos theta / (rho g r)",
                T_CAPILLARY,
                (
                    Evidence::Analytic,
                    "Laplace pressure 2 gamma cos theta / r balanced by hydrostatic rho g h",
                ),
                jurin,
                jurin_expected,
                1.0e-12,
            ),
            Check::relative(
                "late-time rise approaches equilibrium Rise",
                T_CAPILLARY,
                (
                    Evidence::Invariant,
                    "Lucas-Washburn with gravity relaxes to equilibrium_rise; late-time ratio should approach 1",
                ),
                history_last / eq_rise,
                1.0,
                5.0e-2,
            ),
            Check::absolute(
                "water column top read from image pixels (m)",
                T_CAPILLARY,
                (
                    Evidence::Analytic,
                    "blue water top in the tube image matches equilibrium_rise on the 0.30 m display scale",
                ),
                h_pixel,
                eq_rise,
                1.5 * h_top / img_h as f64,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "continuum.elastic_bending",
            title: "片持ち梁の弾性変形",
            terms: &["PH-04-001"],
            params: &[
                "continuum.elastic.modulus.scale",
                "continuum.elastic.load.scale",
            ],
            run: elastic_beam_lab,
        },
        Lab {
            id: "continuum.elastoplastic_bending",
            title: "弾塑性材料の降伏・加工硬化・残留応力",
            terms: &["PH-04-002", "PH-04-006", "PH-04-007", "PH-04-029"],
            params: &[
                "continuum.plasticity.yield.scale",
                "continuum.plasticity.hardening.scale",
            ],
            run: elastoplastic_lab,
        },
        Lab {
            id: "continuum.viscoelastic_relaxation",
            title: "粘弾性の応力緩和とクリープ",
            terms: &["PH-04-003", "PH-04-004", "PH-04-005"],
            params: &[
                "continuum.viscoelastic.relaxation_time.scale",
                "continuum.viscoelastic.modulus.scale",
            ],
            run: viscoelastic_lab,
        },
        Lab {
            id: "continuum.fracture_fatigue",
            title: "脆性破壊・疲労・亀裂進展",
            terms: &["PH-04-008", "PH-04-010", "PH-04-011"],
            params: &[
                "continuum.fracture.toughness.scale",
                "continuum.fracture.flaw_size.scale",
            ],
            run: fracture_lab,
        },
        Lab {
            id: "continuum.buckling_elastica",
            title: "柱の座屈と弾性線の座屈後挙動",
            terms: &["PH-04-012", "PH-04-013"],
            params: &[
                "continuum.buckling.load_ratio",
                "continuum.buckling.stiffness.scale",
            ],
            run: buckling_lab,
        },
        Lab {
            id: "continuum.corrosion_faraday",
            title: "金属の腐食（Faraday 則と Tafel 式）",
            terms: &["PH-04-016"],
            params: &[
                "continuum.corrosion.rate.scale",
                "continuum.corrosion.exposure.scale",
            ],
            run: corrosion_lab,
        },
        Lab {
            id: "continuum.peeling_adhesion",
            title: "薄膜の剥離（Kendall の式）",
            terms: &["PH-04-018"],
            params: &[
                "continuum.delamination.toughness.scale",
                "continuum.peel.force.scale",
            ],
            run: peeling_lab,
        },
        Lab {
            id: "continuum.surface_tension_capillary",
            title: "表面張力と毛細管現象",
            terms: &["PH-04-019", "PH-04-020"],
            params: &[
                "continuum.surface_tension.scale",
                "continuum.capillary.radius.scale",
            ],
            run: capillary_lab,
        },
    ]
}
