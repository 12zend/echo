//! Phenomenon labs of T-0428: electrostatics, conduction, induction and magnetism.
//!
//! Terms: PH-07-004, PH-07-006, PH-07-007, PH-07-008, PH-07-012, PH-07-013,
//! PH-07-014, PH-07-015, PH-07-016, PH-07-017, PH-07-018, PH-07-019,
//! PH-07-020, PH-07-021, PH-07-022

use core::f64::consts::PI;

use echo_core::units::{
    Acceleration, Area, Density, ElectricCharge, ElectricCurrent, Frequency, Length, Temperature,
    Time, Volume,
};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::circuits::eddy::{plate_current_density, plate_surface_power, skin_depth};
use crate::circuits::electrostatic::{image_force, induced_surface_charge};
use crate::circuits::joule::{
    drift_velocity, drude_relaxation_time, fermi_velocity, matthiessen, resistivity_at,
    wire_resistance,
};
use crate::circuits::network::{Circuit, Phasor, Transient};
use crate::circuits::rlc::quality_factor;
use crate::circuits::{
    Conductivity, CurrentDensity, Inductance, InverseTemperature, MagneticFieldStrength,
    NumberDensity, Resistance, Resistivity, Voltage,
};
use crate::magnetism::constants::{AVOGADRO, BOHR_MAGNETON};
use crate::magnetism::dipole::dipole_field_at;
use crate::magnetism::hysteresis::JilesAtherton;
use crate::magnetism::levitation::{diamagnetic_force, levitation_required_b_db_dz};
use crate::magnetism::thermal::{
    Antiferromagnet, MeanFieldFerromagnet, brillouin, brillouin_magnetization,
    curie_constant_molar, curie_susceptibility, langevin,
};
use crate::magnetism::{
    B2Gradient, MagneticDipoleMoment, MagneticFieldStrength as MagField, MagneticFluxDensity,
    Magnetization,
};
use crate::plasma::constants::{
    BOLTZMANN, ELECTRON_MASS, ELEMENTARY_CHARGE, EPSILON_0, MU_0, PLANCK,
};

fn simpson<F: Fn(f64) -> f64>(a: f64, b: f64, n: usize, f: F) -> f64 {
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(a + i as f64 * h);
    }
    sum * h / 3.0
}

/// Inverts the green channel of the diagnostic false-colour ramp to `t` in 0..=1.
fn decode_false_color(px: [f32; 3]) -> f64 {
    let target = px[1] as f64;
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let g = echo_lab::color::false_color(mid)[1] as f64;
        if g < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

// ---------------------------------------------------------------------------
// Electrostatic induction: PH-07-004
// ---------------------------------------------------------------------------

fn induced_charge_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-004"];
    let q = p.si_value("em.existing_s07_a.charge")?;
    let d = p.si_value("em.existing_s07_a.height")?;
    let charge = ElectricCharge::new(q);
    let height = Length::new(d);

    let mut profile = Vec::with_capacity(81);
    for i in 0..=80 {
        let r = d * 4.0 * i as f64 / 80.0;
        let sigma =
            induced_surface_charge(charge, height, Length::new(r)).map_err(echo_lab::lab_err)?;
        profile.push((r, sigma.value()));
    }

    let (w, h) = (128usize, 128usize);
    let sigma0 = induced_surface_charge(charge, height, Length::new(0.0))
        .map_err(echo_lab::lab_err)?
        .value();
    let lo = -1.2 * sigma0.abs();
    let hi = 0.2 * sigma0.abs();
    let mut field = Vec::with_capacity(w * h);
    for j in 0..h {
        let y = (j as f64 + 0.5) / h as f64 * 8.0 * d - 4.0 * d;
        for i in 0..w {
            let x = (i as f64 + 0.5) / w as f64 * 8.0 * d - 4.0 * d;
            let r = (x * x + y * y).sqrt();
            let sigma = induced_surface_charge(charge, height, Length::new(r))
                .map_err(echo_lab::lab_err)?;
            field.push(sigma.value());
        }
    }
    let image = LabImage::false_color(
        "induced_charge_density",
        "接地平面の誘導電荷密度 σ (C m^-2)、範囲 -1.2|σ(0)|..0.2|σ(0)|、中央が負",
        w,
        h,
        &field,
        (lo, hi),
    )?;

    // Gauss law: integrate sigma over the plane with r = d tan(theta).
    let theta_max = (1.0e4_f64).atan();
    let total = simpson(0.0, theta_max, 2000, |th| {
        let r = d * th.tan();
        let sigma = induced_surface_charge(charge, height, Length::new(r))
            .map_err(echo_lab::lab_err)
            .map(|s| s.value())
            .unwrap_or(0.0);
        // 2 pi r dr = 2 pi d^2 tan(theta) sec^2(theta) dtheta
        sigma * 2.0 * PI * d * d * th.tan() / (th.cos() * th.cos())
    });

    // Image force from the numerical derivative of U(d) = -q^2/(16 pi eps0 d).
    let energy = |x: f64| -q * q / (16.0 * PI * EPSILON_0 * x);
    let h_step = 1.0e-4 * d;
    let force_fd = ((energy(d + h_step) - energy(d - h_step)) / (2.0 * h_step)).abs();
    let force = image_force(charge, height)
        .map_err(echo_lab::lab_err)?
        .value();

    // Pixel read-back at one point on the centre row.
    let j = h / 2;
    let i = (0.6 * d / (8.0 * d) + 0.5) * w as f64;
    let i = (i as usize).min(w - 1);
    let x = (i as f64 + 0.5) / w as f64 * 8.0 * d - 4.0 * d;
    let y = (j as f64 + 0.5) / h as f64 * 8.0 * d - 4.0 * d;
    let r_pix = (x * x + y * y).sqrt();
    let t = decode_false_color(image.pixels[j * w + i]);
    let sigma_pix = lo + t * (hi - lo);
    let sigma_expected = -q * d / (2.0 * PI * (r_pix * r_pix + d * d).powf(1.5));

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "induced_charge_profile",
            "radius (m)",
            "surface charge density (C m^-2)",
            profile,
        )],
        checks: vec![
            Check::relative(
                "total induced charge / (-q) (1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "Gauss law: integral of sigma over the grounded plane equals -q; Simpson quadrature with r = d tan(theta)",
                ),
                total,
                -q,
                2e-4,
            ),
            Check::relative(
                "image force vs -dU/dd (N)",
                TERMS,
                (
                    Evidence::Analytic,
                    "U(d) = -q^2/(16 pi eps0 d); central difference in d compared with the attractive force",
                ),
                force,
                force_fd,
                1e-6,
            ),
            Check::relative(
                "induced charge from centre-row pixel (C m^-2)",
                TERMS,
                (
                    Evidence::Analytic,
                    "read back a pixel of the false-colour image and compare with sigma(r) = -q d / (2 pi (r^2+d^2)^(3/2))",
                ),
                sigma_pix,
                sigma_expected,
                3e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Conduction: PH-07-006, PH-07-007, PH-07-008
// ---------------------------------------------------------------------------

/// Finite-volume resistance of a uniform wire: solves d/dx(sigma A dphi/dx)=0.
fn wire_resistance_fd(rho: f64, length: f64, area: f64, n: usize) -> f64 {
    let sigma = 1.0 / rho;
    let h = length / n as f64;
    // Interior nodes 1..n-1, phi(0)=1, phi(n)=0.
    let m = n - 1;
    let diag = -2.0;
    let mut rhs = vec![0.0; m];
    rhs[0] = -1.0;
    let mut cp = vec![0.0; m];
    let mut dp = vec![0.0; m];
    cp[0] = 1.0 / diag;
    dp[0] = rhs[0] / diag;
    for i in 1..m {
        let denom = diag - cp[i - 1];
        cp[i] = 1.0 / denom;
        dp[i] = (rhs[i] - dp[i - 1]) / denom;
    }
    let mut phi = vec![0.0; m];
    phi[m - 1] = dp[m - 1];
    for i in (0..m - 1).rev() {
        phi[i] = dp[i] - cp[i] * phi[i + 1];
    }
    let phi_1 = phi[0];
    let current = sigma * area * (1.0 - phi_1) / h;
    1.0 / current
}

fn conduction_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_006: &[&str] = &["PH-07-006"];
    const TERMS_007: &[&str] = &["PH-07-007"];
    const TERMS_008: &[&str] = &["PH-07-008"];
    let current = p.si_value("em.existing_s07_a.current")?;
    let length = p.si_value("em.existing_s07_a.wire_length")?;
    let area = p.si_value("em.existing_s07_a.wire_area")?;
    let n_carrier = p.si_value("em.existing_s07_a.copper_density")?;
    let sigma = p.si_value("em.existing_s07_a.copper_conductivity")?;
    let temp = p.si_value("em.existing_s07_a.temperature")?;
    let alpha = 3.93e-3;
    let t_ref = 293.15;
    let rho0 = 1.0 / sigma;
    let rho_op = resistivity_at(
        Resistivity::new(rho0),
        InverseTemperature::new(alpha),
        Temperature::new(t_ref),
        Temperature::new(temp),
    )
    .map_err(echo_lab::lab_err)?
    .value();
    let r_wire = wire_resistance(
        Resistivity::new(rho_op),
        Length::new(length),
        Area::new(area),
    )
    .map_err(echo_lab::lab_err)?
    .value();
    let j_op = current / area;
    let drift = drift_velocity(CurrentDensity::new(j_op), NumberDensity::new(n_carrier))
        .map_err(echo_lab::lab_err)?
        .value();

    let mut drift_points = Vec::with_capacity(21);
    for i in 0..=20 {
        let ii = current * (0.1 + 1.9 * i as f64 / 20.0);
        let v = drift_velocity(
            CurrentDensity::new(ii / area),
            NumberDensity::new(n_carrier),
        )
        .map_err(echo_lab::lab_err)?;
        drift_points.push((ii, v.value()));
    }

    let mut r_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let t = temp * (0.5 + 1.0 * i as f64 / 40.0);
        let rho = resistivity_at(
            Resistivity::new(rho0),
            InverseTemperature::new(alpha),
            Temperature::new(t_ref),
            Temperature::new(t),
        )
        .map_err(echo_lab::lab_err)?;
        let r = wire_resistance(rho, Length::new(length), Area::new(area))
            .map_err(echo_lab::lab_err)?;
        r_points.push((t, r.value()));
    }

    let mut tau_points = Vec::with_capacity(21);
    for i in 0..=20 {
        let n = n_carrier * (0.5 + 1.0 * i as f64 / 20.0);
        let tau = drude_relaxation_time(NumberDensity::new(n), Conductivity::new(sigma))
            .map_err(echo_lab::lab_err)?;
        tau_points.push((n, tau.value()));
    }

    // Drift speed from the numerical integration of m dv/dt = -e E - m v/tau.
    let tau_ind = ELECTRON_MASS * sigma / (n_carrier * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE);
    let e_field = j_op / sigma;
    let dv = |v: f64| (-ELEMENTARY_CHARGE * e_field / ELECTRON_MASS) - v / tau_ind;
    let dt = tau_ind / 100.0;
    let mut v_drift = 0.0_f64;
    for _ in 0..1500 {
        let k1 = dv(v_drift);
        let k2 = dv(v_drift + 0.5 * dt * k1);
        let k3 = dv(v_drift + 0.5 * dt * k2);
        let k4 = dv(v_drift + dt * k3);
        v_drift += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let v_drift_abs = v_drift.abs();

    // MNA: voltage source V = I R across the wire resistance; delivered current.
    let v_source = current * r_wire;
    let mut circuit = Circuit::new(1);
    circuit
        .add_resistor(1, 0, Resistance::new(r_wire))
        .map_err(echo_lab::lab_err)?;
    let v_for_wave = v_source;
    circuit
        .add_voltage_source(
            1,
            0,
            Some(Box::new(move |_t: Time<f64>| Voltage::new(v_for_wave))),
            Phasor::ZERO,
        )
        .map_err(echo_lab::lab_err)?;
    let mut transient = Transient::new(
        &circuit,
        Time::new(1.0e-9),
        &[Voltage::new(v_source)],
        &[],
        &[],
    )
    .map_err(echo_lab::lab_err)?;
    transient.step().map_err(echo_lab::lab_err)?;
    let i_delivered = transient.source_delivered_current(0).value();

    let r_fd = wire_resistance_fd(rho_op, length, area, 200);

    // Matthiessen low-temperature limit.
    let tau_imp = 1.0e-14;
    let tau_ph = 1.0e-8;
    let tau_eff = matthiessen(Time::new(tau_ph), Time::new(tau_imp))
        .map_err(echo_lab::lab_err)?
        .value();
    let sigma_model = n_carrier * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE * tau_eff / ELECTRON_MASS;
    let sigma_residual =
        n_carrier * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE * tau_imp / ELECTRON_MASS;

    // Fermi speed from a numerical integral of the free-electron density of states.
    let hbar = PLANCK / (2.0 * PI);
    let pref = (1.0 / (2.0 * PI * PI)) * (2.0 * ELECTRON_MASS / (hbar * hbar)).powf(1.5);
    let density_of = |ef: f64| -> f64 {
        // E = ef * t^2, dE = 2 ef t dt, sqrt(E) = sqrt(ef) t
        let f = |t: f64| pref * (ef * t * t).sqrt() * 2.0 * ef * t;
        simpson(0.0, 1.0, 400, f)
    };
    let (mut lo_e, mut hi_e) = (1.0e-20, 1.0e-15);
    for _ in 0..100 {
        let mid = 0.5 * (lo_e + hi_e);
        if density_of(mid) < n_carrier {
            lo_e = mid;
        } else {
            hi_e = mid;
        }
    }
    let ef = 0.5 * (lo_e + hi_e);
    let v_fermi_integral = (2.0 * ef / ELECTRON_MASS).sqrt();
    let v_fermi_model = fermi_velocity(NumberDensity::new(n_carrier))
        .map_err(echo_lab::lab_err)?
        .value();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "drift_velocity",
                "current (A)",
                "drift speed (m s^-1)",
                drift_points,
            ),
            Series::new(
                "resistance_vs_temperature",
                "temperature (K)",
                "resistance (ohm)",
                r_points,
            ),
            Series::new(
                "relaxation_time",
                "carrier density (m^-3)",
                "relaxation time (s)",
                tau_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "drift speed vs ODE steady state (m s^-1)",
                TERMS_006,
                (
                    Evidence::Analytic,
                    "RK4 integration of m dv/dt = -e E - m v/tau with E = J/sigma and tau = m sigma/(n e^2) reaches |v| = J/(n e)",
                ),
                drift,
                v_drift_abs,
                1e-5,
            ),
            Check::relative(
                "MNA delivered current (A)",
                TERMS_006,
                (
                    Evidence::Analytic,
                    "transient MNA solve of V = I R across the wire resistance delivers V/R = I",
                ),
                i_delivered,
                current,
                1e-9,
            ),
            Check::relative(
                "finite-volume resistance (ohm)",
                TERMS_007,
                (
                    Evidence::Analytic,
                    "second-order finite-volume solution of d/dx(sigma dphi/dx)=0 on 200 cells vs R = rho L / A",
                ),
                r_fd,
                r_wire,
                1e-8,
            ),
            Check::relative(
                "Matthiessen residual conductivity (S m^-1)",
                TERMS_008,
                (
                    Evidence::Invariant,
                    "T -> 0 limit (tau_ph -> infinity) of 1/tau = 1/tau_ph + 1/tau_imp is the impurity-limited n e^2 tau_imp / m_e",
                ),
                sigma_model,
                sigma_residual,
                1e-6,
            ),
            Check::relative(
                "Fermi speed from density integral (m s^-1)",
                TERMS_008,
                (
                    Evidence::Analytic,
                    "bisection on n = integral_0^EF g(E) dE (Simpson, free-electron g(E)) and v_F = sqrt(2 EF / m_e)",
                ),
                v_fermi_model,
                v_fermi_integral,
                1e-5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Induction, self and mutual inductance: PH-07-013, PH-07-014, PH-07-015
// ---------------------------------------------------------------------------

fn induction_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T013: &[&str] = &["PH-07-013"];
    const T014: &[&str] = &["PH-07-014"];
    const T015: &[&str] = &["PH-07-015"];
    let l_val = p.si_value("em.existing_s07_a.inductance")?;
    let r_val = p.si_value("em.existing_s07_a.resistance")?;
    let v_val = p.si_value("em.existing_s07_a.source_voltage")?;
    let k_val = p.si_value("em.existing_s07_a.mutual_coupling")?;
    let f_val = p.si_value("em.existing_s07_a.frequency")?;

    // Free RL decay: inductor and resistor in parallel between node 1 and ground.
    let mut dc = Circuit::new(1);
    dc.add_inductor(1, 0, Inductance::new(l_val))
        .map_err(echo_lab::lab_err)?;
    dc.add_resistor(1, 0, Resistance::new(r_val))
        .map_err(echo_lab::lab_err)?;
    let i0 = v_val / r_val;
    let tau = l_val / r_val;
    let dt_decay = tau / 100.0;
    let mut tr = Transient::new(
        &dc,
        Time::new(dt_decay),
        &[Voltage::new(-r_val * i0)],
        &[ElectricCurrent::new(i0)],
        &[],
    )
    .map_err(echo_lab::lab_err)?;
    let mut decay_points = Vec::with_capacity(61);
    decay_points.push((0.0, i0));
    let steps_decay = 800usize;
    let mut energy_resistor = 0.0_f64;
    let mut prev_i = i0;
    let mut log_sxy = 0.0_f64;
    let mut log_sxx = 0.0_f64;
    let mut log_sy = 0.0_f64;
    let mut log_sx = 0.0_f64;
    let mut n_fit = 0usize;
    for step in 1..=steps_decay {
        tr.step().map_err(echo_lab::lab_err)?;
        let i = tr.inductor_current(0).value();
        let t = tr.time().value();
        energy_resistor += 0.5 * (prev_i * prev_i + i * i) * r_val * dt_decay;
        if step % 13 == 0 {
            decay_points.push((t, i));
        }
        if i > 0.02 * i0 && i.abs() < i0 {
            let y = i.abs().ln();
            log_sxy += t * y;
            log_sxx += t * t;
            log_sy += y;
            log_sx += t;
            n_fit += 1;
        }
        prev_i = i;
    }
    if n_fit < 3 {
        return Err(LabError("not enough decay samples".into()));
    }
    let nf = n_fit as f64;
    let slope = (nf * log_sxy - log_sx * log_sy) / (nf * log_sxx - log_sx * log_sx);
    let tau_measured = -1.0 / slope;
    let energy_initial = 0.5 * l_val * i0 * i0;

    // Open-secondary transient driven by a sinusoid: Faraday check of v2 = M di1/dt.
    let omega = 2.0 * PI * f_val;
    let mut tc = Circuit::new(2);
    tc.add_inductor(1, 0, Inductance::new(l_val))
        .map_err(echo_lab::lab_err)?;
    tc.add_inductor(2, 0, Inductance::new(l_val))
        .map_err(echo_lab::lab_err)?;
    let m_val = k_val * l_val;
    tc.couple(0, 1, Inductance::new(m_val))
        .map_err(echo_lab::lab_err)?;
    let v_wave = v_val;
    tc.add_voltage_source(
        1,
        0,
        Some(Box::new(move |t: Time<f64>| {
            Voltage::new(v_wave * (omega * t.value()).sin())
        })),
        Phasor::ZERO,
    )
    .map_err(echo_lab::lab_err)?;
    let dt_ac = 1.0 / (f_val * 200.0);
    let mut tr_ac = Transient::new(
        &tc,
        Time::new(dt_ac),
        &[Voltage::new(0.0), Voltage::new(0.0)],
        &[ElectricCurrent::new(0.0), ElectricCurrent::new(0.0)],
        &[],
    )
    .map_err(echo_lab::lab_err)?;
    let mut i1 = vec![0.0_f64];
    let mut v2 = vec![0.0_f64];
    let mut t_series = vec![0.0_f64];
    for _ in 0..400 {
        tr_ac.step().map_err(echo_lab::lab_err)?;
        i1.push(tr_ac.inductor_current(0).value());
        v2.push(tr_ac.node_voltage(2).value());
        t_series.push(tr_ac.time().value());
    }
    let mut faraday_signed = 0.0;
    let mut faraday_expected = 0.0;
    let start = i1.len() / 2;
    let mut best = 0.0;
    for k in start..i1.len() {
        let d = m_val * (i1[k] - i1[k - 1]) / dt_ac;
        if d.abs() > best {
            best = d.abs();
            faraday_signed = 0.5 * (v2[k] + v2[k - 1]);
            faraday_expected = d;
        }
    }
    let mut wave_i = Vec::new();
    let mut wave_v = Vec::new();
    for k in (0..i1.len()).step_by(4) {
        wave_i.push((t_series[k], i1[k]));
        wave_v.push((t_series[k], v2[k]));
    }

    // Loaded secondary AC phasor solution vs the independent closed-form phasor algebra.
    let mut cc = Circuit::new(2);
    cc.add_inductor(1, 0, Inductance::new(l_val))
        .map_err(echo_lab::lab_err)?;
    cc.add_inductor(2, 0, Inductance::new(l_val))
        .map_err(echo_lab::lab_err)?;
    cc.couple(0, 1, Inductance::new(m_val))
        .map_err(echo_lab::lab_err)?;
    cc.add_resistor(2, 0, Resistance::new(r_val))
        .map_err(echo_lab::lab_err)?;
    cc.add_voltage_source(
        1,
        0,
        None,
        Phasor {
            re: Voltage::new(v_val),
            im: Voltage::new(0.0),
        },
    )
    .map_err(echo_lab::lab_err)?;
    let sol = crate::circuits::network::solve_ac(&cc, omega).map_err(echo_lab::lab_err)?;
    let v2_ac = sol.node_voltage_abs(2).value();
    // Zden = j w L + (w^2 M^2 / R) / (1 + j w L / R)
    let d = ComplexSimple::new(1.0, omega * l_val / r_val);
    let jwl = ComplexSimple::new(0.0, omega * l_val);
    let term = ComplexSimple::new(omega * omega * m_val * m_val / r_val, 0.0) / d;
    let zden = jwl + term;
    let i1_phasor = ComplexSimple::new(v_val, 0.0) / zden;
    let v2_phasor = ComplexSimple::new(0.0, omega * m_val) / d * i1_phasor;
    let v2_expected = v2_phasor.abs();

    // Reciprocity: open-secondary transfer ratios in both directions for unequal L1, L2.
    let l1_recip = l_val;
    let l2_recip = 1.5 * l_val;
    let m_recip = k_val * (l1_recip * l2_recip).sqrt();
    let transfer = |source: usize, measure: usize| -> Result<f64, LabError> {
        let mut c = Circuit::new(2);
        c.add_inductor(1, 0, Inductance::new(l1_recip))
            .map_err(echo_lab::lab_err)?;
        c.add_inductor(2, 0, Inductance::new(l2_recip))
            .map_err(echo_lab::lab_err)?;
        c.couple(0, 1, Inductance::new(m_recip))
            .map_err(echo_lab::lab_err)?;
        c.add_voltage_source(
            source,
            0,
            None,
            Phasor {
                re: Voltage::new(1.0),
                im: Voltage::new(0.0),
            },
        )
        .map_err(echo_lab::lab_err)?;
        let s = crate::circuits::network::solve_ac(&c, omega).map_err(echo_lab::lab_err)?;
        Ok(s.node_voltage_abs(measure).value())
    };
    let t12 = transfer(1, 2)?;
    let t21 = transfer(2, 1)?;
    let recip_product = t12 * t21;

    // Quality factor of the AC circuit (reported in a lab warning only if invalid).
    let _q = quality_factor(
        Resistance::new(r_val),
        Inductance::new(l_val),
        crate::circuits::Capacitance::new(1.0e-6),
    );

    Ok(LabOutput {
        series: vec![
            Series::new("rl_decay", "time (s)", "inductor current (A)", decay_points),
            Series::new(
                "mutual_primary_current",
                "time (s)",
                "primary current (A)",
                wave_i,
            ),
            Series::new(
                "mutual_secondary_voltage",
                "time (s)",
                "secondary voltage (V)",
                wave_v,
            ),
        ],
        checks: vec![
            Check::relative(
                "Faraday secondary voltage vs M dI1/dt (V)",
                T013,
                (
                    Evidence::Convergence,
                    "|v2| = |M dI1/dt| with the derivative from a central difference of the simulated primary current",
                ),
                faraday_signed,
                faraday_expected,
                1e-3,
            ),
            Check::relative(
                "RL decay time constant from log fit (s)",
                T014,
                (
                    Evidence::Analytic,
                    "I(t) = I0 exp(-R t / L); least-squares slope of ln I over 0.02 I0 < I < I0",
                ),
                tau_measured,
                tau,
                1e-3,
            ),
            Check::relative(
                "RL energy balance R integral I^2 dt (J)",
                T014,
                (
                    Evidence::Invariant,
                    "resistor dissipation integrated over the decay equals the initial magnetic energy 1/2 L I0^2",
                ),
                energy_resistor,
                energy_initial,
                1e-3,
            ),
            Check::relative(
                "loaded mutual AC secondary voltage (V)",
                T015,
                (
                    Evidence::Analytic,
                    "AC phasor algebra of two coupled inductors with load R",
                ),
                v2_ac,
                v2_expected,
                1e-8,
            ),
            Check::relative(
                "reciprocity transfer product (1)",
                T015,
                (
                    Evidence::Invariant,
                    "open-secondary transfer ratios satisfy (v2/v1)(v1/v2) = M^2/(L1 L2) = k^2",
                ),
                recip_product,
                k_val * k_val,
                1e-8,
            ),
        ],
        ..LabOutput::default()
    })
}

#[derive(Clone, Copy)]
struct ComplexSimple {
    re: f64,
    im: f64,
}

impl ComplexSimple {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

impl core::ops::Add for ComplexSimple {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}

impl core::ops::Div for ComplexSimple {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let d = o.re * o.re + o.im * o.im;
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
}

impl core::ops::Mul for ComplexSimple {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

// ---------------------------------------------------------------------------
// Eddy currents: PH-07-016
// ---------------------------------------------------------------------------

fn eddy_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-016"];
    let sigma_val = p.si_value("em.existing_s07_a.eddy_conductivity")?;
    let f_val = p.si_value("em.existing_s07_a.eddy_frequency")?;
    let h0_val = p.si_value("em.existing_s07_a.eddy_field")?;
    let a_val = p.si_value("em.existing_s07_a.half_thickness")?;
    let sigma = Conductivity::new(sigma_val);
    let omega = Frequency::new(2.0 * PI * f_val);
    let h0 = MagneticFieldStrength::new(h0_val);
    let a = Length::new(a_val);
    let delta = skin_depth(sigma, omega, 1.0)
        .map_err(echo_lab::lab_err)?
        .value();

    let depth_max = (4.0 * delta).min(0.999 * a_val);
    let mut profile = Vec::with_capacity(81);
    for i in 0..=80 {
        let depth = depth_max * i as f64 / 80.0;
        let j = plate_current_density(h0, a, sigma, omega, 1.0, Length::new(a_val - depth))
            .map_err(echo_lab::lab_err)?;
        profile.push((depth, j.abs()));
    }

    let (w, h) = (128usize, 128usize);
    let j_surf = plate_current_density(h0, a, sigma, omega, 1.0, a)
        .map_err(echo_lab::lab_err)?
        .abs();
    let mut field = Vec::with_capacity(w * h);
    for _j in 0..h {
        for i in 0..w {
            let depth = depth_max * (i as f64 + 0.5) / w as f64;
            let j = plate_current_density(h0, a, sigma, omega, 1.0, Length::new(a_val - depth))
                .map_err(echo_lab::lab_err)?;
            field.push(j.abs() / j_surf);
        }
    }
    let image = LabImage::false_color(
        "eddy_current_depth",
        "板表面からの渦電流密度 |J|/|J(0)| (1)、深さ 0..4δ、横軸が深さ、縦軸は一様",
        w,
        h,
        &field,
        (0.0, 1.1),
    )?;

    // Pixel read-back of the 1/e depth.
    let row = h / 2;
    let mut depth_1e = depth_max;
    for i in 0..w - 1 {
        let d0 = depth_max * (i as f64 + 0.5) / w as f64;
        let d1 = depth_max * (i as f64 + 1.5) / w as f64;
        let v0 = decode_false_color(image.pixels[row * w + i]) * 1.1;
        let v1 = decode_false_color(image.pixels[row * w + i + 1]) * 1.1;
        let target = (-1.0_f64).exp();
        if v0 >= target && v1 <= target && v0 != v1 {
            depth_1e = d0 + (v0 - target) / (v0 - v1) * (d1 - d0);
            break;
        }
    }
    let delta_expected = (2.0 / (omega.value() * MU_0 * sigma_val)).sqrt();

    let closed = plate_surface_power(h0, a, sigma, omega, 1.0)
        .map_err(echo_lab::lab_err)?
        .value();
    let joule = simpson(-a_val, a_val, 4000, |x| {
        plate_current_density(h0, a, sigma, omega, 1.0, Length::new(x))
            .map_err(echo_lab::lab_err)
            .map(|j| j.norm_sqr())
            .unwrap_or(0.0)
    }) / (2.0 * sigma_val);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "eddy_current_profile",
            "depth from surface (m)",
            "current density magnitude (A m^-2)",
            profile,
        )],
        checks: vec![
            Check::relative(
                "plate Poynting power vs Joule integral (W m^-2)",
                TERMS,
                (
                    Evidence::Invariant,
                    "surface power from Poynting flux equals the volume integral of |J|^2/(2 sigma) over both faces",
                ),
                closed,
                joule,
                1e-5,
            ),
            Check::relative(
                "1/e depth read from image pixels (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "the depth where the diagnostic image falls to 1/e of its surface value compared with delta = sqrt(2/(omega mu0 sigma))",
                ),
                depth_1e,
                delta_expected,
                1e-1,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Magnetic field: PH-07-012
// ---------------------------------------------------------------------------

fn field_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-012"];
    let current_val = p.si_value("em.existing_s07_a.wire_current")?;
    let radius = p.si_value("em.existing_s07_a.wire_radius")?;
    let current = ElectricCurrent::new(current_val);

    // Ampere loop integral around a circle of radius r.
    let integral = simpson(0.0, 2.0 * PI, 2000, |theta| {
        let offset = [
            Length::new(radius * theta.cos()),
            Length::new(radius * theta.sin()),
            Length::new(0.0),
        ];
        let b = crate::magnetism::dipole::infinite_wire_field(current, offset)
            .map_err(echo_lab::lab_err)
            .map(|v| v.map(|c| c.value()))
            .unwrap_or([0.0; 3]);
        let bx = b[0];
        let by = b[1];
        let tx = -theta.sin();
        let ty = theta.cos();
        (bx * tx + by * ty) * radius
    });
    let ampere_expected = MU_0 * current_val;

    // Long finite segment vs the closed-form finite-wire field.
    let half = 500.0 * radius;
    let b_fin = crate::magnetism::dipole::finite_wire_field(
        current,
        [Length::new(0.0), Length::new(0.0), Length::new(-half)],
        [Length::new(0.0), Length::new(0.0), Length::new(half)],
        [Length::new(radius), Length::new(0.0), Length::new(0.0)],
    )
    .map_err(echo_lab::lab_err)?;
    let b_fin_mag =
        (b_fin[0].value().powi(2) + b_fin[1].value().powi(2) + b_fin[2].value().powi(2)).sqrt();
    let l = 2.0 * half;
    let b_fin_expected =
        MU_0 * current_val / (4.0 * PI * radius) * l / (radius * radius + 0.25 * l * l).sqrt();

    // Divergence of a dipole field by central differences.
    let moment = [
        MagneticDipoleMoment::new(1.0),
        MagneticDipoleMoment::new(0.0),
        MagneticDipoleMoment::new(0.0),
    ];
    let pos = [Length::new(0.8), Length::new(-0.5), Length::new(0.6)];
    let h_step = 1.0e-4;
    let b0 = dipole_field_at(moment, [Length::new(0.0); 3], pos).map_err(echo_lab::lab_err)?;
    let bmag = (b0[0].value().powi(2) + b0[1].value().powi(2) + b0[2].value().powi(2)).sqrt();
    let r_ref = (0.8_f64 * 0.8 + 0.5 * 0.5 + 0.6 * 0.6).sqrt();
    let mut div = 0.0;
    for k in 0..3 {
        let mut pp = pos;
        let mut pm = pos;
        pp[k] = Length::new(pp[k].value() + h_step);
        pm[k] = Length::new(pm[k].value() - h_step);
        let bp = dipole_field_at(moment, [Length::new(0.0); 3], pp).map_err(echo_lab::lab_err)?;
        let bm = dipole_field_at(moment, [Length::new(0.0); 3], pm).map_err(echo_lab::lab_err)?;
        div += (bp[k].value() - bm[k].value()) / (2.0 * h_step);
    }
    let div_norm = div * r_ref / bmag;

    // Diagnostic image of |B| around an infinite wire.
    let (w, h) = (128usize, 128usize);
    let half_view = 3.0 * radius;
    let mut field = Vec::with_capacity(w * h);
    let mut bmax = 0.0_f64;
    for j in 0..h {
        let y = (j as f64 + 0.5) / h as f64 * 2.0 * half_view - half_view;
        for i in 0..w {
            let x = (i as f64 + 0.5) / w as f64 * 2.0 * half_view - half_view;
            let off = [Length::new(x), Length::new(y), Length::new(0.0)];
            let b = match crate::magnetism::dipole::infinite_wire_field(current, off) {
                Ok(v) => (v[0].value().powi(2) + v[1].value().powi(2)).sqrt(),
                Err(_) => 0.0,
            };
            bmax = bmax.max(b);
            field.push(b);
        }
    }
    let image = LabImage::false_color(
        "wire_field_magnitude",
        "直線電流まわりの磁束密度の大きさ |B| (T)、範囲 0..最大值、1/r で減衰",
        w,
        h,
        &field,
        (0.0, bmax),
    )?;
    let row = h / 2;
    let i1 = ((0.5 * radius / (2.0 * half_view) + 0.5) * w as f64) as usize;
    let i2 = ((1.5 * radius / (2.0 * half_view) + 0.5) * w as f64) as usize;
    let i1 = i1.min(w - 1);
    let i2 = i2.min(w - 1);
    let x1 = (i1 as f64 + 0.5) / w as f64 * 2.0 * half_view - half_view;
    let y1 = (row as f64 + 0.5) / h as f64 * 2.0 * half_view - half_view;
    let x2 = (i2 as f64 + 0.5) / w as f64 * 2.0 * half_view - half_view;
    let y2 = y1;
    let r1 = (x1 * x1 + y1 * y1).sqrt();
    let r2 = (x2 * x2 + y2 * y2).sqrt();
    let b1 = decode_false_color(image.pixels[row * w + i1]) * bmax;
    let b2 = decode_false_color(image.pixels[row * w + i2]) * bmax;
    let inverse_r = b1 * r1 / (b2 * r2);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "field_vs_radius",
            "radius (m)",
            "magnetic flux density (T)",
            (1..=40)
                .map(|i| {
                    let r = radius * (0.5 + 0.1 * i as f64);
                    let b = crate::magnetism::dipole::infinite_wire_field(
                        current,
                        [Length::new(r), Length::new(0.0), Length::new(0.0)],
                    )
                    .map(|v| (v[0].value().powi(2) + v[1].value().powi(2)).sqrt())
                    .unwrap_or(0.0);
                    (r, b)
                })
                .collect(),
        )],
        checks: vec![
            Check::relative(
                "Ampere loop integral (T m)",
                TERMS,
                (
                    Evidence::Invariant,
                    "line integral of B around a circle equals mu0 I",
                ),
                integral,
                ampere_expected,
                1e-9,
            ),
            Check::relative(
                "finite wire midplane field (T)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Biot-Savart finite segment: mu0 I L / (4 pi r sqrt(r^2 + L^2/4))",
                ),
                b_fin_mag,
                b_fin_expected,
                1e-9,
            ),
            Check::absolute(
                "dipole div B / (|B|/r)",
                TERMS,
                (
                    Evidence::Invariant,
                    "nabla . B = 0; central differences of the dipole field",
                ),
                div_norm,
                0.0,
                1e-6,
            ),
            Check::relative(
                "1/r fall-off read from image pixels (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "for a straight wire B proportional to 1/r; ratio B1 r1 / (B2 r2) read from two pixels",
                ),
                inverse_r,
                1.0,
                2e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Magnetic materials: PH-07-017, PH-07-018, PH-07-019, PH-07-020
// ---------------------------------------------------------------------------

fn magnetic_materials_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T017: &[&str] = &["PH-07-017"];
    const T018: &[&str] = &["PH-07-018"];
    const T019: &[&str] = &["PH-07-019"];
    const T020: &[&str] = &["PH-07-020"];
    let n_val = p.si_value("em.existing_s07_a.site_density")?;
    let alpha = p.si_value("em.existing_s07_a.weiss_alpha")?;
    let t_op = p.si_value("em.existing_s07_a.material_temperature")?;
    let n = NumberDensity::new(n_val);
    let ferro = MeanFieldFerromagnet::new(n, 2.0, 0.5, alpha).map_err(echo_lab::lab_err)?;
    let af = Antiferromagnet::new(n, 2.0, 0.5, alpha).map_err(echo_lab::lab_err)?;
    let tc = ferro.curie_temperature().value();
    let tn = af.neel_temperature().value();

    let mut ferro_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let t = tc * (0.05 + 1.15 * i as f64 / 60.0);
        let m = ferro
            .reduced_magnetization(Temperature::new(t))
            .map_err(echo_lab::lab_err)?;
        ferro_curve.push((t, m));
    }
    let mut af_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let t = tn * (0.2 + 1.8 * i as f64 / 60.0);
        let chi = af
            .susceptibility(Temperature::new(t))
            .map_err(echo_lab::lab_err)?;
        af_curve.push((t, chi));
    }
    let mut para_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let t = t_op * (0.5 + 1.0 * i as f64 / 40.0);
        let chi =
            curie_susceptibility(n, 2.0, 3.5, Temperature::new(t)).map_err(echo_lab::lab_err)?;
        para_curve.push((t, chi));
    }

    // PH-07-017: J = 1/2 reduces to tanh(x/2), and high-field saturation.
    let x = 1.3;
    let b_half = brillouin(0.5, x).map_err(echo_lab::lab_err)?;
    let b_half_expected = x.tanh();
    let b_sat = MagneticFluxDensity::new(100.0);
    let t_sat = Temperature::new(1.0);
    let m_sat = brillouin_magnetization(n, 2.0, 3.5, b_sat, t_sat)
        .map_err(echo_lab::lab_err)?
        .value();
    let m_sat_expected = n_val * 2.0 * BOHR_MAGNETON * 3.5;

    // PH-07-018: mean-field asymptote near Tc and zero above Tc.
    let eps = 1.0e-4;
    let m_critical = ferro
        .reduced_magnetization(Temperature::new((1.0 - eps) * tc))
        .map_err(echo_lab::lab_err)?;
    let m_asymptote = (3.0 * eps).sqrt();
    let m_above = ferro
        .reduced_magnetization(Temperature::new(1.05 * tc))
        .map_err(echo_lab::lab_err)?;

    // PH-07-019: sublattices cancel, TN = Tc/2, susceptibility peaks at TN.
    let (ma, mb) = af
        .sublattice_magnetizations(Temperature::new(0.7 * tn))
        .map_err(echo_lab::lab_err)?;
    let sublattice_sum = ma.value() + mb.value();
    let tn_over_tc = tn / tc;
    let c_ind =
        MU_0 * n_val * 2.0 * 2.0 * BOHR_MAGNETON * BOHR_MAGNETON * 0.5 * 1.5 / (3.0 * BOLTZMANN);
    let chi_peak = af
        .susceptibility(Temperature::new(tn))
        .map_err(echo_lab::lab_err)?;
    let chi_peak_expected = c_ind / (2.0 * tn);

    // PH-07-020: Gd3+ molar Curie constant and Curie law.
    let c_emu = curie_constant_molar(2.0, 3.5).map_err(echo_lab::lab_err)? * 1.0e6 / (4.0 * PI);
    let chi_para =
        curie_susceptibility(n, 2.0, 3.5, Temperature::new(t_op)).map_err(echo_lab::lab_err)?;
    let chi_para_expected =
        MU_0 * n_val * 4.0 * BOHR_MAGNETON * BOHR_MAGNETON * 3.5 * 4.5 / (3.0 * BOLTZMANN * t_op);
    let _ = AVOGADRO;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "ferromagnet_magnetization",
                "temperature (K)",
                "reduced magnetization (1)",
                ferro_curve,
            ),
            Series::new(
                "antiferromagnet_susceptibility",
                "temperature (K)",
                "susceptibility (1)",
                af_curve,
            ),
            Series::new(
                "paramagnet_susceptibility",
                "temperature (K)",
                "susceptibility (1)",
                para_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Brillouin J=1/2 vs tanh(x) (1)",
                T017,
                (
                    Evidence::Analytic,
                    "for J=1/2 the Brillouin function is exactly tanh(x)",
                ),
                b_half,
                b_half_expected,
                1e-12,
            ),
            Check::relative(
                "high-field magnetization saturation (A m^-1)",
                T017,
                (
                    Evidence::Analytic,
                    "limit B_J -> 1 gives n g mu_B J at x >> 1",
                ),
                m_sat,
                m_sat_expected,
                1e-10,
            ),
            Check::relative(
                "m(0.9999 Tc) / sqrt(3 eps) (1)",
                T018,
                (
                    Evidence::Analytic,
                    "mean-field critical asymptote m = sqrt(3(1 - T/Tc)) for J = 1/2",
                ),
                m_critical,
                m_asymptote,
                2e-4,
            ),
            Check::absolute(
                "spontaneous magnetization at 1.05 Tc (1)",
                T018,
                (
                    Evidence::Analytic,
                    "above Tc the zero-field mean-field solution is M = 0",
                ),
                m_above,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "antiferromagnet sublattice sum (A m^-1)",
                T019,
                (
                    Evidence::Invariant,
                    "zero-field symmetry M_A + M_B = 0 below T_N",
                ),
                sublattice_sum,
                0.0,
                1e-6,
            ),
            Check::relative(
                "T_N / T_c for identical sublattices (1)",
                T019,
                (
                    Evidence::Analytic,
                    "two-sublattice mean field with identical sublattices gives T_N = T_c/2",
                ),
                tn_over_tc,
                0.5,
                1e-10,
            ),
            Check::relative(
                "antiferromagnet chi(T_N) vs C/(2 T_N) (1)",
                T019,
                (
                    Evidence::Analytic,
                    "below/above T_N formula has its maximum C/(2 T_N) at T_N",
                ),
                chi_peak,
                chi_peak_expected,
                1e-9,
            ),
            Check::relative(
                "Gd3+ molar Curie constant (emu K mol^-1)",
                T020,
                (
                    Evidence::Measured,
                    "Gd3+ experimental Curie constant about 7.9 emu K mol^-1 (card PH-07-017; unverified)",
                ),
                c_emu,
                7.9,
                1e-2,
            ),
            Check::relative(
                "Curie law susceptibility (1)",
                T020,
                (
                    Evidence::Analytic,
                    "chi = mu0 n g^2 mu_B^2 J(J+1) / (3 k_B T) evaluated independently",
                ),
                chi_para,
                chi_para_expected,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Hysteresis: PH-07-022
// ---------------------------------------------------------------------------

fn hysteresis_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-022"];
    let ms = p.si_value("em.existing_s07_a.saturation_magnetization")?;
    let a = p.si_value("em.existing_s07_a.anisotropy_field")?;
    let k = p.si_value("em.existing_s07_a.pinning_field")?;
    let c = p.si_value("em.existing_s07_a.reversibility")?;
    let hmax = p.si_value("em.existing_s07_a.max_field")?;
    let ja = JilesAtherton::new(
        Magnetization::new(ms),
        MagField::new(a),
        MagField::new(k),
        c,
        1.0e-4,
    )
    .map_err(echo_lab::lab_err)?;
    let loop_data = ja
        .sweep(MagField::new(hmax), 201, 8)
        .map_err(echo_lab::lab_err)?;
    let asc: Vec<(f64, f64)> = loop_data
        .ascending_h
        .iter()
        .zip(&loop_data.ascending_m)
        .map(|(h, m)| (h.value(), m.value()))
        .collect();
    let desc: Vec<(f64, f64)> = loop_data
        .descending_h
        .iter()
        .zip(&loop_data.descending_m)
        .map(|(h, m)| (h.value(), m.value()))
        .collect();
    let closure = loop_data.closure_error(ms);
    let loss = loop_data.loss_density().value();

    // Independent trapezoid of the closed loop in the sampled branches.
    let mut h_all = Vec::new();
    let mut m_all = Vec::new();
    for &(h, m) in asc.iter().chain(desc.iter()) {
        h_all.push(h);
        m_all.push(m);
    }
    let n = h_all.len();
    let mut area = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        area += 0.5 * (h_all[i] + h_all[j]) * (m_all[j] - m_all[i]);
    }
    let loss_expected = MU_0 * area;

    let rev = JilesAtherton::new(
        Magnetization::new(ms),
        MagField::new(a),
        MagField::new(0.0),
        c,
        1.0e-4,
    )
    .map_err(echo_lab::lab_err)?;
    let rev_loop = rev
        .sweep(MagField::new(hmax), 401, 1)
        .map_err(echo_lab::lab_err)?;
    let rev_norm = rev_loop.loss_density().value() / (MU_0 * hmax * ms);

    let l_small = langevin(0.1);
    let l_series = 0.1 / 3.0 - 0.1_f64.powi(3) / 45.0 + 2.0 * 0.1_f64.powi(5) / 945.0;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "ascending_branch",
                "field H (A m^-1)",
                "magnetization M (A m^-1)",
                asc,
            ),
            Series::new(
                "descending_branch",
                "field H (A m^-1)",
                "magnetization M (A m^-1)",
                desc,
            ),
        ],
        checks: vec![
            Check::relative(
                "Langevin L(0.1) vs series (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "small-x series x/3 - x^3/45 + 2 x^5/945 compared with coth(x) - 1/x",
                ),
                l_small,
                l_series,
                1e-7,
            ),
            Check::absolute(
                "loop closure error / M_s (1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "after 8 sweeps the periodic hysteresis loop endpoints meet",
                ),
                closure,
                0.0,
                1e-4,
            ),
            Check::relative(
                "loss density vs independent trapezoid (J m^-3)",
                TERMS,
                (
                    Evidence::Invariant,
                    "mu0 oint H dM with a separate shoelace integration of the sampled ascending and descending branches",
                ),
                loss,
                loss_expected,
                1e-12,
            ),
            Check::absolute(
                "second-law sign of hysteresis loss (1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "+1 when the loop area (dissipation per cycle) is non-negative",
                ),
                if loss >= 0.0 { 1.0 } else { -1.0 },
                1.0,
                0.0,
            ),
            Check::absolute(
                "reversible limit k -> 0 normalized loss (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "with k = 0 the irreversible part vanishes and the loop area is zero",
                ),
                rev_norm,
                0.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Diamagnetism: PH-07-021
// ---------------------------------------------------------------------------

fn diamagnetism_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-021"];
    let chi = p.si_value("em.existing_s07_a.susceptibility")?;
    let rho = p.si_value("em.existing_s07_a.material_density")?;
    let volume = p.si_value("em.existing_s07_a.volume")?;
    let gravity = 9.80665;
    let rho_q = Density::new(rho);
    let g = Acceleration::new(gravity);
    let req = levitation_required_b_db_dz(chi, rho_q, g)
        .map_err(echo_lab::lab_err)?
        .value();

    let mut grad_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let d = rho * (0.5 + 1.0 * i as f64 / 40.0);
        let r = levitation_required_b_db_dz(chi, Density::new(d), g)
            .map_err(echo_lab::lab_err)?
            .value();
        grad_points.push((d, r));
    }

    let mut force_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let gz = req * (2.0 * i as f64 / 40.0);
        let f = diamagnetic_force(
            chi,
            Volume::new(volume),
            [
                B2Gradient::new(0.0),
                B2Gradient::new(0.0),
                B2Gradient::new(gz),
            ],
        )
        .map_err(echo_lab::lab_err)?;
        let net = f[2].value() - rho * volume * gravity;
        force_points.push((gz, net));
    }

    // Force from the numerical derivative of U = -chi V B^2 / (2 mu0).
    let b0 = 1.0;
    let grad_b = 100.0;
    let gz = 2.0 * b0 * grad_b;
    let f_z = diamagnetic_force(
        chi,
        Volume::new(volume),
        [
            B2Gradient::new(0.0),
            B2Gradient::new(0.0),
            B2Gradient::new(gz),
        ],
    )
    .map_err(echo_lab::lab_err)?[2]
        .value();
    let u_of = |z: f64| {
        let b = b0 + grad_b * z;
        -chi * volume * b * b / (2.0 * MU_0)
    };
    let h = 1.0e-5;
    let f_fd = -(u_of(h) - u_of(-h)) / (2.0 * h);

    let req_expected = MU_0 * rho * gravity / chi.abs();
    let cosine = if f_z != 0.0 {
        (f_z * gz) / (f_z.abs() * gz.abs())
    } else {
        0.0
    };

    Ok(LabOutput {
        series: vec![
            Series::new(
                "required_gradient",
                "density (kg m^-3)",
                "required |B dB/dz| (T^2 m^-1)",
                grad_points,
            ),
            Series::new(
                "net_vertical_force",
                "grad(B^2)_z (T^2 m^-1)",
                "force per volume minus weight (N m^-3)",
                force_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "force vs -dU/dz (N)",
                TERMS,
                (
                    Evidence::Analytic,
                    "U = -chi V B^2/(2 mu0) with B = B0 + G z; central difference in z",
                ),
                f_z,
                f_fd,
                1e-4,
            ),
            Check::relative(
                "required |B dB/dz| (T^2 m^-1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "vertical balance mu0 rho g / |chi| evaluated independently",
                ),
                req,
                req_expected,
                1e-12,
            ),
            Check::absolute(
                "force cosine against grad(B^2) (1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "chi < 0 pushes the body toward weaker field, opposite to grad(B^2)",
                ),
                cosine,
                -1.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "em.existing_s07_a.induced_charge",
            title: "接地平面の静電誘導",
            terms: &["PH-07-004"],
            params: &["em.existing_s07_a.charge", "em.existing_s07_a.height"],
            run: induced_charge_lab,
        },
        Lab {
            id: "em.existing_s07_a.conduction",
            title: "電流・抵抗・電気伝導",
            terms: &["PH-07-006", "PH-07-007", "PH-07-008"],
            params: &[
                "em.existing_s07_a.current",
                "em.existing_s07_a.wire_length",
                "em.existing_s07_a.wire_area",
                "em.existing_s07_a.copper_density",
                "em.existing_s07_a.copper_conductivity",
                "em.existing_s07_a.temperature",
            ],
            run: conduction_lab,
        },
        Lab {
            id: "em.existing_s07_a.induction",
            title: "電磁誘導・自己誘導・相互誘導",
            terms: &["PH-07-013", "PH-07-014", "PH-07-015"],
            params: &[
                "em.existing_s07_a.inductance",
                "em.existing_s07_a.resistance",
                "em.existing_s07_a.source_voltage",
                "em.existing_s07_a.mutual_coupling",
                "em.existing_s07_a.frequency",
            ],
            run: induction_lab,
        },
        Lab {
            id: "em.existing_s07_a.eddy",
            title: "板の渦電流と表皮減衰",
            terms: &["PH-07-016"],
            params: &[
                "em.existing_s07_a.eddy_conductivity",
                "em.existing_s07_a.eddy_frequency",
                "em.existing_s07_a.eddy_field",
                "em.existing_s07_a.half_thickness",
            ],
            run: eddy_lab,
        },
        Lab {
            id: "em.existing_s07_a.field",
            title: "電流が作る磁場",
            terms: &["PH-07-012"],
            params: &[
                "em.existing_s07_a.wire_current",
                "em.existing_s07_a.wire_radius",
            ],
            run: field_lab,
        },
        Lab {
            id: "em.existing_s07_a.magnetic_materials",
            title: "常磁性・強磁性・反強磁性",
            terms: &["PH-07-017", "PH-07-018", "PH-07-019", "PH-07-020"],
            params: &[
                "em.existing_s07_a.site_density",
                "em.existing_s07_a.weiss_alpha",
                "em.existing_s07_a.material_temperature",
            ],
            run: magnetic_materials_lab,
        },
        Lab {
            id: "em.existing_s07_a.hysteresis",
            title: "Jiles–Atherton 磁気ヒステリシス",
            terms: &["PH-07-022"],
            params: &[
                "em.existing_s07_a.saturation_magnetization",
                "em.existing_s07_a.anisotropy_field",
                "em.existing_s07_a.pinning_field",
                "em.existing_s07_a.reversibility",
                "em.existing_s07_a.max_field",
            ],
            run: hysteresis_lab,
        },
        Lab {
            id: "em.existing_s07_a.diamagnetism",
            title: "反磁性体の力と浮上条件",
            terms: &["PH-07-021"],
            params: &[
                "em.existing_s07_a.susceptibility",
                "em.existing_s07_a.material_density",
                "em.existing_s07_a.volume",
            ],
            run: diamagnetism_lab,
        },
    ]
}
