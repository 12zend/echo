//! Phenomenon labs of T-0349: electrostatics, charging, dielectrics, discharges,
//! electromechanical coupling and crosstalk.
//!
//! Every check compares the model with an independent route: a numerical PDE or ODE solution,
//! Gauss's law, an analytic formula for a different configuration, a thermodynamic derivative,
//! Fourier analysis, or the T0 closed form against the T1 time-domain solver.
//!
//! Terms: PH-07-001, PH-07-002, PH-07-003, PH-07-005, PH-07-011, PH-07-043, PH-07-044,
//! PH-07-045, PH-07-047, PH-07-068

use core::f64::consts::{E, PI, TAU};

use echo_core::units::{Area, ElectricCharge, Frequency, Length, Pressure, Time};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::electrostatics::crosstalk::{CoupledLine, CrosstalkSettings, simulate_crosstalk};
use crate::electrostatics::dielectric::{parallel_plate_capacitance, slab_fields};
use crate::electrostatics::discharge::{
    breakdown_threshold, discharges, paschen_voltage, rc_discharge,
};
use crate::electrostatics::field::{
    PointCharge, Position, coulomb_force, field_magnitude, leakage_trajectory, point_field,
    quantized_charge, superpose_field,
};
use crate::electrostatics::transducer::{
    coupling_coefficient_sq, electrostriction_ac_trajectory, electrostriction_strain,
    gibbs_energy_density, piezo_charge_direct, piezo_strain_inverse, pyroelectric_trajectory,
};
use crate::electrostatics::tribo::{pair_charge, separate_ramp, separation_voltage};
use crate::electrostatics::{
    Capacitance, Conductivity, ElasticCompliance, ElectricField, ElectrostrictionCoefficient,
    Permittivity, PiezoelectricCoefficient, PyroelectricCoefficient, Resistance,
    SurfaceChargeDensity, TemperatureRate, Voltage,
};
use crate::plasma::constants::EPSILON_0;

const K_REF: f64 = 8.987_551_792_3e9;
const EPS0_REF: f64 = 8.854_187_818_8e-12;

/// All labs of this module.
///
/// Terms: PH-07-001, PH-07-002, PH-07-003, PH-07-005, PH-07-011, PH-07-043, PH-07-044,
/// PH-07-045, PH-07-047, PH-07-068
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "em.electrostatics.field",
            title: "点電荷のクーロン力・電場・帯電と漏洩",
            terms: &["PH-07-001", "PH-07-011", "PH-07-002"],
            params: &[
                "em.electrostatics.applied_charge",
                "em.electrostatics.coulomb_exponent",
                "em.electrostatics.leakage_conductivity",
            ],
            run: field_lab,
        },
        Lab {
            id: "em.electrostatics.dielectric",
            title: "誘電体スラブの分極と電場",
            terms: &["PH-07-003"],
            params: &[
                "em.electrostatics.permittivity_scale",
                "em.electrostatics.applied_field",
            ],
            run: dielectric_lab,
        },
        Lab {
            id: "em.electrostatics.discharge",
            title: "空気間隙の絶縁破壊と RC 放電",
            terms: &["PH-07-005"],
            params: &[
                "em.electrostatics.breakdown_field",
                "em.electrostatics.gap",
                "em.electrostatics.initial_voltage",
                "em.electrostatics.resistance",
                "em.electrostatics.plate_area",
            ],
            run: discharge_lab,
        },
        Lab {
            id: "em.electrostatics.charging",
            title: "接触帯電と平行板の電圧",
            terms: &["PH-07-047"],
            params: &[
                "em.electrostatics.surface_charge_density",
                "em.electrostatics.separation",
                "em.electrostatics.contact_area",
            ],
            run: charging_lab,
        },
        Lab {
            id: "em.electrostatics.transducers",
            title: "圧電・焦電・電歪の線形応答",
            terms: &["PH-07-043", "PH-07-044", "PH-07-045"],
            params: &[
                "em.electrostatics.piezo_d33",
                "em.electrostatics.piezo_stress",
                "em.electrostatics.pyroelectric_coefficient",
                "em.electrostatics.temperature_rate",
                "em.electrostatics.pyroelectric_time_constant",
                "em.electrostatics.electrode_area",
                "em.electrostatics.electrostriction_coefficient",
                "em.electrostatics.ac_field_amplitude",
            ],
            run: transducers_lab,
        },
        Lab {
            id: "em.electrostatics.crosstalk",
            title: "結合線路の近端・遠端クロストーク",
            terms: &["PH-07-068"],
            params: &[
                "em.electrostatics.line_length",
                "em.electrostatics.self_capacitance",
                "em.electrostatics.self_inductance",
                "em.electrostatics.mutual_capacitance_ratio",
                "em.electrostatics.mutual_inductance_ratio",
                "em.electrostatics.rise_time",
                "em.electrostatics.source_voltage",
            ],
            run: crosstalk_lab,
        },
    ]
}

// ---------------------------------------------------------------------------
// Lab: field (PH-07-001, PH-07-011, PH-07-002)
// ---------------------------------------------------------------------------

fn field_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_FIELD: &[&str] = &["PH-07-001", "PH-07-011"];
    const TERMS_CHARGE: &[&str] = &["PH-07-002"];
    let q_val = p.si_value("em.electrostatics.applied_charge")?;
    let exponent = p.si_value("em.electrostatics.coulomb_exponent")?;
    let sigma_c = p.si_value("em.electrostatics.leakage_conductivity")?;
    let q = ElectricCharge::new(q_val);

    // Field decay from the point charge.
    let mut decay = Vec::with_capacity(120);
    for i in 0..120 {
        let r = 0.5 + 4.5 * i as f64 / 119.0;
        let at: Position = [Length::new(r), Length::new(0.0), Length::new(0.0)];
        let source: Position = [Length::new(0.0), Length::new(0.0), Length::new(0.0)];
        let e = field_magnitude(point_field(q, source, at, 1.0, exponent)?);
        decay.push((r, e.value()));
    }

    // Leakage trajectory of the same charged sphere (radius 10 cm).
    let q0 = ElectricCharge::new(q_val);
    let traj = leakage_trajectory(q0, Conductivity::new(sigma_c), 1.0, Time::new(2000.0), 400)?;
    let leak_series: Vec<(f64, f64)> = traj
        .iter()
        .map(|s| (s.time.value(), s.charge.value()))
        .collect();

    // Diagnostic map of log10 |E| around the point charge.
    let w = 192usize;
    let h = 192usize;
    let mut map = Vec::with_capacity(w * h);
    let lo = -0.5_f64;
    let hi = 2.5_f64;
    for j in 0..h {
        let y = -2.0 + 4.0 * (j as f64 + 0.5) / h as f64;
        for i in 0..w {
            let x = -2.0 + 4.0 * (i as f64 + 0.5) / w as f64;
            let at: Position = [Length::new(x), Length::new(y), Length::new(0.0)];
            let source: Position = [Length::new(0.0), Length::new(0.0), Length::new(0.0)];
            let e = field_magnitude(point_field(q, source, at, 1.0, exponent)?);
            map.push((e.value() / 1.0).max(1e-30).log10());
        }
    }
    let image = LabImage::false_color(
        "field_map",
        "log10(|E| / (V m^-1)) in a 4 m × 4 m plane around a point charge; -0.5 to 2.5",
        w,
        h,
        &map,
        (lo, hi),
    )?;

    // Checks.
    let f_card = coulomb_force(
        ElectricCharge::new(1e-6),
        ElectricCharge::new(1e-6),
        Length::new(1.0),
        1.0,
        2.0,
    )?
    .value();

    // Dipole axial field from two superposed point charges vs 2 k p / r^3.
    let d = 1.0e-3_f64;
    let r = 1.0_f64;
    let charges = [
        PointCharge {
            charge: q,
            position: [Length::new(0.5 * d), Length::new(0.0), Length::new(0.0)],
        },
        PointCharge {
            charge: ElectricCharge::new(-q_val),
            position: [Length::new(-0.5 * d), Length::new(0.0), Length::new(0.0)],
        },
    ];
    let at: Position = [Length::new(r), Length::new(0.0), Length::new(0.0)];
    let e_dip = superpose_field(&charges, at, 1.0, 2.0)?;
    let dip_value = e_dip[0].value();
    let dip_expected = 2.0 * K_REF * q_val * d / (r * r * r);

    // Gauss flux through a sphere with the charge off-centre.
    let radius = 1.0_f64;
    let offset = 0.3_f64;
    let src: Position = [Length::new(offset), Length::new(0.0), Length::new(0.0)];
    let gl = gauss_legendre(24)?;
    let n_phi = 64usize;
    let mut flux = 0.0_f64;
    for &(u, wu) in &gl {
        let s = (1.0 - u * u).max(0.0).sqrt();
        for k in 0..n_phi {
            let phi = TAU * (k as f64 + 0.5) / n_phi as f64;
            let (sp, cp) = phi.sin_cos();
            let point: Position = [
                Length::new(radius * s * cp),
                Length::new(radius * s * sp),
                Length::new(radius * u),
            ];
            let e = point_field(q, src, point, 1.0, 2.0)?;
            let ex = e[0].value();
            let ey = e[1].value();
            let ez = e[2].value();
            let nx = point[0].value() / radius;
            let ny = point[1].value() / radius;
            let nz = point[2].value() / radius;
            flux += wu * (TAU / n_phi as f64) * (ex * nx + ey * ny + ez * nz) * radius * radius;
        }
    }
    let flux_value = flux;
    let flux_expected = q_val / EPSILON_0;

    // Charge quantization: 10^10 excess electrons.
    let q_electrons = quantized_charge(0, 10_000_000_000)?.value();

    // Leakage check against the analytic exponential.
    let check_traj =
        leakage_trajectory(q0, Conductivity::new(sigma_c), 1.0, Time::new(1000.0), 1000)?;
    let leak_value = check_traj
        .last()
        .ok_or_else(|| LabError("empty leakage trajectory".into()))?
        .charge
        .value();
    let tau = EPS0_REF / sigma_c;
    let leak_expected = q_val * (-1000.0 / tau).exp();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "field_decay",
                "distance r (m)",
                "field magnitude |E| (V m^-1)",
                decay,
            ),
            Series::new("leakage_charge", "time (s)", "charge Q (C)", leak_series),
        ],
        checks: vec![
            Check::relative(
                "Coulomb force for 1 µC at 1 m (N)",
                TERMS_FIELD,
                (
                    Evidence::Analytic,
                    "k q^2 / r^2 with k = 1/(4π ε₀), card PH-07-001 §10",
                ),
                f_card,
                8.987_551_792_3e-3,
                1e-8,
            ),
            Check::relative(
                "dipole axial field from two point charges (V m^-1)",
                &["PH-07-001"],
                (
                    Evidence::Analytic,
                    "far-field 2 k p / r^3, p = q d; difference is O((d/r)^2)",
                ),
                dip_value,
                dip_expected,
                1e-5,
            ),
            Check::relative(
                "Gauss flux through an off-centre sphere (V m)",
                &["PH-07-011"],
                (
                    Evidence::Invariant,
                    "∮ E·dA = Q/ε₀, numerical surface quadrature of the model field",
                ),
                flux_value,
                flux_expected,
                1e-5,
            ),
            Check::relative(
                "charge of 10^10 excess electrons (C)",
                TERMS_CHARGE,
                (
                    Evidence::Analytic,
                    "Q = e (N₊ − N₋) with exact SI e = 1.602176634e-19 C",
                ),
                q_electrons,
                -1.602_176_634e-9,
                1e-12,
            ),
            Check::relative(
                "leakage charge at 1000 s (C)",
                TERMS_CHARGE,
                (
                    Evidence::Analytic,
                    "Q₀ exp(−t/τ), τ = ε₀ ε_r / σ_c, vs RK4 trajectory",
                ),
                leak_value,
                leak_expected,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab: dielectric (PH-07-003)
// ---------------------------------------------------------------------------

fn dielectric_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-003"];
    let scale = p.si_value("em.electrostatics.permittivity_scale")?;
    let e0_val = p.si_value("em.electrostatics.applied_field")?;
    let eps_r = 4.0 * scale;
    if eps_r < 1.0 || !eps_r.is_finite() {
        return Err(LabError(format!(
            "permittivity_scale {scale} gives ε_r = {eps_r} < 1"
        )));
    }
    let e0 = ElectricField::new(e0_val);
    let slab = slab_fields(e0, eps_r)?;
    const GAP: f64 = 1.0e-3;
    const AREA: f64 = 1.0e-4;

    // Series: field and polarization vs applied vacuum field.
    let mut field_curve = Vec::with_capacity(80);
    let mut pol_curve = Vec::with_capacity(80);
    for i in 0..80 {
        let e_app = e0_val * (2.0 * i as f64 / 79.0);
        let s = slab_fields(ElectricField::new(e_app), eps_r)?;
        field_curve.push((e_app, s.e_in.value()));
        pol_curve.push((e_app, s.polarization.value()));
    }

    // Diagnostic profile of the potential across the slab gap.
    let width = 192usize;
    let height = 128usize;
    let mut profile = Vec::with_capacity(width * height);
    let v_gap = slab.e_in.value() * GAP;
    for _y in 0..height {
        for i in 0..width {
            let x = (i as f64 + 0.5) / width as f64;
            profile.push(v_gap * (1.0 - x));
        }
    }
    let image = LabImage::false_color(
        "slab_potential",
        "potential φ (V) across a 1 mm slab gap; 0 to 2000 V",
        width,
        height,
        &profile,
        (0.0, 2000.0),
    )?;

    // Independent PDE solution: 1D finite-volume Poisson with fixed free surface charge
    // σ_f = ε₀ E₀ and permittivity ε₀ ε_r.
    let sigma_f = EPS0_REF * e0_val;
    let (_, phi_top) = solve_charged_plane_potential(sigma_f, eps_r, GAP, 200)?;
    let e_num = phi_top / GAP;
    let p_num = EPS0_REF * e0_val - EPS0_REF * e_num;
    let c_model = parallel_plate_capacitance(Area::new(AREA), Length::new(GAP), eps_r)?.value();
    let c_expected = sigma_f * AREA / phi_top;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "slab_field",
                "applied vacuum field E₀ (V m^-1)",
                "field inside slab E_in (V m^-1)",
                field_curve,
            ),
            Series::new(
                "polarization",
                "applied vacuum field E₀ (V m^-1)",
                "polarization P (C m^-2)",
                pol_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "field inside dielectric slab (V m^-1)",
                TERMS,
                (
                    Evidence::Convergence,
                    "1D finite-volume Poisson solve with fixed free surface charge",
                ),
                slab.e_in.value(),
                e_num,
                1e-6,
            ),
            Check::relative(
                "polarization from D − ε₀ E (C m^-2)",
                TERMS,
                (
                    Evidence::Analytic,
                    "P = σ_f − ε₀ E_in using the PDE solution's E_in",
                ),
                slab.polarization.value(),
                p_num,
                1e-6,
            ),
            Check::relative(
                "parallel-plate capacitance (F)",
                TERMS,
                (
                    Evidence::Analytic,
                    "C = Q/V = σ_f A / φ_top from the PDE solution",
                ),
                c_model,
                c_expected,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab: discharge (PH-07-005)
// ---------------------------------------------------------------------------

fn discharge_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-005"];
    let eb_val = p.si_value("em.electrostatics.breakdown_field")?;
    let gap_val = p.si_value("em.electrostatics.gap")?;
    let v0_val = p.si_value("em.electrostatics.initial_voltage")?;
    let r_val = p.si_value("em.electrostatics.resistance")?;
    let area_val = p.si_value("em.electrostatics.plate_area")?;
    let eb = ElectricField::new(eb_val);
    let gap = Length::new(gap_val);
    let v0 = Voltage::new(v0_val);
    let r = Resistance::new(r_val);
    let c_model = parallel_plate_capacitance(Area::new(area_val), gap, 1.0)?;
    let c_ind = Capacitance::new(EPS0_REF * area_val / gap_val);

    let tau = r_val * c_ind.value();
    let t_end_val = 10.0 * tau;
    let steps = 4000usize;
    let traj = rc_discharge(v0, r, c_model, Time::new(t_end_val), steps)?;
    let threshold = breakdown_threshold(gap, eb)?;

    let stride = (traj.len() / 400).max(1);
    let voltage_series: Vec<(f64, f64)> = traj
        .iter()
        .step_by(stride)
        .map(|s| (s.time.value(), s.voltage.value()))
        .collect();
    let current_series: Vec<(f64, f64)> = traj
        .iter()
        .step_by(stride)
        .map(|s| (s.time.value(), s.current.value()))
        .collect();
    let threshold_series = vec![(0.0, threshold.value()), (t_end_val, threshold.value())];

    let mut warnings = Vec::new();
    if !discharges(v0, gap, eb)? {
        warnings.push(format!(
            "initial voltage {} V is below the breakdown threshold {} V; no discharge occurs",
            v0_val,
            threshold.value()
        ));
    }

    // Half-life from log interpolation between adjacent samples.
    let half_target = 0.5 * v0_val;
    let mut half_life = None;
    for w in traj.windows(2) {
        let (a, b) = (w[0], w[1]);
        if (a.voltage.value() - half_target) * (b.voltage.value() - half_target) <= 0.0
            && a.voltage.value() != b.voltage.value()
        {
            let la = a.voltage.value().abs().max(1e-300).ln();
            let lb = b.voltage.value().abs().max(1e-300).ln();
            let lt = half_target.abs().max(1e-300).ln();
            let frac = (lt - la) / (lb - la);
            half_life = Some(a.time.value() + frac * (b.time.value() - a.time.value()));
            break;
        }
    }
    let half_life = half_life.ok_or_else(|| LabError("no voltage half-crossing".into()))?;
    let half_expected = r_val * c_ind.value() * 2.0_f64.ln();

    // Dissipated energy by the trapezoidal rule on V^2/R.
    let mut energy = 0.0_f64;
    for w in traj.windows(2) {
        let (a, b) = (w[0], w[1]);
        let pa = a.voltage.value().powi(2) / r_val;
        let pb = b.voltage.value().powi(2) / r_val;
        energy += 0.5 * (pa + pb) * (b.time.value() - a.time.value());
    }
    let energy_expected = 0.5
        * c_ind.value()
        * v0_val
        * v0_val
        * (1.0 - (-2.0 * t_end_val / (r_val * c_ind.value())).exp());

    // Breakdown transition by bisection on the model predicate.
    let mut lo = 0.0_f64;
    let mut hi = 2.0 * eb_val * gap_val;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if discharges(Voltage::new(mid), gap, eb)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let threshold_bisect = 0.5 * (lo + hi);
    let threshold_expected = eb_val * gap_val;

    // Paschen minimum: numerical minimisation of the model curve vs closed-form minimum.
    let (a_p, b_p, gamma_p) = (11.25_f64, 273.7_f64, 0.01_f64);
    let mut best_pd = 1.0_f64;
    let mut best_v = f64::INFINITY;
    for i in 0..2000 {
        let pd = 0.05 * (200.0_f64).powf(i as f64 / 1999.0);
        let p_air = Pressure::new(1.0);
        let d_try = Length::new(pd);
        if let Ok(v) = paschen_voltage(p_air, d_try, a_p, b_p, gamma_p) {
            let val = v.value();
            if val < best_v {
                best_v = val;
                best_pd = pd;
            }
        }
    }
    let mut g_lo = best_pd * 0.5;
    let mut g_hi = best_pd * 2.0;
    let gr = 0.5 * (5.0_f64.sqrt() - 1.0);
    let f = |pd: f64| -> f64 {
        paschen_voltage(Pressure::new(1.0), Length::new(pd), a_p, b_p, gamma_p)
            .map(|v| v.value())
            .unwrap_or(f64::INFINITY)
    };
    let mut c = g_hi - gr * (g_hi - g_lo);
    let mut d = g_lo + gr * (g_hi - g_lo);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..120 {
        if fc < fd {
            g_hi = d;
            d = c;
            fd = fc;
            c = g_hi - gr * (g_hi - g_lo);
            fc = f(c);
        } else {
            g_lo = c;
            c = d;
            fc = fd;
            d = g_lo + gr * (g_hi - g_lo);
            fd = f(d);
        }
    }
    let paschen_min_value = fc.min(fd);
    let paschen_min_expected = (b_p / a_p) * E * (1.0 + 1.0 / gamma_p).ln();

    Ok(LabOutput {
        series: vec![
            Series::new("gap_voltage", "time (s)", "gap voltage (V)", voltage_series),
            Series::new(
                "gap_current",
                "time (s)",
                "discharge current (A)",
                current_series,
            ),
            Series::new(
                "breakdown_threshold",
                "time (s)",
                "breakdown threshold E_b d (V)",
                threshold_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "RC half-life (s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "t₁/₂ = R C ln 2 vs RK4 trajectory crossing",
                ),
                half_life,
                half_expected,
                1e-6,
            ),
            Check::relative(
                "energy dissipated to 10τ (J)",
                TERMS,
                (Evidence::Invariant, "½ C V₀² (1 − e^{−2T/RC}) vs ∫ V²/R dt"),
                energy,
                energy_expected,
                1e-4,
            ),
            Check::absolute(
                "breakdown transition found by bisection (V)",
                TERMS,
                (
                    Evidence::Analytic,
                    "V = E_b d; boundary of the model's breakdown predicate",
                ),
                threshold_bisect,
                threshold_expected,
                1e-6,
            ),
            Check::relative(
                "Paschen minimum voltage (V)",
                TERMS,
                (
                    Evidence::Analytic,
                    "V_min = (B/A) e ln(1 + 1/γ) vs numerical minimisation",
                ),
                paschen_min_value,
                paschen_min_expected,
                1e-5,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab: charging (PH-07-047)
// ---------------------------------------------------------------------------

fn charging_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-047"];
    let sigma_val = p.si_value("em.electrostatics.surface_charge_density")?;
    let d_val = p.si_value("em.electrostatics.separation")?;
    let area_val = p.si_value("em.electrostatics.contact_area")?;
    let sigma = SurfaceChargeDensity::new(sigma_val);
    let d = Length::new(d_val);
    let area = Area::new(area_val);

    // Voltage vs separation.
    let mut v_curve = Vec::with_capacity(80);
    for i in 0..80 {
        let dist = 2.0 * d_val * i as f64 / 79.0;
        let v = if dist > 0.0 {
            separation_voltage(sigma, Length::new(dist), 1.0)?.value()
        } else {
            0.0
        };
        v_curve.push((dist, v));
    }

    // Linear separation ramp integrated as an ODE.
    let ramp = separate_ramp(sigma, Length::new(0.0), d, Time::new(1.0), 200, 1.0)?;
    let ramp_series: Vec<(f64, f64)> = ramp
        .iter()
        .map(|s| (s.time.value(), s.voltage.value()))
        .collect();

    // Charge vs contact area.
    let mut q_curve = Vec::with_capacity(50);
    q_curve.push((0.0, 0.0));
    for i in 1..50 {
        let a = 2.0 * area_val * i as f64 / 49.0;
        let (qa, _) = pair_charge(sigma, Area::new(a))?;
        q_curve.push((a, qa.value()));
    }

    let (qa, qb) = pair_charge(sigma, area)?;
    let v_model = separation_voltage(sigma, d, 1.0)?.value();
    let (_, phi_top) = solve_charged_plane_potential(sigma_val, 1.0, d_val, 200)?;
    let (q_rev, _) = pair_charge(SurfaceChargeDensity::new(-sigma_val), area)?;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "voltage_vs_separation",
                "separation d (m)",
                "surface potential difference V (V)",
                v_curve,
            ),
            Series::new(
                "separation_ramp",
                "time (s)",
                "surface voltage V (V)",
                ramp_series,
            ),
            Series::new(
                "charge_vs_area",
                "contact area A (m^2)",
                "charge magnitude |Q_A| (C)",
                q_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "separation voltage (V)",
                TERMS,
                (
                    Evidence::Convergence,
                    "1D finite-volume Poisson solve with surface charge σ",
                ),
                v_model,
                phi_top,
                1e-6,
            ),
            Check::absolute(
                "total charge of the pair (C)",
                TERMS,
                (Evidence::Invariant, "Q_A + Q_B = 0"),
                qa.value() + qb.value(),
                0.0,
                1e-21,
            ),
            Check::absolute(
                "sign reversal when the materials are swapped (C)",
                TERMS,
                (
                    Evidence::Invariant,
                    "swapping the surfaces reverses the sign",
                ),
                qa.value() + q_rev.value(),
                0.0,
                1e-21,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab: transducers (PH-07-043, PH-07-044, PH-07-045)
// ---------------------------------------------------------------------------

fn transducers_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_PIEZO: &[&str] = &["PH-07-043"];
    const TERMS_PYRO: &[&str] = &["PH-07-044"];
    const TERMS_ELECTRO: &[&str] = &["PH-07-045"];

    let d33_val = p.si_value("em.electrostatics.piezo_d33")?;
    let stress_val = p.si_value("em.electrostatics.piezo_stress")?;
    let p_val = p.si_value("em.electrostatics.pyroelectric_coefficient")?;
    let rate_val = p.si_value("em.electrostatics.temperature_rate")?;
    let tau_val = p.si_value("em.electrostatics.pyroelectric_time_constant")?;
    let area_val = p.si_value("em.electrostatics.electrode_area")?;
    let m_val = p.si_value("em.electrostatics.electrostriction_coefficient")?;
    let e0_val = p.si_value("em.electrostatics.ac_field_amplitude")?;

    let d33 = PiezoelectricCoefficient::new(d33_val);
    let stress = Pressure::new(stress_val);
    let s33 = ElasticCompliance::new(20.0e-12);
    let eps33 = Permittivity::new(1500.0 * EPSILON_0);
    let area = Area::new(area_val);
    let p_coef = PyroelectricCoefficient::new(p_val);
    let rate = TemperatureRate::new(rate_val);
    let tau = Time::new(tau_val);
    let m = ElectrostrictionCoefficient::new(m_val);
    let e0 = ElectricField::new(e0_val);

    // Piezoelectric curves: charge vs stress and strain vs field.
    let mut piezo_charge_curve = Vec::with_capacity(80);
    for i in 0..80 {
        let t = 2.0 * stress_val * i as f64 / 79.0;
        let q = piezo_charge_direct(d33, Pressure::new(t), area)?.value();
        piezo_charge_curve.push((t, q));
    }
    let mut piezo_strain_curve = Vec::with_capacity(80);
    for i in 0..80 {
        let e = -2.0 * 1.0e6 * (1.0 - 2.0 * i as f64 / 79.0);
        let s = piezo_strain_inverse(d33, ElectricField::new(e))?.value();
        piezo_strain_curve.push((e, s));
    }

    // Pyroelectric trajectories.
    let t_end = Time::new(5.0 * tau_val);
    let pyro = pyroelectric_trajectory(area, p_coef, rate, tau, t_end, 2000)?;
    let pyro_q: Vec<(f64, f64)> = pyro
        .iter()
        .map(|s| (s.time.value(), s.charge.value()))
        .collect();
    let pyro_i: Vec<(f64, f64)> = pyro
        .iter()
        .map(|s| (s.time.value(), s.current.value()))
        .collect();

    // Electrostriction curves and AC samples.
    let ac = electrostriction_ac_trajectory(m, e0, Frequency::new(50.0), 1, 512)?;
    let ac_series: Vec<(f64, f64)> = ac
        .iter()
        .map(|s| (s.time.value(), s.strain.value()))
        .collect();
    let mut strain_curve = Vec::with_capacity(80);
    for i in 0..80 {
        let e = 4.0 * e0_val * (i as f64 / 79.0) - 2.0 * e0_val;
        let s = electrostriction_strain(m, ElectricField::new(e))?.value();
        strain_curve.push((e, s));
    }

    // Independent checks.
    // Piezo direct charge via the thermodynamic derivative D = -dG/dE.
    let h = 1.0e3_f64;
    let gp = gibbs_energy_density(stress, ElectricField::new(h), s33, d33, eps33)?;
    let gm = gibbs_energy_density(stress, ElectricField::new(-h), s33, d33, eps33)?;
    let d_num = -(gp - gm) / (2.0 * h);
    let q_gibbs = d_num * area_val;
    let q_direct = piezo_charge_direct(d33, stress, area)?.value();

    // Coupling k^2 via open/short Gibbs energy difference.
    let k2_value = coupling_coefficient_sq(d33, s33, eps33)?;
    let t_ref = 1.0e6_f64;
    let e_oc = -d33_val * t_ref / eps33.value();
    let g_short = gibbs_energy_density(
        Pressure::new(t_ref),
        ElectricField::new(0.0),
        s33,
        d33,
        eps33,
    )?;
    let g_open = gibbs_energy_density(
        Pressure::new(t_ref),
        ElectricField::new(e_oc),
        s33,
        d33,
        eps33,
    )?;
    let k2_energy = (2.0 * (g_open - g_short) / (t_ref * t_ref)) / s33.value();

    // Pyroelectric current at t = tau against analytic solution.
    let check_pyro = pyroelectric_trajectory(area, p_coef, rate, tau, tau, 1000)?;
    let i_tau = check_pyro
        .last()
        .ok_or_else(|| LabError("empty pyroelectric trajectory".into()))?
        .current
        .value();
    let i_tau_expected = area_val * p_val * rate_val * (1.0 - (-1.0_f64).exp());

    // Charge conservation: Q(t) + ∫ I dt = A p r t.
    let mut leak_integral = 0.0_f64;
    for w in pyro.windows(2) {
        let (a, b) = (w[0], w[1]);
        leak_integral +=
            0.5 * (a.current.value() + b.current.value()) * (b.time.value() - a.time.value());
    }
    let q_final = pyro
        .last()
        .ok_or_else(|| LabError("empty pyroelectric trajectory".into()))?
        .charge
        .value();
    let charge_balance_value = q_final + leak_integral;
    let charge_balance_expected = area_val * p_val * rate_val * t_end.value();

    // Electrostriction: DC mean and 2ω Fourier amplitude of the AC sample series.
    let n = ac.len();
    let mean = ac.iter().map(|s| s.strain.value()).sum::<f64>() / n as f64;
    let mut re = 0.0_f64;
    let mut im = 0.0_f64;
    for (j, s) in ac.iter().enumerate() {
        let angle = TAU * 2.0 * j as f64 / n as f64;
        let (sn, cs) = angle.sin_cos();
        re += s.strain.value() * cs;
        im -= s.strain.value() * sn;
    }
    let amp_2w = 2.0 * ((re / n as f64).powi(2) + (im / n as f64).powi(2)).sqrt();
    let dc_expected = 0.5 * m_val * e0_val * e0_val;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "piezo_charge_stress",
                "stress T (Pa)",
                "charge Q (C)",
                piezo_charge_curve,
            ),
            Series::new(
                "piezo_strain_field",
                "electric field E (V m^-1)",
                "strain S (1)",
                piezo_strain_curve,
            ),
            Series::new(
                "pyroelectric_charge",
                "time (s)",
                "electrode charge Q (C)",
                pyro_q,
            ),
            Series::new(
                "pyroelectric_current",
                "time (s)",
                "resistor current I (A)",
                pyro_i,
            ),
            Series::new("electrostriction_ac", "time (s)", "strain S (1)", ac_series),
            Series::new(
                "electrostriction_curve",
                "electric field E (V m^-1)",
                "strain S (1)",
                strain_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "piezo direct charge via Gibbs derivative (C)",
                TERMS_PIEZO,
                (
                    Evidence::Invariant,
                    "D = −∂G/∂E from G = −½ s T² − d T E − ½ ε E²",
                ),
                q_direct,
                q_gibbs,
                1e-6,
            ),
            Check::relative(
                "piezoelectric coupling k²",
                TERMS_PIEZO,
                (Evidence::Invariant, "k² = 2 (G_open − G_short) / (s T²)"),
                k2_value,
                k2_energy,
                1e-8,
            ),
            Check::relative(
                "pyroelectric current at t = τ (A)",
                TERMS_PYRO,
                (Evidence::Analytic, "A p r (1 − e^{−1}) vs RK4 trajectory"),
                i_tau,
                i_tau_expected,
                1e-6,
            ),
            Check::relative(
                "pyroelectric charge balance (C)",
                TERMS_PYRO,
                (Evidence::Invariant, "Q(t) + ∫ I_R dt = A p r t"),
                charge_balance_value,
                charge_balance_expected,
                1e-5,
            ),
            Check::relative(
                "electrostriction DC mean strain (1)",
                TERMS_ELECTRO,
                (Evidence::Analytic, "mean of M E₀² cos² ωt = M E₀²/2"),
                mean,
                dc_expected,
                1e-8,
            ),
            Check::relative(
                "electrostriction 2ω amplitude (1)",
                TERMS_ELECTRO,
                (
                    Evidence::Analytic,
                    "Fourier component at 2ω of M E₀² cos² ωt is M E₀²/2",
                ),
                amp_2w,
                dc_expected,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab: crosstalk (PH-07-068)
// ---------------------------------------------------------------------------

fn crosstalk_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-068"];
    let length_val = p.si_value("em.electrostatics.line_length")?;
    let c_val = p.si_value("em.electrostatics.self_capacitance")?;
    let l_val = p.si_value("em.electrostatics.self_inductance")?;
    let cm_ratio = p.si_value("em.electrostatics.mutual_capacitance_ratio")?;
    let lm_ratio = p.si_value("em.electrostatics.mutual_inductance_ratio")?;
    let tr_val = p.si_value("em.electrostatics.rise_time")?;
    let vs_val = p.si_value("em.electrostatics.source_voltage")?;

    let line = CoupledLine {
        length: Length::new(length_val),
        self_inductance: crate::electrostatics::InductancePerLength::new(l_val),
        self_capacitance: crate::electrostatics::CapacitancePerLength::new(c_val),
        mutual_inductance: crate::electrostatics::InductancePerLength::new(lm_ratio * l_val),
        mutual_capacitance: crate::electrostatics::CapacitancePerLength::new(cm_ratio * c_val),
    };
    let t_delay = length_val * (l_val * c_val).sqrt();
    let settings = CrosstalkSettings {
        source_voltage: Voltage::new(vs_val),
        rise_time: Time::new(tr_val),
        duration: Time::new(4.0 * t_delay),
        cells: 240,
        cfl: 0.5,
    };
    let trace = simulate_crosstalk(&line, &settings)?;
    let stride = (trace.len() / 400).max(1);
    let near: Vec<(f64, f64)> = trace
        .iter()
        .step_by(stride)
        .map(|s| (s.time.value(), s.victim_near.value()))
        .collect();
    let far: Vec<(f64, f64)> = trace
        .iter()
        .step_by(stride)
        .map(|s| (s.time.value(), s.victim_far.value()))
        .collect();
    let agg: Vec<(f64, f64)> = trace
        .iter()
        .step_by(stride)
        .map(|s| (s.time.value(), s.aggressor_near.value()))
        .collect();

    // Near-end plateau is flat from about the rise time to the first far-end reflection at 2 T_D.
    // With a matched source the launched aggressor wave is Vs / 2 (voltage divider Z0 + Z0).
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for s in &trace {
        let t = s.time.value();
        if t > 0.2 * t_delay && t < 1.5 * t_delay {
            sum += s.victim_near.value();
            count += 1;
        }
    }
    if count == 0 {
        return Err(LabError("no near-end plateau samples".into()));
    }
    let near_plateau = sum / count as f64;
    let launched = 0.5 * vs_val;
    let near_k = near_plateau / launched;
    let near_expected = 0.25 * (cm_ratio + lm_ratio);

    // Far-end cancellation when C_m/C = L_m/L, in the weak-coupling range where the
    // single-line Z0 termination differs from the modal impedance only by O(k).
    let k_weak = cm_ratio.min(0.02);
    let cancel_line = CoupledLine {
        mutual_inductance: crate::electrostatics::InductancePerLength::new(k_weak * l_val),
        mutual_capacitance: crate::electrostatics::CapacitancePerLength::new(k_weak * c_val),
        ..line
    };
    let cancel_trace = simulate_crosstalk(&cancel_line, &settings)?;
    let far_cancel_peak = cancel_trace
        .iter()
        .map(|s| s.victim_far.value().abs())
        .fold(0.0_f64, f64::max)
        / launched;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "aggressor_near",
                "time (s)",
                "near-end aggressor voltage V₁ (V)",
                agg,
            ),
            Series::new(
                "victim_near",
                "time (s)",
                "near-end victim voltage V₂ (V)",
                near,
            ),
            Series::new(
                "victim_far",
                "time (s)",
                "far-end victim voltage V₂ (V)",
                far,
            ),
        ],
        checks: vec![
            Check::relative(
                "near-end crosstalk coefficient K_NE",
                TERMS,
                (
                    Evidence::Analytic,
                    "T0 weak-coupling K_NE = ¼ (C_m/C + L_m/L), ratio to the launched wave Vs/2, vs T1 FDTD plateau",
                ),
                near_k,
                near_expected,
                1e-2,
            ),
            Check::absolute(
                "far-end crosstalk coefficient when C_m/C = L_m/L (k = 0.02)",
                TERMS,
                (
                    Evidence::Invariant,
                    "far-end modal difference vanishes when C_m/C = L_m/L; weak coupling keeps the Z0 termination mismatch O(k) below 1e-3",
                ),
                far_cancel_peak,
                0.0,
                1e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Numerical helpers (independent of the models)
// ---------------------------------------------------------------------------

/// Thomas algorithm for a tridiagonal system `lower[i-1] x[i-1] + diag[i] x[i] +
/// upper[i] x[i+1] = rhs[i]`.
fn tridiagonal(
    lower: &[f64],
    diag: &[f64],
    upper: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, LabError> {
    let n = diag.len();
    if n == 0 || lower.len() != n - 1 || upper.len() != n - 1 || rhs.len() != n {
        return Err(LabError("bad tridiagonal size".into()));
    }
    let mut b = diag.to_vec();
    let mut d = rhs.to_vec();
    let c = upper.to_vec();
    for i in 1..n {
        if b[i - 1] == 0.0 {
            return Err(LabError("singular tridiagonal matrix".into()));
        }
        let w = lower[i - 1] / b[i - 1];
        b[i] -= w * c[i - 1];
        d[i] -= w * d[i - 1];
    }
    if b[n - 1] == 0.0 {
        return Err(LabError("singular tridiagonal matrix".into()));
    }
    let mut x = vec![0.0_f64; n];
    x[n - 1] = d[n - 1] / b[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i];
    }
    Ok(x)
}

/// 1D cell-centred finite-volume Poisson solution for a uniform dielectric of relative
/// permittivity `eps_r` between a grounded plane at `x = 0` and a surface charge density
/// `sigma` at `x = gap`. Returns cell-centre potentials and the extrapolated top potential.
fn solve_charged_plane_potential(
    sigma: f64,
    eps_r: f64,
    gap: f64,
    cells: usize,
) -> Result<(Vec<f64>, f64), LabError> {
    if cells < 2 || !(gap > 0.0 && eps_r > 0.0) {
        return Err(LabError("invalid plane solver input".into()));
    }
    let h = gap / cells as f64;
    let eps = EPS0_REF * eps_r;
    let mut lower = vec![0.0_f64; cells - 1];
    let mut diag = vec![0.0_f64; cells];
    let mut upper = vec![0.0_f64; cells - 1];
    let mut rhs = vec![0.0_f64; cells];
    diag[0] = -3.0;
    upper[0] = 1.0;
    for i in 1..cells - 1 {
        lower[i - 1] = -1.0;
        diag[i] = 2.0;
        upper[i] = -1.0;
    }
    lower[cells - 2] = -1.0;
    diag[cells - 1] = 1.0;
    rhs[cells - 1] = sigma * h / eps;
    let phi = tridiagonal(&lower, &diag, &upper, &rhs)?;
    let phi_top = phi[cells - 1] + 0.5 * (phi[cells - 1] - phi[cells - 2]);
    Ok((phi, phi_top))
}

/// Gauss-Legendre nodes and weights on `[-1, 1]`.
fn gauss_legendre(n: usize) -> Result<Vec<(f64, f64)>, LabError> {
    if n < 2 {
        return Err(LabError("need at least two Gauss nodes".into()));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (p, dp) = legendre(n, x);
            let dx = -p / dp;
            x += dx;
            if dx.abs() < 1e-15 {
                break;
            }
        }
        let (_, dp) = legendre(n, x);
        if !(dp.is_finite() && dp != 0.0) {
            return Err(LabError("Gauss-Legendre derivative failed".into()));
        }
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        out.push((x, w));
    }
    Ok(out)
}

fn legendre(n: usize, x: f64) -> (f64, f64) {
    let mut p0 = 1.0_f64;
    let mut p1 = x;
    for k in 2..=n {
        let pk = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
        p0 = p1;
        p1 = pk;
    }
    let dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
    (p1, dp)
}
