//! Labs of T-0351: semiconductor conduction, quantum Hall effect, magnetoresistance,
//! tunnel magnetoresistance, rectification, photovoltaic effect and avalanche breakdown.
//!
//! Terms: PH-07-009, PH-07-040, PH-07-041, PH-07-042, PH-07-056, PH-07-057, PH-07-058

use echo_core::units::{Length, Temperature};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::semiconductors::conduction;
use crate::semiconductors::junction;
use crate::semiconductors::magnetotransport;
use crate::semiconductors::{
    BOLTZMANN, CarrierDensity, CurrentDensity, ELECTRON_MASS, ELEMENTARY_CHARGE, HBAR, Mobility,
    PLANCK, SILICON_BANDGAP_J, SILICON_ELECTRON_MOBILITY, SILICON_HOLE_MOBILITY,
    SILICON_INTRINSIC_DENSITY_300K, SPEED_OF_LIGHT, SemiconductorError, Voltage,
};

const P_TEMP: &str = "em.semiconductor.temperature";
const P_DONOR: &str = "em.semiconductor.donor_density";
const P_ACCEPTOR: &str = "em.semiconductor.acceptor_density";
const P_EG_SCALE: &str = "em.semiconductor.bandgap_scale";
const P_MU_SCALE: &str = "em.semiconductor.mobility_scale";

const P_NS: &str = "em.quantum_hall.sheet_density";
const P_OFFSET: &str = "em.quantum_hall.filling_offset";
const P_MASS: &str = "em.quantum_hall.effective_mass_ratio";
const P_B: &str = "em.quantum_hall.field";

const P_RHOP: &str = "em.magnetoresistance.resistivity_perp";
const P_AMR: &str = "em.magnetoresistance.amr_ratio";
const P_NE: &str = "em.magnetoresistance.electron_density";
const P_NH: &str = "em.magnetoresistance.hole_density";
const P_MUE: &str = "em.magnetoresistance.electron_mobility";
const P_MUH: &str = "em.magnetoresistance.hole_mobility";

const P_P1: &str = "em.tmr.polarization_1";
const P_P2: &str = "em.tmr.polarization_2";

const P_J_TEMP: &str = "em.junction.temperature";
const P_J_N: &str = "em.junction.ideality";
const P_J_JS: &str = "em.junction.saturation_current_density";
const P_J_EG: &str = "em.junction.bandgap";
const P_J_P: &str = "em.junction.irradiance";
const P_J_LAMBDA: &str = "em.junction.wavelength";
const P_J_EXP: &str = "em.junction.avalanche_exponent";
const P_J_VB: &str = "em.junction.breakdown_voltage";

fn lab_err(e: SemiconductorError) -> LabError {
    LabError(e.to_string())
}

fn image_range(field: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in field {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !(lo.is_finite() && hi.is_finite()) {
        return (0.0, 1.0);
    }
    if hi - lo < 1e-30 {
        (lo - 1.0, hi + 1.0)
    } else {
        (lo, hi)
    }
}

// ---------------------------------------------------------------------------
// PH-07-009: semiconductor conduction
// ---------------------------------------------------------------------------

fn conduction_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-07-009"];
    let t = p.si_value(P_TEMP)?;
    let donor = CarrierDensity::new(p.si_value(P_DONOR)?);
    let acceptor = CarrierDensity::new(p.si_value(P_ACCEPTOR)?);
    let eg_scale = p.get_f64(P_EG_SCALE)?;
    let mu_scale = p.get_f64(P_MU_SCALE)?;
    let eg = SILICON_BANDGAP_J * eg_scale;
    let mu_n = Mobility::new(SILICON_ELECTRON_MOBILITY * mu_scale);
    let mu_p = Mobility::new(SILICON_HOLE_MOBILITY * mu_scale);

    let (n, h) =
        conduction::carrier_densities(Temperature::new(t), eg, donor, acceptor).map_err(lab_err)?;
    // Conductivity against temperature at the scene doping.
    let mut curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let temp = 200.0 + 4.0 * i as f64;
        let (ne, ho) = conduction::carrier_densities(Temperature::new(temp), eg, donor, acceptor)
            .map_err(lab_err)?;
        let s = conduction::conductivity(ne, ho, mu_n, mu_p).map_err(lab_err)?;
        curve.push((temp, s.value().log10()));
    }

    // Diagnostic map: log10 conductivity over temperature and donor density.
    const W: usize = 144;
    const H: usize = 144;
    let mut field = vec![0.0; W * H];
    for iy in 0..H {
        let log_nd = 20.0 + 4.0 * iy as f64 / (H - 1) as f64;
        let nd = CarrierDensity::new(10.0_f64.powf(log_nd));
        for ix in 0..W {
            let temp = 0.7 * t + 0.6 * t * ix as f64 / (W - 1) as f64;
            let (ne, ho) = conduction::carrier_densities(
                Temperature::new(temp),
                eg,
                nd,
                CarrierDensity::new(0.0),
            )
            .map_err(lab_err)?;
            let s = conduction::conductivity(ne, ho, mu_n, mu_p).map_err(lab_err)?;
            field[iy * W + ix] = s.value().log10();
        }
    }
    let (lo, hi) = image_range(&field);
    let image = LabImage::false_color(
        "conductivity_map",
        format!("log10(sigma / S m^-1), T 250..400 K, N_D 1e20..1e24 m^-3, range {lo:.2}..{hi:.2}"),
        W,
        H,
        &field,
        (lo, hi),
    )?;

    // Independent analytic values.
    let sigma_i_expected = ELEMENTARY_CHARGE
        * SILICON_INTRINSIC_DENSITY_300K
        * (SILICON_ELECTRON_MOBILITY + SILICON_HOLE_MOBILITY);
    let ni300 = conduction::intrinsic_carrier_density(Temperature::new(300.0), SILICON_BANDGAP_J)
        .map_err(lab_err)?
        .value();
    let ni350 = conduction::intrinsic_carrier_density(Temperature::new(350.0), SILICON_BANDGAP_J)
        .map_err(lab_err)?
        .value();
    let ratio_expected = (350.0_f64 / 300.0).powf(1.5)
        * (SILICON_BANDGAP_J / (2.0 * BOLTZMANN) * (1.0 / 300.0 - 1.0 / 350.0)).exp();
    let (ni_e, ni_h) = conduction::carrier_densities(
        Temperature::new(300.0),
        SILICON_BANDGAP_J,
        CarrierDensity::new(0.0),
        CarrierDensity::new(0.0),
    )
    .map_err(lab_err)?;
    let sigma_i = conduction::conductivity(ni_e, ni_h, mu_n, mu_p)
        .map_err(lab_err)?
        .value();

    let ni_current = conduction::intrinsic_carrier_density(Temperature::new(t), eg)
        .map_err(lab_err)?
        .value();
    let neutrality = (n.value() - h.value() - (donor.value() - acceptor.value()))
        / donor.value().max(acceptor.value()).max(ni_current).max(1.0);
    let mass_action = (n.value() * h.value() - ni_current * ni_current) / (ni_current * ni_current);

    // Read back the conductivity at 300 K from the curve (4 K spacing includes 300 K).
    let idx = 25usize; // 200 + 4 * 25 = 300 K
    let read_sigma = 10.0_f64.powf(curve[idx].1);
    let doped_expected = ELEMENTARY_CHARGE * donor.value().max(1.0) * mu_n.value();

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "conductivity_temperature",
            "temperature (K)",
            "log10(sigma / S m^-1)",
            curve,
        )],
        checks: vec![
            Check::relative(
                "intrinsic conductivity at 300 K (S m^-1)",
                term,
                (
                    Evidence::Analytic,
                    "sigma_i = e n_i (mu_n + mu_p), n_i(300 K) = 1.0e16 m^-3",
                ),
                sigma_i,
                sigma_i_expected,
                1e-9,
            ),
            Check::relative(
                "n_i(350 K) / n_i(300 K)",
                term,
                (
                    Evidence::Analytic,
                    "(350/300)^(3/2) exp(E_g/(2 k_B)(1/300 - 1/350))",
                ),
                ni350 / ni300,
                ratio_expected,
                1e-6,
            ),
            Check::absolute(
                "charge neutrality residual / max density",
                term,
                (Evidence::Invariant, "n + N_A = p + N_D"),
                neutrality,
                0.0,
                1e-10,
            ),
            Check::absolute(
                "mass-action residual / n_i^2",
                term,
                (Evidence::Invariant, "n p = n_i^2"),
                mass_action,
                0.0,
                1e-10,
            ),
            Check::relative(
                "series conductivity at 300 K (S m^-1)",
                term,
                (
                    Evidence::Analytic,
                    "doped limit sigma ~= e N_D mu_n for N_D >> n_i",
                ),
                read_sigma,
                doped_expected,
                1e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-07-040: quantum Hall effect
// ---------------------------------------------------------------------------

/// Smallest eigenvalue of the finite-difference matrix for `-u'' + q^2 u` on a
/// Dirichlet box `[-half, half]` with `n` interior points, by Sturm bisection.
fn lowest_fd_oscillator(n: usize, half: f64) -> f64 {
    let h = 2.0 * half / (n + 1) as f64;
    let mut diag = Vec::with_capacity(n);
    for i in 0..n {
        let q = -half + (i + 1) as f64 * h;
        diag.push(2.0 / (h * h) + q * q);
    }
    let off = -1.0 / (h * h);
    let count_less = |x: f64| -> usize {
        let mut count = 0usize;
        let mut prev = diag[0] - x;
        if prev < 0.0 {
            count += 1;
        }
        for &d in diag.iter().skip(1) {
            let p = if prev == 0.0 { 1e-300 } else { prev };
            prev = d - x - off * off / p;
            if prev < 0.0 {
                count += 1;
            }
        }
        count
    };
    let (mut lo, mut hi) = (0.0_f64, 4.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if count_less(mid) >= 1 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

fn quantum_hall_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-07-040"];
    let ns = p.si_value(P_NS)?;
    let offset = p.get_f64(P_OFFSET)?;
    let mass = p.get_f64(P_MASS)?;
    let field = p.si_value(P_B)?;
    let b_field = crate::semiconductors::MagneticFluxDensity::new(field);
    let sheet = crate::semiconductors::SheetDensity::new(ns);

    // Smooth filling and quantized plateau resistance against field.
    let mut curve = Vec::new();
    for i in 0..=320 {
        let b = 4.0 + 0.05 * i as f64;
        let filling = magnetotransport::filling_factor(
            sheet,
            crate::semiconductors::MagneticFluxDensity::new(b),
            offset,
        )
        .map_err(lab_err)?;
        let integer = filling.abs().round().max(1.0);
        let resistance = magnetotransport::hall_resistance(integer).map_err(lab_err)?;
        curve.push((b, resistance.value()));
    }

    // Landau levels at the scene field.
    let mut levels = Vec::with_capacity(6);
    for level in 0..6u32 {
        let e = magnetotransport::landau_level(level, b_field, mass).map_err(lab_err)?;
        levels.push((f64::from(level), e.value() / ELEMENTARY_CHARGE));
    }

    // Diagnostic map of plateau resistance over field and sheet density.
    const W: usize = 144;
    const H: usize = 144;
    let mut field_map = vec![0.0; W * H];
    for iy in 0..H {
        let sheet_scale = 0.5 + 1.5 * iy as f64 / (H - 1) as f64;
        let s = crate::semiconductors::SheetDensity::new(ns * sheet_scale);
        for ix in 0..W {
            let b = 4.0 + 16.0 * ix as f64 / (W - 1) as f64;
            let filling = magnetotransport::filling_factor(
                s,
                crate::semiconductors::MagneticFluxDensity::new(b),
                offset,
            )
            .map_err(lab_err)?;
            let integer = filling.abs().round().max(1.0);
            let resistance = magnetotransport::hall_resistance(integer).map_err(lab_err)?;
            field_map[iy * W + ix] = resistance.value().log10();
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "hall_plateau_map",
        format!("log10(rho_xy / ohm), B 4..20 T, n_s 0.5..2 x default, range {lo:.2}..{hi:.2}"),
        W,
        H,
        &field_map,
        (lo, hi),
    )?;

    let rk2_expected = PLANCK / (2.0 * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE);
    let r2 = magnetotransport::hall_resistance(2.0)
        .map_err(lab_err)?
        .value();

    let omega_expected = ELEMENTARY_CHARGE * field / (mass * ELECTRON_MASS);
    let lambda0 = lowest_fd_oscillator(320, 8.0);
    let e0 = magnetotransport::landau_level(0, b_field, mass)
        .map_err(lab_err)?
        .value();
    let e0_expected = 0.5 * HBAR * omega_expected * lambda0;

    // Read back the first plateau jump in the field sweep. With the default n_s the
    // sweep starts near nu = 5.17, so the first boundary is nu = 4.5.
    let mut jump_mid = None;
    for pair in curve.windows(2) {
        if pair[1].1 > 1.2 * pair[0].1 {
            jump_mid = Some(0.5 * (pair[0].0 + pair[1].0));
            break;
        }
    }
    let jump_mid = jump_mid.ok_or_else(|| LabError("no plateau step found".into()))?;
    let jump_expected = ns * PLANCK / (ELEMENTARY_CHARGE * (4.5 - offset));

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "hall_resistance_field",
                "magnetic field (T)",
                "quantized Hall resistance (ohm)",
                curve,
            ),
            Series::new("landau_levels", "Landau index n", "energy (eV)", levels),
        ],
        checks: vec![
            Check::relative(
                "Hall resistance at nu = 2 (ohm)",
                term,
                (
                    Evidence::Analytic,
                    "rho_xy = h/(nu e^2); R_K = h/e^2 = 25812.80745 ohm (von Klitzing 1980)",
                ),
                r2,
                rk2_expected,
                1e-8,
            ),
            Check::relative(
                "Landau level n = 0 (J)",
                term,
                (
                    Evidence::Convergence,
                    "finite-difference eigenvalue of -u'' + q^2 u (Sturm bisection) vs analytic E_0 = hbar omega_c / 2",
                ),
                e0,
                e0_expected,
                1e-3,
            ),
            Check::relative(
                "field of first plateau step (T)",
                term,
                (
                    Evidence::Analytic,
                    "filling crosses nu = 2.5 at B = n_s h / (e (2.5 - offset))",
                ),
                jump_mid,
                jump_expected,
                1e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-07-041: magnetoresistance
// ---------------------------------------------------------------------------

/// Independent full two-carrier Drude resistivity factor `rho_xx(B)/rho_xx(0)`.
fn full_two_carrier_factor(b: f64, n_e: f64, n_h: f64, mu_e: f64, mu_h: f64) -> f64 {
    let e = ELEMENTARY_CHARGE;
    let beta_e = mu_e * b;
    let beta_h = mu_h * b;
    let sigma_xx =
        e * (n_e * mu_e / (1.0 + beta_e * beta_e) + n_h * mu_h / (1.0 + beta_h * beta_h));
    let sigma_xy = e
        * b
        * (n_h * mu_h * mu_h / (1.0 + beta_h * beta_h)
            - n_e * mu_e * mu_e / (1.0 + beta_e * beta_e));
    let rho_xx = sigma_xx / (sigma_xx * sigma_xx + sigma_xy * sigma_xy);
    let rho0 = 1.0 / (e * (n_e * mu_e + n_h * mu_h));
    rho_xx / rho0
}

fn magnetoresistance_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-07-041"];
    let rho_perp = crate::semiconductors::Resistivity::new(p.si_value(P_RHOP)?);
    let ratio = p.get_f64(P_AMR)?;
    let rho_parallel = crate::semiconductors::Resistivity::new(rho_perp.value() * (1.0 + ratio));
    let n_e = CarrierDensity::new(p.si_value(P_NE)?);
    let n_h = CarrierDensity::new(p.si_value(P_NH)?);
    let mu_e = Mobility::new(p.si_value(P_MUE)?);
    let mu_h = Mobility::new(p.si_value(P_MUH)?);

    let mut amr_curve = Vec::with_capacity(181);
    for i in 0..=180 {
        let theta = core::f64::consts::PI * i as f64 / 180.0;
        let rho =
            magnetotransport::amr_resistivity(theta, rho_perp, rho_parallel).map_err(lab_err)?;
        amr_curve.push((theta, rho.value()));
    }

    let mut drude_curve = Vec::with_capacity(51);
    for i in 0..=50 {
        let b = 0.01 * i as f64;
        let factor = magnetotransport::two_carrier_low_field_factor(
            crate::semiconductors::MagneticFluxDensity::new(b),
            n_e,
            n_h,
            mu_e,
            mu_h,
        )
        .map_err(lab_err)?;
        drude_curve.push((b, factor));
    }

    // Diagnostic map of combined resistivity over angle and field.
    const W: usize = 144;
    const H: usize = 144;
    let mut field_map = vec![0.0; W * H];
    for iy in 0..H {
        let b = 0.5 * iy as f64 / (H - 1) as f64;
        let factor = magnetotransport::two_carrier_low_field_factor(
            crate::semiconductors::MagneticFluxDensity::new(b),
            n_e,
            n_h,
            mu_e,
            mu_h,
        )
        .map_err(lab_err)?;
        for ix in 0..W {
            let theta = core::f64::consts::PI * ix as f64 / (W - 1) as f64;
            let rho = magnetotransport::amr_resistivity(theta, rho_perp, rho_parallel)
                .map_err(lab_err)?
                .value();
            field_map[iy * W + ix] = rho * factor;
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "magnetoresistivity_map",
        format!("rho(theta, B) (ohm m), theta 0..pi, B 0..0.5 T, range {lo:.3e}..{hi:.3e}"),
        W,
        H,
        &field_map,
        (lo, hi),
    )?;

    // Spherical average by Simpson quadrature of the model's AMR curve.
    let n = 720usize;
    let dtheta = core::f64::consts::PI / n as f64;
    let mut sum = 0.0;
    for i in 0..=n {
        let theta = i as f64 * dtheta;
        let y = magnetotransport::amr_resistivity(theta, rho_perp, rho_parallel)
            .map_err(lab_err)?
            .value()
            * theta.sin();
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        sum += w * y;
    }
    let average = 0.5 * sum * dtheta / 3.0;
    let average_expected = (rho_parallel.value() + 2.0 * rho_perp.value()) / 3.0;

    let theta0 = amr_curve
        .first()
        .ok_or_else(|| LabError("empty AMR series".into()))?
        .1;
    let theta90 = amr_curve
        .get(90)
        .ok_or_else(|| LabError("missing AMR midpoint".into()))?
        .1;

    let b_probe = 0.01;
    let model_factor = magnetotransport::two_carrier_low_field_factor(
        crate::semiconductors::MagneticFluxDensity::new(b_probe),
        n_e,
        n_h,
        mu_e,
        mu_h,
    )
    .map_err(lab_err)?;
    let full_factor = full_two_carrier_factor(
        b_probe,
        n_e.value(),
        n_h.value(),
        mu_e.value(),
        mu_h.value(),
    );

    let single_carrier = magnetotransport::two_carrier_low_field_factor(
        crate::semiconductors::MagneticFluxDensity::new(b_probe),
        n_e,
        CarrierDensity::new(0.0),
        mu_e,
        mu_h,
    )
    .map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "amr_angle",
                "magnetization angle theta (rad)",
                "resistivity (ohm m)",
                amr_curve,
            ),
            Series::new(
                "drude_low_field",
                "magnetic field (T)",
                "rho_xx(B) / rho_xx(0)",
                drude_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "AMR resistivity at theta = 0 (ohm m)",
                term,
                (
                    Evidence::Analytic,
                    "rho(0) = rho_parallel = rho_perp (1 + ratio)",
                ),
                theta0,
                rho_parallel.value(),
                1e-12,
            ),
            Check::relative(
                "AMR resistivity at theta = pi/2 (ohm m)",
                term,
                (Evidence::Analytic, "rho(pi/2) = rho_perp"),
                theta90,
                rho_perp.value(),
                1e-12,
            ),
            Check::relative(
                "spherical average of AMR resistivity (ohm m)",
                term,
                (
                    Evidence::Invariant,
                    "langle cos^2 theta rangle = 1/3 gives (rho_parallel + 2 rho_perp)/3",
                ),
                average,
                average_expected,
                1e-6,
            ),
            Check::absolute(
                "two-carrier factor at 0.01 T (low field vs full Drude)",
                term,
                (
                    Evidence::Convergence,
                    "full two-carrier Drude tensor inversion vs low-field expansion",
                ),
                model_factor,
                full_factor,
                1e-9,
            ),
            Check::absolute(
                "single-carrier magnetoresistance factor",
                term,
                (
                    Evidence::Invariant,
                    "single-carrier Drude has no transverse magnetoresistance",
                ),
                single_carrier,
                1.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-07-042: tunnel magnetoresistance
// ---------------------------------------------------------------------------

fn tmr_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-07-042"];
    let p1 = p.get_f64(P_P1)?;
    let p2 = p.get_f64(P_P2)?;

    let mut curve = Vec::with_capacity(181);
    for i in 0..=180 {
        let theta = core::f64::consts::PI * i as f64 / 180.0;
        let g = magnetotransport::tunnel_conductance_normalized(theta, p1, p2).map_err(lab_err)?;
        curve.push((theta, g));
    }

    const W: usize = 144;
    const H: usize = 144;
    let mut field_map = vec![0.0; W * H];
    for iy in 0..H {
        let pv = -0.9 + 1.8 * iy as f64 / (H - 1) as f64;
        for ix in 0..W {
            let theta = core::f64::consts::PI * ix as f64 / (W - 1) as f64;
            field_map[iy * W + ix] =
                magnetotransport::tunnel_conductance_normalized(theta, pv, p2).map_err(lab_err)?;
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "tmr_conductance_map",
        format!("G(theta, P1) / G_P, theta 0..pi, P1 -0.9..0.9, P2 fixed; range {lo:.3}..{hi:.3}"),
        W,
        H,
        &field_map,
        (lo, hi),
    )?;

    // Discrete spin-resolved state count for P = 0.5: N_up = 3, N_down = 1.
    let n_up = 3.0_f64;
    let n_down = 1.0_f64;
    let g_p = n_up * n_up + n_down * n_down;
    let g_ap = n_up * n_down + n_down * n_up;
    let tmr_counted = (g_p - g_ap) / g_ap;
    let tmr = magnetotransport::julliere_tmr(0.5, 0.5).map_err(lab_err)?;

    let prod = p1 * p2;
    let gap_ratio = (1.0 - prod) / (1.0 + prod);
    let end_y = curve
        .last()
        .ok_or_else(|| LabError("empty TMR series".into()))?
        .1;
    let mid_y = curve
        .get(90)
        .ok_or_else(|| LabError("missing TMR midpoint".into()))?
        .1;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "tunnel_conductance_angle",
            "relative magnetization angle theta (rad)",
            "G(theta) / G_P",
            curve,
        )],
        checks: vec![
            Check::relative(
                "Julliere TMR at P1 = P2 = 0.5",
                term,
                (
                    Evidence::Analytic,
                    "state count N_up = 3, N_down = 1 gives P = 0.5; (G_P - G_AP)/G_AP = (10 - 6)/6 = 2/3",
                ),
                tmr,
                tmr_counted,
                1e-12,
            ),
            Check::relative(
                "series conductance at theta = pi",
                term,
                (Evidence::Analytic, "G_AP / G_P = (1 - P1 P2) / (1 + P1 P2)"),
                end_y,
                gap_ratio,
                1e-12,
            ),
            Check::relative(
                "conductance at theta = pi/2",
                term,
                (Evidence::Analytic, "G(pi/2) / G_P = (1 + G_AP/G_P) / 2"),
                mid_y,
                0.5 * (1.0 + gap_ratio),
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-07-056, PH-07-057, PH-07-058: pn junction
// ---------------------------------------------------------------------------

fn junction_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms_diode = &["PH-07-056"];
    let terms_pv = &["PH-07-057"];
    let terms_avalanche = &["PH-07-058"];
    let temp = p.si_value(P_J_TEMP)?;
    let ideality = p.get_f64(P_J_N)?;
    let j_s = CurrentDensity::new(p.si_value(P_J_JS)?);
    let eg = p.si_value(P_J_EG)?;
    let irradiance = p.si_value(P_J_P)?;
    let wavelength = Length::new(p.si_value(P_J_LAMBDA)?);
    let exponent = p.get_f64(P_J_EXP)?;
    let v_breakdown = Voltage::new(p.si_value(P_J_VB)?);

    // Dark I-V curve (includes +-0.1 V on the 0.01 V grid).
    let mut dark = Vec::with_capacity(81);
    for i in 0..=80 {
        let v = -0.2 + 0.01 * i as f64;
        let j = junction::diode_current_density(Voltage::new(v), j_s, ideality, temp)
            .map_err(lab_err)?;
        dark.push((v, j.value()));
    }
    let j_plus = dark
        .get(30)
        .ok_or_else(|| LabError("missing +0.1 V point".into()))?
        .1;
    let j_minus = dark
        .get(10)
        .ok_or_else(|| LabError("missing -0.1 V point".into()))?
        .1;
    let ratio_series = (j_plus / j_minus).abs();

    // Photovoltaic current density.
    let j_l =
        junction::short_circuit_current_density(wavelength, irradiance, eg).map_err(lab_err)?;
    let mut pv_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let v = 0.01 * i as f64;
        let j = junction::photovoltaic_current_density(Voltage::new(v), j_s, j_l, ideality, temp)
            .map_err(lab_err)?;
        pv_curve.push((v, j.value()));
    }

    // Ideal EQE against wavelength.
    let mut eqe_curve = Vec::with_capacity(91);
    for i in 0..=90 {
        let nm = 300.0 + 10.0 * i as f64;
        let eqe = junction::ideal_eqe(Length::new(nm * 1e-9), eg).map_err(lab_err)?;
        eqe_curve.push((nm, eqe));
    }

    // Avalanche multiplication against reverse voltage; index 50 is exactly V_B/2.
    let mut avalanche = Vec::with_capacity(100);
    for i in 0..=99 {
        let v = 0.99 * v_breakdown.value() * i as f64 / 99.0;
        let m = junction::avalanche_multiplication(Voltage::new(v), v_breakdown, exponent)
            .map_err(lab_err)?;
        avalanche.push((v, m));
    }
    let m_half_series = avalanche
        .get(50)
        .ok_or_else(|| LabError("missing half-breakdown point".into()))?
        .1;

    // Diagnostic map: log10 |J| of the illuminated junction vs V and irradiance.
    const W: usize = 144;
    const H: usize = 144;
    let mut field_map = vec![0.0; W * H];
    for iy in 0..H {
        let irr = irradiance * (0.2 + 1.8 * iy as f64 / (H - 1) as f64);
        let jl_here =
            junction::short_circuit_current_density(wavelength, irr, eg).map_err(lab_err)?;
        for ix in 0..W {
            let v = 0.8 * ix as f64 / (W - 1) as f64;
            let j = junction::photovoltaic_current_density(
                Voltage::new(v),
                j_s,
                jl_here,
                ideality,
                temp,
            )
            .map_err(lab_err)?;
            field_map[iy * W + ix] = j.value().abs().max(1e-30).log10();
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "photovoltaic_current_map",
        format!(
            "log10(|J| / A m^-2), V 0..0.8 V, irradiance 0.2..2x default, range {lo:.2}..{hi:.2}"
        ),
        W,
        H,
        &field_map,
        (lo, hi),
    )?;

    // Independent analytic values.
    let vt = BOLTZMANN * temp / ELEMENTARY_CHARGE;
    let x = 0.1 / (ideality * vt);
    let ratio_expected = x.exp();
    let flux_expected = 10.0 * 532e-9 / (PLANCK * SPEED_OF_LIGHT);
    let jsc_expected = ELEMENTARY_CHARGE * flux_expected;
    let jsc_model =
        junction::short_circuit_current_density(Length::new(532e-9), 10.0, SILICON_BANDGAP_J)
            .map_err(lab_err)?
            .value();
    let jl_check = CurrentDensity::new(4.29);
    let js_check = CurrentDensity::new(1.0e-8);
    let voc_model = junction::open_circuit_voltage(jl_check, js_check, 1.0, 300.0)
        .map_err(lab_err)?
        .value();
    let vt300 = BOLTZMANN * 300.0 / ELEMENTARY_CHARGE;
    let voc_expected = vt300 * (4.29_f64 / 1.0e-8 + 1.0).ln();

    let m_half_expected = 1.0 / (1.0 - 0.5_f64.powf(4.0));
    let x_small = 0.05_f64;
    let m_small = junction::avalanche_multiplication(
        Voltage::new(v_breakdown.value() * x_small),
        v_breakdown,
        4.0,
    )
    .map_err(lab_err)?;
    let m_small_expected = 1.0 + x_small.powi(4);
    let m_limit = junction::avalanche_multiplication(
        Voltage::new(v_breakdown.value() * 1e-9),
        v_breakdown,
        4.0,
    )
    .map_err(lab_err)?;

    let mut geometric = 0.0;
    let mut term_power = 1.0;
    for _ in 0..60 {
        geometric += term_power;
        term_power *= 0.5;
    }
    let m_geom = junction::multiplication_from_ionization(0.5).map_err(lab_err)?;

    // Energy bound: largest output power density on the illuminated curve <= irradiance.
    let mut max_power: f64 = 0.0;
    for &(v, j) in &pv_curve {
        max_power = max_power.max(-j * v);
    }
    let power_ratio = max_power / irradiance;

    let eqe_above = junction::ideal_eqe(Length::new(532e-9), SILICON_BANDGAP_J).map_err(lab_err)?;
    let eqe_below =
        junction::ideal_eqe(Length::new(1200e-9), SILICON_BANDGAP_J).map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "dark_iv",
                "voltage (V)",
                "dark current density (A m^-2)",
                dark,
            ),
            Series::new(
                "illuminated_iv",
                "voltage (V)",
                "illuminated current density (A m^-2)",
                pv_curve,
            ),
            Series::new("ideal_eqe", "wavelength (nm)", "EQE (1)", eqe_curve),
            Series::new(
                "avalanche_multiplication",
                "reverse voltage (V)",
                "multiplication M (1)",
                avalanche,
            ),
        ],
        checks: vec![
            Check::relative(
                "rectification ratio at V = +-0.1 V (series readback)",
                terms_diode,
                (
                    Evidence::Analytic,
                    "ideal diode ratio |J(+V)/J(-V)| = exp(V/(n V_T))",
                ),
                ratio_series,
                ratio_expected,
                1e-9,
            ),
            Check::relative(
                "monochromatic J_sc at 532 nm, 10 W m^-2 (A m^-2)",
                terms_pv,
                (Evidence::Analytic, "J_sc = e P lambda / (h c) for EQE = 1"),
                jsc_model,
                jsc_expected,
                1e-9,
            ),
            Check::relative(
                "open-circuit voltage for J_L = 4.29, J_s = 1e-8 A m^-2 (V)",
                terms_pv,
                (
                    Evidence::Analytic,
                    "V_oc = n V_T ln(J_L/J_s + 1), V_T = k_B T / e",
                ),
                voc_model,
                voc_expected,
                1e-9,
            ),
            Check::absolute(
                "ideal EQE above/below the bandgap edge",
                terms_pv,
                (
                    Evidence::Analytic,
                    "EQE = 1 for 532 nm (2.33 eV > 1.12 eV), 0 for 1200 nm (1.03 eV < 1.12 eV)",
                ),
                eqe_above - eqe_below,
                1.0,
                1e-12,
            ),
            Check::absolute(
                "peak output power / incident irradiance (1)",
                terms_pv,
                (
                    Evidence::Invariant,
                    "energy conservation: electrical output does not exceed incident light power",
                ),
                power_ratio,
                0.0,
                1.0,
            ),
            Check::relative(
                "avalanche M at V = V_B/2, n = 4 (series readback)",
                terms_avalanche,
                (
                    Evidence::Analytic,
                    "M = 1/(1 - (1/2)^4) = 16/15 (Miller 1955)",
                ),
                m_half_series,
                m_half_expected,
                1e-12,
            ),
            Check::absolute(
                "avalanche Taylor residual at V/V_B = 0.05",
                terms_avalanche,
                (Evidence::Analytic, "M = 1 + x^4 + O(x^8) for x = V/V_B"),
                m_small,
                m_small_expected,
                1e-9,
            ),
            Check::absolute(
                "avalanche limit V -> 0",
                terms_avalanche,
                (Evidence::Analytic, "M -> 1 as V -> 0"),
                m_limit,
                1.0,
                1e-12,
            ),
            Check::absolute(
                "multiplication from ionization integral I = 0.5",
                terms_avalanche,
                (
                    Evidence::Invariant,
                    "geometric series sum_{k=0}^{60} (1/2)^k -> 1/(1 - I)",
                ),
                m_geom,
                geometric,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// All labs of the semiconductor module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "em.semiconductor_conduction",
            title: "半導体の伝導（キャリア密度と伝導度）",
            terms: &["PH-07-009"],
            params: &[P_TEMP, P_DONOR, P_ACCEPTOR, P_EG_SCALE, P_MU_SCALE],
            run: conduction_lab,
        },
        Lab {
            id: "em.quantum_hall",
            title: "量子ホール効果（プラトーと Landau 準位）",
            terms: &["PH-07-040"],
            params: &[P_NS, P_OFFSET, P_MASS, P_B],
            run: quantum_hall_lab,
        },
        Lab {
            id: "em.magnetoresistance",
            title: "磁気抵抗効果（AMR と二種キャリア Drude）",
            terms: &["PH-07-041"],
            params: &[P_RHOP, P_AMR, P_NE, P_NH, P_MUE, P_MUH],
            run: magnetoresistance_lab,
        },
        Lab {
            id: "em.tunnel_magnetoresistance",
            title: "トンネル磁気抵抗（Julliere モデル）",
            terms: &["PH-07-042"],
            params: &[P_P1, P_P2],
            run: tmr_lab,
        },
        Lab {
            id: "em.pn_junction",
            title: "pn 接合（整流・光起電力・アバランシェ降伏）",
            terms: &["PH-07-056", "PH-07-057", "PH-07-058"],
            params: &[
                P_J_TEMP, P_J_N, P_J_JS, P_J_EG, P_J_P, P_J_LAMBDA, P_J_EXP, P_J_VB,
            ],
            run: junction_lab,
        },
    ]
}
