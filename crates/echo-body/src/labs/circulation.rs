//! Labs of T-0383: blood flow and vessels, heart and blood pressure, breathing and gas exchange,
//! skin blood flow, heart rate variability.

use core::f64::consts::PI;

use echo_core::units::{Length, Pressure, Time, Volume};
use echo_lab::quick::{analytic, converged, curve, invariant, map, measured, path_curve, solve};
use echo_lab::{Lab, LabError, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::circulation as c;

const RHO: f64 = 1060.0;

fn vessels(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-15-010"];
    const E: &[&str] = &["PH-15-011"];
    let mu = p.si_value("body.circulation.viscosity")?;
    let modulus = p.si_value("body.circulation.artery_modulus")?;
    let (r, l) = (2.0e-3, 0.1);
    let dp = Pressure::new(200.0);
    let flow = c::poiseuille_flow(dp, Length::new(r), Length::new(l), mu).map_err(lab_err)?;
    let speed = |x: f64| {
        c::poiseuille_velocity(dp, Length::new(r), Length::new(l), mu, Length::new(x))
            .map_or(0.0, |v| v.value())
    };
    let quad = c::poiseuille_flow_quadrature(dp, Length::new(r), Length::new(l), mu, 400)
        .map_err(lab_err)?;
    // Wall shear stress carries the whole pressure force: 2 pi r L tau = pi r^2 dP.
    let h = 1.0e-7;
    let shear = mu * speed(r - h) / h;
    let pwv = |m: f64| {
        c::moens_korteweg_speed(
            Pressure::new(m),
            Length::new(1.5e-3),
            Length::new(1.0e-2),
            RHO,
        )
        .map_or(f64::NAN, |v| v.value())
    };
    // Independent wave speed: pressure pulse in a thin elastic tube by finite differences,
    // rho u_t = -p_x and p_t = -(E h / 2 r) u_x, timed over half a metre.
    let stiffness = modulus * 1.5e-3 / (2.0 * 1.0e-2);
    let (n, dx) = (600usize, 2.0e-3);
    let dt = 0.5 * dx / (stiffness / RHO).sqrt();
    let mut pr: Vec<f64> = (0..n)
        .map(|i| (-((i as f64 * dx - 0.2) / 0.03).powi(2)).exp())
        .collect();
    let mut u: Vec<f64> = pr.iter().map(|v| v / (RHO * stiffness).sqrt()).collect();
    let steps = 500;
    let peak = |v: &[f64]| {
        let i = (1..n - 1)
            .max_by(|a, b| v[*a].total_cmp(&v[*b]))
            .unwrap_or(1);
        let d = 0.5 * (v[i - 1] - v[i + 1]) / (v[i - 1] - 2.0 * v[i] + v[i + 1]);
        (i as f64 + d) * dx
    };
    let start = peak(&pr);
    for _ in 0..steps {
        // u lives half a cell and half a step ahead; the offset cancels in the timing.
        for i in 0..n - 1 {
            u[i] -= dt / (RHO * dx) * (pr[i + 1] - pr[i]);
        }
        for i in 1..n {
            pr[i] -= dt * stiffness / dx * (u[i] - u[i - 1]);
        }
    }
    let timed = (peak(&pr) - start) / (steps as f64 * dt);
    let image = map(
        "artery_velocity",
        "半径 2 mm の動脈の断面の流速（圧力差 200 Pa / 0.1 m、色の上限は中心の流速）",
        (128, 128),
        (0.0, 1.0),
        |x, y| speed(2.2 * r * (x - 0.5).hypot(y - 0.5)).max(0.0) / speed(0.0),
    )?;
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "velocity_profile",
                "radius (mm)",
                "speed (m/s)",
                (0.0, 2.0, 40),
                |x| speed(x * 1e-3),
            ),
            curve(
                "pulse_wave_speed",
                "wall modulus (MPa)",
                "wave speed (m/s)",
                (0.2 * modulus * 1e-6, 3.0 * modulus * 1e-6, 40),
                |m| pwv(m * 1e6),
            ),
        ],
        checks: vec![
            converged(
                "flow from the integrated profile over the closed form (1)",
                F,
                "quadrature of the parabolic profile over the cross-section",
                quad / flow,
                1.0,
                1e-4,
            ),
            analytic(
                "wall shear stress (Pa)",
                F,
                "force balance of the column of blood: tau = r dP / 2 L",
                shear,
                r * dp.value() / (2.0 * l),
                1e-3,
            ),
            converged(
                "pulse wave speed timed in a simulated tube (m/s)",
                E,
                "finite differences of the momentum and wall equations against Moens-Korteweg",
                timed,
                pwv(modulus),
                0.05,
            ),
            measured(
                "pulse wave speed of a young aorta (m/s)",
                E,
                "about 5-7 m/s in young adults (reference values for arterial stiffness 2010; unverified)",
                pwv(5.0e5),
                6.0,
                1.0,
            ),
        ],
        warnings: vec!["定常の層流。脈動（Womersley 数 > 1）では流速の分布が平らになる".into()],
        ..LabOutput::default()
    })
}

/// Inflow of the ventricle (m^3/s): half-sine ejection over a third of the beat.
fn ejection(t: f64, rate: f64, stroke: f64) -> f64 {
    let phase = (t * rate).fract();
    if phase < 1.0 / 3.0 {
        stroke * rate * 1.5 * PI * (3.0 * PI * phase).sin()
    } else {
        0.0
    }
}

fn heart(p: &ParamSet) -> Result<LabOutput, LabError> {
    const H: &[&str] = &["PH-15-012"];
    const B: &[&str] = &["PH-15-044"];
    let rate = p.si_value("body.circulation.heart_rate")?;
    let resistance = p.si_value("body.circulation.peripheral_resistance")?;
    let stroke = c::stroke_volume(Volume::new(120e-6), Volume::new(40e-6))
        .map_err(lab_err)?
        .value();
    let compliance = 1.2e-8; // m^3/Pa, 1.6 mL/mmHg (unverified)
    let steps = 30_000;
    // The last of thirty beats of a circulation with the given rate and resistance.
    let beat = |rate: f64, resistance: f64| -> Result<Vec<(f64, f64)>, LabError> {
        let dt = Time::new(30.0 / rate / steps as f64);
        let mut path = c::windkessel_rk4(
            Pressure::new(1.0e4),
            |t| ejection(t, rate, stroke),
            compliance,
            resistance,
            dt,
            steps,
        )
        .map_err(lab_err)?;
        Ok(path.split_off(path.len() - steps / 30))
    };
    let last = beat(rate, resistance)?;
    let mean = last.iter().map(|x| x.1).sum::<f64>() / last.len() as f64;
    let rest = beat(70.0 / 60.0, 1.33e8)?;
    let top = rest.iter().map(|x| x.1).fold(0.0, f64::max);
    let low = rest.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
    let mmhg = c::mmhg_to_pa(1.0);
    let decay = c::windkessel_decay(Pressure::new(1.0e4), compliance, resistance, Time::new(1.0))
        .map_err(lab_err)?
        .value();
    let free = solve([1.0e4], 1e-3, 1000, |_, y| {
        [-y[0] / (resistance * compliance)]
    });
    // Loss of blood: the reflex raises the resistance until the pressure is back.
    let inflow = 0.8 * stroke * rate;
    let reflex = c::windkessel_baroreflex(
        Pressure::new(0.8 * stroke * rate * resistance),
        |_| inflow,
        inflow,
        compliance,
        resistance,
        Pressure::new(stroke * rate * resistance),
        0.2,
        5.0,
        Time::new(0.02),
        10_000,
    )
    .map_err(lab_err)?;
    let settled = reflex.last().map_or(f64::NAN, |x| x.1) / (stroke * rate * resistance);
    let trace = last
        .iter()
        .step_by(5)
        .map(|(t, v)| (*t, v / mmhg))
        .collect();
    Ok(LabOutput {
        series: vec![
            Series::new("arterial_pressure", "time (s)", "pressure (mmHg)", trace),
            Series::new(
                "baroreflex",
                "time (s)",
                "pressure after losing 20 % of the output (mmHg)",
                reflex
                    .iter()
                    .step_by(50)
                    .map(|(t, v)| (*t, v / mmhg))
                    .collect(),
            ),
        ],
        checks: vec![
            analytic(
                "mean pressure over output times resistance (1)",
                B,
                "conservation of blood over a beat: <P> = <Q> R",
                mean / (stroke * rate * resistance),
                1.0,
                2e-3,
            ),
            converged(
                "diastolic decay after one second, closed form over RK4 (1)",
                H,
                "exp(-t / RC) against an integration of C dP/dt = -P/R",
                decay / free[1000].1[0],
                1.0,
                1e-9,
            ),
            measured(
                "systolic pressure at 70 beats per minute (mmHg)",
                B,
                "120/80 mmHg at rest (textbook normal values)",
                top / mmhg,
                120.0,
                15.0,
            ),
            measured(
                "diastolic pressure at 70 beats per minute (mmHg)",
                B,
                "120/80 mmHg at rest (textbook normal values)",
                low / mmhg,
                80.0,
                12.0,
            ),
            invariant(
                "pressure restored by the reflex over the set point (1)",
                B,
                "steady state of a proportional regulator of loop gain g tau = 1: (0.8 + 1) / (1 + 1)",
                settled,
                0.9,
                1e-3,
            ),
            measured(
                "cardiac output at 70 beats per minute (L/min)",
                H,
                "about 5-6 L/min at rest (textbook)",
                stroke * 70.0 * 1e3,
                5.6,
                0.6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn lungs(p: &ParamSet) -> Result<LabOutput, LabError> {
    const V: &[&str] = &["PH-15-013"];
    const G: &[&str] = &["PH-15-014"];
    let compliance = p.si_value("body.circulation.lung_compliance")?;
    let pressure = p.si_value("body.circulation.barometric_pressure")? * 1e-3;
    let resistance = 2.0e5; // Pa s m^-3, 2 cmH2O s/L (unverified)
    let muscle = 500.0;
    let tau = c::rc_time_constant(compliance, resistance)
        .map_err(lab_err)?
        .value();
    let filled = |t: f64| {
        c::rc_volume_analytic(Pressure::new(muscle), compliance, resistance, Time::new(t))
            .map_or(f64::NAN, |v| v.value())
    };
    let numeric = c::rc_volume_rk4(
        Volume::new(0.0),
        Pressure::new(muscle),
        compliance,
        resistance,
        Time::new(tau / 200.0),
        400,
    )
    .map_err(lab_err)?
    .value();
    let vapour = c::water_vapor_pressure_kpa(37.0).map_err(lab_err)?;
    let alveolar = |pb: f64, co2: f64| c::alveolar_po2_kpa(pb, 0.2093, vapour, co2, 0.8);
    let here = alveolar(pressure, 5.3).map_err(lab_err)?;
    let sat = |x: f64| c::hemoglobin_saturation(x).unwrap_or(f64::NAN);
    let end = c::capillary_oxygen_uptake(5.3, here, 8.0, Time::new(0.75), Time::new(1e-4), 7500)
        .map_err(lab_err)?;
    let breaths = solve([0.0], 0.01, 1200, |t, y| {
        let drive = 0.5 * muscle * (1.0 - (2.0 * PI * t / 4.0).cos());
        [(drive - y[0] / compliance) / resistance]
    });
    Ok(LabOutput {
        series: vec![
            path_curve("breathing", "time (s)", "inhaled volume (m^3)", &breaths, 0),
            curve(
                "oxygen_dissociation",
                "oxygen pressure (kPa)",
                "saturation (1)",
                (0.0, 15.0, 60),
                sat,
            ),
            curve(
                "alveolar_oxygen",
                "barometric pressure (kPa)",
                "alveolar oxygen pressure (kPa)",
                (0.8 * pressure, 1.2 * pressure, 20),
                |b| alveolar(b, 5.3).unwrap_or(f64::NAN),
            ),
        ],
        checks: vec![
            converged(
                "lung filling after two time constants, RK4 over closed form (1)",
                V,
                "P C (1 - exp(-2))",
                numeric / filled(2.0 * tau),
                1.0,
                1e-6,
            ),
            analytic(
                "initial inspiratory flow (m^3/s)",
                V,
                "at zero volume the whole pressure drives the flow: P / R",
                filled(tau * 1e-6) / (tau * 1e-6),
                muscle / resistance,
                1e-5,
            ),
            measured(
                "vapour pressure in the airways at 37 C (kPa)",
                G,
                "6.28 kPa = 47 mmHg (steam tables)",
                vapour,
                6.281,
                0.03,
            ),
            measured(
                "alveolar oxygen pressure at sea level (kPa)",
                G,
                "about 13.3 kPa = 100 mmHg (textbook)",
                alveolar(101.325, 5.3).map_err(lab_err)?,
                13.3,
                0.6,
            ),
            measured(
                "saturation of arterial blood, 13 kPa (1)",
                G,
                "0.97-0.98 (textbook dissociation curve)",
                sat(13.0),
                0.975,
                0.01,
            ),
            invariant(
                "end-capillary minus alveolar pressure (kPa)",
                G,
                "equilibrium is reached well within the 0.75 s of the transit",
                end - here,
                0.0,
                0.2,
            ),
        ],
        ..LabOutput::default()
    })
}

fn skin(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-15-017"];
    let perfusion = p.si_value("body.circulation.skin_perfusion")?;
    // Two centimetres of skin, fat and muscle of mean conductivity 0.25 W/(m K) (unverified).
    let (k, cb, thick, core, air, h) = (0.25, 3770.0, 0.02, 310.15, 298.15, 8.0);
    let steady = |w: f64, nodes: usize| {
        c::pennes_skin_steady(nodes, thick, k, w, RHO, cb, core, core, air, h).map_err(lab_err)
    };
    let here = steady(perfusion, 400)?;
    // Closed form: theta = T - T_a with theta(0) = 0 at the core side,
    // theta = A sinh(m x), k theta' = -h (T_s - T_air) at the surface.
    let m = (RHO * cb * perfusion / k).sqrt();
    let a = -h * (core - air) / (k * m * (m * thick).cosh() + h * (m * thick).sinh());
    let exact = core + a * (m * thick).sinh();
    let balance = (here.core_flux_w_m2 + here.perfusion_heat_w_m2 - here.surface_flux_w_m2)
        / here.surface_flux_w_m2;
    let mut points = Vec::new();
    for i in 0..=30 {
        let w = 1.0e-4 * 100.0_f64.powf(f64::from(i) / 30.0);
        points.push((w * 1e3, steady(w, 200)?.surface_k - 273.15));
    }
    let profile = here
        .temperature_k
        .iter()
        .enumerate()
        .step_by(8)
        .map(|(i, t)| (i as f64 * thick * 1e3 / 399.0, t - 273.15))
        .collect();
    Ok(LabOutput {
        series: vec![
            Series::new(
                "skin_profile",
                "depth from the core side (mm)",
                "T (C)",
                profile,
            ),
            Series::new(
                "surface_temperature",
                "perfusion (1e-3 1/s)",
                "skin temperature at 25 C air (C)",
                points,
            ),
        ],
        checks: vec![
            converged(
                "skin surface temperature, finite differences against sinh solution (K)",
                T,
                "closed form of k T'' = rho c w (T - T_a) with convection at the surface",
                here.surface_k,
                exact,
                0.01,
            ),
            invariant(
                "heat in from core and blood minus heat out over heat out (1)",
                T,
                "energy balance of the layer",
                balance,
                0.0,
                0.01,
            ),
            measured(
                "skin temperature at rest in 25 C air (C)",
                T,
                "about 33-34 C (comfort studies; unverified)",
                steady(5.0e-4, 400)?.surface_k - 273.15,
                33.5,
                1.5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn variability(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-15-045"];
    let rate = p.si_value("body.circulation.heart_rate")?;
    let mean = 1.0 / rate;
    let (amp, breath) = (0.04, 0.25);
    let quiet = c::rr_sequence(mean, amp, breath, 0.0, 4000, 1).map_err(lab_err)?;
    let (rmssd, sdnn) = c::rr_statistics(&quiet).map_err(lab_err)?;
    let noise = c::rr_sequence(mean, 0.0, breath, 0.02, 4000, 2).map_err(lab_err)?;
    let (rmssd_n, sdnn_n) = c::rr_statistics(&noise).map_err(lab_err)?;
    let mut time = 0.0;
    let trace = quiet
        .iter()
        .take(60)
        .map(|rr| {
            time += rr;
            (time, 60.0 / rr)
        })
        .collect();
    Ok(LabOutput {
        series: vec![Series::new(
            "heart_rate",
            "time (s)",
            "heart rate (1/min)",
            trace,
        )],
        checks: vec![
            analytic(
                "SDNN of a breathing oscillation (s)",
                T,
                "standard deviation of a sinusoid: A / sqrt 2",
                sdnn,
                amp / 2.0_f64.sqrt(),
                0.02,
            ),
            analytic(
                "RMSSD of a breathing oscillation (s)",
                T,
                "sqrt 2 A sin(pi f RR) for successive samples RR apart",
                rmssd,
                2.0_f64.sqrt() * amp * (PI * breath * mean).sin(),
                0.03,
            ),
            analytic(
                "RMSSD over SDNN of uncorrelated beats (1)",
                T,
                "difference of independent values: sqrt 2",
                rmssd_n / sdnn_n,
                2.0_f64.sqrt(),
                0.03,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "body.vessels",
            title: "血流と血管の弾性、脈波",
            terms: &["PH-15-010", "PH-15-011"],
            params: &[
                "body.circulation.viscosity",
                "body.circulation.artery_modulus",
            ],
            run: vessels,
        },
        Lab {
            id: "body.heart",
            title: "心拍と血圧の調節",
            terms: &["PH-15-012", "PH-15-044"],
            params: &[
                "body.circulation.heart_rate",
                "body.circulation.peripheral_resistance",
            ],
            run: heart,
        },
        Lab {
            id: "body.lungs",
            title: "呼吸運動と肺胞のガス交換",
            terms: &["PH-15-013", "PH-15-014"],
            params: &[
                "body.circulation.lung_compliance",
                "body.circulation.barometric_pressure",
            ],
            run: lungs,
        },
        Lab {
            id: "body.skin_blood_flow",
            title: "皮膚の血流と体表の温度",
            terms: &["PH-15-017"],
            params: &["body.circulation.skin_perfusion"],
            run: skin,
        },
        Lab {
            id: "body.heart_rate_variability",
            title: "心拍変動",
            terms: &["PH-15-045"],
            params: &["body.circulation.heart_rate"],
            run: variability,
        },
    ]
}
