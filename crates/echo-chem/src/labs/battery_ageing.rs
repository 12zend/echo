//! Phenomenon labs of T-0406: SEI growth, metal dendrite onset, battery ageing and
//! thermal runaway (ADR-0008).
//!
//! Terms: PH-24-004, PH-24-005, PH-24-006, PH-24-007

use echo_lab::color::false_color;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::battery_ageing::degradation::{
    arrhenius_factor, calendar_capacity_loss, calendar_rate, cycle_capacity_loss,
    degraded_resistance,
};
use crate::battery_ageing::dendrite::{
    dendrite_criterion, limiting_current, plating_favourable, sand_time,
};
use crate::battery_ageing::sei::{
    diffusion_limited_thickness, film_charge_per_area, film_resistance, side_reaction_current,
    thickness_from_rate, thickness_rate,
};
use crate::battery_ageing::thermal::{
    LumpedCell, SideReaction, ThermalState, adiabatic_temperature_rise, cooling_power,
    electrochemical_heat, integrate_lumped, semenov_margin, side_reaction_power,
};
use crate::battery_ageing::{
    Area, Concentration, Conductivity, CurrentDensity, Density, Diffusivity, ElectricCharge,
    ElectricCurrent, Frequency, HeatTransfer, Length, Mass, MolarEnergy, MolarMass, Power,
    Resistance, SpecificEnergy, SpecificHeat, Temperature, Time, Voltage,
};

const SEI_TERMS: &[&str] = &["PH-24-004"];
const DENDRITE_TERMS: &[&str] = &["PH-24-005"];
const AGING_TERMS: &[&str] = &["PH-24-006"];
const THERMAL_TERMS: &[&str] = &["PH-24-007"];

/// Returns the labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "chem.sei_film",
            title: "SEI 被膜の成長と抵抗",
            terms: SEI_TERMS,
            params: &["chem.sei.growth.scale", "chem.sei.resistance.scale"],
            run: sei_film,
        },
        Lab {
            id: "chem.dendrite_onset",
            title: "金属デンドライト析出の開始（Sand 時間と析出電位）",
            terms: DENDRITE_TERMS,
            params: &["chem.plating.potential.shift"],
            run: dendrite_onset,
        },
        Lab {
            id: "chem.battery_aging",
            title: "電池の劣化（カレンダー・サイクル・抵抗増加）",
            terms: AGING_TERMS,
            params: &[
                "chem.aging.cycle.scale",
                "chem.aging.calendar.scale",
                "chem.aging.resistance.scale",
            ],
            run: battery_aging,
        },
        Lab {
            id: "chem.thermal_runaway",
            title: "電池の熱暴走（集中定数・Semenov 判定）",
            terms: THERMAL_TERMS,
            params: &[
                "chem.thermal.reaction_heat.scale",
                "chem.thermal.onset.shift",
            ],
            run: thermal_runaway,
        },
    ]
}

const FARADAY_LOCAL: f64 = 96_485.332_12;
const GAS_LOCAL: f64 = 8.314_462_618;

/// Decodes a false-colour pixel back to the normalised scalar `t` in `[0, 1]` used to make it.
fn decode_false_color(pixel: [f32; 3]) -> f64 {
    let dist = |t: f64| -> f64 {
        let c = false_color(t);
        (0..3)
            .map(|k| {
                let d = f64::from(c[k]) - f64::from(pixel[k]);
                d * d
            })
            .sum()
    };
    let n = 512;
    let mut best_t = 0.0;
    let mut best_d = f64::INFINITY;
    for i in 0..=n {
        let t = i as f64 / n as f64;
        let d = dist(t);
        if d < best_d {
            best_d = d;
            best_t = t;
        }
    }
    let mut lo = (best_t - 1.0 / n as f64).max(0.0);
    let mut hi = (best_t + 1.0 / n as f64).min(1.0);
    for _ in 0..60 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if dist(m1) < dist(m2) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    0.5 * (lo + hi)
}

// ---------------------------------------------------------------------------
// Lab 1: SEI growth and resistance (PH-24-004)
// ---------------------------------------------------------------------------

fn sei_film(p: &ParamSet) -> Result<LabOutput, LabError> {
    let growth_scale = p.si_value("chem.sei.growth.scale")?;
    let resistance_scale = p.si_value("chem.sei.resistance.scale")?;
    let temperature = Temperature::new(298.15);
    let e_neg = Voltage::new(0.70);
    let e_sei = Voltage::new(0.80);
    let i0 = CurrentDensity::new(1.0e-5 * growth_scale);
    let molar_mass = MolarMass::new(0.073_89); // Li2CO3, model value unverified
    let density = Density::new(2100.0); // model value unverified
    let conductivity = Conductivity::new(1.0e-6); // model value unverified
    let diffusivity = Diffusivity::new(1.0e-18);
    let concentration = Concentration::new(500.0);
    let seconds_per_day = 86_400.0;

    let j_s = side_reaction_current(i0, 0.5, 1, temperature, e_neg, e_sei).map_err(lab_err)?;
    let rate = thickness_rate(j_s, molar_mass, density, 1).map_err(lab_err)?;

    // Series: thickness (µm) and film resistance (10^-4 Ω m²) against time in days.
    let mut points = Vec::new();
    let mut resistance_points = Vec::new();
    for day in 0..=365 {
        let t = Time::new(f64::from(day) * seconds_per_day);
        let delta = thickness_from_rate(rate, t).map_err(lab_err)?;
        points.push((f64::from(day), delta.value() * 1.0e6));
        let r = film_resistance(delta, conductivity, resistance_scale).map_err(lab_err)?;
        resistance_points.push((f64::from(day), r.value() * 1.0e4));
    }

    // Diagnostic map: thickness (µm) over (days, overpotential E_SEI - E_neg).
    let (w, h) = (128usize, 128usize);
    let mut field = vec![0.0; w * h];
    let max_um = 0.9;
    let day_of = |col: usize| 365.0 * col as f64 / (w - 1) as f64;
    let potential_of = |row: usize| 0.80 - 0.10 * row as f64 / (h - 1) as f64;
    for row in 0..h {
        let ep = potential_of(row);
        for col in 0..w {
            let t = Time::new(day_of(col) * seconds_per_day);
            let j = side_reaction_current(i0, 0.5, 1, temperature, Voltage::new(ep), e_sei)
                .map_err(lab_err)?;
            let r = thickness_rate(j, molar_mass, density, 1).map_err(lab_err)?;
            let d = thickness_from_rate(r, t).map_err(lab_err)?;
            field[row * w + col] = d.value() * 1.0e6;
        }
    }
    let image = LabImage::false_color(
        "sei_thickness",
        "SEI 被膜の厚さ (µm)、横軸 時間 0〜365 日、縦軸 負極電位 0.80〜0.70 V（E_SEI からの過電圧 0〜0.10 V）。0〜0.9 µm を偽色で表示",
        w,
        h,
        &field,
        (0.0, max_um),
    )?;

    // Independent expected value for the one-year constant-rate thickness.
    let drive = 0.5 * FARADAY_LOCAL * (0.70 - 0.80) / (GAS_LOCAL * 298.15);
    let j_expected = 1.0e-5 * growth_scale * (-drive).exp();
    let rate_expected = 0.073_89 * j_expected / (FARADAY_LOCAL * 2100.0);
    let delta_year_expected = rate_expected * 365.0 * seconds_per_day;

    // Independent RK4 integration of the diffusion-limited ODE
    // d(delta)/dt = (M/rho) D c / delta in log time tau = ln t (well conditioned near t=0).
    let year = 365.0 * seconds_per_day;
    let coef = (0.073_89 / 2100.0) * 1.0e-18 * 500.0;
    let t0 = 1.0_f64;
    let steps = 2_000usize;
    let tau0 = t0.ln();
    let tau1 = year.ln();
    let dtau = (tau1 - tau0) / steps as f64;
    let mut delta_num = (2.0 * coef * t0).sqrt();
    let mut tau = tau0;
    for _ in 0..steps {
        let f = |tau: f64, d: f64| tau.exp() * coef / d;
        let k1 = f(tau, delta_num);
        let k2 = f(tau + 0.5 * dtau, delta_num + 0.5 * dtau * k1);
        let k3 = f(tau + 0.5 * dtau, delta_num + 0.5 * dtau * k2);
        let k4 = f(tau + dtau, delta_num + dtau * k3);
        delta_num += dtau / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        tau += dtau;
    }
    let delta_analytic = diffusion_limited_thickness(
        Length::new(0.0),
        molar_mass,
        density,
        diffusivity,
        concentration,
        Time::new(year),
    )
    .map_err(lab_err)?
    .value();

    let delta_year =
        thickness_from_rate(rate, Time::new(365.0 * seconds_per_day)).map_err(lab_err)?;
    let charge = film_charge_per_area(delta_year, molar_mass, density, 1).map_err(lab_err)?;
    let charge_expected = j_s.value().abs() * 365.0 * seconds_per_day;
    let resistance =
        film_resistance(delta_year, conductivity, resistance_scale).map_err(lab_err)?;
    let resistance_expected = delta_year.value() / (1.0e-6 * resistance_scale);

    // Pixel read-back: decoded thickness from the image at (day 250, E_neg 0.75 V).
    let row = ((0.80 - 0.75) / 0.10 * (h - 1) as f64).round() as usize;
    let col = (250.0 / 365.0 * (w - 1) as f64).round() as usize;
    let decoded_um = decode_false_color(image.pixels[row * w + col]) * max_um;
    let day_at = day_of(col);
    let pot_at = potential_of(row);
    let drive_at = 0.5 * FARADAY_LOCAL * (pot_at - 0.80) / (GAS_LOCAL * 298.15);
    let expected_um = 0.073_89 * (1.0e-5 * growth_scale * (-drive_at).exp())
        / (FARADAY_LOCAL * 2100.0)
        * day_at
        * seconds_per_day
        * 1.0e6;

    Ok(LabOutput {
        series: vec![
            Series::new("sei_thickness", "time (day)", "SEI thickness (um)", points),
            Series::new(
                "sei_resistance",
                "time (day)",
                "SEI area-specific resistance (1e-4 ohm m^2)",
                resistance_points,
            ),
        ],
        images: vec![image],
        checks: vec![
            Check::relative(
                "SEI thickness after 1 year (m)",
                SEI_TERMS,
                (
                    Evidence::Analytic,
                    "M |j_s| t / (n F rho) with the Tafel current (independent evaluation)",
                ),
                delta_year.value(),
                delta_year_expected,
                1e-9,
            ),
            Check::relative(
                "diffusion-limited thickness at 1 year (m)",
                SEI_TERMS,
                (
                    Evidence::Convergence,
                    "RK4 integration of d(delta)/dt = (M/rho) D c / delta vs closed form",
                ),
                delta_analytic,
                delta_num,
                1e-6,
            ),
            Check::relative(
                "film charge balance q = n F rho delta / M (C m^-2)",
                SEI_TERMS,
                (
                    Evidence::Invariant,
                    "charge passed |j_s| t equals the charge stored in the film",
                ),
                charge.value(),
                charge_expected,
                1e-9,
            ),
            Check::relative(
                "film resistance delta / (sigma * scale) (ohm m^2)",
                SEI_TERMS,
                (
                    Evidence::Invariant,
                    "ohmic relation R = delta / sigma scaled by the resistance multiplier",
                ),
                resistance.value(),
                resistance_expected,
                1e-12,
            ),
            Check::relative(
                "thickness read back from false-colour pixel (um)",
                SEI_TERMS,
                (
                    Evidence::Analytic,
                    "decoded pixel at 250 days, 0.5 V vs independent Tafel growth",
                ),
                decoded_um,
                expected_um,
                1e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 2: dendrite onset (PH-24-005)
// ---------------------------------------------------------------------------

fn dendrite_onset(p: &ParamSet) -> Result<LabOutput, LabError> {
    let shift = p.si_value("chem.plating.potential.shift")?;
    let diffusivity = Diffusivity::new(1.0e-10);
    let c0 = Concentration::new(1000.0);
    let transference = 0.4_f64;
    let gap = Length::new(50.0e-6);
    let electrons = 1u32;
    let deposition = 0.10 + shift; // V
    let e_neg = 0.05; // V, below deposition by 0.05 V

    // Series: Sand time (hours) over current density 10..600 A m^-2.
    let mut points = Vec::new();
    for k in 0..=60 {
        let j = 10.0 + 590.0 * k as f64 / 60.0;
        let tau = sand_time(
            diffusivity,
            c0,
            CurrentDensity::new(j),
            transference,
            electrons,
        )
        .map_err(lab_err)?;
        points.push((j, tau.value() / 3600.0));
    }

    // Diagnostic map: onset time τ(j) (log10 hours) colour when plating is favourable,
    // zero elsewhere, over (current density 10..600 A/m², E_neg -0.30..0.30 V).
    let (w, h) = (128usize, 128usize);
    let mut field = vec![0.0; w * h];
    let j_of = |col: usize| 10.0 + 590.0 * col as f64 / (w - 1) as f64;
    let e_of = |row: usize| -0.30 + 0.60 * row as f64 / (h - 1) as f64;
    let tau_max_h = sand_time(
        diffusivity,
        c0,
        CurrentDensity::new(10.0),
        transference,
        electrons,
    )
    .map_err(lab_err)?
    .value()
        / 3600.0;
    for row in 0..h {
        let ep = e_of(row);
        let favourable =
            plating_favourable(Voltage::new(ep), Voltage::new(deposition)).map_err(lab_err)?;
        for col in 0..w {
            let j = j_of(col);
            let j_lim =
                limiting_current(diffusivity, c0, transference, gap, electrons).map_err(lab_err)?;
            let value = if favourable && j > j_lim.value() {
                let tau = sand_time(
                    diffusivity,
                    c0,
                    CurrentDensity::new(j),
                    transference,
                    electrons,
                )
                .map_err(lab_err)?
                .value()
                    / 3600.0;
                // Hue encodes how early dendrites start: 1 - tau/tau_max.
                1.0 - tau / tau_max_h
            } else {
                0.0
            };
            field[row * w + col] = value;
        }
    }
    let image = LabImage::false_color(
        "dendrite_onset",
        "デンドライト開始の早さ（1 - τ/τ_max、無次元 0〜1、τ は Sand 時間）、横軸 電流密度 10〜600 A m^-2、縦軸 負極電位 -0.30〜0.30 V（下が卑）。析出電位より上または j < j_lim は 0",
        w,
        h,
        &field,
        (0.0, 1.0),
    )?;

    // Independent finite-difference solution of the 1-D diffusion equation in a cell of gap L.
    // Constant flux J = j (1 - t+) / (n F) enters at x = 0; c(L) = c0.
    let j_probe = 400.0_f64; // A m^-2, above j_lim ~ 321.6 A m^-2
    let j_eff = j_probe * (1.0 - transference);
    let flux = j_eff / (electrons as f64 * FARADAY_LOCAL);
    let tau_model = sand_time(
        diffusivity,
        c0,
        CurrentDensity::new(j_probe),
        transference,
        electrons,
    )
    .map_err(lab_err)?
    .value();
    // Semi-infinite numerical domain of 12 mm, dx = 10 um, explicit Euler in time.
    let l_domain = 0.012_f64;
    let nx = 1200usize;
    let dx = l_domain / nx as f64;
    let d = 1.0e-10_f64;
    let dt = 0.05 * dx * dx / d;
    let mut c = vec![1000.0_f64; nx + 1];
    let mut t_now = 0.0_f64;
    let mut tau_num = None;
    let mut max_steps = 100_000usize;
    while max_steps > 0 {
        max_steps -= 1;
        let c_old0 = c[0];
        let mut c_new = c.clone();
        // Boundary cell 0 with flux J out of the domain toward the electrode.
        c_new[0] = c[0] + dt * (d * (2.0 * c[1] - 2.0 * c[0]) / (dx * dx) - 2.0 * flux / dx);
        for i in 1..nx {
            c_new[i] = c[i] + dt * d * (c[i + 1] - 2.0 * c[i] + c[i - 1]) / (dx * dx);
        }
        // Far boundary fixed at c0.
        c_new[nx] = 1000.0;
        if c_new[0] <= 0.0 {
            let frac = c_old0 / (c_old0 - c_new[0]);
            tau_num = Some(t_now + dt * frac);
            break;
        }
        c = c_new;
        t_now += dt;
    }
    let tau_numeric =
        tau_num.ok_or_else(|| LabError("surface concentration did not reach zero".into()))?;

    // Check the finite-gap limiting current by running the finite-gap diffusion solver.
    let j_lim = limiting_current(diffusivity, c0, transference, gap, electrons)
        .map_err(lab_err)?
        .value();
    let finite_gap_depletes = |j: f64| -> Result<bool, LabError> {
        let flux_g = j * (1.0 - transference) / (electrons as f64 * FARADAY_LOCAL);
        let n_gap = 40usize;
        let dx_g = gap.value() / n_gap as f64;
        let dt_g = 0.4 * dx_g * dx_g / d;
        let mut cg = vec![1000.0_f64; n_gap + 1];
        for _ in 0..20_000 {
            let mut next = cg.clone();
            next[0] = cg[0]
                + dt_g * (d * (2.0 * cg[1] - 2.0 * cg[0]) / (dx_g * dx_g) - 2.0 * flux_g / dx_g);
            for i in 1..n_gap {
                next[i] = cg[i] + dt_g * d * (cg[i + 1] - 2.0 * cg[i] + cg[i - 1]) / (dx_g * dx_g);
            }
            next[n_gap] = 1000.0;
            cg = next;
            if cg[0] <= 0.0 {
                return Ok(true);
            }
        }
        Ok(cg[0] <= 0.0)
    };
    let below_depletes = finite_gap_depletes(0.9 * j_lim)?;
    let above_depletes = finite_gap_depletes(1.1 * j_lim)?;

    // Criterion check: potential boundary flips with the shift.
    let below_pot = plating_favourable(Voltage::new(deposition - 0.01), Voltage::new(deposition))
        .map_err(lab_err)?;
    let above_pot = plating_favourable(Voltage::new(deposition + 0.01), Voltage::new(deposition))
        .map_err(lab_err)?;
    let criterion = dendrite_criterion(
        Voltage::new(e_neg),
        Voltage::new(deposition),
        CurrentDensity::new(400.0),
        diffusivity,
        c0,
        transference,
        gap,
        electrons,
        Time::new(1.0e6),
    )
    .map_err(lab_err)?;

    // Pixel read-back at (row for E=-0.10 V, col for j=400 A/m^2).
    let row = ((-0.10 + 0.30) / 0.60 * (h - 1) as f64).round() as usize;
    let col = ((400.0 - 10.0) / 590.0 * (w - 1) as f64).round() as usize;
    let decoded = decode_false_color(image.pixels[row * w + col]);
    let ep_at = e_of(row);
    let j_at = j_of(col);
    let expected = if ep_at < deposition && j_at > j_lim {
        let ratio = 10.0 / j_at;
        let tau_h = tau_max_h * ratio * ratio;
        1.0 - tau_h / tau_max_h
    } else {
        0.0
    };

    Ok(LabOutput {
        series: vec![Series::new(
            "sand_time",
            "current density (A m^-2)",
            "Sand time (h)",
            points,
        )],
        images: vec![image],
        checks: vec![
            Check::relative(
                "Sand time vs finite-difference diffusion depletion (s)",
                DENDRITE_TERMS,
                (
                    Evidence::Convergence,
                    "explicit 1-D diffusion with constant-flux boundary; surface c reaches zero",
                ),
                tau_model,
                tau_numeric,
                0.02,
            ),
            Check::absolute(
                "j_lim depletes above and not below (0/1)",
                DENDRITE_TERMS,
                (
                    Evidence::Invariant,
                    "finite-gap steady linear profile: j_lim = n F D c0 / ((1 - t+) L)",
                ),
                f64::from(u8::from(below_depletes)) + 2.0 * f64::from(u8::from(above_depletes)),
                2.0,
                0.0,
            ),
            Check::relative(
                "Sand time ratio tau(j)/tau(2j) (1)",
                DENDRITE_TERMS,
                (
                    Evidence::Analytic,
                    "tau is proportional to 1/j^2, so the ratio is 4",
                ),
                sand_time(
                    diffusivity,
                    c0,
                    CurrentDensity::new(400.0),
                    transference,
                    electrons,
                )
                .map_err(lab_err)?
                .value()
                    / sand_time(
                        diffusivity,
                        c0,
                        CurrentDensity::new(800.0),
                        transference,
                        electrons,
                    )
                    .map_err(lab_err)?
                    .value(),
                4.0,
                1e-12,
            ),
            Check::absolute(
                "plating criterion boundary (true/false)",
                DENDRITE_TERMS,
                (
                    Evidence::Analytic,
                    "E_neg < E_M: true just below, false just above",
                ),
                f64::from(u8::from(below_pot)) + 2.0 * f64::from(u8::from(above_pot)),
                1.0,
                0.0,
            ),
            Check::relative(
                "onset colour decoded at 400 A m^-2, -0.10 V (1)",
                DENDRITE_TERMS,
                (
                    Evidence::Analytic,
                    "1 - tau/tau_max at 300 A m^-2 where plating is favourable",
                ),
                decoded,
                expected,
                1e-3,
            ),
        ],
        warnings: if criterion.dendritic() {
            Vec::new()
        } else {
            vec!["probe state is not dendritic under the chosen conditions".to_string()]
        },
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 3: battery ageing (PH-24-006)
// ---------------------------------------------------------------------------

fn battery_aging(p: &ParamSet) -> Result<LabOutput, LabError> {
    let cycle_scale = p.si_value("chem.aging.cycle.scale")?;
    let calendar_scale = p.si_value("chem.aging.calendar.scale")?;
    let resistance_scale = p.si_value("chem.aging.resistance.scale")?;
    let q_max = ElectricCharge::new(7200.0); // 2 A h
    let q_cycle = 7200.0_f64;
    let kappa = 0.1 * cycle_scale; // C^(1/2)
    let k_ref = Frequency::new(1.0e-10 * calendar_scale);
    let activation = MolarEnergy::new(50_000.0);
    let t_ref = Temperature::new(298.15);
    let beta = 2.0_f64;
    let r0 = Resistance::new(0.05);
    let seconds_per_day = 86_400.0;
    let days_per_cycle = 1.0_f64;

    // Series: capacity retention against cycle number (one cycle per day, 2000 cycles).
    let mut points = Vec::new();
    for cyc in 0..=20 {
        let cycles = f64::from(cyc) * 100.0;
        let throughput = ElectricCharge::new(cycles * q_cycle);
        let q_cyc = cycle_capacity_loss(kappa, throughput).map_err(lab_err)?;
        let days = cycles * days_per_cycle;
        let rate = calendar_rate(k_ref, activation, t_ref, t_ref).map_err(lab_err)?;
        let q_cal = calendar_capacity_loss(rate, 1.0, q_max, Time::new(days * seconds_per_day))
            .map_err(lab_err)?;
        let total = (q_cyc.value() + q_cal.value()).min(q_max.value());
        points.push((cycles, 1.0 - total / q_max.value()));
    }

    // Diagnostic map: resistance increase ratio ΔR/R0 over (temperature 280..320 K, days 0..365).
    let (w, h) = (128usize, 128usize);
    let mut field = vec![0.0; w * h];
    let temp_of = |col: usize| 280.0 + 40.0 * col as f64 / (w - 1) as f64;
    let day_of = |row: usize| 365.0 * row as f64 / (h - 1) as f64;
    for row in 0..h {
        let days = day_of(row);
        for col in 0..w {
            let temp = Temperature::new(temp_of(col));
            let rate = calendar_rate(k_ref, activation, temp, t_ref).map_err(lab_err)?;
            let q_cal = calendar_capacity_loss(rate, 1.0, q_max, Time::new(days * seconds_per_day))
                .map_err(lab_err)?;
            let q_cyc =
                cycle_capacity_loss(kappa, ElectricCharge::new(days * q_cycle)).map_err(lab_err)?;
            let q_loss = ElectricCharge::new((q_cal.value() + q_cyc.value()).min(q_max.value()));
            let r =
                degraded_resistance(r0, beta, resistance_scale, q_loss, q_max).map_err(lab_err)?;
            field[row * w + col] = (r.value() - r0.value()) / r0.value();
        }
    }
    let max_dr = field.iter().copied().fold(1e-12, f64::max);
    let image = LabImage::false_color(
        "aging_resistance",
        format!(
            "内部抵抗の増加率 ΔR/R0（無次元 0〜{max_dr:.3}）、横軸 温度 280〜320 K、縦軸 保管 0〜365 日（1 日 1 サイクル相当）"
        ),
        w,
        h,
        &field,
        (0.0, max_dr),
    )?;

    // Arrhenius ratio between 298.15 K and 318.15 K (card numerical example).
    let factor = arrhenius_factor(activation, Temperature::new(318.15), t_ref).map_err(lab_err)?;
    let factor_expected = ((50_000.0 / GAS_LOCAL) * (1.0 / 298.15 - 1.0 / 318.15)).exp();

    // Square-root scaling: loss at 4 Q is twice the loss at Q.
    let l1 = cycle_capacity_loss(kappa, ElectricCharge::new(7_200_000.0)).map_err(lab_err)?;
    let l4 = cycle_capacity_loss(kappa, ElectricCharge::new(28_800_000.0)).map_err(lab_err)?;

    // Monotonicity invariant: capacity loss grows with throughput and resistance grows with loss.
    let mut prev_loss = 0.0_f64;
    let mut monotone = true;
    for k in 1..=10 {
        let q = ElectricCharge::new(k as f64 * 1.0e5);
        let loss = cycle_capacity_loss(kappa, q).map_err(lab_err)?.value();
        if loss + 1.0e-12 < prev_loss {
            monotone = false;
        }
        prev_loss = loss;
    }
    let r_a = degraded_resistance(
        r0,
        beta,
        resistance_scale,
        ElectricCharge::new(100.0),
        q_max,
    )
    .map_err(lab_err)?;
    let r_b = degraded_resistance(
        r0,
        beta,
        resistance_scale,
        ElectricCharge::new(200.0),
        q_max,
    )
    .map_err(lab_err)?;
    if r_b.value() + 1.0e-15 < r_a.value() {
        monotone = false;
    }

    // Pixel read-back at (row for 200 days, col for 310 K).
    let row = (200.0 / 365.0 * (h - 1) as f64).round() as usize;
    let col = ((310.0 - 280.0) / 40.0 * (w - 1) as f64).round() as usize;
    let decoded = decode_false_color(image.pixels[row * w + col]) * max_dr;
    let temp_at = temp_of(col);
    let day_at = day_of(row);
    let rate_exp =
        k_ref.value() * (-(activation.value() / GAS_LOCAL) * (1.0 / temp_at - 1.0 / 298.15)).exp();
    let loss_exp = (rate_exp * day_at * seconds_per_day
        + kappa * (day_at * q_cycle).sqrt() / q_max.value())
    .min(1.0);
    let expected = beta * resistance_scale * loss_exp;

    Ok(LabOutput {
        series: vec![Series::new(
            "capacity_retention",
            "cycle number",
            "capacity retention (1)",
            points,
        )],
        images: vec![image],
        checks: vec![
            Check::relative(
                "Arrhenius rate ratio 318.15 K / 298.15 K (1)",
                AGING_TERMS,
                (
                    Evidence::Analytic,
                    "exp[(Ea/R)(1/T_ref - 1/T)] with Ea = 50 kJ mol^-1",
                ),
                factor,
                factor_expected,
                1e-9,
            ),
            Check::relative(
                "cycle loss ratio at 4x throughput (1)",
                AGING_TERMS,
                (
                    Evidence::Analytic,
                    "Q_loss = kappa sqrt(Q_thr) gives a ratio of sqrt(4) = 2",
                ),
                l4.value() / l1.value(),
                2.0,
                1e-12,
            ),
            Check::absolute(
                "monotonic non-decreasing loss and resistance (0/1)",
                AGING_TERMS,
                (
                    Evidence::Invariant,
                    "loss grows with throughput and resistance grows with loss",
                ),
                f64::from(u8::from(monotone)),
                1.0,
                0.0,
            ),
            Check::relative(
                "ΔR/R0 read back from false-colour pixel (1)",
                AGING_TERMS,
                (
                    Evidence::Analytic,
                    "decoded pixel at 310 K, 200 days vs independent Arrhenius + sqrt loss",
                ),
                decoded,
                expected,
                2e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 4: thermal runaway (PH-24-007)
// ---------------------------------------------------------------------------

fn thermal_runaway(p: &ParamSet) -> Result<LabOutput, LabError> {
    let heat_scale = p.si_value("chem.thermal.reaction_heat.scale")?;
    let onset_shift = p.si_value("chem.thermal.onset.shift")?;
    let cell = LumpedCell {
        mass: Mass::new(0.050),
        specific_heat: SpecificHeat::new(1000.0),
        area: Area::new(0.012),
        heat_transfer: HeatTransfer::new(10.0), // h A = 0.12 W K^-1
        ambient: Temperature::new(298.15),
    };
    let reaction = SideReaction {
        reactant_mass: Mass::new(0.005),
        frequency: Frequency::new(1.0e13),
        activation_energy: MolarEnergy::new(100_000.0),
        reaction_heat: SpecificEnergy::new(5.0e5 * heat_scale),
    };
    let q_ec = electrochemical_heat(
        ElectricCurrent::new(2.0),
        Voltage::new(3.7),
        Voltage::new(3.55),
        -0.0004,
        Temperature::new(350.0),
    )
    .map_err(lab_err)?;

    // Series: T(t) over 600 s from 350 K.
    let initial = ThermalState {
        temperature: Temperature::new(350.0),
        remaining: 1.0,
    };
    let path = integrate_lumped(
        &cell,
        &reaction,
        onset_shift,
        initial,
        q_ec,
        Time::new(600.0),
        6_000,
    )
    .map_err(lab_err)?;
    let points: Vec<(f64, f64)> = path
        .iter()
        .step_by(30)
        .map(|(t, s)| (t.value(), s.temperature.value().min(600.0)))
        .collect();

    // Diagnostic map: Semenov margin, encoded as 0.5 + 0.5 tanh(margin / 0.5),
    // over (h 2..20 W m^-2 K^-1, ambient 300..360 K).
    let (w, h) = (128usize, 128usize);
    let mut field = vec![0.0; w * h];
    let h_of = |col: usize| 2.0 + 18.0 * col as f64 / (w - 1) as f64;
    let ta_of = |row: usize| 300.0 + 60.0 * row as f64 / (h - 1) as f64;
    for row in 0..h {
        let ta = ta_of(row);
        for col in 0..w {
            let mut c = cell;
            c.heat_transfer = HeatTransfer::new(h_of(col));
            let margin = semenov_margin(&c, &reaction, Temperature::new(ta), onset_shift)
                .map_err(lab_err)?;
            field[row * w + col] = 0.5 + 0.5 * (margin / 0.5).tanh();
        }
    }
    let image = LabImage::false_color(
        "semenov_margin",
        "Semenov 余裕 dQ_rx/dT - hA の符号付き写像 0.5+0.5 tanh(margin/0.5)（無次元、0 が負、0.5 が 0 以上）、横軸 熱伝達 h 2〜20 W m^-2 K^-1、縦軸 周囲温度 300〜360 K",
        w,
        h,
        &field,
        (0.0, 1.0),
    )?;

    // 1) Relaxation analytic: no side reaction (m_r0 = 0), no electrochemical heat.
    let relaxed_reaction = SideReaction {
        reactant_mass: Mass::new(0.0),
        ..reaction
    };
    let relaxation_initial = ThermalState {
        temperature: Temperature::new(360.0),
        remaining: 0.0,
    };
    let relax = integrate_lumped(
        &cell,
        &relaxed_reaction,
        onset_shift,
        relaxation_initial,
        Power::new(0.0),
        Time::new(500.0),
        1_000,
    )
    .map_err(lab_err)?;
    let tau = cell.mass.value() * cell.specific_heat.value()
        / (cell.heat_transfer.value() * cell.area.value());
    let analytical_relax =
        (360.0 - cell.ambient.value()) * (-500.0 / tau).exp() + cell.ambient.value();
    let numeric_relax = relax.last().map(|p| p.1.temperature.value()).unwrap_or(0.0);

    // 2) Energy balance invariant over the default integration.
    let mut heat_in = 0.0_f64;
    let mut heat_out = 0.0_f64;
    let mcp = cell.mass.value() * cell.specific_heat.value();
    for pair in path.windows(2) {
        let (t0, s0) = pair[0];
        let (t1, s1) = pair[1];
        let dt = t1.value() - t0.value();
        let q_rx0 = side_reaction_power(&reaction, s0.remaining, s0.temperature, onset_shift)
            .map_err(lab_err)?
            .value();
        let q_rx1 = side_reaction_power(&reaction, s1.remaining, s1.temperature, onset_shift)
            .map_err(lab_err)?
            .value();
        heat_in += 0.5 * (q_ec.value() + q_rx0 + q_ec.value() + q_rx1) * dt;
        let cool0 = cooling_power(&cell, s0.temperature)
            .map_err(lab_err)?
            .value();
        let cool1 = cooling_power(&cell, s1.temperature)
            .map_err(lab_err)?
            .value();
        heat_out += 0.5 * (cool0 + cool1) * dt;
    }
    let t_end = path.last().map(|p| p.1.temperature.value()).unwrap_or(0.0);
    let stored = mcp * (t_end - path[0].1.temperature.value());
    let balance_error = (heat_in - heat_out - stored).abs() / heat_in.abs().max(1.0);

    // 3) Adiabatic rise vs independent E/(m cp).
    let dt_ad = adiabatic_temperature_rise(&cell, &reaction).map_err(lab_err)?;
    let dt_ad_expected = reaction.reactant_mass.value() * reaction.reaction_heat.value() / mcp;

    // 4) Semenov margin formula check at T = 380 K.
    let margin =
        semenov_margin(&cell, &reaction, Temperature::new(380.0), onset_shift).map_err(lab_err)?;
    let t_eff = 380.0 - onset_shift;
    let k380 = reaction.frequency.value()
        * (-reaction.activation_energy.value() / (GAS_LOCAL * t_eff)).exp();
    let q380 = reaction.reactant_mass.value() * k380 * reaction.reaction_heat.value();
    let margin_expected = q380 * reaction.activation_energy.value() / (GAS_LOCAL * t_eff * t_eff)
        - cell.heat_transfer.value() * cell.area.value();

    // Pixel read-back at (ambient 330 K, h 8 W m^-2 K^-1).
    let row = (30.0 / 60.0 * (h - 1) as f64).round() as usize;
    let col = ((8.0 - 2.0) / 18.0 * (w - 1) as f64).round() as usize;
    let decoded = decode_false_color(image.pixels[row * w + col]);
    // Invert 0.5 + 0.5 tanh(m/0.5).
    let ratio = ((decoded - 0.5) / 0.5).clamp(-0.999_999, 0.999_999);
    let decoded_margin = 0.5 * ratio.atanh();
    let ta_at = ta_of(row);
    let h_at = h_of(col);
    let t_eff_at = ta_at - onset_shift;
    let k_at = reaction.frequency.value()
        * (-reaction.activation_energy.value() / (GAS_LOCAL * t_eff_at)).exp();
    let margin_at = reaction.reactant_mass.value()
        * k_at
        * reaction.reaction_heat.value()
        * reaction.activation_energy.value()
        / (GAS_LOCAL * t_eff_at * t_eff_at)
        - h_at * cell.area.value();

    Ok(LabOutput {
        series: vec![Series::new(
            "cell_temperature",
            "time (s)",
            "temperature (K)",
            points,
        )],
        images: vec![image],
        checks: vec![
            Check::relative(
                "exponential cooling to ambient (K)",
                THERMAL_TERMS,
                (
                    Evidence::Analytic,
                    "T(t) = T_a + (T_0 - T_a) exp(-h A t / (m c_p))",
                ),
                numeric_relax,
                analytical_relax,
                1e-6,
            ),
            Check::absolute(
                "energy balance residual ∫Q dt - m c_p ΔT - ∫cooling dt (relative)",
                THERMAL_TERMS,
                (
                    Evidence::Invariant,
                    "first law: heat in = stored energy + heat removed by cooling",
                ),
                balance_error,
                0.0,
                1e-4,
            ),
            Check::relative(
                "adiabatic temperature rise (K)",
                THERMAL_TERMS,
                (Evidence::Analytic, "DeltaT_ad = m_r0 DeltaH_r / (m c_p)"),
                dt_ad.value(),
                dt_ad_expected,
                1e-12,
            ),
            Check::relative(
                "Semenov margin at 380 K (W K^-1)",
                THERMAL_TERMS,
                (
                    Evidence::Analytic,
                    "dQ_rx/dT - h A with Q_rx = m_r0 A_r DeltaH_r exp(-E_r/(R T_eff))",
                ),
                margin,
                margin_expected,
                1e-9,
            ),
            Check::absolute(
                "Semenov margin read back from false-colour pixel (W K^-1)",
                THERMAL_TERMS,
                (
                    Evidence::Analytic,
                    "inverted tanh pixel at 330 K, 8 W m^-2 K^-1 vs independent margin",
                ),
                decoded_margin,
                margin_at,
                5e-2,
            ),
        ],
        ..LabOutput::default()
    })
}
