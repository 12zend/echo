//! Labs of T-0440: flames with and without premixing, ignition delay, batteries, fuel cells and
//! electrolysis, on the models `combustion` and `electrochemistry`.

use core::f64::consts::PI;

use echo_core::units::Quantity as Q;
use echo_lab::color::xyz_of;
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, fail, integrate, invariant, log_slope, luminance,
    measured,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::combustion::diffusion::{buoyant, hankel, mixture, radiation, soot};
use crate::combustion::premixed::{flame1d, gequation, ignition, reaction};
use crate::electrochemistry::cell::{CellParameters, CellState, ElectrodeKinetics};
use crate::electrochemistry::constants::FARADAY;
use crate::electrochemistry::kinetics::{ButlerVolmer, concentration_overpotential};
use crate::electrochemistry::{
    double_layer, electrolysis, faraday, fuel_cell, nernst, self_discharge,
};

/// Burning speed of methane in air (m/s), richest near stoichiometry (unverified, 0.37-0.40).
const SPEED: f64 = 0.38;

fn premixed(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-12-002"];
    const P: &[&str] = &["PH-12-003"];
    const L: &[&str] = &["PH-12-005"];
    const S: &[&str] = &["PH-12-007"];
    let flow = p.si_value("chem.existing_s12_b.flow_speed")?;
    // Flame in one dimension: hot burned gas on one side, reaction with a Zeldovich number 10.
    let wave = |sharp: f64, cells: usize| -> Result<flame1d::FlameProfile, LabError> {
        let r = reaction::OneStepReaction::with_unit_zfk_speed(sharp).map_err(fail)?;
        let grid = flame1d::FlameGrid {
            half_width: 15.0,
            cells,
        };
        flame1d::solve(&r, &grid, &flame1d::initial_profile(&grid)).map_err(fail)
    };
    let fine = wave(10.0, 1200)?;
    let coarse = wave(10.0, 600)?;
    let sharp = wave(20.0, 1200)?;
    let r = reaction::OneStepReaction::with_unit_zfk_speed(10.0).map_err(fail)?;
    let half =
        |flow: f64| gequation::v_flame_half_angle(Q::new(SPEED), Q::new(flow)).unwrap_or(f64::NAN);
    // Flame opening downstream from a hot wire in a flow of 1 m/s: moved for 2 ms by the level
    // set, it has to stay where it is.
    let held = {
        let (speed, flow) = (Q::new(SPEED), (Q::new(1.0), Q::new(0.0)));
        let g0 = gequation::v_flame_g(1.0, speed, Q::new(1.0))
            .ok_or_else(|| LabError("blown off".into()))?;
        let mut g =
            gequation::LevelSet2d::from_fn(160, 81, Q::new(1e-4), (Q::new(0.0), Q::new(-4e-3)), g0)
                .map_err(fail)?;
        let dt = g.stable_time_step(speed, flow);
        for _ in 0..(0.002 / dt.value()) as usize {
            g.step(speed, flow, dt);
        }
        match (g.zero_crossing_along_row(60), g.zero_crossing_along_row(70)) {
            (Some(a), Some(b)) => (10.0e-4 / (b.value() - a.value())).atan(),
            _ => f64::NAN,
        }
    };
    // Bunsen flame: thin blue cone seen from the side, light of CH and C2 bands.
    let blue = xyz_of(|nm| {
        let line = |c: f64, w: f64, a: f64| a * (-0.5 * ((nm - c) / w).powi(2)).exp();
        line(431.0, 3.0, 1.0)
            + line(473.0, 6.0, 0.25)
            + line(516.0, 4.0, 0.7)
            + line(563.0, 6.0, 0.2)
    });
    let radius = 0.005;
    let tall = radius / half(flow).tan();
    let (w, h) = (160, 224);
    let view = 0.024;
    let shell = 2.5e-4;
    let glow = |x: f64, z: f64| -> f64 {
        // Length of the line of sight inside a skin of the cone.
        if z < 0.0 || z > tall + shell {
            return 0.0;
        }
        let outer = radius * (1.0 - z / tall).max(0.0) + shell;
        let inner = (outer - 2.0 * shell).max(0.0);
        let chord = |r: f64| {
            if x.abs() < r {
                2.0 * (r * r - x * x).sqrt()
            } else {
                0.0
            }
        };
        chord(outer) - chord(inner)
    };
    let metal = blue.map(|c| 0.06 * c / blue[1]);
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        let (u, z) = ((x - 0.5) * view * w as f64 / h as f64, y * view - 0.004);
        if z < 0.0 {
            return if u.abs() < radius { metal } else { [0.0; 3] };
        }
        blue.map(|c| c / blue[1] * 0.12 * glow(u, z) / shell)
    });
    Ok(LabOutput {
        images: vec![LabImage::from_xyz(
            "bunsen_cone",
            "暗い所で見た、よく混ざったガスの炎の内側の青い円すい（高さ 24 mm の範囲）。流れが速いほど高い",
            w,
            h,
            &xyz,
            1.0,
        )?],
        series: vec![
            Series::new(
                "flame_profile",
                "place (flame thicknesses)",
                "temperature (1)",
                fine.x
                    .iter()
                    .zip(&fine.theta)
                    .step_by(6)
                    .map(|(x, t)| (*x, *t))
                    .collect(),
            ),
            curve(
                "height_of_the_cone",
                "speed of the gas (m/s)",
                "height (m)",
                (0.45, flow, 30),
                |u| radius / half(u).tan(),
            ),
        ],
        checks: vec![
            converged(
                "burning speed on 1200 over 600 cells (1)",
                F,
                "refinement of the grid",
                fine.speed / coarse.speed,
                1.0,
                0.01,
            ),
            converged(
                "burning speed over the thin-zone formula at a sharpness of 20 (1)",
                L,
                "Zeldovich and Frank-Kamenetskii: exact in the limit; 1.25 at a sharpness of 10",
                sharp.speed,
                1.0,
                0.1,
            ),
            converged(
                "heat released in the flame over the heat the flow takes up (1)",
                S,
                "energy balance across the front",
                flame1d::heat_release_integral(&r, &fine) / fine.speed,
                1.0,
                0.01,
            ),
            converged(
                "half angle of a flame in a flow of 1 m/s (rad)",
                P,
                "sin a = burning speed over flow speed, from the level set",
                held,
                SPEED.asin(),
                2e-3,
            ),
            measured(
                "air needed by 1 kg of methane (kg)",
                P,
                "17.2",
                mixture::METHANE.stoichiometric_air_fuel_ratio(),
                17.2,
                0.1,
            ),
        ],
        warnings: vec!["発光の帯の強さは未照合の丸めた値".into()],
        ..LabOutput::default()
    })
}

fn candle(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-12-004"];
    const S: &[&str] = &["PH-12-008"];
    const R: &[&str] = &["PH-12-009"];
    const E: &[&str] = &["PH-12-010"];
    let smoke = p.si_value("chem.existing_s12_b.soot")?;
    // Fuel gas from a disc of 2.5 mm radius that rises by its heat.
    let make = |u0: f64| {
        buoyant::BuoyantJet::new(
            Q::new(0.0025),
            Q::new(u0),
            Q::new(1.0e-4),
            Q::new(1700.0),
            Q::new(300.0),
        )
        .map_err(fail)
    };
    let jet = make(0.4)?;
    let stoich = mixture::METHANE.stoichiometric_mixture_fraction();
    let tall = jet.flame_height(stoich).map_err(fail)?.value();
    let table = hankel::SimilarityTable::new(8.0, 0.05, 2e-3, 0.1).map_err(fail)?;
    let zs = stoich.value();
    // Mixture on planes from the wick to above the tip.
    let (rows, step) = (120_usize, 1.25 * tall / 120.0);
    let field: Vec<(f64, Vec<f64>)> = (0..rows)
        .map(|j| {
            let z = step * (j as f64 + 0.5);
            let r = jet.radius(Q::new(z)).map_err(fail)?.value();
            Ok((r, jet.row(&table, Q::new(z)).map_err(fail)?))
        })
        .collect::<Result<_, LabError>>()?;
    let mix = |r: f64, j: usize| table.interpolate(&field[j].1, r / field[j].0);
    let streams = mixture::Streams {
        fuel_temperature: Q::new(800.0),
        oxidiser_temperature: Q::new(300.0),
        adiabatic_flame_temperature: Q::new(1950.0),
    };
    let heat = |mix: f64| {
        mixture::composition(&mixture::METHANE, &streams, Q::new(mix.clamp(0.0, 1.0)))
            .map_or(300.0, |c| c.temperature.value())
    };
    // Soot lives on the rich side of the sheet, and builds up on the way.
    let grime = |mix: f64, z: f64| {
        let rich = mix / zs;
        let x = (rich - 1.0) / 1.0;
        if x <= 0.0 {
            0.0
        } else {
            smoke * (x * (1.0 - x)).max(0.0) * 4.0 * (z / (0.6 * tall)).min(1.0)
        }
    };
    let bands: Vec<f64> = (0..=36).map(|i| 380.0 + 10.0 * f64::from(i)).collect();
    // Absorption of a unit of soot, and the glow for each temperature in steps of 10 K.
    let unit = bands
        .iter()
        .map(|nm| {
            soot::rayleigh_absorption_coefficient(Q::new(1.0e-6), Q::new(nm * 1e-9))
                .map(|k| k.value() * 1e6)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(fail)?;
    let glow = (0..=200)
        .map(|i| {
            bands
                .iter()
                .map(|nm| {
                    radiation::planck_spectral_radiance(
                        Q::new(nm * 1e-9),
                        Q::new(300.0 + 10.0 * f64::from(i)),
                    )
                    .map(|b| b.value())
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(fail)?;
    let (w, h) = (128_usize, 384_usize);
    let view = 1.25 * tall;
    let mut xyz = Vec::with_capacity(w * h);
    for py in 0..h {
        let j = (((h - 1 - py) as f64 + 0.5) / h as f64 * rows as f64) as usize;
        for px in 0..w {
            let x = ((px as f64 + 0.5) / w as f64 - 0.5) * view / 3.0;
            let deep = 1.6 * field[j].0;
            let mut light = vec![0.0; bands.len()];
            // March through the flame: every slice glows as a thin layer of soot.
            for s in 0..40 {
                let y = deep * ((s as f64 + 0.5) / 20.0 - 1.0);
                let m = mix(f64::hypot(x, y), j);
                let f = grime(m, step * (j as f64 + 0.5));
                if f <= 0.0 {
                    continue;
                }
                let b = &glow[(((heat(m) - 300.0) / 10.0).round() as usize).min(200)];
                for (n, l) in light.iter_mut().enumerate() {
                    let pass = (-unit[n] * f * deep / 20.0).exp();
                    *l = *l * pass + b[n] * (1.0 - pass);
                }
            }
            xyz.push(xyz_of(|nm| {
                let k = ((nm - 380.0) / 10.0).clamp(0.0, 35.999);
                let i = k as usize;
                light[i] + (k - i as f64) * (light[i + 1] - light[i])
            }));
        }
    }
    // Exposure for soot of 2e-6: a layer of 1 cm at 1700 K shows as white.
    let white = xyz_of(|nm| {
        let lam = Q::new(nm * 1e-9);
        let k =
            soot::rayleigh_absorption_coefficient(Q::new(1.0e-6), lam).map_or(0.0, |k| k.value());
        radiation::planck_spectral_radiance(lam, Q::new(1750.0)).map_or(0.0, |b| b.value())
            * (1.0 - (-k * 0.005).exp())
    })[1];
    let picture = LabImage::from_xyz(
        "gas_jet_flame",
        "細いガスの噴流が混ざりながら燃える炎。すすの熱放射だけの明るさと色（暗い背景）",
        w,
        h,
        &xyz,
        white,
    )?;
    let low = luminance(picture.pixels[(h - 4) * w + w / 2]);
    let high = (0..h)
        .map(|j| luminance(picture.pixels[j * w + w / 2]))
        .fold(0.0, f64::max);
    // Fuel carried up through every plane: integral of the mixture times the flow.
    let carried = |j: usize| {
        let z = step * (j as f64 + 0.5);
        let u = jet.velocity(Q::new(z)).map_or(f64::NAN, |u| u.value());
        integrate(0.0, 7.5 * field[j].0, 2000, |r| {
            2.0 * PI * r * u * mix(r, j)
        })
    };
    let emissivity = |nm: f64| {
        soot::rayleigh_absorption_coefficient(Q::new(1e-6), Q::new(nm * 1e-9))
            .map_or(f64::NAN, |k| k.value())
    };
    let rates = soot::SootRates {
        nucleation_number: Q::new(0.0),
        nucleation_volume: Q::new(0.0),
        growth: Q::new(100.0),
        oxidation: Q::new(20.0),
        coagulation: Q::new(1.0e-15),
    };
    let grown = soot::integrate(
        &rates,
        soot::SootState {
            volume_fraction: Q::new(1e-8),
            number_density: Q::new(1e18),
        },
        Q::new(0.03),
        2000,
    )
    .map_err(fail)?;
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "height_over_gas_speed",
                "speed of the vapour (m/s)",
                "height of the flame (m)",
                (0.1, 1.0, 20),
                |u| {
                    make(u)
                        .and_then(|j| j.flame_height(stoich).map_err(fail))
                        .map_or(f64::NAN, |z| z.value())
                },
            ),
            curve(
                "soot_across_the_flame",
                "distance from the axis (m)",
                "soot half-way up (volume share)",
                (0.0, 0.006, 60),
                |r| grime(mix(r, rows / 2), 0.62 * tall),
            ),
        ],
        checks: vec![
            converged(
                "fuel carried through a high plane over a low one (1)",
                D,
                "burnt or not, the mixture carries the elements of the fuel; the table cuts off the outer rim",
                carried(90) / carried(40),
                1.0,
                0.05,
            ),
            measured(
                "mixture at the flame sheet, methane in air (1)",
                D,
                "0.055",
                zs,
                0.055,
                5e-4,
            ),
            converged(
                "soot after 30 ms of growth at 100 and burning at 20 per second (1e-8)",
                S,
                "exponential growth",
                grown.volume_fraction.value() * 1e8,
                (80.0 * 0.03_f64).exp(),
                0.01,
            ),
            converged(
                "power of the wavelength in the absorption of soot (1)",
                R,
                "about -1: small particles",
                log_slope(&[(450.0, emissivity(450.0)), (650.0, emissivity(650.0))]),
                -1.2,
                0.35,
            ),
            invariant(
                "the flame is darker at the wick than higher up (1)",
                E,
                "soot has to form first: read back from the picture",
                f64::from(u8::from(low < 0.5 * high)),
                1.0,
                0.0,
            ),
        ],
        warnings: vec![
            "すすの分布は混合の割合で決まる簡単な形。軸方向の拡散を無視するので、ろうそくのような短い炎には使えない".into(),
        ],
        ..LabOutput::default()
    })
}

fn delay(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-12-030"];
    let temp = p.si_value("chem.existing_s12_b.gas_temperature")?;
    let gas = ignition::ConstantVolumeHeating::new(Q::new(1.0e9), Q::new(2.0e4), Q::new(2000.0))
        .map_err(fail)?;
    let march = |t: f64| {
        gas.delay_by_time_march(Q::new(t), Q::new(1000.0), 1e-3)
            .map_or(f64::NAN, |d| d.value())
    };
    let sum = gas
        .delay_by_quadrature(Q::new(1200.0), Q::new(1000.0), 20_000)
        .map_or(f64::NAN, |d| d.value());
    Ok(LabOutput {
        series: vec![curve(
            "delay",
            "temperature (K)",
            "log10 of the time until it lights (s)",
            (0.85 * temp, temp, 20),
            |t| march(t).log10(),
        )],
        checks: vec![
            converged(
                "delay at 1200 K, step by step over the integral (1)",
                T,
                "time is the integral of dT over the rate of heating",
                march(1200.0) / sum,
                1.0,
                2e-3,
            ),
            converged(
                "delay over the formula of Semenov (1)",
                T,
                "R T^2 / (E dT rate): exact for a very sharp reaction",
                sum / gas.semenov_delay(Q::new(1200.0)).value(),
                1.1,
                0.15,
            ),
            converged(
                "slope of the logarithm of the delay over 1/T (K)",
                T,
                "the activation temperature 20000 K less 2 T",
                (march(1100.0) / march(1200.0)).ln() / (1.0 / 1100.0 - 1.0 / 1200.0),
                2.0e4 - 2.0 * 1150.0,
                500.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Voltage against the charge used, electrical work (J) and heat (J).
type Drained = (Vec<(f64, f64)>, f64, f64);

fn battery(p: &ParamSet) -> Result<LabOutput, LabError> {
    const C: &[&str] = &["PH-24-001"];
    const O: &[&str] = &["PH-24-002"];
    const D: &[&str] = &["PH-24-003"];
    const S: &[&str] = &["PH-24-011"];
    let load = p.si_value("chem.existing_s12_b.discharge")?;
    let store = p.si_value("chem.existing_s12_b.store_temperature")?;
    // Cell of 3 Ah: resting voltage against the charge (typical lithium-ion shape).
    let rest = |s: f64| {
        3.0 + 0.62 * s + 0.55 * (1.0 - (-18.0 * s).exp()) - 0.25 * s * (1.0 - s)
            + 0.03 * (12.0 * (s - 0.95)).exp().min(3.0)
    };
    let electrode = || ButlerVolmer::new(Q::new(5.0), 0.5, 0.5, 1, Q::new(298.15)).map_err(fail);
    let kinetics = ElectrodeKinetics {
        negative: electrode()?,
        positive: electrode()?,
        area: Q::new(0.1),
    };
    let full = 3.0 * 3600.0;
    let cell = CellParameters::new(
        Q::new(full),
        Q::new(0.03),
        Q::new(0.015),
        Q::new(2000.0),
        Q::new(45.0),
    )
    .map_err(fail)?;
    let drain = |rate: f64| -> Result<Drained, LabError> {
        let i = 3.0 * rate;
        let mut s = CellState {
            charge: Q::new(full),
            polarization_voltage: Q::new(0.0),
            temperature: Q::new(298.15),
        };
        let dt = 4.0 / rate;
        let (mut out, mut work, mut heat) = (Vec::new(), 0.0, 0.0);
        while s.charge.value() > 0.02 * full {
            let ocv = rest(cell.soc(&s).value());
            let v = cell
                .terminal_voltage(&s, Q::new(i), Q::new(ocv), Some(&kinetics))
                .map_err(fail)?
                .value();
            if v < 2.8 {
                break;
            }
            out.push((1.0 - cell.soc(&s).value(), v));
            work += v * i * dt;
            heat += cell
                .step(
                    &mut s,
                    Q::new(i),
                    Q::new(dt),
                    &|x| Q::new(rest(x.value())),
                    Some(&kinetics),
                )
                .map_err(fail)?
                .value()
                * dt;
        }
        Ok((out, work, heat))
    };
    let here = drain(load)?;
    let one = drain(1.0)?;
    let slow = drain(0.1)?;
    // Energy that the resting voltage could give over the charge drawn at one hour rate.
    let used = one.0.last().map_or(f64::NAN, |v| v.0);
    let ideal = full * integrate(1.0 - used, 1.0, 20_000, rest);
    let bv = electrode()?;
    let over = |i: f64| bv.overpotential(Q::new(i)).map_or(f64::NAN, |v| v.value());
    let starve = |x: f64| {
        concentration_overpotential(1, Q::new(298.15), Q::new(x), Q::new(1.0))
            .map_or(f64::NAN, |v| v.value().abs())
    };
    let fade = self_discharge::SelfDischarge::new(
        Q::new(50.0 * 30.0 * 86_400.0),
        Q::new(298.15),
        Q::new(5.0e4),
    )
    .map_err(fail)?;
    let year = 365.0 * 86_400.0;
    let left = |t: f64, time: f64| {
        fade.charge_after(Q::new(1.0), Q::new(t), Q::new(time))
            .value()
    };
    Ok(LabOutput {
        series: vec![
            Series::new(
                "discharge",
                "charge used (1)",
                "voltage (V)",
                here.0
                    .iter()
                    .step_by(here.0.len() / 100 + 1)
                    .copied()
                    .collect(),
            ),
            curve(
                "shelf_life",
                "time (years)",
                "charge left (1)",
                (0.0, 5.0, 20),
                |y| left(store, y * year),
            ),
            curve(
                "overpotential",
                "log10 of the current density (A/m^2)",
                "overpotential (V)",
                (-1.0, 3.0, 40),
                |i| over(10.0_f64.powf(i)),
            ),
        ],
        checks: vec![
            converged(
                "electrical work plus heat over the energy of the resting voltage (1)",
                C,
                "energy balance of a one-hour discharge",
                (one.1 + one.2) / ideal,
                1.0,
                0.01,
            ),
            invariant(
                "a slow discharge gives more work than a fast one (1)",
                C,
                "losses grow with the current",
                f64::from(u8::from(slow.1 > one.1)),
                1.0,
                0.0,
            ),
            converged(
                "overpotential for ten times the current, more by (V)",
                O,
                "Tafel: 2.303 RT / (0.5 F) = 0.1183",
                over(5.0e4) - over(5.0e3),
                0.118_3,
                5e-4,
            ),
            analytic(
                "voltage lost to starving at 90 % of the limiting current (V)",
                D,
                "RT / F ln 10 = 0.0592",
                starve(0.9),
                0.059_16,
                1e-3,
            ),
            measured(
                "charge lost in a month at 25 C (%)",
                S,
                "about 2 % for lithium-ion cells",
                100.0 * (1.0 - left(298.15, year / 12.0)),
                2.0,
                0.3,
            ),
            converged(
                "loss at 35 C over that at 25 C (1)",
                S,
                "Arrhenius with 50 kJ/mol: 1.92",
                left(308.15, year).ln() / left(298.15, year).ln(),
                (5.0e4 / 8.314_462_618 * (1.0 / 298.15 - 1.0 / 308.15_f64)).exp(),
                1e-6,
            ),
        ],
        warnings: vec!["電圧の曲線と内部抵抗は代表的な形で、特定の製品の値ではない".into()],
        ..LabOutput::default()
    })
}

fn hydrogen(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-24-008"];
    const W: &[&str] = &["PH-24-009"];
    const D: &[&str] = &["PH-24-010"];
    let current = p.si_value("chem.existing_s12_b.cell_current")?;
    let salt = p.si_value("chem.existing_s12_b.salt")?;
    let hot = Q::new(353.15);
    let bv =
        |i0: f64, a: f64, n: u32| ButlerVolmer::new(Q::new(i0), a, 1.0 - a, n, hot).map_err(fail);
    let rest =
        nernst::h2_o2_reversible_voltage(Q::new(-2.2826e5), hot, Q::new(1.5e5), Q::new(0.31e5))
            .map_err(fail)?;
    let stack = fuel_cell::FuelCell::new(
        rest,
        bv(1.0e3, 0.5, 2)?,
        bv(1.0e-1, 0.5, 2)?,
        Q::new(1.0e-5),
        Q::new(2.0e4),
    )
    .map_err(fail)?;
    let volts = |i: f64| stack.voltage(Q::new(i)).map_or(f64::NAN, |v| v.value());
    let split = electrolysis::Electrolyzer::new(
        Q::new(1.18),
        Q::new(1.48),
        bv(1.0e-3, 0.5, 2)?,
        bv(1.0e3, 0.5, 2)?,
        Q::new(1.5e-5),
    )
    .map_err(fail)?;
    let need = |i: f64| split.voltage(Q::new(i)).map_or(f64::NAN, |v| v.value());
    // Gas made by 1 A in an hour.
    let gas = {
        let n = faraday::moles_from_charge(Q::new(3600.0), 2, Q::new(1.0)).map_err(fail)?;
        faraday::ideal_gas_volume(n, Q::new(273.15), Q::new(101_325.0))
            .map_err(fail)?
            .value()
    };
    let water = nernst::reversible_voltage_from_gibbs(Q::new(-2.3713e5), 2)
        .map_err(fail)?
        .value()
        .abs();
    let screen = |c: f64| {
        double_layer::debye_length(78.4, Q::new(298.15), Q::new(c)).map_or(f64::NAN, |l| l.value())
    };
    // Potential near a charged wall by integrating the equation of Poisson and Boltzmann inwards.
    let near = {
        let kt = 0.025_693;
        let n = 4000;
        let far = 12.0;
        // Known at the wall: slope from the surface charge; march outwards from 50 mV.
        let start = 0.05 / kt;
        let s = echo_lab::quick::solve([start], far / f64::from(n), n as usize, |_, y| {
            [-2.0 * (0.5 * y[0]).sinh()]
        });
        let half = s
            .iter()
            .position(|v| v.1[0] < start / core::f64::consts::E)
            .unwrap_or(0);
        s[half].0
    };
    let gouy = {
        let g = (0.25 * 0.05 / 0.025_693_f64).tanh();
        // tanh(phi / 4) falls as exp(-x).
        let target = (0.25 * 0.05 / 0.025_693 / core::f64::consts::E).tanh();
        (g / target).ln()
    };
    let store = |c: f64| {
        let stern = double_layer::helmholtz_capacitance(10.0, Q::new(5.0e-10)).map_err(fail)?;
        let cloud =
            double_layer::gouy_chapman_capacitance(78.4, Q::new(298.15), Q::new(c), Q::new(0.05))
                .map_err(fail)?;
        Ok::<f64, LabError>(double_layer::series_capacitance(stern, cloud).value())
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "fuel_cell",
                "current density (A/m^2)",
                "voltage (V)",
                (10.0, current, 60),
                volts,
            ),
            curve(
                "electrolysis",
                "current density (A/m^2)",
                "voltage (V)",
                (10.0, current, 60),
                need,
            ),
            curve(
                "double_layer",
                "log10 of the concentration (mol/m^3)",
                "capacitance (F/m^2)",
                (-1.0, salt.log10(), 30),
                |c| store(10.0_f64.powf(c)).unwrap_or(f64::NAN),
            ),
        ],
        checks: vec![
            measured(
                "voltage of a fuel cell at 1 A/cm^2 (V)",
                F,
                "0.6-0.7 for polymer cells on air",
                volts(1.0e4),
                0.65,
                0.08,
            ),
            analytic(
                "voltage that splits water at 25 C without loss (V)",
                W,
                "1.229 from the Gibbs energy 237.13 kJ/mol",
                water,
                2.3713e5 / (2.0 * FARADAY.value()),
                1e-9,
            ),
            measured(
                "hydrogen from 1 A in an hour (L at 0 C)",
                W,
                "0.418 L (Faraday's law)",
                gas * 1e3,
                0.418,
                1e-3,
            ),
            invariant(
                "splitting water takes more voltage than the fuel cell returns (1)",
                W,
                "both lose heat: the round trip stays below one",
                f64::from(u8::from(
                    volts(1.0e4) < 0.5 * need(1.0e4) && need(1.0e4) > 1.48,
                )),
                1.0,
                0.0,
            ),
            measured(
                "reach of a charge in 0.1 mol/L salt water (nm)",
                D,
                "0.96 (0.304 / sqrt(c))",
                screen(100.0) * 1e9,
                0.961,
                0.004,
            ),
            converged(
                "distance over which the potential falls to 1/e, in that reach (1)",
                D,
                "Gouy and Chapman: tanh(phi / 4) falls exponentially",
                near,
                gouy,
                5e-3,
            ),
            measured(
                "capacitance of a metal wall in 0.1 mol/L (uF/cm^2)",
                D,
                "10-20",
                100.0 * store(100.0)?,
                15.0,
                4.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "chem.premixed_flame",
            title: "火炎伝播、予混合燃焼、層流火炎、火炎面",
            terms: &["PH-12-002", "PH-12-003", "PH-12-005", "PH-12-007"],
            params: &["chem.existing_s12_b.flow_speed"],
            run: premixed,
        },
        Lab {
            id: "chem.sooty_flame",
            title: "拡散燃焼、すす生成、煤煙放射、火炎発光",
            terms: &["PH-12-004", "PH-12-008", "PH-12-009", "PH-12-010"],
            params: &["chem.existing_s12_b.soot"],
            run: candle,
        },
        Lab {
            id: "chem.ignition_delay",
            title: "着火遅れ",
            terms: &["PH-12-030"],
            params: &["chem.existing_s12_b.gas_temperature"],
            run: delay,
        },
        Lab {
            id: "chem.battery",
            title: "電池の充放電、過電圧、濃度分極、自己放電",
            terms: &["PH-24-001", "PH-24-002", "PH-24-003", "PH-24-011"],
            params: &[
                "chem.existing_s12_b.discharge",
                "chem.existing_s12_b.store_temperature",
            ],
            run: battery,
        },
        Lab {
            id: "chem.hydrogen",
            title: "燃料電池、水の電気分解、電気二重層",
            terms: &["PH-24-008", "PH-24-009", "PH-24-010"],
            params: &[
                "chem.existing_s12_b.cell_current",
                "chem.existing_s12_b.salt",
            ],
            run: hydrogen,
        },
    ]
}
