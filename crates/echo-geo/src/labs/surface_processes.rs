//! Labs of T-0375: rotting rock and soil, shaken and flowing ground water, caves, buried rock,
//! singing sand, fossils and aftershocks.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::quick::{
    converged, curve, integrate, invariant, log_slope, luminance, map, measured, path_curve, root,
    solve, sunlit,
};
use echo_lab::{Audio, Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

const G: f64 = 9.806_65;
const GAS: f64 = 8.314_462_618;
const YEAR: f64 = 3.155_76e7;

fn soil(p: &ParamSet) -> Result<LabOutput, LabError> {
    const W: &[&str] = &["PH-13-012"];
    const S: &[&str] = &["PH-13-037"];
    let barrier = p.si_value("geo.surface_processes.activation_energy")?;
    let erosion = p.si_value("geo.surface_processes.erosion")?;
    // Rock turns into soil at 77 m per million years when bare, e times slower below 0.43 m.
    let (bare, cover) = (77.0e-6 / YEAR, 0.43_f64);
    let depth = (cover * (bare / erosion).ln()).max(0.0);
    let grown = solve([0.0], 100.0 * YEAR, 40_000, move |_, y| {
        [bare * (-y[0] / cover).exp() - 1.0e-12]
    });
    // Organic matter: fallen leaves mixed down by worms (0.5 cm^2 a year), gone in 60 years.
    let (mix, decay) = (0.5e-4 / YEAR, 1.0 / (60.0 * YEAR));
    let reach = (mix / decay).sqrt();
    let profile = {
        let (n, h) = (200, 0.002);
        let mut c = vec![0.0_f64; n];
        c[0] = 1.0;
        // Steady state by sweeps to and fro.
        for _ in 0..4000 {
            for i in 1..n - 1 {
                c[i] = (c[i - 1] + c[i + 1]) / (2.0 + h * h / (reach * reach));
            }
            for i in (1..n - 1).rev() {
                c[i] = (c[i - 1] + c[i + 1]) / (2.0 + h * h / (reach * reach));
            }
        }
        c
    };
    let ratio = |e: f64, cold: f64, warm: f64| {
        // Speed over temperature, integrated as d ln k / dT = E / (R T^2).
        integrate(cold, warm, 2000, |t| e / (GAS * t * t)).exp()
    };
    // Cut through the ground, 2 m deep: humus darkens, iron oxide browns, rock stays grey.
    let layers = 40;
    let picture = sunlit(
        "soil_profile",
        "地面を縦に切った面（深さ 2 m）。黒い表土、鉄で茶色い下層、灰色の岩",
        (96, 192),
        layers + 1,
        |_, y| {
            let z = 2.0 * (1.0 - y);
            if z > depth {
                layers
            } else {
                ((z.max(0.0) / 2.0) * layers as f64) as usize
            }
        },
        |m, nm| {
            if m == layers {
                return 0.32;
            }
            let z = 2.0 * (m as f64 + 0.5) / layers as f64;
            let humus = 0.08 * (-z / reach).exp();
            // Iron oxide absorbs below about 550 nm.
            let iron = 0.7 / (1.0 + ((nm - 560.0) / 35.0).exp()) + 0.15;
            // Diffuse reflection of a thick layer from absorption over scattering.
            let k = 4.0 * iron + 60.0 * humus;
            1.0 + k - (k * k + 2.0 * k).sqrt()
        },
    )?;
    let top = luminance(picture.pixels[2 * 96 + 48]);
    let low = luminance(picture.pixels[190 * 96 + 48]);
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "weathering_speed",
                "temperature (C)",
                "speed over that at 10 C (1)",
                (0.0, 35.0, 35),
                |t| ratio(barrier, 283.15, t + 273.15),
            ),
            curve(
                "soil_depth",
                "erosion (mm per 1000 years)",
                "steady depth of the soil (m)",
                (5.0, 75.0, 30),
                |e| cover * (77.0 / e).ln(),
            ),
        ],
        checks: vec![
            converged(
                "weathering at 25 C over 10 C for 60 kJ/mol (1)",
                W,
                "Arrhenius: exp(E/R (1/T1 - 1/T2)) = 3.6",
                ratio(6.0e4, 283.15, 298.15),
                (6.0e4 / GAS * (1.0 / 283.15 - 1.0 / 298.15)).exp(),
                1e-5,
            ),
            measured(
                "water widens cracks on freezing by (%)",
                W,
                "9 % (densities 999.8 and 916.7 kg/m^3 at 0 C, IAPWS)",
                100.0 * (999.84 / 916.7 - 1.0),
                9.07,
                0.05,
            ),
            converged(
                "depth of the soil after four million years (m)",
                S,
                "steady state: production falls to the erosion (Heimsath et al. 1997)",
                grown[40_000].1[0],
                cover * (bare / 1.0e-12).ln(),
                1e-3,
            ),
            converged(
                "organic matter at 10 cm over the surface (1)",
                S,
                "exp(-z sqrt(k / D)) for mixing against decay",
                profile[50],
                (-0.1 / reach).exp(),
                2e-3,
            ),
            invariant(
                "topsoil is darker than what lies below: ratio at most (1)",
                S,
                "read back from the picture",
                (top / low).max(0.6),
                0.6,
                0.0,
            ),
        ],
        warnings: vec!["色の係数は未照合の仮の値".into()],
        ..LabOutput::default()
    })
}

/// Consolidation of a layer drained at the top: share of the excess pressure left.
fn drained(time: f64) -> f64 {
    let n = 100;
    let h = 1.0 / n as f64;
    let mut u = vec![1.0_f64; n + 1];
    u[0] = 0.0;
    let dt = 0.4 * h * h;
    for _ in 0..(time / dt).round() as usize {
        let old = u.clone();
        for i in 1..=n {
            let below = if i == n { old[n - 1] } else { old[i + 1] };
            u[i] += 0.4 * (old[i - 1] - 2.0 * old[i] + below);
        }
    }
    h * (u.iter().sum::<f64>() - 0.5 * (u[0] + u[n]))
}

fn ground_water(p: &ParamSet) -> Result<LabOutput, LabError> {
    const L: &[&str] = &["PH-13-018"];
    const W: &[&str] = &["PH-13-019"];
    let shaking = p.si_value("geo.surface_processes.shaking")?;
    let table = p.si_value("geo.surface_processes.water_table")?;
    let k = p.si_value("geo.surface_processes.conductivity")?;
    let total = |z: f64| 19.0e3 * z;
    let effective = |z: f64, table: f64| total(z) - 9.81e3 * (z - table).max(0.0);
    // Cyclic load over effective stress (Seed and Idriss 1971); loose sand bears 0.11.
    let demand = |z: f64, a: f64, table: f64| {
        0.65 * a * total(z) / effective(z, table) * (1.0 - 0.00765 * z)
    };
    let safety = |z: f64| {
        if z < table {
            5.0
        } else {
            (0.11 / demand(z, shaking, table)).min(5.0)
        }
    };
    // Water table under a strip of land between two rivers, 1 km wide, rain 0.3 m a year.
    let rain = 0.3 / YEAR;
    let level = |k: f64| {
        let (n, h) = (101, 10.0);
        // The square of the depth obeys a linear equation: tridiagonal, by elimination.
        let mut slope = vec![0.0; n];
        let mut value = vec![25.0; n];
        for i in 1..n - 1 {
            let d = 2.0 - slope[i - 1];
            slope[i] = 1.0 / d;
            value[i] = (2.0 * rain / k * h * h + value[i - 1]) / d;
        }
        for i in (1..n - 1).rev() {
            value[i] += slope[i] * value[i + 1];
        }
        value.into_iter().map(f64::sqrt).collect::<Vec<_>>()
    };
    let water = level(k);
    let sand = level(1e-4);
    let out = 1e-4 * (sand[1].powi(2) - 25.0) / 20.0;
    Ok(LabOutput {
        series: vec![
            curve(
                "safety_against_liquefaction",
                "depth (m)",
                "strength over load: below 1 the ground turns to liquid",
                (0.5, 15.0, 58),
                safety,
            ),
            Series::new(
                "water_table",
                "distance from the river (m)",
                "depth of the ground water above the clay (m)",
                water
                    .iter()
                    .enumerate()
                    .map(|(i, h)| (10.0 * i as f64, *h))
                    .collect(),
            ),
        ],
        checks: vec![
            measured(
                "effective stress 5 m down in flooded sand (kPa)",
                L,
                "95.0 - 49.05 = 45.95 (Terzaghi)",
                effective(5.0, 0.0) * 1e-3,
                45.95,
                1e-9,
            ),
            converged(
                "excess pressure left at the time factor 0.2 (1)",
                L,
                "Terzaghi: sum of 8 / (pi m)^2 exp(-m^2 pi^2 T / 4)",
                drained(0.2),
                (0..50)
                    .map(|i| {
                        let m = f64::from(2 * i + 1);
                        8.0 / (PI * m).powi(2) * (-m * m * PI * PI * 0.2 / 4.0).exp()
                    })
                    .sum(),
                2e-3,
            ),
            invariant(
                "loose wet sand holds at 0.05 g and fails at 0.3 g (1)",
                L,
                "strength over load above and below one 3 m down",
                f64::from(u8::from(
                    0.11 > demand(3.0, 0.05, 1.0) && 0.11 < demand(3.0, 0.3, 1.0),
                )),
                1.0,
                0.0,
            ),
            converged(
                "highest ground water between the rivers (m)",
                W,
                "Dupuit: sqrt(h0^2 + N L^2 / (4 K))",
                sand[50],
                (25.0 + rain / 1e-4 * 1e6 / 4.0).sqrt(),
                1e-9,
            ),
            converged(
                "water that reaches one river over the rain on its half (1)",
                W,
                "mass balance; half a cell of rain falls outside the first interval",
                out / (rain * 495.0),
                1.0,
                1e-6,
            ),
        ],
        warnings: vec!["液状化の判定は緩い砂の例。実際の土地の安全の判断には使えない".into()],
        ..LabOutput::default()
    })
}

/// Dissolved limestone (mol/L of calcium) in water in contact with the CO2 pressure (atm), from
/// the balance of charges at 25 C; ideal solution.
fn limestone(co2: f64) -> Result<(f64, f64), LabError> {
    let [henry, k1, k2, sp, w] =
        [-1.47, -6.35, -10.33, -8.48, -14.0].map(|e: f64| 10.0_f64.powf(e));
    let ions = move |h: f64| {
        let hco = henry * k1 * co2 / h;
        let co = hco * k2 / h;
        (sp / co, hco, co)
    };
    let ph = root(4.0, 11.0, |ph| {
        let h = 10.0_f64.powf(-ph);
        let (ca, hco, co) = ions(h);
        2.0 * ca + h - hco - 2.0 * co - w / h
    })?;
    Ok((ions(10.0_f64.powf(-ph)).0, ph))
}

fn rock(p: &ParamSet) -> Result<LabOutput, LabError> {
    const K: &[&str] = &["PH-13-020"];
    const M: &[&str] = &["PH-13-035"];
    const D: &[&str] = &["PH-13-036"];
    let co2 = p.si_value("geo.surface_processes.soil_co2")? / 101_325.0;
    let warming = p.si_value("geo.surface_processes.burial_rate")?;
    let (air, soil) = (limestone(4.0e-4)?, limestone(2.0e-2)?);
    // Athy: pore space against depth; the solid part of a layer never changes.
    let pore = |z: f64| 0.6 * (-z / 2000.0).exp();
    let buried = |top: f64| {
        // A layer laid down 100 m thick keeps its 100 m less pores of solid.
        let solid = integrate(0.0, 100.0, 2000, |z| 1.0 - pore(z));
        root(1.0, 200.0, |d| {
            integrate(top, top + d, 400, |z| 1.0 - pore(z)) - solid
        })
    };
    let thin = buried(3000.0)?;
    let check = (100.0 - 0.6 * 2000.0 * (1.0 - (-0.05_f64).exp()))
        - (thin - 0.6 * 2000.0 * (-1.5_f64).exp() * (1.0 - (-thin / 2000.0).exp()));
    // Three minerals of Al2SiO5: entropy (J/mol/K) and volume (cm^3/mol) from tables, energies
    // set by the point where all three meet, 501 C and 376 MPa (Holdaway 1971).
    let minerals = [(83.76, 44.09), (93.22, 51.53), (96.11, 49.90)];
    let energy = move |i: usize, t: f64, pressure: f64| {
        let (s, v) = minerals[i];
        -s * (t - 774.15) + v * 1e-6 * (pressure - 3.76e8)
    };
    let stable = move |t: f64, pressure: f64| {
        (0..3)
            .min_by(|a, b| energy(*a, t, pressure).total_cmp(&energy(*b, t, pressure)))
            .unwrap_or(0)
    };
    let slope = |a: usize, b: usize| {
        (minerals[b].0 - minerals[a].0) / ((minerals[b].1 - minerals[a].1) * 1e-6) * 1e-5
    };
    Ok(LabOutput {
        images: vec![map(
            "aluminium_silicates",
            "温度（横、200–800 ℃）と圧力（縦、0–1 GPa）で決まる鉱物。0 藍晶石、1 紅柱石、2 珪線石。明るい線は地温勾配に沿う道",
            (192, 192),
            (0.0, 3.0),
            |x, y| {
                let (t, pressure) = (473.15 + 600.0 * x, 1e9 * y);
                let path = 288.0 + warming * pressure / (2800.0 * G);
                if (t - path).abs() < 4.0 {
                    3.0
                } else {
                    stable(t, pressure) as f64
                }
            },
        )?],
        series: vec![
            curve(
                "limestone_dissolved",
                "log10 of the CO2 pressure over this soil's (1)",
                "calcium (mol/m^3)",
                (-2.0, 0.0, 20),
                |e| limestone(co2 * 10.0_f64.powf(e)).map_or(f64::NAN, |c| 1e3 * c.0),
            ),
            curve(
                "pore_space",
                "temperature of the layer (C)",
                "pore space (1)",
                (15.0, 200.0, 40),
                |t| pore((t - 15.0) / warming),
            ),
        ],
        checks: vec![
            measured(
                "calcium in water under open air (mmol/L)",
                K,
                "0.5 with real activities; ideal solutions give a little less",
                1e3 * air.0,
                0.48,
                0.05,
            ),
            measured(
                "acidity of that water (pH)",
                K,
                "8.2-8.3 (textbooks, e.g. Stumm and Morgan)",
                air.1,
                8.25,
                0.08,
            ),
            converged(
                "power of the CO2 pressure in the solubility (1)",
                K,
                "1/3, from the charge balance 2 [Ca] = [HCO3]",
                log_slope(&[(4.0e-4, air.0), (2.0e-2, soil.0)]),
                1.0 / 3.0,
                4e-3,
            ),
            measured(
                "limestone taken away by 0.5 m of runoff a year (mm per 1000 years)",
                K,
                "20-60 in humid karst (White 1984, unverified)",
                soil.0 * 1e3 * 0.5 * 0.100_09 / 2700.0 * 1e6,
                32.0,
                15.0,
            ),
            invariant(
                "solid rock in a layer before and after burial under 3 km (m)",
                D,
                "Athy's law integrated in closed form",
                check,
                0.0,
                1e-6,
            ),
            measured(
                "slope of the line between kyanite and andalusite (bar/K)",
                M,
                "about 12-13 bar/K (Holdaway 1971: 11.8; unverified)",
                slope(0, 1),
                12.3,
                1.0,
            ),
            measured(
                "slope of the line between kyanite and sillimanite (bar/K)",
                M,
                "about 20-22 bar/K (unverified)",
                slope(0, 2),
                21.0,
                1.5,
            ),
            invariant(
                "mineral at 400 C and 0.8 GPa, at 600 C and 0.1 GPa, at 750 C and 0.5 GPa",
                M,
                "kyanite, andalusite, sillimanite: 0, 1, 2 read as 012",
                (stable(673.0, 8e8) * 100 + stable(873.0, 1e8) * 10 + stable(1023.0, 5e8)) as f64,
                12.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn sand(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-13-033"];
    let d = p.si_value("geo.surface_processes.grain")?;
    // Grains of a shallow avalanche hop over each other once per shear time.
    let note = |d: f64| 0.4 * (G / d).sqrt();
    // The moving layer as a loudspeaker: 1 m^2 of dune, 0.1 mm swing, heard at 10 m.
    let rate = 16_000_u32;
    let f = note(d);
    let swing = 1.0e-4;
    let level = 1.2 * swing * (2.0 * PI * f).powi(2) / (2.0 * PI * 10.0);
    let rng = Rng::new(13_033, 0);
    let mut phase = 0.0;
    let sound: Vec<f64> = (0..2 * rate)
        .map(|i| {
            let t = f64::from(i) / f64::from(rate);
            // The pitch wanders by a few per cent as the avalanche speeds up and slows down.
            let k = i / 800;
            let mix = f64::from(i % 800) / 800.0;
            let a = rng.uniform_f64(k, 0, 0) * (1.0 - mix) + rng.uniform_f64(k + 1, 0, 0) * mix;
            phase += 2.0 * PI * f * (1.0 + 0.04 * (a - 0.5)) / f64::from(rate);
            let hull = (PI * t / 2.0).sin().powi(2);
            level * hull * (phase.sin() + 0.4 * (2.0 * phase).sin() + 0.15 * (3.0 * phase).sin())
        })
        .collect();
    let peak = sound.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    // Fundamental counted from upward zero crossings of the smoothed sound.
    let turns = {
        let w = 40;
        let smooth: Vec<f64> = sound.windows(w).map(|v| v.iter().sum::<f64>()).collect();
        let c = smooth
            .windows(2)
            .filter(|v| v[0] <= 0.0 && v[1] > 0.0)
            .count();
        c as f64 / 2.0
    };
    // Standing wave in a dry layer over a stiff one: quarter wave, by shooting.
    let layer = |h: f64| {
        let speed = 200.0;
        root(1.0, 1.4 * speed / (4.0 * h), |f| {
            let k = 2.0 * PI * f / speed;
            // Free top (slope zero), still bottom.
            solve([1.0, 0.0], h / 400.0, 400, move |_, y| {
                [y[1], -k * k * y[0]]
            })[400]
                .1[0]
        })
    };
    Ok(LabOutput {
        series: vec![curve(
            "pitch",
            "grain diameter (mm)",
            "frequency (Hz)",
            (0.1, 1e3 * d, 30),
            |d| note(1e-3 * d),
        )],
        audio: vec![Audio {
            name: "booming_dune".into(),
            sample_rate: rate,
            pressure_pa: sound.iter().map(|v| *v as f32).collect(),
            full_scale_pa: (1.1 * peak) as f32,
        }],
        checks: vec![
            measured(
                "pitch of dunes with 0.18 mm sand (Hz)",
                T,
                "90-105 Hz in Morocco (Andreotti 2004; Douady et al. 2006, unverified)",
                note(1.8e-4),
                96.0,
                9.0,
            ),
            converged(
                "swings per second counted in the sound over the pitch (1)",
                T,
                "read back from the sound",
                turns / f,
                1.0,
                0.02,
            ),
            converged(
                "lowest note of a dry layer 1.5 m thick (Hz)",
                T,
                "quarter wave: c / 4 H for c = 200 m/s",
                layer(1.5)?,
                200.0 / 6.0,
                1e-4,
            ),
        ],
        warnings: vec!["音の高さを決める仕組みは、粒の滑りの速さか層の共鳴かで議論がある".into()],
        ..LabOutput::default()
    })
}

fn traces(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-13-038"];
    const A: &[&str] = &["PH-13-039"];
    let dissolve = p.si_value("geo.surface_processes.hard_parts")?;
    let main = p.si_value("geo.surface_processes.mainshock")?;
    // A bone dissolves while ground water fills it with minerals within 10000 years.
    let fill = 1.0 / (1.0e4 * YEAR);
    let bone = move |dissolve: f64| {
        solve([1.0, 0.0, 0.0], 100.0 * YEAR, 2000, move |_, y| {
            [-(fill + dissolve) * y[0], fill * y[0], dissolve * y[0]]
        })
    };
    let now = bone(dissolve);
    let test = bone(1e-11);
    // Aftershocks: 10^(a + b (Mm - M)) / (t + c)^p a day (Reasenberg and Jones 1989, California).
    let (a, b, c, q) = (-1.67, 0.91, 0.05, 1.08);
    let count = |t0: f64, t1: f64, below: f64| {
        let sum = |t: f64| (t + c).powf(1.0 - q) / (1.0 - q);
        10.0_f64.powf(a + b * below) * (sum(t1) - sum(t0))
    };
    let rng = Rng::new(13_039, 0);
    // Random sequence with this rate, by inversion of the summed rate.
    let draw = |below: f64, run: u32| -> Vec<(f64, f64)> {
        let mut s = 0.0;
        let mut out = Vec::new();
        for i in 0..100_000 {
            s -= rng.uniform_f64(i, run, 0).max(1e-300).ln();
            let left = c.powf(1.0 - q) + (1.0 - q) * s / 10.0_f64.powf(a + b * below);
            let t = left.max(1e-300).powf(1.0 / (1.0 - q)) - c;
            if t > 100.0 {
                break;
            }
            out.push((
                t,
                main - below - rng.uniform_f64(i, run, 1).max(1e-300).log10() / b,
            ));
        }
        out
    };
    let list = draw(4.0, 0);
    let many: Vec<usize> = (0..200).map(|r| draw(2.5, r).len()).collect();
    let mean = many.iter().sum::<usize>() as f64 / 200.0;
    let numeric = integrate(0.0, 1.0, 200_000, |t| (t + c).powf(-q));
    let ten = integrate(0.0, 10.0, 200_000, |t| (t + c).powf(-q));
    // The largest aftershock is the size of which one is expected.
    let gap = -(a + ((count(0.0, 10.0, 0.0)) / 10.0_f64.powf(a)).log10()) / b;
    Ok(LabOutput {
        series: vec![
            path_curve(
                "bone_left",
                "time (s)",
                "bone not yet replaced (1)",
                &now,
                0,
            ),
            path_curve(
                "turned_to_stone",
                "time (s)",
                "bone replaced by minerals (1)",
                &now,
                1,
            ),
            Series::new(
                "aftershocks",
                "time (days)",
                "magnitude",
                list.iter().step_by(1 + list.len() / 500).copied().collect(),
            ),
        ],
        checks: vec![
            converged(
                "share of the bone that becomes a fossil (1)",
                F,
                "race of two first-order processes: fill / (fill + dissolve)",
                test[2000].1[1],
                fill / (fill + 1e-11),
                1e-6,
            ),
            invariant(
                "bone left, replaced and dissolved (1)",
                F,
                "nothing disappears",
                now[2000].1.iter().sum(),
                1.0,
                1e-12,
            ),
            converged(
                "aftershocks of the first day over those of ten days (1)",
                A,
                "0.625 from the integral of the Omori-Utsu law",
                numeric / ten,
                count(0.0, 1.0, 0.0) / count(0.0, 10.0, 0.0),
                1e-6,
            ),
            converged(
                "mean number of aftershocks in 200 random sequences over the law (1)",
                A,
                "100 days, down to 2.5 below the main shock",
                mean / count(0.0, 100.0, 2.5),
                1.0,
                0.05,
            ),
            measured(
                "main shock minus largest aftershock of ten days (1)",
                A,
                "1.2 on average (Bath 1965)",
                gap,
                1.2,
                0.35,
            ),
        ],
        warnings: vec![
            "余震の係数は米国カリフォルニアの平均。実際の地震の見通しには使えない".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "geo.soil",
            title: "風化と土壌形成",
            terms: &["PH-13-012", "PH-13-037"],
            params: &[
                "geo.surface_processes.activation_energy",
                "geo.surface_processes.erosion",
            ],
            run: soil,
        },
        Lab {
            id: "geo.ground_water",
            title: "液状化と地下水流動",
            terms: &["PH-13-018", "PH-13-019"],
            params: &[
                "geo.surface_processes.shaking",
                "geo.surface_processes.water_table",
                "geo.surface_processes.conductivity",
            ],
            run: ground_water,
        },
        Lab {
            id: "geo.karst_and_burial",
            title: "カルスト形成、変成作用、続成作用",
            terms: &["PH-13-020", "PH-13-035", "PH-13-036"],
            params: &[
                "geo.surface_processes.soil_co2",
                "geo.surface_processes.burial_rate",
            ],
            run: rock,
        },
        Lab {
            id: "geo.singing_sand",
            title: "鳴き砂",
            terms: &["PH-13-033"],
            params: &["geo.surface_processes.grain"],
            run: sand,
        },
        Lab {
            id: "geo.fossils_and_aftershocks",
            title: "化石化と余震",
            terms: &["PH-13-038", "PH-13-039"],
            params: &[
                "geo.surface_processes.hard_parts",
                "geo.surface_processes.mainshock",
            ],
            run: traces,
        },
    ]
}
