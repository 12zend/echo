//! Labs of T-0409: carbon and nitrogen cycles, decay, succession, pollination, seed dispersal,
//! migration, algal blooms and the biological pump.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::quick::{
    analytic, converged, curve, integrate, invariant, log_slope, measured, path_curve, solve,
    sunlit,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

const YEAR: f64 = 3.155_76e7;

fn matter(p: &ParamSet) -> Result<LabOutput, LabError> {
    const C: &[&str] = &["PH-26-005"];
    const N: &[&str] = &["PH-26-006"];
    const D: &[&str] = &["PH-26-007"];
    const B: &[&str] = &["PH-26-015"];
    let uptake = p.si_value("bio.ecology_cycles.carbon_uptake")? * YEAR; // kgC/m^2/yr
    let temp = p.si_value("bio.ecology_cycles.soil_temperature")?;
    // Decay rates at 15 C (per year); Q10 = 2.
    let warm = |t: f64| 2.0_f64.powf((t - 288.15) / 10.0);
    let (kl, ks, hum) = (0.5, 0.02, 0.15);
    let run = |npp: f64, w: f64| {
        solve([0.0, 0.0, 0.0, 0.0], 0.05, 20_000, move |_, y| {
            let fall = y[0] / 10.0;
            let (rot, slow) = (kl * w * y[1], ks * w * y[2]);
            [
                npp - fall,
                fall - rot,
                hum * rot - slow,
                (1.0 - hum) * rot + slow,
            ]
        })
    };
    let path = run(uptake, warm(temp));
    let end = path[20_000].1;
    let given = uptake * 1000.0;
    let last = path[19_999].1;
    // Litter alone in a bag: lignin-rich and easy parts decay side by side.
    let bag = |t: f64| 0.3 * (-0.1 * warm(temp) * t).exp() + 0.7 * (-warm(temp) * t).exp();
    // Nitrogenase: 16 ATP per N2 at best; rate saturates in light and falls with fixed nitrogen.
    let fixation = |t: f64| {
        // Arrhenius rise and thermal denaturation of the enzyme (optimum near 25-30 C).
        let rise = (-6.0e4 / 8.314 * (1.0 / t - 1.0 / 298.15)).exp();
        let fall = 1.0 + (2.0e5 / 8.314 * (1.0 / 308.15 - 1.0 / t)).exp();
        rise / fall
    };
    let mut best = (0.0, 0.0);
    for i in 0..400 {
        let t = 273.15 + 0.1 * f64::from(i);
        if fixation(t) > best.1 {
            best = (t - 273.15, fixation(t));
        }
    }
    // Sinking carbon in the sea: particles fall at w(z) = a z while bacteria eat them.
    let (sink, eat) = (0.0858, 0.0737); // per day; ratio 0.858 (Martin 1987)
    let steps = 4000;
    let ratio = (20.0_f64).ln() / steps as f64;
    let mut flux = 1.0;
    let mut profile = vec![(100.0, 1.0)];
    for i in 0..steps {
        let z = 100.0 * (ratio * i as f64).exp();
        let dz = z * (ratio.exp() - 1.0);
        let speed = sink * (z + 0.5 * dz);
        flux *= 1.0 - eat * dz / speed / (1.0 + 0.5 * eat * dz / speed);
        if i % 40 == 39 {
            profile.push((z + dz, flux));
        }
    }
    let export = uptake * 0.3;
    let sea: Vec<(f64, f64)> = profile.iter().map(|(z, f)| (*z, f * export)).collect();
    Ok(LabOutput {
        series: vec![
            path_curve(
                "soil_carbon",
                "time (yr)",
                "carbon in the soil (kg/m^2)",
                &path,
                2,
            ),
            curve(
                "litter_bag",
                "time (yr)",
                "litter left (1)",
                (0.0, 10.0, 50),
                bag,
            ),
            curve(
                "nitrogen_fixation",
                "soil temperature (C)",
                "rate over the rate at 25 C (1)",
                (temp - 293.15, temp - 263.15, 40),
                |t| fixation(t + 273.15),
            ),
            Series::new("sinking_flux", "depth (m)", "carbon flux (kg/m^2/yr)", sea),
        ],
        checks: vec![
            invariant(
                "carbon taken up minus stored and breathed out (kg/m^2)",
                C,
                "mass balance of the four pools",
                (end.iter().sum::<f64>() - given) / given,
                0.0,
                1e-9,
            ),
            analytic(
                "respiration over uptake in the steady state (1)",
                C,
                "all carbon returns once the pools are full",
                (end[3] - last[3]) / 0.05 / uptake,
                1.0,
                1e-3,
            ),
            measured(
                "carbon in the soil at 15 C with 0.5 kg/m^2/yr uptake (kg/m^2)",
                C,
                "about 4-10 kgC/m^2 in temperate soils (global maps; unverified)",
                hum * 0.505 / ks,
                5.0,
                2.0,
            ),
            measured(
                "best temperature of nitrogen fixation (C)",
                N,
                "about 25-30 C on land (Houlton 2008: 25.2 C; unverified)",
                best.0,
                28.0,
                5.0,
            ),
            analytic(
                "litter lost at the start (1/yr)",
                D,
                "weighted mean of the two rates: 0.73 per year at 15 C",
                {
                    let b = |t: f64| 0.3 * (-0.1 * t).exp() + 0.7 * (-t).exp();
                    (b(0.0) - b(1e-6)) / 1e-6
                },
                0.73,
                1e-5,
            ),
            measured(
                "exponent of the carbon flux with depth (1)",
                B,
                "-0.858 from sediment traps (Martin 1987)",
                log_slope(&[profile[0], profile[100]]),
                -0.858,
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}

fn succession(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-26-008"];
    let r1 = p.si_value("bio.ecology_cycles.succession_rate")? * YEAR;
    // Bare ground, grass, shrubs, forest: a chain of replacements (rates per year).
    let rates = |r1: f64| [0.5, r1, 0.03];
    let run = |r1: f64| {
        let k = rates(r1);
        solve([1.0, 0.0, 0.0, 0.0], 0.05, 4000, move |_, y| {
            [
                -k[0] * y[0],
                k[0] * y[0] - k[1] * y[1],
                k[1] * y[1] - k[2] * y[2],
                k[2] * y[2],
            ]
        })
    };
    let path = run(r1);
    // Mean time to forest: integral of the share that is not forest.
    let mean = path.iter().map(|x| (1.0 - x.1[3]) * 0.05).sum::<f64>() - 0.025;
    let tail = path[4000].1;
    let k = rates(r1);
    let left = tail[0] / k[0]
        + tail[0..2].iter().sum::<f64>() / k[1]
        + tail[0..3].iter().sum::<f64>() / k[2];
    let rng = Rng::new(26_008, 0);
    let image = sunlit(
        "old_field",
        "放棄された畑の 0 年（左）から 120 年（右）までの移り変わり（1 画素 1 区画。土、草、低木、森）",
        (128, 96),
        4,
        |x, y| {
            let s = path[((x * 120.0) / 0.05) as usize].1;
            let u = rng.uniform_f64((y * 96.0) as u32, (x * 128.0) as u32, 0);
            if u < s[0] {
                0
            } else if u < s[0] + s[1] {
                1
            } else if u < s[0] + s[1] + s[2] {
                2
            } else {
                3
            }
        },
        |m, nm| {
            let edge = 1.0 / (1.0 + (-(nm - 715.0) / 12.0).exp());
            let green = (-((nm - 552.0) / 35.0).powi(2)).exp();
            match m {
                0 => 0.10 + 0.20 * (nm - 400.0) / 300.0,
                1 => 0.08 + 0.14 * green + 0.40 * edge,
                2 => 0.05 + 0.08 * green + 0.35 * edge,
                _ => 0.025 + 0.035 * green + 0.25 * edge,
            }
        },
    )?;
    let luminance = |c: usize| {
        (0..96)
            .map(|r| f64::from(image.pixels[r * 128 + c][1]))
            .sum::<f64>()
            / 96.0
    };
    let (soil, wood) = (luminance(0), (118..128).map(luminance).sum::<f64>() / 10.0);
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            path_curve("grass", "time (yr)", "share of grassland (1)", &path, 1),
            path_curve("forest", "time (yr)", "share of forest (1)", &path, 3),
        ],
        checks: vec![
            converged(
                "mean time until forest (yr)",
                S,
                "sum of the mean waiting times 1/k of the three replacements",
                mean + left,
                1.0 / k[0] + 1.0 / k[1] + 1.0 / k[2],
                0.05,
            ),
            measured(
                "share of forest on fields abandoned for 100 years (1)",
                S,
                "old fields of the eastern USA carry forest after about a century (Oosting 1942; unverified)",
                run(1.0 / 15.0)[2000].1[3],
                0.9,
                0.1,
            ),
            invariant(
                "old plots darker than bare ones, ratio in the picture (1)",
                S,
                "closed canopies trap light: forest near 0.05, dry soil near 0.2 in the green",
                (wood / soil).min(1.0),
                0.35,
                0.2,
            ),
        ],
        ..LabOutput::default()
    })
}

fn movement(p: &ParamSet) -> Result<LabOutput, LabError> {
    const P: &[&str] = &["PH-26-009"];
    const S: &[&str] = &["PH-26-010"];
    const M: &[&str] = &["PH-26-011"];
    let constancy = p.si_value("bio.ecology_cycles.visit_constancy")?;
    let fall = p.si_value("bio.ecology_cycles.seed_fall_speed")?;
    let mass = p.si_value("bio.ecology_cycles.body_mass")?;
    let rng = Rng::new(26_009, 0);
    // Bees switch between two flower species; pollen of the last flower reaches the next.
    let visits = 100_000_u32;
    let (mut species, mut good) = (0, 0_u32);
    for i in 0..visits {
        let stay = rng.uniform_f64(i, 0, 0) < constancy;
        // A switch lands on either species at random.
        let next = if stay {
            species
        } else {
            usize::from(rng.uniform_f64(i, 0, 1) < 0.5)
        };
        if next == species {
            good += 1;
        }
        species = next;
    }
    let success = f64::from(good) / f64::from(visits);
    // Seeds released at 0.5 m in turbulent air: the random fall gives an inverse Gaussian.
    let (height, wind, turb) = (0.5, 2.0, 0.3);
    let seeds = 4000_u32;
    let mut distances: Vec<f64> = (0..seeds)
        .map(|i| {
            let dt = 0.01;
            let sigma = (2.0 * turb * height * wind * dt / 2.0_f64).sqrt() * 0.3;
            let (mut z, mut t) = (height, 0_u32);
            while z > 0.0 && t < 6000 {
                let (a, b) = (
                    rng.uniform_f64(i, t, 2).max(1e-12),
                    rng.uniform_f64(i, t, 3),
                );
                z += -fall * dt + sigma * (-2.0 * a.ln()).sqrt() * (2.0 * PI * b).cos();
                t += 1;
            }
            wind * dt * f64::from(t)
        })
        .collect();
    distances.sort_by(f64::total_cmp);
    let mean = distances.iter().sum::<f64>() / f64::from(seeds);
    let histogram: Vec<(f64, f64)> = (0..40)
        .map(|b| {
            let w = 4.0 * wind * height / fall / 40.0;
            let (lo, hi) = (f64::from(b) * w, f64::from(b + 1) * w);
            let c = distances.iter().filter(|d| **d >= lo && **d < hi).count() as f64;
            (0.5 * (lo + hi), c / f64::from(seeds) / w)
        })
        .collect();
    // Flight: induced power ~ (m g)^2 / v, parasite power ~ v^3 (Pennycuick).
    let g = 9.81;
    let span = 1.165 * mass.powf(0.394);
    // Drag area of the body (coefficient 0.1) and of the wings (0.014), Pennycuick 2008; unverified.
    let drag_area = |m: f64| 0.1 * 0.00813 * m.powf(0.666) + 0.014 * 0.16 * m.powf(0.72);
    let area = drag_area(mass);
    let power = |v: f64| {
        2.0 * 1.2 * (mass * g).powi(2) / (PI * span * span * 1.2 * v) + 0.5 * 1.2 * area * v.powi(3)
    };
    let mut speed = (0.0, f64::INFINITY);
    for i in 10..600 {
        let v = 0.1 * f64::from(i);
        if power(v) / v < speed.1 {
            speed = (v, power(v) / v);
        }
    }
    let closed =
        (2.0 * 2.0 * 1.2 * (mass * g).powi(2) / (PI * span * span * 1.2) / (1.2 * area)).powf(0.25);
    // Fat burned on the way: m falls as exp(-x / range constant).
    // Lift over drag at that speed: m g sqrt(pi / (8 k)) b / sqrt(A)-type closed form.
    let glide = |m: f64| {
        let (b, a) = (1.165 * m.powf(0.394), drag_area(m));
        // Smallest drag 2 sqrt(k1 k2) of k1 / v^2 + k2 v^2.
        let induced = 2.0 * 1.2 * (m * g).powi(2) / (PI * b * b * 1.2);
        m * g / (2.0 * (induced * 0.5 * 1.2 * a).sqrt())
    };
    let range = |m: f64, fat: f64| 0.23 * 3.9e7 * glide(m) / g * (1.0 / (1.0 - fat)).ln();
    Ok(LabOutput {
        series: vec![
            curve(
                "pollination",
                "flower constancy",
                "visits that carry pollen of the same species (1)",
                (0.0, 1.0, 20),
                |c| c + 0.5 * (1.0 - c),
            ),
            Series::new("seed_shadow", "distance (m)", "density (1/m)", histogram),
            curve(
                "flight_power",
                "speed (m/s)",
                "mechanical power (W)",
                (4.0, 30.0, 60),
                power,
            ),
            Series::new(
                "pollination_run",
                "constancy of the run",
                "successful visits (1)",
                vec![
                    (constancy, success),
                    (constancy, constancy + 0.5 * (1.0 - constancy)),
                ],
            ),
        ],
        checks: vec![
            converged(
                "share of successful visits (1)",
                P,
                "c + (1 - c) / 2 for two equally common species; sampling error 0.1 %",
                success,
                0.5 * (1.0 + constancy),
                0.005,
            ),
            converged(
                "mean distance of the seeds (m)",
                S,
                "drift crosses the release height in h / v on average, whatever the turbulence",
                mean,
                wind * height / fall,
                0.05 * wind * height / fall,
            ),
            converged(
                "speed of the longest flight (m/s)",
                M,
                "induced drag equals parasite drag: (4 k (m g)^2 / (pi b^2 rho^2 A))^(1/4)",
                speed.0,
                closed,
                0.06,
            ),
            measured(
                "non-stop range of a 0.4 kg wader with half its mass as fat (1000 km)",
                M,
                "bar-tailed godwits fly 11-12 thousand km (satellite tags; Gill 2009)",
                range(0.4, 0.5) * 1e-6,
                11.0,
                5.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn bloom(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-26-014"];
    let tp = p.si_value("bio.ecology_cycles.phosphorus")? * 1e6; // mg/m^3
    let chlorophyll = |tp: f64| 0.073 * tp.powf(1.449);
    // Light in the lake: water, dissolved matter and chlorophyll (specific absorption of algae).
    let water = |nm: f64| {
        // Pure water, rounded anchors of Pope and Fry 1997 (1/m).
        const A: [(f64, f64); 8] = [
            (380.0, 0.011),
            (440.0, 0.0064),
            (500.0, 0.0204),
            (550.0, 0.0565),
            (600.0, 0.222),
            (650.0, 0.34),
            (700.0, 0.624),
            (750.0, 2.47),
        ];
        let i = A
            .iter()
            .rposition(|a| a.0 <= nm)
            .unwrap_or(0)
            .min(A.len() - 2);
        let f = ((nm - A[i].0) / (A[i + 1].0 - A[i].0)).clamp(0.0, 1.0);
        A[i].1 * (1.0 - f) + A[i + 1].1 * f
    };
    let algae = |nm: f64| {
        0.035 * (-((nm - 440.0) / 32.0).powi(2)).exp()
            + 0.018 * (-((nm - 675.0) / 12.0).powi(2)).exp()
            + 0.004
    };
    let absorb = |c: f64, nm: f64| water(nm) + 0.1 * (-0.015 * (nm - 440.0)).exp() + c * algae(nm);
    let scatter = |c: f64, nm: f64| 0.0015 * (nm / 500.0).powf(-4.3) + 0.005 * c.powf(0.62);
    let reflect = |c: f64, nm: f64| {
        let (a, b) = (absorb(c, nm), scatter(c, nm));
        0.33 * b / (a + b) * 3.0
    };
    let steps = 128;
    let levels: Vec<f64> = (0..steps)
        .map(|i| tp * 0.05 * 60.0_f64.powf(f64::from(i) / 127.0))
        .collect();
    let image = sunlit(
        "lake_colours",
        &format!(
            "湖水の色（左から右へ全リン {:.1}–{:.0} µg/L。水、溶存物、植物プランクトンの吸収と散乱から。明るさは 3 倍）",
            levels[0], levels[127]
        ),
        (128, 96),
        128,
        |x, _| (x * 128.0) as usize,
        |m, nm| reflect(chlorophyll(levels[m]), nm),
    )?;
    let ratio = |c: usize| f64::from(image.pixels[c][1]) / f64::from(image.pixels[c][2]).max(1e-6);
    let greening = (ratio(127) / ratio(0)).ln();
    let secchi = |c: f64| {
        let k = integrate(480.0, 620.0, 70, |nm| absorb(c, nm) + 60.0 * scatter(c, nm)) / 140.0;
        2.2 / k
    };
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "chlorophyll",
                "total phosphorus (ug/L)",
                "summer chlorophyll (ug/L)",
                (0.2 * tp, 3.0 * tp, 50),
                chlorophyll,
            ),
            curve(
                "transparency",
                "chlorophyll (ug/L)",
                "depth to which a white disc is seen (m)",
                (0.5, 60.0, 60),
                secchi,
            ),
        ],
        checks: vec![
            measured(
                "summer chlorophyll at 20 ug/L of phosphorus (ug/L)",
                T,
                "5.6 ug/L on the regression of Dillon and Rigler 1974 (lakes spread by a factor of two)",
                chlorophyll(20.0),
                5.6,
                0.3,
            ),
            measured(
                "transparency at the edge of the eutrophic range, 7.3 ug/L of chlorophyll (m)",
                T,
                "2 m (Carlson 1977 trophic state 50)",
                secchi(7.3),
                2.0,
                0.8,
            ),
            converged(
                "change of green over blue from the poor to the rich end of the picture (log)",
                T,
                "reflectances at 550 and 465 nm, the dominant wavelengths of the primaries",
                greening,
                {
                    let narrow = |i: usize| {
                        let c = chlorophyll(levels[i]);
                        reflect(c, 550.0) / reflect(c, 465.0)
                    };
                    (narrow(127) / narrow(0)).ln()
                },
                0.4,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "bio.matter_cycles",
            title: "物質循環、窒素固定、分解、生物ポンプ",
            terms: &["PH-26-005", "PH-26-006", "PH-26-007", "PH-26-015"],
            params: &[
                "bio.ecology_cycles.carbon_uptake",
                "bio.ecology_cycles.soil_temperature",
            ],
            run: matter,
        },
        Lab {
            id: "bio.succession",
            title: "生態遷移",
            terms: &["PH-26-008"],
            params: &["bio.ecology_cycles.succession_rate"],
            run: succession,
        },
        Lab {
            id: "bio.pollen_seeds_migration",
            title: "受粉、種子散布、渡り",
            terms: &["PH-26-009", "PH-26-010", "PH-26-011"],
            params: &[
                "bio.ecology_cycles.visit_constancy",
                "bio.ecology_cycles.seed_fall_speed",
                "bio.ecology_cycles.body_mass",
            ],
            run: movement,
        },
        Lab {
            id: "bio.algal_bloom",
            title: "富栄養化と湖水の色",
            terms: &["PH-26-014"],
            params: &["bio.ecology_cycles.phosphorus"],
            run: bloom,
        },
    ]
}
