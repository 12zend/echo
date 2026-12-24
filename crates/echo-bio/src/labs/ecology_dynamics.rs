//! Labs of T-0408: growth, predation, competition and food chains, epidemics, invasions and
//! recovery after forest fires. Population-level textbook models only.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::quick::{
    analytic, converged, curve, invariant, measured, path_curve, root, solve, sunlit,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

const YEAR: f64 = 3.155_76e7;

fn populations(p: &ParamSet) -> Result<LabOutput, LabError> {
    const G: &[&str] = &["PH-26-001"];
    const V: &[&str] = &["PH-26-002"];
    const C: &[&str] = &["PH-26-003"];
    const W: &[&str] = &["PH-26-004"];
    let r = p.si_value("bio.ecology_dynamics.growth_rate")? * YEAR;
    let e = p.si_value("bio.ecology_dynamics.predator_efficiency")?;
    let alpha = p.si_value("bio.ecology_dynamics.competition")?;
    let single = solve([0.01], 0.01 / r, 1500, |_, y| [r * y[0] * (1.0 - y[0])]);
    let t_end = 15.0 / r;
    let closed = 1.0 / (1.0 + 99.0 * (-r * t_end).exp());
    // Lotka-Volterra around its centre: prey r (1 - y), predators m (x - 1) in scaled numbers.
    let m = 0.5 * r;
    let step = 2.0 * PI / (r * m).sqrt() / 2000.0;
    let cycle = |x0: f64, n: usize| {
        solve([x0, 1.0], step, n, |_, y| {
            [r * y[0] * (1.0 - y[1]), m * y[1] * (y[0] - 1.0)]
        })
    };
    let small = cycle(1.001, 5000);
    let ups: Vec<f64> = small
        .windows(2)
        .filter(|w| w[0].1[0] < 1.0 && w[1].1[0] >= 1.0)
        .map(|w| w[0].0 + step * (1.0 - w[0].1[0]) / (w[1].1[0] - w[0].1[0]))
        .collect();
    let large = cycle(3.0, 20_000);
    let constant = |y: &[f64; 2]| m * (y[0] - y[0].ln()) + r * (y[1] - y[1].ln());
    let drift = large
        .iter()
        .map(|x| (constant(&x.1) / constant(&large[0].1) - 1.0).abs())
        .fold(0.0, f64::max);
    let two = |a: f64| {
        solve([0.5, 0.01], 0.02 / r, 20_000, |_, y| {
            [
                r * y[0] * (1.0 - y[0] - a * y[1]),
                r * y[1] * (1.0 - y[1] - a * y[0]),
            ]
        })[20_000]
            .1
    };
    let shared = two(0.6);
    let lost = two(1.4);
    // Food chain: energy reaching each level, plants fix 1 % of 170 W/m^2.
    let levels: Vec<(f64, f64)> = (0..5)
        .map(|n| (f64::from(n) + 1.0, (1.7 * e.powi(n)).log10()))
        .collect();
    let mut food = levels.clone();
    food.push((6.0, (1.7 * e.powi(5)).log10()));
    Ok(LabOutput {
        series: vec![
            path_curve(
                "logistic_growth",
                "time (yr)",
                "numbers over the capacity (1)",
                &single,
                0,
            ),
            Series::new(
                "predator_prey",
                "prey (1)",
                "predators (1)",
                large.iter().step_by(20).map(|x| (x.1[0], x.1[1])).collect(),
            ),
            curve(
                "coexistence",
                "competition coefficient",
                "smaller of the two populations (1)",
                (0.5 * alpha, 1.5 * alpha, 20),
                |a| {
                    let y = two(a);
                    y[0].min(y[1])
                },
            ),
            Series::new(
                "food_chain",
                "trophic level",
                "log10 of the energy flow (W/m^2)",
                food,
            ),
        ],
        checks: vec![
            converged(
                "logistic growth after 15 e-folding times (1)",
                G,
                "closed form 1 / (1 + 99 exp(-r t))",
                single[1500].1[0],
                closed,
                1e-9,
            ),
            analytic(
                "period of small predator-prey cycles (yr)",
                V,
                "2 pi / sqrt(r m) from the linearized system",
                ups[1] - ups[0],
                2.0 * PI / (r * m).sqrt(),
                1e-4,
            ),
            invariant(
                "largest change of the conserved quantity of a wide cycle (1)",
                V,
                "m (x - ln x) + r (y - ln y) is constant along the orbit",
                drift,
                0.0,
                1e-8,
            ),
            analytic(
                "numbers of two equal competitors, coefficient 0.6 (1)",
                C,
                "1 / (1 + a) when competition within the species is stronger",
                shared[1],
                1.0 / 1.6,
                1e-6,
            ),
            invariant(
                "survivors of the later species, coefficient 1.4 (1)",
                C,
                "competitive exclusion: the first comer keeps the place",
                lost[1],
                0.0,
                1e-6,
            ),
            measured(
                "trophic levels until less than 1 mW/m^2 is left (1)",
                W,
                "food chains on land have 3-5 links (Lindeman 1942; Pimm 1982; unverified)",
                1.0 + (1.7_f64 / 1e-3).ln() / 10.0_f64.ln(),
                4.0,
                1.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn epidemic(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-26-012"];
    let r0 = p.si_value("bio.ecology_dynamics.reproduction_number")?;
    let gamma = 0.2; // per day, five infectious days (setting)
    let run = |r0: f64| {
        solve([1.0 - 1e-6, 1e-6], 0.05, 20_000, |_, y| {
            let new = r0 * gamma * y[0] * y[1];
            [-new, new - gamma * y[1]]
        })
    };
    let path = run(2.5);
    let here = run(r0);
    let last = path[20_000].1;
    let size = root(0.1, 1.0 - 1e-12, |z| z - 1.0 + (-2.5 * z).exp())?;
    let peak = path.iter().map(|x| x.1[1]).fold(0.0, f64::max);
    let early = (path[300].1[1] / path[100].1[1]).ln() / 10.0;
    Ok(LabOutput {
        series: vec![
            path_curve(
                "infectious",
                "time (days)",
                "infectious share (1)",
                &here,
                1,
            ),
            curve(
                "final_size",
                "reproduction number",
                "share infected in the end (1)",
                (1.01, 5.0, 60),
                |r| root(1e-6, 1.0 - 1e-12, |z| z - 1.0 + (-r * z).exp()).unwrap_or(0.0),
            ),
        ],
        checks: vec![
            converged(
                "share infected in the end, R0 = 2.5 (1)",
                T,
                "root of z = 1 - exp(-R0 z)",
                1.0 - last[0] - last[1],
                size,
                1e-5,
            ),
            analytic(
                "share infectious at the peak, R0 = 2.5 (1)",
                T,
                "1 - (1 + ln R0) / R0",
                peak,
                1.0 - (1.0 + 2.5_f64.ln()) / 2.5,
                1e-4,
            ),
            analytic(
                "early growth rate (1/day)",
                T,
                "gamma (R0 - 1)",
                early,
                gamma * 1.5,
                2e-3,
            ),
            invariant(
                "share infected with R0 = 0.8 (1)",
                T,
                "below the threshold every chain dies out",
                1.0 - run(0.8)[20_000].1[0],
                0.0,
                1e-5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn invasion(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-26-013"];
    let d = p.si_value("bio.ecology_dynamics.dispersal")? * YEAR * 1e-6; // km^2 per year
    let r = 1.0; // per year
    // Fisher front on a line, front speed measured between two times.
    let speed = |dx: f64| {
        let n = (240.0 / dx) as usize;
        let dt = 0.2 * dx * dx;
        let mut u: Vec<f64> = (0..n)
            .map(|i| if (i as f64) * dx < 5.0 { 1.0 } else { 0.0 })
            .collect();
        let front = |u: &[f64]| {
            let i = u.iter().position(|v| *v < 0.5).unwrap_or(1).max(1);
            (i as f64 - 1.0 + (u[i - 1] - 0.5) / (u[i - 1] - u[i])) * dx
        };
        let (t1, t2) = (50.0, 90.0);
        let mut first = 0.0;
        for step in 0..=(t2 / dt) as usize {
            if step == (t1 / dt) as usize {
                first = front(&u);
            }
            let old = u.clone();
            for i in 0..n {
                let (a, b) = (old[i.saturating_sub(1)], old[(i + 1).min(n - 1)]);
                u[i] = old[i] + dt * ((a - 2.0 * old[i] + b) / (dx * dx) + old[i] * (1.0 - old[i]));
            }
        }
        (front(&u) - first) / (t2 - t1)
    };
    let v = speed(0.25);
    // Approach to the limit from below: 2 - 3 / (2 t) (Bramson).
    let expected = 2.0 - 1.5 * (90.0_f64 / 50.0).ln() / 40.0;
    Ok(LabOutput {
        series: vec![curve(
            "range_radius",
            "time (yr)",
            "radius of the invaded range (km)",
            (0.0, 30.0, 30),
            |t| 2.0 * (r * d).sqrt() * t,
        )],
        checks: vec![
            converged(
                "speed of the front over sqrt(r D) (1)",
                T,
                "Fisher 1937: 2, minus the logarithmic delay of Bramson",
                v,
                expected,
                0.03,
            ),
            measured(
                "spread of the muskrat in Europe (km/yr)",
                T,
                "about 11 km/yr, 1905-1927 (Skellam 1951; unverified), with r = 1.1 per year",
                2.0 * (1.1 * 1.0 * YEAR * 1e-6_f64).sqrt(),
                11.0,
                1.5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn forest_fire(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-26-016"];
    let interval = p.si_value("bio.ecology_dynamics.fire_interval")? / YEAR;
    // Patches of 1 ha burn at random; the cover greens up over 5 years and closes over 40.
    let rng = Rng::new(26_016, 0);
    let n = 128_usize;
    let mut patches = Vec::with_capacity(n * n);
    for i in 0..n * n {
        let u = rng.uniform_f64(i as u32, 0, 0);
        patches.push(-interval * (1.0 - u).ln()); // years since the last fire
    }
    let cover = |age: f64| 1.0 - (-age / 40.0).exp();
    let green = |age: f64| 1.0 - (-age / 5.0).exp();
    let bins = 64;
    let index = |age: f64| ((cover(age) * bins as f64) as usize).min(bins - 1);
    let image = sunlit(
        "burned_mosaic",
        &format!(
            "空から見た森（1 画素 1 ha、火災の間隔 {interval:.0} 年）。黒い焼け跡、明るい若草、暗い森"
        ),
        (n, n),
        bins,
        |x, y| index(patches[((1.0 - y) * n as f64) as usize * n + (x * n as f64) as usize]),
        |m, nm| {
            let c = (m as f64 + 0.5) / bins as f64;
            let age = -40.0 * (1.0 - c).ln();
            let red_edge = 0.45 / (1.0 + (-(nm - 715.0) / 12.0).exp());
            let leaf = 0.05 + 0.06 * (-((nm - 552.0) / 35.0).powi(2)).exp() + red_edge;
            let grass = 1.8 * leaf;
            let char_soil = 0.04 + 0.03 * (nm - 400.0) / 300.0;
            let ground = char_soil * (1.0 - green(age)) + grass * green(age);
            // Closed canopies trap light between the crowns.
            ground * (1.0 - c) + 0.6 * leaf * c
        },
    )?;
    let young = patches.iter().filter(|a| **a < 10.0).count() as f64 / (n * n) as f64;
    let mean = patches.iter().map(|a| cover(*a)).sum::<f64>() / (n * n) as f64;
    let seen = image.pixels.iter().map(|c| f64::from(c[1])).sum::<f64>() / (n * n) as f64;
    let direct: f64 = {
        // Brightness of the classes weighted with the exponential distribution of ages.
        let class = |m: usize| {
            patches
                .iter()
                .position(|a| index(*a) == m)
                .map_or(0.0, |i| f64::from(image.pixels[i][1]))
        };
        (0..bins)
            .map(|m| {
                let edge = |c: f64| {
                    if c >= 1.0 {
                        0.0
                    } else {
                        (1.0 - c).powf(40.0 / interval)
                    }
                };
                let share = edge(m as f64 / bins as f64) - edge((m + 1) as f64 / bins as f64);
                share * class(m)
            })
            .sum()
    };
    Ok(LabOutput {
        images: vec![image],
        series: vec![curve(
            "recovery",
            "years since the fire",
            "canopy cover (1)",
            (0.0, 150.0, 75),
            cover,
        )],
        checks: vec![
            converged(
                "share of patches burned within ten years (1)",
                T,
                "random fires: 1 - exp(-10 / interval); sampling error 0.3 %",
                young,
                1.0 - (-10.0 / interval).exp(),
                0.012,
            ),
            converged(
                "mean canopy cover of the landscape (1)",
                T,
                "exponential ages against the recovery: interval / (interval + 40)",
                mean,
                interval / (interval + 40.0),
                0.012,
            ),
            converged(
                "mean green light of the picture over the expected mosaic (1)",
                T,
                "colour classes weighted with the analytic distribution of ages",
                seen / direct,
                1.0,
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
            id: "bio.populations_interact",
            title: "個体群成長、捕食、競争、食物網",
            terms: &["PH-26-001", "PH-26-002", "PH-26-003", "PH-26-004"],
            params: &[
                "bio.ecology_dynamics.growth_rate",
                "bio.ecology_dynamics.predator_efficiency",
                "bio.ecology_dynamics.competition",
            ],
            run: populations,
        },
        Lab {
            id: "bio.epidemic",
            title: "感染症の流行（SIR）",
            terms: &["PH-26-012"],
            params: &["bio.ecology_dynamics.reproduction_number"],
            run: epidemic,
        },
        Lab {
            id: "bio.invasion",
            title: "外来種の侵入の波",
            terms: &["PH-26-013"],
            params: &["bio.ecology_dynamics.dispersal"],
            run: invasion,
        },
        Lab {
            id: "bio.forest_fire_recovery",
            title: "森林火災後の再生",
            terms: &["PH-26-016"],
            params: &["bio.ecology_dynamics.fire_interval"],
            run: forest_fire,
        },
    ]
}
