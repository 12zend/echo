//! Labs of T-0335: the look and the counting of nuclear changes. Abstract dimensionless models
//! and textbook laws only: no amounts, materials, arrangements or devices.

use core::f64::consts::{LN_2, PI};

use echo_core::rng::Rng;
use echo_lab::color::xyz_of;
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, integrate, invariant, log_slope, measured, root, solve,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

const LIMITS: &str = "見た目と観測の現象論だけの模型。臨界の計算、物質の量、配置、装置は扱わない";

/// Binding energy per particle (MeV) from the liquid-drop formula (rounded textbook values).
fn binding(a: f64) -> f64 {
    // Most stable charge for this size.
    let z = a / (2.0 + 0.015 * a.powf(2.0 / 3.0));
    15.8 - 18.3 * a.powf(-1.0 / 3.0)
        - 0.714 * z * (z - 1.0) * a.powf(-4.0 / 3.0)
        - 23.2 * ((a - 2.0 * z) / a).powi(2)
}

fn energy(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-02-027"];
    const F: &[&str] = &["PH-02-028"];
    let core = p.si_value("micro.nuclear_appearance.core_temperature")?;
    let peak = (20..240).map(f64::from).fold((0.0, 0.0), |b, a| {
        if binding(a) > b.1 { (a, binding(a)) } else { b }
    });
    // Power of stars: proton chain and carbon cycle, each with its own strong rise.
    let t6 = |t: f64| t * 1e-6;
    let chain = |t: f64| t6(t).powf(-2.0 / 3.0) * (-33.80 * t6(t).powf(-1.0 / 3.0)).exp();
    let cycle = |t: f64| t6(t).powf(-2.0 / 3.0) * (-152.28 * t6(t).powf(-1.0 / 3.0)).exp();
    // Rates per mass in the sun's composition (Kippenhahn and Weigert): 2.4e6 and 8.7e27 with
    // 0.7 hydrogen and 0.01 of carbon, nitrogen and oxygen.
    let pp = |t: f64| 2.4e6 * 0.7 * 0.7 * chain(t);
    let cno = |t: f64| 8.7e27 * 0.7 * 0.01 * cycle(t);
    let equal = root(1.2e7, 3.0e7, |t| (cno(t) / pp(t)).ln())?;
    let steep = |f: &dyn Fn(f64) -> f64, t: f64| log_slope(&[(t, f(t)), (1.01 * t, f(1.01 * t))]);
    Ok(LabOutput {
        series: vec![
            curve(
                "binding_energy",
                "number of nucleons",
                "binding energy per nucleon (MeV)",
                (12.0, 240.0, 80),
                binding,
            ),
            curve(
                "power_of_a_star",
                "temperature of the centre (million K)",
                "log10 of the power per mass (relative)",
                (0.5 * core * 1e-6, 2.0 * core * 1e-6, 50),
                |t| (pp(t * 1e6) + cno(t * 1e6)).log10(),
            ),
        ],
        checks: vec![
            measured(
                "nucleons in the most tightly bound nucleus (1)",
                S,
                "iron and nickel, 56-62: heavier nuclei give off energy when they split",
                peak.0,
                59.0,
                8.0,
            ),
            measured(
                "highest binding energy per nucleon (MeV)",
                S,
                "8.79 MeV for 62Ni (AME2020)",
                peak.1,
                8.79,
                0.15,
            ),
            measured(
                "power of the temperature in the proton chain at 15 million K (1)",
                F,
                "about 4 (textbooks)",
                steep(&pp, 1.5e7),
                3.9,
                0.3,
            ),
            measured(
                "power of the temperature in the carbon cycle at 20 million K (1)",
                F,
                "about 17-18 (textbooks)",
                steep(&cno, 2.0e7),
                18.0,
                1.2,
            ),
            measured(
                "temperature at which both give the same (million K)",
                F,
                "17-18 million K: just above the centre of the sun",
                equal * 1e-6,
                17.5,
                1.5,
            ),
        ],
        warnings: vec![LIMITS.into()],
        ..LabOutput::default()
    })
}

fn counting(p: &ParamSet) -> Result<LabOutput, LabError> {
    const C: &[&str] = &["PH-02-044"];
    const S: &[&str] = &["PH-02-042"];
    const A: &[&str] = &["PH-02-046"];
    let mean = p.si_value("micro.nuclear_appearance.offspring")?;
    let half = p.si_value("micro.nuclear_appearance.half_life")?;
    let rng = Rng::new(2_044, 0);
    // Abstract family tree (Galton and Watson): every event has 0, 1 or 2 successors.
    let tree = |mean: f64, run: u32| -> (Vec<u32>, bool) {
        let q = 0.5 * mean;
        let mut now = 1_u32;
        let mut sizes = vec![1];
        for g in 0..60 {
            let next = (0..now)
                .map(|i| {
                    u32::from(rng.uniform_f64(run, g, 2 * i) < q)
                        + u32::from(rng.uniform_f64(run, g, 2 * i + 1) < q)
                })
                .sum();
            sizes.push(next);
            now = next;
            if now == 0 || now > 2000 {
                break;
            }
        }
        (sizes, now == 0)
    };
    let runs = 4000;
    let total = (0..runs)
        .map(|r| f64::from(tree(0.8, r).0.iter().sum::<u32>()))
        .sum::<f64>()
        / f64::from(runs);
    let died = (0..runs).filter(|r| tree(1.2, 10_000 + r).1).count() as f64 / f64::from(runs);
    // With two chances of 0.6 each: x = (0.4 + 0.6 x)^2 has the smaller root 4/9.
    let expected = (0.4_f64 / 0.6).powi(2);
    let average: Vec<f64> = (0..20)
        .map(|g| {
            (0..1000)
                .map(|r| {
                    f64::from(
                        tree(mean.min(1.2), 20_000 + r)
                            .0
                            .get(g)
                            .copied()
                            .unwrap_or(0),
                    )
                })
                .sum::<f64>()
                / 1000.0
        })
        .collect();
    // Spontaneous events: counts in equal times scatter like independent chances.
    let counts: Vec<f64> = (0..4000)
        .map(|i| {
            let (mut t, mut n) = (0.0, 0);
            for k in 0..200 {
                t -= rng.uniform_f64(i, 1000 + k, 0).max(1e-300).ln() / 20.0;
                if t > 1.0 {
                    break;
                }
                n += 1;
            }
            f64::from(n)
        })
        .collect();
    let m = counts.iter().sum::<f64>() / 4000.0;
    let v = counts.iter().map(|c| (c - m).powi(2)).sum::<f64>() / 4000.0;
    // Activation: made at a steady rate for three half-lives, then left alone.
    let decay = LN_2 / half;
    let mut activity = solve([0.0], half / 200.0, 600, move |_, y| [1.0 - decay * y[0]]);
    let end = activity[600].1;
    activity.extend(
        solve(end, half / 200.0, 800, move |_, y| [-decay * y[0]])
            .into_iter()
            .skip(1)
            .map(|(t, y)| (3.0 * half + t, y)),
    );
    Ok(LabOutput {
        series: vec![
            Series::new(
                "generations",
                "generation",
                "mean number of events (1)",
                average
                    .iter()
                    .enumerate()
                    .map(|(g, n)| (g as f64, *n))
                    .collect(),
            ),
            Series::new(
                "activity",
                "time (s)",
                "activity over its limit (1)",
                activity
                    .iter()
                    .step_by(10)
                    .map(|s| (s.0, decay * s.1[0]))
                    .collect(),
            ),
        ],
        checks: vec![
            converged(
                "mean size of a family with 0.8 successors each (1)",
                C,
                "1 / (1 - 0.8) = 5 (Galton and Watson 1875)",
                total,
                5.0,
                0.4,
            ),
            converged(
                "share of families that die out with 1.2 successors each (1)",
                C,
                "smaller root of x = (0.4 + 0.6 x)^2",
                died,
                expected,
                0.025,
            ),
            converged(
                "variance over mean of spontaneous counts (1)",
                S,
                "1 for independent events (Rutherford and Geiger 1910)",
                v / m,
                1.0,
                0.07,
            ),
            analytic(
                "activity after three half-lives over the limit (1)",
                A,
                "1 - 2^-3",
                decay * activity[600].1[0],
                0.875,
                1e-6,
            ),
            analytic(
                "activity two half-lives after the end over that at the end (1)",
                A,
                "2^-2",
                activity[1000].1[0] / activity[600].1[0],
                0.25,
                1e-6,
            ),
        ],
        warnings: vec![
            LIMITS.into(),
            "分枝過程の数は抽象的な入力で、どの物質の値でもない".into(),
        ],
        ..LabOutput::default()
    })
}

fn passing(p: &ParamSet) -> Result<LabOutput, LabError> {
    const N: &[&str] = &["PH-02-043"];
    const X: &[&str] = &["PH-02-045"];
    const R: &[&str] = &["PH-02-029"];
    let speed = p.si_value("micro.nuclear_appearance.neutron_speed")?;
    let depth = p.si_value("micro.nuclear_appearance.air_depth")?;
    let beta = p.si_value("micro.nuclear_appearance.speed_in_water")?;
    // Capture: the chance grows with the time spent near a nucleus, as 1 / v.
    let capture = |v: f64| 1.0 / v;
    // Average over a Maxwell gas of neutrons at the most probable speed 1.
    let warm = integrate(0.0, 8.0, 20_000, |v| v * v * (-v * v).exp());
    let mean = integrate(1e-6, 8.0, 20_000, |v| {
        v.powi(3) * (-v * v).exp() * capture(v)
    }) / warm;
    let flux = integrate(0.0, 8.0, 20_000, |v| v.powi(3) * (-v * v).exp()) / warm;
    // Cosmic rays break up air nuclei: fragments per depth follow the fading of the shower.
    let make = |x: f64| (-x / 1500.0).exp() - (-x / 300.0).exp();
    let path = solve([1.0, 0.0], 10.3, 1000, |_, y| {
        [-y[0] / 300.0, y[0] / 300.0 - y[1] / 1500.0]
    });
    let most = (1..400)
        .map(|i| 5.0 * f64::from(i))
        .fold(
            (0.0, 0.0),
            |b, x| if make(x) > b.1 { (x, make(x)) } else { b },
        );
    // Blue glow in water (Frank and Tamm 1937).
    let index = |nm: f64| 1.324 + 3046.0 / (nm * nm);
    let glow = |beta: f64, nm: f64| (1.0 - 1.0 / (beta * index(nm)).powi(2)).max(0.0);
    let photons = |beta: f64| {
        2.0 * PI / 137.036 * integrate(400.0, 700.0, 3000, |nm| glow(beta, nm) / (nm * nm)) * 1e7
    };
    // Power per wavelength goes as 1 / wavelength^3; four metres of water take the red away.
    let water = |nm: f64| 0.005 + 0.35 / (1.0 + (-(nm - 640.0) / 25.0).exp());
    let light = |nm: f64| glow(0.99, nm) * (500.0 / nm).powi(3) * (-4.0 * water(nm)).exp();
    let colour = xyz_of(light);
    let strength = photons(beta) / photons(0.99);
    let picture = LabImage::from_xyz(
        "blue_glow_in_water",
        "水中を速い電子が通る所の青い光（チェレンコフ光）。中心からの減り方は広がりと吸収だけの簡単な形",
        192,
        192,
        &at_pixels(192, 192, |x, y| {
            let r = f64::hypot(x - 0.5, y - 0.35) / 0.12;
            let fall = 1.0 / (1.0 + r * r);
            colour.map(|c| c / colour[1] * (0.3 * strength * fall + 0.002))
        }),
        1.0,
    )?;
    let pixel = picture.pixels[125 * 192 + 96];
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "capture",
                "log10 of the speed over 2200 m/s",
                "log10 of the chance of capture (relative)",
                (speed.log10() - 1.0, speed.log10() + 1.0, 20),
                |v| capture(10.0_f64.powf(v)).log10(),
            ),
            curve(
                "fragments_in_the_air",
                "air above (kg/m^2)",
                "fragments made (relative)",
                (0.0, depth.max(100.0), 60),
                make,
            ),
            curve(
                "glow",
                "speed over the speed of light (1)",
                "photons per centimetre (1)",
                (0.7, beta.max(0.71), 40),
                photons,
            ),
        ],
        checks: vec![
            invariant(
                "reactions of a warm gas over those at its most probable speed (1)",
                N,
                "for a 1/v law the rate does not depend on the spread of the speeds",
                mean,
                1.0,
                1e-6,
            ),
            analytic(
                "mean capture chance per neutron passing (1)",
                N,
                "sqrt(pi) / 2 for a Maxwell gas (Westcott)",
                mean / flux,
                0.5 * PI.sqrt(),
                1e-6,
            ),
            converged(
                "fragments at 2060 kg/m^2 of air, step by step over the formula (1)",
                X,
                "birth from the primaries, loss of the secondaries",
                path[200].1[1] / (1.25 * make(2060.0)),
                1.0,
                1e-6,
            ),
            measured(
                "air above the place with the most fragments (kg/m^2)",
                X,
                "about 600-1000, the Pfotzer maximum at 15-20 km (unverified)",
                most.0,
                700.0,
                300.0,
            ),
            measured(
                "speed at which the glow begins (1)",
                R,
                "0.75 c in water (n = 1.33)",
                root(0.5, 0.9, |b| b * index(550.0) - 1.0)?,
                0.75,
                0.005,
            ),
            measured(
                "photons per centimetre of a fast electron, 400-700 nm (1)",
                R,
                "about 200-220 in water (Particle Data Group rule: 370 per eV and cm times sin^2)",
                photons(1.0),
                213.0,
                12.0,
            ),
            invariant(
                "blue of the glow over its red in the picture is above two (1)",
                R,
                "read back from the picture",
                (f64::from(pixel[2]) / f64::from(pixel[0]).max(1e-3)).min(2.0),
                2.0,
                0.0,
            ),
        ],
        warnings: vec![LIMITS.into()],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "micro.nuclear_energy",
            title: "核分裂と核融合がエネルギーを出す理由",
            terms: &["PH-02-027", "PH-02-028"],
            params: &["micro.nuclear_appearance.core_temperature"],
            run: energy,
        },
        Lab {
            id: "micro.nuclear_counting",
            title: "核連鎖反応（抽象的な分枝過程）、自発核分裂の計数、放射化",
            terms: &["PH-02-044", "PH-02-042", "PH-02-046"],
            params: &[
                "micro.nuclear_appearance.offspring",
                "micro.nuclear_appearance.half_life",
            ],
            run: counting,
        },
        Lab {
            id: "micro.nuclear_passage",
            title: "核反応の見え方、中性子捕獲、核破砕",
            terms: &["PH-02-029", "PH-02-043", "PH-02-045"],
            params: &[
                "micro.nuclear_appearance.neutron_speed",
                "micro.nuclear_appearance.air_depth",
                "micro.nuclear_appearance.speed_in_water",
            ],
            run: passing,
        },
    ]
}
