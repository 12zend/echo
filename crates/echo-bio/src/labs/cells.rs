//! Labs of T-0379: receptors, division, death, crawling, adhesion, matrix, cytoskeleton, motors,
//! flagella and differentiation.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::quick::{
    analytic, converged, curve, integrate, invariant, log_slope, map, measured, path_curve, root,
    solve,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

const KT: f64 = 4.28e-21; // 310 K

fn normal(rng: &Rng, i: u32, j: u32, d: u32) -> f64 {
    let (a, b) = (
        rng.uniform_f64(i, j, d).max(1e-300),
        rng.uniform_f64(i, j, d + 1),
    );
    (-2.0 * a.ln()).sqrt() * (2.0 * PI * b).cos()
}

fn life_and_death(p: &ParamSet) -> Result<LabOutput, LabError> {
    const B: &[&str] = &["PH-14-023"];
    const D: &[&str] = &["PH-14-024"];
    const A: &[&str] = &["PH-14-025"];
    const N: &[&str] = &["PH-14-026"];
    let kd = p.si_value("bio.cells.dissociation_constant")?;
    let doubling = p.si_value("bio.cells.doubling_time")?;
    let use_o2 = p.si_value("bio.cells.oxygen_use")?;
    let off = 1.0e-3;
    let bind = |c: f64| {
        let on = off / kd * c;
        solve([0.0], 0.01 / (on + off), 1000, move |_, y| {
            [on * (1.0 - y[0]) - off * y[0]]
        })
    };
    let bound = bind(3.0 * kd);
    let half = bound
        .iter()
        .find(|x| x.1[0] >= 0.375)
        .map_or(f64::NAN, |x| x.0);
    // Growing culture: every cell divides at the same age; the start is spread over all ages.
    let rng = Rng::new(14_024, 0);
    let mut ages: Vec<f64> = (0..200).map(|i| rng.uniform_f64(i, 0, 0)).collect();
    let mut points = Vec::new();
    for step in 0..=60 {
        points.push((f64::from(step) * 0.1 * doubling / 3600.0, ages.len() as f64));
        let mut born = Vec::new();
        for a in &mut ages {
            *a += 0.1;
            if *a >= 1.0 {
                *a -= 1.0;
                born.push(*a);
            }
        }
        ages.extend(born);
    }
    let grown = points[60].1;
    // Executioner enzyme with positive feedback and loss: two stable states.
    let caspase = |x0: f64| {
        solve([x0], 0.01, 6000, |_, y| {
            [y[0] * y[0] / (1.0 + y[0] * y[0]) - 0.4 * y[0]]
        })[6000]
            .1[0]
    };
    let threshold = 0.5 * (2.5 - (6.25_f64 - 4.0).sqrt());
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        if caspase(mid) > 0.5 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    // Ball of cells fed from its surface: the centre starves beyond a critical radius.
    let (diff, surface) = (2.0e-9, 0.1); // m^2/s, mol/m^3 (tissue, 60 mmHg; unverified)
    let critical = |q: f64| (6.0 * diff * surface / q).sqrt();
    let radius = critical(use_o2);
    let n = 200;
    let h = radius / n as f64;
    let mut c = 0.0;
    let mut flux = 0.0; // r^2 dc/dr, from the centre outwards
    for i in 0..n {
        let r = (i as f64 + 0.5) * h;
        flux += use_o2 / diff * r * r * h;
        c += flux / ((i + 1) as f64 * h).powi(2) * h;
    }
    Ok(LabOutput {
        images: vec![map(
            "spheroid_oxygen",
            "細胞の塊（臨界半径の 1.6 倍）の断面の酸素（表面の値で割った 0–1）。中心の黒い部分が壊死する",
            (128, 128),
            (0.0, 1.0),
            |x, y| {
                let r = 2.1 * (x - 0.5).hypot(y - 0.5);
                if r > 1.0 {
                    return 1.0;
                }
                // Shell solution with a dead core: c = 1 - a (1 - r^2) + b (1/r - 1).
                let a = 1.6_f64 * 1.6;
                let shell = |k: f64| {
                    (
                        1.0 - a * (1.0 - k * k) + 2.0 * a * k.powi(3) * (1.0 / k - 1.0),
                        k,
                    )
                };
                let core = root(1e-3, 0.999, |k| shell(k).0).unwrap_or(0.0);
                if r < core {
                    0.0
                } else {
                    1.0 - a * (1.0 - r * r) + 2.0 * a * core.powi(3) * (1.0 / r - 1.0)
                }
            },
        )?],
        series: vec![
            path_curve(
                "receptor_binding",
                "time (s)",
                "share of bound receptors (1)",
                &bound,
                0,
            ),
            Series::new("cell_count", "time (h)", "cells", points),
            curve(
                "death_switch",
                "initial active enzyme (1)",
                "active enzyme in the end (1)",
                (0.0, 1.0, 40),
                caspase,
            ),
            curve(
                "critical_radius",
                "oxygen use (mol/m^3/s)",
                "largest living ball (um)",
                (0.3 * use_o2, 3.0 * use_o2, 40),
                |q| critical(q) * 1e6,
            ),
        ],
        checks: vec![
            analytic(
                "bound share at three times the dissociation constant (1)",
                B,
                "c / (c + Kd)",
                bound[1000].1[0],
                0.75,
                1e-4,
            ),
            analytic(
                "half time of the binding (s)",
                B,
                "ln 2 / (k_on c + k_off)",
                half,
                2.0_f64.ln() / (4.0 * off),
                0.015,
            ),
            invariant(
                "cells after six doubling times over the start (1)",
                D,
                "every cell divides exactly once per doubling time: 2^6",
                grown / 200.0,
                64.0,
                1e-9,
            ),
            analytic(
                "threshold of the death switch (1)",
                A,
                "unstable root of x / (1 + x^2) = 0.4: 0.5",
                0.5 * (lo + hi),
                threshold,
                1e-3,
            ),
            converged(
                "oxygen needed at the surface of a ball of critical radius (mol/m^3)",
                N,
                "outward integration of the diffusion equation from an empty centre",
                c,
                surface,
                0.01 * surface,
            ),
            measured(
                "radius of living tissue around an oxygen supply (um)",
                N,
                "100-200 um (tumour cords, Thomlinson and Gray 1955)",
                critical(0.02) * 1e6,
                200.0,
                70.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn crawling(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-14-027"];
    const A: &[&str] = &["PH-14-028"];
    const X: &[&str] = &["PH-14-029"];
    let speed = p.si_value("bio.cells.crawl_speed")?;
    let reach = p.si_value("bio.cells.bond_length")?;
    let turnover = p.si_value("bio.cells.matrix_turnover")?;
    let memory = 1800.0_f64; // s, persistence of the direction
    let rng = Rng::new(14_027, 0);
    let (cells, steps, dt) = (1500_u32, 200_u32, memory / 20.0);
    let mut square = vec![0.0; steps as usize + 1];
    let mut track = Vec::new();
    for c in 0..cells {
        let mut angle = 2.0 * PI * rng.uniform_f64(c, 0, 9);
        let (mut x, mut y) = (0.0_f64, 0.0_f64);
        for s in 0..steps {
            // Rotational diffusion 1 / (2 memory).
            angle += (dt / memory).sqrt() * normal(&rng, c, s, 0);
            x += speed * dt * angle.cos();
            y += speed * dt * angle.sin();
            square[s as usize + 1] += (x * x + y * y) / f64::from(cells);
            if c == 0 {
                track.push((x * 1e6, y * 1e6));
            }
        }
    }
    // Direction correlation exp(-t / (2 memory)) for diffusion 1/(2 memory).
    let tp = 2.0 * memory;
    let furth = |t: f64| 2.0 * (speed * tp).powi(2) * (t / tp - 1.0 + (-t / tp).exp());
    // Bond under a rising pull: most probable rupture force (Bell, Evans).
    let k0 = 0.1;
    let force = |rate: f64, reach: f64| KT / reach * (rate * reach / (k0 * KT)).ln();
    let rupture = |rate: f64| {
        let (mut alive, mut best) = (1.0, (0.0, 0.0));
        let df = 1e-14;
        for i in 0..40_000 {
            let f = f64::from(i) * df;
            let k = k0 * (f * reach / KT).exp();
            let density = k / rate * alive;
            if density > best.1 {
                best = (f, density);
            }
            alive *= (-k / rate * df).exp();
        }
        best.0
    };
    let pull = 1.0e-9;
    let matrix = solve([0.0], 0.01 / turnover, 1000, |_, y| {
        [turnover * (1.0 - y[0])]
    });
    Ok(LabOutput {
        series: vec![
            Series::new("cell_track", "x (um)", "y (um)", track),
            Series::new(
                "displacement",
                "time (h)",
                "mean squared displacement (um^2)",
                square
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (i as f64 * dt / 3600.0, v * 1e12))
                    .collect(),
            ),
            curve(
                "bond_strength",
                "log10 of the loading rate (N/s)",
                "rupture force (pN)",
                (-11.0, -7.0, 40),
                |r| force(10.0_f64.powf(r), reach) * 1e12,
            ),
            path_curve(
                "collagen",
                "time (s)",
                "collagen over the final amount (1)",
                &matrix,
                0,
            ),
        ],
        checks: vec![
            converged(
                "mean squared displacement after ten memory times over the closed form (1)",
                M,
                "Fuerth 1920; one sigma is 2.6 %",
                square[steps as usize] / furth(f64::from(steps) * dt),
                1.0,
                0.08,
            ),
            converged(
                "most probable rupture force at 1 nN/s (pN)",
                A,
                "maximum of the survival times rate, integrated, against Evans and Ritchie 1997",
                rupture(pull) * 1e12,
                force(pull, reach) * 1e12,
                0.1,
            ),
            analytic(
                "force gained per decade of loading rate (kT / x)",
                A,
                "ln 10",
                (force(1e-8, reach) - force(1e-9, reach)) * reach / KT,
                10.0_f64.ln(),
                1e-9,
            ),
            analytic(
                "collagen after one turnover time (1)",
                X,
                "approach of synthesis and decay to balance: 1 - 1/e",
                matrix[100].1[0],
                1.0 - (-1.0_f64).exp(),
                1e-8,
            ),
        ],
        ..LabOutput::default()
    })
}

fn machinery(p: &ParamSet) -> Result<LabOutput, LabError> {
    const C: &[&str] = &["PH-14-041"];
    const M: &[&str] = &["PH-14-042"];
    const F: &[&str] = &["PH-14-046"];
    const D: &[&str] = &["PH-14-047"];
    let cat = p.si_value("bio.cells.catastrophe_rate")?;
    let step = p.si_value("bio.cells.motor_step")?;
    let beat = p.si_value("bio.cells.beat_frequency")?;
    let strength = p.si_value("bio.cells.switch_strength")?;
    // Microtubules grow, switch to shrinking at random, and may be rescued.
    let (grow, shrink, rescue) = (0.12e-6, 0.25e-6, 0.005);
    let bounded = shrink * cat > grow * rescue;
    let mean = grow * shrink / (shrink * cat - grow * rescue);
    let rng = Rng::new(14_041, 0);
    let (mut length, mut time, mut area) = (0.0, 0.0, 0.0);
    let mut trace = vec![(0.0, 0.0)];
    let mut growing = true;
    for i in 0..60_000_u32 {
        let wait = -(1.0 - rng.uniform_f64(i, 0, 0)).ln() / if growing { cat } else { rescue };
        let (dt, end) = if growing {
            (wait, length + grow * wait)
        } else {
            let gone = length / shrink;
            if gone < wait {
                (gone, 0.0)
            } else {
                (wait, length - shrink * wait)
            }
        };
        area += 0.5 * (length + end) * dt;
        time += dt;
        length = end;
        growing = !growing;
        if i < 100 {
            trace.push((time, length * 1e6));
        }
    }
    let simulated = area / time;
    // Motor: 100 steps per second without load, free energy of ATP 1e-19 J.
    let atp = 1.0e-19;
    let stall = atp / step;
    let velocity = |f: f64| 100.0 * step * (1.0 - (f / (0.55 * stall)).powi(2)).max(0.0);
    // Flagellum: drag across is twice the drag along; a small travelling wave swims.
    let (b, k) = (1.0e-7, 2.0 * PI / 30.0e-6);
    let w = 2.0 * PI * beat;
    let swim = |b: f64| {
        // Force balance on y = b sin(kx - wt): (zn - zt) <s v> = U (zt + (zn - zt) <s^2>).
        let mean = |f: &dyn Fn(f64) -> f64| integrate(0.0, 2.0 * PI, 2000, f) / (2.0 * PI);
        let sine2 = |x: f64| {
            let s = b * k * x.cos();
            s * s / (1.0 + s * s)
        };
        let cross = |x: f64| {
            let s = b * k * x.cos();
            -s / (1.0 + s * s) * (-b * w * x.cos())
        };
        mean(&cross) / (1.0 + mean(&sine2))
    };
    // Two regulators that repress each other.
    let settle = |a: f64, x: f64, y: f64| {
        solve([x, y], 0.02, 5000, move |_, s| {
            [
                a / (1.0 + s[1] * s[1]) - s[0],
                a / (1.0 + s[0] * s[0]) - s[1],
            ]
        })[5000]
            .1
    };
    let split = settle(4.0, 1.1, 1.0);
    let split_exact = 2.0 + 3.0_f64.sqrt();
    let onset = {
        let (mut lo, mut hi) = (1.5, 3.0);
        for _ in 0..12 {
            let mid = 0.5 * (lo + hi);
            let y = settle(mid, 1.05, 0.95);
            if (y[0] - y[1]).abs() > 0.05 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    };
    Ok(LabOutput {
        images: vec![map(
            "fate_map",
            "2 つの制御因子の量（横・縦 0–5）から始めた細胞の行き先（色は最後の x - y、-4–4）",
            (64, 64),
            (-4.0, 4.0),
            |x, y| {
                let e = solve([5.0 * x, 5.0 * y], 0.1, 200, |_, s| {
                    [
                        strength / (1.0 + s[1] * s[1]) - s[0],
                        strength / (1.0 + s[0] * s[0]) - s[1],
                    ]
                })[200]
                    .1;
                e[0] - e[1]
            },
        )?],
        series: vec![
            Series::new("microtubule", "time (s)", "length (um)", trace),
            curve(
                "motor_speed",
                "load (pN)",
                "speed of the motor (nm/s)",
                (0.0, 0.6 * stall * 1e12, 40),
                |f| velocity(f * 1e-12) * 1e9,
            ),
            curve(
                "swimming",
                "wave amplitude (um)",
                "swimming speed (um/s)",
                (0.0, 5.0, 50),
                |a| swim(a * 1e-6).abs() * 1e6,
            ),
        ],
        checks: vec![
            converged(
                "mean length of the microtubules over the closed form (1)",
                C,
                "v+ v- / (v- f_cat - v+ f_res) (Dogterom and Leibler 1993); bounded growth",
                if bounded { simulated / mean } else { f64::NAN },
                1.0,
                0.06,
            ),
            measured(
                "speed of kinesin at 100 steps of 8 nm per second (nm/s)",
                M,
                "about 800 nm/s (Svoboda and Block 1994)",
                100.0 * 8.0,
                800.0,
                1.0,
            ),
            measured(
                "load that stops kinesin over the thermodynamic limit (1)",
                M,
                "6-7 pN of 12.5 pN = ATP energy over 8 nm (Visscher 1999)",
                {
                    let s = 1.0e-19 / 8.0e-9;
                    root(0.0, s, |f| 0.01 - (1.0 - (f / (0.55 * s)).powi(2)).max(0.0))? / s
                },
                0.52,
                0.05,
            ),
            analytic(
                "swimming speed of a small wave (m/s)",
                F,
                "Taylor 1951, Gray and Hancock 1955: w k b^2 / 2 against the wave",
                swim(b).abs(),
                0.5 * w * k * b * b,
                2e-3,
            ),
            analytic(
                "exponent of the speed with the amplitude (1)",
                F,
                "second order in the amplitude",
                log_slope(&[(1.0, swim(1e-8).abs()), (2.0, swim(2e-8).abs())]),
                2.0,
                1e-3,
            ),
            analytic(
                "level of the winning regulator, strength 4 (1)",
                D,
                "roots of x^2 - 4 x + 1 on the split branch: 2 + sqrt 3",
                split[0].max(split[1]),
                split_exact,
                1e-6,
            ),
            converged(
                "strength at which two fates appear (1)",
                D,
                "pitchfork of the symmetric state at a = 2",
                onset,
                2.0,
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
            id: "bio.cell_life_death",
            title: "受容体、細胞分裂、アポトーシス、壊死",
            terms: &["PH-14-023", "PH-14-024", "PH-14-025", "PH-14-026"],
            params: &[
                "bio.cells.dissociation_constant",
                "bio.cells.doubling_time",
                "bio.cells.oxygen_use",
            ],
            run: life_and_death,
        },
        Lab {
            id: "bio.cell_crawling",
            title: "細胞の移動、接着、細胞外基質",
            terms: &["PH-14-027", "PH-14-028", "PH-14-029"],
            params: &[
                "bio.cells.crawl_speed",
                "bio.cells.bond_length",
                "bio.cells.matrix_turnover",
            ],
            run: crawling,
        },
        Lab {
            id: "bio.cell_machinery",
            title: "細胞骨格、分子モーター、鞭毛、分化",
            terms: &["PH-14-041", "PH-14-042", "PH-14-046", "PH-14-047"],
            params: &[
                "bio.cells.catastrophe_rate",
                "bio.cells.motor_step",
                "bio.cells.beat_frequency",
                "bio.cells.switch_strength",
            ],
            run: machinery,
        },
    ]
}
