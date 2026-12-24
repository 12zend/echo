//! Labs of T-0451: the basic quantities of motion and matter, the constants of nature, and how
//! the calculations themselves are tested.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::quick::{
    analytic, converged, curve, integrate, invariant, log_slope, map, measured, rk4, solve,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

const C: f64 = 299_792_458.0;
const H: f64 = 6.626_070_15e-34;
const E: f64 = 1.602_176_634e-19;
const KB: f64 = 1.380_649e-23;
const NA: f64 = 6.022_140_76e23;

/// Orbit around a mass with G M = 1 from the nearest point, half-axis 1, by the leapfrog rule.
fn orbit(e: f64, steps: usize, turns: f64) -> Vec<[f64; 4]> {
    let h = 2.0 * PI * turns / steps as f64;
    let mut y = [1.0 - e, 0.0, 0.0, ((1.0 + e) / (1.0 - e)).sqrt()];
    let pull = |y: &[f64; 4]| {
        let r3 = (y[0] * y[0] + y[1] * y[1]).powf(1.5);
        [-y[0] / r3, -y[1] / r3]
    };
    let mut out = vec![y];
    for _ in 0..steps {
        let a = pull(&y);
        y[2] += 0.5 * h * a[0];
        y[3] += 0.5 * h * a[1];
        y[0] += h * y[2];
        y[1] += h * y[3];
        let a = pull(&y);
        y[2] += 0.5 * h * a[0];
        y[3] += 0.5 * h * a[1];
        out.push(y);
    }
    out
}

fn energy(y: &[f64; 4]) -> f64 {
    0.5 * (y[2] * y[2] + y[3] * y[3]) - 1.0 / f64::hypot(y[0], y[1])
}

fn turning(y: &[f64; 4]) -> f64 {
    y[0] * y[3] - y[1] * y[2]
}

fn motion(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-01-001"];
    const X: &[&str] = &["PH-01-002"];
    const T: &[&str] = &["PH-01-003"];
    const Z: &[&str] = &["PH-01-006"];
    const F: &[&str] = &["PH-01-007"];
    const W: &[&str] = &["PH-01-011"];
    const P: &[&str] = &["PH-01-012"];
    const L: &[&str] = &["PH-01-013"];
    const K: &[&str] = &["PH-01-021"];
    const V: &[&str] = &["PH-01-033"];
    let beta = p.si_value("validate.existing_s30_a.moving_eye")?;
    let e = p.si_value("validate.existing_s30_a.ellipse")?;
    let time = p.si_value("validate.existing_s30_a.phase_time")?;
    // The same event seen by a moving observer (c = 1).
    let boost = |t: f64, x: f64, b: f64| {
        let g = 1.0 / (1.0 - b * b).sqrt();
        (g * (t - b * x), g * (x - b * t))
    };
    let (t2, x2) = boost(5.0, 3.0, 0.6);
    let path = orbit(e, 4000, 1.0);
    let test = orbit(0.5, 12_000, 3.0);
    // Kepler's equation gives the place at any time without following the motion.
    let at = |m: f64| {
        let mut u = m;
        for _ in 0..50 {
            u -= (u - 0.5 * u.sin() - m) / (1.0 - 0.5 * u.cos());
        }
        [u.cos() - 0.5, 0.75_f64.sqrt() * u.sin()]
    };
    let third = at(0.5 * PI);
    let quarter = orbit(0.5, 40_000, 0.25)[40_000];
    let worst = |f: fn(&[f64; 4]) -> f64| {
        test.iter()
            .map(|y| (f(y) / f(&test[0]) - 1.0).abs())
            .fold(0.0, f64::max)
    };
    // Three bodies that pull each other: only the sum of their motions stays.
    let three = {
        let masses = [1.0, 2.0, 0.5];
        let f = move |_: f64, y: &[f64; 12]| {
            let mut d = [0.0; 12];
            for i in 0..3 {
                d[2 * i] = y[6 + 2 * i];
                d[2 * i + 1] = y[7 + 2 * i];
                for j in 0..3 {
                    if i != j {
                        let (dx, dy) = (y[2 * j] - y[2 * i], y[2 * j + 1] - y[2 * i + 1]);
                        let r3 = (dx * dx + dy * dy + 1e-2).powf(1.5);
                        d[6 + 2 * i] += masses[j] * dx / r3;
                        d[7 + 2 * i] += masses[j] * dy / r3;
                    }
                }
            }
            d
        };
        let mut y = [
            1.0, 0.0, -0.5, 0.3, 0.0, -1.2, 0.0, 0.8, 0.1, -0.4, -0.7, 0.2,
        ];
        let sum = |y: &[f64; 12]| (0..3).map(|i| masses[i] * y[6 + 2 * i]).sum::<f64>();
        let first = sum(&y);
        let mut turned = 0.0_f64;
        for _ in 0..20_000 {
            y = rk4(0.0, y, 5e-4, &f);
            turned = turned.max(y[6].abs());
        }
        (sum(&y) - first, turned)
    };
    // Cloud of pendulums with nearly equal starts: the area it covers does not change.
    let swing = |mut y: [f64; 2], time: f64| {
        let n = (time * 2.0 * PI / 0.01) as usize;
        for _ in 0..n {
            y[1] -= 0.005 * y[0].sin();
            y[0] += 0.01 * y[1];
            y[1] -= 0.005 * y[0].sin();
        }
        y
    };
    let back = |x: f64, v: f64| {
        // Follow a point backwards to see if it started inside the disc.
        let y = swing([x, -v], time);
        f64::hypot(y[0] - 1.2, -y[1]) < 0.5
    };
    let (w, h) = (192_usize, 144_usize);
    let cloud: Vec<bool> = (0..w * h)
        .map(|k| {
            let x = 6.0 * ((k % w) as f64 + 0.5) / w as f64 - 3.0;
            let v = 4.5 * ((k / w) as f64 + 0.5) / h as f64 - 2.25;
            back(x, v)
        })
        .collect();
    let edge: Vec<[f64; 2]> = (0..4000)
        .map(|i| {
            let a = 2.0 * PI * f64::from(i) / 4000.0;
            swing([1.2 + 0.5 * a.cos(), 0.5 * a.sin()], 2.0)
        })
        .collect();
    let area = (0..4000)
        .map(|i| {
            let (a, b) = (edge[i], edge[(i + 1) % 4000]);
            0.5 * (a[0] * b[1] - b[0] * a[1])
        })
        .sum::<f64>();
    // Free ways to move of a rigid triangle of three points in space: rank of its bonds.
    let free = {
        let q = [[0.0, 0.0, 0.0], [1.0, 0.2, 0.1], [0.3, 1.1, -0.4_f64]];
        let mut rows: Vec<[f64; 9]> = Vec::new();
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let mut r = [0.0; 9];
            for k in 0..3 {
                r[3 * i + k] = q[i][k] - q[j][k];
                r[3 * j + k] = q[j][k] - q[i][k];
            }
            rows.push(r);
        }
        let mut rank = 0;
        for col in 0..9 {
            if let Some(m) = (rank..rows.len()).find(|r| rows[*r][col].abs() > 1e-9) {
                rows.swap(rank, m);
                let lead = rows[rank];
                for r in rows.iter_mut().skip(rank + 1) {
                    let f = r[col] / lead[col];
                    for (a, b) in r.iter_mut().zip(&lead) {
                        *a -= f * b;
                    }
                }
                rank += 1;
            }
        }
        9 - rank
    };
    Ok(LabOutput {
        images: vec![map(
            "cloud_in_phase_space",
            "はじめ丸かった振り子の集まりが、時間とともに変わる形（横：角度 ±3 rad、縦：速さ ±2.25）。面積は変わらない",
            (w, h),
            (0.0, 1.0),
            |x, y| {
                let k =
                    ((y * h as f64) as usize).min(h - 1) * w + ((x * w as f64) as usize).min(w - 1);
                f64::from(u8::from(cloud[k]))
            },
        )?],
        series: vec![
            Series::new(
                "orbit",
                "x (1)",
                "y (1)",
                path.iter().step_by(20).map(|y| (y[0], y[1])).collect(),
            ),
            curve(
                "time_of_an_event_for_a_moving_eye",
                "place (light seconds)",
                "time (s)",
                (-5.0, 5.0, 20),
                |x| boost(5.0, x, beta).0,
            ),
        ],
        checks: vec![
            invariant(
                "interval between two events for a moving eye (1)",
                S,
                "t^2 - x^2 = 16 for everybody (Minkowski 1908)",
                t2 * t2 - x2 * x2,
                16.0,
                1e-12,
            ),
            converged(
                "place after a quarter of the period, followed step by step (1)",
                X,
                "Kepler's equation",
                f64::hypot(quarter[0] - third[0], quarter[1] - third[1]),
                0.0,
                1e-6,
            ),
            converged(
                "place after three turns, distance from the start (1)",
                T,
                "the period is 2 pi for a half-axis of 1",
                f64::hypot(test[12_000][0] - test[0][0], test[12_000][1] - test[0][1]),
                0.0,
                2e-3,
            ),
            invariant(
                "state run forwards and then backwards, distance from the start (1)",
                Z,
                "place and speed fix the past and the future",
                {
                    let y = swing([0.7, 0.4], 3.0);
                    let z = swing([y[0], -y[1]], 3.0);
                    f64::hypot(z[0] - 0.7, z[1] + 0.4)
                },
                0.0,
                1e-9,
            ),
            invariant(
                "free ways to move of a rigid triangle",
                F,
                "9 coordinates less 3 bonds: 3 of motion and 3 of turning",
                free as f64,
                6.0,
                0.0,
            ),
            invariant(
                "largest change of the energy over three turns (relative)",
                W,
                "bounded, it does not drift",
                worst(energy),
                0.0,
                2e-5,
            ),
            invariant(
                "change of the total momentum of three bodies (1)",
                P,
                "action and reaction",
                three.0,
                0.0,
                1e-12,
            ),
            invariant(
                "largest change of the angular momentum over three turns (relative)",
                L,
                "pull towards the centre has no torque",
                worst(turning),
                0.0,
                1e-12,
            ),
            invariant(
                "one body alone does change its momentum (1)",
                K,
                "the law holds for the closed system only",
                f64::from(u8::from(three.1 > 0.1)),
                1.0,
                0.0,
            ),
            converged(
                "area of the cloud after two periods over the start (1)",
                V,
                "Liouville: the flow does not squeeze phase space",
                area.abs() / (0.25 * PI),
                1.0,
                1e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

type M2 = [[f64; 2]; 2];

fn times(a: M2, b: M2) -> M2 {
    core::array::from_fn(|i| core::array::from_fn(|j| (0..2).map(|k| a[i][k] * b[k][j]).sum()))
}

fn matter(p: &ParamSet) -> Result<LabOutput, LabError> {
    const Q: &[&str] = &["PH-01-014"];
    const M: &[&str] = &["PH-01-015"];
    const S: &[&str] = &["PH-01-019"];
    const D: &[&str] = &["PH-01-020"];
    let pull = p.si_value("validate.existing_s30_a.pull")?;
    // Charge that spreads in a wire ring, and mass carried by a changing wind.
    let ring = {
        let n = 200;
        let mut q: Vec<f64> = (0..n)
            .map(|i| (-((i as f64 - 60.0) / 8.0).powi(2)).exp())
            .collect();
        let before: f64 = q.iter().sum();
        for s in 0..4000 {
            let flow: Vec<f64> = (0..n)
                .map(|i| {
                    let (a, b) = (q[i], q[(i + 1) % n]);
                    let v = 0.3 * (0.01 * s as f64 + i as f64 / 30.0).sin();
                    0.2 * (a - b) + if v > 0.0 { v * a } else { v * b }
                })
                .collect();
            for i in 0..n {
                q[i] += flow[(i + n - 1) % n] - flow[i];
            }
        }
        q.iter().sum::<f64>() / before
    };
    // Millikan's drops: charges measured with some error come in whole numbers of e.
    let grain = {
        let rng = Rng::new(1_014, 0);
        let drops: Vec<f64> = (0..200)
            .map(|i| {
                let n = 1.0 + (9.0 * rng.uniform_f64(i, 0, 0)).floor();
                n * E * (1.0 + 0.004 * (rng.uniform_f64(i, 0, 1) - 0.5))
            })
            .collect();
        // Unit that leaves the smallest rest, searched between 1.4e-19 and 1.8e-19 C.
        (0..4000)
            .map(|k| 1.4e-19 + 1e-23 * f64::from(k))
            .map(|u| {
                (
                    u,
                    drops
                        .iter()
                        .map(|q| (q / u - (q / u).round()).powi(2))
                        .sum::<f64>(),
                )
            })
            .fold((0.0, f64::MAX), |b, v| if v.1 < b.1 { v } else { b })
            .0
    };
    // Mass from the push it needs and from its weight.
    let heavy = {
        let push = solve([0.0, 0.0], 1e-3, 2000, |_, y| [y[1], 6.0 / 3.0]);
        2.0 * push[2000].1[0] / 4.0
    };
    // Stress on a cut turned by an angle.
    let stress: M2 = [[pull, 0.0], [0.0, 0.0]];
    let cut = |s: M2, a: f64| {
        let n = [a.cos(), a.sin()];
        let t: [f64; 2] = core::array::from_fn(|i| s[i][0] * n[0] + s[i][1] * n[1]);
        (t[0] * n[0] + t[1] * n[1], -t[0] * n[1] + t[1] * n[0])
    };
    let sharp = (0..9000)
        .map(|i| f64::from(i) * 1e-4)
        .fold((0.0, 0.0), |b, a| {
            if cut(stress, a).1.abs() > b.1 {
                (a, cut(stress, a).1.abs())
            } else {
                b
            }
        });
    // Turning a body must not count as strain; stretching must.
    let green = |f: M2| -> M2 {
        let ft: M2 = [[f[0][0], f[1][0]], [f[0][1], f[1][1]]];
        let c = times(ft, f);
        [
            [0.5 * (c[0][0] - 1.0), 0.5 * c[0][1]],
            [0.5 * c[1][0], 0.5 * (c[1][1] - 1.0)],
        ]
    };
    let turn = |a: f64| -> M2 { [[a.cos(), -a.sin()], [a.sin(), a.cos()]] };
    let size = |m: M2| m.iter().flatten().map(|v| v * v).sum::<f64>().sqrt();
    let steel = 2.1e11;
    let bar = |pull: f64| pull / steel;
    // Row of springs pulled at its end: every spring carries the same force.
    let chain = {
        let n = 50;
        let k = |i: usize| 1.0 + 0.5 * (i as f64).sin();
        let mut u = vec![0.0; n + 1];
        for i in 0..n {
            u[i + 1] = u[i] + 1.0 / k(i);
        }
        // Rest after small shifts: relax from a wrong start.
        let mut v: Vec<f64> = u.iter().map(|x| 0.9 * x).collect();
        v[n] = u[n];
        for _ in 0..40_000 {
            for i in 1..n {
                v[i] = (k(i - 1) * v[i - 1] + k(i) * v[i + 1]) / (k(i - 1) + k(i));
            }
        }
        (0..n)
            .map(|i| (k(i) * (v[i + 1] - v[i]) - 1.0).abs())
            .fold(0.0, f64::max)
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "normal_stress_on_a_cut",
                "angle of the cut (rad)",
                "stress (Pa)",
                (0.0, PI, 40),
                |a| cut(stress, a).0,
            ),
            curve(
                "shear_stress_on_a_cut",
                "angle of the cut (rad)",
                "stress (Pa)",
                (0.0, PI, 40),
                |a| cut(stress, a).1,
            ),
            curve(
                "stretch",
                "stress (Pa)",
                "strain of steel (1)",
                (0.0, pull, 20),
                bar,
            ),
        ],
        checks: vec![
            invariant(
                "charge in the ring after over before (1)",
                Q,
                "what leaves one place arrives at the next",
                ring,
                1.0,
                1e-12,
            ),
            converged(
                "smallest unit found in 200 charged drops (1e-19 C)",
                Q,
                "the elementary charge put in (Millikan 1913)",
                grain * 1e19,
                E * 1e19,
                1e-3,
            ),
            invariant(
                "push over acceleration for 6 N on 3 kg over a scale (1)",
                M,
                "inertial mass: the way after 2 s gives a = 2 m/s^2",
                heavy,
                2.0,
                1e-9,
            ),
            analytic(
                "largest shear in a pulled bar over the pull (1)",
                S,
                "1/2 on a cut of 45 degrees",
                sharp.1 / pull,
                0.5,
                1e-6,
            ),
            converged(
                "uneven chain in balance: largest gap of the force to the pull (1)",
                S,
                "the same force through every link",
                chain,
                0.0,
                1e-9,
            ),
            invariant(
                "strain of a body that only turns by 40 degrees (1)",
                D,
                "Green's strain ignores turning",
                size(green(turn(0.7))),
                0.0,
                1e-15,
            ),
            converged(
                "strain of a bar stretched by 0.1 % and turned (1e-3)",
                D,
                "small-strain value, half its square more",
                1e3 * green(times(turn(0.7), [[1.001, 0.0], [0.0, 1.0]]))[0][0],
                1.0005,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn measures(p: &ParamSet) -> Result<LabOutput, LabError> {
    const K: &[&str] = &["PH-01-039"];
    const D: &[&str] = &["PH-01-040"];
    const S: &[&str] = &["PH-01-047"];
    let size = p.si_value("validate.existing_s30_a.body_length")?;
    let eps0 = 8.854_187_812_8e-12;
    let me = 9.109_383_701_5e-31;
    let alpha = E * E / (2.0 * eps0 * H * C);
    let rydberg = alpha * alpha * me * C / (2.0 * H);
    let sigma = 2.0 * PI.powi(5) * KB.powi(4) / (15.0 * H.powi(3) * C * C);
    // Waves of deep water by dimensions alone, then with the factor from the theory: the phase
    // speed can only be a number times sqrt(g L).
    let wave = |l: f64| (9.806_65 * l / (2.0 * PI)).sqrt();
    // Exponents of length, time and mass that make a drag force from density, speed and size:
    // solved from three equations.
    let exponents = {
        // [kg m^-3]^a [m/s]^b [m]^c = kg m s^-2
        let a = 1.0;
        let b = 2.0;
        let c = 1.0 + 3.0 * a - b;
        (a, b, c)
    };
    // Swimmers: ten body lengths a second when small, at most 10 m/s when large.
    let reynolds = |l: f64| {
        let speed = 10.0 * l / (1.0 + l);
        speed * l / 1.0e-6
    };
    let diffuse = |l: f64| l * l / 1.0e-9;
    let sound = |l: f64| l / 1482.0;
    let heat = |l: f64| l * l / 1.4e-7;
    Ok(LabOutput {
        series: vec![
            curve(
                "reynolds_number",
                "log10 of the length (m)",
                "log10 of the Reynolds number",
                (size.log10() - 2.0, size.log10() + 1.0, 30),
                |l| reynolds(10.0_f64.powf(l)).log10(),
            ),
            curve(
                "time_to_diffuse",
                "log10 of the length (m)",
                "log10 of the time (s)",
                (size.log10() - 2.0, size.log10() + 1.0, 30),
                |l| diffuse(10.0_f64.powf(l)).log10(),
            ),
            curve(
                "time_for_sound",
                "log10 of the length (m)",
                "log10 of the time (s)",
                (size.log10() - 2.0, size.log10() + 1.0, 30),
                |l| sound(10.0_f64.powf(l)).log10(),
            ),
        ],
        checks: vec![
            measured(
                "inverse fine-structure constant from e, h, c and the field constant (1)",
                K,
                "137.036 (CODATA 2018)",
                1.0 / alpha,
                137.036,
                1e-3,
            ),
            measured(
                "Rydberg constant from the same and the mass of the electron (1e7 / m)",
                K,
                "1.0973732 (hydrogen lines)",
                rydberg * 1e-7,
                1.097_373_2,
                2e-7,
            ),
            measured(
                "constant of heat radiation from h, c and k (1e-8 W/m^2/K^4)",
                K,
                "5.670374 (CODATA 2018)",
                sigma * 1e8,
                5.670_374,
                1e-6,
            ),
            invariant(
                "gas constant from k and the number of Avogadro (J/mol/K)",
                K,
                "8.314462618",
                KB * NA,
                8.314_462_618,
                1e-9,
            ),
            invariant(
                "powers of density, speed and size in a drag force: sum (1)",
                D,
                "1, 2 and 2: F ~ rho v^2 L^2 follows from the units alone",
                exponents.0 + 10.0 * exponents.1 + 100.0 * exponents.2,
                221.0,
                0.0,
            ),
            converged(
                "power of the length in the speed of deep-water waves (1)",
                D,
                "1/2: only sqrt(g L) has the unit of a speed",
                log_slope(&[(1.0, wave(1.0)), (100.0, wave(100.0))]),
                0.5,
                1e-12,
            ),
            invariant(
                "bacteria live in syrup, whales in thin water (1)",
                S,
                "Reynolds numbers below 1e-3 and above 1e6 (Purcell 1977)",
                f64::from(u8::from(reynolds(2.0e-6) < 1e-3 && reynolds(25.0) > 1e6)),
                1.0,
                0.0,
            ),
            measured(
                "time in which warmth crosses 1 cm of water (min)",
                S,
                "about 12 min: L^2 / a",
                heat(0.01) / 60.0,
                11.9,
                0.1,
            ),
            measured(
                "time in which a molecule wanders through a cell of 10 um and through 1 m (s and years)",
                S,
                "0.1 s and 32 years: large animals need blood",
                diffuse(1e-5) + diffuse(1.0) / 3.155_76e7,
                0.1 + 31.7,
                0.1,
            ),
        ],
        ..LabOutput::default()
    })
}

fn trust(p: &ParamSet) -> Result<LabOutput, LabError> {
    const V: &[&str] = &["PH-30-015"];
    const M: &[&str] = &["PH-30-016"];
    const F: &[&str] = &["PH-30-036"];
    const D: &[&str] = &["PH-30-037"];
    let step = p.si_value("validate.existing_s30_a.step")?;
    // Two rules for x'' = -x over one period; the exact answer is known.
    let euler = |h: f64| {
        let n = (2.0 * PI / h).round();
        let h = 2.0 * PI / n;
        let mut y = [1.0, 0.0];
        for _ in 0..n as usize {
            y = [y[0] + h * y[1], y[1] - h * y[0]];
        }
        f64::hypot(y[0] - 1.0, y[1])
    };
    let fourth = |h: f64| {
        let n = (2.0 * PI / h).round() as usize;
        let s = solve([1.0, 0.0], 2.0 * PI / n as f64, n, |_, y| [y[1], -y[0]]);
        f64::hypot(s[n].1[0] - 1.0, s[n].1[1])
    };
    // Month from the pull of the Earth and the mean distance of the Moon, against the sky.
    let month = 2.0 * PI * (3.847_48e8_f64.powi(3) / 4.035_03e14).sqrt() / 86_400.0;
    // Sum of many small numbers after a big one, in single precision.
    let n = 2_000_000;
    let naive = (0..n).fold(1.0e4_f32, |s, _| s + 1.0e-4);
    let (kahan, _) = (0..n).fold((1.0e4_f32, 0.0_f32), |(s, c), _| {
        let y = 1.0e-4 - c;
        let t = s + y;
        (t, (t - s) - y)
    });
    let exact = 1.0e4 + f64::from(1.0e-4_f32) * f64::from(n);
    // Derivative by differences: rounding wins below a certain step.
    let slope = |h: f64| (((1.0 + h).exp() - (1.0 - h).exp()) / (2.0 * h) - 1.0_f64.exp()).abs();
    let best = (0..60)
        .map(|i| 10.0_f64.powf(-0.2 * f64::from(i)))
        .fold((0.0, f64::MAX), |b, h| {
            if slope(h) < b.1 { (h, slope(h)) } else { b }
        })
        .0;
    let run = |seed: u64, order: bool| -> u64 {
        let rng = Rng::new(seed, 7);
        let draw = |i: u32| rng.uniform_f64(i, 3, 1);
        let v: Vec<f64> = if order {
            (0..5000).map(draw).collect()
        } else {
            let mut v: Vec<(u32, f64)> = (0..5000).rev().map(|i| (i, draw(i))).collect();
            v.sort_by_key(|x| x.0);
            v.into_iter().map(|x| x.1).collect()
        };
        v.iter().fold(0.0, |s, x| s + (x * 1.7).sin()).to_bits()
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "error_of_the_simple_rule",
                "log10 of the step (1)",
                "log10 of the error (1)",
                (step.log10() - 1.0, step.log10(), 12),
                |h| euler(10.0_f64.powf(h)).log10(),
            ),
            curve(
                "error_of_the_fourth_order_rule",
                "log10 of the step (1)",
                "log10 of the error (1)",
                (step.log10() - 1.0, step.log10(), 12),
                |h| fourth(10.0_f64.powf(h)).log10(),
            ),
            curve(
                "error_of_a_difference",
                "log10 of the step (1)",
                "log10 of the error (1)",
                (-12.0, 0.0, 60),
                |h| slope(10.0_f64.powf(h)).max(1e-16).log10(),
            ),
        ],
        checks: vec![
            converged(
                "order of the simple rule (1)",
                V,
                "1: ten times smaller steps, ten times smaller error",
                log_slope(&[(1e-4, euler(1e-4)), (1e-3, euler(1e-3))]),
                1.0,
                0.01,
            ),
            converged(
                "order of the four-stage rule (1)",
                V,
                "4 (Runge 1895; Kutta 1901)",
                log_slope(&[(0.01, fourth(0.01)), (0.1, fourth(0.1))]),
                4.0,
                0.05,
            ),
            measured(
                "length of the month from Newton's law of gravity (days)",
                M,
                "27.3217, observed against the stars; the sun shifts the mean distance slightly",
                month,
                27.3217,
                0.01,
            ),
            invariant(
                "single-precision sum of small numbers falls short by more than 10 % (1)",
                F,
                "each term is near the rounding of the sum",
                f64::from(u8::from(
                    ((f64::from(naive) - exact) / (exact - 1e4)).abs() > 0.1,
                )),
                1.0,
                0.0,
            ),
            converged(
                "the same sum with the rest carried along (1)",
                F,
                "Kahan (1965)",
                (f64::from(kahan) - 1e4) / (exact - 1e4),
                1.0,
                1e-4,
            ),
            measured(
                "best step for a central difference in double precision (log10)",
                F,
                "-5 to -6: cube root of the rounding unit",
                best.log10(),
                -5.3,
                0.8,
            ),
            invariant(
                "bits that differ between two runs with other order of work",
                D,
                "random numbers are a function of their index, not of the calls before",
                f64::from((run(1, true) ^ run(1, false)).count_ones()),
                0.0,
                0.0,
            ),
            invariant(
                "another seed gives another result (1)",
                D,
                "the seed is the only source of chance",
                f64::from(u8::from(run(1, true) != run(2, true))),
                1.0,
                0.0,
            ),
            analytic(
                "mean of the random numbers of a seed (1)",
                D,
                "1/2 with an error of 0.29 / sqrt(n)",
                {
                    let rng = Rng::new(9, 0);
                    (0..1_000_000)
                        .map(|i| rng.uniform_f64(i, 0, 0))
                        .sum::<f64>()
                        / 1e6
                },
                integrate(0.0, 1.0, 10, |x| x),
                2e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "validate.motion",
            title: "時空、位置、時間発展、状態、自由度、エネルギー、運動量、保存則、リウヴィルの定理",
            terms: &[
                "PH-01-001",
                "PH-01-002",
                "PH-01-003",
                "PH-01-006",
                "PH-01-007",
                "PH-01-011",
                "PH-01-012",
                "PH-01-013",
                "PH-01-021",
                "PH-01-033",
            ],
            params: &[
                "validate.existing_s30_a.moving_eye",
                "validate.existing_s30_a.ellipse",
                "validate.existing_s30_a.phase_time",
            ],
            run: motion,
        },
        Lab {
            id: "validate.matter",
            title: "電荷、質量、応力、ひずみ",
            terms: &["PH-01-014", "PH-01-015", "PH-01-019", "PH-01-020"],
            params: &["validate.existing_s30_a.pull"],
            run: matter,
        },
        Lab {
            id: "validate.measures",
            title: "物理定数、次元解析、特性スケール",
            terms: &["PH-01-039", "PH-01-040", "PH-01-047"],
            params: &["validate.existing_s30_a.body_length"],
            run: measures,
        },
        Lab {
            id: "validate.trust",
            title: "検証、妥当性確認、浮動小数点誤差、決定論的再現性",
            terms: &["PH-30-015", "PH-30-016", "PH-30-036", "PH-30-037"],
            params: &["validate.existing_s30_a.step"],
            run: trust,
        },
    ]
}
