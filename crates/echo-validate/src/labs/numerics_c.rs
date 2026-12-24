//! Labs of T-0416: the methods behind the simulations, tested on problems with known answers.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::quick::{
    analytic, converged, curve, integrate, invariant, log_slope, map, measured, rk4, root,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

fn normal(rng: &Rng, i: u32, j: u32, d: u32) -> f64 {
    let (a, b) = (
        rng.uniform_f64(i, j, d).max(1e-300),
        rng.uniform_f64(i, j, d + 1),
    );
    (-2.0 * a.ln()).sqrt() * (2.0 * PI * b).cos()
}

/// Burgers flow u_t + (u^2/2)_x = (nu u_x)_x on a ring of `n` cells from u = sin(2 pi x), with a
/// Smagorinsky viscosity (cs h)^2 |u_x|. Returns the energy at 16 times up to t = 0.5.
fn burgers(n: usize, cs: f64, nu: f64) -> (Vec<(f64, f64)>, Vec<f64>) {
    let h = 1.0 / n as f64;
    let mut u: Vec<f64> = (0..n)
        .map(|i| (2.0 * PI * (i as f64 + 0.5) * h).sin())
        .collect();
    let slope = |u: &[f64]| -> Vec<f64> {
        let flux: Vec<f64> = (0..n)
            .map(|i| {
                let (a, b) = (u[i], u[(i + 1) % n]);
                let s = (b - a) / h;
                // This split conserves the energy of the resolved flow without viscosity.
                (a * a + a * b + b * b) / 6.0 - (nu + (cs * h).powi(2) * s.abs()) * s
            })
            .collect();
        (0..n)
            .map(|i| (flux[(i + n - 1) % n] - flux[i]) / h)
            .collect()
    };
    let energy = |u: &[f64]| 0.5 * u.iter().map(|v| v * v).sum::<f64>() * h;
    let steps = 16 * (n.max(64) / 4);
    let dt = 0.5 / steps as f64;
    let mut log = vec![(0.0, energy(&u))];
    for s in 1..=steps {
        let add = |u: &[f64], k: &[f64], f: f64| -> Vec<f64> {
            u.iter().zip(k).map(|(a, b)| a + f * b).collect()
        };
        let k1 = slope(&u);
        let k2 = slope(&add(&u, &k1, 0.5 * dt));
        let k3 = slope(&add(&u, &k2, 0.5 * dt));
        let k4 = slope(&add(&u, &k3, dt));
        for i in 0..n {
            u[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        if s % (steps / 16) == 0 {
            log.push((s as f64 * dt, energy(&u)));
        }
    }
    (log, u)
}

fn subgrid(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-30-029"];
    let cs = p.si_value("validate.numerics_c.subgrid_constant")?;
    let (fine, _) = burgers(2048, 0.0, 1e-4);
    let (bare, rough) = burgers(64, 0.0, 1e-4);
    let (closed, smooth) = burgers(64, cs, 1e-4);
    let (tuned, _) = burgers(64, 0.4, 1e-4);
    let last = |v: &[(f64, f64)]| v[v.len() - 1].1;
    let (ideal, _) = burgers(64, 0.0, 0.0);
    // Exact flow without viscosity: values travel straight until they run into the front at 1/2.
    let wave = |x: f64| (2.0 * PI * x).sin();
    let first = root(0.0, 0.25, |x| x + 0.5 * wave(x) - 0.5)?;
    let exact = integrate(0.0, first, 20_000, |x| {
        wave(x).powi(2) * (1.0 + PI * (2.0 * PI * x).cos())
    });
    let flow = |name: &str, u: &[f64]| {
        Series::new(
            name,
            "position (1)",
            "velocity (1)",
            u.iter()
                .enumerate()
                .map(|(i, v)| ((i as f64 + 0.5) / u.len() as f64, *v))
                .collect(),
        )
    };
    Ok(LabOutput {
        series: vec![
            Series::new("energy_reference", "time (1)", "energy (1)", fine.clone()),
            Series::new(
                "energy_without_model",
                "time (1)",
                "energy (1)",
                bare.clone(),
            ),
            Series::new("energy_with_model", "time (1)", "energy (1)", closed),
            flow("flow_without_model", &rough),
            flow("flow_with_model", &smooth),
        ],
        checks: vec![
            converged(
                "energy of the coarse grid with the model, over the fine grid (1)",
                T,
                "2048 cells resolve the front, 64 do not",
                last(&tuned) / last(&fine),
                1.0,
                0.05,
            ),
            converged(
                "energy of the fine grid (1)",
                T,
                "exact flow with a front, by characteristics",
                last(&fine),
                exact,
                2e-3,
            ),
            invariant(
                "energy kept by the coarse grid without viscosity and model (1)",
                T,
                "nothing takes the energy to unresolved scales: all of 1/4 stays, wrongly",
                last(&ideal),
                0.25,
                1e-3,
            ),
            invariant(
                "total momentum with the model (1)",
                T,
                "the model moves momentum, it does not create it",
                smooth.iter().sum::<f64>() / 64.0,
                0.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Pulse running into a layer that damps it, with a hard wall behind. Returns the peak that
/// comes back over the peak sent.
fn echo(exponent: f64, cells: usize) -> f64 {
    let n = 2000;
    let start = n - cells;
    let sigma = |i: f64| {
        let d = (i - start as f64) / cells as f64;
        if d > 0.0 {
            // Quadratic profile whose integral over the way in and out is the exponent.
            1.5 * exponent / cells as f64 * d * d
        } else {
            0.0
        }
    };
    // Pressure and velocity on a staggered grid, both damped alike: no impedance step.
    let c = 0.5;
    let (mut pr, mut v) = (vec![0.0_f64; n + 1], vec![0.0_f64; n + 1]);
    let pulse = |x: f64| (-((x - 1000.0) / 25.0).powi(2)).exp();
    for i in 0..=n {
        pr[i] = pulse(i as f64);
        v[i] = pulse(i as f64 + 0.5 + 0.5 * c);
    }
    let mut back = 0.0_f64;
    for s in 0..((2.0 * 1000.0 + 300.0) / c) as usize {
        for i in 0..n {
            let g = 0.5 * sigma(i as f64 + 0.5) * c;
            v[i] = (v[i] * (1.0 - g) - c * (pr[i + 1] - pr[i])) / (1.0 + g);
        }
        for i in 1..n {
            let g = 0.5 * sigma(i as f64) * c;
            pr[i] = (pr[i] * (1.0 - g) - c * (v[i] - v[i - 1])) / (1.0 + g);
        }
        pr[n] = 0.0;
        // Watch a point the outgoing pulse has passed long ago.
        if s as f64 * c > 900.0 {
            back = back.max(pr[1300].abs());
        }
    }
    back
}

fn boundary(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-30-030"];
    let exponent = p.si_value("validate.numerics_c.sponge_strength")?;
    Ok(LabOutput {
        series: vec![
            curve(
                "echo_over_strength",
                "damping exponent (1)",
                "share of the pulse that comes back (1)",
                (0.0, exponent, 8),
                |e| echo(e, 200),
            ),
            curve(
                "echo_over_thickness",
                "cells in the layer",
                "share of the pulse that comes back (1)",
                (10.0, 200.0, 8),
                |n| echo(exponent, n as usize),
            ),
        ],
        checks: vec![
            converged(
                "echo of a hard wall (1)",
                T,
                "without a layer all of the pulse returns",
                echo(0.0, 200),
                1.0,
                0.01,
            ),
            converged(
                "echo of a layer with the exponent 3 (1)",
                T,
                "exp(-3): the absorbing layer without a step of impedance",
                echo(3.0, 200),
                (-3.0_f64).exp(),
                2e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Function of Ishigami and Homma (1990) with a = 7, b = 0.1 on (-pi, pi)^3.
fn ishigami(x: [f64; 3]) -> f64 {
    x[0].sin() + 7.0 * x[1].sin().powi(2) + 0.1 * x[2].powi(4) * x[0].sin()
}

fn random(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-30-031"];
    const S: &[&str] = &["PH-30-034"];
    let n = p.si_value("validate.numerics_c.samples")? as u32;
    let rng = Rng::new(30_031, 0);
    let circle = |n: u32, run: u32| {
        let hit = (0..n)
            .filter(|i| f64::hypot(rng.uniform_f64(*i, run, 0), rng.uniform_f64(*i, run, 1)) < 1.0)
            .count();
        4.0 * hit as f64 / f64::from(n)
    };
    let error = |n: u32| {
        let s: f64 = (0..200).map(|r| (circle(n, r) - PI).powi(2)).sum();
        (s / 200.0).sqrt()
    };
    // First-order shares of the variance (Saltelli's two-matrix estimator).
    let shares = |n: u32| -> [f64; 3] {
        let x =
            |i: u32, m: u32| [0, 1, 2].map(|d| PI * (2.0 * rng.uniform_f64(i, 1000 + m, d) - 1.0));
        let (mut sum, mut square, mut part) = (0.0, 0.0, [0.0; 3]);
        for i in 0..n {
            let (a, b) = (x(i, 0), x(i, 1));
            let (fa, fb) = (ishigami(a), ishigami(b));
            sum += fa;
            square += fa * fa;
            for (d, s) in part.iter_mut().enumerate() {
                let mut c = a;
                c[d] = b[d];
                *s += fb * (ishigami(c) - fa);
            }
        }
        let n = f64::from(n);
        let var = square / n - (sum / n).powi(2);
        part.map(|s| s / n / var)
    };
    let found = shares(200_000);
    // Exact values from the variance of the conditional means.
    let v1 = 0.5 * (1.0 + 0.1 * PI.powi(4) / 5.0).powi(2);
    let v2 = 49.0 / 8.0;
    let all = v1 + v2 + 0.01 * PI.powi(8) * 8.0 / 225.0;
    let steep = |h: f64| {
        let f = |x: f64| ishigami([x, 0.3, 1.0]);
        ((f(0.7 + h) - f(0.7 - h)) / (2.0 * h) - 1.1 * 0.7_f64.cos()).abs()
    };
    let mine = shares(n);
    Ok(LabOutput {
        series: vec![
            Series::new(
                "estimate_of_pi",
                "log10 of the number of points",
                "estimate (1)",
                (1..=20)
                    .map(|k| {
                        let m = (f64::from(n) * f64::from(k) / 20.0).max(1.0);
                        (m.log10(), circle(m as u32, 0))
                    })
                    .collect(),
            ),
            Series::new(
                "shares_of_the_variance",
                "input",
                "share explained alone (1)",
                (0..3).map(|i| (i as f64 + 1.0, mine[i])).collect(),
            ),
        ],
        checks: vec![
            converged(
                "pi from 400000 points (1)",
                M,
                "4 pi/4; standard error 0.0026",
                circle(400_000, 7),
                PI,
                0.0104,
            ),
            converged(
                "power of the number of points in the error (1)",
                M,
                "-1/2",
                log_slope(&[(100.0, error(100)), (6400.0, error(6400))]),
                -0.5,
                0.05,
            ),
            converged(
                "share of the first input in the variance (1)",
                S,
                "0.3139 (Ishigami and Homma 1990)",
                found[0],
                v1 / all,
                0.015,
            ),
            converged(
                "share of the second input in the variance (1)",
                S,
                "0.4424",
                found[1],
                v2 / all,
                0.015,
            ),
            converged(
                "order of the central difference (1)",
                S,
                "second order against the exact derivative",
                log_slope(&[(1e-3, steep(1e-3)), (1e-1, steep(1e-1))]),
                2.0,
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Weather in three numbers (Lorenz 1963).
fn lorenz(_: f64, y: &[f64; 3]) -> [f64; 3] {
    [
        10.0 * (y[1] - y[0]),
        y[0] * (28.0 - y[2]) - y[1],
        y[0] * y[1] - 8.0 / 3.0 * y[2],
    ]
}

fn step(y: [f64; 3], n: usize) -> [f64; 3] {
    (0..n).fold(y, |y, _| rk4(0.0, y, 0.01, &lorenz))
}

fn ensemble(p: &ParamSet) -> Result<LabOutput, LabError> {
    const E: &[&str] = &["PH-30-033"];
    const A: &[&str] = &["PH-30-032"];
    let spread = p.si_value("validate.numerics_c.spread")?;
    let error = p.si_value("validate.numerics_c.observation_error")?;
    let rng = Rng::new(30_032, 0);
    let start = step([1.0, 1.0, 20.0], 2000);
    // Forecast ensemble: how fast do nearby states part?
    let cloud = |spread: f64, times: usize| -> Vec<(f64, f64)> {
        let mut m: Vec<[f64; 3]> = (0..64)
            .map(|i| core::array::from_fn(|d| start[d] + spread * normal(&rng, i, 0, 2 * d as u32)))
            .collect();
        (0..=times)
            .map(|t| {
                if t > 0 {
                    m.iter_mut().for_each(|y| *y = step(*y, 25));
                }
                let mean: [f64; 3] =
                    core::array::from_fn(|d| m.iter().map(|y| y[d]).sum::<f64>() / 64.0);
                let var = m
                    .iter()
                    .map(|y| (0..3).map(|d| (y[d] - mean[d]).powi(2)).sum::<f64>())
                    .sum::<f64>()
                    / 64.0;
                (0.25 * t as f64, var.sqrt())
            })
            .collect()
    };
    // Growth rate from pairs along a long run (Benettin et al. 1980).
    let growth = {
        let mut a = start;
        let mut b = [a[0] + 1e-8, a[1], a[2]];
        let mut sum = 0.0;
        let n = 20_000;
        for _ in 0..n {
            a = step(a, 5);
            b = step(b, 5);
            let d = (0..3).map(|k| (b[k] - a[k]).powi(2)).sum::<f64>().sqrt();
            sum += (d / 1e-8).ln();
            b = core::array::from_fn(|k| a[k] + (b[k] - a[k]) * 1e-8 / d);
        }
        sum / (f64::from(n) * 0.05)
    };
    // Ensemble Kalman filter: x, y, z observed every 0.25 with noise.
    let filter = |error: f64, cycles: u32| -> (Vec<(f64, f64)>, f64) {
        let mut truth = start;
        let count = 40;
        let mut m: Vec<[f64; 3]> = (0..count)
            .map(|i| {
                core::array::from_fn(|d| {
                    5.0 * normal(&rng, i, 1, 2 * d as u32) + if d == 2 { 25.0 } else { 0.0 }
                })
            })
            .collect();
        let (mut log, mut sum) = (Vec::new(), 0.0);
        for t in 1..=cycles {
            truth = step(truth, 25);
            m.iter_mut().for_each(|y| *y = step(*y, 25));
            // One number after the other: each update is a division, not a matrix inverse.
            for d in 0..3 {
                let seen = truth[d] + error * normal(&rng, t, 2, 2 * d as u32);
                let mean: [f64; 3] = core::array::from_fn(|k| {
                    m.iter().map(|y| y[k]).sum::<f64>() / f64::from(count)
                });
                let cov: [f64; 3] = core::array::from_fn(|k| {
                    1.05 * m
                        .iter()
                        .map(|y| (y[k] - mean[k]) * (y[d] - mean[d]))
                        .sum::<f64>()
                        / f64::from(count - 1)
                });
                let gain = cov.map(|c| c / (cov[d] + error * error));
                for (i, y) in m.iter_mut().enumerate() {
                    let noisy = seen + error * normal(&rng, i as u32, 100 + t, 2 * d as u32);
                    let miss = noisy - y[d];
                    for k in 0..3 {
                        y[k] += gain[k] * miss;
                    }
                }
            }
            let off = (0..3)
                .map(|k| {
                    let mean = m.iter().map(|y| y[k]).sum::<f64>() / f64::from(count);
                    (mean - truth[k]).powi(2)
                })
                .sum::<f64>()
                / 3.0;
            log.push((0.25 * f64::from(t), off.sqrt()));
            if t > 20 {
                sum += off;
            }
        }
        (log, (sum / f64::from(cycles - 20)).sqrt())
    };
    let (track, _) = filter(error, 200);
    let (_, off) = filter(2.0_f64.sqrt(), 400);
    // Random walk with noise q seen with noise r: variance after many updates.
    let (q, r) = (0.5, 2.0);
    let mut v = 100.0;
    for _ in 0..200 {
        let f = v + q;
        v = f * r / (f + r);
    }
    Ok(LabOutput {
        series: vec![
            Series::new(
                "spread_of_forecasts",
                "time (1)",
                "spread (1)",
                cloud(spread, 40),
            ),
            Series::new(
                "assimilation_error",
                "time (1)",
                "error of the state (1)",
                track,
            ),
        ],
        checks: vec![
            converged(
                "growth rate of small differences (1)",
                E,
                "largest Lyapunov exponent 0.9056 (Sprott 2003)",
                growth,
                0.9056,
                0.02,
            ),
            converged(
                "spread after 100 time units over that of the climate (1)",
                E,
                "forgets its start: sum of the variances 62.8 + 81.0 + 74.3 (reference run)",
                {
                    let far = cloud(1.0, 160);
                    far[100..].iter().map(|v| v.1).sum::<f64>() / 61.0 / 14.76
                },
                1.0,
                0.07,
            ),
            analytic(
                "variance of the filtered random walk (1)",
                A,
                "Kalman: positive root of v^2 + q v - q r = 0",
                v,
                0.5 * (-q + (q * q + 4.0 * q * r).sqrt()),
                1e-10,
            ),
            measured(
                "error of the assimilated state, noise variance 2 (1)",
                A,
                "0.6-0.8 in published twin experiments with this setting (unverified)",
                off,
                0.7,
                0.12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Period of a pendulum over its small-swing value, by the arithmetic-geometric mean.
fn period(swing: f64) -> f64 {
    let (mut a, mut g) = (1.0, (0.5 * swing).cos());
    for _ in 0..30 {
        (a, g) = (0.5 * (a + g), (a * g).sqrt());
    }
    1.0 / a
}

/// Polynomial through the values at `n` Chebyshev points of (0, 2.5), barycentric form.
fn surrogate(n: usize) -> impl Fn(f64) -> f64 {
    let nodes: Vec<(f64, f64, f64)> = (0..n)
        .map(|k| {
            let a = PI * (2.0 * k as f64 + 1.0) / (2.0 * n as f64);
            let x = 1.25 * (1.0 + a.cos());
            let w = a.sin() * if k % 2 == 0 { 1.0 } else { -1.0 };
            (x, w, period(x))
        })
        .collect();
    move |x| {
        let (mut top, mut low) = (0.0, 0.0);
        for (xk, w, f) in &nodes {
            if (x - xk).abs() < 1e-14 {
                return *f;
            }
            top += w * f / (x - xk);
            low += w / (x - xk);
        }
        top / low
    }
}

fn cheap(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-30-035"];
    let points = p.si_value("validate.numerics_c.training_points")? as usize;
    let worst = |n: usize, lo: f64, hi: f64| {
        let s = surrogate(n);
        (0..=200)
            .map(|i| lo + (hi - lo) * f64::from(i) / 200.0)
            .map(|x| (s(x) / period(x) - 1.0).abs())
            .fold(0.0, f64::max)
    };
    let s = surrogate(points);
    Ok(LabOutput {
        series: vec![
            curve(
                "error_of_the_surrogate",
                "swing (rad)",
                "relative error, log10 (1)",
                (0.0, 3.0, 61),
                |x| (s(x) / period(x) - 1.0).abs().max(1e-16).log10(),
            ),
            curve(
                "error_over_points",
                "training points",
                "largest relative error, log10 (1)",
                (3.0, 14.0, 12),
                |n| worst(n.round() as usize, 0.0, 2.5).log10(),
            ),
        ],
        checks: vec![
            analytic(
                "period at a swing of 90 degrees over the small swing (1)",
                T,
                "elliptic integral: 1.18034",
                2.0 / PI
                    * integrate(0.0, 0.5 * PI, 2000, |a| {
                        1.0 / (1.0 - 0.5 * a.sin().powi(2)).sqrt()
                    }),
                period(0.5 * PI),
                1e-9,
            ),
            converged(
                "largest error with 12 training points (1)",
                T,
                "between the points of training",
                worst(12, 0.0, 2.5),
                0.0,
                1e-5,
            ),
            invariant(
                "error outside over inside the trained range is above one hundred (1)",
                T,
                "extrapolation has to be flagged",
                (worst(12, 2.8, 3.0) / worst(12, 0.0, 2.5)).min(100.0),
                100.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Height of a test landscape in 0..1.
fn land(x: f64, y: f64) -> f64 {
    let mut h = 0.0;
    for (k, a) in [(3.0, 0.5), (7.0, 0.25), (17.0, 0.12), (41.0, 0.06)] {
        h += a * (k * x + 1.3 * k).sin() * (k * y + 0.7 * k).cos();
    }
    h
}

/// Splits the square as long as its cells look larger than `limit` from below the picture.
/// Returns the cells (x, y, size, mean height).
fn split(distance: f64, limit: f64) -> Vec<[f64; 4]> {
    const FINE: usize = 128;
    let mean = |x: f64, y: f64, s: f64| {
        let n = (s * FINE as f64).round() as usize;
        let mut sum = 0.0;
        for j in 0..n {
            for i in 0..n {
                let at = |v: f64, k: usize| v + (k as f64 + 0.5) / FINE as f64;
                sum += land(at(x, i), at(y, j));
            }
        }
        sum / (n * n) as f64
    };
    let mut todo = vec![[0.0, 0.0, 1.0]];
    let mut cells = Vec::new();
    while let Some([x, y, s]) = todo.pop() {
        let near = (0.5 - 0.5_f64.clamp(x, x + s)).abs();
        if s * FINE as f64 > 1.5 && s / f64::hypot(distance + y, near) > limit {
            let h = 0.5 * s;
            todo.extend([[x, y, h], [x + h, y, h], [x, y + h, h], [x + h, y + h, h]]);
        } else {
            cells.push([x, y, s, mean(x, y, s)]);
        }
    }
    cells
}

fn detail(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-30-038"];
    const R: &[&str] = &["PH-30-039"];
    let distance = p.si_value("validate.numerics_c.view_distance")?;
    let load = p.si_value("validate.numerics_c.load")?;
    let cells = split(distance, 0.05);
    let total = |c: &[[f64; 4]]| c.iter().map(|c| c[2] * c[2] * c[3]).sum::<f64>();
    let whole = total(&split(distance, 0.0));
    let widest = cells
        .iter()
        .filter(|c| c[2] > 1.0 / 128.0 + 1e-9)
        .map(|c| {
            // The nearest of 17 x 17 points of the cell.
            let near = (0..289)
                .map(|k| {
                    let at = |k: i32| c[2] * f64::from(k) / 16.0;
                    f64::hypot(distance + c[1] + at(k / 17), c[0] + at(k % 17) - 0.5)
                })
                .fold(f64::INFINITY, f64::min);
            c[2] / near
        })
        .fold(0.0, f64::max);
    // Three periodic jobs, the shorter period first; time counts in small ticks.
    let run = |load: f64| -> u32 {
        let periods = [100_u32, 150, 350];
        let costs = periods.map(|t| (f64::from(t) * load / 3.0).round() as u32);
        let mut left = [0_u32; 3];
        let mut late = 0;
        for t in 0..2100 {
            for k in 0..3 {
                if t % periods[k] == 0 {
                    late += u32::from(left[k] > 0);
                    left[k] = costs[k];
                }
            }
            if let Some(k) = left.iter().position(|v| *v > 0) {
                left[k] -= 1;
            }
        }
        late
    };
    let bound = 3.0 * (2.0_f64.powf(1.0 / 3.0) - 1.0);
    let safe = (0..=20)
        .map(|i| run(bound * f64::from(i) / 20.0))
        .sum::<u32>();
    Ok(LabOutput {
        images: vec![map(
            "levels_of_detail",
            "地形の高さ（-0.9 から 0.9）を、下にいる観察者から見て同じ大きさに見える細かさで表したもの",
            (256, 256),
            (-0.9, 0.9),
            |x, y| {
                cells
                    .iter()
                    .find(|c| x >= c[0] && x < c[0] + c[2] && y >= c[1] && y < c[1] + c[2])
                    .map_or(0.0, |c| c[3])
            },
        )?],
        series: vec![
            curve(
                "cells_over_distance",
                "distance (1)",
                "number of cells",
                (0.5 * distance, 3.0 * distance, 12),
                |d| split(d, 0.05).len() as f64,
            ),
            curve(
                "late_jobs",
                "load (1)",
                "missed deadlines",
                (0.6 * load, 1.4 * load, 40),
                |l| f64::from(run(l)),
            ),
        ],
        checks: vec![
            invariant(
                "mean height with levels minus full detail (1)",
                D,
                "a coarse cell keeps the content of its parts",
                total(&cells) - whole,
                0.0,
                1e-12,
            ),
            invariant(
                "largest cell seen, above the limit by (1)",
                D,
                "no cell looks larger than 0.05 of its distance",
                (widest - 0.05).max(0.0),
                0.0,
                2e-3,
            ),
            invariant(
                "missed deadlines below the load 0.78 (1)",
                R,
                "Liu and Layland (1973): 3 (2^(1/3) - 1) is always safe",
                f64::from(safe),
                0.0,
                0.0,
            ),
            invariant(
                "missed deadlines above the load 1 (1)",
                R,
                "more work than time",
                f64::from(run(1.1).min(1)),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Sum of a list, cut in blocks of fixed size that `threads` workers share. The blocks are added
/// in their order, so the number of workers cannot change a single bit.
fn shared_sum(v: &[f64], threads: usize) -> f64 {
    let blocks: Vec<&[f64]> = v.chunks(1000).collect();
    let mut sums = vec![0.0; blocks.len()];
    let each = blocks.len().div_ceil(threads);
    std::thread::scope(|s| {
        for (out, work) in sums.chunks_mut(each).zip(blocks.chunks(each)) {
            s.spawn(move || {
                for (o, b) in out.iter_mut().zip(work) {
                    *o = b.iter().sum();
                }
            });
        }
    });
    sums.iter().sum()
}

fn parallel(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-30-040"];
    let share = p.si_value("validate.numerics_c.parallel_share")?;
    let rng = Rng::new(30_040, 0);
    let v: Vec<f64> = (0..100_000)
        .map(|i| (rng.uniform_f64(i, 0, 0) - 0.5) * 10.0_f64.powf(12.0 * rng.uniform_f64(i, 0, 1)))
        .collect();
    let one = shared_sum(&v, 1);
    let differ = [2, 3, 5, 8, 16]
        .iter()
        .filter(|n| shared_sum(&v, **n).to_bits() != one.to_bits())
        .count();
    // Adding what each of 7 workers finds is not the same sum: rounding depends on the cut.
    let naive: f64 = v
        .chunks(v.len().div_ceil(7))
        .map(|c| c.iter().sum::<f64>())
        .sum();
    // Speed-up of 1000 equal tasks handed out to workers, with a serial part before.
    let gain = |workers: f64, share: f64| {
        let tasks = 1000.0;
        let rounds = (tasks / workers).ceil();
        1.0 / ((1.0 - share) + share * rounds / tasks)
    };
    Ok(LabOutput {
        series: vec![curve(
            "speed_up",
            "log2 of the number of workers",
            "times faster (1)",
            (0.0, 10.0, 21),
            |k| gain(2.0_f64.powf(k).round(), share),
        )],
        checks: vec![
            invariant(
                "worker counts that change the sum",
                T,
                "fixed blocks, fixed order: bit for bit the same",
                differ as f64,
                0.0,
                0.0,
            ),
            invariant(
                "sums that depend on the cut differ in their bits (1)",
                T,
                "addition of rounded numbers is not associative",
                f64::from(u8::from(naive.to_bits() != one.to_bits())),
                1.0,
                0.0,
            ),
            analytic(
                "speed-up on 100 workers with 95 % parallel work (1)",
                T,
                "Amdahl (1967): 1 / (0.05 + 0.95 / 100)",
                gain(100.0, 0.95),
                1.0 / (0.05 + 0.95 / 100.0),
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "validate.subgrid",
            title: "サブグリッドモデル",
            terms: &["PH-30-029"],
            params: &["validate.numerics_c.subgrid_constant"],
            run: subgrid,
        },
        Lab {
            id: "validate.absorbing_boundary",
            title: "吸収境界条件",
            terms: &["PH-30-030"],
            params: &["validate.numerics_c.sponge_strength"],
            run: boundary,
        },
        Lab {
            id: "validate.monte_carlo",
            title: "モンテカルロ法と感度解析",
            terms: &["PH-30-031", "PH-30-034"],
            params: &["validate.numerics_c.samples"],
            run: random,
        },
        Lab {
            id: "validate.assimilation",
            title: "アンサンブル計算とデータ同化",
            terms: &["PH-30-032", "PH-30-033"],
            params: &[
                "validate.numerics_c.spread",
                "validate.numerics_c.observation_error",
            ],
            run: ensemble,
        },
        Lab {
            id: "validate.surrogate",
            title: "代理モデル",
            terms: &["PH-30-035"],
            params: &["validate.numerics_c.training_points"],
            run: cheap,
        },
        Lab {
            id: "validate.budget",
            title: "詳細度制御とリアルタイム制約",
            terms: &["PH-30-038", "PH-30-039"],
            params: &[
                "validate.numerics_c.view_distance",
                "validate.numerics_c.load",
            ],
            run: detail,
        },
        Lab {
            id: "validate.parallel",
            title: "並列計算",
            terms: &["PH-30-040"],
            params: &["validate.numerics_c.parallel_share"],
            run: parallel,
        },
    ]
}
