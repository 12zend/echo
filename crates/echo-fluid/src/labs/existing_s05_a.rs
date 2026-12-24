//! Labs of T-0423: channel flow, wakes, a model of turbulence, vortices, the layer at a wall,
//! fast gas and collapsing bubbles.

use core::f64::consts::PI;
use std::sync::OnceLock;

use echo_core::rng::Rng;
use echo_core::units::Quantity as Q;
use echo_lab::quick::{
    analytic, converged, curve, fail, integrate, invariant, log_slope, map, measured,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::compressible as gas;
use crate::dispersed::bubble;
use crate::incompressible::{Grid, Solver};
use crate::wake::{blasius, vorticity};

/// Flow between two walls 1 m apart, pushed by the acceleration `push`; kinematic viscosity
/// 0.1 m^2/s. Returns the speeds from wall to wall, the largest divergence and the wall drag.
fn channel(push: f64, ny: usize, seconds: f64) -> Result<(Vec<f64>, f64, f64), LabError> {
    let h = 1.0 / ny as f64;
    let grid = Grid::new(
        [4, ny, 1],
        [Q::new(h), Q::new(h), Q::new(1.0)],
        [true, false, true],
    )
    .map_err(fail)?;
    let mut s = Solver::new(grid, Q::new(1000.0), Q::new(0.1));
    s.set_body_acceleration([Q::new(push), Q::new(0.0), Q::new(0.0)]);
    let dt = 0.2 * h * h / 0.1;
    let mut worst = 0.0_f64;
    for _ in 0..(seconds / dt) as usize {
        worst = worst.max(s.step(Q::new(dt)).map_err(fail)?.max_divergence.value());
    }
    let u = (0..ny)
        .map(|j| s.face_velocity(0, [0, j, 0]).value())
        .collect();
    let drag = [
        crate::incompressible::Side::Low,
        crate::incompressible::Side::High,
    ]
    .map(|side| s.domain_wall_force(1, side)[0].value());
    Ok((u, worst, drag[0] + drag[1]))
}

fn flowing(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-05-001"];
    const L: &[&str] = &["PH-05-002"];
    const I: &[&str] = &["PH-05-013"];
    let push = p.si_value("fluid.existing_s05_a.channel_push")?;
    let (u, _, _) = channel(push, 20, 6.0)?;
    let (test, divergence, drag) = channel(0.8, 20, 6.0)?;
    let exact = |y: f64| 0.8 / 0.2 * y * (1.0 - y);
    let worst = test
        .iter()
        .enumerate()
        .map(|(j, v)| (v - exact((j as f64 + 0.5) / 20.0)).abs())
        .fold(0.0, f64::max);
    Ok(LabOutput {
        series: vec![Series::new(
            "speed_across_the_channel",
            "place (m)",
            "speed (m/s)",
            u.iter()
                .enumerate()
                .map(|(j, v)| ((j as f64 + 0.5) / 20.0, *v))
                .collect(),
        )],
        checks: vec![
            converged(
                "largest gap to the parabola of laminar flow (m/s)",
                L,
                "G y (H - y) / (2 nu), 1 m/s in the middle",
                worst,
                0.0,
                6e-3,
            ),
            converged(
                "force of the walls on the water over the push (1)",
                M,
                "steady flow: the forces cancel",
                -drag / (1000.0 * 0.8 * 0.2),
                1.0,
                6e-3,
            ),
            invariant(
                "largest divergence of the flow (1/s)",
                I,
                "volume is conserved in every cell",
                divergence,
                0.0,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Flow past a cylinder by a lattice gas of nine speeds (only the stress part of the imbalance is kept, Latt and Chopard 2006).
struct Wake {
    /// Vorticity times diameter over speed, on `w` x `h` nodes.
    curl: Vec<f64>,
    /// Sideways speed at a point two diameters behind, over the stream, at every tenth step.
    probe: Vec<f64>,
    /// Mean speed along the axis behind the cylinder over the stream, per diameter tenth.
    axis: Vec<f64>,
}

const W: usize = 200;
const H: usize = 80;
const D: f64 = 10.0;
const STREAM: f64 = 0.1;

fn wake(reynolds: f64, steps: usize) -> Wake {
    const C: [[i32; 2]; 9] = [
        [0, 0],
        [1, 0],
        [0, 1],
        [-1, 0],
        [0, -1],
        [1, 1],
        [-1, 1],
        [-1, -1],
        [1, -1],
    ];
    const BACK: [usize; 9] = [0, 3, 4, 1, 2, 7, 8, 5, 6];
    let weight = |k: usize| {
        if k == 0 {
            4.0 / 9.0
        } else if k < 5 {
            1.0 / 9.0
        } else {
            1.0 / 36.0
        }
    };
    let rest = |k: usize, rho: f64, u: f64, v: f64| {
        let e = f64::from(C[k][0]) * u + f64::from(C[k][1]) * v;
        weight(k) * rho * (1.0 + 3.0 * e + 4.5 * e * e - 1.5 * (u * u + v * v))
    };
    let nu = STREAM * D / reynolds;
    let plus = 1.0 / (3.0 * nu + 0.5);
    let (cx, cy) = (40.0, 39.7);
    let solid: Vec<bool> = (0..W * H)
        .map(|k| f64::hypot((k % W) as f64 - cx, (k / W) as f64 - cy) < 0.5 * D)
        .collect();
    let mut f: Vec<[f64; 9]> = (0..W * H)
        .map(|_| core::array::from_fn(|k| rest(k, 1.0, STREAM, 0.0)))
        .collect();
    let mut next = f.clone();
    let mut speed = vec![[0.0; 2]; W * H];
    let mut probe = Vec::new();
    let mut axis = vec![0.0; 100];
    let mut count = 0.0;
    for s in 0..steps {
        for k in 0..W * H {
            if solid[k] {
                continue;
            }
            let g = f[k];
            let rho: f64 = g.iter().sum();
            let u = (g[1] - g[3] + g[5] - g[6] - g[7] + g[8]) / rho;
            let v = (g[2] - g[4] + g[5] + g[6] - g[7] - g[8]) / rho;
            speed[k] = [u, v];
            let q: [f64; 9] = core::array::from_fn(|i| rest(i, rho, u, v));
            let (x, y) = ((k % W) as i32, (k / W) as i32);
            // Stress of the imbalance.
            let mut t = [0.0; 3];
            for i in 0..9 {
                let (a, b, d) = (f64::from(C[i][0]), f64::from(C[i][1]), g[i] - q[i]);
                t = [t[0] + a * a * d, t[1] + b * b * d, t[2] + a * b * d];
            }
            for i in 0..9 {
                let b = BACK[i];
                let (cx, cy) = (f64::from(C[i][0]), f64::from(C[i][1]));
                let keep = 4.5
                    * weight(i)
                    * ((cx * cx - 1.0 / 3.0) * t[0]
                        + (cy * cy - 1.0 / 3.0) * t[1]
                        + 2.0 * cx * cy * t[2]);
                let out = q[i] + (1.0 - plus) * keep;
                let nx = x + C[i][0];
                if nx < 0 || nx >= W as i32 {
                    continue;
                }
                let ny = (y + C[i][1]).rem_euclid(H as i32);
                let m = ny as usize * W + nx as usize;
                if solid[m] {
                    next[k][b] = out;
                } else {
                    next[m][i] = out;
                }
            }
        }
        for y in 0..H {
            // Even stream comes in on the left, leaves unchanged on the right.
            next[y * W] = core::array::from_fn(|i| rest(i, 1.0, STREAM, 0.0));
            next[y * W + W - 1] = next[y * W + W - 2];
        }
        core::mem::swap(&mut f, &mut next);
        if s % 10 == 0 {
            probe.push(speed[40 * W + 60][1] / STREAM);
        }
        if s > steps / 2 {
            count += 1.0;
            for (i, a) in axis.iter_mut().enumerate() {
                *a += speed[40 * W + 46 + i][0] / STREAM;
            }
        }
    }
    axis.iter_mut().for_each(|a| *a /= count);
    let curl = (0..W * H)
        .map(|k| {
            let (x, y) = (k % W, k / W);
            if x == 0 || x == W - 1 || y == 0 || y == H - 1 || solid[k] {
                return 0.0;
            }
            let d = speed[k + 1][1] - speed[k - 1][1] - speed[k + W][0] + speed[k - W][0];
            0.5 * d * D / STREAM
        })
        .collect();
    Wake { curl, probe, axis }
}

/// Swings per step of the sideways speed, from its rises through zero in the second half.
fn swings(probe: &[f64]) -> f64 {
    let v = &probe[probe.len() / 2..];
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let rises: Vec<f64> = (1..v.len())
        .filter(|i| v[i - 1] < mean && v[*i] >= mean)
        .map(|i| i as f64 - (v[i] - mean) / (v[i] - v[i - 1]))
        .collect();
    if rises.len() < 2 {
        return 0.0;
    }
    (rises.len() - 1) as f64 / (rises[rises.len() - 1] - rises[0]) / 10.0
}

fn wakes(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-05-009"];
    const B: &[&str] = &["PH-05-010"];
    const K: &[&str] = &["PH-05-011"];
    let re = p.si_value("fluid.existing_s05_a.reynolds")?;
    // The two reference flows do not depend on the parameters: computed once per process.
    static FIXED: OnceLock<[Wake; 2]> = OnceLock::new();
    let [test, calm] = FIXED.get_or_init(|| [wake(100.0, 14_000), wake(30.0, 8000)]);
    let here = wake(re, 11_000);
    let size = |w: &Wake| {
        let v = &w.probe[w.probe.len() / 2..];
        v.iter().copied().fold(f64::MIN, f64::max) - v.iter().copied().fold(f64::MAX, f64::min)
    };
    // Length of the bubble of returning water behind the cylinder, from its rear.
    let bubble = calm.axis.iter().position(|u| *u > 0.0).unwrap_or(0) as f64 / D + 0.1;
    Ok(LabOutput {
        images: vec![LabImage::false_color(
            "vortex_street",
            "円柱の後ろの渦度（直径／流速で割った値、-3 から 3）。流れは左から右",
            W,
            H,
            &(0..W * H)
                .map(|k| here.curl[(H - 1 - k / W) * W + k % W])
                .collect::<Vec<_>>(),
            (-3.0, 3.0),
        )?],
        series: vec![
            Series::new(
                "sideways_speed_behind",
                "time (diameters travelled)",
                "speed over the stream (1)",
                here.probe
                    .iter()
                    .enumerate()
                    .step_by(4)
                    .map(|(i, v)| (10.0 * i as f64 * STREAM / D, *v))
                    .collect(),
            ),
            Series::new(
                "speed_on_the_axis",
                "distance behind the cylinder (diameters)",
                "mean speed over the stream (1)",
                here.axis
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (0.1 * (i as f64 + 1.0), *v))
                    .collect(),
            ),
        ],
        checks: vec![
            measured(
                "swings per diameter travelled at Reynolds number 100 (1)",
                K,
                "Strouhal number 0.164 in open water (Williamson 1996); 1/8 of the width is blocked here, which raises it by about a tenth",
                swings(&test.probe) * D / STREAM,
                0.180,
                0.015,
            ),
            invariant(
                "swing of the wake at Reynolds number 30 (1)",
                S,
                "steady: vortices are only shed above about 47",
                size(calm),
                0.0,
                1e-3,
            ),
            measured(
                "length of the closed wake at Reynolds number 30 (diameters)",
                S,
                "1.5-1.6 in open water (Coutanceau and Bouard 1977, unverified)",
                bubble,
                1.5,
                0.25,
            ),
            invariant(
                "speed on the axis 1 and 9 diameters behind: the gap closes (1)",
                B,
                "the wake takes up momentum from the stream",
                f64::from(u8::from(test.axis[9] < 0.3 && test.axis[90] > 0.55)),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn cascade(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-05-003"];
    let nu = p.si_value("fluid.existing_s05_a.shell_viscosity")?;
    const N: usize = 18;
    // Shell model of the turbulent cascade (L'vov et al. 1998, "Sabra"): one complex speed per
    // octave, exchange of energy with neighbours and next neighbours only.
    let run = |nu: f64, time: f64| -> ([f64; N], f64, f64) {
        let k: [f64; N] = core::array::from_fn(|i| 0.125 * 2.0_f64.powi(i as i32));
        let rng = Rng::new(5_003, 0);
        let mut u: [[f64; 2]; N] = core::array::from_fn(|i| {
            let a = 2.0 * PI * rng.uniform_f64(i as u32, 0, 0);
            let s = 0.5 * k[i].powf(-1.0 / 3.0);
            [s * a.cos(), s * a.sin()]
        });
        let push = [0.05, 0.03];
        let get = |u: &[[f64; 2]; N], i: i32| {
            if (0..N as i32).contains(&i) {
                u[i as usize]
            } else {
                [0.0; 2]
            }
        };
        let conj = |a: [f64; 2]| [a[0], -a[1]];
        let mul = |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
        let rate = |u: &[[f64; 2]; N]| -> [[f64; 2]; N] {
            core::array::from_fn(|n| {
                let i = n as i32;
                let a = mul(conj(get(u, i + 1)), get(u, i + 2));
                let b = mul(conj(get(u, i - 1)), get(u, i + 1));
                let c = mul(get(u, i - 2), get(u, i - 1));
                // i (k_{n+1} a - k_n b / 2 + k_{n-1} c / 2), which conserves energy.
                let s: [f64; 2] = core::array::from_fn(|q| {
                    2.0 * k[n] * a[q] - 0.5 * k[n] * b[q] + 0.25 * k[n] * c[q]
                });
                let f = if n == 0 { push } else { [0.0; 2] };
                [-s[1] + f[0], s[0] + f[1]]
            })
        };
        let dt = 2e-4;
        let steps = (time / dt) as usize;
        let mut mean = [0.0; N];
        let (mut fed, mut lost) = (0.0, 0.0);
        let damp: [f64; N] = core::array::from_fn(|n| (-nu * k[n] * k[n] * dt).exp());
        let mut old = rate(&u);
        for s in 0..steps {
            let now = rate(&u);
            for n in 0..N {
                for q in 0..2 {
                    // Friction exactly, the rest by the second-order rule of Adams and Bashforth.
                    u[n][q] =
                        damp[n] * (u[n][q] + dt * (1.5 * now[n][q] - 0.5 * damp[n] * old[n][q]));
                }
            }
            old = now;
            if s > steps / 4 {
                fed += u[0][0] * push[0] + u[0][1] * push[1];
                for n in 0..N {
                    let e = u[n][0] * u[n][0] + u[n][1] * u[n][1];
                    mean[n] += e;
                    lost += nu * k[n] * k[n] * e;
                }
            }
        }
        let m = (steps - steps / 4 - 1) as f64;
        (mean.map(|e| e / m), fed / m, lost / m)
    };
    let (seen, _, _) = run(nu, 40.0);
    static FIXED: OnceLock<([f64; N], f64, f64)> = OnceLock::new();
    let (test, fed, lost) = *FIXED.get_or_init(|| run(1e-5, 160.0));
    let k = |n: usize| 0.125 * 2.0_f64.powi(n as i32);
    // Least-squares slope of the energy density over the middle octaves.
    let points: Vec<(f64, f64)> = (3..11)
        .map(|n| (k(n).ln(), (test[n] / k(n)).ln()))
        .collect();
    let m = points.len() as f64;
    let (sx, sy) = points
        .iter()
        .fold((0.0, 0.0), |s, q| (s.0 + q.0 / m, s.1 + q.1 / m));
    let slope = points.iter().map(|q| (q.0 - sx) * (q.1 - sy)).sum::<f64>()
        / points.iter().map(|q| (q.0 - sx).powi(2)).sum::<f64>();
    Ok(LabOutput {
        series: vec![Series::new(
            "energy_spectrum",
            "log10 of the wavenumber (1)",
            "log10 of the energy density (1)",
            (0..N)
                .map(|n| (k(n).log10(), (seen[n] / k(n)).max(1e-30).log10()))
                .collect(),
        )],
        checks: vec![
            measured(
                "slope of the energy spectrum between feeding and friction (1)",
                T,
                "-5/3 (Kolmogorov 1941), -1.72 with intermittency; tidal channel of Grant et al. 1962",
                slope,
                -1.70,
                0.08,
            ),
            converged(
                "energy lost to friction over energy fed in (1)",
                T,
                "steady cascade, averaged over 120 time units",
                lost / fed,
                1.0,
                0.12,
            ),
        ],
        warnings: vec![
            "渦の大きさごとに 1 つの速さだけを持つ簡単な模型で、流れの形は出ない".into(),
        ],
        ..LabOutput::default()
    })
}

fn swirl(p: &ParamSet) -> Result<LabOutput, LabError> {
    const V: &[&str] = &["PH-05-005"];
    const C: &[&str] = &["PH-05-006"];
    let time = p.si_value("fluid.existing_s05_a.swirl_time")?;
    let speed = |r: f64| {
        vorticity::lamb_oseen_azimuthal_velocity(Q::new(r.max(1e-9)), Q::new(2.0 * PI), Q::new(1.0))
            .value()
    };
    let spin =
        |r: f64| vorticity::lamb_oseen_vorticity(Q::new(r), Q::new(2.0 * PI), Q::new(1.0)).value();
    // Two halves of dyed water rolled up by the vortex.
    let picture = map(
        "rolled_up_dye",
        "左右で色を分けた水を渦が巻き込んだ様子（0 と 1、境目はぼかし）。一辺は渦の芯の 8 倍",
        (256, 256),
        (0.0, 1.0),
        |x, y| {
            let (u, v) = (8.0 * (x - 0.5), 8.0 * (y - 0.5));
            let r = f64::hypot(u, v).max(1e-6);
            let a = v.atan2(u) - speed(r) / r * time;
            0.5 + 0.5 * (r * a.cos() / 0.15).tanh()
        },
    )?;
    // Vorticity spreads like heat: the core grows as sqrt(4 nu t).
    let spread = {
        let (n, h) = (400, 0.02);
        let mut w: Vec<f64> = (0..n).map(|i| spin((f64::from(i) + 0.5) * h)).collect();
        let dt = 0.2 * h * h;
        for _ in 0..(0.25 / dt) as usize {
            let old = w.clone();
            for i in 0..n as usize {
                let r = i as f64 * h;
                let inner = if i == 0 {
                    0.0
                } else {
                    r * (old[i] - old[i - 1])
                };
                let outer = if i == n as usize - 1 {
                    0.0
                } else {
                    (r + h) * (old[i + 1] - old[i])
                };
                w[i] += dt * (outer - inner) / ((r + 0.5 * h) * h * h);
            }
        }
        w[0]
    };
    // After t = 1/4 with nu = 1 the core is sqrt(1 + 1) wide.
    let wide =
        vorticity::lamb_oseen_vorticity(Q::new(0.01), Q::new(2.0 * PI), Q::new(2.0_f64.sqrt()))
            .value();
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "speed_of_the_vortex",
                "distance (core radii)",
                "speed (1)",
                (0.01, 5.0, 60),
                speed,
            ),
            curve(
                "turns",
                "distance (core radii)",
                "turns made (1)",
                (0.05, 4.0, 50),
                |r| speed(r) / r * time / (2.0 * PI),
            ),
        ],
        checks: vec![
            analytic(
                "vorticity inside three core radii over the circulation there (1)",
                C,
                "Stokes: the integral of the vorticity is the flow around the edge",
                integrate(0.0, 3.0, 20_000, |r| 2.0 * PI * r * spin(r))
                    / (2.0 * PI * 3.0 * speed(3.0)),
                1.0,
                1e-6,
            ),
            converged(
                "vorticity in the middle after spreading (1)",
                C,
                "a wider vortex of the same kind: core sqrt(r0^2 + 4 nu t)",
                spread,
                wide,
                5e-3,
            ),
            converged(
                "power of the distance in the speed far out (1)",
                V,
                "-1: free vortex",
                log_slope(&[(5.0, speed(5.0)), (10.0, speed(10.0))]),
                -1.0,
                1e-6,
            ),
            converged(
                "distance of the fastest water (core radii)",
                V,
                "1.1209 (Lamb and Oseen)",
                (0..20_000)
                    .map(|i| 1e-4 * f64::from(i) + 0.1)
                    .fold(
                        (0.0, 0.0),
                        |b: (f64, f64), r| if speed(r) > b.1 { (r, speed(r)) } else { b },
                    )
                    .0,
                1.1209,
                2e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

fn wall_layer(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-05-008"];
    let speed = p.si_value("fluid.existing_s05_a.plate_speed")?;
    let profile = blasius::solve(10.0, 4000);
    let edge = profile.eta_at_ratio(0.99).unwrap_or(f64::NAN);
    let nu = 1.5e-5;
    let thick = |x: f64, u: f64| edge * (nu * x / u).sqrt();
    // Friction from the loss of momentum in the layer: integral of f' (1 - f').
    let loss = profile
        .eta
        .windows(2)
        .zip(profile.fp.windows(2))
        .map(|(e, f)| {
            let g = |v: f64| v * (1.0 - v);
            0.5 * (g(f[0]) + g(f[1])) * (e[1] - e[0])
        })
        .sum::<f64>();
    Ok(LabOutput {
        series: vec![
            curve(
                "layer_thickness",
                "distance from the front edge (m)",
                "thickness (m)",
                (0.0, 1.0, 40),
                |x| thick(x, speed),
            ),
            Series::new(
                "speed_near_the_plate",
                "distance from the plate, 0.5 m behind the edge (m)",
                "speed (m/s)",
                profile
                    .eta
                    .iter()
                    .zip(&profile.fp)
                    .step_by(50)
                    .map(|(e, f)| (e * (nu * 0.5 / speed).sqrt(), f * speed))
                    .collect(),
            ),
        ],
        checks: vec![
            converged(
                "slope of the speed at the wall (1)",
                T,
                "0.33206 (Blasius 1908; Howarth 1938)",
                profile.fpp[0],
                0.332_06,
                1e-5,
            ),
            converged(
                "momentum lost in the layer over twice the slope at the wall (1)",
                T,
                "momentum balance (von Karman): both routes give the friction",
                loss / (2.0 * profile.fpp[0]),
                1.0,
                1e-3,
            ),
            measured(
                "thickness of the layer in units of sqrt(nu x / U) (1)",
                T,
                "4.91-5.0 (Nikuradse 1942, unverified)",
                edge,
                4.91,
                0.03,
            ),
        ],
        ..LabOutput::default()
    })
}

fn fast(p: &ParamSet) -> Result<LabOutput, LabError> {
    const C: &[&str] = &["PH-05-012"];
    const N: &[&str] = &["PH-05-014"];
    const S: &[&str] = &["PH-05-015"];
    const X: &[&str] = &["PH-05-016"];
    let mach = p.si_value("fluid.existing_s05_a.mach")?;
    let ratio = p.si_value("fluid.existing_s05_a.throat")?;
    let air = gas::IdealGas::new(Q::new(1.4), Q::new(287.05)).map_err(fail)?;
    // Thin diamond of 5 degrees half angle: shock at the nose, fan at the shoulder.
    let turn = 5.0_f64.to_radians();
    let nose = gas::oblique_shock_from_deflection(
        &air,
        Q::new(mach),
        Q::new(turn),
        gas::ObliqueBranch::Weak,
    )
    .map_err(fail)?;
    let m2 = nose.mach2.value();
    let nu = |m: f64| {
        gas::prandtl_meyer(&air, Q::new(m))
            .map(|v| v.value())
            .map_err(fail)
    };
    let tail = gas::prandtl_meyer_expansion(&air, Q::new(m2), Q::new(2.0 * turn)).map_err(fail)?;
    let (start, m3) = (nu(m2)?, tail.mach2.value());
    let beta = nose.beta.value();
    let high = nose.density_ratio.value();
    let low = high * tail.density_ratio.value();
    // Density inside the fan at the angle `a` from the direction of the face behind the nose.
    let fan: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let d = 2.0 * turn * f64::from(i) / 60.0;
            let m = gas::mach_from_prandtl_meyer(&air, Q::new(start + d)).map(|v| v.value());
            let m = m.map_err(fail)?;
            let r = air
                .isentropic_density_ratio(Q::new(m2), Q::new(m))
                .map_err(fail)?
                .value();
            // Mach line: angle above the turned flow; the flow points up by turn - d.
            Ok(((1.0 / m).asin() + turn - d, high * r))
        })
        .collect::<Result<_, LabError>>()?;
    let density = |x: f64, y: f64| -> f64 {
        // Nose at (0.15, 0), shoulder at 0.35 further, y from 0 to 0.8.
        let (u, half) = (x - 0.15, 0.35);
        let body = if u < 0.0 || u > 2.0 * half {
            0.0
        } else {
            (half - (u - half).abs()) * turn.tan()
        };
        if y < body {
            return 0.0;
        }
        if u <= 0.0 || y > u * beta.tan() {
            return 1.0;
        }
        let (dx, dy) = (u - half, y - half * turn.tan());
        let a = dy.atan2(dx);
        if dx < 0.0 || a >= fan[0].0 {
            return high;
        }
        fan.windows(2)
            .find(|w| a <= w[0].0 && a > w[1].0)
            .map_or(low, |w| {
                w[0].1 + (w[1].1 - w[0].1) * (w[0].0 - a) / (w[0].0 - w[1].0)
            })
    };
    // Gas released from a tank: shock and expansion by the solver against the exact answer.
    let state = |r: f64, p: f64| gas::State1D::new(Q::new(r), Q::new(0.0), Q::new(p));
    let (left, right) = (state(1.2, 1.0e6), state(1.2, 1.0e5));
    let mut tube = gas::Solver1D::new(
        air,
        400,
        Q::new(1.0),
        right,
        gas::BoundaryCondition::Transmissive,
        gas::BoundaryCondition::Transmissive,
    )
    .map_err(fail)?;
    for i in 0..200 {
        tube.set_state(i, left).map_err(fail)?;
    }
    let end = 4e-4;
    let scheme = gas::Scheme::new(gas::Limiter::VanLeer, gas::TimeIntegrator::SspRk2);
    tube.run_to_time(Q::new(end), Q::new(0.45), &scheme)
        .map_err(fail)?;
    let exact = gas::exact_riemann(&air, left, right).map_err(fail)?;
    let place = |i: usize| (i as f64 + 0.5) / 400.0;
    let gap = (0..400)
        .map(|i| {
            let e = exact.sample(Q::new((place(i) - 0.5) / end)).density.value();
            (tube.state(i).density.value() - e).abs()
        })
        .sum::<f64>()
        / 400.0
        / 1.2;
    let fan_state = exact.sample(Q::new(-300.0));
    let entropy = |s: &gas::State1D| s.pressure.value() / s.density.value().powf(1.4);
    let jump = gas::normal_shock_ratios(&air, Q::new(2.0)).map_err(fail)?;
    let narrow = |a: f64| {
        gas::mach_from_area_ratio(&air, Q::new(a), gas::NozzleBranch::Supersonic)
            .map_or(f64::NAN, |m| m.value())
    };
    let choked = gas::choked_mass_flux(&air, Q::new(1.0e5), Q::new(288.15))
        .map_err(fail)?
        .value();
    let flux = |m: f64| {
        let t = 288.15 / (1.0 + 0.2 * m * m);
        let p = 1.0e5 * (t / 288.15).powf(3.5);
        p / (287.05 * t) * m * (1.4 * 287.05 * t).sqrt()
    };
    let most = (1..3000)
        .map(|i| flux(1e-3 * f64::from(i)))
        .fold(0.0, f64::max);
    Ok(LabOutput {
        images: vec![map(
            "diamond_in_fast_air",
            "超音速の流れ（左から右）の中のひし形の翼の上半分。空気の密度（前方を 1 として 0.6–1.5、物体は 0）",
            (256, 160),
            (0.6, 1.5),
            |x, y| density(1.2 * x, 0.75 * y),
        )?],
        series: vec![
            Series::new(
                "shock_tube",
                "place (m)",
                "density (kg/m^3)",
                (0..400)
                    .map(|i| (place(i), tube.state(i).density.value()))
                    .collect(),
            ),
            curve(
                "nozzle",
                "area over the throat (1)",
                "Mach number (1)",
                (1.001, ratio, 40),
                narrow,
            ),
        ],
        checks: vec![
            converged(
                "mean gap of the density between solver and exact answer (1)",
                C,
                "Riemann problem with a pressure ratio of 10",
                gap,
                0.0,
                0.02,
            ),
            analytic(
                "largest flow of gas through a square metre (kg/s)",
                N,
                "reached at the speed of sound: the throat is choked",
                most,
                choked,
                1e-5,
            ),
            measured(
                "Mach number behind a throat widened four times (1)",
                N,
                "2.94 (NACA Report 1135, table II)",
                narrow(4.0),
                2.94,
                0.005,
            ),
            measured(
                "pressure and density jump of a shock at Mach 2 (product)",
                S,
                "4.500 x 2.667 (NACA Report 1135)",
                jump.pressure_ratio.value() * jump.density_ratio.value(),
                12.0,
                0.01,
            ),
            invariant(
                "angle of the shock at the nose lies above the Mach angle (rad)",
                S,
                "a shock is faster than sound",
                (beta - (1.0 / mach).asin()).min(0.0),
                0.0,
                0.0,
            ),
            invariant(
                "entropy inside the expansion over that of the tank (1)",
                X,
                "smooth expansion loses nothing",
                entropy(&fan_state) / entropy(&left),
                1.0,
                1e-9,
            ),
            measured(
                "turning of air from Mach 1 to Mach 2 (degrees)",
                X,
                "26.38 (NACA Report 1135)",
                nu(2.0)?.to_degrees(),
                26.38,
                0.01,
            ),
            invariant(
                "Mach number behind the shoulder is above that before it (1)",
                X,
                "expansion speeds the gas up",
                f64::from(u8::from(m3 > m2)),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn bubbles(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-05-017"];
    let speed = p.si_value("fluid.existing_s05_a.water_speed")?;
    let number = |v: f64| {
        bubble::cavitation_number(Q::new(1.2e5), Q::new(2339.0), Q::new(998.0), Q::new(v))
            .map_or(f64::NAN, |s| s.value())
    };
    let model = bubble::BubbleModel {
        liquid_density: Q::new(998.0),
        surface_tension: Q::new(0.0),
        dynamic_viscosity: Q::new(0.0),
        internal_pressure: bubble::InternalPressure::Constant(Q::new(2339.0)),
    };
    let collapse = |pressure: f64| {
        let options = bubble::IntegrationOptions {
            max_step: Q::new(1e-7),
            tolerance: Q::new(1e-9),
            stop_radius: Q::new(1e-5),
        };
        bubble::integrate_bubble(
            bubble::BubbleState {
                radius: Q::new(1e-3),
                radius_rate: Q::new(0.0),
            },
            &model,
            |_| Q::new(pressure),
            Q::new(3e-3),
            &options,
        )
        .map_err(fail)
    };
    // Pressure behind the body: the water has slowed down again.
    let back = 1.2e5 + 0.3 * 0.5 * 998.0 * speed * speed;
    let here = collapse(back)?;
    let test = collapse(1.0e5)?;
    let last = |v: &[bubble::BubbleSample]| v.last().map_or(f64::NAN, |s| s.time.value());
    // Speed at half the radius from the energy of the water: all the work done has become motion.
    let half = test
        .iter()
        .find(|s| s.radius.value() < 5e-4)
        .map_or(f64::NAN, |s| -s.radius_rate.value());
    let round = {
        let r = test
            .iter()
            .find(|s| s.radius.value() < 5e-4)
            .map_or(f64::NAN, |s| s.radius.value());
        (2.0 / 3.0 * (1.0e5 - 2339.0) / 998.0 * ((1e-3 / r).powi(3) - 1.0)).sqrt()
    };
    Ok(LabOutput {
        series: vec![
            Series::new(
                "collapsing_bubble",
                "time (s)",
                "radius (m)",
                here.iter()
                    .step_by(here.len() / 300 + 1)
                    .map(|s| (s.time.value(), s.radius.value()))
                    .collect(),
            ),
            curve(
                "cavitation_number",
                "speed of the water (m/s)",
                "cavitation number (1)",
                (0.5 * speed, 1.5 * speed, 30),
                number,
            ),
        ],
        checks: vec![
            converged(
                "time to collapse of a 1 mm bubble (us)",
                T,
                "0.915 R sqrt(rho / dp) (Rayleigh 1917)",
                last(&test) * 1e6,
                0.914_68 * 1e-3 * (998.0 / (1.0e5 - 2339.0_f64)).sqrt() * 1e6,
                0.3,
            ),
            converged(
                "speed of the wall at half the radius (m/s)",
                T,
                "energy balance of the water",
                half,
                round,
                0.01,
            ),
            invariant(
                "a body with a lowest pressure of -1 cavitates at 20 but not at 5 m/s (1)",
                T,
                "vapour appears when the cavitation number falls below the suction",
                f64::from(u8::from(number(20.0) < 1.0 && number(5.0) > 1.0)),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "fluid.channel",
            title: "流体運動、層流、非圧縮性流れ",
            terms: &["PH-05-001", "PH-05-002", "PH-05-013"],
            params: &["fluid.existing_s05_a.channel_push"],
            run: flowing,
        },
        Lab {
            id: "fluid.wake",
            title: "剥離流れ、後流、カルマン渦列",
            terms: &["PH-05-009", "PH-05-010", "PH-05-011"],
            params: &["fluid.existing_s05_a.reynolds"],
            run: wakes,
        },
        Lab {
            id: "fluid.turbulence",
            title: "乱流（エネルギーの受け渡し）",
            terms: &["PH-05-003"],
            params: &["fluid.existing_s05_a.shell_viscosity"],
            run: cascade,
        },
        Lab {
            id: "fluid.vortex",
            title: "渦と渦度",
            terms: &["PH-05-005", "PH-05-006"],
            params: &["fluid.existing_s05_a.swirl_time"],
            run: swirl,
        },
        Lab {
            id: "fluid.boundary_layer",
            title: "境界層",
            terms: &["PH-05-008"],
            params: &["fluid.existing_s05_a.plate_speed"],
            run: wall_layer,
        },
        Lab {
            id: "fluid.fast_gas",
            title: "圧縮性流れ、音速流れ、衝撃波、膨張波",
            terms: &["PH-05-012", "PH-05-014", "PH-05-015", "PH-05-016"],
            params: &["fluid.existing_s05_a.mach", "fluid.existing_s05_a.throat"],
            run: fast,
        },
        Lab {
            id: "fluid.cavitation",
            title: "キャビテーション",
            terms: &["PH-05-017"],
            params: &["fluid.existing_s05_a.water_speed"],
            run: bubbles,
        },
    ]
}
