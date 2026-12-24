//! Labs of T-0400: order from local rules, separation, defects, renormalisation, cascades,
//! crowds and networks.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::quick::{
    analytic, converged, curve, integrate, invariant, log_slope, map, measured, root, solve,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

/// Alignment of particles that copy the mean heading of their neighbours (Vicsek et al. 1995);
/// each turns by a random angle of full width `noise` times 2 pi. Returns the order per step.
fn flock(noise: f64, steps: u32) -> Vec<f64> {
    let (n, side, speed) = (400_usize, 4.0_f64, 0.05);
    let rng = Rng::new(19_004, 0);
    let mut x: Vec<[f64; 3]> = (0..n as u32)
        .map(|i| {
            [
                side * rng.uniform_f64(i, 0, 0),
                side * rng.uniform_f64(i, 0, 1),
                2.0 * PI * rng.uniform_f64(i, 0, 2),
            ]
        })
        .collect();
    let mut order = Vec::new();
    for t in 1..=steps {
        let old = x.clone();
        for (i, p) in x.iter_mut().enumerate() {
            let (mut s, mut c) = (0.0, 0.0);
            for q in &old {
                let wrap = |d: f64| d - side * (d / side).round();
                let (dx, dy) = (wrap(q[0] - old[i][0]), wrap(q[1] - old[i][1]));
                if dx * dx + dy * dy < 1.0 {
                    s += q[2].sin();
                    c += q[2].cos();
                }
            }
            let a = s.atan2(c) + 2.0 * PI * noise * (rng.uniform_f64(i as u32, t, 3) - 0.5);
            *p = [
                (old[i][0] + speed * a.cos()).rem_euclid(side),
                (old[i][1] + speed * a.sin()).rem_euclid(side),
                a,
            ];
        }
        let (s, c) = x
            .iter()
            .fold((0.0, 0.0), |m, p| (m.0 + p[2].sin(), m.1 + p[2].cos()));
        order.push(f64::hypot(s, c) / n as f64);
    }
    order
}

/// Traffic by rule 184: a car moves when the cell ahead is free. Rows are time steps.
fn traffic(density: f64, cells: usize, steps: usize) -> (Vec<Vec<bool>>, f64) {
    let rng = Rng::new(19_005, 0);
    let mut row: Vec<bool> = (0..cells as u32)
        .map(|i| rng.uniform_f64(i, 0, 0) < density)
        .collect();
    let mut rows = Vec::new();
    for _ in 0..steps {
        rows.push(row.clone());
        row = (0..cells)
            .map(|i| {
                let (left, right) = (row[(i + cells - 1) % cells], row[(i + 1) % cells]);
                if row[i] { right } else { left }
            })
            .collect();
    }
    let moving = (0..cells)
        .filter(|&i| row[i] && !row[(i + 1) % cells])
        .count();
    (rows, moving as f64 / cells as f64)
}

fn emergence(p: &ParamSet) -> Result<LabOutput, LabError> {
    const O: &[&str] = &["PH-19-004"];
    const E: &[&str] = &["PH-19-005"];
    let noise = p.si_value("complex.networks.alignment_noise")?;
    let density = p.si_value("complex.networks.road_density")?;
    let order = flock(noise, 200);
    let steady = |o: &[f64]| o[100..].iter().sum::<f64>() / 100.0;
    let (rows, flow) = traffic(density, 2000, 1200);
    let cars = |r: &[bool]| r.iter().filter(|c| **c).count() as f64 / 2000.0;
    let (first, last) = (cars(&rows[0]), cars(&rows[1199]));
    Ok(LabOutput {
        images: vec![map(
            "traffic_jams",
            "道路（横、200 区画）と時刻（上へ 200 ステップ）。黄が車、紫が空き。渋滞（黄の筋）は車と逆向きに動きながら解ける",
            (200, 200),
            (0.0, 1.0),
            |x, y| {
                let (i, t) = ((x * 200.0) as usize, (y * 200.0) as usize);
                f64::from(u8::from(rows[t.min(199)][i.min(199)]))
            },
        )?],
        series: vec![
            Series::new(
                "order",
                "step",
                "share of the common heading (1)",
                order
                    .iter()
                    .enumerate()
                    .map(|(i, o)| (i as f64, *o))
                    .collect(),
            ),
            curve(
                "flow_of_cars",
                "density (1)",
                "flow (1)",
                (0.05, 0.95, 18),
                |d| traffic(d, 1000, 600).1,
            ),
        ],
        checks: vec![
            converged(
                "order of the flock with noise 0.2 (1)",
                O,
                "sin(pi noise) / (pi noise) when many neighbours are averaged",
                steady(&flock(0.2, 200)),
                (0.2 * PI).sin() / (0.2 * PI),
                0.02,
            ),
            invariant(
                "order of the flock with complete noise (1)",
                O,
                "random headings: mean resultant sqrt(pi / N) / 2",
                steady(&flock(1.0, 200)),
                (PI / 400.0).sqrt() / 2.0,
                0.012,
            ),
            converged(
                "flow of cars, a law of the whole road (1)",
                E,
                "min(density, 1 - density), exact for rule 184 (Fuks 1997)",
                flow,
                first.min(1.0 - first),
                0.012,
            ),
            invariant(
                "change of the number of cars (1)",
                E,
                "the rule only moves cars",
                last - first,
                0.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Cahn-Hilliard flow of a mixture on a periodic grid of unit spacing; free energy
/// (c^2-1)^2/4 + |grad c|^2/2. Returns the field and the energy at the ten reports.
fn separate(mean: f64, side: usize, steps: usize) -> (Vec<f64>, Vec<(f64, f64)>) {
    let rng = Rng::new(19_012, 0);
    let mut c: Vec<f64> = (0..(side * side) as u32)
        .map(|i| 0.1 * (rng.uniform_f64(i, 0, 0) - 0.5))
        .collect();
    let shift = mean - c.iter().sum::<f64>() / c.len() as f64;
    c.iter_mut().for_each(|v| *v += shift);
    let next = |i: usize| (i + 1) % side;
    let back = |i: usize| (i + side - 1) % side;
    let lap = |f: &[f64]| -> Vec<f64> {
        (0..side * side)
            .map(|k| {
                let (i, j) = (k % side, k / side);
                f[j * side + next(i)]
                    + f[j * side + back(i)]
                    + f[next(j) * side + i]
                    + f[back(j) * side + i]
                    - 4.0 * f[k]
            })
            .collect()
    };
    let energy = |c: &[f64]| {
        (0..side * side)
            .map(|k| {
                let (i, j) = (k % side, k / side);
                let gx = c[j * side + next(i)] - c[k];
                let gy = c[next(j) * side + i] - c[k];
                0.25 * (c[k] * c[k] - 1.0).powi(2) + 0.5 * (gx * gx + gy * gy)
            })
            .sum::<f64>()
            / (side * side) as f64
    };
    let dt = 0.02;
    let mut log = vec![(0.0, energy(&c))];
    for s in 1..=steps {
        let l = lap(&c);
        let mu: Vec<f64> = c.iter().zip(&l).map(|(v, l)| v * v * v - v - l).collect();
        for (v, d) in c.iter_mut().zip(lap(&mu)) {
            *v += dt * d;
        }
        if s % (steps / 10) == 0 {
            log.push((s as f64 * dt, energy(&c)));
        }
    }
    (c, log)
}

/// XY spins relaxing from random directions; returns the angles and the vortex numbers (+, -).
fn spins(side: usize, time: f64) -> (Vec<f64>, (usize, usize)) {
    let rng = Rng::new(19_034, 0);
    let mut a: Vec<f64> = (0..(side * side) as u32)
        .map(|i| 2.0 * PI * rng.uniform_f64(i, 0, 0))
        .collect();
    let at = |i: usize, j: usize| (j % side) * side + i % side;
    for _ in 0..(time / 0.1) as usize {
        let old = a.clone();
        for j in 0..side {
            for i in 0..side {
                let k = at(i, j);
                let near = [
                    at(i + 1, j),
                    at(i + side - 1, j),
                    at(i, j + 1),
                    at(i, j + side - 1),
                ];
                a[k] += 0.1 * near.iter().map(|&m| (old[m] - old[k]).sin()).sum::<f64>();
            }
        }
    }
    let wrap = |d: f64| d - 2.0 * PI * (d / (2.0 * PI)).round();
    let mut count = (0, 0);
    for j in 0..side {
        for i in 0..side {
            let c = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            let turn: f64 = (0..4).map(|m| wrap(a[c[(m + 1) % 4]] - a[c[m]])).sum();
            if turn > PI {
                count.0 += 1;
            } else if turn < -PI {
                count.1 += 1;
            }
        }
    }
    (a, count)
}

fn separation(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-19-012"];
    let mean = p.si_value("complex.networks.mixture")?;
    let side = 96;
    let (c, energy) = separate(mean, side, 10_000);
    let total = c.iter().sum::<f64>() / c.len() as f64;
    // Relaxed flat interface: c = tanh(x / sqrt 2), tension 2 sqrt 2 / 3.
    let grid = 0.05;
    let wall = solve([0.0, core::f64::consts::FRAC_1_SQRT_2], grid, 80, |_, y| {
        [y[1], y[0].powi(3) - y[0]]
    });
    let tension: f64 = 2.0
        * wall
            .windows(2)
            .map(|w| 0.5 * grid * (w[0].1[1].powi(2) + w[1].1[1].powi(2)))
            .sum::<f64>();
    let mut top = c.clone();
    top.sort_by(f64::total_cmp);
    let rich = top[top.len() * 9 / 10];
    let growth = |k: f64| k * k * (1.0 - 3.0 * mean * mean) - k.powi(4);
    Ok(LabOutput {
        images: vec![map(
            "domains",
            "混合物が 2 相に分かれた後の組成（-1 から 1）。一辺は界面の幅の約 70 倍",
            (192, 192),
            (-1.0, 1.0),
            |x, y| {
                let k = |v: f64| ((v * side as f64) as usize).min(side - 1);
                c[k(y) * side + k(x)]
            },
        )?],
        series: vec![
            Series::new(
                "energy",
                "time (1)",
                "free energy per area (1)",
                energy.clone(),
            ),
            curve(
                "spinodal_growth",
                "wavenumber (1)",
                "growth rate (1)",
                (0.0, 1.0, 50),
                growth,
            ),
        ],
        checks: vec![
            invariant(
                "change of the mean composition (1)",
                T,
                "conserved order parameter",
                total - mean,
                0.0,
                1e-10,
            ),
            invariant(
                "largest rise of the free energy between reports (1)",
                T,
                "the flow goes downhill",
                energy
                    .windows(2)
                    .map(|w| w[1].1 - w[0].1)
                    .fold(0.0, f64::max),
                0.0,
                1e-12,
            ),
            converged(
                "composition of the rich phase (1)",
                T,
                "minimum of the free energy, raised by the curvature of the domains",
                rich,
                1.0,
                0.08,
            ),
            converged(
                "surface tension of the interface (1)",
                T,
                "2 sqrt 2 / 3 (Cahn and Hilliard 1958)",
                tension,
                2.0 * 2.0_f64.sqrt() / 3.0,
                2e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

fn defects(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-19-034"];
    let time = p.si_value("complex.networks.annealing_time")?;
    let side = 128;
    let (a, count) = spins(side, time);
    let start = spins(side, 0.0).1;
    // Energy of one vortex on a lattice disc of radius r.
    let vortex = |r: f64| {
        let n = r as i32 + 1;
        let angle = |i: i32, j: i32| (f64::from(j) + 0.5).atan2(f64::from(i) + 0.5);
        let inside = |i: i32, j: i32| f64::hypot(f64::from(i) + 0.5, f64::from(j) + 0.5) < r;
        let mut e = 0.0;
        for j in -n..n {
            for i in -n..n {
                for (k, l) in [(i + 1, j), (i, j + 1)] {
                    if inside(i, j) && inside(k, l) {
                        e += 1.0 - (angle(k, l) - angle(i, j)).cos();
                    }
                }
            }
        }
        e
    };
    Ok(LabOutput {
        images: vec![map(
            "schlieren",
            "向きのそろう途中のスピンを交差偏光で見た明るさ sin²(2θ)。暗い筋が集まる点が渦",
            (256, 256),
            (0.0, 1.0),
            |x, y| {
                let k = |v: f64| ((v * side as f64) as usize).min(side - 1);
                (2.0 * a[k(y) * side + k(x)]).sin().powi(2)
            },
        )?],
        series: vec![
            Series::new(
                "vortices",
                "time (1)",
                "number of vortices",
                [0.2, 0.4, 0.7, 1.0]
                    .iter()
                    .map(|f| {
                        let n = spins(side, f * time).1;
                        (f * time, (n.0 + n.1) as f64)
                    })
                    .collect(),
            ),
            curve(
                "vortex_energy",
                "radius (lattice cells)",
                "energy over the coupling (1)",
                (4.0, 60.0, 14),
                vortex,
            ),
        ],
        checks: vec![
            invariant(
                "net winding number on a closed surface (1)",
                T,
                "vortices and antivortices come in pairs on a torus",
                count.0 as f64 - count.1 as f64,
                0.0,
                0.0,
            ),
            converged(
                "share of random cells with a vortex (1)",
                T,
                "1/3 for four independent random angles",
                (start.0 + start.1) as f64 / (side * side) as f64,
                1.0 / 3.0,
                0.015,
            ),
            converged(
                "vortex energy gained per e-fold of the radius (1)",
                T,
                "pi times the coupling (Kosterlitz and Thouless 1973)",
                (vortex(200.0) - vortex(20.0)) / 10.0_f64.ln(),
                PI,
                0.05,
            ),
        ],
        ..LabOutput::default()
    })
}

fn renormalise(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-19-035"];
    let k0 = p.si_value("complex.networks.ising_coupling")?;
    // Decimation of a spin chain: K' = ln(cosh 2K) / 2, g = ln(4 cosh 2K) / 4 per spin.
    let mut k = k0;
    let (mut free, mut weight) = (0.0, 1.0);
    let mut flow = vec![(0.0, k)];
    for s in 1..=24 {
        weight *= 0.5;
        free += weight * 0.5 * (4.0 * (2.0 * k).cosh()).ln();
        k = 0.5 * (2.0 * k).cosh().ln();
        flow.push((f64::from(s), k));
    }
    free += weight * (2.0 * k.cosh()).ln();
    // Majority rule on the triangles of a triangular lattice: site percolation.
    let block = |q: f64| q.powi(3) + 3.0 * q * q * (1.0 - q);
    let fixed = root(0.2, 0.8, |q| block(q) - q)?;
    let slope = (block(fixed + 1e-6) - block(fixed - 1e-6)) / 2e-6;
    Ok(LabOutput {
        series: vec![
            Series::new("coupling_flow", "step", "coupling (1)", flow),
            curve(
                "block_occupation",
                "occupation (1)",
                "occupation of a block (1)",
                (0.0, 1.0, 50),
                block,
            ),
        ],
        checks: vec![
            converged(
                "free energy of the chain from the flow (1)",
                T,
                "transfer matrix: ln(2 cosh K)",
                free,
                (2.0 * k0.cosh()).ln(),
                1e-9,
            ),
            analytic(
                "fixed point of the site percolation (1)",
                T,
                "1/2, the exact threshold of the triangular lattice",
                fixed,
                0.5,
                1e-9,
            ),
            converged(
                "exponent of the correlation length (1)",
                T,
                "exact value 4/3; this small block gives ln sqrt 3 / ln 1.5 = 1.355",
                3.0_f64.sqrt().ln() / slope.ln(),
                4.0 / 3.0,
                0.03,
            ),
        ],
        ..LabOutput::default()
    })
}

fn cascade(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-19-036"];
    let load = p.si_value("complex.networks.fiber_load")?;
    // Bundle of parallel members with uniform random strength; the rest share a failed one's load.
    let rng = Rng::new(19_036, 0);
    let mut strength: Vec<f64> = (0..50_000).map(|i| rng.uniform_f64(i, 0, 0)).collect();
    strength.sort_by(f64::total_cmp);
    let n = strength.len() as f64;
    let run = |load: f64| -> Vec<(f64, f64)> {
        let mut path = vec![(0.0, 1.0)];
        let mut left = 1.0;
        for s in 1..2000 {
            let broken = strength.partition_point(|v| *v < load / left) as f64;
            let new = 1.0 - broken / n;
            path.push((f64::from(s), new));
            if new == left || new == 0.0 {
                break;
            }
            left = new;
        }
        path
    };
    let end = |load: f64| run(load)[run(load).len() - 1].1;
    let (mut lo, mut hi) = (0.1, 0.4);
    for _ in 0..20 {
        let mid = 0.5 * (lo + hi);
        if end(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(LabOutput {
        series: vec![
            Series::new("cascade", "round", "members left (1)", run(load)),
            curve(
                "survivors",
                "load (1)",
                "members left in the end (1)",
                (0.0, 0.3, 60),
                end,
            ),
        ],
        checks: vec![
            converged(
                "members left (1)",
                T,
                "(1 + sqrt(1 - 4 load)) / 2",
                end(load),
                0.5 + (0.25 - load).sqrt(),
                0.012,
            ),
            converged(
                "load at which everything fails (1)",
                T,
                "1/4 for uniform strengths; half of the members then go at once",
                lo,
                0.25,
                4e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

/// People in single file on a ring: driven to their desired speed, repelled by the one ahead.
/// Returns the mean speed (m/s) after 60 s.
fn file(gap: f64) -> f64 {
    let n = 30;
    let length = gap * f64::from(n);
    let rng = Rng::new(19_037, 0);
    let mut x: Vec<(f64, f64)> = (0..n as u32)
        .map(|i| {
            (
                gap * f64::from(i) + 0.1 * gap * rng.uniform_f64(i, 0, 0),
                0.0,
            )
        })
        .collect();
    for _ in 0..6000 {
        let old = x.clone();
        for i in 0..old.len() {
            let ahead = (old[(i + 1) % old.len()].0 - old[i].0).rem_euclid(length);
            let a = (1.34 - old[i].1) / 0.5 - repulsion(ahead);
            let v = (old[i].1 + 0.01 * a).max(0.0);
            x[i] = (old[i].0 + 0.01 * v, v);
        }
    }
    x.iter().map(|p| p.1).sum::<f64>() / f64::from(n)
}

/// Braking by the person ahead (m/s^2): 2.68 m/s^2 when the bodies (0.4 m deep) touch.
fn repulsion(gap: f64) -> f64 {
    2.68 * (-(gap - 0.4) / 0.3).exp()
}

fn crowd(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-19-037"];
    const A: &[&str] = &["PH-19-038"];
    let density = p.si_value("complex.networks.crowd_density")?;
    let push = p.si_value("complex.networks.crowd_push")?;
    // Speed in a plane crowd (Weidmann 1993, coefficients unverified).
    let speed = |d: f64| (1.34 * (1.0 - (-1.913 * (1.0 / d - 1.0 / 5.4)).exp())).max(0.0);
    let best = (10..540)
        .map(|i| f64::from(i) * 0.01)
        .fold((0.0, 0.0), |b: (f64, f64), d| {
            if d * speed(d) > b.1 {
                (d, d * speed(d))
            } else {
                b
            }
        });
    // A push through a packed row: each one holds back up to `hold`, the rest is passed on.
    let hold = 40.0;
    let row = |push: f64| {
        let (mut f, mut fallen) = (push, 0_u32);
        while f > hold && fallen < 1000 {
            f -= hold;
            fallen += 1;
        }
        fallen
    };
    // Below contact the gap has to be closed first; a step of recovery stops the push.
    let contact = 1.0 / 0.15;
    let sound = |stiffness: f64, mass: f64, spacing: f64| {
        // Chain of masses and springs: arrival of a push at the 60th person.
        let n = 80;
        let w2 = stiffness / mass;
        let mut u = vec![(0.0_f64, 0.0_f64); n];
        let dt = 0.002 / w2.sqrt() * 10.0;
        let mut t = 0.0;
        while t < 1e3 {
            u[0].0 = 1.0;
            let old: Vec<f64> = u.iter().map(|v| v.0).collect();
            for i in 1..n - 1 {
                u[i].1 += dt * w2 * (old[i - 1] - 2.0 * old[i] + old[i + 1]);
            }
            for v in u.iter_mut().take(n - 1).skip(1) {
                v.0 += dt * v.1;
            }
            t += dt;
            if u[60].0 > 0.5 {
                break;
            }
        }
        60.0 * spacing / t
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "flow",
                "density (1/m^2)",
                "people per metre and second",
                (0.1 * density, 1.2 * density, 40),
                |d| d * speed(d),
            ),
            curve(
                "single_file",
                "distance to the person ahead (m)",
                "speed (m/s)",
                (0.45, 2.5, 12),
                file,
            ),
            Series::new(
                "push_travels",
                "person",
                "force passed on (N)",
                (0..=row(push))
                    .map(|i| (f64::from(i), push - hold * f64::from(i)))
                    .collect(),
            ),
        ],
        checks: vec![
            converged(
                "speed in single file 0.8 m apart (m/s)",
                F,
                "desired speed less relaxation time times the repulsion",
                file(0.8),
                1.34 - 0.5 * repulsion(0.8),
                0.01,
            ),
            measured(
                "density of the largest flow (1/m^2)",
                F,
                "about 1.75-1.9 (Weidmann 1993, unverified)",
                best.0,
                1.8,
                0.15,
            ),
            measured(
                "largest flow (1/m/s)",
                F,
                "about 1.2-1.3 people per metre and second (Fruin 1971; Weidmann 1993)",
                best.1,
                1.25,
                0.1,
            ),
            converged(
                "speed of a push through a packed crowd (m/s)",
                A,
                "spacing times sqrt(stiffness / mass) for long waves",
                sound(4000.0, 70.0, 0.4),
                0.4 * (4000.0_f64 / 70.0).sqrt(),
                0.15,
            ),
            measured(
                "density at which bodies touch (1/m^2)",
                A,
                "crowd shocks appear at 6-7 per m^2 (Fruin 1993; Helbing et al. 2007)",
                contact,
                6.5,
                0.7,
            ),
            invariant(
                "people reached by the push over force per holding strength (1)",
                A,
                "each takes away the force it can bear",
                f64::from(row(push)) - ((push / hold).ceil() - 1.0),
                0.0,
                1e-9,
            ),
        ],
        warnings: vec![
            "人が踏みとどまる力 40 N と体の硬さは未照合の仮の値。避難の設計には使えない".into(),
        ],
        ..LabOutput::default()
    })
}

/// Largest connected share of a random graph with `n` nodes and mean degree `c`.
fn giant(n: usize, c: f64) -> f64 {
    let rng = Rng::new(19_039, 0);
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for e in 0..(0.5 * c * n as f64) as u32 {
        let pick = |d: u32| ((rng.uniform_f64(e, 0, d) * n as f64) as usize).min(n - 1);
        let (a, b) = (find(&mut parent, pick(0)), find(&mut parent, pick(1)));
        parent[a] = b;
    }
    let mut size = vec![0_u32; n];
    for i in 0..n {
        let r = find(&mut parent, i);
        size[r] += 1;
    }
    f64::from(size.into_iter().max().unwrap_or(0)) / n as f64
}

/// Growing network: every new node links to two old ones, with the chance proportional to the
/// degree, or uniform with probability `uniform`. Returns the degrees.
fn grow(n: usize, uniform: f64) -> Vec<u32> {
    let rng = Rng::new(19_040, 0);
    let mut ends: Vec<usize> = vec![0, 1, 1, 2, 2, 0];
    let mut degree = vec![0_u32; n];
    degree[..3].fill(2);
    for v in 3..n {
        let mut chosen = [usize::MAX; 2];
        for m in 0..2 {
            for t in 0..50 {
                let u = |d: u32| rng.uniform_f64(v as u32, (m * 50 + t) as u32, d);
                let w = if u(0) < uniform {
                    (u(1) * v as f64) as usize
                } else {
                    ends[((u(1) * ends.len() as f64) as usize).min(ends.len() - 1)]
                };
                if w < v && w != chosen[0] {
                    chosen[m] = w;
                    break;
                }
            }
        }
        for w in chosen.into_iter().filter(|w| *w < v) {
            degree[w] += 1;
            degree[v] += 1;
            ends.extend([v, w]);
        }
    }
    degree
}

fn networks(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-19-039"];
    const D: &[&str] = &["PH-19-040"];
    const F: &[&str] = &["PH-19-041"];
    let contacts = p.si_value("complex.networks.mean_contacts")?;
    let uniform = p.si_value("complex.networks.uniform_links")?;
    let power = p.si_value("complex.networks.feedback_power")?;
    let reach = |c: f64| root(1e-9, 1.0, |s| 1.0 - (-c * s).exp() - s).unwrap_or(0.0);
    let n = 40_000;
    let degrees = grow(n, 0.0);
    let share = |d: &[u32], k: u32| d.iter().filter(|v| **v >= k).count() as f64 / d.len() as f64;
    let shown = grow(n, uniform);
    // Two rival standards: the next buyer joins with a chance growing with the share.
    let rng = Rng::new(19_041, 0);
    let race = |power: f64, run: u32, steps: u32| {
        let (mut a, mut b) = (1.0_f64, 1.0_f64);
        for t in 0..steps {
            let (x, y) = (a.powf(power), b.powf(power));
            if rng.uniform_f64(run, t, 0) < x / (x + y) {
                a += 1.0;
            } else {
                b += 1.0;
            }
        }
        a / (a + b)
    };
    let runs = 4000;
    let ends: Vec<f64> = (0..runs).map(|r| race(1.0, r, 400)).collect();
    let mean = ends.iter().sum::<f64>() / f64::from(runs);
    let var = ends.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / f64::from(runs);
    let lead = |power: f64| {
        (0..400)
            .map(|r| {
                let x = race(power, r, 400);
                x.max(1.0 - x)
            })
            .sum::<f64>()
            / 400.0
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "epidemic_size",
                "mean number of contacts",
                "share reached (1)",
                (0.3 * contacts, 1.5 * contacts, 25),
                |c| giant(20_000, c),
            ),
            Series::new(
                "degree_distribution",
                "log10 of the number of links",
                "log10 of the share with at least so many",
                (1..=9)
                    .map(|e| 2_u32.pow(e))
                    .filter(|k| share(&shown, *k) > 0.0)
                    .map(|k| (f64::from(k).log10(), share(&shown, k).log10()))
                    .collect(),
            ),
            Series::new(
                "lead_of_the_winner",
                "power of the feedback",
                "mean share of the leader (1)",
                [0.7, 0.85, 1.0, 1.15, 1.3]
                    .iter()
                    .map(|f| (f * power, lead(f * power)))
                    .collect(),
            ),
        ],
        checks: vec![
            converged(
                "share reached with two contacts each (1)",
                S,
                "S = 1 - exp(-c S), 0.797 (Erdos and Renyi 1960)",
                giant(n, 2.0),
                reach(2.0),
                0.012,
            ),
            invariant(
                "share reached below one contact each (1)",
                S,
                "below the threshold only small clusters exist",
                giant(n, 0.7),
                0.0,
                3e-3,
            ),
            converged(
                "share of nodes with two links (1)",
                D,
                "2 m (m + 1) / (k (k + 1) (k + 2)) = 1/2 for m = k = 2",
                1.0 - share(&degrees, 3),
                0.5,
                0.01,
            ),
            converged(
                "exponent of the cumulative link distribution (1)",
                D,
                "m (m + 1) / (k (k + 1)): the density falls as k^-3 (Barabasi and Albert 1999)",
                log_slope(&[(8.5, share(&degrees, 9)), (64.5, share(&degrees, 65))]),
                -2.0,
                0.2,
            ),
            converged(
                "variance of the final share of a Polya urn (1)",
                F,
                "every share is equally likely: 1/12",
                var,
                1.0 / 12.0,
                4e-3,
            ),
            invariant(
                "mean share of the leader minus the uniform value (1)",
                F,
                "integral of max(x, 1-x) = 3/4",
                lead(1.0) - integrate(0.0, 1.0, 1000, |x| x.max(1.0 - x)),
                0.0,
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
            id: "complex.emergence",
            title: "自己組織化と創発（群れと渋滞）",
            terms: &["PH-19-004", "PH-19-005"],
            params: &[
                "complex.networks.alignment_noise",
                "complex.networks.road_density",
            ],
            run: emergence,
        },
        Lab {
            id: "complex.phase_separation",
            title: "相分離",
            terms: &["PH-19-012"],
            params: &["complex.networks.mixture"],
            run: separation,
        },
        Lab {
            id: "complex.defects",
            title: "トポロジカル欠陥（スピンの渦）",
            terms: &["PH-19-034"],
            params: &["complex.networks.annealing_time"],
            run: defects,
        },
        Lab {
            id: "complex.renormalisation",
            title: "繰り込み",
            terms: &["PH-19-035"],
            params: &["complex.networks.ising_coupling"],
            run: renormalise,
        },
        Lab {
            id: "complex.cascade",
            title: "カスケード故障",
            terms: &["PH-19-036"],
            params: &["complex.networks.fiber_load"],
            run: cascade,
        },
        Lab {
            id: "complex.crowd",
            title: "群集流動と群集雪崩",
            terms: &["PH-19-037", "PH-19-038"],
            params: &[
                "complex.networks.crowd_density",
                "complex.networks.crowd_push",
            ],
            run: crowd,
        },
        Lab {
            id: "complex.networks",
            title: "ネットワーク上の伝播、スケールフリー構造、正のフィードバック",
            terms: &["PH-19-039", "PH-19-040", "PH-19-041"],
            params: &[
                "complex.networks.mean_contacts",
                "complex.networks.uniform_links",
                "complex.networks.feedback_power",
            ],
            run: networks,
        },
    ]
}
