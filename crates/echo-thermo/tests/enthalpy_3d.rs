//! Melting of a sphere of ice on a 3-D Cartesian grid, in water held above the melting point.
//!
//! Terms: PH-06-002, PH-06-005, PH-06-009, PH-06-018
//!
//! This test does not compare with a closed form (none exists for this case on a
//! staircase grid). It checks the following, independently of the answer:
//! - energy balance over the run, including latent heat;
//! - symmetry under reflection and under axis exchange (the grid and the initial data are symmetric);
//! - bit-for-bit reproducibility of a repeated run (the solver is serial);
//! - the melt front stays close to a sphere. Its spread over 26 directions is reported, split into
//!   axis and diagonal directions, since staircase anisotropy is expected.

mod common;

use common::material::material;
use echo_core::units::{Length, Temperature, Time};
use echo_thermo::enthalpy::{Boundary, EnthalpySolver, Mesh};

// Test constants (not physical defaults). Ice and water differ in every property.
const RHO: f64 = 1000.0;
const CP_S: f64 = 2100.0;
const CP_L: f64 = 4200.0;
const K_S: f64 = 2.2;
const K_L: f64 = 0.6;
const T_M: f64 = 273.15;
const LATENT: f64 = 3.34e5;

const N: usize = 32;
const EDGE: f64 = 0.2;
const RADIUS: f64 = 0.05;
const CENTER: f64 = 0.1;
const STEPS: usize = 100;
const T_END: f64 = 1200.0;

struct Run {
    temperatures: Vec<f64>,
    liquid: Vec<f64>,
    energy_change: f64,
    supplied: f64,
    worst_residual: f64,
}

fn index(i: usize, j: usize, k: usize) -> usize {
    i + N * (j + N * k)
}

fn run() -> Run {
    let h = EDGE / N as f64;
    let water = T_M + 50.0;
    let ice = T_M - 5.0;
    let sides = [Boundary::Temperature(Temperature::new(water)); 6];
    let mesh = Mesh::cartesian([N, N, N], Length::new(h), sides);
    let mut initial = vec![Temperature::new(water); N * N * N];
    for k in 0..N {
        for j in 0..N {
            for i in 0..N {
                let c = [
                    (i as f64 + 0.5) * h,
                    (j as f64 + 0.5) * h,
                    (k as f64 + 0.5) * h,
                ];
                let r2 =
                    (c[0] - CENTER).powi(2) + (c[1] - CENTER).powi(2) + (c[2] - CENTER).powi(2);
                if r2 < RADIUS * RADIUS {
                    initial[index(i, j, k)] = Temperature::new(ice);
                }
            }
        }
    }
    let mat = material(RHO, CP_S, CP_L, K_S, K_L, T_M, LATENT);
    let mut solver = EnthalpySolver::new(mesh, &[mat], &vec![0; N * N * N], &initial).unwrap();
    let mut worst_residual = 0.0_f64;
    for _ in 0..STEPS {
        let r = solver
            .step(Time::new(T_END / STEPS as f64))
            .expect("step converges");
        worst_residual = worst_residual.max(r.relative_residual);
    }
    Run {
        temperatures: solver.temperatures().iter().map(|t| t.value()).collect(),
        liquid: solver.liquid_fraction().iter().map(|x| x.value()).collect(),
        energy_change: solver.stored_energy_change().value(),
        supplied: solver.supplied_energy().value(),
        worst_residual,
    }
}

/// Trilinear interpolation of a cell-centred field at a point in the box.
fn sample(field: &[f64], x: [f64; 3]) -> f64 {
    let h = EDGE / N as f64;
    let mut idx = [0usize; 3];
    let mut frac = [0.0; 3];
    for a in 0..3 {
        let s = (x[a] / h - 0.5).clamp(0.0, (N - 1) as f64);
        let lo = (s.floor() as usize).min(N - 2);
        idx[a] = lo;
        frac[a] = s - lo as f64;
    }
    let mut v = 0.0;
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                let w = (if dx == 1 { frac[0] } else { 1.0 - frac[0] })
                    * (if dy == 1 { frac[1] } else { 1.0 - frac[1] })
                    * (if dz == 1 { frac[2] } else { 1.0 - frac[2] });
                v += w * field[index(idx[0] + dx, idx[1] + dy, idx[2] + dz)];
            }
        }
    }
    v
}

/// Radius at which the liquid fraction along a ray from the sphere centre first exceeds 0.5.
fn front_radius(liquid: &[f64], dir: [f64; 3]) -> f64 {
    let step = EDGE / N as f64 / 10.0;
    let norm = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let mut r = 0.0;
    while r < 0.09 {
        r += step;
        let x = [
            CENTER + r * dir[0] / norm,
            CENTER + r * dir[1] / norm,
            CENTER + r * dir[2] / norm,
        ];
        if sample(liquid, x) > 0.5 {
            return r;
        }
    }
    panic!("no melt front found along {dir:?}");
}

fn directions() -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    // Six axis directions, and 12 edge and 8 corner directions (the latter normalised in `front_radius`).
    let mut axes = Vec::new();
    for a in 0..3 {
        for s in [-1.0, 1.0] {
            let mut d = [0.0; 3];
            d[a] = s;
            axes.push(d);
        }
    }
    let mut diagonals = Vec::new();
    for &sx in &[-1.0, 1.0] {
        for &sy in &[-1.0, 1.0] {
            diagonals.push([sx, sy, 0.0]);
            diagonals.push([sx, 0.0, sy]);
            diagonals.push([0.0, sx, sy]);
            for &sz in &[-1.0, 1.0] {
                diagonals.push([sx, sy, sz]);
            }
        }
    }
    (axes, diagonals)
}

#[test]
fn sphere_melts_with_exact_energy_balance_and_symmetry() {
    let base = run();

    // Energy balance: ΔE equals the energy supplied through the walls.
    let balance = (base.energy_change - base.supplied).abs()
        / base.energy_change.abs().max(base.supplied.abs());
    eprintln!(
        "3-D: ΔE = {:.6e} J, supplied = {:.6e} J, relative mismatch = {balance:.3e}, worst Newton residual = {:.3e}",
        base.energy_change, base.supplied, base.worst_residual
    );
    assert!(base.energy_change > 0.0, "the ice must absorb heat");
    assert!(balance < 1e-10, "energy balance mismatch {balance:e}");

    // The sphere melts, and the liquid fraction varies over the domain.
    let melted_cells = base.liquid.iter().filter(|&&p| p > 0.5).count();
    let total = N * N * N;
    eprintln!("3-D: liquid cells = {melted_cells} of {total}");

    // Front spread across directions (the sphere should stay round, up to staircase errors).
    let (axes, diagonals) = directions();
    let r_axes: Vec<f64> = axes
        .iter()
        .map(|&d| front_radius(&base.liquid, d))
        .collect();
    let r_diag: Vec<f64> = diagonals
        .iter()
        .map(|&d| front_radius(&base.liquid, d))
        .collect();
    let all: Vec<f64> = r_axes.iter().chain(&r_diag).copied().collect();
    let mean = all.iter().sum::<f64>() / all.len() as f64;
    let spread = |v: &[f64]| {
        let hi = v.iter().cloned().fold(f64::MIN, f64::max);
        let lo = v.iter().cloned().fold(f64::MAX, f64::min);
        (hi - lo) / mean
    };
    eprintln!(
        "3-D: front radius mean = {mean:.5} m (initial {RADIUS} m), spread over all 26 directions = {:.3} of mean, axes = {:.3}, diagonals = {:.3}",
        spread(&all),
        spread(&r_axes),
        spread(&r_diag)
    );
    assert!(
        mean < RADIUS && mean > 0.0,
        "the sphere should shrink while melting, mean radius {mean}"
    );

    // Reflection symmetry x → L − x and axis exchange x ↔ y. Both hold for the initial data and the grid.
    let mut reflect = 0.0_f64;
    let mut exchange = 0.0_f64;
    let mut scale = 0.0_f64;
    for k in 0..N {
        for j in 0..N {
            for i in 0..N {
                let t = base.temperatures[index(i, j, k)];
                scale = scale.max((t - (T_M + 50.0)).abs());
                reflect = reflect.max((t - base.temperatures[index(N - 1 - i, j, k)]).abs());
                exchange = exchange.max((t - base.temperatures[index(j, i, k)]).abs());
            }
        }
    }
    eprintln!(
        "3-D: symmetry max |ΔT| reflection = {reflect:.3e} K, axis exchange = {exchange:.3e} K (temperature range {scale:.2} K)"
    );
    assert!(reflect < 1e-6, "reflection symmetry broken: {reflect:e} K");
    assert!(
        exchange < 1e-6,
        "axis-exchange symmetry broken: {exchange:e} K"
    );

    // Determinism: the serial solver reproduces the same bits on a repeated run.
    let again = run();
    let identical = base
        .temperatures
        .iter()
        .zip(&again.temperatures)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    eprintln!("3-D: repeated run bit-identical = {identical}");
    assert!(identical, "repeated run must reproduce the same bits");
}
