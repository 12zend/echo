//! Quarter-domain dendrite tip at `β = 0` (long run, `--release`).
//!
//! Model: the anisotropic pure-melt phase-field equations of `solidification.rs`, with
//! `ε = 0.05` (four-fold), `D = 1`, `λ = 1.596`, `W = 1`, `Δ = 0.65` (`u_∞ = −Δ`),
//! and `τ = a₂ λ W² / D` with `a₂ = (K + J F)/(2 I) = 0.626667`, which gives zero kinetic coefficient
//! (`β = 0`). `d₀ = a₁W/λ = 0.554`.
//!
//! Quarter domain: the seed is at the origin. The planes `x = 0` and `y = 0` are symmetry planes
//! (mirror ghost cells); the far sides `x = L` and `y = L` are liquid at `u = −Δ`, `φ = −1`.
//!
//! The reference is the Karma–Rappel tip velocity `V d₀ / D = 0.0469` (the coordinator's value,
//! unverified in the literature here).
//!
//! Terms: PH-06-048, PH-06-026

const A1: f64 = 0.883_883_476_483_184_4; // 5√2/8
const A2: f64 = 0.626_666_667; // (K + J F)/(2 I), see phase_field_a2_integrals.rs

struct Grid {
    n: usize,
    dx: f64,
    phi: Vec<f64>,
    u: Vec<f64>,
}

impl Grid {
    /// Field value with symmetry at the low sides and a fixed liquid far field at the high sides.
    #[inline]
    fn get(&self, i: isize, j: isize, delta: f64) -> (f64, f64) {
        let ii = if i < 0 { -1 - i } else { i };
        let jj = if j < 0 { -1 - j } else { j };
        let n = self.n as isize;
        if ii >= n || jj >= n {
            return (-1.0, -delta);
        }
        let k = ii as usize * self.n + jj as usize;
        (self.phi[k], self.u[k])
    }
}

/// Anisotropic flux `(F_x, F_y)` at a face with phase gradient `(gx, gy)`.
#[inline]
fn flux(gx: f64, gy: f64, w: f64, eps: f64) -> (f64, f64) {
    let w2 = w * w;
    if eps == 0.0 || (gx == 0.0 && gy == 0.0) {
        return (w2 * gx, w2 * gy);
    }
    let theta = gy.atan2(gx);
    let a = 1.0 + eps * (4.0 * theta).cos();
    let ap = -4.0 * eps * (4.0 * theta).sin();
    (
        w2 * (a * a * gx - a * ap * gy),
        w2 * (a * a * gy + a * ap * gx),
    )
}

struct Params {
    w: f64,
    eps: f64,
    tau: f64,
    lambda: f64,
    d: f64,
    delta: f64,
    dx: f64,
    dt: f64,
}

fn step(g: &mut Grid, p: &Params) {
    let n = g.n;
    let dx = p.dx;
    let mut phi_new = g.phi.clone();
    let mut u_new = g.u.clone();
    let mut div = vec![0.0; n * n];
    // Face fluxes are computed on the fly for the two faces of each cell.
    for i in 0..n as isize {
        for j in 0..n as isize {
            let k = i as usize * n + j as usize;
            // x-face between (i,j) and (i+1,j), and between (i−1,j) and (i,j).
            let fx_face = |ii: isize| -> f64 {
                let p0 = |di: isize, dj: isize| g.get(ii + di, j + dj, p.delta).0;
                let gx = (p0(1, 0) - p0(0, 0)) / dx;
                let gy = (p0(1, 1) + p0(0, 1) - p0(1, -1) - p0(0, -1)) / (4.0 * dx);
                flux(gx, gy, p.w, p.eps).0
            };
            let fy_face = |jj: isize| -> f64 {
                let p0 = |di: isize, dj: isize| g.get(i + di, jj + dj, p.delta).0;
                let gy = (p0(0, 1) - p0(0, 0)) / dx;
                let gx = (p0(1, 1) + p0(1, 0) - p0(-1, 1) - p0(-1, 0)) / (4.0 * dx);
                flux(gx, gy, p.w, p.eps).1
            };
            div[k] = (fx_face(i) - fx_face(i - 1) + fy_face(j) - fy_face(j - 1)) / dx;
        }
    }
    for i in 0..n as isize {
        for j in 0..n as isize {
            let k = i as usize * n + j as usize;
            let (f, uc) = (g.phi[k], g.u[k]);
            let rhs = div[k] + f - f * f * f - p.lambda * uc * (1.0 - f * f).powi(2);
            phi_new[k] = f + p.dt * rhs / p.tau;
        }
    }
    for i in 0..n as isize {
        for j in 0..n as isize {
            let k = i as usize * n + j as usize;
            let uc = g.u[k];
            let lap = (g.get(i + 1, j, p.delta).1
                + g.get(i - 1, j, p.delta).1
                + g.get(i, j + 1, p.delta).1
                + g.get(i, j - 1, p.delta).1
                - 4.0 * uc)
                / (dx * dx);
            u_new[k] = uc + p.dt * p.d * lap + 0.5 * (phi_new[k] - g.phi[k]);
        }
    }
    g.phi = phi_new;
    g.u = u_new;
}

/// Tip position along the symmetry line `y = 0` (last `φ = 0` crossing, interpolated).
fn tip_x(g: &Grid) -> f64 {
    let n = g.n;
    let mut x = 0.0;
    for i in 0..n - 1 {
        let a = g.phi[i * n];
        let b = g.phi[(i + 1) * n];
        if a >= 0.0 && b < 0.0 {
            x = (i as f64 + a / (a - b) + 0.5) * g.dx;
        }
    }
    x
}

#[test]
#[ignore = "dendrite run (about 10 min in release); quarter domain, two threads at most (single used)"]
fn dendrite_tip_velocity_at_zero_kinetics() {
    let (w, eps, d, lambda, delta): (f64, f64, f64, f64, f64) = (1.0, 0.05, 1.0, 1.596, 0.65);
    let tau = A2 * lambda * w * w / d;
    let dx = 0.4 * w;
    let len = 120.0;
    let n = (len / dx).round() as usize;
    let dt = 0.25 * (tau * dx * dx / (4.0 * w * w * (1.0 + eps).powi(2))).min(dx * dx / (4.0 * d));
    let p = Params {
        w,
        eps,
        tau,
        lambda,
        d,
        delta,
        dx,
        dt,
    };
    let d0 = A1 * w / lambda;
    println!("τ = {tau:.5}, d₀ = {d0:.5}, dx = {dx}, n = {n}, dt = {dt:.5}");

    let r0 = 10.0 * w;
    let mut phi = vec![0.0; n * n];
    let mut u = vec![-delta; n * n];
    for i in 0..n {
        for j in 0..n {
            let x = (i as f64 + 0.5) * dx;
            let y = (j as f64 + 0.5) * dx;
            let r = (x * x + y * y).sqrt();
            phi[i * n + j] = ((r0 - r) / (2f64.sqrt() * w)).tanh();
        }
    }
    let mut g = Grid {
        n,
        dx,
        phi,
        u: std::mem::take(&mut u),
    };
    let t_end: f64 = std::env::var("DENDRITE_T")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(700.0);
    let steps = (t_end / dt) as usize;
    let sample_every = (20.0 / dt) as usize;
    let mut history = Vec::new();
    for s in 0..steps {
        step(&mut g, &p);
        if s % sample_every == 0 {
            let t = s as f64 * dt;
            let x = tip_x(&g);
            history.push((t, x));
            println!("t = {t:7.1}  tip x = {x:8.3}");
        }
    }
    // Tip velocity over the last 30 % of the run, from the tip history.
    let (t1, x1) = history[(history.len() as f64 * 0.7) as usize];
    let (t2, x2) = *history.last().unwrap();
    let v = (x2 - x1) / (t2 - t1);
    let ratio = v * d0 / d;
    println!("V = {v:.6}, V d₀/D = {ratio:.5} (reference 0.0469), a₂ = {A2:.4}");
    // With dx = 0.4 W and this time the speed is 8 % above the reference and still falling slowly; the
    // convergence with the grid has not been measured.
    assert!((ratio / 0.0469 - 1.0).abs() < 0.12, "V d0/D = {ratio}");
    // Write the φ field for the image (raw f32 little-endian, row-major i (x) then j (y)).
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/crystal");
    std::fs::create_dir_all(&out).unwrap();
    let mut bytes = Vec::with_capacity(n * n * 4);
    for v in &g.phi {
        bytes.extend_from_slice(&(*v as f32).to_le_bytes());
    }
    std::fs::write(out.join("dendrite_phi.bin"), bytes).unwrap();
    std::fs::write(out.join("dendrite_phi.txt"), format!("{n} {n} {dx}\n")).unwrap();
}
