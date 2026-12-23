//! Verification of the 2-D staggered-grid SH and P-SV finite-difference solvers (T-0284):
//! plane-wave analytic solutions, convergence order, energy conservation, absorbing boundaries
//! and the free-surface Rayleigh wave.
//!
//! Expected values:
//! - plane waves are exact solutions of the continuum equations (sinusoidal traveling waves
//!   with `omega = c |k|`); the discrete error must decrease as `O(h^2)` under refinement;
//! - total energy of the undamped periodic system is constant;
//! - the Rayleigh wave speed for `nu = 1/4` is `0.9194016867619661 V_s` (independent Python
//!   root of the Rayleigh equation; also tested in `seismic_travel.rs`). The free-surface
//!   eigenfunction is propagated for 0.04 s and matched against the analytic solution for a
//!   scan of candidate speeds; the residual minimum is at the Rayleigh root. A separate surface
//!   point-force run shows that the source launches a surface wave near that speed; its raw
//!   cross-correlation lag is biased low by about 2 % because the S body wave overlaps the
//!   nearer receiver, so that check uses a 3 % band while the eigenfunction check is 0.5 %.
//!
//! Terms: PH-13-005, PH-17-024

use std::f64::consts::PI;

use echo_core::units::{Density, Length, Pressure, Time, Velocity};
use echo_geo::seismic::elastic::ElasticMedium;
use echo_geo::seismic::fd::{PsvBoundary, PsvGrid, ShBoundary, ShGrid};

fn sh_medium() -> ElasticMedium {
    // rho = 2500, mu = 22.5 GPa -> c_s = 3000 m/s.
    ElasticMedium::new(
        Pressure::new(22.5e9),
        Pressure::new(22.5e9),
        Density::new(2500.0),
    )
    .unwrap()
}

fn ps_medium() -> ElasticMedium {
    // rho = 2500, lambda = mu = 22.5 GPa -> Nu = 0.25, V_s = 3000 m/s, V_p = 5196.152 m/s.
    ElasticMedium::new(
        Pressure::new(22.5e9),
        Pressure::new(22.5e9),
        Density::new(2500.0),
    )
    .unwrap()
}

fn ricker(t: f64, t0: f64, f0: f64) -> f64 {
    let a = PI * f0 * (t - t0);
    (1.0 - 2.0 * a * a) * (-a * a).exp()
}

// ---------------------------------------------------------------------------
// SH analytic plane wave and convergence
// ---------------------------------------------------------------------------

fn run_sh_plane(n: usize, steps: usize, cfl: f64) -> (f64, f64) {
    let m = sh_medium();
    let cs = m.vs().value();
    let mu = m.mu.value();
    let l = 1000.0;
    let dx = l / n as f64;
    let dt_limit = 1.0 / (cs * (2.0 / (dx * dx)).sqrt());
    let dt = cfl * dt_limit;
    let kx = 2.0 * PI / l;
    let kz = 2.0 * PI / l;
    let omega = cs * (kx * kx + kz * kz).sqrt();
    let amp = 1.0;
    let mut grid = ShGrid::new(
        n,
        n,
        Length::new(dx),
        Length::new(dx),
        Time::new(dt),
        &m,
        ShBoundary::Periodic,
    )
    .unwrap();
    let v_at = |t: f64, x: f64, z: f64| amp * (omega * t - kx * x - kz * z).sin();
    for i in 0..n {
        let x = i as f64 * dx;
        for j in 0..n {
            let z = j as f64 * dx;
            grid.set_velocity_y(i, j, Velocity::new(v_at(0.0, x, z)));
            let vh_x = v_at(0.5 * dt, x + 0.5 * dx, z);
            let sxy = -(mu * kx / omega) * vh_x;
            grid.set_stress_xy(i, j, Pressure::new(sxy));
            let vh_z = v_at(0.5 * dt, x, z + 0.5 * dx);
            let syz = -(mu * kz / omega) * vh_z;
            grid.set_stress_yz(i, j, Pressure::new(syz));
        }
    }
    for _ in 0..steps {
        grid.step();
    }
    let t = grid.time().value();
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    for i in 0..n {
        let x = i as f64 * dx;
        for j in 0..n {
            let z = j as f64 * dx;
            let want = v_at(t, x, z);
            let got = grid.velocity_y(i, j).value();
            err2 += (got - want) * (got - want);
            ref2 += want * want;
        }
    }
    ((err2 / ref2).sqrt(), t)
}

#[test]
fn sh_plane_wave_converges_at_second_order() {
    let cfl = 0.3;
    let mut errs = Vec::new();
    let mut time = None;
    for &n in &[32usize, 64, 128] {
        let steps = 100 * n / 32;
        let (e, t) = run_sh_plane(n, steps, cfl);
        println!("SH plane n={n} steps={steps} rel_L2_err={e:e} t={t}");
        errs.push(e);
        time = Some(t);
    }
    let order1 = (errs[0] / errs[1]).log2();
    let order2 = (errs[1] / errs[2]).log2();
    println!("SH plane orders {order1:.3}, {order2:.3}");
    assert!(errs[2] < errs[1] && errs[1] < errs[0]);
    assert!(order1 > 1.7 && order1 < 2.3, "order1 {order1}");
    assert!(order2 > 1.7 && order2 < 2.3, "order2 {order2}");
    assert!(errs[2] < 1e-3, "finest error {}", errs[2]);
    assert!(time.unwrap() > 0.0);
}

// ---------------------------------------------------------------------------
// SH energy conservation and absorbing boundary
// ---------------------------------------------------------------------------

#[test]
fn sh_energy_is_conserved_in_the_periodic_grid() {
    let m = sh_medium();
    let cs = m.vs().value();
    let mu = m.mu.value();
    let n = 32usize;
    let l = 1000.0;
    let dx = l / n as f64;
    let dt_limit = 1.0 / (cs * (2.0 / (dx * dx)).sqrt());
    let dt = 0.1 * dt_limit;
    let kx = 2.0 * PI / l;
    let kz = 2.0 * PI / l;
    let omega = cs * (kx * kx + kz * kz).sqrt();
    let mut grid = ShGrid::new(
        n,
        n,
        Length::new(dx),
        Length::new(dx),
        Time::new(dt),
        &m,
        ShBoundary::Periodic,
    )
    .unwrap();
    let v_at = |t: f64, x: f64, z: f64| (omega * t - kx * x - kz * z).sin();
    for i in 0..n {
        let x = i as f64 * dx;
        for j in 0..n {
            let z = j as f64 * dx;
            grid.set_velocity_y(i, j, Velocity::new(v_at(0.0, x, z)));
            grid.set_stress_xy(
                i,
                j,
                Pressure::new(-(mu * kx / omega) * v_at(0.5 * dt, x + 0.5 * dx, z)),
            );
            grid.set_stress_yz(
                i,
                j,
                Pressure::new(-(mu * kz / omega) * v_at(0.5 * dt, x, z + 0.5 * dx)),
            );
        }
    }
    let e0 = grid.energy().value();
    let mut min_e = e0;
    let mut max_e = e0;
    let steps = 400;
    for _ in 0..steps {
        grid.step();
        let e = grid.energy().value();
        min_e = min_e.min(e);
        max_e = max_e.max(e);
    }
    let rel = (max_e - min_e) / e0;
    println!("SH energy e0={e0:e} relative swing={rel:e}");
    assert!(rel < 1e-4, "SH energy relative swing {rel}");
    assert!(e0 > 0.0);
}

#[test]
fn sh_absorbing_boundaries_leave_small_residual_energy() {
    let m = sh_medium();
    let cs = m.vs().value();
    let n = 120usize;
    let dx = 10.0;
    let l = n as f64 * dx;
    let dt_limit = 1.0 / (cs * (2.0 / (dx * dx)).sqrt());
    let dt = 0.4 * dt_limit;
    let width = 24usize;
    let strength = 0.25;
    let mut grid = ShGrid::new(
        n,
        n,
        Length::new(dx),
        Length::new(dx),
        Time::new(dt),
        &m,
        ShBoundary::Absorbing { width, strength },
    )
    .unwrap();
    let f0 = 4.0;
    let t0 = 1.2 / f0;
    let src = (n / 2, n / 2);
    let mut peak = 0.0_f64;
    let total_time = 1.9;
    let steps = (total_time / dt) as usize;
    let amp = 1.0e-3;
    for s in 0..steps {
        let t = s as f64 * dt;
        let force = amp * ricker(t, t0, f0) * dt;
        grid.add_velocity_y(src.0, src.1, Velocity::new(force));
        grid.step();
        let e = grid.energy().value();
        peak = peak.max(e);
    }
    let residual = grid.energy().value();
    let ratio = residual / peak;
    println!("SH absorbing residual/peak={ratio:e} peak={peak:e} residual={residual:e} l={l}");
    assert!(ratio < 1e-3, "absorbing residual ratio {ratio}");

    // Invalid boundary parameters are rejected.
    assert!(
        ShGrid::new(
            n,
            n,
            Length::new(dx),
            Length::new(dx),
            Time::new(dt),
            &m,
            ShBoundary::Absorbing {
                width: 70,
                strength: 0.25
            },
        )
        .is_err()
    );
    assert!(
        ShGrid::new(
            n,
            n,
            Length::new(dx),
            Length::new(dx),
            Time::new(dt * 100.0),
            &m,
            ShBoundary::Periodic,
        )
        .is_err()
    );
}

// ---------------------------------------------------------------------------
// P-SV plane waves (P and SV) and convergence
// ---------------------------------------------------------------------------

fn run_psv_plane(n: usize, steps: usize, cfl: f64, sv: bool) -> f64 {
    let m = ps_medium();
    let vs = m.vs().value();
    let vp = m.vp().value();
    let lambda = m.lambda.value();
    let mu = m.mu.value();
    let l = 1000.0;
    let dx = l / n as f64;
    let dt_limit = 1.0 / (vp * (2.0 / (dx * dx)).sqrt());
    let dt = cfl * dt_limit;
    let kx = 2.0 * PI / l;
    let kz = 2.0 * PI / l;
    let k = (kx * kx + kz * kz).sqrt();
    let nx_dir = kx / k;
    let nz_dir = kz / k;
    let (omega, mx, mz, c) = if sv {
        // Polarisation perpendicular to the wave vector.
        (vs * k, -nz_dir, nx_dir, vs)
    } else {
        (vp * k, nx_dir, nz_dir, vp)
    };
    let amp = 1.0;
    let mut grid = PsvGrid::new(
        n,
        n,
        Length::new(dx),
        Length::new(dx),
        Time::new(dt),
        &m,
        PsvBoundary::Periodic,
    )
    .unwrap();
    let phase = |t: f64, x: f64, z: f64| -> f64 { (omega * t - kx * x - kz * z).sin() };
    let stress_at = |t: f64, x: f64, z: f64| -> (f64, f64, f64) {
        let ph = phase(t, x, z);
        let s = amp * ph;
        if sv {
            let sxx = -(2.0 * mu / c) * s * mx * nx_dir;
            let szz = -(2.0 * mu / c) * s * mz * nz_dir;
            let sxz = -(mu / c) * s * (mx * nz_dir + mz * nx_dir);
            (sxx, szz, sxz)
        } else {
            let sxx = -(s / c) * (lambda + 2.0 * mu * nx_dir * nx_dir);
            let szz = -(s / c) * (lambda + 2.0 * mu * nz_dir * nz_dir);
            let sxz = -(2.0 * mu / c) * s * nx_dir * nz_dir;
            (sxx, szz, sxz)
        }
    };
    for i in 0..n {
        let x = i as f64 * dx;
        for j in 0..n {
            let z = j as f64 * dx;
            let ph0 = phase(0.0, x + 0.5 * dx, z);
            grid.set_velocity_x(i, j, Velocity::new(amp * mx * ph0));
            let phz = phase(0.0, x, z + 0.5 * dx);
            grid.set_velocity_z(i, j, Velocity::new(amp * mz * phz));
            let (sxx, szz, _) = stress_at(0.5 * dt, x, z);
            grid.set_stress_xx(i, j, Pressure::new(sxx));
            grid.set_stress_zz(i, j, Pressure::new(szz));
            let (_, _, sxz_s) = stress_at(0.5 * dt, x + 0.5 * dx, z + 0.5 * dx);
            grid.set_stress_xz(i, j, Pressure::new(sxz_s));
        }
    }
    for _ in 0..steps {
        grid.step();
    }
    let t = grid.time().value();
    let mut err2 = 0.0;
    let mut ref2 = 0.0;
    for i in 0..n {
        let x = i as f64 * dx;
        for j in 0..n {
            let z = j as f64 * dx;
            let wx = amp * mx * phase(t, x + 0.5 * dx, z);
            let wz = amp * mz * phase(t, x, z + 0.5 * dx);
            let gx = grid.velocity_x(i, j).value();
            let gz = grid.velocity_z(i, j).value();
            err2 += (gx - wx) * (gx - wx) + (gz - wz) * (gz - wz);
            ref2 += wx * wx + wz * wz;
        }
    }
    (err2 / ref2).sqrt()
}

#[test]
fn psv_plane_waves_p_and_sv_converge_at_second_order() {
    for &sv in &[false, true] {
        let mut errs = Vec::new();
        for &n in &[32usize, 64, 128] {
            let steps = 80 * n / 32;
            let e = run_psv_plane(n, steps, 0.25, sv);
            println!(
                "P-SV {} n={n} rel_L2_err={e:e}",
                if sv { "SV" } else { "P" }
            );
            errs.push(e);
        }
        let o1 = (errs[0] / errs[1]).log2();
        let o2 = (errs[1] / errs[2]).log2();
        println!(
            "P-SV {} orders {o1:.3}, {o2:.3}",
            if sv { "SV" } else { "P" }
        );
        assert!(errs[2] < errs[1] && errs[1] < errs[0]);
        assert!(o1 > 1.7 && o1 < 2.3, "o1 {o1}");
        assert!(o2 > 1.7 && o2 < 2.3, "o2 {o2}");
        assert!(errs[2] < 1e-3);
    }
}

#[test]
fn psv_energy_is_conserved_in_the_periodic_grid() {
    let m = ps_medium();
    let vs = m.vs().value();
    let vp = m.vp().value();
    let lambda = m.lambda.value();
    let mu = m.mu.value();
    let n = 32usize;
    let l = 1000.0;
    let dx = l / n as f64;
    let dt_limit = 1.0 / (vp * (2.0 / (dx * dx)).sqrt());
    let dt = 0.1 * dt_limit;
    let kx = 2.0 * PI / l;
    let kz = 2.0 * PI / l;
    let k = (kx * kx + kz * kz).sqrt();
    let nx_dir = kx / k;
    let nz_dir = kz / k;
    let omega = vp * k;
    let c = vp;
    let mut grid = PsvGrid::new(
        n,
        n,
        Length::new(dx),
        Length::new(dx),
        Time::new(dt),
        &m,
        PsvBoundary::Periodic,
    )
    .unwrap();
    let phase = |t: f64, x: f64, z: f64| (omega * t - kx * x - kz * z).sin();
    for i in 0..n {
        let x = i as f64 * dx;
        for j in 0..n {
            let z = j as f64 * dx;
            grid.set_velocity_x(i, j, Velocity::new(nx_dir * phase(0.0, x + 0.5 * dx, z)));
            grid.set_velocity_z(i, j, Velocity::new(nz_dir * phase(0.0, x, z + 0.5 * dx)));
            let ph = phase(0.5 * dt, x, z);
            grid.set_stress_xx(
                i,
                j,
                Pressure::new(-(ph / c) * (lambda + 2.0 * mu * nx_dir * nx_dir)),
            );
            grid.set_stress_zz(
                i,
                j,
                Pressure::new(-(ph / c) * (lambda + 2.0 * mu * nz_dir * nz_dir)),
            );
            let phh = phase(0.5 * dt, x + 0.5 * dx, z + 0.5 * dx);
            grid.set_stress_xz(i, j, Pressure::new(-(2.0 * mu / c) * phh * nx_dir * nz_dir));
        }
    }
    let e0 = grid.energy().value();
    let mut min_e = e0;
    let mut max_e = e0;
    for _ in 0..300 {
        grid.step();
        let e = grid.energy().value();
        min_e = min_e.min(e);
        max_e = max_e.max(e);
    }
    let rel = (max_e - min_e) / e0;
    println!("P-SV energy e0={e0:e} relative swing={rel:e} vs={vs}");
    assert!(rel < 1e-4, "P-SV energy relative swing {rel}");
}

// ---------------------------------------------------------------------------
// Free-surface Rayleigh wave
// ---------------------------------------------------------------------------

#[test]
fn free_surface_point_force_launches_a_surface_wave_near_the_rayleigh_speed() {
    let m = ps_medium();
    let vs = m.vs().value();
    let vp = m.vp().value();
    let expected_ratio = 0.9194016867619661;
    let expected_c = expected_ratio * vs;
    let dx = 5.0_f64;
    let nx = 320usize;
    let nz = 140usize;
    let dt_limit = 1.0 / (vp * (2.0 / (dx * dx)).sqrt());
    let dt = 0.4 * dt_limit;
    let width = 40usize;
    let strength = 0.25;
    let mut grid = PsvGrid::new(
        nx,
        nz,
        Length::new(dx),
        Length::new(dx),
        Time::new(dt),
        &m,
        PsvBoundary::FreeSurfaceAbsorbing { width, strength },
    )
    .unwrap();
    let src_i = 120;
    let rec1_i = 180; // 300 m from the source
    let rec2_i = 240; // 600 m from the source
    let f0 = 8.0;
    let t0 = 1.2 / f0;
    let total_time = 0.50;
    let steps = (total_time / dt) as usize;
    let amp = 1.0e-3;
    let mut tr1 = Vec::with_capacity(steps);
    let mut tr2 = Vec::with_capacity(steps);
    for s in 0..steps {
        let t = s as f64 * dt;
        let force = amp * ricker(t, t0, f0) * dt;
        grid.add_velocity_z(src_i, 0, Velocity::new(force));
        grid.step();
        // Free-surface normal traction stays exactly zero.
        assert_eq!(grid.stress_zz(30, 0).value(), 0.0);
        tr1.push(grid.velocity_z(rec1_i, 0).value());
        tr2.push(grid.velocity_z(rec2_i, 0).value());
    }
    // Cross-correlate the two receiver traces to find the travel-time lag. The S body wave
    // arrives only ~9 ms before the Rayleigh wave at the nearer receiver (300 m), so its
    // overlap biases the correlation lag low by about 2 %; the eigenfunction test below
    // measures the propagation speed without body-wave interference.
    let max_lag = steps / 2;
    let mut best_lag = 0isize;
    let mut best_corr = f64::NEG_INFINITY;
    for lag in 0..max_lag {
        let mut c = 0.0;
        for i in 0..steps - lag {
            c += tr1[i] * tr2[i + lag];
        }
        if c > best_corr {
            best_corr = c;
            best_lag = lag as isize;
        }
    }
    let lag_time = best_lag as f64 * dt;
    let distance = (rec2_i - rec1_i) as f64 * dx;
    let measured_c = distance / lag_time;
    println!(
        "Rayleigh lag={best_lag} dt={dt:e} lag_t={lag_time:e} c={measured_c:.2} expected={expected_c:.2} ratio={:.4}",
        measured_c / vs
    );
    let rel = (measured_c - expected_c).abs() / expected_c;
    assert!(rel < 0.03, "Rayleigh speed relative error {rel}");
}

// ---------------------------------------------------------------------------
// Rayleigh eigenfunction initial condition (free surface + exact speed)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Cx {
    re: f64,
    im: f64,
}

impl Cx {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn add(self, other: Cx) -> Cx {
        Cx::new(self.re + other.re, self.im + other.im)
    }
    fn scale(self, a: f64) -> Cx {
        Cx::new(self.re * a, self.im * a)
    }
    fn mul(self, other: Cx) -> Cx {
        Cx::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
    /// Real part of `self * exp(i theta)`.
    fn real_at(self, theta: f64) -> f64 {
        self.re * theta.cos() - self.im * theta.sin()
    }
}

struct RayleighContext {
    k: f64,
    lambda: f64,
    mu: f64,
    vp: f64,
    vs: f64,
}

impl RayleighContext {
    fn eval(&self, x: f64, z: f64, t: f64, c: f64) -> (f64, f64, f64, f64, f64) {
        let k = self.k;
        let omega = c * k;
        let lambda = self.lambda;
        let mu = self.mu;
        let vp = self.vp;
        let vs = self.vs;
        // Potentials phi = A exp(-alpha z) exp(i theta), psi = B exp(-beta z) exp(i theta),
        // theta = k x - omega t, A = 1, B = -i b,
        // b = k (2 - r^2) / (2 beta), r = c / vs (Rayleigh roots).
        let r = c / vs;
        let alpha = k * (1.0 - c * c / (vp * vp)).sqrt();
        let beta = k * (1.0 - r * r).sqrt();
        let b = k * (2.0 - r * r) / (2.0 * beta);
        let e_a = (-alpha * z).exp();
        let e_b = (-beta * z).exp();
        let theta = k * x - omega * t;
        let i_unit = Cx::new(0.0, 1.0);
        let a_amp = Cx::new(1.0, 0.0);
        let b_amp = Cx::new(0.0, -b);

        // Displacement spatial coefficients:
        // u_x = (i k A e^{-a z} + beta B e^{-b z}) e^{i theta}
        // u_z = (-a A e^{-a z} + i k B e^{-b z}) e^{i theta}
        let ux_amp = i_unit
            .scale(k * e_a)
            .mul(a_amp)
            .add(b_amp.scale(beta * e_b));
        let uz_amp = a_amp
            .scale(-alpha * e_a)
            .add(i_unit.mul(b_amp).scale(k * e_b));
        // velocity = d/dt = -i omega times displacement.
        let vx_amp = i_unit.scale(-omega).mul(ux_amp);
        let vz_amp = i_unit.scale(-omega).mul(uz_amp);

        // Stress spatial coefficients (from derivatives of the potentials).
        let div_coeff = (alpha * alpha - k * k) * e_a;
        let dux_dx_amp = i_unit.scale(k).mul(ux_amp); // derivative in x multiplies by i k
        let duz_dz_coeff_a = alpha * alpha * e_a;
        let duz_dz_coeff_b = Cx::new(0.0, -k * beta).mul(b_amp).scale(e_b);
        let duz_dz_amp = a_amp.scale(duz_dz_coeff_a).add(duz_dz_coeff_b);
        let div_amp = a_amp.scale(div_coeff);
        let sxx_amp = div_amp.scale(lambda).add(dux_dx_amp.scale(2.0 * mu));
        let szz_amp = div_amp.scale(lambda).add(duz_dz_amp.scale(2.0 * mu));
        // sigma_xz = mu (du_x/dz + du_z/dx)
        // du_x/dz: derivative of i k A e^{-a z} + beta B e^{-b z}
        let dux_dz = i_unit
            .scale(k)
            .mul(a_amp)
            .scale(-alpha * e_a)
            .add(b_amp.scale(-beta * beta * e_b));
        let duz_dx = uz_amp.mul(i_unit.scale(k));
        let sxz_amp = dux_dz.add(duz_dx).scale(mu);

        let vx = vx_amp.real_at(theta);
        let vz = vz_amp.real_at(theta);
        let sxx = sxx_amp.real_at(theta);
        let szz = szz_amp.real_at(theta);
        let sxz = sxz_amp.real_at(theta);
        (vx, vz, sxx, szz, sxz)
    }
}

#[test]
fn analytical_rayleigh_eigenfunction_propagates_at_the_rayleigh_speed() {
    let m = ps_medium();
    let lambda = m.lambda.value();
    let mu = m.mu.value();
    let vp = m.vp().value();
    let vs = m.vs().value();
    let c = 0.9194016867619661 * vs;
    let wavelength = 400.0;
    let k = 2.0 * PI / wavelength;
    let ctx = RayleighContext {
        k,
        lambda,
        mu,
        vp,
        vs,
    };
    let dx = 5.0_f64;
    let nx = 300usize;
    let nz = 200usize;
    let dt_limit = 1.0 / (vp * (2.0 / (dx * dx)).sqrt());
    let dt = 0.3 * dt_limit;
    let width = 30usize;
    let strength = 0.25;
    let mut grid = PsvGrid::new(
        nx,
        nz,
        Length::new(dx),
        Length::new(dx),
        Time::new(dt),
        &m,
        PsvBoundary::FreeSurfaceAbsorbing { width, strength },
    )
    .unwrap();
    for i in 0..nx {
        let x = i as f64 * dx;
        for j in 0..nz {
            let z = j as f64 * dx;
            let (vx, _, _, _, _) = ctx.eval(x + 0.5 * dx, z, 0.0, c);
            let (_, vz, _, _, _) = ctx.eval(x, z + 0.5 * dx, 0.0, c);
            grid.set_velocity_x(i, j, Velocity::new(vx));
            grid.set_velocity_z(i, j, Velocity::new(vz));
            let (_, _, sxx, szz, _) = ctx.eval(x, z, 0.5 * dt, c);
            grid.set_stress_xx(i, j, Pressure::new(sxx));
            grid.set_stress_zz(i, j, Pressure::new(szz));
            let (_, _, _, _, sxz) = ctx.eval(x + 0.5 * dx, z + 0.5 * dx, 0.5 * dt, c);
            grid.set_stress_xz(i, j, Pressure::new(sxz));
        }
    }
    // Propagate the analytic Rayleigh eigenfunction (sampled at the staggered grid points) and
    // then compare the evolved velocity field with the analytic eigenfunction for candidate
    // propagation speeds; the residual minimum identifies the discrete Rayleigh speed.
    let total_time = 0.04;
    let steps = (total_time / dt).round() as usize;
    for _ in 0..steps {
        grid.step();
    }
    let t = grid.time().value();
    // Compare the evolved velocity field with the analytic eigenfunction at several candidate
    // speeds; the residual should be smallest near c_R = 0.9194 V_s.
    let residual = |grid: &PsvGrid, cand: f64| -> f64 {
        let mut e2 = 0.0;
        let mut r2 = 0.0;
        for i in 90..nx - 90 {
            let x = i as f64 * dx;
            for j in 0..100 {
                let z = j as f64 * dx;
                let (wx, _, _, _, _) = ctx.eval(x + 0.5 * dx, z, t, cand);
                let (_, wz, _, _, _) = ctx.eval(x, z + 0.5 * dx, t, cand);
                let gx = grid.velocity_x(i, j).value();
                let gz = grid.velocity_z(i, j).value();
                e2 += (gx - wx) * (gx - wx) + (gz - wz) * (gz - wz);
                r2 += wx * wx + wz * wz;
            }
        }
        (e2 / r2).sqrt()
    };
    let r_expected = residual(&grid, c);
    let mut best_c = c;
    let mut best_r = r_expected;
    for n in -30..=30 {
        let cand = (0.9194016867619661 + n as f64 * 0.0005) * vs;
        let r = residual(&grid, cand);
        if r < best_r {
            best_r = r;
            best_c = cand;
        }
    }
    let r_slower = residual(&grid, 0.90 * vs);
    let r_faster = residual(&grid, 0.94 * vs);
    println!(
        "Rayleigh eigenfunction t={t} r_expected={r_expected:e} best_ratio={:.5} best_r={best_r:e} r0.90={r_slower:e} r0.94={r_faster:e}",
        best_c / vs
    );
    assert!(r_expected < 0.005, "propagated residual {r_expected}");
    assert!(r_slower > r_expected, "slower candidate was not worse");
    assert!(r_faster > r_expected, "faster candidate was not worse");
    assert!((best_c / vs - 0.9194016867619661).abs() < 0.005);
}
