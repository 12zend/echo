//! Rigid half-plane in the 2-D staggered FDTD, compared with Sommerfeld's exact
//! solution (`waves::diffraction`).
//!
//! Setup: a harmonic plane wave enters from the top wall and travels downward
//! (`θ₀ = π/2`). A rigid plate (blocked y-faces) lies along the row through the
//! centre, from the centre column to the right. Its edge is the origin. The
//! field in the shadow (below the plate, right of the edge) is compared with the
//! Sommerfeld Neumann solution at the same `(kr, θ)`. A second run without the
//! plate gives the incident amplitude at each probe, so only the ratio is used.
//!
//! Terms: PH-17-009, PH-17-032

use core::f64::consts::PI;

use echo_acoustics::waves::Impedance;
use echo_acoustics::waves::Medium;
use echo_acoustics::waves::diffraction::half_plane_neumann;
use echo_acoustics::waves::fdtd::{Grid2d, Side};
use echo_acoustics::waves::transfer::Complex;
use echo_core::units::{Density, Length, Pressure, Velocity};

const C: f64 = 343.0;
const RHO: f64 = 1.204;

/// Steady complex amplitudes (`p = Re(A e^{−iωt})`) at the probe cells.
fn steady_amplitudes(with_plate: bool, probes: &[(usize, usize)]) -> (f64, Vec<Complex>) {
    let f = 1000.0;
    let spp = 40.0;
    let h = 2.0 * C / (f * spp);
    let n = 260usize;
    let c0 = n / 2;
    let medium = Medium::new(Density::new(RHO), Velocity::new(C));
    let mut g = Grid2d::new(n, n, Length::new(h), medium, 0.5)
        .unwrap()
        .with_sponge(2 * spp as usize, 2000.0);
    let rho_c = RHO * C;
    for side in [Side::Left, Side::Right, Side::Bottom, Side::Top] {
        g.set_wall_impedance(side, Impedance::new(rho_c));
    }
    if with_plate {
        // Rigid plate: blocked y-faces at row c0 from column c0 to the boundary.
        for i in c0..n {
            g.block_y_face(i, c0);
        }
    }
    let omega = 2.0 * PI * f;
    let transient = (20.0 * spp) as u64;
    let window = (10.0 * spp) as u64;
    let mut acc = vec![Complex::new(0.0, 0.0); probes.len()];
    for step in 0..(transient + window) {
        let t = g.time().value();
        // Unit-amplitude plane wave injected through the top wall.
        g.set_drive(Side::Top, Pressure::new((omega * t).sin()));
        g.step();
        if step >= transient {
            let t_now = g.time().value();
            let e = Complex::new((omega * t_now).cos(), (omega * t_now).sin());
            for (a, &(i, j)) in acc.iter_mut().zip(probes.iter()) {
                *a = *a + Complex::new(g.pressure(i, j).value(), 0.0) * e;
            }
        }
    }
    let scale = 2.0 / window as f64;
    (
        h,
        acc.into_iter()
            .map(|a| a * Complex::new(scale, 0.0))
            .collect(),
    )
}

#[test]
fn shadow_field_matches_the_sommerfeld_solution() {
    let n = 260usize;
    let c0 = n / 2;
    let f = 1000.0;
    let spp = 40.0;
    let h = 2.0 * C / (f * spp);
    let lambda = C / f;
    let k = 2.0 * PI / lambda;
    // Probes in the shadow at θ = 7π/4 (below the plate, right of the edge).
    let mut probes = Vec::new();
    let mut geom = Vec::new();
    for r_lambda in [2.0, 3.0] {
        let r = r_lambda * lambda;
        let di = (r / (2f64.sqrt() * h)).round() as usize;
        let i = c0 + di;
        let j = c0 - di;
        // Probe position relative to the edge, using the cell centre.
        let dx = (i as f64 + 0.5) * h - c0 as f64 * h;
        let dy = (j as f64 + 0.5) * h - c0 as f64 * h;
        probes.push((i, j));
        geom.push(((dx * dx + dy * dy).sqrt(), dy.atan2(dx)));
    }
    let (_, with_plate) = steady_amplitudes(true, &probes);
    let (_, reference) = steady_amplitudes(false, &probes);
    for (idx, ((r, theta), (a_plate, a_ref))) in geom
        .iter()
        .zip(with_plate.iter().zip(reference.iter()))
        .enumerate()
    {
        let fdtd = (*a_plate / *a_ref).abs();
        let theta = if *theta < 0.0 {
            *theta + 2.0 * PI
        } else {
            *theta
        };
        let exact = half_plane_neumann(k * r, theta, PI / 2.0).abs();
        let rel = (fdtd / exact - 1.0).abs();
        eprintln!(
            "probe {idx}: kr = {:.2}, θ = {:.3} rad: |u| FDTD {fdtd:.4}, Sommerfeld {exact:.4}, rel {rel:.3}",
            k * r,
            theta
        );
        assert!(rel < 0.1, "probe {idx}: FDTD {fdtd} vs exact {exact}");
    }
}
