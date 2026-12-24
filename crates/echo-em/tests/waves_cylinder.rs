//! Scattering of a plane wave by a perfectly conducting circular cylinder in FDTD, against the
//! 2D Mie series, for three grid resolutions.
//!
//! Method. The scattered field is the difference of two runs (with and without the cylinder).
//! Its phasor is sampled on a circle of radius `R` around the cylinder (bilinear interpolation
//! of the grid values; the radial derivative by central differences over one cell). The far
//! field is obtained by the 2D near-to-far transform (`waves::nfft2d`). With the far field
//! normalized by the incident amplitude, `dsigma/dphi = |F|^2 / (8 pi k)` and
//! `Q_sca = sigma / (2 a)`.
//!
//! The cylinder is a staircase of cells, so the boundary is first order. The Mie reference
//! is taken at the area-equivalent radius `a_eff = sqrt(N_cells / pi)` of the staircase.
//! The `E` (Ez = 0 on the surface) case is compared.
//!
//! The test is `#[ignore]` (the finest grid takes tens of seconds); it is run explicitly with
//! `cargo test -p echo-em --test waves_cylinder -- --ignored --nocapture`.
//!
//! Terms: PH-07-031, PH-07-026

use echo_core::units::Length;
use echo_em::waves::fdtd::{Edge, Grid, GridConfig, Polarization};
use echo_em::waves::mie2d::{Complex, CylinderPolarization, efficiencies};
use echo_em::waves::nfft2d::{CircleSample, far_field_factor};

const PML: usize = 24;
const N_CIRCLE: usize = 256;

fn bilinear(g: &Grid, x: f64, y: f64) -> f64 {
    let (i0, j0) = (x.floor() as usize, y.floor() as usize);
    let (fx, fy) = (x - i0 as f64, y - j0 as f64);
    let v00 = g.primary(i0, j0);
    let v10 = g.primary(i0 + 1, j0);
    let v01 = g.primary(i0, j0 + 1);
    let v11 = g.primary(i0 + 1, j0 + 1);
    (1.0 - fx) * (1.0 - fy) * v00 + fx * (1.0 - fy) * v10 + (1.0 - fx) * fy * v01 + fx * fy * v11
}

/// Result of one run: the phasor at each sample (see `samples`) in the convention
/// `sum v_n exp(-i omega t_n)`.
struct Run {
    /// Phasors at the circle `R` (index `0..N`), at `R + 1` (`N..2N`), at `R - 1` (`2N..3N`).
    phasors: Vec<(f64, f64)>,
}

fn run(lambda: usize, cylinder: Option<(f64, f64, f64)>) -> Run {
    let period = 2 * lambda; // steps per period, S = 1/2
    let omega_dt = 2.0 * std::f64::consts::PI / period as f64;
    let n = 4 * lambda + 2 * PML;
    let (cx, cy) = (n as f64 / 2.0, n as f64 / 2.0);
    let mut g = Grid::new(GridConfig {
        nx: n,
        ny: n,
        dx: Length::new(1.0e-3),
        courant: 0.5,
        polarization: Polarization::Tm,
        x_edge: Edge::Pml(PML),
        y_edge: Edge::Pml(PML),
        pml_reflection: 1e-8,
    })
    .expect("valid grid");
    if let Some((ccx, ccy, a)) = cylinder {
        for j in 0..n {
            for i in 0..n {
                let (dx, dy) = (i as f64 - ccx, j as f64 - ccy);
                if dx * dx + dy * dy <= a * a {
                    g.set_pec_cell(i, j);
                }
            }
        }
    }
    let radius = 1.2 * lambda as f64;
    let ramp = 3 * period;
    let window = 4 * period;
    let total = ramp + window + 2 * n;
    let src = PML + 4;
    // Sample points: circle at R, R+1, R-1.
    let mut pts = Vec::with_capacity(3 * N_CIRCLE);
    for r in [radius, radius + 1.0, radius - 1.0] {
        for m in 0..N_CIRCLE {
            let th = 2.0 * std::f64::consts::PI * m as f64 / N_CIRCLE as f64;
            pts.push((cx + r * th.cos(), cy + r * th.sin()));
        }
    }
    let mut acc = vec![(0.0f64, 0.0f64); pts.len()];
    for step in 1..=total {
        g.step();
        let envelope = if step < ramp {
            (std::f64::consts::PI * step as f64 / (2.0 * ramp as f64))
                .sin()
                .powi(2)
        } else {
            1.0
        };
        let s = (omega_dt * step as f64).sin() * envelope;
        for j in 0..n {
            g.inject(src, j, s);
        }
        if step > total - window {
            let ph = omega_dt * step as f64;
            let (c, sn) = (ph.cos(), ph.sin());
            for (a, &(x, y)) in acc.iter_mut().zip(&pts) {
                let v = bilinear(&g, x, y);
                a.0 += v * c;
                a.1 -= v * sn;
            }
        }
    }
    Run { phasors: acc }
}

/// Converts a DFT phasor (convention `exp(-i omega t)` of the outgoing-wave formulas) for the
/// `e^{+i omega t}` DFT used here: the complex conjugate.
fn physical(p: (f64, f64)) -> Complex {
    Complex::new(p.0, -p.1)
}

#[test]
#[ignore = "slow: runs three FDTD grids, run with --ignored --nocapture"]
fn cylinder_cross_section_converges_towards_mie_as_the_grid_is_refined() {
    let ka_target = 1.0;
    eprintln!("lambda[cells]  a_eff[cells]  ka_eff  Q_fdtd     Q_mie      rel.err");
    let mut errs = Vec::new();
    for lambda in [20usize, 40, 80] {
        let k = 2.0 * std::f64::consts::PI / lambda as f64;
        let a_target = ka_target / k;
        let (cx, cy) = (
            (4 * lambda + 2 * PML) as f64 / 2.0,
            (4 * lambda + 2 * PML) as f64 / 2.0,
        );
        let reference = run(lambda, None);
        let total = run(lambda, Some((cx, cy, a_target)));
        // Staircase area and equivalent radius.
        let nn = 4 * lambda + 2 * PML;
        let mut count = 0usize;
        for j in 0..nn {
            for i in 0..nn {
                let (dx, dy) = (i as f64 - cx, j as f64 - cy);
                if dx * dx + dy * dy <= a_target * a_target {
                    count += 1;
                }
            }
        }
        let a_eff = (count as f64 / std::f64::consts::PI).sqrt();
        let ka_eff = k * a_eff;
        let radius = 1.2 * lambda as f64;
        // Incident amplitude: reference phasor at the incident side of the circle (theta = pi).
        let m_pi = N_CIRCLE / 2;
        let inc = {
            let r = reference.phasors[m_pi];
            (r.0 * r.0 + r.1 * r.1).sqrt()
        };
        let mut samples = Vec::with_capacity(N_CIRCLE);
        for m in 0..N_CIRCLE {
            let th = 2.0 * std::f64::consts::PI * m as f64 / N_CIRCLE as f64;
            let sc = |idx: usize| {
                let a = total.phasors[idx];
                let b = reference.phasors[idx];
                physical((a.0 - b.0, a.1 - b.1))
            };
            let u = sc(m);
            let up = sc(N_CIRCLE + m);
            let um = sc(2 * N_CIRCLE + m);
            // d/dr by central difference over 2 cells.
            let dudn = Complex::new((up.re - um.re) / 2.0, (up.im - um.im) / 2.0);
            samples.push(CircleSample { theta: th, u, dudn });
        }
        let m_phi = 360usize;
        let phis: Vec<f64> = (0..m_phi)
            .map(|j| 2.0 * std::f64::consts::PI * j as f64 / m_phi as f64)
            .collect();
        let f = far_field_factor(k, radius, &samples, &phis);
        let integral: f64 =
            f.iter().map(|c| c.norm_sqr()).sum::<f64>() * 2.0 * std::f64::consts::PI / m_phi as f64;
        let sigma = integral / (8.0 * std::f64::consts::PI * k) / (inc * inc);
        let q_fdtd = sigma / (2.0 * a_eff);
        let (q_mie, _) = efficiencies(CylinderPolarization::EParallel, 1.0e3, ka_eff);
        let rel = (q_fdtd - q_mie).abs() / q_mie;
        errs.push(rel);
        eprintln!(
            "{lambda:>12}  {a_eff:>11.3}  {ka_eff:>6.4}  {q_fdtd:>8.4}  {q_mie:>8.4}  {rel:>8.4}"
        );
    }
    eprintln!(
        "error ratios (20->40, 40->80): {:.2}, {:.2}",
        errs[0] / errs[1],
        errs[1] / errs[2]
    );
    // The staircase boundary is first order: each refinement should reduce the error.
    assert!(errs[2] < errs[0], "no convergence: {errs:?}");
}
