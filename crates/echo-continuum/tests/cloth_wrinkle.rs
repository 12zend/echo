//! Stretched-sheet wrinkle test and the Cerda-Mahadevan (2003) law.
//!
//! Terms: PH-04-062, PH-04-063

use echo_continuum::cloth::{
    ArealDensity, ClothSystem, LineTension, MinimizeOptions, SheetMaterial, TriangularMesh,
    cerda_mahadevan_strained_wavelength, cerda_mahadevan_wavelength,
};
use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Energy, Length, Pressure};

fn grid(width: f64, height: f64, nx: usize, ny: usize) -> TriangularMesh {
    TriangularMesh::rectangular_grid(Length::new(width), Length::new(height), nx, ny).expect("grid")
}

#[test]
fn cerda_mahadevan_formula_matches_published_forms() {
    // PRL 90, 074302 (2003), Eq. (5): lambda = 2 sqrt(pi) (B/T)^(1/4) L^(1/2)
    // and the stretched-sheet form
    // lambda = (2 pi L t)^(1/2) / [3 (1 - nu^2) gamma]^(1/4),
    // with B = E t^3 / [12 (1 - nu^2)] and T = E t gamma.
    let e = 2.0e9_f64;
    let nu = 0.3_f64;
    let t = 1.0e-4_f64;
    let gamma = 0.08_f64;
    let l = 0.2_f64;
    let b = e * t * t * t / (12.0 * (1.0 - nu * nu));
    let tension = e * t * gamma;
    let lam_general =
        cerda_mahadevan_wavelength(Energy::new(b), LineTension::new(tension), Length::new(l))
            .value();
    let lam_strained = cerda_mahadevan_strained_wavelength(
        Dimensionless::new(nu),
        Length::new(t),
        Dimensionless::new(gamma),
        Length::new(l),
    )
    .value();
    let printed =
        (2.0 * core::f64::consts::PI * l * t).sqrt() / (3.0 * (1.0 - nu * nu) * gamma).powf(0.25);
    assert!((lam_general - printed).abs() / printed < 1.0e-14);
    assert!((lam_strained - printed).abs() / printed < 1.0e-14);
    // Scaling exponents: lambda proportional to B^(1/4) T^(-1/4) L^(1/2).
    let four_b = cerda_mahadevan_wavelength(
        Energy::new(16.0 * b),
        LineTension::new(tension),
        Length::new(l),
    )
    .value();
    assert!((four_b / lam_general - 2.0).abs() < 1.0e-12);
    let sixteen_t = cerda_mahadevan_wavelength(
        Energy::new(b),
        LineTension::new(16.0 * tension),
        Length::new(l),
    )
    .value();
    assert!((sixteen_t / lam_general - 0.5).abs() < 1.0e-12);
    let four_l = cerda_mahadevan_wavelength(
        Energy::new(b),
        LineTension::new(tension),
        Length::new(4.0 * l),
    )
    .value();
    assert!((four_l / lam_general - 2.0).abs() < 1.0e-12);
}

#[test]
fn stretched_sheet_wrinkle_wavelength_follows_cerda_mahadevan() {
    // Rectangular sheet (length L along x, width W along y, thickness t)
    // held in a stretched/compressed rectangular frame; the interior buckles
    // into transverse wrinkles. The published rule with the sheet parameters
    // gives lambda ~ 12.46 mm.
    let l = 0.1_f64;
    let w = 0.04_f64;
    let gamma = 0.06_f64;
    let delta = 0.025_f64;
    let nu = 0.3_f64;
    let t = 1.0e-4_f64;
    let e = 1.0e6_f64;
    let nx = 8usize;
    let ny = 24usize;
    let mesh = grid(l, w, nx, ny);
    let b = e * t * t * t / (12.0 * (1.0 - nu * nu));
    let mat = SheetMaterial::isotropic(
        Pressure::new(e),
        Dimensionless::new(nu),
        Length::new(t),
        ArealDensity::new(0.15),
        Energy::new(b),
    )
    .expect("material");
    let mut sys = ClothSystem::new(mesh.clone(), mat).expect("system");
    let rng = Rng::new(1234, 5);
    let positions: Vec<Vec3<f64>> = mesh
        .rest_positions()
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let on_boundary = p[0] == 0.0 || p[0] == l || p[1] == 0.0 || p[1] == w;
            let z = if on_boundary {
                0.0
            } else {
                1.0e-4 * (rng.uniform_f64(i as u32, 0, 0) - 0.5)
            };
            let x = (1.0 + gamma) * p[0];
            let y = (1.0 - delta) * (p[1] - 0.5 * w) + 0.5 * w;
            Vec3::new(x, y, z)
        })
        .collect();
    sys.set_positions(&positions).expect("positions");
    for j in 0..=ny {
        for i in 0..=nx {
            if i == 0 || i == nx || j == 0 || j == ny {
                sys.fix_vertex(j * (nx + 1) + i, true).expect("fix");
            }
        }
    }
    let opts = MinimizeOptions {
        max_iterations: 60,
        max_cg_iterations: 4000,
        force_tolerance: 1.0e-5,
        cg_relative_tolerance: 1.0e-6,
        ..MinimizeOptions::default()
    };
    let stats = sys.minimize_energy(&opts).expect("static wrinkle solve");
    assert!(stats.converged);
    let pos = sys.positions();
    let mid_i = nx / 2;
    let mut line = Vec::with_capacity(ny + 1);
    for j in 0..=ny {
        line.push(pos[j * (nx + 1) + mid_i].z);
    }
    assert!(line[0].abs() < 1.0e-12 && line[ny].abs() < 1.0e-12);
    let max_abs = line.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    assert!(
        max_abs > 1.0e-5,
        "sheet did not wrinkle: amplitude {max_abs:e}"
    );
    // Sine series in y because z = 0 on the two y edges; the dominant mode m
    // has wavelength 2 W / m.
    let mut best_m = 0usize;
    let mut best_amp = 0.0_f64;
    for m in 1..ny {
        let mut num = 0.0;
        let mut den = 0.0;
        for (j, z) in line.iter().enumerate() {
            let basis = (core::f64::consts::PI * m as f64 * j as f64 / ny as f64).sin();
            num += *z * basis;
            den += basis * basis;
        }
        let amp = (num / den).abs();
        if amp > best_amp {
            best_amp = amp;
            best_m = m;
        }
    }
    assert!(best_m >= 2, "dominant mode too low: m={best_m}");
    let measured = 2.0 * w / best_m as f64;
    let predicted = cerda_mahadevan_strained_wavelength(
        Dimensionless::new(nu),
        Length::new(t),
        Dimensionless::new(gamma),
        Length::new(l),
    )
    .value();
    let rel = (measured - predicted).abs() / predicted;
    println!(
        "wrinkle mode m={best_m} amp={best_amp:e} measured={measured:e} predicted={predicted:e} rel={rel:e} max_z={max_abs:e}"
    );
    // The finite sheet width quantises the transverse mode (here m = 7
    // half-waves across W; the continuous optimum is m ~ 6.4), and the
    // discrete stencil at ~7 elements per wavelength underestimates the
    // curvature energy by about 10 %. Both shift the selected wavelength by
    // less than 10 %; the exact continuum coefficient is tested above.
    assert!(
        rel < 0.10,
        "wrinkle wavelength {measured:e} m (mode m={best_m}) vs Cerda-Mahadevan {predicted:e} m (rel {rel:e})"
    );
}
