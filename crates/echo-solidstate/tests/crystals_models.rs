//! Model tests of echo-solidstate crystals (T-0403).

use echo_core::units::{Length, Temperature, Time};
use echo_solidstate::crystals::amorphous::{
    debye_scattering, dense_random_cluster, orientational_scattering,
};
use echo_solidstate::crystals::defect::edge_dislocation_stress;
use echo_solidstate::crystals::diffusion::{
    diffusion_coefficient, erfc, erfc_profile, implicit_diffusion_1d,
};
use echo_solidstate::crystals::phonon::{
    callaway_conductivity, chain_dispersion, debye_heat_capacity,
};
use echo_solidstate::crystals::quasicrystal::{
    cut_and_project, diffraction_intensity, penrose_rhombus_area_ratio,
};
use echo_solidstate::crystals::structure::{diamond_density, diamond_intensity_sq};

#[test]
fn erfc_matches_known_values_and_diffusion_profile() {
    assert!((erfc(0.0) - 1.0).abs() < 1e-15);
    assert!((erfc(1.0) - 0.157_299_207_050_285_5).abs() < 1e-12);
    assert!((erfc(2.0) - 0.004_677_734_981_047_103).abs() < 1e-12);
    assert!((erfc(5.0) - 1.537_459_773_368_681e-12).abs() < 1e-15);
    let d: f64 = 1.5e-11;
    let t = Time::new(1000.0);
    let x = Length::new(2.0 * (d * t.value()).sqrt());
    let c = erfc_profile(x, t, d, 1.0).unwrap();
    assert!((c - 0.157_299_207_050_285_5).abs() < 1e-12);
}

#[test]
fn implicit_diffusion_converges_to_the_erfc_solution() {
    let d: f64 = 1.5e-11;
    let t = 1000.0;
    let sqrt_dt = (d * t).sqrt();
    let nodes = 301;
    let length = Length::new(6.0 * sqrt_dt);
    let steps = 400;
    let c =
        implicit_diffusion_1d(nodes, length, d, Time::new(t / steps as f64), steps, 1.0).unwrap();
    let dx = length.value() / (nodes - 1) as f64;
    let idx = ((2.0 * sqrt_dt) / dx).round() as usize;
    let analytic = erfc_profile(Length::new(idx as f64 * dx), Time::new(t), d, 1.0).unwrap();
    assert!((c[idx] - analytic).abs() < 5e-3, "{} vs {analytic}", c[idx]);
    assert!(c[0] == 1.0 && c[nodes - 1] == 0.0);
}

#[test]
fn arrhenius_conductivity_and_density_are_physical() {
    let r = 8.314_462_618;
    let d1 = diffusion_coefficient(2.3e-5, 1.42e5, r, Temperature::new(1000.0)).unwrap();
    let d2 = diffusion_coefficient(2.3e-5, 1.42e5, r, Temperature::new(1400.0)).unwrap();
    let slope = (d2.ln() - d1.ln()) / (1.0 / 1400.0 - 1.0 / 1000.0);
    assert!((slope + 1.42e5 / r).abs() < 1e-6);
    let rho = diamond_density(Length::new(5.431e-10), 0.028_085_5, 6.022_140_76e23).unwrap();
    assert!((rho - 2329.0).abs() < 8.0, "{rho}");
}

#[test]
fn structure_factor_obeys_diamond_extinction() {
    assert!((diamond_intensity_sq(1, 1, 1) - 32.0).abs() < 1e-10);
    assert!(diamond_intensity_sq(2, 0, 0).abs() < 1e-10);
    assert!((diamond_intensity_sq(2, 2, 0) - 64.0).abs() < 1e-10);
    assert!(diamond_intensity_sq(4, 2, 0).abs() < 1e-10);
    assert!((diamond_intensity_sq(4, 0, 0) - 64.0).abs() < 1e-10);
}

#[test]
fn debye_and_orientational_scattering_agree() {
    let bond = 2.2e-10;
    let cluster = dense_random_cluster(40, 5.5 * bond, bond, 7).unwrap();
    let n = cluster.len() as f64;
    let i0 = debye_scattering(1.0e5, &cluster, 1.0).unwrap();
    assert!((i0 / (n * n) - 1.0).abs() < 1e-6);
    let q = 1.5e10;
    let a = debye_scattering(q, &cluster, 1.0).unwrap() / (n * n);
    let b = orientational_scattering(q, &cluster, 1.0, 6000, 8).unwrap() / (n * n);
    assert!((a - b).abs() / a < 0.08, "{a} vs {b}");
}

#[test]
fn quasicrystal_has_tenfold_diffraction_symmetry() {
    let points = cut_and_project(0.8, 5, 6.0).unwrap();
    assert!(points.len() > 50);
    let q = 4.6;
    let i0 = diffraction_intensity([q, 0.0], &points);
    for k in 1..10 {
        let angle = core::f64::consts::TAU * k as f64 / 10.0;
        let i1 = diffraction_intensity([q * angle.cos(), q * angle.sin()], &points);
        assert!((i0 - i1).abs() < 1e-15, "{i0} vs {i1}");
    }
    let ratio = penrose_rhombus_area_ratio();
    assert!((ratio - 1.618_033_988_749_895).abs() < 1e-14);
}

#[test]
fn phonon_limits_and_dislocation_equilibrium() {
    let k_b = 1.380_649e-23;
    let theta = Temperature::new(645.0);
    let high = debye_heat_capacity(Temperature::new(64_500.0), theta, 1.0, k_b).unwrap() / k_b;
    assert!((high - 3.0).abs() < 1e-4, "{high}");
    let low = debye_heat_capacity(Temperature::new(6.45), theta, 1.0, k_b).unwrap() / k_b;
    let expected = 12.0 * core::f64::consts::PI.powi(4) / 5.0 * 0.01_f64.powi(3);
    assert!((low - expected).abs() / expected < 1e-3);
    let omega_edge = chain_dispersion(
        core::f64::consts::PI / 5.431e-10,
        Length::new(5.431e-10),
        20.0,
        1.0,
    )
    .unwrap();
    assert!((omega_edge - 2.0 * 20.0_f64.sqrt()).abs() < 1e-9);

    let k = callaway_conductivity(
        Temperature::new(300.0),
        theta,
        5500.0,
        4.37e-19,
        Length::new(1.0e-3),
        k_b,
        1.054_571_817_646_156e-34,
    )
    .unwrap();
    assert!(k.is_finite() && k > 0.0);

    let (x, y) = (2.0e-9_f64, 1.3e-9_f64);
    let h = 1.0e-13;
    let (sxp, _, _) = edge_dislocation_stress(
        4.8e10,
        0.34,
        Length::new(2.556e-10),
        Length::new(x + h),
        Length::new(y),
    )
    .unwrap();
    let (sxm, _, _) = edge_dislocation_stress(
        4.8e10,
        0.34,
        Length::new(2.556e-10),
        Length::new(x - h),
        Length::new(y),
    )
    .unwrap();
    let (_, _, sxyp) = edge_dislocation_stress(
        4.8e10,
        0.34,
        Length::new(2.556e-10),
        Length::new(x),
        Length::new(y + h),
    )
    .unwrap();
    let (_, _, sxym) = edge_dislocation_stress(
        4.8e10,
        0.34,
        Length::new(2.556e-10),
        Length::new(x),
        Length::new(y - h),
    )
    .unwrap();
    let div = (sxp - sxm) / (2.0 * h) + (sxyp - sxym) / (2.0 * h);
    let d_prefactor = 4.8e10 * 2.556e-10 / (2.0 * core::f64::consts::PI * (1.0 - 0.34));
    let r = (x * x + y * y).sqrt();
    assert!(
        (div.abs() * r * r / d_prefactor) < 1e-6,
        "divergence {div:e}"
    );
}
