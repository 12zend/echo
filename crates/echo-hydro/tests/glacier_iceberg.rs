//! Iceberg buoyancy and static stability (PH-10-038).

use echo_core::units::{Acceleration, Density, Length, Volume};
use echo_hydro::glacier::iceberg::{
    Stability, block_mass, classify_rectangular, critical_width_over_height_rectangular,
    density_ratio, floating_draft, integrate_rectangular_buoyancy, metacentric_height_rectangular,
    weight_force,
};

const RHO_I: f64 = 917.0;
const RHO_W: f64 = 1025.0;
const G: f64 = 9.80665;

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn ice() -> Density<f64> {
    Density::new(RHO_I)
}
fn sea() -> Density<f64> {
    Density::new(RHO_W)
}

#[test]
fn buoyancy_force_balance_and_draft_ratio() {
    let r = density_ratio(ice(), sea()).unwrap().value();
    assert!(rel(r, RHO_I / RHO_W) < 1e-12);
    let width = 100.0;
    let length = 200.0;
    let height = 150.0;
    let draft = floating_draft(Length::new(height), ice(), sea())
        .unwrap()
        .value();
    assert!(rel(draft, r * height) < 1e-12);
    assert!(rel(draft, 134.195) < 1e-5, "draft={draft}");
    let total_volume = Volume::new(width * length * height);
    let submerged = Volume::new(width * length * draft);
    assert!(rel(submerged.value() / total_volume.value(), r) < 1e-12);
    let weight = weight_force(ice(), total_volume, Acceleration::new(G))
        .unwrap()
        .value();
    let buoyancy = weight_force(sea(), submerged, Acceleration::new(G))
        .unwrap()
        .value();
    assert!(
        rel(buoyancy, weight) < 1e-12,
        "buoyancy={buoyancy} weight={weight}"
    );
    let mass = block_mass(ice(), total_volume).unwrap().value();
    assert!(rel(mass, RHO_I * width * length * height) < 1e-12);
    // Ice denser than water cannot float.
    assert!(floating_draft(Length::new(10.0), Density::new(1100.0), sea()).is_err());
}

#[test]
fn rectangular_metacentric_height_matches_card_examples() {
    // B = 100 m, H = 150 m: unstable, GM = -1.69 m (exact r = 917/1025).
    let gm_tall =
        metacentric_height_rectangular(Length::new(100.0), Length::new(150.0), ice(), sea())
            .unwrap()
            .value();
    let r = RHO_I / RHO_W;
    let expected_tall = 75.0 * (r - 1.0) + 10_000.0 / (12.0 * r * 150.0);
    assert!(rel(gm_tall, expected_tall) < 1e-12);
    assert!(rel(gm_tall, -1.69) < 1e-2, "gm_tall={gm_tall}");
    // B = 100 m, H = 100 m: stable, GM ~ +4.05 m.
    let gm_wide =
        metacentric_height_rectangular(Length::new(100.0), Length::new(100.0), ice(), sea())
            .unwrap()
            .value();
    let expected_wide = 50.0 * (r - 1.0) + 10_000.0 / (12.0 * r * 100.0);
    assert!(rel(gm_wide, expected_wide) < 1e-12);
    assert!(gm_wide > 4.0 && gm_wide < 4.1, "gm_wide={gm_wide}");
    assert_eq!(
        classify_rectangular(Length::new(100.0), Length::new(150.0), ice(), sea()).unwrap(),
        Stability::Unstable
    );
    assert_eq!(
        classify_rectangular(Length::new(100.0), Length::new(100.0), ice(), sea()).unwrap(),
        Stability::Stable
    );
    // Rounded r = 0.895 gives -1.66 m; also unstable.
    let gm_rounded = metacentric_height_rectangular(
        Length::new(100.0),
        Length::new(150.0),
        Density::new(0.895 * RHO_W),
        sea(),
    )
    .unwrap()
    .value();
    assert!(rel(gm_rounded, -1.663) < 1e-2, "gm_rounded={gm_rounded}");
}

#[test]
fn zero_gm_boundary_aspect_ratio() {
    let r = RHO_I / RHO_W;
    let crit = critical_width_over_height_rectangular(ice(), sea())
        .unwrap()
        .value();
    let expected = (6.0 * r * (1.0 - r)).sqrt();
    eprintln!("critical B/H = {crit:.6} (expected {expected:.6})");
    assert!(rel(crit, expected) < 1e-12);
    let height = 100.0;
    let width = height * crit;
    let gm = metacentric_height_rectangular(Length::new(width), Length::new(height), ice(), sea())
        .unwrap()
        .value();
    assert!(gm.abs() / height < 1e-9, "boundary GM={gm}");
    // Just above the critical ratio is stable, just below is unstable.
    let above = metacentric_height_rectangular(
        Length::new(width * 1.01),
        Length::new(height),
        ice(),
        sea(),
    )
    .unwrap()
    .value();
    let below = metacentric_height_rectangular(
        Length::new(width * 0.99),
        Length::new(height),
        ice(),
        sea(),
    )
    .unwrap()
    .value();
    assert!(above > 0.0 && below < 0.0);
    // Card boundary value ~0.751 for rho_i/rho_w = 917/1025.
    assert!(rel(crit, 0.752) < 1e-3, "crit={crit}");
}

#[test]
fn slice_buoyancy_integration_is_exact_for_rectangle() {
    let width = 100.0;
    let length = 200.0;
    let height = 150.0;
    let draft = floating_draft(Length::new(height), ice(), sea())
        .unwrap()
        .value();
    let analytic_volume = width * length * draft;
    let analytic_center = 0.5 * draft;
    for layers in [1usize, 3, 20, 40, 80] {
        let result = integrate_rectangular_buoyancy(
            Length::new(width),
            Length::new(length),
            Length::new(height),
            Length::new(draft),
            layers,
        )
        .unwrap();
        assert!(
            rel(result.submerged_volume.value(), analytic_volume) < 1e-12,
            "layers={layers} volume={}",
            result.submerged_volume.value()
        );
        assert!(
            rel(result.center_height.value(), analytic_center) < 1e-12,
            "layers={layers} center={}",
            result.center_height.value()
        );
    }
    assert!(
        integrate_rectangular_buoyancy(
            Length::new(1.0),
            Length::new(1.0),
            Length::new(1.0),
            Length::new(0.5),
            0
        )
        .is_err()
    );
}
