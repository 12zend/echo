//! Crevasse depth, ice-front flotation and shelf calving (PH-10-017, PH-10-037).

use echo_core::units::{Acceleration, Density, Length, Pressure};
use echo_hydro::glacier::calving::{
    IceFrontState, calved_mass, calved_volume, calving_triggered, crevasse_depth,
    flotation_thickness, hydrostatic_draft, hydrostatic_freeboard, ice_front_state,
    shelf_calves_t0, shelf_calves_t1, waterline_depth,
};

const RHO_I: f64 = 917.0;
const RHO_TIDE: f64 = 1025.0;
const G: f64 = 9.80665;

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn nye_crevasse_depth_card_example_and_monotonicity() {
    let d = crevasse_depth(
        Pressure::new(150_000.0),
        Density::new(RHO_I),
        Acceleration::new(G),
    )
    .unwrap()
    .value();
    let expected = 150_000.0 / (RHO_I * G);
    assert!(rel(d, expected) < 1e-12, "d={d} expected={expected}");
    assert!(rel(d, 16.68) < 1e-4, "card example d={d}");
    // Zero stress gives zero depth, and depth grows with stress.
    assert_eq!(
        crevasse_depth(
            Pressure::new(0.0),
            Density::new(RHO_I),
            Acceleration::new(G)
        )
        .unwrap()
        .value(),
        0.0
    );
    let larger = crevasse_depth(
        Pressure::new(300_000.0),
        Density::new(RHO_I),
        Acceleration::new(G),
    )
    .unwrap()
    .value();
    assert!(rel(larger / d, 2.0) < 1e-12);
    // Larger gravity gives a shallower crevasse.
    let stronger_g = crevasse_depth(
        Pressure::new(150_000.0),
        Density::new(RHO_I),
        Acceleration::new(2.0 * G),
    )
    .unwrap()
    .value();
    assert!(rel(stronger_g / d, 0.5) < 1e-12);
    assert!(
        crevasse_depth(
            Pressure::new(-1.0),
            Density::new(RHO_I),
            Acceleration::new(G)
        )
        .is_err()
    );
}

#[test]
fn flotation_thickness_draft_and_grounding_transition() {
    let rho_i = Density::new(RHO_I);
    let rho_w = Density::new(RHO_TIDE);
    let water_depth = Length::new(300.0);
    let threshold = flotation_thickness(water_depth, rho_i, rho_w)
        .unwrap()
        .value();
    let expected_threshold = 300.0 * RHO_TIDE / RHO_I;
    assert!(rel(threshold, expected_threshold) < 1e-12);
    assert!(threshold > 300.0);
    // Floating case: H = 250 m < H_f.
    let h_float = Length::new(250.0);
    let draft = hydrostatic_draft(h_float, rho_i, rho_w).unwrap().value();
    let freeboard = hydrostatic_freeboard(h_float, rho_i, rho_w)
        .unwrap()
        .value();
    assert!(rel(draft, 250.0 * RHO_I / RHO_TIDE) < 1e-12);
    assert!(rel(draft + freeboard, 250.0) < 1e-12);
    assert!(draft < 300.0);
    match ice_front_state(h_float, water_depth, rho_i, rho_w).unwrap() {
        IceFrontState::Floating {
            draft: d,
            freeboard: f,
        } => {
            assert!(rel(d.value(), draft) < 1e-12);
            assert!(rel(f.value(), freeboard) < 1e-12);
        }
        IceFrontState::Grounded { .. } => panic!("expected floating"),
    }
    // Grounded case: H = 400 m > H_f = 335.3 m.
    let h_ground = Length::new(400.0);
    match ice_front_state(h_ground, water_depth, rho_i, rho_w).unwrap() {
        IceFrontState::Grounded { freeboard: f } => {
            assert!(
                rel(f.value(), 100.0) < 1e-12,
                "grounded freeboard={}",
                f.value()
            );
        }
        IceFrontState::Floating { .. } => panic!("expected grounded"),
    }
    // Exact boundary is neutral and reported floating with draft = water depth.
    let boundary = Length::new(threshold);
    match ice_front_state(boundary, water_depth, rho_i, rho_w).unwrap() {
        IceFrontState::Floating {
            draft: d,
            freeboard: f,
        } => {
            assert!(rel(d.value(), 300.0) < 1e-12);
            assert!(rel(f.value(), threshold - 300.0) < 1e-12);
        }
        IceFrontState::Grounded { .. } => panic!("boundary should be floating"),
    }
    let wl_float = waterline_depth(h_float, water_depth, rho_i, rho_w)
        .unwrap()
        .value();
    assert!(rel(wl_float, draft) < 1e-12);
    let wl_ground = waterline_depth(h_ground, water_depth, rho_i, rho_w)
        .unwrap()
        .value();
    assert!(rel(wl_ground, 100.0) < 1e-12);
}

#[test]
fn crevasse_reaching_waterline_triggers_calving() {
    let rho_i = Density::new(RHO_I);
    let rho_w = Density::new(RHO_TIDE);
    let h = Length::new(250.0);
    let d_water = Length::new(300.0); // floating; waterline at draft = 223.66 m
    let threshold = waterline_depth(h, d_water, rho_i, rho_w).unwrap().value();
    let stress_for = |depth: f64| Pressure::new(depth * RHO_I * G);
    let depth_for = |depth: f64| {
        crevasse_depth(stress_for(depth), rho_i, Acceleration::new(G))
            .unwrap()
            .value()
    };
    assert!(
        !calving_triggered(
            Length::new(depth_for(0.95 * threshold)),
            h,
            d_water,
            rho_i,
            rho_w
        )
        .unwrap()
    );
    assert!(
        calving_triggered(
            Length::new(depth_for(1.05 * threshold)),
            h,
            d_water,
            rho_i,
            rho_w
        )
        .unwrap()
    );
    assert!(calving_triggered(Length::new(threshold), h, d_water, rho_i, rho_w).unwrap());
    // Grounded front has a shallower waterline depth (freeboard 100 m).
    let h_ground = Length::new(400.0);
    let depth_ground = waterline_depth(h_ground, d_water, rho_i, rho_w).unwrap();
    assert!(rel(depth_ground.value(), 100.0) < 1e-12);
    assert!(calving_triggered(Length::new(120.0), h_ground, d_water, rho_i, rho_w).unwrap());
    assert!(!calving_triggered(Length::new(80.0), h_ground, d_water, rho_i, rho_w).unwrap());
}

#[test]
fn shelf_edge_threshold_and_calved_mass_conservation() {
    let max_height = Length::new(80.0);
    assert!(!shelf_calves_t0(Length::new(79.9), max_height).unwrap());
    assert!(!shelf_calves_t0(Length::new(80.0), max_height).unwrap());
    assert!(shelf_calves_t0(Length::new(80.1), max_height).unwrap());
    assert!(shelf_calves_t0(Length::new(10.0), Length::new(0.0)).is_err());

    assert!(!shelf_calves_t1(Length::new(99.9), Length::new(100.0)).unwrap());
    assert!(shelf_calves_t1(Length::new(100.0), Length::new(100.0)).unwrap());
    assert!(shelf_calves_t1(Length::new(100.1), Length::new(100.0)).unwrap());

    let l = Length::new(100.0);
    let w = Length::new(50.0);
    let h = Length::new(80.0);
    let rho = Density::new(RHO_I);
    let volume = calved_volume(l, w, h).unwrap().value();
    let mass = calved_mass(l, w, h, rho).unwrap().value();
    assert!(rel(volume, 400_000.0) < 1e-12);
    assert!(rel(mass, RHO_I * 400_000.0) < 1e-12);
    assert!(rel(mass, rho.value() * volume) < 1e-12);
    assert!(calved_volume(Length::new(-1.0), w, h).is_err());
    assert!(calved_mass(l, w, h, Density::new(0.0)).is_err());
}
