//! Tests of the surface classes from climate (T-0237).
//!
//! - Evaporation follows the biotemperature (hand calculation).
//! - The partition of the classes sums to 1 at every place (a grid of inputs).
//! - The Köppen and Budyko boundaries (warmest month 0 and 10 °C, dryness 1) are where the
//!   transitions are centred: at the boundary each of the two neighbouring classes has 1/2.
//! - The lapse rate lowers the temperature by `Γ h` (a 5 km peak at the equator is ice-covered).
//! - The fractions change continuously (no jumps larger than the transition width allows).
//! - The precipitation shape has the equatorial maximum, the subtropical minimum and the
//!   mid-latitude secondary maximum.
//!
//! Terms: PH-08-007, PH-09-035

use echo_geo::surface_climate::classes::{
    ClassParams, HOLDRIDGE_MM_PER_C, LAPSE_RATE_K_PER_M, PlaceClimate, PrecipitationShape,
    classify, dryness_index, potential_evaporation_mm_per_yr,
};

fn place(warm: f64, now: f64, dryness: f64, elevation: f64) -> PlaceClimate {
    PlaceClimate {
        warmest_month_c: warm,
        current_c: now,
        dryness,
        elevation_m: elevation,
    }
}

#[test]
fn evaporation_follows_the_biotemperature() {
    // Months below 0 °C count as 0 and above 30 °C as 30: (0 + 10 + 30 + 20) / 4 = 15 °C.
    let e = potential_evaporation_mm_per_yr([-20.0, 10.0, 40.0, 20.0].into_iter());
    assert!((e - 15.0 * HOLDRIDGE_MM_PER_C).abs() < 1e-9, "{e}");
    // A wet tropical lowland (26 °C) has about 1500 mm, a frozen place none.
    assert!((1500.0..1560.0).contains(&potential_evaporation_mm_per_yr([26.0; 12].into_iter())));
    assert_eq!(potential_evaporation_mm_per_yr([-5.0; 12].into_iter()), 0.0);
    assert!((dryness_index(800.0, 400.0) - 2.0).abs() < 1e-15);
}

#[test]
fn partition_sums_to_one_on_a_grid_of_inputs() {
    let params = ClassParams::provisional();
    for wi in -30..=40 {
        for di in 0..=40 {
            for hi in [0.0, 1500.0, 5000.0] {
                let p = place(wi as f64, wi as f64 - 20.0, di as f64 * 0.1, hi);
                let f = classify(&p, &params).expect("valid");
                assert!(
                    (f.partition_sum() - 1.0).abs() < 1e-12,
                    "sum {} at {p:?}",
                    f.partition_sum()
                );
                for v in [
                    f.ice,
                    f.tundra,
                    f.forest,
                    f.grassland,
                    f.desert,
                    f.snow_cover,
                ] {
                    assert!((0.0..=1.0).contains(&v), "{v} at {p:?}");
                }
            }
        }
    }
}

#[test]
fn boundaries_are_half_and_half() {
    let params = ClassParams::provisional();
    // Warmest month exactly at 0 °C: ice and the rest are equal.
    let f = classify(&place(0.0, -10.0, 0.5, 0.0), &params).expect("valid");
    assert!((f.ice - 0.5).abs() < 1e-12, "ice {}", f.ice);
    // Warmest month at 10 °C: tundra is half of the non-ice part.
    let g = classify(&place(10.0, 0.0, 0.5, 0.0), &params).expect("valid");
    // The ice tail at 10 K above 0 °C is about 4.5e-5, so the half is exact up to that tail.
    assert!((g.tundra - 0.5).abs() < 1e-4, "tundra {}", g.tundra);
    // Dryness exactly at 1 (Budyko's humid boundary) at a warm place: forest and grass equal.
    let h = classify(&place(20.0, 5.0, 1.0, 0.0), &params).expect("valid");
    assert!((h.forest - h.grassland).abs() < 1e-12);
}

#[test]
fn canonical_climates_fall_into_their_classes() {
    let params = ClassParams::provisional();
    let rainforest = classify(&place(27.0, 24.0, 0.3, 0.0), &params).expect("valid");
    assert!(rainforest.forest > 0.99, "{rainforest:?}");
    let desert = classify(&place(35.0, 10.0, 6.0, 0.0), &params).expect("valid");
    assert!(desert.desert > 0.99, "{desert:?}");
    let polar = classify(&place(-5.0, -30.0, 0.1, 0.0), &params).expect("valid");
    assert!(polar.ice > 0.99, "{polar:?}");
    assert!(polar.snow_cover > 0.99);
}

#[test]
fn lapse_rate_lowers_the_temperature() {
    let params = ClassParams::provisional();
    // Equatorial lowland is forest; 5 km above it the warmest month is 28 − 32.5 = −4.5 °C.
    let low = classify(&place(28.0, 25.0, 0.3, 0.0), &params).expect("valid");
    let high = classify(&place(28.0, 25.0, 0.3, 5000.0), &params).expect("valid");
    assert!(low.forest > 0.99);
    // 4.5 K below 0 °C with a 1 K transition: the ice logistic is 0.989.
    assert!(high.ice > 0.98, "{high:?}");
    // The expected temperature drop is Γ h.
    let drop = LAPSE_RATE_K_PER_M * 5000.0;
    assert!((drop - 32.5).abs() < 1e-12);
    // Below sea level is treated as sea level.
    let below = classify(&place(28.0, 25.0, 0.3, -100.0), &params).expect("valid");
    assert_eq!(below, low);
}

#[test]
fn fractions_change_continuously() {
    let params = ClassParams::provisional();
    let mut last = classify(&place(-5.0, -10.0, 0.5, 0.0), &params).expect("valid");
    for k in 1..=3000 {
        let warm = -5.0 + 0.01 * k as f64; // 0.01 K steps across the boundaries
        let f = classify(&place(warm, warm - 5.0, 0.5, 0.0), &params).expect("valid");
        let jump = (f.ice - last.ice).abs() + (f.tundra - last.tundra).abs();
        // Logistic slope ≤ 1/4 per K for a 1 K width: over a 0.01 K step each of ice and tundra
        // moves by at most 0.0025, so the sum is bounded by 0.005 (test bound 0.01).
        assert!(jump < 0.01, "jump {jump} at {warm} °C");
        last = f;
    }
}

#[test]
fn invalid_inputs_are_rejected() {
    let mut params = ClassParams::provisional();
    assert!(classify(&place(f64::NAN, 0.0, 0.5, 0.0), &params).is_err());
    params.temperature_width_k = 0.0;
    assert!(classify(&place(10.0, 0.0, 0.5, 0.0), &params).is_err());
    let mut p2 = ClassParams::provisional();
    p2.desert_dryness = 0.5;
    assert!(
        p2.validate().is_err(),
        "forest threshold above the desert threshold"
    );
}

#[test]
fn precipitation_shape_has_the_expected_bands() {
    let shape = PrecipitationShape::provisional();
    let at = |deg: f64| shape.at(deg.to_radians());
    let equator = at(0.0);
    let subtropics = at(25.0);
    let midlat = at(55.0);
    let polar = at(85.0);
    assert!(
        equator > midlat && midlat > subtropics,
        "{equator} {midlat} {subtropics}"
    );
    assert!(polar < midlat, "{polar} {midlat}");
    // Symmetric in the hemispheres, and never below the floor.
    assert!((at(-25.0) - subtropics).abs() < 1e-12);
    for k in -90..=90 {
        assert!(at(k as f64) >= shape.floor_mm_per_yr);
    }
}
