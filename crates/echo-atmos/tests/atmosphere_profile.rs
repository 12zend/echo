//! Checks of the shell-atmosphere node table (`AtmosphereProfile`).
//!
//! The references are the standard's closed-form state (`UsStandardAtmosphere`), the
//! hydrostatic identity `integral of rho g dZ = P(0) - P(top)`, and the layer heights of
//! Table 4. None of them is the code under test.
//!
//! Terms: PH-09-001, PH-09-060

use echo_atmos::profile::DEFAULT_TOLERANCE;
use echo_atmos::{
    AtmosphereProfile, GeometricAltitude, OzoneProfile, ProfileSettings, UsStandardAtmosphere,
};
use echo_core::units::{Length, Temperature};

fn atm() -> UsStandardAtmosphere {
    UsStandardAtmosphere::us1976().expect("US1976 data must load")
}

fn ozone() -> OzoneProfile {
    OzoneProfile::mid_latitude_table18().expect("Table 18 must load")
}

fn build(settings: ProfileSettings) -> AtmosphereProfile {
    AtmosphereProfile::build(&atm(), &ozone(), settings, DEFAULT_TOLERANCE)
        .expect("profile must build")
}

fn at(z_m: f64) -> GeometricAltitude {
    GeometricAltitude::new(Length::new(z_m))
}

/// Simpson's rule with `n` (even) sub-intervals on `[a, b]`.
fn simpson<F: Fn(f64) -> f64>(a: f64, b: f64, n: usize, f: F) -> f64 {
    let h = (b - a) / n as f64;
    let mut s = f(a) + f(b);
    for k in 1..n {
        let w = if k % 2 == 1 { 4.0 } else { 2.0 };
        s += w * f(a + k as f64 * h);
    }
    s * h / 3.0
}

#[test]
fn default_settings_are_the_standard_values() {
    let s = ProfileSettings::default();
    assert_eq!(s.ozone_column_scale, 1.0);
    assert_eq!(s.surface_pressure_scale, 1.0);
    assert_eq!(s.temperature_offset.value(), 0.0);
}

#[test]
fn nodes_include_layer_bases_table_heights_and_the_top() {
    let p = build(ProfileSettings::default());
    let zs: Vec<f64> = p
        .nodes()
        .iter()
        .map(|n| n.altitude.length().value())
        .collect();
    // Geometric heights of the layer bases H_b = 11000, 20000, 32000, 47000, 51000, 71000 m
    // (Table 4), converted with Z = r0 H / (r0 - H) (doc p.8, eq. 19). Computed here from
    // the formula, with r0 = 6356766 m from Table 2.
    let r0 = 6_356_766.0_f64;
    for h in [
        11_000.0_f64,
        20_000.0,
        32_000.0,
        47_000.0,
        51_000.0,
        71_000.0,
    ] {
        let z = r0 * h / (r0 - h);
        assert!(
            zs.iter().any(|&x| (x - z).abs() < 1e-6),
            "layer base {z} m (H = {h}) is not a node"
        );
    }
    for z in [0.0, 2000.0, 20000.0, 74000.0, 86000.0] {
        assert!(
            zs.iter().any(|&x| (x - z).abs() < 1e-6),
            "{z} m is not a node"
        );
    }
    assert!(zs.windows(2).all(|w| w[1] > w[0]), "nodes must increase");
    println!("node count: {}", zs.len());
}

#[test]
fn air_density_interpolation_is_within_1e_minus_4_of_the_standard() {
    // The criterion of the spec: log-linear interpolation of the air density between nodes
    // agrees with the standard to 1e-4 everywhere on 0-86 km. Checked on a 5 m grid.
    let a = atm();
    let p = build(ProfileSettings::default());
    let mut worst = (0.0_f64, 0.0_f64);
    let mut k = 0;
    while k * 5 <= 86_000 {
        let z = 5.0 * k as f64;
        let exact = a
            .state_at_geometric(at(z))
            .expect("in range")
            .number_density
            .value();
        let got = p.air_number_density_m3(z).expect("in range");
        let rel = got / exact - 1.0;
        if rel.abs() > worst.1.abs() {
            worst = (z, rel);
        }
        k += 1;
    }
    println!(
        "worst air interpolation error: Z={} m, {:+.3e}",
        worst.0, worst.1
    );
    assert!(worst.1.abs() <= 1.0e-4, "worst {worst:?}");
}

#[test]
fn tiny_temperature_offset_uses_the_integrator_and_matches_the_closed_form() {
    // A 1e-9 K offset takes the numerical (Simpson) path but changes the state by
    // less than 1e-11, so the integrated pressure must match the closed form to 1e-8.
    let a = atm();
    let p = build(ProfileSettings {
        temperature_offset: Temperature::new(1.0e-9),
        ..ProfileSettings::default()
    });
    let mut worst = 0.0_f64;
    for n in p.nodes() {
        let z = n.altitude.length().value();
        let exact = a
            .state_at_geometric(at(z))
            .expect("in range")
            .pressure
            .value();
        worst = worst.max((n.pressure.value() / exact - 1.0).abs());
    }
    println!("worst integrated/closed pressure ratio error: {worst:.3e}");
    assert!(worst < 1.0e-8, "worst {worst:e}");
}

#[test]
fn air_column_satisfies_the_hydrostatic_identity() {
    // integral of rho g dZ over 0-86 km equals P(0) - P(86 km), where rho = n M / N_A is
    // built from the profile's own air density, and the standard's pressures are the closed form.
    let a = atm();
    let p = build(ProfileSettings::default());
    let na = a.constants().avogadro_per_mol;
    let column = simpson(0.0, 86_000.0, 8600, |z| {
        let n = p.air_number_density_m3(z).expect("in range");
        let m = a
            .state_at_geometric(at(z))
            .expect("in range")
            .molar_mass
            .value();
        let g = a.gravity(at(z)).value();
        n * m / na * g
    });
    let p0 = a.constants().p0_pa;
    let p86 = a
        .state_at_geometric(at(86_000.0))
        .expect("in range")
        .pressure
        .value();
    let expected = p0 - p86;
    let rel = column / expected - 1.0;
    println!("air column identity: rel {rel:+.3e}");
    assert!(rel.abs() < 1.0e-4, "rel {rel:e}");
}

#[test]
fn truncation_above_86_km_is_about_4e_minus_6_of_the_column() {
    // The mass above 86 km is P(86 km) / g, relative to P0 / g0 for the whole column.
    let a = atm();
    let p86 = a
        .state_at_geometric(at(86_000.0))
        .expect("in range")
        .pressure
        .value();
    let g86 = a.gravity(at(86_000.0)).value();
    let g0 = a.constants().g0_m_per_s2;
    let p0 = a.constants().p0_pa;
    let frac = (p86 / g86) / (p0 / g0);
    println!("truncation above 86 km: relative air column {frac:.3e}");
    assert!((frac - 3.7e-6).abs() < 0.2e-6, "fraction {frac:e}");
}

#[test]
fn temperature_shift_conserves_the_mass_column_at_the_same_surface_pressure() {
    // +10 K everywhere, same P(0). The mass column integral of rho g equals P(0) - P(top),
    // which changes only by P(top), so the relative change is about 1e-6 or less.
    // The plain mass column integral of rho dZ does change (density falls as T rises).
    let a = atm();
    let base = build(ProfileSettings::default());
    let warm = build(ProfileSettings {
        temperature_offset: Temperature::new(10.0),
        ..ProfileSettings::default()
    });
    let na = a.constants().avogadro_per_mol;
    let weighted = |p: &AtmosphereProfile| {
        simpson(0.0, 86_000.0, 8600, |z| {
            let n = p.air_number_density_m3(z).expect("in range");
            let m = a
                .state_at_geometric(at(z))
                .expect("in range")
                .molar_mass
                .value();
            n * m / na * a.gravity(at(z)).value()
        })
    };
    let plain = |p: &AtmosphereProfile| {
        simpson(0.0, 86_000.0, 8600, |z| {
            let n = p.air_number_density_m3(z).expect("in range");
            let m = a
                .state_at_geometric(at(z))
                .expect("in range")
                .molar_mass
                .value();
            n * m / na
        })
    };
    let wb = weighted(&base);
    let ww = weighted(&warm);
    let rel_weighted = ww / wb - 1.0;
    let rel_plain = plain(&warm) / plain(&base) - 1.0;
    println!(
        "+10 K: weighted column change {rel_weighted:+.3e}, plain column change {rel_plain:+.3e}"
    );
    assert!(
        rel_weighted.abs() < 1.0e-5,
        "weighted change {rel_weighted:e}"
    );
    // The shift is applied: at the surface the air density is P0 / (k T), so the ratio of
    // the warm to the standard density is T0 / (T0 + 10 K) exactly (sea-level T0 = 288.15 K).
    let ratio = warm.air_number_density_m3(0.0).expect("in range")
        / base.air_number_density_m3(0.0).expect("in range");
    let expected = 288.15 / 298.15;
    assert!(
        (ratio - expected).abs() < 1e-12,
        "surface density ratio {ratio}, expected {expected}"
    );
}

#[test]
fn surface_pressure_scale_scales_the_density_exactly() {
    let base = build(ProfileSettings::default());
    let twice = build(ProfileSettings {
        surface_pressure_scale: 2.0,
        ..ProfileSettings::default()
    });
    for z in [0.0, 1000.0, 11_000.0, 25_000.0, 50_000.0, 85_000.0] {
        let r = twice.air_number_density_m3(z).expect("in range")
            / base.air_number_density_m3(z).expect("in range");
        assert!((r - 2.0).abs() < 1e-12, "ratio {r} at {z} m");
    }
}

#[test]
fn ozone_scale_applies_to_the_nodes_and_leaves_the_air_alone() {
    let base = build(ProfileSettings::default());
    let half = build(ProfileSettings {
        ozone_column_scale: 0.5,
        ..ProfileSettings::default()
    });
    for z in [5000.0, 20_000.0, 30_000.0, 70_000.0] {
        let r = half.ozone_number_density_m3(z).expect("in range")
            / base.ozone_number_density_m3(z).expect("in range");
        assert!((r - 0.5).abs() < 1e-12, "ozone ratio {r} at {z} m");
        let a = half.air_number_density_m3(z).expect("in range")
            / base.air_number_density_m3(z).expect("in range");
        assert!((a - 1.0).abs() < 1e-12, "air ratio {a} at {z} m");
    }
}

#[test]
fn ozone_interpolation_is_exact_at_table_heights_and_zero_above_74_km() {
    let p = build(ProfileSettings::default());
    let n20 = p.ozone_number_density_m3(20_000.0).expect("in range");
    assert!(((n20 - 4.77e18) / 4.77e18).abs() < 1e-12);
    let mid = p.ozone_number_density_m3(21_000.0).expect("in range");
    let expected = (4.77e18_f64 * 4.86e18_f64).sqrt();
    assert!(((mid - expected) / expected).abs() < 1e-12, "mid {mid:e}");
    assert_eq!(p.ozone_number_density_m3(80_000.0).expect("in range"), 0.0);
}

#[test]
fn out_of_range_and_invalid_settings_are_errors() {
    let p = build(ProfileSettings::default());
    assert!(p.air_number_density_m3(-1.0).is_err());
    assert!(p.air_number_density_m3(86_001.0).is_err());
    let bad = AtmosphereProfile::build(
        &atm(),
        &ozone(),
        ProfileSettings {
            surface_pressure_scale: 0.0,
            ..ProfileSettings::default()
        },
        DEFAULT_TOLERANCE,
    );
    assert!(bad.is_err());
}
