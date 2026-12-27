//! Checks of the entries against values found without them.

use super::cold::{Mix, wall_coefficient, water_and_ice};

/// Ice melts at 0 °C at one atmosphere and takes 333.5 kJ/kg (IAPWS; textbooks 333.55).
#[test]
fn ice_melts_at_zero_with_its_latent_heat() {
    let [melt, latent, c_w, c_i] = water_and_ice().unwrap();
    assert!(melt.abs() < 0.01, "{melt}");
    assert!((latent - 333.5e3).abs() < 2e3, "{latent}");
    assert!((c_w - 4192.0).abs() < 20.0, "{c_w}");
    assert!((c_i - 2.0e3).abs() < 150.0, "{c_i}");
}

/// The glass stays at the melting point until the heat from the room equals the latent heat of the
/// ice left after stirring; the first balance follows from the heat of the water and of the ice.
#[test]
fn the_thermometer_stays_at_zero_while_ice_is_left() {
    let mix = Mix {
        ice: 0.115,
        freezer: -18.0,
        water: 0.150,
        start: 15.0,
        room: 22.0,
        conductance: 0.25,
    };
    let (ice, c) = mix.at(0.0).unwrap();
    // 150 g from 15 °C give 9.4 kJ, 115 g of ice from −18 °C take 4.3 kJ: about 15 g melt.
    let expect = 0.115 - (0.150 * 4192.0 * 15.0 - 0.115 * 2050.0 * 18.0) / 333.5e3;
    assert!((ice - expect).abs() < 1.5e-3, "{ice} {expect}");
    assert!(c.abs() < 0.01);
    let gone = ice * 333.5e3 / (0.25 * 22.0);
    let (i, c) = mix.at(0.95 * gone).unwrap();
    assert!(i > 0.0 && c.abs() < 0.01);
    let (i, c) = mix.at(1.05 * gone).unwrap();
    // The last twentieth of the time warms 265 g of water: 0.05 · ice · 333.5 kJ/kg / (m c), less what
    // the smaller difference to the room takes off (some 3 %).
    let expect = 0.05 * ice * 333.5e3 / (0.265 * 4192.0);
    assert!(i == 0.0 && (c / expect - 0.97).abs() < 0.03, "{c} {expect}");
    // Long after, the room.
    assert!((mix.at(1e7).unwrap().1 - 22.0).abs() < 0.01);
}

/// A cold glass in a room gains some 5 W m⁻² K⁻¹ by radiation and a few by convection.
#[test]
fn a_glass_takes_heat_like_a_wall_in_still_air() {
    let h = wall_coefficient(5.670_374e-8, 0.06, 0.0, 22.0);
    assert!((8.0..12.0).contains(&h), "{h}");
}

/// Steel grows by about 1.2e-5 per kelvin: a rail of 25 m by 3 mm in 10 K.
#[test]
fn rails_close_their_gap_in_the_sun() {
    use super::expand::rail_gap;
    let cold = rail_gap(25.0, 20.0, 6e-3, 10.0).unwrap();
    let warm = rail_gap(25.0, 20.0, 6e-3, 30.0).unwrap();
    let per = (cold - warm) / 20.0;
    assert!((per - 25.0 * 1.2e-5).abs() < 0.15 * 25.0 * 1.2e-5, "{per}");
    assert!((rail_gap(25.0, 20.0, 6e-3, 20.0).unwrap() - 6e-3).abs() < 1e-9);
    assert_eq!(rail_gap(25.0, 20.0, 6e-3, 60.0).unwrap(), 0.0);
}

/// The ceiling under a joist is colder; soot drifts there by `K_T ν ∇T / T`.
#[test]
fn joists_show_as_dark_lines() {
    use super::walls::{ceiling_temperature, drift};
    let over = ceiling_temperature(0.2275, 21.0, 0.0, 0.105);
    let between = ceiling_temperature(0.0, 21.0, 0.0, 0.105);
    assert!(over < between - 0.5, "{over} {between}");
    // Between the joists: U = 1/(0.2 + 0.043 + 2.6) ≈ 0.35 W m⁻² K⁻¹, 0.7 K below the room.
    assert!(
        (21.0 - between - 0.1 * 21.0 / 2.868).abs() < 0.1,
        "{between}"
    );
    let v = drift(21.0, between).unwrap();
    let expect = 0.5 * 1.5e-5 * ((21.0 - between) / 0.005) / (between + 273.15);
    assert!((v / expect - 1.0).abs() < 0.05, "{v} {expect}");
    assert!(drift(21.0, over).unwrap() > 2.0 * v);
}

/// The drawn section of the rail weighs what its name says: 50.4 kg/m (JIS E 1101).
#[test]
fn the_rail_weighs_fifty_kilograms_a_metre() {
    let p = super::expand::half_rail();
    let area: f64 = p
        .windows(2)
        .map(|w| w[0][0] * w[1][1] - w[1][0] * w[0][1])
        .sum::<f64>();
    let mass = area.abs() * 7850.0;
    assert!((mass - 50.4).abs() < 2.5, "{mass}");
    let top = p.iter().map(|q| q[1]).fold(0.0, f64::max);
    assert!((top - 0.153).abs() < 1e-6);
}

/// Water that wets a wall completely climbs `√2` capillary lengths, some 3.9 mm.
#[test]
fn water_climbs_a_clean_wall() {
    use super::tools::climb;
    let length = (0.0756 / (999.8 * 9.807_f64)).sqrt();
    assert!((climb(0.0) / (2f64.sqrt() * length) - 1.0).abs() < 0.01);
    assert!(climb(0.5 * std::f64::consts::PI).abs() < 1e-9);
}

/// Water is densest at 3.98 °C with 999.97 kg/m³, against 999.84 at 0 °C (CIPM 2001 tables); ice floats.
#[test]
fn four_degree_water_lies_below() {
    let [warm, most, zero] = super::pond::densest().unwrap();
    assert!((warm - 3.98).abs() < 0.03, "{warm}");
    assert!((most - 999.97).abs() < 0.02, "{most}");
    assert!((zero - 999.84).abs() < 0.02, "{zero}");
}

/// Bare lake ice grows by Stefan's law: `√(2 k ΔT t / (ρ L))`, 3.5 cm times the root of the freezing
/// degree days, and a layer of the same time is thinner the deeper it lies.
#[test]
fn lake_ice_grows_as_the_root_of_the_frost() {
    let h = super::pond::grown(16.0, -8.0).unwrap();
    assert!((h - 0.035 * 128f64.sqrt()).abs() < 0.01, "{h}");
    let at = |d| super::pond::grown(d, -8.0).unwrap();
    assert!((at(4.0) - 2.0 * at(1.0)).abs() < 1e-9);
    let ratio = (at(15.0) - at(14.0)) / (at(3.0) - at(2.0));
    let roots = (15f64.sqrt() - 14f64.sqrt()) / (3f64.sqrt() - 2f64.sqrt());
    assert!((ratio - roots).abs() < 1e-9, "{ratio} {roots}");
    // A flat bubble under ice is some millimetres thick, less than 2 √(γ/ρg) = 5.6 mm.
    let b = super::pond::pancake(9.81);
    assert!((0.003..0.0056).contains(&b), "{b}");
}

/// Sheared dense sand takes up `tan ψ` times the shear in pores: beside a foot that sank by 14 mm at
/// ψ = 16° that is 4.0 mm of water. Fine beach sand (d₁₀ = 0.12 mm) lets it rise by 0.144 mm/s
/// (Hazen), so the pale patch closes from outside and is gone in half a minute.
#[test]
fn trodden_sand_drinks_its_film_and_gives_it_back() {
    use super::shore::{hazen, missing};
    let k = hazen(0.12e-3);
    assert!((k - 1.44e-4).abs() < 1e-9, "{k}");
    let psi = 16f64.to_radians();
    let at = |away, time| missing(14e-3, psi, 0.036, k, away, time);
    assert!((at(0.0, 0.0) - 4.01e-3).abs() < 2e-5, "{}", at(0.0, 0.0));
    assert!((at(0.036, 0.0) / at(0.0, 0.0) - (-1f64).exp()).abs() < 1e-9);
    assert!(at(0.0, 27.0) > 0.0 && at(0.0, 28.5) == 0.0);
    // Further out the water is back sooner; sand that does not dilate stays wet.
    assert!(at(0.05, 8.0) < 0.1e-3 && at(0.0, 8.0) > 2.5e-3);
    assert_eq!(missing(14e-3, 0.0, 0.036, k, 0.0, 0.0), 0.0);
}

/// Soda-lime glass: working point 10³ Pa s near 1020 °C, softening point 10^6.6 Pa s near 724 °C,
/// annealing point 10¹² Pa s near 555 °C (certificate values of SRM 710, from memory, unverified). No step
/// anywhere: that is what tells a glass from a melting crystal.
#[test]
fn glass_stiffens_without_a_melting_point() {
    use super::blown::{cooled, viscosity};
    for (celsius, log) in [(1020.0, 3.0), (724.0, 6.6), (555.0, 12.0)] {
        let e = viscosity(celsius + 273.15).log10();
        assert!((e - log).abs() < 0.12, "{celsius} {e}");
    }
    // A wall of 4 mm loses 0.9 σ T⁴ = 181 kW/m² at 1373 K, that is 14.8 K/s, and air takes some more.
    let t = cooled(5.670_374e-8, 1373.15, 4e-3, 1.0);
    assert!((13.0..16.5).contains(&(1373.15 - t)), "{t}");
    // Twice as thick, half as fast.
    let u = cooled(5.670_374e-8, 1373.15, 8e-3, 2.0);
    assert!((t - u).abs() < 1e-6);
}

/// The bulb holds the glass and the breath that went into it, and its wall is some millimetres thick.
#[test]
fn breath_and_glass_make_the_bulb() {
    use super::blown::{blow, droop};
    let (r, wall) = blow(0.330 / 2450.0, 260e-6);
    assert!((0.035..0.055).contains(&r), "{r}");
    assert!((0.002..0.006).contains(&wall), "{wall}");
    // A ball of the same breath and glass: radius outside (3 V / 4π)^⅓ = 45.5 mm.
    let ball = (3.0 * (260e-6 + 0.330 / 2450.0) / (4.0 * std::f64::consts::PI)).cbrt();
    assert!((r / ball - 0.93).abs() < 0.12, "{r} {ball}");
    // More breath: wider and thinner.
    let (r2, w2) = blow(0.330 / 2450.0, 520e-6);
    assert!(r2 > r && w2 < wall);
    // Rod of 10 mm radius, 3 cm long, 10⁵ Pa s under 0.1 N m: M L / (3 η π r⁴/4) = 1.27 rad/s.
    assert!((droop(1e5, 0.1, 0.03, 0.01, 0.0) - 1.273).abs() < 0.002);
}
