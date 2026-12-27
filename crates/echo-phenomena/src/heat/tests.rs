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
    assert!(i == 0.0 && c > 0.0 && c < 1.0, "{c}");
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
