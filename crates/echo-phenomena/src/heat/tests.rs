//! Laws of the entries against values from elsewhere: closed forms, balances, tables.

use super::{beds, cold, engines, hot, scales, sections, tubes};
use echo_thermo::equilibrium::expansion;

const K_B: f64 = 1.380_649e-23;
const SIGMA: f64 = 5.670_374e-8;

fn near(a: f64, b: f64, share: f64) {
    assert!((a - b).abs() <= share * b.abs(), "{a} is not {b}");
}

#[test]
fn rails_close_their_gap_as_steel_does() {
    // 11.7e-6 /K is the handbook value of rail steel.
    let steel = expansion::steel();
    let open = 0.012;
    let left = scales::gap(&steel, 25.0, open, 10.0, 30.0).expect("gap");
    near(open - left, 25.0 * 20.0 * 11.7e-6, 0.06);
    assert_eq!(
        scales::gap(&steel, 25.0, 0.001, 0.0, 60.0).expect("gap"),
        0.0
    );
}

#[test]
fn a_strip_of_two_metals_bends_as_timoshenko_says() {
    // Equal halves and moduli: 1/R = 24 Δα ΔT / (16 h); R = 1.255 m for 17.7e-6 /K, 30 K and 1 mm.
    near(1.0 / scales::bend(17.7e-6, 30.0, 1e-3), 1.2555, 1e-3);
}

#[test]
fn ice_takes_the_heat_that_comes_in() {
    // 333.5 kJ/kg: 20 K × 10 W/(m² K) × 0.05 m² = 10 W melt 0.03 g in a second.
    let m = scales::melt((0.1, 0.2), 20.0, (10.0, 0.05), 5.0, 600.0).expect("melt");
    near(0.1 - m.ice, 10.0 * 600.0 / 333.5e3, 0.01);
    // The thermometer has come to the melting point.
    assert!(m.reading.abs() < 0.02, "{}", m.reading);
}

#[test]
fn a_wet_cloth_cools_as_the_tables_say() {
    // Psychrometric chart: 30 °C at 50 % gives 22.0 °C, 20 °C at 50 % gives 13.8 °C.
    for (air, share, wet) in [(30.0, 0.5, 22.0), (20.0, 0.5, 13.8)] {
        let t = scales::wet_bulb(air, share).expect("wet bulb");
        assert!((t - wet).abs() < 0.5, "{t} is not {wet}");
    }
}

#[test]
fn carbon_dioxide_has_the_densities_of_the_tables() {
    // Saturation at 293.15 K: liquid 773 and vapour 194 kg/m³ (Span & Wagner).
    let (l, g) = tubes::coexisting(1.0 - 293.15 / 304.13);
    near(l * 467.6, 773.0, 0.04);
    near(g * 467.6, 194.0, 0.12);
    // Gas at 0 °C and one atmosphere: n − 1 = 4.5e-4 at 1.977 kg/m³.
    near(tubes::index(1.977) - 1.0, 4.49e-4, 0.03);
}

#[test]
fn far_from_the_critical_point_the_tube_scatters_like_air() {
    let blue = tubes::opalescence(400.0, 0.5, K_B);
    let red = tubes::opalescence(800.0, 0.5, K_B);
    near(blue.0 / red.0, 16.0, 0.02);
    // As much goes back as forward.
    assert!(blue.1.abs() < 0.02);
    // Close to it the light goes forward and the tube is thousands of times as cloudy.
    let near_it = tubes::opalescence(550.0, 1e-5, K_B);
    assert!(near_it.1 > 0.5 && near_it.0 > 1e3 * tubes::opalescence(550.0, 0.1, K_B).0);
}

#[test]
fn ice_grows_with_the_root_of_time() {
    // Stefan: √(2 k ΔT t / (ρ L)) with 2.2 W/(m K), 917 kg/m³, 334 kJ/kg: 10 K for 10 days give 0.352 m.
    let days = 86_400.0;
    near(cold::sheet(10.0, 10.0 * days).expect("ice"), 0.352, 0.03);
    // A wide well is nearly a flat wall.
    let flat = cold::sheet(5.0, 600.0).expect("ice");
    let round = tubes::mantle(5.0, 5.0, 600.0).expect("ice") - 5.0;
    near(round, flat, 0.01);
}

#[test]
fn water_is_densest_at_four_degrees() {
    let t = cold::densest().expect("water");
    assert!((t - 3.98).abs() < 0.1, "{t}");
}

#[test]
fn a_burst_of_steam_grows_with_the_root_of_time_at_last() {
    // Volume ∝ t^1.5 when the heat has to come through the water.
    let a = tubes::burst(7.0, 0.05).expect("bubble");
    let b = tubes::burst(7.0, 0.20).expect("bubble");
    near(b / a, 8.0, 0.10);
}

#[test]
fn blown_glass_keeps_its_volume_and_stiffens() {
    let law = hot::Law {
        a: -2.6,
        b: 4200.0,
        t0: 500.0,
    };
    // Soda-lime glass turns solid near 550–600 °C or 780–880 K.
    let t = law.transition().expect("glass");
    assert!((700.0..900.0).contains(&t), "{t}");
    let body = 1.0e-4;
    let at = |s| hot::blow(law, SIGMA, (body, 0.009), 300.0, 1273.0, s).expect("glass");
    let (a, b, late, later) = (at(10.0), at(20.0), at(300.0), at(400.0));
    for x in [a, b, late] {
        near(
            4.0 / 3.0 * std::f64::consts::PI * (x.outer.powi(3) - x.inner.powi(3)),
            body,
            1e-9,
        );
    }
    assert!(b.outer > a.outer && b.kelvin < a.kelvin);
    // The cold ball no longer answers to the breath.
    near(later.outer, late.outer, 1e-3);
}

#[test]
fn iron_lets_go_below_its_curie_point_and_hangs_down() {
    let swing = (9.81f64 / 0.17).sqrt();
    let run = |s| hot::release(1043.0, (0.2, 9.0, swing), (1950.0, 38.0), s).expect("run");
    assert!((run(5.0).angle - 0.2).abs() < 1e-12);
    // Mean field: m² falls to 1/9 at T/Tc = m / artanh(m) = 0.9618 with m = 1/3.
    let mut s = 5.0;
    while run(s).angle >= 0.2 {
        s += 0.05;
        assert!(s < 200.0);
    }
    near(run(s).kelvin, 0.9618 * 1043.0, 0.01);
    assert!(run(s + 25.0).angle.abs() < 0.03);
}

#[test]
fn squeezed_air_gets_hot_enough_for_cotton() {
    // γ = 1.4: 20 °C at 18 : 1 gives 931 K and 57 atmospheres.
    let (t, p) = hot::squeezed(1.4, 18.0).expect("air");
    near(t, 931.5, 0.002);
    near(p, 57.2 * 101_325.0, 0.002);
}

#[test]
fn solder_of_the_eutectic_has_no_first_crystals() {
    assert_eq!(sections::section(0.619).expect("mix").first, 0.0);
    // 40 % tin: (61.9 − 40) / (61.9 − 19) = 51.0 % of the weight; the lead is denser, so less of the area.
    let m = sections::section(0.40).expect("mix").first;
    assert!((0.42..0.51).contains(&m), "{m}");
    // By the balance of tin the plates of lead hold 45.4 % of the weight and 37 % of the volume.
    near(sections::section(0.619).expect("mix").plates, 0.37, 0.03);
}

#[test]
fn slow_cooling_makes_wide_bands() {
    let rate = |k: f64| k / 3.155_76e13;
    let a = sections::band(953.0, rate(20.0), 8.314);
    near(sections::band(953.0, rate(5.0), 8.314) / a, 2.0, 1e-9);
    // Octahedrites have bands of 0.2 to 3.3 mm.
    assert!((0.1e-3..1.7e-3).contains(&a), "{a}");
}

#[test]
fn charcoal_and_water_share_the_dye() {
    // No charcoal: nothing leaves. Weak binding: the closed form c = m / (V + K M q).
    near(
        beds::left_over(1.0, 0.1, 0.0, 250.0, 0.2).expect("c"),
        10.0,
        1e-9,
    );
    let c = beds::left_over(0.001, 0.1, 1.0, 250.0, 0.001).expect("c");
    near(c, 0.001 / (0.1 + 0.25), 1e-4);
}

#[test]
fn soot_settles_on_the_cold_side_only() {
    // v = K ν ΔT / (L T): 0.55 × 1.56e-5 × 10 / (0.0065 × 290) = 4.55e-5 m/s.
    let g = beds::settled(0.55, (300.0, 290.0), 0.0065, 1e-8, 1e6).expect("soot");
    near(g, 4.55e-7, 0.01);
    assert_eq!(
        beds::settled(0.55, (290.0, 300.0), 0.0065, 1e-8, 1e6).expect("soot"),
        0.0
    );
}

#[test]
fn turning_back_mixes_more() {
    let n = 40_000;
    let rng = echo_core::rng::Rng::new(3, 1);
    let mix = |turns: f64| {
        let mut blue = [0.0f64; 10];
        for i in 0..n {
            let y = (f64::from(i) + 0.5) / f64::from(n);
            let u = |k| rng.uniform_f64(i as u32, 0, k).max(1e-12);
            let z = (-2.0 * u(0).ln()).sqrt() * (2.0 * std::f64::consts::PI * u(1)).cos();
            if beds::origin(y, z, 0.07, turns) < 0.5 {
                blue[(y * 10.0) as usize] += 10.0 / f64::from(n);
            }
        }
        beds::disorder(&blue.map(|x| x.min(1.0)))
    };
    let (a, b, c, end) = (mix(0.0), mix(12.0), mix(24.0), mix(1e5));
    assert!(a < 1e-9 && b > 0.1 && c > b + 0.05, "{a} {b} {c}");
    // Fully mixed halves: ln 2 for each bead.
    near(end, std::f64::consts::LN_2, 0.01);
}

#[test]
fn helium_rises_by_centimetres_for_a_millikelvin() {
    // Entropy at 1.6 K in the tables: 284 J/(kg K); 1 mK lifts by 0.284 / 9.81 = 2.9 cm.
    near(cold::entropy(1.6, 2.17), 284.0, 0.05);
    near(
        cold::fountain((1.6, 1e-3), (2.17, 4.0), 9.81).expect("height"),
        0.029,
        0.05,
    );
    assert_eq!(
        cold::fountain((2.3, 1e-3), (2.17, 4.0), 9.81).expect("height"),
        0.0
    );
}

#[test]
fn a_third_of_the_carbon_dioxide_turns_to_snow() {
    // About 0.3 at room temperature, near one half from −18 °C.
    let x = cold::snow_share(20.0);
    assert!((0.25..0.35).contains(&x), "{x}");
    assert!((0.42..0.52).contains(&cold::snow_share(-18.0)));
}

#[test]
fn the_engine_gives_the_work_between_two_isotherms() {
    // One litre at one atmosphere and 350 K holds 0.03482 mol; 100 K and a ratio of 2 give 20.07 J.
    near(engines::turn_work(1e-3, 400.0, 300.0, 2.0), 20.07, 1e-3);
}

#[test]
fn a_red_wire_cools_by_radiation() {
    // Without a draught and with cold walls far below: t = ρ c r (T⁻³ − T₀⁻³) / (6 ε σ).
    let (a, b) = (1300.0f64, 1000.0f64);
    let r = 0.25e-3;
    let t = 7850.0 * 600.0 * r * (b.powi(-3) - a.powi(-3)) / (6.0 * 0.8 * SIGMA);
    near(engines::afterglow(SIGMA, a, r, 0.0, t), b, 0.005);
}
