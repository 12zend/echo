//! Ignition, spreading fire, blast waves, char and extinction.
//!
//! Terms: PH-12-001, PH-12-023

mod blast;
mod flames;
mod glow;
mod rooms;
mod small;
mod tubes;
mod wild;

use crate::Phenomenon;
use crate::gallery::Setting;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    small::MATCH_STRIKE,
    small::CANDLE_OUT,
    small::BURNING_DRIP,
    small::SINGING_FLAME,
    small::GAS_STOVE_YELLOW,
    tubes::FLAME_FRONT,
    tubes::MICROGRAVITY_FLAME,
    glow::SMOULDER,
    glow::LOG_CHAR,
    glow::STEEL_WOOL,
    glow::SOOT_FOIL,
    rooms::ROOM_FIRE,
    rooms::BACKDRAFT,
    blast::BLAST_WAVE,
    blast::DUST_EXPLOSION,
    wild::WILDFIRE,
    wild::FIRE_WHIRL,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[("log_char", Setting::Place("gravel"))];

#[cfg(test)]
mod tests {
    use super::{blast, flames, glow, rooms, small, tubes, wild};

    fn near(a: f64, b: f64, share: f64) {
        assert!((a - b).abs() <= share * b.abs(), "{a} is not {b}");
    }

    /// Terms: PH-12-006, PH-12-023
    #[test]
    fn heights_and_rhythm_of_flames() {
        // Heskestad by hand: 1 MW on 1 m. 1000^0.4 = 15.849.
        near(flames::flame_height(1.0e6, 1.0), 2.704, 1e-3);
        near(flames::puffing(4.0), 0.75, 1e-9);
        // The age is the integral of dy/u.
        let n = 200_000;
        let sum: f64 = (0..n)
            .map(|i| 2.0 / f64::from(n) / flames::climb((f64::from(i) + 0.5) * 2.0 / f64::from(n)))
            .sum();
        near(flames::age(2.0), sum, 2e-3);
        // Byram by hand: 1000 kW/m, 1000^0.46 = 23.99.
        near(wild::byram(1.0e6), 1.859, 1e-3);
    }

    /// Terms: PH-12-012
    #[test]
    fn smouldering_runs_as_a_circle() {
        let (n, h) = ([121, 121], 1e-3);
        let t = glow::arrival(n, h, [0.06, 0.06], |_, _| 2e-3);
        for (i, j) in [(110, 60), (60, 5), (100, 100), (20, 90)] {
            let r = (f64::from(i) * h - 0.06).hypot(f64::from(j) * h - 0.06);
            near(t[(i + j * 121) as usize], r / 2e-3, 0.03);
        }
    }

    /// Terms: PH-12-001
    #[test]
    fn a_hotter_coil_lights_the_match_sooner() {
        let slow = small::delay(5.670_374e-8, 1100.0).expect("delay");
        let fast = small::delay(5.670_374e-8, 1300.0).expect("delay");
        assert!(fast < slow && fast > 0.0);
        // The delay goes as the flux to the power −2, and the flux as T⁴ nearly.
        near(slow / fast, (1300.0f64 / 1100.0).powi(8), 0.05);
    }

    /// Terms: PH-12-027
    #[test]
    fn an_open_tube_sings_with_the_flame_low() {
        let at = |x: f64| small::swell(0.6, 343.0, x * 0.6, 1.0e-3, 0.02).expect("rate");
        // Rayleigh: a Rijke tube sounds with the heat in the lower half and is damped by it in the upper.
        assert!(at(0.25) > 0.0);
        near(at(0.75), -at(0.25), 1e-6);
        assert!(at(0.5).abs() < 1e-6 * at(0.25));
    }

    /// Terms: PH-12-002, PH-12-019
    #[test]
    fn bowls_and_balls_of_flame() {
        near(tubes::stretch(0.02, 0.0), 1.0, 1e-4);
        // Half a sphere has twice the area of its circle.
        near(tubes::stretch(0.02, 0.02), 2.0, 0.05);
        assert!(tubes::burning_speed(1.05) > tubes::burning_speed(0.7));
        // Spalding by hand: ln 9 / ln(1 + 1/15.1) = 2.1972 / 0.064123.
        near(tubes::standoff(8.0, 15.1), 34.27, 2e-3);
    }

    /// Terms: PH-12-021, PH-12-034
    #[test]
    fn smoke_fills_a_room_until_it_flashes_over() {
        // Zukoski by hand: 0.21 (ρ² g / (cp T))^(1/3) Q^(1/3) z^(5/3).
        let k: f64 = 0.21 * (1.204f64.powi(2) * 9.806_65 / (1005.0 * 293.15)).cbrt();
        near(
            rooms::drawn(5.0e5, 1.7),
            k * 5.0e5f64.cbrt() * 1.7f64.powf(5.0 / 3.0),
            1e-9,
        );
        let room = rooms::Box4 {
            room: [3.8, 3.0, 2.4],
            open: [2.7, 2.02],
        };
        let at = |t| rooms::zones(room, 190.0, 0.012, t);
        let list: Vec<_> = [15.0, 40.0, 80.0].map(at).into();
        assert!(list.windows(2).all(|w| w[1].kelvin > w[0].kelvin));
        assert!(list[1].edge < list[0].edge && list[2].edge > 0.4);
        // Flashover power of Thomas (1981) in kW: 7.8 A_walls + 378 A √H; the model must be near it.
        let flash = at(300.0).flash.expect("flashover");
        let (area, open) = (
            2.0 * (3.8 * 3.0 + 6.8 * 2.4) - 2.7 * 2.02,
            2.7 * 2.02f64.powf(1.5),
        );
        let thomas = 7.8 * area + 378.0 * open;
        let model = 190.0 * flash * flash * 1e-3;
        assert!(
            model > 0.5 * thomas && model < 2.0 * thomas,
            "{model} {thomas}"
        );
        // A small fire never gets there.
        assert!(rooms::zones(room, 3.0, 0.012, 150.0).flash.is_none());
    }

    /// Terms: PH-12-022
    #[test]
    fn cool_air_runs_into_a_hot_room() {
        assert!(rooms::inflow(293.15, 2.0).abs() < 1e-9);
        near(rooms::inflow(586.3, 2.0), 0.44 * 9.806_65f64.sqrt(), 1e-9);
    }

    /// Terms: PH-12-032
    #[test]
    fn shocks_slow_down_to_sound() {
        near(blast::squeeze(1.0), 1.0, 1e-12);
        // Rankine–Hugoniot table for γ = 1.4: M = 2 gives 2.667; the limit is 6.
        near(blast::squeeze(2.0), 8.0 / 3.0, 1e-9);
        near(blast::squeeze(1e4), 6.0, 1e-4);
        let r = |t| blast::radius(t, 30.0, 343.0);
        // Early: r ∝ t^(2/5).
        near((r(4e-5) / r(2e-5)).log2(), 0.4, 0.01);
        // Late: the speed of sound.
        near((r(2.01) - r(2.0)) / 0.01, 343.0, 0.01);
    }
}
