//! Water and mud that run down a valley or up a river.
//!
//! Terms: PH-17-002, PH-17-022, PH-17-043

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Length, Pressure, Quantity};
use echo_geo::slope::bingham::BinghamFlow;
use echo_hydro::coastal::bore::conjugate_depth;

use super::kit::{Swarm, Track, chances, hump, jolt, text};
use super::water::heard;
use super::{AIR, Voice};
use crate::Cx;
use crate::shapes::v;

/// Tone (Hz) of a layer of water full of bubbles, `deep` m thick, that swings between its open top and the
/// clear water below: a quarter of a wave fits in, and sound runs with Wood's speed `√(γp / ρβ(1−β))` in a
/// mixture with the share `gas` of air.
///
/// Terms: PH-17-022
fn cloud_tone(deep: f64, gas: f64) -> f64 {
    (1.4 * 101_325.0 / (998.0 * gas * (1.0 - gas))).sqrt() / (4.0 * deep)
}

/// Air over water in a jump, `0.018 (Fr − 1)^1.245` (Rajaratnam 1967; cited from memory, unverified).
pub(super) fn swallowed(froude: f64) -> f64 {
    0.018 * (froude - 1.0).max(0.0).powf(1.245)
}

/// The roller on the front of the bore stands still in the picture, which runs along with it. It takes in air
/// like a jump of the same strength.
pub(super) fn tidal_bore(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (d1, froude) = (cx.get("depth"), cx.get("froude"));
    let high = conjugate_depth(Length::new(d1), froude).value() - d1;
    let flow = froude * (g * d1).sqrt() * d1;
    let air = swallowed(froude) * flow;
    // The cloud under the roller is a quarter of its height deep and a tenth of it is air, as for the
    // breaking wave (orders of magnitude, unverified).
    let deep = 0.25 * high;
    let tone = cloud_tone(deep, 0.1);
    let half = 0.5 * cx.get("width");
    let n = 10u32;
    let long = 2.0 * half / f64::from(n);
    // The air goes in by gulps: 4 % of the stream wavers (as for the breaking wave).
    // `p = ρ q̇ / 4πr` at the tone of the cloud.
    let rumble = hump(
        (AIR.0 * tone / 2.0 * 0.04 * air * long).powi(2),
        tone,
        4.0,
        3.0,
    );
    (0..n)
        .map(|k| {
            let rng = Rng::new(cx.count("seed") as u64, 0xB04E + k);
            let mut track = Track::new(cx, seconds);
            let turn = 2.0 * PI * rng.uniform_f64(k, 0, 0);
            Swarm::new(
                (1e-4, (0.02 * high).min(0.06)),
                air * long * heard(deep),
                1.0,
            )
            .add(&mut track, &rng, |t| {
                0.75 + 0.25 * (2.0 * PI * 0.6 * t + turn).sin()
            })?;
            track.rush(&rng.with_stream(0xB14E + k), |_, f| rumble(f));
            let z = (f64::from(k) + 0.5) * long - half;
            Ok(track.voice(v(-0.10 * half * (z / half).powi(2), high, z)))
        })
        .collect()
}

/// The top of the flow runs faster than its front and carries the stones there; they tip over the edge and drop on
/// the wet bed. Mud and soft ground make it a dull rumble.
pub(super) fn debris_flow(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let slope = cx.get("slope").to_radians();
    let depth = cx.get("depth");
    let flow = BinghamFlow::new(
        Density::new(cx.get("density")),
        Acceleration::new(g),
        slope,
        Pressure::new(cx.get("strength")),
        Quantity::new(cx.get("viscosity")),
    )
    .map_err(text)?;
    let deep = Length::new(depth);
    let speed = flow.flux_per_width(deep).map_err(text)?.value() / depth;
    let top = flow.velocity(deep, deep).map_err(text)?.value();
    let wide = cx.get("wide");
    let n = 5u32;
    // Stones that lie on the front of the picture, about 100 on a square metre.
    let rate = 100.0 * (top - speed).max(0.0) * wide / f64::from(n);
    let fall = (2.0 * g * depth).sqrt();
    (0..n)
        .map(|k| {
            let rng = Rng::new(cx.count("seed") as u64, 0xDEB0 + k);
            let mut track = Track::new(cx, seconds);
            let mut failed = Ok(());
            let range = (track.from - 0.1, track.until());
            chances(
                &rng,
                rate,
                range,
                |_| 1.0,
                |t, u| {
                    // Sizes as in the picture; the flow is out of sight before it comes to the start.
                    let r = 0.5 * (0.06 + 0.62 * u(0).powi(5));
                    let hit = fall * (0.4 + 0.6 * u(1));
                    let mass = 2650.0 * 4.0 / 3.0 * PI * r.powi(3);
                    // Wet gravel: 50 MPa (representative, unverified).
                    match super::impacts::touch(mass, 1e6, r, 5e10, 5e7, hit) {
                        Ok(last) => jolt(&mut track, t, r, 1.1 * hit, last),
                        Err(e) => failed = Err(e),
                    }
                },
            );
            failed?;
            let z = ((f64::from(k) + 0.5) / f64::from(n) - 0.5) * wide;
            let place = |t: f64| {
                let x = -16.0 + speed * t;
                v(x, -x * slope.tan(), z)
            };
            let (a, b) = (cx.time - 60.0, cx.time + seconds);
            Ok(track.along(vec![(a, place(a)), (b, place(b))]))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sounds::RATE;
    use crate::sounds::check::*;

    /// The bore in the bay of Mont-Saint-Michel had its strongest tone at 76 to 77 Hz (Chanson 2009, *J. Acoust.
    /// Soc. Am.* 125, 3561; abstract). How high it was is not known here: bores of that bay are some
    /// decimetres high, and 0.3 to 1 m is taken.
    #[test]
    fn a_bore_rumbles_as_low_as_measured() {
        let tone = |high: f64| cloud_tone(0.25 * high, 0.1);
        assert!(tone(1.0) < 76.0 && tone(0.3) > 77.0);
        // 0.4 m of water and a jump of half a metre.
        let froude = 1.9;
        let high = conjugate_depth(Length::new(0.4), froude).value() - 0.4;
        let given = [("depth", 0.4), ("froude", froude)];
        let p = heard_from("tidal_bore", &given, 0.0, 1.0);
        let peak = peak_tone(&p, 20.0, 300.0);
        assert!((55.0..110.0).contains(&peak), "{peak} for {high} m");
    }

    /// A stronger bore spends more power, `ρ g q (d₂−d₁)³ / 4 d₁ d₂`, and is louder.
    #[test]
    fn a_stronger_bore_is_louder() {
        let l = |f: f64| level(&heard_from("tidal_bore", &[("froude", f)], 0.0, 0.5));
        assert!(l(2.4) > l(1.7) && l(1.7) > l(1.2));
    }

    /// Mud that is not deep enough to flow is silent: the depth `τ / ρ g sin θ` of Bingham.
    #[test]
    fn mud_at_rest_is_silent() {
        let hold: f64 = 2500.0 / (2000.0 * 9.80665 * 11f64.to_radians().sin());
        let l = |h: f64| level(&heard_from("debris_flow", &[("depth", h)], 0.0, 0.5));
        assert!(l(0.98 * hold) < -50.0, "{}", l(0.98 * hold));
        assert!(l(1.6) > 40.0);
        let p = heard_from("debris_flow", &[], 0.0, 1.0);
        assert!(p.len() == RATE as usize);
        assert!(band(&p, 20.0, 500.0) > 0.5 * band(&p, 0.0, 24_000.0));
    }
}
