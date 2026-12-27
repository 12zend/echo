//! Thunder.
//!
//! Terms: PH-09-027, PH-17-020

use std::f64::consts::PI;

use echo_light::integrator::PrimitiveShape;

use super::{AIR, RATE, Voice};
use crate::Cx;
use crate::shapes::V;

/// Heat that a return stroke leaves in a metre of channel, J (Krider, Dawson & Uman 1968: 2.3·10⁵ for a
/// single stroke, as commonly quoted; unverified).
const HEAT: f64 = 2.3e5;
/// Share of it that becomes sound (Holmes et al. 1971: 0.18 %, as commonly quoted; unverified).
const SHARE: f64 = 0.0018;
/// Most voices of a flash. The ears need about as long for a voice as the voice for a second of sound.
const VOICES: usize = 200;

/// Length of the pressure wave of a piece, s. The loudest tone of Few (1969),
/// `0.63 c √(p₀/E)` (unverified), is where the spectrum of an N-wave is highest, `0.66/τ`.
fn wave_length_s() -> f64 {
    0.66 / (0.63 * AIR.1 * (101_325.0 / HEAT).sqrt())
}

/// Corners of the channel that reached the ground, taken from the bright tube of the picture.
fn channel(cx: &Cx) -> Result<Vec<Vec<V>>, String> {
    let entry = crate::find("lightning").ok_or("no lightning")?;
    let parts = (entry.build)(cx)?;
    let Some(PrimitiveShape::Mesh(mesh)) = parts.primitives.first().map(|p| &p.shape) else {
        return Err("no channel".into());
    };
    // Tubes of 9 rings with 6 corners.
    Ok(mesh
        .mesh()
        .vertices
        .chunks_exact(54)
        .map(|tube| {
            tube.chunks_exact(6)
                .map(|ring| ring.iter().fold(V::zero(), |a, b| a + *b) * (1.0 / 6.0))
                .collect()
        })
        .collect())
}

/// Every piece of the crooked channel sends out an N-wave at the moment of the flash. The wave of a
/// straight piece is as much longer as its far end is farther away: here for a listener on the ground in
/// an unknown direction. Pieces add up at the ear, which knows the distances: peals and claps come from
/// the shape of the channel.
pub(super) fn thunder(cx: &Cx, _seconds: f64) -> Result<Vec<Voice>, String> {
    let (rho, _) = AIR;
    let tau = wave_length_s();
    // Pressure times distance for a metre of a line that sends out `HEAT × SHARE` per metre
    // (`echo_atmos::thunderstorm::thunder::synthesize_thunder`).
    let per_metre = (HEAT * SHARE * rho / (PI * tau * tau)).sqrt();
    let tubes = channel(cx)?;
    let pieces: usize = tubes.iter().map(|t| t.len() - 1).sum();
    // Pieces of one tube go together when there are too many.
    let join = pieces.div_ceil(VOICES).next_power_of_two().min(8);
    let mut voices = Vec::new();
    for tube in &tubes {
        for k in (0..tube.len() - 1).step_by(join) {
            let along = tube[k + join] - tube[k];
            let long = along.norm();
            if long < 1e-6 {
                continue;
            }
            let spread = (along.x.hypot(along.z) / 2f64.sqrt() / AIR.1).max(1.0 / RATE);
            // Integral of the N-wave, which the length of the piece smears.
            let sum = |t: f64| {
                if (0.0..tau).contains(&t) {
                    t - t * t / tau
                } else {
                    0.0
                }
            };
            let n = ((tau + spread) * RATE).ceil() as usize + 1;
            let pressure = (0..n)
                .map(|i| {
                    let t = i as f64 / RATE;
                    (per_metre * long * (sum(t) - sum(t - spread)) / spread) as f32
                })
                .collect();
            voices.push(Voice::at((tube[k] + tube[k + join]) * 0.5, 0.0, pressure));
        }
    }
    Ok(voices)
}

#[cfg(test)]
mod tests {
    use super::super::noise::measure::*;
    use super::*;
    use crate::library;
    use crate::shapes::v;

    fn voices(given: &[(&str, f64)]) -> Vec<Voice> {
        let given: Vec<_> = given.iter().map(|(k, x)| (k.to_string(), *x)).collect();
        let e = crate::find("lightning").unwrap();
        e.listen(library::params(), &given, 0.0, 5.0).unwrap()
    }

    /// Sound at a place in open air without losses.
    fn at(voices: &[Voice], ear: V) -> Vec<f32> {
        let far = voices
            .iter()
            .map(|w| (w.path[0].1 - ear).norm())
            .fold(0.0, f64::max);
        let mut out = vec![0.0f32; ((far / AIR.1 + 0.1) * RATE) as usize];
        for w in voices {
            let r = (w.path[0].1 - ear).norm();
            let first = (r / AIR.1 * RATE) as usize;
            for (i, p) in w.pressure.iter().enumerate() {
                out[first + i] += p / r as f32;
            }
        }
        out
    }

    fn lasts(p: &[f32]) -> f64 {
        let first = p.iter().position(|p| *p != 0.0).unwrap();
        (p.len() - first) as f64 / RATE - 0.1
    }

    /// The channel goes from the cloud to the ground without a gap.
    #[test]
    fn the_channel_is_that_of_the_picture() {
        let w = voices(&[]);
        assert!(w.len() <= VOICES, "{}", w.len());
        let y: Vec<f64> = w.iter().map(|w| w.path[0].1.y).collect();
        let (lo, hi) = y
            .iter()
            .fold((9e9f64, 0f64), |(a, b), y| (a.min(*y), b.max(*y)));
        assert!(lo < 40.0 && (1900.0..2100.0).contains(&hi), "{lo} {hi}");
    }

    /// Thunder lasts for the difference of the ways to the near and the far end of the channel: at the
    /// foot of a vertical one of 2 km, 5.8 s; from farther away less; from a higher cloud longer.
    #[test]
    fn thunder_lasts_as_long_as_the_channel_is_deep() {
        let low = voices(&[]);
        for d in [300.0, 1000.0, 4000.0] {
            // Mean over four sides, since the channel leans.
            let mean = (0..4)
                .map(|k| {
                    let (s, c) = (0.5 * PI * f64::from(k)).sin_cos();
                    lasts(&at(&low, v(d * c, 1.7, d * s)))
                })
                .sum::<f64>()
                / 4.0;
            let straight = (d.hypot(2000.0) - d) / AIR.1;
            // A crooked channel leaves the vertical by some hundred metres.
            assert!(mean > 0.8 * straight, "{d}: {mean} {straight}");
            assert!(mean < straight + 2.0, "{d}: {mean} {straight}");
        }
        let ear = v(1000.0, 1.7, 0.0);
        let high = voices(&[("height", 4.0)]);
        assert!(lasts(&at(&high, ear)) > 1.3 * lasts(&at(&low, ear)));
    }

    /// Holmes et al. (1971) found 1 to 17 MJ of sound in a flash, with the most sound between 4 and
    /// 125 Hz (as commonly quoted, unverified). One stroke of a flash belongs at the lower end.
    #[test]
    fn energy_and_pitch_are_those_of_measured_thunder() {
        let w = voices(&[]);
        let ear = v(3000.0, 1.7, 0.0);
        let p = at(&w, ear);
        let r2 = 3000f64.powi(2) + 1000f64.powi(2);
        let (rho, c) = AIR;
        let joule = square(&p) * p.len() as f64 / RATE / (rho * c) * 4.0 * PI * r2;
        assert!((3e5..5e6).contains(&joule), "{joule:e}");
        let hz = loudest_third(&p, 12.0);
        assert!((10.0..160.0).contains(&hz), "{hz}");
    }
}
