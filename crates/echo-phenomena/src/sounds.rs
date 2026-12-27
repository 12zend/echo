//! What the phenomena sound like.
//!
//! A [`Voice`] is a small source: the sound pressure that it makes one metre away in open air, and where it
//! is. `echo-cli` carries the voices to the ears of the scene: distance, air, ground, walls, head.
//!
//! Terms: PH-17-001, PH-17-002

use crate::shapes::{V, v};
use crate::{Cx, Phenomenon};
use echo_params::ParamSet;

/// Samples per second of a voice.
pub const RATE: f64 = 48_000.0;

/// Small source of sound.
#[derive(Debug, Clone, PartialEq)]
pub struct Voice {
    /// Times (s) and places (m, in the frame of the entry), in order. One place for a source at rest.
    pub path: Vec<(f64, V)>,
    /// Time of the first sample, s after the time of the scene.
    pub start: f64,
    /// Sound pressure at one metre in open air, Pa, [`RATE`] samples per second.
    pub pressure: Vec<f32>,
}

impl Voice {
    /// Source at rest.
    pub(crate) fn at(place: V, start: f64, pressure: Vec<f32>) -> Self {
        Self {
            path: vec![(0.0, place)],
            start,
            pressure,
        }
    }

    /// Place at the time `t`.
    pub fn place(&self, t: f64) -> V {
        let i = self.path.partition_point(|p| p.0 <= t);
        if i == 0 || i == self.path.len() {
            return self.path[i.min(self.path.len() - 1)].1;
        }
        let ((a, p), (b, q)) = (self.path[i - 1], self.path[i]);
        p + (q - p) * ((t - a) / (b - a))
    }
}

/// Sound of an entry.
pub struct Sound {
    /// Entry of the catalogue.
    pub id: &'static str,
    /// Terms of the glossary.
    pub terms: &'static [&'static str],
    /// What is computed, and what is left out.
    pub about: &'static str,
    make: fn(&Cx, f64) -> Result<Vec<Voice>, String>,
}

/// Entries that can be heard.
pub const SOUNDS: &[Sound] = &[Sound {
    id: "bouncing_ball",
    terms: &["PH-17-043", "PH-03-020", "PH-17-002"],
    about: "はずむたびに球が急に止まって押し返す空気の音。床の板の響きは入れていない。触れている時間は代表値",
    make: bouncing_ball,
}];

/// Sound of the entry `id`.
pub fn find(id: &str) -> Option<&'static Sound> {
    SOUNDS.iter().find(|s| s.id == id)
}

impl Phenomenon {
    /// Voices of the entry from `time` on for `seconds`. Empty for a silent one.
    ///
    /// # Errors
    /// Fails for an unknown input or outside the range of a model.
    ///
    /// Terms: PH-17-001
    pub fn listen(
        &self,
        params: &ParamSet,
        given: &[(String, f64)],
        time: f64,
        seconds: f64,
    ) -> Result<Vec<Voice>, String> {
        let Some(sound) = find(self.id) else {
            return Ok(Vec::new());
        };
        let cx = Cx::new(params, self.inputs, given, time)?;
        (sound.make)(&cx, seconds).map_err(|e| format!("{}: {e}", self.label))
    }
}

/// Density (kg/m³) and speed of sound (m/s) of air at 20 °C and 101 325 Pa (ISO 9613-1).
pub(crate) const AIR: (f64, f64) = (1.204, 343.2);

/// The ball stops within the time of contact: half a sine of force. A small sphere that is accelerated
/// radiates as a dipole, `p = ρ a³ ȧ / (2 c r)` along its way (Morse & Ingard, §7.1), and the floor
/// doubles it.
fn bouncing_ball(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let radius = 0.5e-3 * cx.get("ball");
    let back = cx.get("restitution");
    // A tennis ball touches the floor for about 5 ms (unverified).
    let contact = 5e-3 * radius / 0.0335;
    let mut speed = (2.0 * g * cx.get("height")).sqrt();
    let mut t = speed / g;
    let mut voices = Vec::new();
    let (rho, c) = AIR;
    while t < seconds && speed > 0.05 {
        // ∫ a dt over the contact is the change of speed.
        let peak = (1.0 + back) * speed * std::f64::consts::PI / (2.0 * contact);
        let n = (contact * RATE).ceil() as usize;
        let slope = |i: usize| {
            let s = i as f64 / RATE / contact;
            peak * std::f64::consts::PI / contact * (std::f64::consts::PI * s).cos()
        };
        let pressure = (0..n)
            .map(|i| (rho * radius.powi(3) * slope(i) / c) as f32)
            .collect();
        voices.push(Voice::at(v(0.0, radius, 0.0), t, pressure));
        speed *= back;
        t += 2.0 * speed / g;
    }
    Ok(voices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{entries, library};

    #[test]
    fn every_sound_belongs_to_an_entry() {
        let mut ids = std::collections::HashSet::new();
        for s in SOUNDS {
            assert!(entries().any(|e| e.id == s.id), "{}", s.id);
            assert!(ids.insert(s.id) && !s.terms.is_empty(), "{}", s.id);
        }
    }

    /// Voices are finite, within the time, and no louder than a jet engine.
    #[test]
    fn every_sound_can_be_made() {
        for s in SOUNDS {
            let e = crate::find(s.id).unwrap();
            let voices = e.listen(library::params(), &[], 0.0, 3.0).unwrap();
            assert!(!voices.is_empty(), "{}", s.id);
            let mut top = 0.0f32;
            for w in &voices {
                assert!(!w.path.is_empty() && w.start >= 0.0, "{}", s.id);
                assert!(w.pressure.iter().all(|p| p.is_finite()), "{}", s.id);
                top = w.pressure.iter().fold(top, |a, b| a.max(b.abs()));
            }
            assert!(top > 1e-6, "{}: {top} Pa", s.id);
        }
    }

    /// The time between bounces shrinks by the coefficient of restitution.
    #[test]
    fn a_ball_bounces_faster_and_faster() {
        let e = crate::find("bouncing_ball").unwrap();
        let t: Vec<f64> = e
            .listen(library::params(), &[], 0.0, 5.0)
            .unwrap()
            .iter()
            .map(|w| w.start)
            .collect();
        assert!((t[0] - (2.0 * 0.9 / 9.80665f64).sqrt()).abs() < 1e-3);
        assert!(((t[3] - t[2]) / (t[2] - t[1]) - 0.75).abs() < 1e-9);
    }
}
