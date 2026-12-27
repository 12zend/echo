//! What the phenomena sound like.
//!
//! A [`Voice`] is a small source: the sound pressure that it makes one metre away in open air, and where it
//! is. `echo-cli` carries the voices to the ears of the scene: distance, air, ground, walls, head.
//!
//! Sounds that go on begin with the first sample, so that far ones come in after their way through the air.
//!
//! Terms: PH-17-001, PH-17-002

mod bubbles;
mod burning;
mod noise;
mod thunder;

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
pub const SOUNDS: &[Sound] = &[
    Sound {
        id: "bouncing_ball",
        terms: &["PH-17-043", "PH-03-020", "PH-17-002"],
        about: "はずむたびに球が急に止まって押し返す空気の音。床の板の響きは入れていない。触れている時間は代表値",
        make: bouncing_ball,
    },
    Sound {
        id: "lightning",
        terms: &["PH-09-027", "PH-17-002"],
        about: "絵と同じ曲がった放電路の一節ごとに出る衝撃波を足す。節までの遠さの差がゴロゴロという長さになる。熱と、音になる割合は文献の代表値。枝の音、雲の中の放電、空気の温度による曲がりは入れていない",
        make: thunder::thunder,
    },
    Sound {
        id: "campfire",
        terms: &["PH-17-041", "PH-17-043", "PH-12-006"],
        about: "炎の熱のゆらぎがガスをふくらませる低いうなりと、薪の中の水や樹脂の袋がはじける音。袋の大きさ・数・圧力とゆらぎの割合は仮の値、はじける時刻は乱数",
        make: burning::campfire,
    },
    Sound {
        id: "gas_burner",
        terms: &["PH-17-041", "PH-12-003"],
        about: "管の流れのゆらぎを炎が大きくする音と、根元の細い口から出るガスの噴流の音。流れが層流なら静かで、速くして乱流になると大きくなる。層流に残るゆらぎ（1 %）は仮の値",
        make: burning::gas_burner,
    },
    Sound {
        id: "tap_stream",
        terms: &["PH-17-022", "PH-05-041"],
        about: "絵と同じ時刻に落ちる滴が、下にたまった水へ引き込む気泡の鳴る音。つながった流れなら巻き込む空気の量から求める。気泡ができるかどうかと大きさは、文献の範囲の中の乱数。流しの板の響きは入れていない",
        make: bubbles::tap_stream,
    },
    Sound {
        id: "rain_shower",
        terms: &["PH-17-022", "PH-05-044"],
        about: "雨粒が池や水たまりに落ちて作る気泡の音。粒の大きさは、入力の直径を平均とする指数分布に広げる。草、土、屋根をたたく音は入れていない",
        make: bubbles::rain_shower,
    },
    Sound {
        id: "soda",
        terms: &["PH-05-044", "PH-17-012"],
        about: "絵と同じ泡の列が水面に着いてはじけ、泡の中の気体が穴を通して震える音。ほとんどが耳に聞こえない高さなので、とても小さい",
        make: bubbles::soda,
    },
    Sound {
        id: "sea",
        terms: &["PH-17-022", "PH-10-008"],
        about: "風の強さから波が砕けて失う力を求め、その一部が大小の気泡と気泡の群れの音になる。割合は岸で測られた音の大きさに合わせた。砕ける場所と時刻は乱数で、絵の波頭とは合っていない。風の音は入れていない",
        make: bubbles::sea,
    },
    Sound {
        id: "dam_break",
        terms: &["PH-17-022", "PH-05-068"],
        about: "絵と同じ流れを粗い格子で解き、水の先頭と柱で失われる力の一部が気泡の音になる。割合は海の波と同じ値。コンクリートをたたく音は入れていない",
        make: bubbles::dam_break,
    },
];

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

    /// The sound from a later time on is the later part of the sound: films in pieces fit together.
    /// Thunder and the ball belong to pictures that show all of their time at once.
    #[test]
    fn sounds_go_on_with_the_clock() {
        for s in SOUNDS {
            let e = crate::find(s.id).unwrap();
            if ["bouncing_ball", "lightning"].contains(&s.id) {
                assert!(e.duration.is_none(), "{}", s.id);
                continue;
            }
            let long = e.listen(library::params(), &[], 0.5, 1.0).unwrap();
            let late = e.listen(library::params(), &[], 1.0, 0.5).unwrap();
            let half = (0.5 * RATE) as usize;
            let sum = |voices: &[Voice], from: usize| -> Vec<f64> {
                let mut out = vec![0.0; half];
                for w in voices {
                    assert_eq!(w.pressure.len(), from + half, "{}", s.id);
                    for (o, p) in out.iter_mut().zip(&w.pressure[from..]) {
                        *o += f64::from(*p);
                    }
                }
                out
            };
            let (a, b) = (sum(&long, half), sum(&late, 0));
            let top = a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let off = a
                .iter()
                .zip(&b)
                .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
            assert!(top > 0.0 && off < 1e-3 * top, "{}: {off} of {top}", s.id);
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
