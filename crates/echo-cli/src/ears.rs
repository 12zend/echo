//! What a person at the place of the camera hears: the voices of the phenomena, carried to two ears.
//!
//! The way of the sound: delay and loss with the distance (with the Doppler shift of moving things),
//! absorption by the air (ISO 9613-1), the echo of the ground, the echoes of the walls of a room, and
//! the shadow of the head. Not computed: sound around obstacles, wind, the shape of the outer ear.
//!
//! Terms: PH-17-001, PH-17-003, PH-17-007, PH-17-015, PH-17-017, PH-17-027, PH-16-046, PH-16-047

use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use echo_acoustics::propagation::absorption::{Atmosphere, iso_9613_1_attenuation};
use echo_core::math::Vec3;
use echo_core::units::{Dimensionless, Frequency, Pressure, Temperature};
use echo_params::ParamSet;
use echo_phenomena::Placement;
use echo_phenomena::sounds::{RATE, Voice};
use rayon::prelude::*;
use serde_json::json;

use crate::config::{EarsSection, SceneFile};
use crate::eye::fourier;
use crate::{CliError, err};

/// File name of the sound: two channels, 16 bit.
pub const SOUND_FILE: &str = "sound.wav";
/// File name of its record.
pub const SOUND_RECORD_FILE: &str = "sound.json";

/// Radius of a head, m (Woodworth; Duda & Martens 1998).
const HEAD: f64 = 0.0875;

/// Sound at the two ears, Pa.
#[derive(Debug, Clone, PartialEq)]
pub struct Heard {
    /// Left and right.
    pub ears: [Vec<f32>; 2],
    /// Phenomena that were heard.
    pub sources: Vec<String>,
}

/// Ears of a scene.
struct Listener<'a> {
    head: Vec3<f64>,
    /// Unit vector to the right.
    right: Vec3<f64>,
    ears: &'a EarsSection,
    /// Speed of sound, m/s.
    c: f64,
}

/// Head that a wave from the angle `theta` (rad) to the axis of an ear meets: extra delay (s) and the
/// high-frequency gain of a first-order filter. Brown & Duda (1998).
///
/// Terms: PH-16-047, PH-17-029
fn shadow(theta: f64, c: f64) -> (f64, f64) {
    let delay = if theta < 0.5 * PI {
        -HEAD / c * theta.cos()
    } else {
        HEAD / c * (theta - 0.5 * PI)
    };
    let gain = 1.05 + 0.95 * (theta / (150.0 / 180.0)).cos();
    (delay, gain)
}

impl Listener<'_> {
    /// Time at which the sound that arrives at the time `t` left the source at `at`: the root `s` of
    /// `s + r(s)/c = t`. `last` is the answer for a slightly earlier `t`. A source faster than sound is
    /// heard from several places at once; this follows one of them.
    ///
    /// Terms: PH-17-017
    fn left(&self, t: f64, last: Option<f64>, at: impl Fn(f64) -> Vec3<f64>) -> f64 {
        let late = |s: f64| s + (at(s) - self.head).norm() / self.c - t;
        // The distance is never negative, so the root lies before `t`; the last one was too early.
        let (mut hi, mut above) = (t, late(t));
        let mut lo = last.unwrap_or(t - above - 1.0 / RATE);
        let mut below = late(lo);
        while below > 0.0 {
            (hi, above) = (lo, below);
            lo -= 2.0 * (t - lo);
            below = late(lo);
        }
        // Regula falsi; the weight of an end that stays is halved (Illinois).
        for _ in 0..80 {
            let s = (hi * below - lo * above) / (below - above);
            if !(s > lo && s < hi) || hi - lo < 1e-10 {
                break;
            }
            let y = late(s);
            if y.abs() < 1e-10 {
                return s;
            }
            if y > 0.0 {
                (hi, above) = (s, y);
                below *= 0.5;
            } else {
                (lo, below) = (s, y);
                above *= 0.5;
            }
        }
        if above < -below { hi } else { lo }
    }

    /// Adds one voice to the ear `side` (−1 left, 1 right), mirrored by `mirror` and weakened by `gain`.
    fn direct(
        &self,
        out: &mut [f64],
        voice: &Voice,
        side: f64,
        gain: f64,
        place: impl Fn(Vec3<f64>) -> Vec3<f64>,
    ) {
        let p = &voice.pressure;
        // One-pole filter of the head, by the bilinear transform.
        let w0 = self.c / HEAD;
        let k = 2.0 * RATE / (2.0 * w0);
        let (mut last_in, mut last_out) = (0.0, 0.0);
        let mut started = false;
        let still = (place(voice.path[0].1) - self.head).norm() / self.c;
        let mut last_left = None;
        for (i, o) in out.iter_mut().enumerate() {
            let t = i as f64 / RATE;
            // The sound that arrives now left when the source was elsewhere.
            let left = if voice.path.len() == 1 {
                t - still
            } else {
                self.left(t, last_left, |s| place(voice.place(s)))
            };
            last_left = Some(left);
            let to = place(voice.place(left)) - self.head;
            let r = to.norm().max(0.1);
            let theta = (to.dot(self.right) * side / r).clamp(-1.0, 1.0).acos();
            let (late, alpha) = shadow(theta, self.c);
            let x = (left - late - voice.start) * RATE;
            let sample = if x >= 0.0 && x < p.len() as f64 {
                started = true;
                cubic(p, x)
            } else {
                0.0
            };
            if !started {
                continue;
            }
            let sample = sample * gain / r;
            let filtered = ((1.0 + alpha * k) * sample + (1.0 - alpha * k) * last_in
                - (1.0 - k) * last_out)
                / (1.0 + k);
            (last_in, last_out) = (sample, filtered);
            *o += filtered;
        }
    }

    /// Echoes of the walls of a box-shaped room at one ear: impulse response.
    ///
    /// Terms: PH-17-007, PH-17-015
    fn echoes(&self, room: &Room, source: Vec3<f64>, side: f64) -> Vec<(f64, f64)> {
        let n = (room.tail * RATE) as usize;
        let mut h = vec![(0.0, 0.0); n];
        for (t, g) in self.arrivals(room, source, side) {
            let at = t.max(0.0) * RATE;
            let i = at as usize;
            if i + 1 < n {
                h[i].0 += g * (1.0 - at.fract());
                h[i + 1].0 += g * at.fract();
            }
        }
        h
    }

    /// Time (s) and gain of every echo, by mirror images.
    fn arrivals(&self, room: &Room, source: Vec3<f64>, side: f64) -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        let keep = (1.0 - room.absorption).sqrt();
        let reach = room.tail * self.c;
        let size: [f64; 3] = std::array::from_fn(|k| room.hi[k] - room.lo[k]);
        let (s, e) = (
            [source.x, source.y, source.z],
            [self.head.x, self.head.y, self.head.z],
        );
        let most: [i32; 3] = size.map(|l| (reach / l).ceil() as i32);
        // Mirror images along each side: distance from the ear and number of reflections.
        let images: [Vec<(f64, i32)>; 3] = std::array::from_fn(|k| {
            (-most[k]..=most[k])
                .map(|m| {
                    let inside = s[k] - room.lo[k];
                    let x = if m % 2 == 0 { inside } else { size[k] - inside };
                    (f64::from(m) * size[k] + x + room.lo[k] - e[k], m.abs())
                })
                .collect()
        });
        for &(x, a) in &images[0] {
            for &(y, b) in &images[1] {
                for &(z, c) in &images[2] {
                    let bounces = a + b + c;
                    let to = Vec3::new(x, y, z);
                    let r = to.norm();
                    if bounces == 0 || r >= reach {
                        continue;
                    }
                    let theta = (to.dot(self.right) * side / r).clamp(-1.0, 1.0).acos();
                    let (late, alpha) = shadow(theta, self.c);
                    // Mean of the head's gain over the low and the high tones.
                    let g = keep.powi(bounces) / r.max(0.1) * 0.5 * (1.0 + alpha);
                    out.push((r / self.c + late, g));
                }
            }
        }
        out
    }
}

/// Room around the ears.
struct Room {
    lo: [f64; 3],
    hi: [f64; 3],
    absorption: f64,
    tail: f64,
}

/// Value between samples (Catmull–Rom).
fn cubic(p: &[f32], x: f64) -> f64 {
    let i = x as isize;
    let f = x - i as f64;
    let at = |k: isize| {
        p.get((i + k).max(0) as usize)
            .copied()
            .map_or(0.0, f64::from)
    };
    let before = if i == 0 { 0.0 } else { at(-1) };
    let (a, b, c, d) = (before, at(0), at(1), at(2));
    b + 0.5 * f * (c - a + f * (2.0 * a - 5.0 * b + 4.0 * c - d + f * (3.0 * (b - c) + d - a)))
}

/// Filters `x` in the frequency domain: `gain(f)` for the frequency in Hz.
fn filtered(x: &[f64], gain: impl Fn(f64) -> f64) -> Vec<f64> {
    let n = (2 * x.len()).next_power_of_two();
    let mut a: Vec<(f64, f64)> = x.iter().map(|&v| (v, 0.0)).collect();
    a.resize(n, (0.0, 0.0));
    fourier(&mut a, false);
    for (k, v) in a.iter_mut().enumerate() {
        let g = gain(k.min(n - k) as f64 * RATE / n as f64);
        *v = (v.0 * g, v.1 * g);
    }
    fourier(&mut a, true);
    a[..x.len()].iter().map(|v| v.0 / n as f64).collect()
}

/// `x` convolved with `h`, cut to the length of `x`.
fn convolved(x: &[f64], h: &[(f64, f64)]) -> Vec<f64> {
    let n = (x.len() + h.len()).next_power_of_two();
    let mut a: Vec<(f64, f64)> = x.iter().map(|&v| (v, 0.0)).collect();
    let mut b = h.to_vec();
    a.resize(n, (0.0, 0.0));
    b.resize(n, (0.0, 0.0));
    fourier(&mut a, false);
    fourier(&mut b, false);
    for (p, q) in a.iter_mut().zip(&b) {
        *p = (p.0 * q.0 - p.1 * q.1, p.0 * q.1 + p.1 * q.0);
    }
    fourier(&mut a, true);
    a[..x.len()].iter().map(|v| v.0 / n as f64).collect()
}

/// Attenuation of the amplitude per metre by the air, held at the ends of the range of ISO 9613-1.
fn air_loss(ears: &EarsSection, f: f64) -> Result<f64, CliError> {
    let air = Atmosphere::new(
        Temperature::new(ears.temperature_c + 273.15),
        Pressure::new(101_325.0),
        Dimensionless::new(ears.humidity_percent / 100.0),
    );
    let inside = f.clamp(50.0, 10_000.0);
    let a = iso_9613_1_attenuation(Frequency::new(inside), &air).map_err(err)?;
    // Above and below, it goes with the square of the frequency.
    Ok(a.value() * (f / inside).powi(2))
}

/// Sound of the scene at the ears of the camera.
///
/// # Errors
/// Fails for settings outside their range and like [`echo_phenomena::Phenomenon::listen`].
///
/// Terms: PH-17-001, PH-16-046
pub fn hear(file: &SceneFile, params: &ParamSet, ears: &EarsSection) -> Result<Heard, CliError> {
    if !(ears.seconds > 0.0 && ears.seconds <= 600.0) {
        return Err(CliError("[ears] seconds must be between 0 and 600".into()));
    }
    if !(0.0..=1.0).contains(&ears.wall_absorption) || !(0.0..=1.0).contains(&ears.ground_echo) {
        return Err(CliError(
            "[ears] wall_absorption and ground_echo must be between 0 and 1".into(),
        ));
    }
    let (head, axes) = crate::setup::camera_axes(&file.camera);
    let listener = Listener {
        head,
        // The sensor's x axis points to the left of the picture.
        right: axes[0] * -1.0,
        ears,
        c: 331.3 * (1.0 + ears.temperature_c / 273.15).sqrt(),
    };
    let room = room(file, ears);
    let samples = (ears.seconds * RATE) as usize;
    let mut out = [vec![0.0f64; samples], vec![0.0f64; samples]];
    let mut sources = Vec::new();
    for s in &file.screens {
        let voices = crate::screen::voices(s, params)?;
        if voices.is_empty() {
            continue;
        }
        sources.push(format!("screen: {}", s.lab.as_deref().unwrap_or("")));
        for (side, ear) in [-1.0, 1.0].into_iter().zip(&mut out) {
            for v in &voices {
                let wave = one_voice(&listener, v, side, room.as_ref(), samples)?;
                ear.iter_mut().zip(wave).for_each(|(a, b)| *a += b);
            }
        }
    }
    for p in &file.phenomena {
        let entry = echo_phenomena::find(&p.kind)
            .ok_or_else(|| CliError(format!("unknown phenomenon: {}", p.kind)))?;
        let given: Vec<(String, f64)> = p.inputs.iter().map(|(k, &v)| (k.clone(), v)).collect();
        let voices = entry
            .listen(params, &given, p.time_s, ears.seconds)
            .map_err(CliError)?;
        if voices.is_empty() {
            continue;
        }
        sources.push(p.kind.clone());
        let at = Placement {
            position: Vec3::new(p.position[0], p.position[1], p.position[2]),
            rotation: crate::phenomena::rotation(p.rotation_deg),
            scale: p.scale,
        };
        let go = Vec3::new(p.velocity_m_s[0], p.velocity_m_s[1], p.velocity_m_s[2]);
        let voices: Vec<Voice> = voices
            .into_iter()
            .map(|mut v| {
                if v.path.len() == 1 && go != Vec3::zero() {
                    let q = v.path[0].1;
                    v.path = vec![(0.0, q), (ears.seconds, q)];
                }
                for (t, q) in &mut v.path {
                    *q = at.point(*q) + go * *t;
                }
                v
            })
            .collect();
        for (side, ear) in [-1.0, 1.0].into_iter().zip(&mut out) {
            let add = voices
                .par_iter()
                .map(|v| one_voice(&listener, v, side, room.as_ref(), samples))
                .try_reduce(
                    || vec![0.0; samples],
                    |mut a, b| {
                        a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                        Ok(a)
                    },
                )?;
            ear.iter_mut().zip(add).for_each(|(a, b)| *a += b);
        }
    }
    Ok(Heard {
        ears: out.map(|e| e.into_iter().map(|v| v as f32).collect()),
        sources,
    })
}

fn one_voice(
    l: &Listener<'_>,
    voice: &Voice,
    side: f64,
    room: Option<&Room>,
    samples: usize,
) -> Result<Vec<f64>, CliError> {
    let mut wave = vec![0.0; samples];
    l.direct(&mut wave, voice, side, 1.0, |p| p);
    let middle = voice.place(voice.start + 0.5 * voice.pressure.len() as f64 / RATE);
    if let Some(room) = room {
        // The walls still ring with what sounded before the first sample.
        let before = (room.tail * RATE) as usize;
        let first = (voice.start * RATE).round() as i64 + before as i64;
        let mut dry = vec![0.0; before + samples];
        for (k, p) in (first..).zip(&voice.pressure) {
            if let Some(d) = usize::try_from(k).ok().and_then(|k| dry.get_mut(k)) {
                *d = f64::from(*p);
            }
        }
        let wet = convolved(&dry, &l.echoes(room, middle, side));
        wave.iter_mut()
            .zip(&wet[before..])
            .for_each(|(a, b)| *a += b);
    } else if l.ears.ground_echo > 0.0 && l.head.y > 0.0 {
        l.direct(&mut wave, voice, side, l.ears.ground_echo, |p| {
            Vec3::new(p.x, -p.y, p.z)
        });
    }
    let r = (middle - l.head).norm();
    if r < 3.0 {
        return Ok(wave);
    }
    // The table spares a call for each of the many lines of the spectrum.
    let table: Vec<f64> = (0..=240)
        .map(|k| air_loss(l.ears, 100.0 * f64::from(k)))
        .collect::<Result<_, _>>()?;
    Ok(filtered(&wave, |f| {
        let x = (f / 100.0).min(239.999);
        let (i, t) = (x as usize, x.fract());
        (-r * (table[i] * (1.0 - t) + table[i + 1] * t)).exp()
    }))
}

/// Room of the scene: the entry `room` of the catalogue, or the one that the section gives.
fn room(file: &SceneFile, ears: &EarsSection) -> Option<Room> {
    let (lo, hi) = match (ears.room_min, ears.room_max) {
        (Some(lo), Some(hi)) => (lo, hi),
        _ => {
            let p = file.phenomena.iter().find(|p| p.kind == "room")?;
            // Walls of `places::room`.
            let at = |a: [f64; 3]| std::array::from_fn(|k| a[k] * p.scale + p.position[k]);
            (at([-2.3, -0.74, -1.5]), at([2.1, 1.81, 2.9]))
        }
    };
    Some(Room {
        lo,
        hi,
        absorption: ears.wall_absorption,
        tail: 0.6f64.min(ears.seconds),
    })
}

/// Writes the sound into `dir`. The loudest sample becomes 0.7 of the largest number; the record says how
/// loud it is in the scene.
///
/// Terms: PH-17-002
pub fn write_sound(dir: &Path, heard: &Heard) -> Result<(), CliError> {
    fs::create_dir_all(dir).map_err(err)?;
    let top = heard
        .ears
        .iter()
        .flatten()
        .fold(0.0f32, |a, b| a.max(b.abs()));
    let gain = if top > 0.0 { 0.7 / top } else { 0.0 };
    let n = heard.ears[0].len();
    let bytes = (4 * n) as u32;
    let mut out = Vec::with_capacity(44 + 4 * n);
    out.extend(b"RIFF");
    out.extend((36 + bytes).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend((RATE as u32).to_le_bytes());
    out.extend((4 * RATE as u32).to_le_bytes());
    out.extend(4u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(bytes.to_le_bytes());
    for i in 0..n {
        for ear in &heard.ears {
            out.extend(((ear[i] * gain * 32767.0) as i16).to_le_bytes());
        }
    }
    fs::write(dir.join(SOUND_FILE), out).map_err(err)?;
    let mean =
        |e: &[f32]| (e.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / n.max(1) as f64).sqrt();
    let level = |p: f64| 20.0 * (p.max(1e-12) / 20e-6).log10();
    let record = json!({
        "sources": heard.sources,
        "peak_pa": top,
        "level_db_spl": [level(mean(&heard.ears[0])), level(mean(&heard.ears[1]))],
        "pa_per_full_scale": if gain > 0.0 { 1.0 / gain } else { 0.0 },
        "note": "two ears of a head at the place of the camera; play it with headphones",
    });
    let text = serde_json::to_string_pretty(&record).map_err(err)?;
    fs::write(dir.join(SOUND_RECORD_FILE), text + "\n").map_err(err)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f64, seconds: f64) -> Vec<f32> {
        (0..(seconds * RATE) as usize)
            .map(|i| (2.0 * PI * hz * i as f64 / RATE).sin() as f32)
            .collect()
    }

    fn listener(ears: &EarsSection) -> Listener<'_> {
        Listener {
            head: Vec3::new(0.0, 1.0, 0.0),
            right: Vec3::new(1.0, 0.0, 0.0),
            ears,
            c: 343.2,
        }
    }

    fn crossings(w: &[f64]) -> usize {
        w.windows(2).filter(|p| p[0] <= 0.0 && p[1] > 0.0).count()
    }

    /// Twice as far is half as strong, and a source on the right reaches the right ear first and
    /// brighter.
    #[test]
    fn distance_and_side() {
        let ears = EarsSection {
            ground_echo: 0.0,
            ..EarsSection::default()
        };
        let l = listener(&ears);
        let wave = |place: Vec3<f64>, side: f64| {
            let voice = Voice {
                path: vec![(0.0, place)],
                start: 0.0,
                pressure: tone(4000.0, 0.1),
            };
            let mut w = vec![0.0; 6000];
            l.direct(&mut w, &voice, side, 1.0, |p| p);
            w
        };
        let top = |w: &[f64]| w[3000..4000].iter().fold(0.0f64, |a, b| a.max(b.abs()));
        let (near, far) = (
            top(&wave(Vec3::new(0.0, 1.0, -1.0), 1.0)),
            top(&wave(Vec3::new(0.0, 1.0, -2.0), 1.0)),
        );
        assert!((near / far - 2.0).abs() < 0.02, "{near} {far}");
        let (right, left) = (
            wave(Vec3::new(2.0, 1.0, 0.0), 1.0),
            wave(Vec3::new(2.0, 1.0, 0.0), -1.0),
        );
        assert!(top(&right) > 3.0 * top(&left));
        let first = |w: &[f64]| w.iter().position(|v| v.abs() > 1e-4).unwrap() as f64 / RATE;
        // Woodworth: (a/c)(1 + π/2) = 0.66 ms.
        let lag = first(&left) - first(&right);
        assert!((lag - 0.66e-3).abs() < 0.08e-3, "{lag}");
    }

    /// A source that comes nearer at 34.3 m/s sounds 1/(1 − 0.1) higher.
    #[test]
    fn a_coming_source_sounds_higher() {
        let ears = EarsSection::default();
        let l = listener(&ears);
        let (far, speed) = (Vec3::new(0.0, 1.0, -100.0), 34.32);
        let voice = Voice {
            path: vec![(0.0, far), (2.0, far + Vec3::new(0.0, 0.0, 2.0 * speed))],
            start: 0.0,
            pressure: tone(500.0, 2.0),
        };
        let mut w = vec![0.0; (1.5 * RATE) as usize];
        l.direct(&mut w, &voice, 1.0, 1.0, |p| p);
        let part = &w[(0.5 * RATE) as usize..(1.5 * RATE) as usize];
        let hz = crossings(part) as f64;
        assert!((hz - 500.0 / 0.9).abs() < 2.0, "{hz}");
    }

    /// Without absorption the images fill space evenly, one per volume of the room, so the energy that
    /// arrives per second is `4πc/V` at all times. With absorption it falls at first as Eyring says; later
    /// the waves between parallel walls last longer, as in real box-shaped rooms.
    #[test]
    fn a_room_rings_as_long_as_eyring_says() {
        let ears = EarsSection::default();
        let l = Listener {
            head: Vec3::new(1.3, 1.2, 1.9),
            ..listener(&ears)
        };
        let echoes = |absorption: f64| {
            let room = Room {
                lo: [0.0; 3],
                hi: [4.0, 3.0, 5.0],
                absorption,
                tail: 0.4,
            };
            l.arrivals(&room, Vec3::new(3.1, 1.4, 3.3), 1.0)
        };
        let energy = |h: &[(f64, f64)], a: f64, b: f64| {
            h.iter()
                .filter(|e| (a..b).contains(&e.0))
                .map(|e| e.1 * e.1)
                .sum::<f64>()
        };
        let hard = echoes(0.0);
        // Mean over all directions of the square of the head's gain, ((1 + α)/2)².
        let gain = (0..1000)
            .map(|i| {
                let theta = (1.0 - (f64::from(i) + 0.5) / 500.0).acos();
                (0.5 * (1.0 + shadow(theta, 343.2).1)).powi(2) / 1000.0
            })
            .sum::<f64>();
        let steady = 4.0 * PI * 343.2 / 60.0 * gain * 0.03;
        let early = energy(&hard, 0.02, 0.05);
        assert!((early / steady - 1.0).abs() < 0.2, "{early} {steady}");
        let soft = echoes(0.3);
        let fall = 10.0 * (energy(&soft, 0.01, 0.03) / energy(&soft, 0.07, 0.09)).log10();
        let t60 = 60.0 * 0.06 / fall;
        let surface = 2.0 * (12.0 + 20.0 + 15.0);
        let eyring = 24.0 * 10f64.ln() * 60.0 / (343.2 * surface * -(0.7f64).ln());
        assert!((t60 / eyring - 1.0).abs() < 0.25, "{t60} {eyring}");
    }

    /// Sound that left before the scene began comes back from the walls at its own time.
    #[test]
    fn a_room_hears_what_began_before() {
        let ears = EarsSection::default();
        let l = listener(&ears);
        let room = Room {
            lo: [-2.0, 0.0, -2.0],
            hi: [2.0, 3.0, 2.0],
            absorption: 0.3,
            tail: 0.4,
        };
        let click = |start: f64| Voice {
            path: vec![(0.0, Vec3::new(1.0, 1.5, 0.5))],
            start,
            pressure: tone(1000.0, 0.01),
        };
        let n = (0.3 * RATE) as usize;
        let late = one_voice(&l, &click(0.0), 1.0, Some(&room), 2 * n).unwrap();
        let early = one_voice(&l, &click(-0.1), 1.0, Some(&room), n).unwrap();
        let shift = (0.1 * RATE) as usize;
        let top = late.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        let rest = late[shift..].iter().fold(0.0f64, |a, b| a.max(b.abs()));
        assert!(rest > 0.01 * top, "nothing left to compare");
        for (a, b) in early.iter().zip(&late[shift..]) {
            assert!((a - b).abs() < 1e-3 * top, "{a} {b}");
        }
    }

    /// The delay of a jet at M 0.95 that comes nearer 30 m up and 50 m ahead: the root of
    /// `(1 − M²) τ² − 2 M x τ/c − (x² + h²)/c² = 0`.
    #[test]
    fn the_delay_is_right_close_to_the_speed_of_sound() {
        let ears = EarsSection::default();
        let l = listener(&ears);
        let (m, x, h, c) = (0.95f64, 50.0f64, 30.0f64, 343.2f64);
        let at = |t: f64| Vec3::new(0.0, 1.0 + h, -x + m * c * t);
        let voice = Voice {
            path: vec![(-20.0, at(-20.0)), (20.0, at(20.0))],
            start: -20.0,
            pressure: Vec::new(),
        };
        let mut last = None;
        for i in 0..200 {
            let t = f64::from(i) / RATE;
            last = Some(l.left(t, last, |s| voice.place(s)));
        }
        let first = l.left(0.0, None, |s| voice.place(s));
        let (a, b, d) = (1.0 - m * m, m * x / c, (x * x + h * h) / (c * c));
        let tau = (b + (b * b + a * d).sqrt()) / a;
        assert!((-first - tau).abs() < 1e-6, "{} {tau}", -first);
        let again = l.left(199.0 / RATE, None, |s| voice.place(s));
        assert!((last.unwrap() - again).abs() < 1e-7);
    }

    #[test]
    fn far_sound_loses_its_high_tones() {
        let ears = EarsSection::default();
        let (low, high) = (
            air_loss(&ears, 125.0).unwrap(),
            air_loss(&ears, 8000.0).unwrap(),
        );
        // ISO 9613-1 at 20 °C and 50 %: about 0.4 and 100 dB/km.
        let db = |a: f64| a * 8.686 * 1000.0;
        assert!(
            (0.2..0.8).contains(&db(low)) && (80.0..130.0).contains(&db(high)),
            "{} {}",
            db(low),
            db(high)
        );
    }
}
