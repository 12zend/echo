//! Thunder, sparks, fire, wind and jets: air that is heated, torn or thrown.
//!
//! Terms: PH-09-027, PH-17-002, PH-17-026, PH-17-041

use std::f64::consts::PI;

use echo_acoustics::structure_sound::jet_noise_power;
use echo_core::rng::Rng;
use echo_core::units::{Length, Pressure};
use echo_em::discharges::breakdown::paschen_voltage;
use echo_light::integrator::PrimitiveShape;

use super::kit::{Track, hump, loudness, mean_square, text};
use super::{AIR, RATE, Voice};
use crate::Cx;
use crate::shapes::{V, v};

/// Pressure of the air, Pa.
const STILL: f64 = 101_325.0;

/// Channel of the lightning of the picture, from its mesh: middles of the rings of six corners.
fn channel(cx: &Cx) -> Result<Vec<V>, String> {
    let entry = crate::find("lightning").ok_or("no lightning")?;
    let parts = (entry.build)(cx)?;
    let Some(PrimitiveShape::Mesh(mesh)) = parts.primitives.first().map(|p| &p.shape) else {
        return Err("the channel is not a mesh".into());
    };
    Ok(mesh
        .mesh()
        .vertices
        .chunks_exact(6)
        .map(|ring| ring.iter().fold(v(0.0, 0.0, 0.0), |a, b| a + *b) * (1.0 / 6.0))
        .collect())
}

/// Heat that the stroke leaves in a metre of the channel, J/m, and the part that becomes sound (Few 1969,
/// Holmes et al. 1971; orders of magnitude, unverified).
const STROKE: (f64, f64) = (2.0e5, 2.0e-3);

/// Every piece of the channel makes an N-wave, as [`synthesize_thunder`] has it: `p = A ds n(t) / R` with
/// `A = √(E ρ / π τ²)`. How long it rolls and how it claps comes from the way of the channel.
///
/// [`synthesize_thunder`]: echo_atmos::thunderstorm::thunder::synthesize_thunder
pub(super) fn lightning(cx: &Cx, _: f64) -> Result<Vec<Voice>, String> {
    let points = channel(cx)?;
    let rng = Rng::new(cx.count("seed") as u64, 0x7D);
    // Tone with the most power, `0.63 c √(p₀/E)` (Few 1969, unverified); that of an N-wave is 0.66/τ.
    let last = 0.66 / (0.63 * AIR.1 * (STILL / STROKE.0).sqrt());
    let a = (STROKE.0 * STROKE.1 * AIR.0 / (PI * last * last)).sqrt();
    let mut voices = Vec::new();
    for (i, w) in points.windows(2).enumerate() {
        let d = w[1] - w[0];
        let long = d.norm();
        // The mesh is made of pieces laid end to end: a step back to a joint is no channel.
        if !(0.01..60.0).contains(&long) {
            continue;
        }
        // The channel is crooked on a smaller scale than the picture shows: parts of about 1.5 m, spread
        // over the time that sound needs along the piece.
        let parts = (long / 1.5).ceil().max(1.0) as u32;
        let spread = 0.5 * long / AIR.1;
        let mut track = Track {
            from: 0.0,
            p: vec![0.0; ((1.5 * last + 2.0 * spread) * RATE) as usize + 4],
        };
        for k in 0..parts {
            let u = rng.uniform_f64(i as u32, k, 0);
            // Not every metre is heated alike: the length goes with √E and the height does not change.
            let last = last * (0.55 + 0.9 * rng.uniform_f64(i as u32, k, 1));
            track.n_wave(2.0 * spread * u, a * long / f64::from(parts), last);
        }
        let mut voice = track.voice((w[0] + w[1]) * 0.5);
        voice.start = (-spread).max(0.0) - cx.time;
        voices.push(voice);
    }
    Ok(voices)
}

/// Shock of a sudden heat of `joule` in a small place: height times distance (Pa m) and length (s) of the
/// N-wave some metres away, `0.2 p₀ R` and `R / c` with `R = (E/p₀)^(1/3)`. The factors are read off the
/// tables for explosions in air at 35 m from 1 kg of TNT (cited from memory, unverified).
///
/// Terms: PH-17-002
pub(super) fn shock(joule: f64) -> (f64, f64) {
    let r = (joule / STILL).cbrt();
    (0.2 * STILL * r, r / AIR.1)
}

/// N-wave of a thin body of the width `d` and the length `l` at the distance `r` from its way: height (Pa) and length
/// (s), `0.53 p₀ (M²−1)^(1/8) d / r^(3/4) l^(1/4)` and `1.82 M d r^(1/4) / c (M²−1)^(3/8) l^(1/4)` (Whitham
/// 1952, as DuMond et al. 1946 measured it for bullets).
///
/// Terms: PH-17-026
pub(super) fn supersonic(mach: f64, d: f64, l: f64, r: f64) -> (f64, f64) {
    let b = mach * mach - 1.0;
    (
        0.53 * STILL * b.powf(0.125) * d / (r.powf(0.75) * l.powf(0.25)),
        1.82 * mach * d * r.powf(0.25) / (AIR.1 * b.powf(0.375) * l.powf(0.25)),
    )
}

/// The crack of the bullet when it passes: only the wave of the bow and the tail, not the bang of the gun.
pub(super) fn schlieren_bullet(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let c = (1.4 * 287.05 * (273.15 + cx.get("temperature"))).sqrt();
    let mach = cx.get("speed") / c;
    if mach < 1.15 {
        return Err("弾が音より十分に速くないと、衝撃波の計算ができない".into());
    }
    let mut track = Track::new(cx, seconds);
    let (peak, last) = supersonic(mach, 7.8e-3, 28.5e-3, 1.0);
    // It is in the middle of the picture after 30 µs.
    track.n_wave(30e-6, peak, last);
    Ok(vec![track.voice(v(0.0, 0.0, 0.0))])
}

/// Every discharge of the jars is a spark: its heat makes a shock.
pub(super) fn spark_gap(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let k = |id: &str| cx.si(&format!("em.discharges.{id}"));
    let needed = paschen_voltage(
        Pressure::new(k("air_pressure")?),
        Length::new(1e-3 * cx.get("gap")),
        k("air_a")?,
        k("air_b")?,
        k("secondary_coefficient")?,
    )
    .map_err(text)?
    .value();
    let mut track = Track::new(cx, seconds);
    if 1e3 * cx.get("voltage") >= needed {
        // About half of the energy stays in the channel (order of magnitude, unverified).
        let joule = 0.5 * 0.5 * 1e-12 * cx.get("capacitance") * needed * needed;
        let (peak, last) = shock(joule);
        let rng = Rng::new(cx.count("seed") as u64, 0x5BA7);
        // The picture shows the sparks of one second.
        let every = 1.0 / cx.count("shots").max(1) as f64;
        let from = (track.from / every).floor() as i64;
        let until = (track.until() / every).ceil() as i64;
        for n in from.max(0)..until {
            let u = rng.uniform_f64(n as u32, 0, 0);
            track.n_wave((n as f64 + 0.05 + 0.25 * u) * every, peak, last);
        }
    }
    Ok(vec![track.voice(v(0.0, 0.17, 0.0))])
}

/// A bang for every discharge of the capacitor: together a harsh tone. The streamers are as long as the
/// voltage of the top allows; pieces of them bang one after the other as their distance to the ear differs.
pub(super) fn tesla_coil(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let volts = 1e3 * cx.get("voltage");
    let c1: f64 = 10e-9;
    let joule = 0.5 * c1 * volts * volts;
    // Highest voltage of the top without loss: all the energy in its 15 pF.
    let top = volts * (c1 / 15e-12).sqrt();
    let long = 0.85 * top / 5e5;
    let rate = cx.get("rate");
    let mut track = Track::new(cx, seconds);
    let pieces = 12u32;
    // A fifth of the energy heats the streamers (order of magnitude, unverified), more at the foot.
    let (sharp, short) = shock(0.2 * joule / f64::from(pieces));
    // The coils swing on for about 0.12 ms and heat the air all that time: the push is the same, but longer
    // and lower.
    let last = short.max(1.2e-4);
    let peak = sharp * short / last;
    let from = ((track.from - 0.01) * rate).floor().max(0.0) as i64;
    let until = (track.until() * rate).ceil() as i64;
    for n in from..until {
        let rng = Rng::new((cx.count("seed") as u64) << 32 | n as u64, 0x7E51B);
        let share = 0.6 + 0.4 * rng.uniform_f64(0, 1, 0);
        let slant = 2.0 * rng.uniform_f64(0, 1, 1) - 1.0;
        // Bangs come when the gap breaks down again: nearly even.
        let at = (n as f64 + 0.04 * rng.uniform_f64(0, 1, 2)) / rate;
        for k in 0..pieces {
            let q = (f64::from(k) + rng.uniform_f64(k, 2, 0)) / f64::from(pieces);
            let way = share * long * q * slant + 0.03 * rng.uniform_f64(k, 2, 1);
            track.n_wave(at + (way + long) / AIR.1, peak * (1.3 - 0.6 * q), last);
        }
    }
    Ok(vec![track.voice(v(0.0, 0.47, 0.0))])
}

/// The arc heats the air twice in every period of the mains (50 Hz here): `p = (γ−1)/(4πc²r) dP/dt`. The voltage
/// of an arc is nearly even, so its power goes with `|sin|` and has all overtones of 100 Hz; the hot core
/// needs about 0.2 ms to follow (order of magnitude, unverified). At the top it breaks and strikes again.
pub(super) fn climbing_arc(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let power = cx.get("power");
    let k = 0.4 / (4.0 * PI * AIR.1 * AIR.1);
    let period = 0.30 / cx.get("climb");
    let rng = Rng::new(cx.count("seed") as u64, 0xA4C);
    let mut track = Track::new(cx, seconds);
    let w = 2.0 * PI * 100.0;
    let slow = 2e-4;
    // |sin|, cut into its waves: 2/π − 4/π Σ cos(n w t)/(4n² − 1), over its mean.
    for n in 1..=80u32 {
        let x = f64::from(n);
        let share = 2.0 / (4.0 * x * x - 1.0);
        let amp = k * power * share * x * w / (1.0 + (x * w * slow).powi(2)).sqrt();
        track.ring(0.0, 100.0 * x, 0.0, amp, -(x * w * slow).atan());
    }
    // The arc sways and is never the same twice.
    let from = track.from;
    for (i, p) in track.p.iter_mut().enumerate() {
        let t = from + i as f64 / RATE;
        let q = (t / period).fract();
        let sway = crate::shapes::noise(cx.count("seed") as u64, v(9.0 * t, 70.0 * t, 0.0), 4);
        *p *= (0.75 + 0.5 * q) * (1.0 + 0.6 * sway);
    }
    // Rush of the hot gas, a tenth of the hum.
    let hiss = hump((0.1 * k * power * w).powi(2), 1500.0, 1.0, 1.5);
    track.rush(&rng, |_, f| hiss(f));
    let (first, end) = (
        (track.from / period).floor() as i64,
        (track.until() / period).ceil() as i64,
    );
    let mut path = Vec::new();
    for n in first..=end {
        let at = n as f64 * period;
        // A new spark across the foot: 10 kV on some 100 pF of wires (representative, unverified).
        if n > 0 {
            let (peak, last) = shock(0.005);
            track.n_wave(at, peak, last);
        }
        path.push((at, v(0.0, 0.06, 0.0)));
        path.push((at + 0.999 * period, v(0.0, 0.36, 0.0)));
    }
    Ok(vec![track.along(path)])
}

/// The fire flutters and roars softly, and the wood barks: steam shut in its cells bursts out.
pub(super) fn campfire(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let r = cx.get("radius");
    let area = PI * r * r;
    let watts = 0.9e6 * cx.get("supply") * area;
    let rng = Rng::new(cx.count("seed") as u64, 0xCAF);
    let mut track = Track::new(cx, seconds);
    // One part in 10⁸ of the heat becomes sound (open flames, order of magnitude, unverified). The whirls
    // are as wide as the fire and rise with `1.9 Q^(1/5)` m/s, Q in kW (McCaffrey 1979).
    let rise = 1.9 * (watts * 1e-3).powf(0.2);
    let roar = hump(mean_square(1e-8 * watts), 1.0 * rise / (2.0 * r), 1.0, 2.2);
    // Whirls leave it `1.5/√D` times a second.
    let beat = 1.5 / (2.0 * r).sqrt();
    track.rush(&rng, |t, f| {
        roar(f)
            * (1.0 + 0.6 * (2.0 * PI * beat * t).sin() + 0.3 * (2.0 * PI * 0.37 * beat * t).sin())
    });
    // Pops: about 100 a second for each square metre of burning wood, of 0.3 to 60 mm³ of gas (orders of
    // magnitude, unverified).
    super::impacts::pops(
        &mut track,
        &rng.with_stream(0xCB0),
        100.0 * area,
        (3e-10, 6e-8, 0.7),
    );
    Ok(vec![track.voice(v(0.0, 0.4 * r, 0.0))])
}

/// The flame burns more or less as the stream brings it more or less gas: every bit that burns swells to 7.5 times
/// its volume, `p = ρ (E−1) q̇ / 4πr`. The jet of gas at the foot of the pipe shakes the stream.
pub(super) fn gas_burner(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let u = cx.get("speed");
    let bore = 0.011;
    let flow = 0.25 * PI * bore * bore * u;
    let ratio = cx.get("ratio");
    // Gases of a flame of natural gas are 7.5 times as wide as before; less off the best mixture.
    let swell = 7.5 - 9.0 * (ratio - 1.05).powi(2);
    // The stream wavers by 5 % (order of magnitude, unverified), evenly up to u/d and with f^(−5/3) beyond.
    let turn = u / bore;
    let waver = hump((0.05 * flow).powi(2), 0.5 * turn, 1.0, 5.0 / 3.0);
    let rng = Rng::new(1, 0xB5E);
    let mut track = Track::new(cx, seconds);
    let k = AIR.0 * (swell - 1.0) / (4.0 * PI);
    // The front, half a millimetre thick, burns through at 0.4 m/s: faster changes are smoothed.
    let quick = 0.4 / 5e-4 / (2.0 * PI);
    track.rush(&rng, |_, f| {
        let w = 2.0 * PI * f;
        waver(f) * (k * w).powi(2) / (1.0 + (f / (4.0 * quick)).powi(4))
    });
    // Hiss of the gas that shoots out of the injector with 2 kPa: 75 m/s.
    let gas = flow * 0.095 * ratio;
    let d = (4.0 * gas / (PI * 75.0)).sqrt();
    let hiss = hump(
        mean_square(jet_noise_power(75.0, d, 0.67, AIR.1)),
        0.2 * 75.0 / d,
        2.0,
        2.0,
    );
    track.rush(&rng.with_stream(0xB5F), |_, f| hiss(f));
    Ok(vec![track.voice(v(0.0, 0.13, 0.0))])
}

/// Sound of a free jet: speed, width, density. Lighthill's law, but not above half a percent of the power of the
/// jet, where fast jets stay (order of magnitude, unverified). Most power near 0.2 u/d.
///
/// Terms: PH-17-041
pub(super) struct Jet {
    pub(super) watts: f64,
    pub(super) peak: f64,
}

impl Jet {
    pub(super) fn new(u: f64, d: f64, rho: f64) -> Self {
        let power = 0.5 * rho * u.powi(3) * 0.25 * PI * d * d;
        Self {
            watts: jet_noise_power(u, d, rho, AIR.1).min(5e-3 * power),
            peak: 0.2 * u / d,
        }
    }

    fn sound(&self) -> impl Fn(f64) -> f64 + use<> {
        hump(mean_square(self.watts), self.peak, 2.0, 1.8)
    }
}

/// Exhaust of an engine: mixing noise from three places along the jet, high tones near the nozzle and low ones far out,
/// and the screech of the shocks, whose waves run back to the nozzle: `f = u_c / L (1 + M_c)` (Powell 1953).
pub(super) fn shock_diamonds(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let (jet, tone) = exhaust(cx);
    let d = 1e-2 * cx.get("nozzle");
    let rng = Rng::new(1, 0x5D1A);
    // Shares of the power and tones over that of the whole.
    [(1.5, 0.25, 3.0), (6.0, 0.5, 1.0), (14.0, 0.25, 0.4)]
        .into_iter()
        .enumerate()
        .map(|(i, (x, share, high))| {
            let mut track = Track::new(cx, seconds);
            let part = hump(mean_square(share * jet.watts), high * jet.peak, 2.0, 1.8);
            track.rush(&rng.with_stream(0x5D20 + i as u32), |_, f| part(f));
            if i == 0
                && let Some(f) = tone
            {
                // Hot jets screech weakly: a fiftieth of the power (order of magnitude, unverified).
                let p = loudness(0.02 * jet.watts);
                track.ring(0.0, f, 0.0, p, 0.0);
                track.ring(0.0, 2.0 * f, 0.0, 0.3 * p, 1.0);
            }
            Ok(track.voice(v(x * d, 1.25, 0.0)))
        })
        .collect()
}

/// Jet of the shock diamonds and the tone of its screech (Hz).
fn exhaust(cx: &Cx) -> (Jet, Option<f64>) {
    let gamma: f64 = 1.28;
    let (mach, press) = (cx.get("mach"), cx.get("pressure"));
    let d = 1e-2 * cx.get("nozzle");
    let hot = cx.get("temperature");
    // Expanded to the pressure of the air.
    let e = (gamma - 1.0) / gamma;
    let full = press * (1.0 + 0.5 * (gamma - 1.0) * mach * mach).powf(1.0 / e);
    let free = (2.0 / (gamma - 1.0) * (full.powf(e) - 1.0)).sqrt();
    let cold = hot / (1.0 + 0.5 * (gamma - 1.0) * free * free);
    let u = free * (gamma * 287.05 * cold).sqrt();
    let jet = Jet::new(u, d, STILL / (287.05 * cold));
    // Shocks stand 1.306 β d apart (Prandtl 1904, Pack 1950); whirls run with 0.7 u.
    let off = (press - 1.0).abs() > 0.05 && free > 1.05;
    let c = (1.4 * 287.05 * (273.15 + cx.get("air"))).sqrt();
    let tone = off.then(|| {
        let l = 1.306 * (free * free - 1.0).sqrt() * d;
        0.7 * u / (l * (1.0 + 0.7 * u / c))
    });
    (jet, tone)
}

/// The aeroplane comes nearly as fast as its sound, which so arrives all at once.
pub(super) fn vapour_cone(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let c = (1.4 * 287.05 * (273.15 + cx.get("temperature"))).sqrt();
    let speed = cx.get("mach") * c;
    // Two engines with the afterburner off: 600 m/s against the air behind them, 0.55 m, 0.6 kg/m³
    // (representative, unverified).
    let jet = Jet::new(600.0, 0.55 * 2f64.sqrt(), 0.6);
    let (sound, rng) = (jet.sound(), Rng::new(cx.count("seed") as u64, 0xF16));
    let mut track = Track::new(cx, seconds);
    track.rush(&rng, |_, f| sound(f));
    let place = |t: f64| v(-speed * (t - 0.03) + 8.0, cx.get("altitude"), 0.0);
    let (a, b) = (cx.time - 2.0, cx.time + seconds);
    Ok(vec![track.along(vec![(a, place(a)), (b, place(b))])])
}

/// An airliner at its height: two streams of 300 m/s against the air, 1.8 m wide together, in air of a third of the density
/// at the ground (representative, unverified).
pub(super) fn contrail(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let jet = Jet::new(300.0, 1.8 * 2f64.sqrt(), 0.35);
    let sound = jet.sound();
    let mut track = Track::new(cx, seconds);
    let rng = Rng::new(cx.count("seed") as u64, 0xC047);
    // Air of the way blurs it: loudness wanders over seconds.
    track.rush(&rng, |t, f| {
        sound(f) * (1.0 + 0.5 * (2.0 * PI * 0.31 * t).sin() * (2.0 * PI * 0.083 * t).cos())
    });
    let (speed, ahead) = (cx.get("speed"), 1e3 * cx.get("ahead"));
    let place = |t: f64| {
        v(
            speed * t + ahead,
            1e3 * cx.get("altitude"),
            -1e3 * cx.get("distance"),
        )
    };
    // The sound that arrives now is a minute old.
    let (a, b) = (cx.time - 300.0, cx.time + seconds);
    let mut voice = track.along(vec![(a, place(a)), (b, place(b))]);
    // It was made while the aeroplane was elsewhere: the same rush, begun earlier, for a listener near the
    // entry.
    let mut far = 0.0;
    for _ in 0..40 {
        far = place(cx.time - far).norm() / AIR.1;
    }
    voice.start = -(far + 0.5).min(290.0);
    let want = ((seconds + 3.0) * RATE) as usize;
    let first = voice.pressure.clone();
    while voice.pressure.len() < want {
        // Longer than asked for, as the tone is lower when it flies away: noise again, turned round.
        voice.pressure.extend(first.iter().rev());
    }
    Ok(vec![voice])
}

/// Wind over rough ground: every obstacle is pushed to and fro, and the pushes sound with the sixth power of the wind,
/// `W = K ρ u³ (u/c)³ S` with `K` of 10⁻⁵ (order of magnitude, unverified). Eight places go round with the wind.
fn whirl(
    cx: &Cx,
    seconds: f64,
    (speed, core, tall): (f64, f64, f64),
    size: f64,
    stream: u32,
) -> Result<Vec<Voice>, String> {
    let area = PI * (1.5 * core).powi(2);
    let watts = 1e-5 * AIR.0 * speed.powi(3) * (speed / AIR.1).powi(3) * area;
    let n = 8u32;
    let rng = Rng::new(cx.count("seed") as u64, stream);
    (0..n)
        .map(|k| {
            let mut track = Track::new(cx, seconds);
            let u = |j| rng.uniform_f64(k, 0, j);
            // Whirls behind things of the width `size`: 0.2 u/d, with a wide spread of widths.
            let tone = 0.2 * speed / size * (0.5 + 1.2 * u(0));
            let rush = hump(mean_square(watts / f64::from(n)), tone, 0.8, 1.7);
            let (a, b) = (2.0 * PI * u(1), 0.35 + 0.5 * u(2));
            track.rush(&rng.with_stream(stream + 1 + k), |t, f| {
                rush(f) * (1.0 + 0.7 * (2.0 * PI * b * t + a).sin())
            });
            let turn = speed / core;
            let steps = ((seconds * turn / 0.3).ceil() as u32).clamp(1, 400);
            let path = (0..=steps)
                .map(|i| {
                    let t = cx.time + seconds * f64::from(i) / f64::from(steps);
                    let (s, c) = (turn * t + 2.0 * PI * f64::from(k) / f64::from(n)).sin_cos();
                    (t, v(core * c, tall * u(3), core * s))
                })
                .collect();
            Ok(track.along(path))
        })
        .collect()
}

pub(super) fn tornado(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    // Trees, houses and wreckage of about a metre.
    whirl(
        cx,
        seconds,
        (cx.get("speed"), cx.get("core"), 40.0),
        0.6,
        0x7040,
    )
}

pub(super) fn dust_devil(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    // Stones and stalks of centimetres.
    whirl(
        cx,
        seconds,
        (cx.get("speed"), cx.get("core"), 1.0),
        0.01,
        0xD0D0,
    )
}

/// Wind behind a front that comes near: the same law as for [`whirl`] on a strip of land `wide` across and `deep`
/// behind the front, whose place is `front(t)` on the z axis. The sound that arrives now was made some
/// seconds ago, so every place begins that much earlier.
fn gale(
    cx: &Cx,
    seconds: f64,
    speed: f64,
    front: impl Fn(f64) -> f64,
    (wide, deep, size): (f64, f64, f64),
    stream: u32,
) -> Vec<Voice> {
    let (columns, rows) = (9u32, 3u32);
    let watts = 1e-5 * AIR.0 * speed.powi(3) * (speed / AIR.1).powi(3) * wide * deep;
    let share = watts / f64::from(columns * rows);
    let rng = Rng::new(cx.count("seed") as u64, stream);
    (0..columns * rows)
        .map(|k| {
            let u = |j| rng.uniform_f64(k, 0, j);
            let (i, j) = (k % columns, k / columns);
            let x = wide * ((f64::from(i) + 0.5) / f64::from(columns) - 0.5);
            let back = deep * (f64::from(j) + 0.5) / f64::from(rows);
            let place = |t: f64| v(x, 1.0, front(t) - back);
            let lead = place(cx.time).norm() / (AIR.1 - speed) + 0.5;
            let from = ((cx.time - lead) * RATE).floor() / RATE;
            let mut track = Track {
                from,
                p: vec![0.0; ((cx.time + seconds - from) * RATE).ceil() as usize],
            };
            let tone = 0.2 * speed / size * (0.5 + 1.2 * u(0));
            let rush = hump(mean_square(share), tone, 0.8, 1.7);
            let (a, b) = (2.0 * PI * u(1), 0.1 + 0.3 * u(2));
            track.rush(&rng.with_stream(stream + 1 + k), |t, f| {
                rush(f) * (1.0 + 0.7 * (2.0 * PI * b * t + a).sin())
            });
            let end = cx.time + seconds;
            Voice {
                path: vec![(from - cx.time, place(from)), (seconds, place(end))],
                start: from - cx.time,
                pressure: track.p.into_iter().map(|p| p as f32).collect(),
            }
        })
        .collect()
}

/// The wall of dust comes on with the wind.
pub(super) fn sandstorm(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let wind = cx.get("wind");
    let far = cx.get("distance");
    // Stones and bushes of a decimetre.
    let front = |t: f64| -far + wind * (t - 30.0);
    Ok(gale(
        cx,
        seconds,
        wind,
        front,
        (3.0 * far, far, 0.1),
        0x5A9D,
    ))
}

/// Cold air that runs out under the storm, as fast as in the picture.
pub(super) fn gust_front(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    use echo_atmos::storms as model;
    use echo_core::units::{Acceleration, Dimensionless, Temperature};
    let warm = cx.si("atmos.storms.theta_bar")? + 20.0;
    let pull = model::reduced_gravity(
        Acceleration::new(cx.si("env.planet.surface_gravity")?),
        Temperature::new(warm),
        Temperature::new(warm - cx.get("cooling")),
        Temperature::new(warm),
    )
    .map_err(text)?;
    let speed = model::gust_front_speed(
        Dimensionless::new(cx.si("atmos.storms.gust_froude")?),
        pull,
        Length::new(cx.get("depth")),
    )
    .map_err(text)?
    .value();
    let far = 1e3 * cx.get("distance");
    let front = |t: f64| -far + speed * (t - 60.0);
    // Crops and hedges: things of 5 cm.
    Ok(gale(
        cx,
        seconds,
        speed,
        front,
        (3.0 * far, far, 0.05),
        0x6057,
    ))
}

/// Fuel (kg) that burns to a ball of the radius `r`, and the time (s) that it takes: `D = 5.8 M^(1/3)` (cited from
/// memory, unverified) and `t = 0.45 M^(1/3)` (CCPS 2010).
fn burnt(r: f64) -> (f64, f64) {
    let root = 2.0 * r / 5.8;
    (root.powi(3), 0.45 * root)
}

/// The picture starts when the ball has burnt. The deep thump was made before: the gas swells from the air that it was
/// to the ball. Who stands some way off hears it after the start.
pub(super) fn fireball(cx: &Cx, _: f64) -> Result<Vec<Voice>, String> {
    let r = cx.get("radius");
    let grown = 4.0 / 3.0 * PI * r.powi(3) * (1.0 - 293.15 / cx.get("temperature"));
    let (_, last) = burnt(r);
    let mut track = Track {
        from: -last,
        p: vec![0.0; (last * RATE).ceil() as usize + 2],
    };
    track.puff(-last, grown, last);
    let mut voice = track.voice(v(0.0, 1.2 * r, 0.0));
    voice.path = vec![(0.0, voice.path[0].1)];
    voice.start = -last - cx.time;
    Ok(vec![voice])
}

/// State of the bottle: time, height, water left (m³), pressure inside (Pa), speed of what comes out (m/s), and
/// the flow of its mass once only air is left (kg/s).
#[derive(Clone, Copy)]
struct Shot {
    t: f64,
    y: f64,
    water: f64,
    out: f64,
    gas: f64,
}

/// The flight of the picture without the drag of the air: Bernoulli for the water, then air that leaves the
/// bottle at the speed of sound while the pressure is high.
fn rocket(cx: &Cx, until: f64) -> Result<Vec<Shot>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (volume, bore, dry): (f64, f64, f64) = (2.0e-3, 0.01085, 0.12);
    let nozzle = PI * bore * bore;
    let mut water = 1e-3 * cx.get("water");
    let p0 = STILL + 1e5 * cx.get("pressure");
    let rho0 = p0 / (287.05 * 293.15);
    let mut air = rho0 * (volume - water);
    let (mut y, mut u, mut t) = (0.0, 0.0, 0.0);
    let dt = 2e-5;
    let mut list = Vec::new();
    while t < until {
        let p = p0 * (air / (volume - water) / rho0).powf(1.4);
        let m = dry + 998.0 * water + air;
        let (out, mass, push) = if water > 0.0 {
            let out = (2.0 * (p - STILL).max(0.0) / 998.0).sqrt();
            let mass = 998.0 * nozzle * out;
            (out, mass, mass * out)
        } else {
            let rho = air / volume;
            let c = (1.4 * p / rho).sqrt();
            if p > STILL * 1.893 {
                // Choked: 0.579 ρ c A.
                let mass = 0.5787 * rho * c * nozzle;
                (0.9129 * c, mass, 1.268 * p * nozzle - STILL * nozzle)
            } else {
                let mach = (5.0 * ((p / STILL).max(1.0).powf(2.0 / 7.0) - 1.0)).sqrt();
                let c1 = c / (1.0 + 0.2 * mach * mach).sqrt();
                let mass = 1.4 * STILL / (c1 * c1) * mach * c1 * nozzle;
                (mach * c1, mass, mass * mach * c1)
            }
        };
        if list.len() as f64 * 1e-4 <= t {
            list.push(Shot {
                t,
                y,
                water,
                out,
                gas: if water > 0.0 { 0.0 } else { mass },
            });
        }
        if water > 0.0 {
            water = (water - mass / 998.0 * dt).max(0.0);
        } else {
            air = (air - mass * dt).max(1e-9);
        }
        u += (push / m - g) * dt;
        y = (y + u * dt).max(0.0);
        t += dt;
    }
    Ok(list)
}

/// Water hisses out in a tenth of a second; then the rest of the air bursts out.
pub(super) fn water_rocket(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let shots = rocket(cx, (cx.time + seconds).max(0.1))?;
    let at = |t: f64| -> Shot {
        let i = shots.partition_point(|s| s.t <= t).clamp(1, shots.len());
        shots[i - 1]
    };
    let mut track = Track::new(cx, seconds);
    let rng = Rng::new(1, 0x40C7);
    let bore = 2.0 * 0.01085;
    // The jet of water tears into drops and shakes the air: one part in 10⁶ of its power (order of
    // magnitude, unverified).
    let spray = hump(1.0, 2500.0, 1.0, 1.5);
    let mut noise = Track::new(cx, seconds);
    noise.rush(&rng, |_, f| spray(f));
    let mut wind = Track::new(cx, seconds);
    let blast = hump(1.0, 0.2 * 300.0 / bore, 2.0, 1.8);
    wind.rush(&rng.with_stream(0x40C8), |_, f| blast(f));
    let from = track.from;
    for (i, p) in track.p.iter_mut().enumerate() {
        let t = from + i as f64 / RATE;
        if t < 0.0 {
            continue;
        }
        let s = at(t);
        if s.water > 0.0 {
            let power = 0.5 * 998.0 * 0.25 * PI * bore * bore * s.out.powi(3);
            *p += mean_square(1e-6 * power).sqrt() * noise.p[i];
        } else if s.gas > 0.0 {
            let rho = s.gas / (0.25 * PI * bore * bore * s.out.max(1.0));
            *p += mean_square(Jet::new(s.out, bore, rho).watts).sqrt() * wind.p[i];
        }
    }
    // The air that breaks out pushes the air around it: `p = ṁ̇ / 4πr`, within half a millisecond.
    if let Some(first) = shots.iter().find(|s| s.gas > 0.0) {
        track.puff(first.t, 0.5 * first.gas / AIR.0 * 5e-4, 5e-4);
    }
    let path = shots
        .iter()
        .step_by(50)
        .map(|s| (s.t, v(0.0, 0.32 + s.y, 0.0)))
        .collect();
    Ok(vec![track.along(path)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sounds::check::*;

    fn cx_of(id: &str) -> Cx<'static> {
        let e = crate::find(id).unwrap();
        Cx::new(crate::library::params(), e.inputs, &[], 0.0).unwrap()
    }

    /// Thunder of a channel of 2 km, 1 km away: it comes after 3 s, rolls for some seconds, is about as loud as
    /// reports have it (around 100 to 115 dB so near, unverified), and most of its power lies below 200 Hz.
    #[test]
    fn thunder_rolls() {
        let list = lightning(&cx_of("lightning"), 3.0).unwrap();
        let long: f64 = channel(&cx_of("lightning"))
            .unwrap()
            .windows(2)
            .map(|w| (w[1] - w[0]).norm())
            .filter(|l| *l < 60.0)
            .sum();
        assert!((2000.0..4500.0).contains(&long), "{long}");
        let ear = v(1000.0, 0.0, 0.0);
        let p = carried(&list, ear, 12.0);
        let first = p.iter().position(|x| x.abs() > 0.01).unwrap() as f64 / RATE;
        assert!((2.0..3.2).contains(&first), "{first}");
        let end = p.iter().rposition(|x| x.abs() > 0.01).unwrap() as f64 / RATE;
        assert!((1.5..8.0).contains(&(end - first)), "{}", end - first);
        let part = &p[(first * RATE) as usize..(end * RATE) as usize];
        let l = level(part);
        assert!((95.0..118.0).contains(&l), "{l}");
        assert!(band(part, 10.0, 200.0) > 0.6 * band(part, 10.0, 20_000.0));
    }

    /// A spark whose N-wave was 33 µs long had 2.5 kPa at 10 cm (Karzova et al. 2015, *J. Acoust. Soc. Am.*
    /// 137).
    #[test]
    fn a_spark_is_as_strong_as_measured() {
        let r: f64 = 33e-6 * AIR.1;
        let (peak, last) = shock(STILL * r.powi(3));
        assert!((last - 33e-6).abs() < 1e-7);
        assert!((peak / 0.1 / 2500.0 - 1.0).abs() < 0.15, "{peak}");
    }

    /// Bullets crack with some 150 to 160 dB at one metre.
    #[test]
    fn a_bullet_cracks() {
        let (p, last) = supersonic(840.0 / 343.2, 7.8e-3, 28.5e-3, 1.0);
        let db = 20.0 * (p / 20e-6).log10();
        assert!((150.0..160.0).contains(&db), "{db}");
        assert!((50e-6..250e-6).contains(&last), "{last}");
        // Four times as far: 4^(−3/4) as high.
        assert!(
            (supersonic(2.0, 0.01, 0.03, 4.0).0 / supersonic(2.0, 0.01, 0.03, 1.0).0 - 0.3536)
                .abs()
                < 1e-3
        );
    }

    /// 300 W that come and go 100 times a second: `(γ−1) P ω /4πc²` times the first wave of |sin|, 2/3.
    #[test]
    fn the_arc_hums_at_twice_the_mains() {
        let p = heard_from("climbing_arc", &[], 0.1, 0.4);
        assert!((peak_tone(&p, 60.0, 180.0) - 100.0).abs() < 3.0);
        let e = crate::find("climbing_arc").unwrap();
        assert!(e.inputs.iter().any(|i| i.key == "power"));
        let expected: f64 = 0.4 * 300.0 * 628.3 / (4.0 * PI * 343.2 * 343.2) * 2.0 / 3.0;
        let got = strength(&p, 100.0);
        assert!((got / expected - 1.0).abs() < 0.4, "{got} {expected}");
    }

    /// The hum of the coil is the number of its bangs per second.
    #[test]
    fn the_coil_buzzes_at_its_rate() {
        let p = heard_from("tesla_coil", &[("rate", 200.0)], 0.0, 1.0);
        let power = |f: f64| strength(&p, f);
        assert!(power(200.0) > 5.0 * power(250.0) && power(400.0) > 3.0 * power(450.0));
    }

    /// Lighthill: twice as fast is 2⁸ times as loud, 24 dB. Large engines give 150 to 170 dB of sound power.
    #[test]
    fn jets_roar() {
        let ratio = Jet::new(200.0, 0.1, 1.2).watts / Jet::new(100.0, 0.1, 1.2).watts;
        assert!((ratio - 256.0).abs() < 1e-6);
        let (jet, tone) = exhaust(&cx_of("shock_diamonds"));
        let db = 10.0 * (jet.watts / 1e-12).log10();
        assert!((155.0..175.0).contains(&db), "{db}");
        let f = tone.unwrap();
        assert!((100.0..1500.0).contains(&f), "{f}");
    }

    /// Without weight and drag a rocket gains `u ln(m₀/m₁)`; the time for the water is near `V/(A u)`.
    #[test]
    fn the_water_is_gone_in_time() {
        let shots = rocket(&cx_of("water_rocket"), 0.3).unwrap();
        let gone = shots.iter().find(|s| s.gas > 0.0).unwrap().t;
        // 0.7 L through 3.7 cm² at 28 m/s, falling to 18 m/s.
        assert!((0.065..0.11).contains(&gone), "{gone}");
        let p = heard_from("water_rocket", &[], 0.0, 1.0);
        let at = |t: f64| (t * RATE) as usize;
        assert!(level(&p[at(0.6)..]) < level(&p[..at(0.2)]) - 25.0);
    }

    /// Twice the wind is 2⁶ times the power, 18 dB; the sound comes from as far as the front stands.
    #[test]
    fn wind_grows_louder_with_its_sixth_power() {
        let make = |wind: f64| {
            let e = crate::find("sandstorm").unwrap();
            let given = [("wind".to_string(), wind)];
            e.listen(crate::library::params(), &given, 30.0, 1.0)
                .unwrap()
        };
        let l = |wind: f64| level(&carried(&make(wind), v(0.0, 2.0, 0.0), 1.0)[4800..]);
        assert!(
            (l(20.0) - l(10.0) - 18.06).abs() < 2.5,
            "{} {}",
            l(20.0),
            l(10.0)
        );
    }

    /// The flow that a source has sent out is `4πr/ρ ∫∫ p`: it must be the volume that the gas has gained.
    #[test]
    fn the_thump_carries_its_volume() {
        let list = fireball(&cx_of("fireball"), 3.0).unwrap();
        let (mut flow, mut volume) = (0.0, 0.0);
        for p in &list[0].pressure {
            flow += 4.0 * PI / 1.204 * f64::from(*p) / RATE;
            volume += flow / RATE;
        }
        let expected = 4.0 / 3.0 * PI * (1.0 - 293.15 / 2000.0);
        assert!((volume / expected - 1.0).abs() < 0.02, "{volume}");
        // 1 kg burns in 0.45 s.
        assert!((burnt(2.9).1 - 0.45).abs() < 1e-9);
        // At 100 m it arrives 0.29 s after the ball is seen, less the time that it burnt.
        let heard = carried(&list, v(100.0, 1.2, 0.0), 1.0);
        let first = heard.iter().position(|p| p.abs() > 1e-3).unwrap() as f64 / RATE;
        assert!((first - (100.0 / 343.2 - 0.155)).abs() < 0.01, "{first}");
    }

    /// The fire pops now and then and goes on where a later start finds it.
    #[test]
    fn the_fire_goes_on() {
        let a = heard_from("campfire", &[], 0.0, 3.0);
        let b = heard_from("campfire", &[], 1.0, 1.0);
        let n = RATE as usize;
        for i in 0..n {
            assert!((a[n + i] - b[i]).abs() < 1e-6);
        }
    }
}
