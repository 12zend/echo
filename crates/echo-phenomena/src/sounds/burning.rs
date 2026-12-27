//! Flames: the roar of a fire, the crackle of wood, the hiss of a burner.
//!
//! Heat that comes unevenly makes the gas swell unevenly, and that is heard:
//! `p = (γ − 1)/(4π c² r) dQ/dt`.
//!
//! Terms: PH-17-041, PH-17-043

use std::f64::consts::PI;

use echo_core::rng::Rng;

use super::noise::{noise, poisson, samples, single};
use super::{AIR, RATE, Voice};
use crate::Cx;
use crate::shapes::{V, v};

/// Logs that crackle.
const LOGS: u32 = 7;
/// Pockets of water and resin in a gram of wood that burst (assumed).
const POCKETS: f64 = 2.0;
/// Smallest and largest radius of a pocket, m (assumed).
const POCKET: (f64, f64) = (3e-4, 3e-3);

/// Puffs of a fire per second (Cetegen & Ahmed 1993), for its diameter in m.
fn puffing(diameter: f64) -> f64 {
    1.5 / diameter.sqrt()
}

/// Heat of the picture's fire, W.
fn power(cx: &Cx) -> f64 {
    cx.get("supply") * 0.9e6 * PI * cx.get("radius").powi(2)
}

/// Spectral density of the roar at 1 m, Pa²/Hz. The heat swings by a fifth of itself at the puffs
/// (assumed), and above them the spectrum falls with `f^(−5/2)`, as that of turbulent flames (Clavin &
/// Siggia 1991; unverified).
fn roar(heat: f64, puff: f64) -> impl Fn(f64) -> f64 {
    let (_, c) = AIR;
    let top = 0.4 / (4.0 * PI * c * c) * 0.2 * heat * 2.0 * PI * puff;
    // ∫ x²/(1 + x^4.5) dx over 0 to ∞.
    let area = PI / 4.5 / (3.0 * PI / 4.5).sin();
    move |f| {
        let x = f / puff;
        top * top / puff / area * x * x / (1.0 + x.powf(4.5))
    }
}

/// Pop of a pocket of the radius `a`: its gas, at four times the pressure of the air, leaves through a
/// crack that opens at 10 m/s (assumed). Returns the time that it takes and the largest pressure at 1 m.
fn pop(a: f64) -> (f64, f64) {
    let volume = 3.0 * 4.0 / 3.0 * PI * a.powi(3);
    let long = a / 10.0;
    // The flow goes as sin²(πt/T).
    (long, AIR.0 / (4.0 * PI) * 2.0 * PI * volume / (long * long))
}

pub(super) fn campfire(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0xF1AE);
    let r = cx.get("radius");
    let heat = power(cx);
    let hum = noise(
        &rng,
        0,
        1 << 17,
        roar(heat, puffing(2.0 * r)),
        cx.time,
        seconds,
    );
    let mut voices = vec![Voice::at(v(0.0, 2.0 * r, 0.0), 0.0, single(hum))];
    // 15 MJ/kg, as in the picture.
    let rate = heat / 15e6 * 1e3 * POCKETS / f64::from(LOGS);
    let (first, count) = samples(cx.time, seconds);
    let cell = 0.25;
    for log in 0..LOGS {
        // Middles of the logs of the picture.
        let (s, c) = (2.0 * PI * f64::from(log) / 7.0 + 0.3).sin_cos();
        let place: V = v(0.55 * r * c, 0.45 * r, 0.55 * r * s);
        let mut out = vec![0.0; count];
        for k in (cx.time / cell) as u32..((cx.time + seconds) / cell).ceil() as u32 {
            let u = |n: u32| rng.uniform_f64(1 + log, k, n);
            let gauss = (-2.0 * (1.0 - u(1)).ln()).sqrt() * (2.0 * PI * u(2)).cos();
            for n in 0..poisson(rate * cell, u(0), gauss) as u32 {
                // Numbers fall with the cube of the radius, as sizes of cracks without a scale do.
                let (lo, hi) = POCKET;
                let (a, b) = (lo.powi(-2), hi.powi(-2));
                let radius = (a - u(11 + 2 * n) * (a - b)).powf(-0.5);
                let (long, top) = pop(radius);
                let start = (f64::from(k) + u(10 + 2 * n)) * cell * RATE - first as f64;
                add_pop(&mut out, start, long * RATE, top);
            }
        }
        voices.push(Voice::at(place, 0.0, single(out)));
    }
    Ok(voices)
}

/// Adds `top sin(2πt/T)` over one swing, as the mean over each sample: short pops lie above the band.
fn add_pop(out: &mut [f64], start: f64, long: f64, top: f64) {
    let w = 2.0 * PI / long;
    let sum = |x: f64| (1.0 - (w * (x - start).clamp(0.0, long)).cos()) / w;
    let from = (start.floor() - 1.0).max(0.0) as usize;
    let to = ((start + long).ceil() + 2.0).clamp(0.0, out.len() as f64) as usize;
    for (i, o) in out.iter_mut().enumerate().take(to).skip(from) {
        *o += top * (sum(i as f64 + 0.5) - sum(i as f64 - 0.5));
    }
}

/// Sound of a burner: spectral densities at 1 m of the flame and of the jet in its foot, Pa²/Hz.
struct Burner {
    /// Flow of the tube, m/s, and the share of it that is uneven.
    speed: f64,
    uneven: f64,
    /// Burning speed, m/s.
    burning: f64,
    /// Speed (m/s) and width (m) of the jet of gas.
    jet: (f64, f64),
}

/// Radius of the tube of the picture, m.
const TUBE: f64 = 0.006;

impl Burner {
    fn new(ratio: f64, speed: f64) -> Self {
        // Burning speed as in the picture.
        let burning = (0.36 - 1.4 * (ratio - 1.06).powi(2)).max(0.05);
        let speed = speed.max(1.02 * burning);
        // Turbulent above a Reynolds number of about 2300 to 3500. The middle of a turbulent pipe swings
        // by 5 %; one per cent is left of the jet when the pipe is laminar (assumed).
        let re = 2.0 * TUBE * speed / 1.6e-5;
        let x = ((re - 2300.0) / 1200.0).clamp(0.0, 1.0);
        // City gas comes with 2 kPa and leaves its nozzle (discharge factor 0.8) with √(2Δp/ρ).
        let fast = (2.0 * 2000.0 / METHANE).sqrt();
        let gas = PI * TUBE * TUBE * speed / (1.0 + 9.52 / ratio);
        Self {
            speed,
            uneven: 0.01 + 0.04 * x * x * (3.0 - 2.0 * x),
            burning,
            jet: (fast, (4.0 * gas / (PI * 0.8 * fast)).sqrt()),
        }
    }

    /// The flame swells the gas 7.5 times: uneven flow becomes uneven volume, `p = ρ (7.5 − 1) A u̇/(4π)`.
    /// Eddies of the pipe have the spectrum of von Kármán, and the cone evens out what is faster than a
    /// wrinkle takes along it (Schuller, Durox & Candel 2003; corner unverified).
    fn flame(&self, f: f64) -> f64 {
        let eddy = 0.8 * TUBE;
        let u2 = (self.uneven * self.speed).powi(2) * 4.0 * eddy
            / self.speed
            / (1.0 + 70.8 * (f * eddy / self.speed).powi(2)).powf(5.0 / 6.0);
        let w = 2.0 * PI * f;
        let cos = (1.0 - (self.burning / self.speed).powi(2)).sqrt();
        let slow = w * TUBE / (3.0 * self.burning * cos);
        let k = AIR.0 * 6.5 * PI * TUBE * TUBE / (4.0 * PI);
        (k * w).powi(2) * u2 / (1.0 + slow * slow)
    }

    /// Sound power of the jet, W: Lighthill's `10⁻⁴ M⁵` of its mechanical power.
    fn jet_power(&self) -> f64 {
        let (u, d) = self.jet;
        1e-4 * (u / AIR.1).powi(5) * 0.5 * METHANE * u.powi(3) * PI * d * d / 4.0
    }

    /// Hiss of the jet, loudest at a Strouhal number of 0.2.
    fn hiss(&self, f: f64) -> f64 {
        let top = 0.2 * self.jet.0 / self.jet.1;
        let x = f / top;
        let square = self.jet_power() * AIR.0 * AIR.1 / (4.0 * PI);
        square * 4.0 / (PI * top) * x * x / (1.0 + x * x).powi(2)
    }
}

/// Density of methane, kg/m³ at 20 °C.
const METHANE: f64 = 0.668;

pub(super) fn gas_burner(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let b = Burner::new(cx.get("ratio"), cx.get("speed"));
    let rng = Rng::new(1, 0xB05E);
    let tall = TUBE * b.speed / b.burning;
    let flame = noise(&rng, 0, 1 << 14, |f| b.flame(f), cx.time, seconds);
    let hiss = noise(&rng, 1, 4096, |f| b.hiss(f), cx.time, seconds);
    Ok(vec![
        Voice::at(v(0.0, 0.09 + 0.5 * tall, 0.0), 0.0, single(flame)),
        // The gas enters at the foot of the tube.
        Voice::at(v(0.0, 0.02, 0.0), 0.0, single(hiss)),
    ])
}

#[cfg(test)]
mod tests {
    use super::super::noise::measure::*;
    use super::*;
    use crate::library;

    fn voices(id: &str, given: &[(&str, f64)], seconds: f64) -> Vec<Voice> {
        let given: Vec<_> = given.iter().map(|(k, x)| (k.to_string(), *x)).collect();
        let e = crate::find(id).unwrap();
        e.listen(library::params(), &given, 0.0, seconds).unwrap()
    }

    /// Flames turn 10⁻⁹ to 10⁻⁶ of their heat into sound (range as commonly quoted for open flames,
    /// unverified), and a fire of 0.3 m puffs 2.7 times a second.
    #[test]
    fn a_fire_roars_with_a_small_share_of_its_heat() {
        let w = voices("campfire", &[], 20.0);
        let watt = square(&w[0].pressure) * 4.0 * PI / (AIR.0 * AIR.1);
        let share = watt / (0.9e6 * PI * 0.15 * 0.15);
        assert!((1e-9..1e-6).contains(&share), "{share:e}");
        let up = |f: f64| roar(6e4, puffing(0.3))(f);
        let top = (1..200).map(|k| 0.1 * f64::from(k));
        let top = top.max_by(|a, b| up(*a).total_cmp(&up(*b))).unwrap();
        assert!((2.2..3.2).contains(&top), "{top}");
        // What an ear hears of it stays soft: 40 to 60 dB above 100 Hz at 1 m (unverified).
        let heard = decibel(bands(&w[0].pressure, &[100.0, 20_000.0])[0]);
        assert!((40.0..60.0).contains(&heard), "{heard}");
    }

    /// The crackle is made of single snaps: far above its mean level, where noise has a crest factor of
    /// 4. Its rate follows the wood that burns.
    #[test]
    fn wood_crackles() {
        let w = voices("campfire", &[], 20.0);
        let mut all = vec![0.0f32; w[0].pressure.len()];
        for log in &w[1..] {
            for (a, p) in all.iter_mut().zip(&log.pressure) {
                *a += p;
            }
        }
        let top = f64::from(all.iter().fold(0.0f32, |a, p| a.max(p.abs())));
        assert!(top / square(&all).sqrt() > 20.0);
        // Peaks of 80 to 110 dB at 1 m (order of magnitude, unverified).
        assert!((80.0..110.0).contains(&decibel(top * top)), "{top}");
        // Snaps: 64 kW / 15 MJ/kg = 4.2 g/s of wood.
        let mut snaps = 0;
        let mut quiet = 0;
        for p in &all {
            if *p != 0.0 {
                snaps += usize::from(quiet > 20);
                quiet = 0;
            } else {
                quiet += 1;
            }
        }
        assert!((120..220).contains(&snaps), "{snaps}");
    }

    /// Lighthill: eighth power of the speed; the flow of the tube is laminar at 1.6 m/s (Re = 1200), and
    /// the flame is much louder when it is not.
    #[test]
    fn a_turbulent_burner_is_louder() {
        let level = |speed: f64| {
            let w = voices("gas_burner", &[("speed", speed)], 5.0);
            decibel(w.iter().map(|w| square(&w.pressure)).sum())
        };
        let (soft, loud) = (level(1.6), level(4.0));
        assert!(loud > soft + 12.0, "{soft} {loud}");
        // As loud as a room at night, and as a soft talk (unverified).
        assert!((15.0..40.0).contains(&soft) && loud < 60.0, "{soft} {loud}");
        let mut b = Burner::new(1.05, 1.6);
        let one = b.jet_power();
        b.jet.0 *= 2.0;
        assert!((b.jet_power() / one - 256.0).abs() < 1e-6);
        // Gas for 1.6 m/s at 1.05: 18 mL/s through a nozzle of about 0.6 mm.
        assert!((0.5e-3..0.7e-3).contains(&b.jet.1), "{}", b.jet.1);
    }
}
