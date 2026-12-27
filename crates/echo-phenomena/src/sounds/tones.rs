//! Strings, skins, plates, tubes and forks: things that sound at tones of their own.
//!
//! Terms: PH-17-035, PH-17-036, PH-17-011, PH-17-023

use std::f64::consts::PI;

use echo_acoustics::instruments::plate::FreeSquarePlate;
use echo_acoustics::instruments::string::{ideal_frequency, inharmonicity, stiff_frequency};
use echo_acoustics::instruments::tube::open_open_frequency;
use echo_acoustics::propagation::gallery::bessel_j;
use echo_atmos::thunderstorm::thunder::sound_speed;
use echo_core::units::{Length, Quantity, Velocity};

use super::kit::{Track, coincidence, loudness, radiated, text};
use super::{AIR, RATE, Voice};
use crate::Cx;
use crate::shapes::v;

/// Length between nut and saddle of the guitar of the picture, m.
const SCALE: f64 = 0.648;
/// Diameter (mm), tension (N) and tone (Hz) of its strings from the low E up, as in the picture.
const SET: [(f64, f64, f64); 6] = [
    (1.35, 115.0, 82.407),
    (1.07, 133.0, 110.0),
    (0.81, 134.0, 146.832),
    (0.61, 132.0, 195.998),
    (0.41, 103.0, 246.942),
    (0.30, 104.0, 329.628),
];

/// Resonances of the body: tone (Hz), quality, and the area that moves over the mass that moves (m²/kg,
/// with the sign of its phase: far below the first tone air goes in at the hole as the top comes out, and
/// nothing is heard). The air in the hole near 100 Hz and the top near 200 Hz are the two that
/// Christensen & Vistisen (1980) describe; the higher ones stand for the many of a real top. All are
/// representative values, unverified.
const BODY: [(f64, f64, f64); 15] = [
    (104.0, 18.0, -0.13),
    (205.0, 22.0, 0.55),
    (290.0, 30.0, -0.22),
    (380.0, 30.0, 0.25),
    (455.0, 30.0, -0.20),
    (560.0, 35.0, 0.20),
    (690.0, 35.0, -0.17),
    (830.0, 35.0, 0.16),
    (1010.0, 40.0, -0.14),
    (1240.0, 40.0, 0.13),
    (1530.0, 40.0, -0.12),
    (1900.0, 40.0, 0.11),
    (2400.0, 40.0, -0.10),
    (3100.0, 40.0, 0.08),
    (4100.0, 40.0, -0.07),
];

/// The string pulls at the saddle with `T ∂y/∂x`; the body swings with it and moves the air as a small source.
/// The string is the one of the picture, the same tones and losses.
pub(super) fn guitar_string(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let (d, tension, pitch) = SET[6 - cx.count("string").clamp(1, 6)];
    let d = d * 1e-3;
    let mu = tension / (2.0 * SCALE * pitch).powi(2);
    let first = ideal_frequency(
        Quantity::new(SCALE),
        Quantity::new(tension),
        Quantity::new(mu),
        1,
    )
    .map_err(text)?;
    let core = if pitch < 200.0 { 0.4 * d } else { d };
    let b = inharmonicity(
        Quantity::new(2.0e11),
        Quantity::new(core),
        Quantity::new(tension),
        Quantity::new(SCALE),
    );
    let (high, at, ring) = (cx.get("pull") * 1e-3, cx.get("place"), cx.get("ring"));
    let touch = cx.count("touch") as u32;
    // The body remembers: always from the release on.
    let mut force = Track {
        from: 0.0,
        p: vec![0.0; ((cx.time.max(0.0) + seconds) * RATE).round() as usize],
    };
    let mut rest = 0.0;
    for n in (1..=60u32).filter(|n| touch < 2 || n % touch == 0) {
        let x = f64::from(n);
        let f = stiff_frequency(first, b, n).map_err(text)?.value();
        let height = 2.0 * high / (x * x * PI * PI * at * (1.0 - at)) * (x * PI * at).sin();
        // Slope at the saddle, `k cos(nπ)`.
        let pull = -tension * height * x * PI / SCALE * (x * PI).cos();
        rest += pull;
        force.ring(0.0, f, (1.0 + 0.12 * x * x) / ring, pull, 0.5 * PI);
    }
    // Each resonance: `q̈ = F''/(…)`, a second-order high pass (bilinear transform).
    let mut out = vec![0.0; force.p.len()];
    for (f, q, share) in BODY {
        let w = 2.0 * RATE * (PI * f / RATE).tan();
        let k = 2.0 * RATE;
        let (a0, a1, a2) = (
            k * k + k * w / q + w * w,
            2.0 * (w * w - k * k),
            k * k - k * w / q + w * w,
        );
        let (mut x1, mut x2, mut y1, mut y2) = (rest, rest, 0.0, 0.0);
        for (x, o) in force.p.iter().zip(&mut out) {
            let y = (k * k * (x - 2.0 * x1 + x2) - a1 * y1 - a2 * y2) / a0;
            (x2, x1, y2, y1) = (x1, *x, y1, y);
            *o += AIR.0 / (4.0 * PI) * share * y;
        }
    }
    let skip = (cx.time.max(0.0) * RATE).round() as usize;
    let track = Track {
        from: cx.time,
        p: out.split_off(skip.min(out.len())),
    };
    // The top around the saddle.
    Ok(vec![track.voice(v(0.5 * SCALE - 0.03, 0.105, 0.0))])
}

/// The `n`-th zero of `J_m` above 0.
fn zero(m: usize, n: usize) -> Result<f64, String> {
    let j = |x: f64| bessel_j(m, x).map_err(text);
    let (mut x, mut found) = (0.1, 0);
    while x < 40.0 {
        if j(x)? * j(x + 0.1)? <= 0.0 {
            found += 1;
            if found == n {
                let (mut lo, mut hi) = (x, x + 0.1);
                let sign = j(lo)?;
                for _ in 0..40 {
                    let mid = 0.5 * (lo + hi);
                    if j(mid)? * sign > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return Ok(0.5 * (lo + hi));
            }
        }
        x += 0.1;
    }
    Err("この振動の番号は計算の範囲の外".into())
}

/// Tone (Hz) of the skin of a snare drum: polyester of 0.26 kg/m² under 3 kN/m (representative values,
/// unverified). The air that swings with the skin is left out; it lowers the lowest tones.
fn drum_tone(radius: f64, m: usize, n: usize) -> Result<f64, String> {
    let zero = zero(m, n)?;
    Ok(echo_acoustics::instruments::membrane::mode_frequency(
        Length::new(radius),
        Quantity::new(3000.0),
        Quantity::new(0.26),
        zero,
    )
    .value())
}

/// The drum hums in one of its modes, so strongly that the sand of the picture hops: the skin reaches the
/// acceleration of gravity over the share 0.07 of its largest swing.
pub(super) fn drum_head(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let a = 0.5 * 0.0254 * cx.get("inches");
    let (m, n) = (cx.count("spokes"), cx.count("rings").max(1));
    let f = drum_tone(a, m, n)?;
    let speed = g * cx.get("drive") / 0.07 / (2.0 * PI * f);
    // Mean square of the shape over its largest value.
    let z = zero(m, n)?;
    let shape = |r: f64| bessel_j(m, z * r).map_err(text);
    let (mut most, mut sum) = (0.0f64, 0.0);
    for i in 0..400 {
        let r = (f64::from(i) + 0.5) / 400.0;
        let w = shape(r)?;
        most = most.max(w.abs());
        sum += w * w * 2.0 * r / 400.0;
    }
    let turn = if m == 0 { 1.0 } else { 0.5 };
    let mean = 0.5 * speed * speed * turn * sum / (most * most);
    // Fields in opposite phase cancel while the drum is small against the wave: a source with `m` pairs of poles
    // needs `ka > m + 1`.
    let x = (2.0 * PI * f * a / AIR.1 / (m as f64 + 1.0)).powi(2 * m as i32 + 2);
    let watts = AIR.0 * AIR.1 * PI * a * a * mean * x / (1.0 + x);
    let mut track = Track::new(cx, seconds);
    track.ring(0.0, f, 0.0, loudness(watts), 0.0);
    Ok(vec![track.voice(v(0.0, 0.14, 0.0))])
}

/// Tone (Hz) of the steel plate of the Chladni figure.
fn plate_tone(cx: &Cx) -> Result<(f64, f64), String> {
    let nu = cx.si("acoustics.structure_sound.poisson")?;
    let plate = FreeSquarePlate::solve(9, nu);
    let mode = 2 + cx.count("mode").max(1);
    if mode >= plate.lambda_sq.len() / 2 {
        return Err("この振動の番号は計算の範囲の外".into());
    }
    let (side, h): (f64, f64) = (0.24, 0.002);
    let d = 205e9 * h.powi(3) / (12.0 * (1.0 - nu * nu));
    let f = plate
        .frequency(
            mode,
            Length::new(side),
            Quantity::new(d),
            Quantity::new(7850.0 * h),
        )
        .value();
    // Mean square of the shape over its largest value.
    let n = 60;
    let w: Vec<f64> = (0..n * n)
        .map(|k| {
            let at = |i: i32| (f64::from(i) + 0.5) / f64::from(n);
            plate.deflection(mode, at(k % n), at(k / n))
        })
        .collect();
    let most = w.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let mean = w.iter().map(|x| x * x).sum::<f64>() / w.len() as f64 / (most * most);
    Ok((f, mean))
}

/// The plate hums at the tone of its figure, as strongly as the sand needs to hop (0.055 of the largest
/// swing). Below the tone at which waves in the plate run as fast as sound its fields cancel in part.
pub(super) fn chladni(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (f, mean) = plate_tone(cx)?;
    let speed = g * cx.get("drive") / 0.055 / (2.0 * PI * f);
    let area = 2.0 * 0.24 * 0.24;
    let cancel = (f / coincidence(0.002, 7850.0, 205e9)).min(1.0);
    let watts = AIR.0 * AIR.1 * area * 0.5 * speed * speed * mean * radiated(area, f) * cancel;
    let mut track = Track::new(cx, seconds);
    track.ring(0.0, f, 0.0, loudness(watts), 0.0);
    Ok(vec![track.voice(v(0.0, 0.10, 0.0))])
}

fn speed_of_sound(cx: &Cx, gamma: f64, molar: f64, celsius: f64) -> Result<f64, String> {
    Ok(sound_speed(
        gamma,
        Quantity::new(molar),
        Quantity::new(cx.gas_constant()?),
        Quantity::new(celsius + 273.15),
    )
    .map_err(text)?
    .value())
}

/// Tone of the gas in the tube of flames. The back of the loudspeaker sounds into the room, and so do the flames:
/// the gas that burns blows up the air, `(γ−1)/(4πc²r)` times the change of the heat.
pub(super) fn rubens_tube(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    // Propane as in the picture: ratio of heats, molar mass, density.
    let (gamma, molar, rho) = (1.13, 0.044_10, 1.83);
    let c = speed_of_sound(cx, gamma, molar, 20.0)?;
    let long = cx.get("length");
    let mode = cx.count("mode").max(1) as u32;
    let f = open_open_frequency(Velocity::new(c), Length::new(long), mode)
        .map_err(text)?
        .value();
    let w = 2.0 * PI * f;
    let (sound, supply) = (cx.get("sound"), cx.get("supply"));
    let r = 0.5e-3 * cx.get("hole");
    let area = 0.61 * PI * r * r;
    let pitch = cx.get("pitch") * 1e-3;
    let holes = ((long - 0.08) / pitch) as u32;
    // The skin of the loudspeaker feeds a wave whose loss is that of the tube: quality 30 (order of
    // magnitude, unverified).
    let feed = PI * 0.030f64.powi(2) * sound / (rho * c * 30.0);
    let mut back = Track::new(cx, seconds);
    back.ring(0.0, f, 0.0, -AIR.0 * w * feed / (4.0 * PI), 0.0);
    // Flow through all the holes over one period, and its overtones.
    let steps = 64;
    let flow: Vec<f64> = (0..steps)
        .map(|s| {
            let turn = (2.0 * PI * f64::from(s) / f64::from(steps)).cos();
            (0..=holes)
                .map(|i| {
                    let x = (f64::from(i) - 0.5 * f64::from(holes)) * pitch + 0.5 * long;
                    let press = supply + sound * turn * (w / c * x).cos();
                    area * (2.0 / rho * press.max(0.0)).sqrt()
                })
                .sum()
        })
        .collect();
    let mut fire = Track::new(cx, seconds);
    // 91 MJ in a cubic metre of propane (handbook). The flame evens out changes that are faster than the
    // way of the gas through it, some 10 ms (order of magnitude, unverified).
    let heat = 0.4 / (4.0 * PI * AIR.1 * AIR.1) * 91e6;
    for n in 1..=8u32 {
        let (mut re, mut im) = (0.0, 0.0);
        for (s, q) in flow.iter().enumerate() {
            let a = 2.0 * PI * f64::from(n) * s as f64 / f64::from(steps);
            re += q * a.cos() * 2.0 / f64::from(steps);
            im += q * a.sin() * 2.0 / f64::from(steps);
        }
        let wn = w * f64::from(n);
        let amp = heat * wn * re.hypot(im) / (1.0 + (wn * 0.010).powi(2)).sqrt();
        fire.ring(0.0, wn / (2.0 * PI), 0.0, amp, im.atan2(re));
    }
    Ok(vec![
        back.voice(v(-0.5 * long - 0.05, 0.115, 0.0)),
        fire.voice(v(0.0, 0.16, 0.0)),
    ])
}

/// The tone that drives the dust leaks out at the piston. Its amplitude at rest is that of the air in the tube over
/// the quality of the resonance.
pub(super) fn kundt_tube(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let c = speed_of_sound(cx, 1.4, 0.028_96, cx.get("celsius"))?;
    let f = cx.get("tone");
    let long = f64::from(cx.count("mode").max(1) as u32) * c / (2.0 * f);
    // Dust moves from about half a metre per second on (order of magnitude, unverified).
    let speed = 0.5 * cx.get("drive");
    // Losses at the wall of a tube of the radius a: `Q = a / δ`-like, δ = √(2ν/ω) (Kirchhoff) with the heat
    // adding 0.47 of the friction: `Q = (a/δ) / 1.47`.
    let a = 0.0165;
    let thin = (2.0 * 1.5e-5 / (2.0 * PI * f)).sqrt();
    let quality = a / thin / 1.47;
    let feed =
        PI * a * a * speed * (0.5 * PI * f64::from(cx.count("mode").max(1) as u32)) / quality;
    let mut track = Track::new(cx, seconds);
    let amp = AIR.0 * 2.0 * PI * f * feed / (4.0 * PI);
    track.ring(0.0, f, 0.0, amp, 0.0);
    Ok(vec![track.voice(v(-0.5 * long, 0.075, 0.0))])
}

/// The prongs swing against each other: two dipoles that nearly cancel, `p = ρ ω² ξ V (k)(k d) / 4πr` with the
/// air that each pushes aside. Hardly anything is heard at one metre, as with a real fork that is not set on a
/// board.
pub(super) fn tuning_fork_water(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let f = cx.get("tone");
    let w = 2.0 * PI * f;
    let (thick, wide, apart) = (0.0040, 0.0055, 0.0125);
    let first = 1.875_104f64.powi(2) / (2.0 * PI * 12f64.sqrt());
    let long = (first * thick * 5110.0 / f).sqrt();
    // A bar held at one end moves on the average 0.392 of its tip; the air that swings with it doubles its
    // own volume.
    let moved = 2.0 * thick * wide * long * 0.392;
    let k = w / AIR.1;
    let amp = AIR.0 * w * w * 1e-3 * cx.get("swing") * moved * k * k * apart / (4.0 * PI);
    let mut track = Track::new(cx, seconds);
    // The water takes the swing away in about two seconds (order of magnitude, unverified).
    track.ring(0.0, f, 0.5, amp, 0.0);
    Ok(vec![track.voice(v(0.0, 0.045 + 0.7 * long, 0.0))])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sounds::check::*;

    /// The low E: 82.4 Hz and its overtones, and the fundamental falls to 1/e in the time that is given.
    #[test]
    fn a_guitar_has_its_tone_and_dies_away() {
        let p = heard_from("guitar_string", &[], 0.0, 6.0);
        assert!((peak_tone(&p, 60.0, 100.0) - 82.4).abs() < 0.5);
        assert!((peak_tone(&p, 230.0, 262.0) - 247.3).abs() < 1.0);
        let n = RATE as usize;
        let (a, b) = (
            strength(&p[n / 2..n / 2 + n], 82.41),
            strength(&p[4 * n..5 * n], 82.41),
        );
        // e^(−Δt (1 + 0.12)/3) over 3.5 s.
        let fall = (a / b).ln() / 3.5;
        assert!((fall - 1.12 / 3.0).abs() < 0.03, "{fall}");
    }

    /// The first tone of the skin over the next: 1.593 (zeros 2.405 and 3.832 of the Bessel functions).
    #[test]
    fn a_drum_is_not_harmonic() {
        let (a, b) = (
            drum_tone(0.18, 0, 1).unwrap(),
            drum_tone(0.18, 1, 1).unwrap(),
        );
        assert!((b / a - 1.5933).abs() < 1e-3);
        let p = heard_from("drum_head", &[("spokes", 0.0), ("rings", 1.0)], 0.0, 1.0);
        let f = 2.4048 * (3000.0f64 / 0.26).sqrt() / (2.0 * PI * 0.1778);
        assert!((peak_tone(&p, 100.0, 1000.0) - f).abs() < 1.0);
    }

    /// First tone of a free steel plate with a figure: ω a² √(ρh/D) = 24.3 (Leissa 1969).
    #[test]
    fn the_plate_hums_at_the_tone_of_its_figure() {
        let p = heard_from("chladni", &[("mode", 3.0)], 0.0, 1.0);
        let d = 205e9 * 0.002f64.powi(3) / (12.0 * (1.0 - 0.09));
        let f = 24.3 / (0.24 * 0.24) * (d / 15.7).sqrt() / (2.0 * PI);
        let heard = peak_tone(&p, 100.0, 5000.0);
        assert!(
            (heard / f - 1.0).abs() < 0.03 || (heard / f - 1.43).abs() < 0.03,
            "{heard} {f}"
        );
    }

    /// Four half waves of propane (249 m/s) in 1.2 m: 415 Hz.
    #[test]
    fn the_flames_hum() {
        let p = heard_from("rubens_tube", &[], 0.0, 1.0);
        let c = (1.13f64 * 8.314 / 0.0441 * 293.15).sqrt();
        assert!((peak_tone(&p, 200.0, 600.0) - 2.0 * c / 1.2).abs() < 1.5);
        assert!(
            (peak_tone(&heard_from("kundt_tube", &[], 0.0, 1.0), 500.0, 9e3) - 2000.0).abs() < 1.0
        );
        let fork = heard_from("tuning_fork_water", &[], 0.0, 1.0);
        assert!((peak_tone(&fork, 100.0, 2000.0) - 440.0).abs() < 1.0);
    }
}
