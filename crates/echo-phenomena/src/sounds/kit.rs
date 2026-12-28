//! Parts that the sounds are made of: rings, puffs of gas, rushing noise, bubbles, blows.
//!
//! Times are counted from the start of the entry, so a voice that starts later goes on where an earlier
//! one would be: noise is made in blocks and events in slots that lie fast on that clock.
//!
//! Terms: PH-17-001, PH-17-002, PH-17-022, PH-17-023

use std::f64::consts::PI;

use echo_acoustics::nonlinear_sound::minnaert_frequency;
use echo_core::rng::Rng;
use echo_core::units::{Density, Length, Pressure};
use echo_micro::quantum::{Complex, fft};

use super::{AIR, RATE, Voice};
use crate::Cx;
use crate::shapes::V;

pub(super) fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Quietest part of a ring that is still written: e⁻⁸, −69 dB.
const FAINT: f64 = 8.0;
/// Highest tone that is written, Hz.
const TOP: f64 = 21_000.0;

/// Sound pressure at one metre that is being put together.
#[derive(Clone)]
pub(super) struct Track {
    /// Time of the first sample since the start of the entry, s.
    pub(super) from: f64,
    pub(super) p: Vec<f64>,
}

impl Track {
    pub(super) fn new(cx: &Cx, seconds: f64) -> Self {
        Self {
            from: cx.time,
            p: vec![0.0; (seconds * RATE).round().max(1.0) as usize],
        }
    }

    pub(super) fn until(&self) -> f64 {
        self.from + self.p.len() as f64 / RATE
    }

    pub(super) fn voice(self, place: V) -> Voice {
        self.along(vec![(0.0, place)])
    }

    /// Voice that moves: times since the start of the entry.
    pub(super) fn along(self, path: Vec<(f64, V)>) -> Voice {
        Voice {
            path: path.into_iter().map(|(t, p)| (t - self.from, p)).collect(),
            start: 0.0,
            pressure: self.p.into_iter().map(|x| x as f32).collect(),
        }
    }

    /// Adds `f(t)` for the samples from `a` to `b`; `t` is the time since `a`.
    pub(super) fn add(&mut self, a: f64, b: f64, mut f: impl FnMut(f64) -> f64) {
        let first = ((a - self.from) * RATE).ceil().max(0.0) as usize;
        for (i, p) in self.p.iter_mut().enumerate().skip(first) {
            let t = self.from + i as f64 / RATE;
            if t >= b {
                break;
            }
            *p += f(t - a);
        }
    }

    /// Ring `amp e^(−loss t) sin(2π f t + phase)` from the time `at` on.
    pub(super) fn ring(&mut self, at: f64, f: f64, loss: f64, amp: f64, phase: f64) {
        self.chirp(at, f, 0.0, loss, amp, phase);
    }

    /// Ring whose tone rises by the share `rise` of itself per second.
    pub(super) fn chirp(&mut self, at: f64, f: f64, rise: f64, loss: f64, amp: f64, phase: f64) {
        if f >= TOP || at >= self.until() || amp == 0.0 {
            return;
        }
        let first = ((at - self.from) * RATE).ceil().max(0.0) as usize;
        let t = self.from + first as f64 / RATE - at;
        if loss * t > FAINT {
            return;
        }
        let end = if loss > 0.0 {
            first + ((FAINT / loss - t) * RATE).max(0.0) as usize + 1
        } else {
            self.p.len()
        };
        let dt = 1.0 / RATE;
        let w = 2.0 * PI * f;
        // Turning pointers instead of a sine for every sample.
        let turn = |x: f64| Complex::new(x.cos(), x.sin());
        let mut now = turn(w * (t + 0.5 * rise * t * t) + phase).scale(amp * (-loss * t).exp());
        let mut step = turn(w * dt * (1.0 + rise * (t + 0.5 * dt))).scale((-loss * dt).exp());
        let more = turn(w * rise * dt * dt);
        for p in self.p.iter_mut().take(end).skip(first) {
            *p += now.im;
            now = now * step;
            if rise != 0.0 {
                step = step * more;
            }
        }
    }

    /// Puff of gas: a flow (m³/s) `volume × 30 s²(1−s)²/last` that comes out within `last` seconds. A small
    /// source makes `p = ρ q̇ / 4πr`. The mean over each sample is written, so short puffs keep their
    /// weight in the tones that can be heard.
    ///
    /// Terms: PH-17-002
    pub(super) fn puff(&mut self, at: f64, volume: f64, last: f64) {
        let flow = |t: f64| {
            let s = (t / last).clamp(0.0, 1.0);
            volume / last * 30.0 * (s * (1.0 - s)).powi(2)
        };
        let k = AIR.0 / (4.0 * PI) * RATE;
        let h = 0.5 / RATE;
        self.add(at - h, at + last + h, |t| k * (flow(t) - flow(t - 2.0 * h)));
    }

    /// N-wave of the height `peak` and the length `last`, as the mean over each sample.
    ///
    /// Terms: PH-17-026
    pub(super) fn n_wave(&mut self, at: f64, peak: f64, last: f64) {
        let sum = |t: f64| {
            let s = (t / last).clamp(0.0, 1.0);
            peak * last * s * (1.0 - s)
        };
        let h = 0.5 / RATE;
        self.add(at - h, at + last + h, |t| {
            RATE * (sum(t) - sum(t - 2.0 * h))
        });
    }

    /// Rushing noise with the spectrum `psd(t, f)` in Pa²/Hz at one metre. Blocks of random waves overlap
    /// by half under windows whose squares add up to one.
    pub(super) fn rush(&mut self, rng: &Rng, psd: impl Fn(f64, f64) -> f64) {
        const N: usize = 4096;
        let hop = N / 2;
        let zero = (self.from * RATE).round() as i64;
        let first = zero.div_euclid(hop as i64) - 1;
        let last = (zero + self.p.len() as i64).div_euclid(hop as i64);
        let df = RATE / N as f64;
        for b in first..=last {
            let middle = (b * hop as i64 + hop as i64) as f64 / RATE;
            // Room for blocks before the start.
            let key = (b + (1 << 20)) as u32;
            let mut wave = vec![Complex::ZERO; N];
            for (k, w) in wave.iter_mut().enumerate().take(N / 2).skip(1) {
                let f = k as f64 * df;
                if f > TOP {
                    break;
                }
                let power = psd(middle, f);
                if power <= 0.0 {
                    continue;
                }
                let r = rng.sample(key, k as u32, 77);
                let u = |i: usize| (f64::from(r[i]) + 0.5) / 4_294_967_296.0;
                let a = (-2.0 * power * df * u(0).ln()).sqrt();
                let (s, c) = (2.0 * PI * u(1)).sin_cos();
                *w = Complex::new(a * c, a * s);
            }
            let wave = fft(&wave).unwrap_or_default();
            for (i, w) in wave.iter().enumerate() {
                let j = b * hop as i64 + i as i64 - zero;
                if j >= 0 && (j as usize) < self.p.len() {
                    let window = (PI * (i as f64 + 0.5) / N as f64).sin();
                    self.p[j as usize] += window * w.re;
                }
            }
        }
    }
}

/// Things that happen by chance `most` times a second on the average, kept with the share `share(t)`.
/// `f` gets the time and numbers between 0 and 1. The events of a time do not depend on where one starts.
pub(super) fn chances(
    rng: &Rng,
    most: f64,
    (from, until): (f64, f64),
    share: impl Fn(f64) -> f64,
    mut f: impl FnMut(f64, &dyn Fn(u32) -> f64),
) {
    if most <= 0.0 {
        return;
    }
    let slot = (4.0 / most).min(1.0 / 32.0);
    let mean = most * slot;
    let (a, b) = ((from / slot).floor() as i64, (until / slot).ceil() as i64);
    for i in a..b {
        let key = (i + (1 << 30)) as u32;
        // Poisson by the inverse of its distribution.
        let mut u = rng.uniform_f64(key, 0, 0) - (-mean).exp();
        let (mut n, mut term) = (0u32, (-mean).exp());
        while u > 0.0 && n < 64 {
            n += 1;
            term *= mean / f64::from(n);
            u -= term;
        }
        for k in 1..=n {
            let u = |d: u32| rng.uniform_f64(key, k, d);
            let t = (i as f64 + u(0)) * slot;
            if t >= from && t < until && u(1) < share(t) {
                f(t, &|d| u(d + 2));
            }
        }
    }
}

/// Air bubble in water that has just closed: tone (Hz), loss (1/s) and sound pressure (Pa) one metre above
/// the water.
///
/// Water hardly gives way, so the surface above a bubble moves as much volume as the bubble does: a small
/// source on a plane, `p = ρ V̈ / 2πr` (the piston of Phillips, Agarwal & Jordan 2018, *Sci. Rep.* 8,
/// 9515). The radius swings by 1.0 % at 1.6 mm and 3.3 % at 0.24 mm: a third of the changes of volume that
/// were measured for bubbles under drops (arXiv:2512.09336); a power law joins the two.
///
/// Terms: PH-17-022
pub(super) fn bubble(a: f64) -> Result<(f64, f64, f64), String> {
    let f = minnaert_frequency(
        Length::new(a),
        Pressure::new(101_325.0),
        Density::new(998.0),
        1.4,
    )
    .map_err(text)?
    .value();
    let share = 0.010 * (a / 1.6e-3).powf(-0.63);
    let w = 2.0 * PI * f;
    Ok((f, bubble_loss(a), 2.0 * AIR.0 * a.powi(3) * w * w * share))
}

/// Loss of a bubble by heat and sound, `0.13/a + 0.0072 a^(−3/2)` per second (van den Doel 2005, *ACM Trans.
/// Appl. Percept.* 2, 534; cited from memory, unverified).
pub(super) fn bubble_loss(a: f64) -> f64 {
    0.13 / a + 0.0072 * a.powf(-1.5)
}

/// Many bubbles of all sizes from `lo` to about `hi` (radius, m). Their number goes with `a^(−3/2)` below
/// 1 mm and `a^(−10/3)` above (Deane & Stokes 2002, *Nature* 418, 839), and dies out softly around `hi`.
///
/// Terms: PH-17-022, PH-05-038
pub(super) struct Swarm {
    /// Radius and bubbles per second in each class.
    classes: Vec<(f64, f64)>,
    /// Swing over that of [`bubble`].
    swing: f64,
    /// Bubbles a second that are rung one by one.
    single: f64,
}

impl Swarm {
    /// Swarm that takes `air` m³ of gas per second below the water.
    pub(super) fn new((lo, hi): (f64, f64), air: f64, swing: f64) -> Self {
        let n = 60;
        let step = (1.6 * hi / lo).ln() / f64::from(n);
        let shape = |a: f64| {
            let x = a / 1e-3;
            let power = if x < 1.0 { -1.5 } else { -10.0 / 3.0 };
            x.powf(power) * (-(a / hi).powi(3)).exp()
        };
        let mut classes: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let a = lo * ((f64::from(i) + 0.5) * step).exp();
                (a, shape(a) * a * step)
            })
            .collect();
        let volume: f64 = classes
            .iter()
            .map(|(a, n)| 4.0 / 3.0 * PI * a.powi(3) * n)
            .sum();
        classes.iter_mut().for_each(|c| c.1 *= air / volume);
        Self {
            classes,
            swing,
            single: 6000.0,
        }
    }

    /// Only `most` bubbles a second one by one: for large ones, which ring long and run together sooner.
    pub(super) fn singly(mut self, most: f64) -> Self {
        self.single = most;
        self
    }

    /// Adds the swarm; `share(t)` between 0 and 1 is its strength. Up to 6000 of the largest bubbles a
    /// second (see [`Self::singly`]) are rung one by one. The rest is noise with the same spectrum (Campbell's theorem: the
    /// power of pulses at random times is their number times the energy of one).
    pub(super) fn add(
        &self,
        track: &mut Track,
        rng: &Rng,
        share: impl Fn(f64) -> f64,
    ) -> Result<(), String> {
        let mut few = 0.0;
        let mut cut = self.classes.len();
        while cut > 0 && few + self.classes[cut - 1].1 <= self.single {
            cut -= 1;
            few += self.classes[cut].1;
        }
        let (many, large) = self.classes.split_at(cut);
        let range = (track.from - 0.3, track.until());
        let mut failed = Ok(());
        chances(rng, few, range, &share, |t, u| {
            let mut pick = u(0) * few;
            let c = large
                .iter()
                .find(|c| {
                    pick -= c.1;
                    pick <= 0.0
                })
                .or(large.last());
            let Some(&(a, _)) = c else { return };
            let a = a * (1.0 + 0.1 * (u(1) - 0.5));
            match bubble(a) {
                Ok((f, loss, amp)) => {
                    let amp = amp * self.swing * (0.4 + 1.2 * u(2));
                    // Bubbles near the surface ring higher and higher (van den Doel 2005).
                    let rise = if u(3) < 0.3 { 0.1 * loss } else { 0.0 };
                    track.chirp(t, f, rise, loss, amp, 0.0);
                }
                Err(e) => failed = Err(e),
            }
        });
        failed?;
        if many.is_empty() {
            return Ok(());
        }
        let rings = many
            .iter()
            .map(|&(a, n)| bubble(a).map(|(f, d, p)| (f, d, p * self.swing, n)))
            .collect::<Result<Vec<_>, _>>()?;
        // The spectrum on a table; mean square of the scatter of the amplitudes 0.4 + 1.2 u is 1.12.
        let df = 25.0;
        let table: Vec<f64> = (0..=(TOP / df) as usize + 1)
            .map(|k| {
                let f = k as f64 * df;
                rings
                    .iter()
                    .map(|&(f0, d, p, n)| 1.12 * n * ring_energy(f0, d, p, f))
                    .sum()
            })
            .collect();
        track.rush(rng, |t, f| {
            let x = f / df;
            let i = x as usize;
            share(t).max(0.0) * (table[i] + (table[i + 1] - table[i]) * x.fract())
        });
        Ok(())
    }
}

/// Energy spectrum (Pa² s/Hz, one side) at `f` of the ring `p e^(−d t) sin(2π f₀ t)`.
pub(super) fn ring_energy(f0: f64, d: f64, p: f64, f: f64) -> f64 {
    let (w0, w) = (2.0 * PI * f0, 2.0 * PI * f);
    let re = w0 * w0 + d * d - w * w;
    2.0 * (p * w0).powi(2) / (re * re + (2.0 * d * w).powi(2))
}

/// Share of `ρ c S ⟨v²⟩` that a body of the surface `area` radiates when it swings as a whole at `f`: a ball of
/// that surface, `(ka)⁴ / (4 + (ka)⁴)` (Morse & Ingard, §7.1).
///
/// Terms: PH-17-023
pub(super) fn radiated(area: f64, f: f64) -> f64 {
    let x = (2.0 * PI * f / AIR.1).powi(4) * (area / (4.0 * PI)).powi(2);
    x / (4.0 + x)
}

/// Sound pressure (Pa, highest value) at one metre of a source that gives `watts` in a pure tone evenly to
/// all sides.
pub(super) fn loudness(watts: f64) -> f64 {
    (2.0 * watts * AIR.0 * AIR.1 / (4.0 * PI)).sqrt()
}

/// Body that rings when it is struck.
#[derive(Debug, Clone)]
pub(super) struct Body {
    pub(super) mass: f64,
    /// Whole surface, m².
    pub(super) area: f64,
    /// Tones (Hz) and losses (1/s).
    pub(super) modes: Vec<(f64, f64)>,
    /// Tone from which its bending waves run faster than sound. Below it the fields of hills and hollows
    /// cancel in part.
    pub(super) fast: f64,
}

impl Body {
    /// Bar with free ends: size along, across and thick (m), density, Young's and shear modulus, share of
    /// the energy lost per radian. Bending after Euler and Bernoulli; for thick bars the slip of the layers
    /// adds up as springs in a row (Dunkerley).
    ///
    /// Terms: PH-17-023, PH-17-043
    pub(super) fn bar(size: [f64; 3], rho: f64, (e, g): (f64, f64), lost: f64) -> Self {
        let [l, w, h] = size;
        let mut modes = Vec::new();
        for (thick, wide) in [(h, w), (w, h)] {
            for n in 1..=3 {
                let b = echo_acoustics::structure_sound::free_bar_root(n);
                let bend = b * b / (2.0 * PI * l * l) * thick * (e / (12.0 * rho)).sqrt();
                let slip = b / (2.0 * PI * l) * (g / (1.2 * rho)).sqrt();
                let f = (bend.powi(-2) + slip.powi(-2)).powf(-0.5);
                if f < TOP && wide > 0.0 {
                    modes.push((f, PI * f * lost));
                }
            }
        }
        Self {
            mass: rho * l * w * h,
            area: 2.0 * (l * w + w * h + h * l),
            modes,
            fast: coincidence(h.min(w), rho, e),
        }
    }

    /// Flat piece of a plate about as long as wide. The numbers are those of a square plate with free
    /// edges, ω a² √(ρh/D) = 13.5, 19.6, 24.3, 34.8, 61 (Leissa 1969), moved a little for each shape by
    /// `off` (0 to 1).
    ///
    /// Terms: PH-17-023
    pub(super) fn shard(side: f64, h: f64, rho: f64, e: f64, lost: f64, off: [f64; 5]) -> Self {
        let rate = h * (e / (12.0 * (1.0 - 0.23 * 0.23) * rho)).sqrt() / (side * side);
        let modes = [13.5, 19.6, 24.3, 34.8, 61.0]
            .iter()
            .zip(off)
            .map(|(l, u)| l * (0.8 + 0.4 * u) * rate / (2.0 * PI))
            .filter(|f| *f < TOP)
            .map(|f| (f, PI * f * lost))
            .collect();
        Self {
            mass: rho * side * side * h,
            area: 2.0 * side * side + 4.0 * side * h,
            modes,
            fast: coincidence(h, rho, e),
        }
    }

    /// Sound of a blow of `push` N s that lasts `last` seconds, at the time `at`. Each tone takes the
    /// energy `(J φ)² / 2M` as far as the half sine of the force holds that tone, with `φ² = 4` at a free
    /// end; the body as a whole is jolted too.
    ///
    /// Terms: PH-17-043, PH-17-023
    pub(super) fn struck(&self, track: &mut Track, at: f64, push: f64, last: f64) {
        for &(f, loss) in &self.modes {
            let x = 2.0 * f * last;
            let held = if (x - 1.0).abs() < 1e-3 {
                PI / 4.0
            } else {
                (0.5 * PI * x).cos() / (1.0 - x * x)
            };
            let energy = 2.0 * (push * held).powi(2) / self.mass;
            let share = radiated(self.area, f) * (f / self.fast).min(1.0);
            let watts = share * AIR.0 * AIR.1 * self.area * energy / self.mass;
            // Above its coincidence a thin plate loses more to the air than to itself.
            let loss = loss + 0.5 * watts / energy.max(1e-30);
            track.ring(at, f, loss, loudness(watts), 0.0);
        }
        let ball = (self.area / (4.0 * PI)).sqrt();
        jolt(track, at, ball, push / self.mass, last);
    }
}

/// Tone at which bending waves in a plate of the thickness `h` are as fast as sound: `c²/2πh √(12ρ/E)`.
///
/// Terms: PH-17-023
pub(super) fn coincidence(h: f64, rho: f64, e: f64) -> f64 {
    AIR.1 * AIR.1 / (2.0 * PI * h) * (12.0 * rho / e).sqrt()
}

/// Small ball of the radius `a` whose speed changes by `change` within `last` seconds, half a sine of force:
/// `p = ρ a³ ȧ / (2 c r)` along its way. The mean over each sample is written.
///
/// Terms: PH-17-043, PH-17-002
pub(super) fn jolt(track: &mut Track, at: f64, a: f64, change: f64, last: f64) {
    let speed_up = |t: f64| {
        if (0.0..last).contains(&t) {
            change * PI / (2.0 * last) * (PI * t / last).sin()
        } else {
            0.0
        }
    };
    let k = AIR.0 * a.powi(3) / (2.0 * AIR.1) * RATE;
    let h = 0.5 / RATE;
    track.add(at - h, at + last + h, |t| {
        k * (speed_up(t) - speed_up(t - 2.0 * h))
    });
}

/// Spectrum with one hump at `peak`: rises with `f^up` and falls with `f^−down`; the area under it is
/// `total`.
pub(super) fn hump(total: f64, peak: f64, up: f64, down: f64) -> impl Fn(f64) -> f64 + Clone {
    let shape = move |f: f64| {
        let x = f / peak;
        (up + down) * x.powf(up) / (down + up * x.powf(up + down))
    };
    // Area over the logarithm of the tone.
    let sum: f64 = (0..600)
        .map(|i| {
            let f = peak * 10f64.powf(-3.0 + 6.0 * (f64::from(i) + 0.5) / 600.0);
            shape(f) * f * 6.0 * 10f64.ln() / 600.0
        })
        .sum();
    move |f| total / sum * shape(f)
}

/// Mean square pressure at one metre of `watts` that go evenly to all sides.
pub(super) fn mean_square(watts: f64) -> f64 {
    watts * AIR.0 * AIR.1 / (4.0 * PI)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shapes::v;
    use crate::sounds::check::*;

    fn blank(seconds: f64) -> Track {
        Track {
            from: 0.0,
            p: vec![0.0; (seconds * RATE) as usize],
        }
    }

    /// 1 mm of radius rings at 3.26 kHz (Minnaert 1933: f a = 3.26 m/s).
    #[test]
    fn a_bubble_has_its_tone_and_its_loss() {
        let (f, loss, amp) = bubble(1e-3).unwrap();
        assert!((f - 3260.0).abs() < 40.0, "{f}");
        let mut t = blank(0.05);
        t.ring(0.0, f, loss, amp, 0.0);
        let p = t.voice(v(0.0, 0.0, 0.0)).pressure;
        assert!((peak_tone(&p, 1000.0, 9000.0) - f).abs() < 60.0);
        // The quality of small bubbles is some tens (Devin 1959: δ about 0.03 to 0.07).
        let quality = PI * f / loss;
        assert!((14.0..34.0).contains(&quality), "{quality}");
    }

    /// Noise has the power that its spectrum says, and goes on where another start left it.
    #[test]
    fn noise_has_its_power_and_goes_on() {
        let rng = Rng::new(1, 5);
        let psd = |_: f64, f: f64| {
            if (1000.0..3000.0).contains(&f) {
                1e-6
            } else {
                0.0
            }
        };
        let mut a = blank(2.0);
        a.rush(&rng, psd);
        let power = a.p.iter().map(|x| x * x).sum::<f64>() / a.p.len() as f64;
        assert!((power / 2e-3 - 1.0).abs() < 0.08, "{power}");
        let mut b = Track {
            from: 1.0,
            p: vec![0.0; 1000],
        };
        b.rush(&rng, psd);
        for i in 0..1000 {
            assert!((b.p[i] - a.p[48_000 + i]).abs() < 1e-9);
        }
    }

    /// Bubbles one by one are as loud as the noise that stands for them.
    #[test]
    fn a_swarm_is_as_loud_as_its_bubbles() {
        let air = 4.0 / 3.0 * PI * 1e-9 * 5000.0;
        let swarm = Swarm::new((0.9e-3, 1.1e-3), air, 1.0);
        let mut t = blank(2.0);
        swarm.add(&mut t, &Rng::new(3, 3), |_| 1.0).unwrap();
        let power = t.p.iter().map(|x| x * x).sum::<f64>() / t.p.len() as f64;
        // Energy of a ring: p²/4d.
        let (_, d, p) = bubble(1e-3).unwrap();
        let expected: f64 = swarm
            .classes
            .iter()
            .map(|(a, n)| {
                let (_, d, p) = bubble(*a).unwrap();
                1.12 * n * p * p / (4.0 * d)
            })
            .sum();
        // The gas that is asked for goes into the bubbles.
        let gas: f64 = swarm
            .classes
            .iter()
            .map(|(a, n)| 4.0 / 3.0 * PI * a.powi(3) * n)
            .sum();
        assert!((gas / air - 1.0).abs() < 1e-9);
        assert!((power / expected - 1.0).abs() < 0.15, "{power} {expected}");
        let sum: f64 = (0..4000)
            .map(|k| ring_energy(3260.0, d, p, 10.0 * f64::from(k)) * 10.0)
            .sum();
        assert!((sum / (p * p / (4.0 * d)) - 1.0).abs() < 0.03, "{sum}");
    }

    /// Events do not depend on where one starts, and are as many as asked for.
    #[test]
    fn chances_stay_in_place() {
        let rng = Rng::new(7, 7);
        let list = |a: f64, b: f64| {
            let mut out = Vec::new();
            chances(&rng, 200.0, (a, b), |_| 1.0, |t, _| out.push(t));
            out
        };
        let all = list(0.0, 20.0);
        assert!(
            (all.len() as f64 / 4000.0 - 1.0).abs() < 0.06,
            "{}",
            all.len()
        );
        let late: Vec<f64> = all.iter().copied().filter(|t| *t >= 7.3).collect();
        assert_eq!(late, list(7.3, 20.0));
    }

    /// A long thin steel bar rings as Euler and Bernoulli say: 1 m, 10 mm thick, 5110 m/s: 52.5 Hz.
    #[test]
    fn a_bar_rings_at_its_tone() {
        let b = Body::bar([1.0, 0.03, 0.01], 7850.0, (205e9, 80e9), 1e-3);
        assert!((b.modes[0].0 - 52.5).abs() < 0.5, "{}", b.modes[0].0);
    }

    /// Glass: the thickness times the tone is about 12 to 13 m/s (window glass of 3 mm: 4 kHz).
    #[test]
    fn glass_has_its_coincidence() {
        let f = coincidence(3e-3, 2500.0, 70e9);
        assert!((3800.0..4400.0).contains(&f), "{f}");
    }

    #[test]
    fn the_hump_holds_its_power() {
        let h = hump(2.0, 500.0, 2.0, 2.0);
        let sum: f64 = (0..400_000).map(|i| h(0.5 + f64::from(i))).sum();
        assert!((sum - 2.0).abs() < 0.03, "{sum}");
        assert!(h(500.0) > h(400.0) && h(500.0) > h(600.0));
    }
}
