//! Random sound that goes on: noise with a given spectrum, and swarms of short ringing sources.
//!
//! Everything is a function of the clock of the entry: the sound from 1 s on is the later part of the
//! sound from 0 s on.
//!
//! Terms: PH-17-004, PH-17-005

use std::f64::consts::PI;

use echo_core::rng::Rng;

use super::RATE;

/// Discrete Fourier transform with `e^(+iωt)`, in place; the length is a power of two.
pub(super) fn fourier(a: &mut [(f64, f64)]) {
    let n = a.len();
    let shift = usize::BITS - n.trailing_zeros();
    for i in 1..n {
        let j = i.reverse_bits() >> shift;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let turns: Vec<(f64, f64)> = (0..len / 2)
            .map(|k| (2.0 * PI * k as f64 / len as f64).sin_cos())
            .map(|(sin, cos)| (cos, sin))
            .collect();
        for part in a.chunks_exact_mut(len) {
            let (low, high) = part.split_at_mut(len / 2);
            for ((x, y), t) in low.iter_mut().zip(high).zip(&turns) {
                let z = (y.0 * t.0 - y.1 * t.1, y.0 * t.1 + y.1 * t.0);
                (*y, *x) = ((x.0 - z.0, x.1 - z.1), (x.0 + z.0, x.1 + z.1));
            }
        }
        len *= 2;
    }
}

/// Two normal numbers.
fn normal(rng: &Rng, a: u32, b: u32, c: u32) -> (f64, f64) {
    let r = (-2.0 * (1.0 - rng.uniform_f64(a, b, 2 * c)).ln()).sqrt();
    let (sin, cos) = (2.0 * PI * rng.uniform_f64(a, b, 2 * c + 1)).sin_cos();
    (r * cos, r * sin)
}

/// Number of events when `mean` are expected (Poisson).
pub(super) fn poisson(mean: f64, u: f64, normal: f64) -> usize {
    if mean > 50.0 {
        return (mean + mean.sqrt() * normal).round().max(0.0) as usize;
    }
    let (mut n, mut p, mut left) = (0, (-mean).exp(), u);
    while left > p && n < 400 {
        left -= p;
        n += 1;
        p *= mean / n as f64;
    }
    n
}

/// Number of the first sample and count of samples of a stretch of time.
pub(super) fn samples(time: f64, seconds: f64) -> (usize, usize) {
    (
        (time.max(0.0) * RATE).round() as usize,
        (seconds.max(0.0) * RATE).ceil() as usize,
    )
}

/// Gaussian noise with the one-sided spectral density `density(f)` in Pa²/Hz. It is put together from
/// overlapping pieces of `piece` samples, a power of two that also sets the lowest tone.
pub(super) fn noise(
    rng: &Rng,
    key: u32,
    piece: usize,
    density: impl Fn(f64) -> f64,
    time: f64,
    seconds: f64,
) -> Vec<f64> {
    let (first, count) = samples(time, seconds);
    let mut out = vec![0.0; count];
    let step = RATE / piece as f64;
    let size: Vec<f64> = (0..piece / 2)
        .map(|k| match k {
            0 => 0.0,
            _ => (density(k as f64 * step).max(0.0) * step).sqrt(),
        })
        .collect();
    let hop = piece / 2;
    // The piece `n` begins at the sample `(n − 1) hop`.
    for n in first / hop..(first + count).div_ceil(hop) + 1 {
        let mut a = vec![(0.0, 0.0); piece];
        for (k, (v, s)) in a.iter_mut().zip(&size).enumerate() {
            if *s > 0.0 {
                let (x, y) = normal(rng, key, n as u32, k as u32);
                *v = (s * x, s * y);
            }
        }
        fourier(&mut a);
        for (i, v) in a.iter().enumerate() {
            let at = (n * hop + i).wrapping_sub(hop + first);
            if n * hop + i >= hop + first && at < count {
                out[at] += v.0 * (PI * (i as f64 + 0.5) / piece as f64).sin();
            }
        }
    }
    out
}

/// Sources that start to ring at random times, `peak sin(2π hz t) exp(−damping t)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Ring {
    /// Tone, Hz.
    pub hz: f64,
    /// Rate of the decay of the amplitude, 1/s.
    pub damping: f64,
    /// Pressure at one metre, Pa.
    pub peak: f64,
    /// How many start in a second.
    pub rate: f64,
}

impl Ring {
    /// Adds the ring from `start` (samples) on.
    pub(super) fn add(&self, out: &mut [f64], start: f64) {
        let w = 2.0 * PI * self.hz / RATE;
        let d = self.damping / RATE;
        let end = (start + 12.0 / d).min(out.len() as f64);
        // A tone above the band of the samples would come back as a wrong one.
        if self.hz >= 0.5 * RATE || end <= 0.0 {
            return;
        }
        let from = start.ceil().max(0.0) as usize;
        let t = from as f64 - start;
        // Turns and shrinks from sample to sample.
        let mut now = (w * t).sin_cos();
        let size = self.peak * (-d * t).exp();
        now = (now.0 * size, now.1 * size);
        let turn = w.sin_cos();
        let turn = (turn.0 * (-d).exp(), turn.1 * (-d).exp());
        for o in out[..end as usize].iter_mut().skip(from) {
            *o += now.0;
            now = (
                now.0 * turn.1 + now.1 * turn.0,
                now.1 * turn.1 - now.0 * turn.0,
            );
        }
    }

    /// Mean square of the pressure of all together, Pa² (Campbell's theorem).
    pub(super) fn power(&self) -> f64 {
        let (w, d) = (2.0 * PI * self.hz, self.damping);
        self.rate * self.peak * self.peak * w * w / (4.0 * d * (w * w + d * d))
    }

    /// Their one-sided spectral density, Pa²/Hz.
    pub(super) fn density(&self, f: f64) -> f64 {
        let (w0, w, d) = (2.0 * PI * self.hz, 2.0 * PI * f, self.damping);
        let real = d * d + w0 * w0 - w * w;
        2.0 * self.rate * (self.peak * w0).powi(2) / (real * real + (2.0 * d * w).powi(2))
    }
}

/// Above this rate (1/s) the rings of one kind run into each other and become noise.
const DENSE: f64 = 100.0;

/// Sound of many kinds of rings: single ones where they are rare, noise with the same spectrum where
/// they are dense.
pub(super) fn swarm(rng: &Rng, key: u32, kinds: &[Ring], time: f64, seconds: f64) -> Vec<f64> {
    let dense: Vec<&Ring> = kinds
        .iter()
        .filter(|r| r.rate >= DENSE && r.hz < 0.5 * RATE)
        .collect();
    let mut out = if dense.is_empty() {
        vec![0.0; samples(time, seconds).1]
    } else {
        let sum = |f: f64| dense.iter().map(|r| r.density(f)).sum::<f64>();
        noise(rng, key, 4096, sum, time, seconds)
    };
    let first = samples(time, seconds).0 as f64;
    let cell = 0.25;
    for (k, r) in kinds.iter().enumerate().filter(|(_, r)| r.rate < DENSE) {
        let rng = rng.with_stream(0x5000 + k as u32);
        // Rings that began before still sound.
        let from = ((time - 12.0 / r.damping) / cell).floor().max(0.0) as u32;
        for c in from..((time + seconds) / cell).ceil() as u32 {
            let gauss = normal(&rng, key, c, 1).0;
            for n in 0..poisson(r.rate * cell, rng.uniform_f64(key, c, 0), gauss) as u32 {
                let t = (f64::from(c) + rng.uniform_f64(key, c, 10 + n)) * cell;
                r.add(&mut out, t * RATE - first);
            }
        }
    }
    out
}

pub(super) fn single(p: Vec<f64>) -> Vec<f32> {
    p.into_iter().map(|p| p as f32).collect()
}

/// Measures for the tests.
#[cfg(test)]
pub(super) mod measure {
    use super::*;

    pub fn square(p: &[f32]) -> f64 {
        p.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>() / p.len() as f64
    }

    /// Level of a mean square, dB re 20 µPa.
    pub fn decibel(square: f64) -> f64 {
        10.0 * (square / 4e-10).log10()
    }

    /// Mean square of the pressure in the bands between the `edges` (Hz), from pieces of 0.17 s.
    pub fn bands(p: &[f32], edges: &[f64]) -> Vec<f64> {
        let n = 8192;
        let mut out = vec![0.0; edges.len() - 1];
        let pieces = p.len() / n;
        assert!(pieces > 0);
        for part in p.chunks_exact(n) {
            let mut a: Vec<(f64, f64)> = part
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let w = (PI * (i as f64 + 0.5) / n as f64).sin().powi(2);
                    (f64::from(*p) * w, 0.0)
                })
                .collect();
            fourier(&mut a);
            for (k, v) in a[..n / 2].iter().enumerate() {
                let f = k as f64 * RATE / n as f64;
                if let Some(b) = edges.windows(2).position(|e| (e[0]..e[1]).contains(&f)) {
                    // The mean square of the window is 3/8.
                    out[b] += 2.0 * (v.0 * v.0 + v.1 * v.1) / (n as f64).powi(2) / 0.375;
                }
            }
        }
        out.iter().map(|v| v / pieces as f64).collect()
    }

    /// Middle of the third of an octave with the largest pressure, Hz.
    pub fn loudest_third(p: &[f32], from: f64) -> f64 {
        let count = (3.0 * (22_000.0 / from).log2()) as i32;
        let edges: Vec<f64> = (0..=count)
            .map(|k| from * 2f64.powf(f64::from(k) / 3.0))
            .collect();
        let b = bands(p, &edges);
        let k = (0..b.len()).max_by(|&i, &j| b[i].total_cmp(&b[j])).unwrap();
        (edges[k] * edges[k + 1]).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use measure::*;

    /// Flat noise of 1 Pa²/kHz between 1 and 3 kHz has a mean square of 2 Pa², all of it in that band.
    #[test]
    fn noise_has_the_power_of_its_spectrum() {
        let rng = Rng::new(3, 1);
        let s = |f: f64| f64::from((1000.0..3000.0).contains(&f)) * 1e-3;
        let p = single(noise(&rng, 0, 4096, s, 0.0, 6.0));
        assert!((square(&p) / 2.0 - 1.0).abs() < 0.05, "{}", square(&p));
        let b = bands(&p, &[50.0, 950.0, 3050.0, 20_000.0]);
        assert!(b[0] + b[2] < 0.01 * b[1], "{b:?}");
        // Normal numbers: a crest factor of about 4 to 5.
        let top = p.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!((4.0..6.0).contains(&(f64::from(top) / square(&p).sqrt())));
    }

    /// Single rings and the noise that stands for them have the same power: rate × ∫ p² dt.
    #[test]
    fn rare_and_dense_rings_are_equally_loud() {
        for rate in [0.9 * DENSE, 1.1 * DENSE] {
            let r = Ring {
                hz: 2000.0,
                damping: 300.0,
                peak: 0.5,
                rate,
            };
            let p = single(swarm(&Rng::new(1, 1), 0, &[r], 0.0, 20.0));
            let exact = rate * 0.25 / (4.0 * 300.0);
            assert!((square(&p) / exact - 1.0).abs() < 0.1, "{rate}");
            assert!((r.power() / exact - 1.0).abs() < 1e-3);
            assert!((loudest_third(&p, 100.0) / 2000.0 - 1.0).abs() < 0.13);
        }
    }
}
