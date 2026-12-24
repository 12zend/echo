//! Freak waves: the one-dimensional focusing nonlinear Schrödinger equation (NLS)
//! evolved by Strang splitting and the Rayleigh exceedance distribution
//! (PH-10-025 T0/T1).
//!
//! Card equation: `i A_t - (omega/(8 k^2)) A_xx - (omega k^2/2) |A|^2 A = 0`, focusing.
//! Linear stability of a plane wave `A = a` gives growth
//! `gamma(K) = (omega K^2/(8 k^2)) sqrt(8 k^4 a^2/K^2 - 1)` for `K < 2 sqrt(2) k^2 a`,
//! maximum `gamma = omega (k a)^2 / 2` at `K = 2 k^2 a`.
//!
//! Terms: PH-10-025

/// Linear modulational growth rate of the focusing NLS.
///
/// Terms: PH-10-025
pub fn growth_rate(omega: f64, k: f64, amplitude: f64, modulation_k: f64) -> f64 {
    let kk = modulation_k;
    let inside = 8.0 * k.powi(4) * amplitude.powi(2) / (kk * kk) - 1.0;
    if inside <= 0.0 {
        0.0
    } else {
        omega * kk * kk / (8.0 * k * k) * inside.sqrt()
    }
}

/// Rayleigh exceedance probability `P(H > h) = exp(-2 (h/H_s)^2)`.
///
/// Terms: PH-10-025
pub fn rayleigh_exceedance(height: f64, significant: f64) -> f64 {
    (-2.0 * (height / significant).powi(2)).exp()
}

/// A periodic one-dimensional NLS state on `n` points of length `l` (Fourier split-step).
///
/// Terms: PH-10-025
#[derive(Debug, Clone)]
pub struct NlsState {
    re: Vec<f64>,
    im: Vec<f64>,
    n: usize,
    length: f64,
    k: f64,
    omega: f64,
    nonlinear_scale: f64,
}

impl NlsState {
    /// Creates a state from complex amplitudes (real, imaginary) on `[0, length)`.
    ///
    /// Terms: PH-10-025
    pub fn new(
        re: Vec<f64>,
        im: Vec<f64>,
        length: f64,
        k: f64,
        omega: f64,
        nonlinear_scale: f64,
    ) -> Self {
        let n = re.len();
        Self {
            re,
            im,
            n,
            length,
            k,
            omega,
            nonlinear_scale,
        }
    }

    /// Plane wave with a small cosine modulation `A = a (1 + eps cos(K x))`.
    ///
    /// Terms: PH-10-025
    #[allow(clippy::too_many_arguments)]
    pub fn modulated_plane_wave(
        n: usize,
        length: f64,
        k: f64,
        omega: f64,
        amplitude: f64,
        modulation_k: f64,
        epsilon: f64,
        nonlinear_scale: f64,
    ) -> Self {
        let re = (0..n)
            .map(|i| {
                let x = length * i as f64 / n as f64;
                amplitude * (1.0 + epsilon * (modulation_k * x).cos())
            })
            .collect();
        Self::new(re, vec![0.0; n], length, k, omega, nonlinear_scale)
    }

    fn fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
        let n = re.len();
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let angle = 2.0 * std::f64::consts::PI / len as f64 * if inverse { 1.0 } else { -1.0 };
            for start in (0..n).step_by(len) {
                for m in 0..len / 2 {
                    let wr = (angle * m as f64).cos();
                    let wi = (angle * m as f64).sin();
                    let (ur, ui) = (re[start + m], im[start + m]);
                    let (vr, vi) = (re[start + m + len / 2], im[start + m + len / 2]);
                    let tr = vr * wr - vi * wi;
                    let ti = vr * wi + vi * wr;
                    re[start + m] = ur + tr;
                    im[start + m] = ui + ti;
                    re[start + m + len / 2] = ur - tr;
                    im[start + m + len / 2] = ui - ti;
                }
            }
            len <<= 1;
        }
        if inverse {
            for v in re.iter_mut() {
                *v /= n as f64;
            }
            for v in im.iter_mut() {
                *v /= n as f64;
            }
        }
    }

    /// Advances one Strang-split step of `dt`.
    ///
    /// Terms: PH-10-025
    pub fn step(&mut self, dt: f64) {
        // Nonlinear half step: A -> A exp(i q |A|^2 dt/2).
        let q = 0.5 * self.omega * self.k * self.k * self.nonlinear_scale;
        for i in 0..self.n {
            let phase = -q * (self.re[i] * self.re[i] + self.im[i] * self.im[i]) * 0.5 * dt;
            let (c, s) = (phase.cos(), phase.sin());
            let (r0, i0) = (self.re[i], self.im[i]);
            self.re[i] = r0 * c - i0 * s;
            self.im[i] = r0 * s + i0 * c;
        }
        // Linear full step in Fourier space: A_hat -> A_hat exp(i p K^2 dt), p = omega/(8k^2).
        Self::fft(&mut self.re, &mut self.im, false);
        let p = self.omega / (8.0 * self.k * self.k);
        for (m, (r, i)) in self.re.iter_mut().zip(self.im.iter_mut()).enumerate() {
            let mode = if m <= self.n / 2 {
                m as f64
            } else {
                m as f64 - self.n as f64
            };
            let kk = 2.0 * std::f64::consts::PI * mode / self.length;
            let phase = p * kk * kk * dt;
            let (c, s) = (phase.cos(), phase.sin());
            let (r0, i0) = (*r, *i);
            *r = r0 * c - i0 * s;
            *i = r0 * s + i0 * c;
        }
        Self::fft(&mut self.re, &mut self.im, true);
        // Nonlinear half step.
        for i in 0..self.n {
            let phase = -q * (self.re[i] * self.re[i] + self.im[i] * self.im[i]) * 0.5 * dt;
            let (c, s) = (phase.cos(), phase.sin());
            let (r0, i0) = (self.re[i], self.im[i]);
            self.re[i] = r0 * c - i0 * s;
            self.im[i] = r0 * s + i0 * c;
        }
    }

    /// Envelope magnitude `|A|` at each grid point.
    pub fn magnitude(&self) -> Vec<f64> {
        self.re
            .iter()
            .zip(&self.im)
            .map(|(r, i)| (r * r + i * i).sqrt())
            .collect()
    }

    /// Mean mass `(1/L) integral |A|^2 dx`.
    pub fn norm(&self) -> f64 {
        let sum: f64 = self
            .re
            .iter()
            .zip(&self.im)
            .map(|(r, i)| r * r + i * i)
            .sum();
        sum / self.n as f64
    }
}
