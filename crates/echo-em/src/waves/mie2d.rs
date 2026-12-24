//! Scattering of a plane wave by an infinite circular cylinder (2D Mie series).
//!
//! Incident wave `exp(i k x)` along `x`, cylinder of radius `a`, relative index `m`
//! (inside `m * k`), `x = k a`. Two polarizations:
//! - `E` parallel to the axis (`E_z`, "TM_z" of this module): `Ez` is continuous and
//!   `dEz/dr / mu` is continuous, with `mu` equal inside and outside.
//! - `H` parallel to the axis (`H_z`, "TE_z"): `Hz` and `(1/eps) dHz/dr` are continuous.
//!
//! Scattering coefficients (Bohren and Huffman, *Absorption and Scattering of Light by Small
//! Particles*, Wiley, 1983, section 8.2; written here with the explicit boundary-value
//! derivation, the forms agree with Bohren and Huffman for `E` and `H` modes):
//!
//! `a_n^E = [m J_n(x) J_n'(m x) - J_n(m x) J_n'(x)] / [J_n(m x) H_n'(x) - m H_n(x) J_n'(m x)]`
//! `a_n^H = [m J_n(m x) J_n'(x) - J_n(x) J_n'(m x)] / [m J_n(m x) H_n'(x) - H_n(x) J_n'(m x)]`
//!
//! The efficiencies per unit length, with `a_{-n} = a_n`, are
//! `Q_sca = (2/x) sum_n |a_n|^2` and `Q_ext = -(2/x) Re sum_n a_n`. The minus sign is the
//! convention of these `a_n` (scattered field `-sum a_n H_n e^{in phi}` against the incident
//! `sum J_n e^{in phi}`). It is fixed by the optical theorem `Q_ext = Q_sca` for a lossless
//! cylinder, which the tests check.
//!
//! The Bessel functions are implemented here (no external crate): `J_n` by Miller's
//! backward recurrence with the normalization `J_0 + 2 sum J_{2k} = 1`, and `Y_0`, `Y_1` by
//! the power series (Abramowitz and Stegun, 9.1.11 and 9.1.13), with `Y_n` from the stable
//! forward recurrence. The Wronskian `J_0 Y_1 - J_1 Y_0 = 2/(pi x)` is checked in the tests.
//!
//! Terms: PH-07-031, PH-07-023

/// A complex number, `re + i im`.
///
/// Terms: PH-07-031
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// Builds `re + i im`.
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Squared modulus.
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    pub fn plus(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    pub fn minus(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    pub fn times(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    pub fn over(self, o: Self) -> Self {
        let d = o.norm_sqr();
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }

    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }
}

/// Euler–Mascheroni constant (CODATA-independent mathematical constant).
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

/// `J_0(x), ..., J_nmax(x)` for real `x >= 0` by Miller's backward recurrence.
pub fn bessel_j_all(nmax: usize, x: f64) -> Vec<f64> {
    assert!(x >= 0.0, "bessel_j_all needs x >= 0");
    if x == 0.0 {
        let mut v = vec![0.0; nmax + 1];
        v[0] = 1.0;
        return v;
    }
    // Start well above both the order and the argument, where the recurrence is stable.
    // Miller's start must exceed the argument by a margin that grows like x^(1/3).
    let mut start = nmax.max(x.ceil() as usize) + (15.0 * x.cbrt()) as usize + 60;
    if start % 2 == 1 {
        start += 1;
    }
    let mut j = vec![0.0f64; start + 2];
    j[start] = 1e-30;
    for k in (1..=start).rev() {
        let next = (2.0 * k as f64 / x) * j[k] - j[k + 1];
        j[k - 1] = next;
        if j[k - 1].abs() > 1e250 {
            for v in j.iter_mut().skip(k - 1) {
                *v *= 1e-250;
            }
        }
    }
    // Normalization: J_0 + 2 sum_{k>=1} J_{2k} = 1.
    let mut norm = j[0];
    let mut k = 2;
    while k <= start {
        norm += 2.0 * j[k];
        k += 2;
    }
    j.truncate(nmax + 1);
    j.iter().map(|v| v / norm).collect()
}

/// `Y_0(x)` and `Y_1(x)` for real `x > 0` by the power series (A&S 9.1.11, 9.1.13).
/// Accurate to about `1e-9` for `x <= 25`.
pub fn bessel_y01(x: f64) -> (f64, f64) {
    assert!(x > 0.0, "bessel_y01 needs x > 0");
    let j = bessel_j_all(1, x);
    let (j0, j1) = (j[0], j[1]);
    let half = x / 2.0;
    let q = half * half;
    let lg = half.ln();
    // Y_0
    let mut hk = 0.0; // H_k
    let mut term = 1.0; // q^k/(k!)^2
    let mut sum0 = 0.0;
    for k in 1..200 {
        term *= q / (k as f64 * k as f64);
        hk += 1.0 / k as f64;
        let t = if k % 2 == 1 { 1.0 } else { -1.0 } * hk * term;
        sum0 += t;
        if term * hk < 1e-18 * sum0.abs().max(1e-300) && k > 5 {
            break;
        }
    }
    let y0 = (2.0 / std::f64::consts::PI) * ((lg + EULER_GAMMA) * j0 + sum0);
    // Y_1 = -2/(pi x) + (2/pi) ln(x/2) J_1 - (1/pi) sum_k (-1)^k (H_k + H_{k+1} - 2 gamma)
    //        (x/2)^{2k+1} / (k! (k+1)!)
    let mut sum1 = 0.0;
    let mut fact = 1.0; // k!
    let mut fact1 = 1.0; // (k+1)!
    let mut pow = half; // (x/2)^{2k+1}
    let mut hk = 0.0; // H_k
    for k in 0..200 {
        if k > 0 {
            fact *= k as f64;
            fact1 *= (k + 1) as f64;
            pow *= q;
            hk += 1.0 / k as f64;
        }
        let hk1 = hk + 1.0 / (k + 1) as f64;
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        let t = sign * (hk + hk1 - 2.0 * EULER_GAMMA) * pow / (fact * fact1);
        sum1 += t;
        if k > 5 && t.abs() < 1e-18 * sum1.abs().max(1e-300) {
            break;
        }
    }
    let y1 = -2.0 / (std::f64::consts::PI * x) + (2.0 / std::f64::consts::PI) * lg * j1
        - sum1 / std::f64::consts::PI;
    (y0, y1)
}

/// `Y_0(x), ..., Y_nmax(x)` for real `x > 0`, by the forward recurrence (stable for Y).
pub fn bessel_y_all(nmax: usize, x: f64) -> Vec<f64> {
    let (y0, y1) = bessel_y01(x);
    let mut y = vec![y0, y1];
    for n in 1..nmax {
        let next = (2.0 * n as f64 / x) * y[n] - y[n - 1];
        y.push(next);
    }
    y.truncate(nmax + 1);
    y
}

/// Hankel function of the first kind `H_n(x) = J_n(x) + i Y_n(x)`, `n` from `0` to `nmax`.
pub fn hankel1_all(nmax: usize, x: f64) -> Vec<Complex> {
    let j = bessel_j_all(nmax, x);
    let y = bessel_y_all(nmax, x);
    j.iter()
        .zip(&y)
        .map(|(&a, &b)| Complex::new(a, b))
        .collect()
}

/// Derivative of `Z_n(x)` from the values `Z_{n-1}` and `Z_{n+1}`: `(Z_{n-1} - Z_{n+1}) / 2`,
/// with `Z_0' = -Z_1`.
fn derivative(n: usize, z_prev: f64, z_next: f64) -> f64 {
    if n == 0 {
        -z_next
    } else {
        0.5 * (z_prev - z_next)
    }
}

/// Polarization of the incident field relative to the cylinder axis.
///
/// Terms: PH-07-031
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CylinderPolarization {
    /// `E` parallel to the axis (`E_z`).
    EParallel,
    /// `H` parallel to the axis (`H_z`).
    HParallel,
}

/// Scattering coefficient `a_n` of a dielectric cylinder with index `m` (inside `m k`) and
/// size parameter `x = k a`, for `n >= 0`. For `m` very large, `E` parallel gives the perfect
/// conductor limit `-J_n(x)/H_n(x)`.
///
/// Terms: PH-07-031
pub fn scattering_coefficient(pol: CylinderPolarization, m: f64, x: f64, n: usize) -> Complex {
    let jo = bessel_j_all(n + 1, x);
    let ji = bessel_j_all(n + 1, m * x);
    let ho = hankel1_all(n + 1, x);
    let dj_out = Complex::new(derivative(n, jo[n.saturating_sub(1)], jo[n + 1]), 0.0);
    let dj_in = derivative(n, ji[n.saturating_sub(1)], ji[n + 1]);
    let dh_out = {
        let re = derivative(n, ho[n.saturating_sub(1)].re, ho[n + 1].re);
        let im = derivative(n, ho[n.saturating_sub(1)].im, ho[n + 1].im);
        Complex::new(re, im)
    };
    let (jn_in, jn_out, hn_out) = (ji[n], jo[n], ho[n]);
    let mm = Complex::new(m, 0.0);
    match pol {
        CylinderPolarization::EParallel => {
            // num = m J_n(x) J_n'(mx) - J_n(mx) J_n'(x)
            let num = Complex::new(m * jn_out * dj_in - jn_in * dj_out.re, 0.0);
            // den = J_n(mx) H_n'(x) - m H_n(x) J_n'(mx)
            let den = Complex::new(jn_in, 0.0)
                .times(dh_out)
                .minus(hn_out.times(mm).scale(dj_in));
            num.over(den)
        }
        CylinderPolarization::HParallel => {
            // num = m J_n(mx) J_n'(x) - J_n(x) J_n'(mx)
            let num =
                Complex::new(m * jn_in * dj_out.re, 0.0).minus(Complex::new(jn_out * dj_in, 0.0));
            // den = m J_n(mx) H_n'(x) - H_n(x) J_n'(mx)
            let den = dh_out.scale(m * jn_in).minus(hn_out.scale(dj_in));
            // The boundary condition J_n'(x) + a H_n'(x) = 0 for a perfect conductor gives
            // a = -J_n'/H_n', so the ratio carries a minus sign to match the E case.
            num.over(den).scale(-1.0)
        }
    }
}

/// Number of Mie terms needed for the size parameter `x` and index `m`.
pub fn mie_order(_m: f64, x: f64) -> usize {
    // The outside Hankel orders set the truncation; coefficients beyond x + 4 x^(1/3) + 10
    // are negligible for the indices used here. The test checks this by a 50 % larger sum.
    // Orders far above x are avoided because Y_n overflows in the forward recurrence.
    (x + 4.0 * x.cbrt() + 10.0).ceil() as usize
}

/// Scattering and extinction efficiencies per unit length (`Q_sca`, `Q_ext`) of a cylinder.
///
/// Terms: PH-07-031
pub fn efficiencies(pol: CylinderPolarization, m: f64, x: f64) -> (f64, f64) {
    let nmax = mie_order(m, x);
    let mut qsca = 0.0;
    let mut qext = 0.0;
    for n in 0..=nmax {
        let a = scattering_coefficient(pol, m, x, n);
        let w = if n == 0 { 1.0 } else { 2.0 };
        qsca += w * a.norm_sqr();
        qext += w * a.re;
    }
    (2.0 / x * qsca, -2.0 / x * qext)
}
