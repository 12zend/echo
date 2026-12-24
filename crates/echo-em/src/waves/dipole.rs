//! Fields of a time-harmonic Hertz dipole in free space: the full near, intermediate and
//! far field, and the radiated power.
//!
//! The dipole is along `z`, with complex moment amplitude `p` (time dependence `exp(-i omega t)`).
//! With `k = omega / c`, `r`, and `theta` measured from the dipole axis, the full field is
//! (Jackson, *Classical Electrodynamics*, 3rd ed., Wiley, 1999, section 9.2, sign conventions
//! as written there; the form is re-derived in the tests):
//!
//! `E = (1 / 4 pi eps_0) e^{ikr} { k^2 (n x p) x n / r + [3 n (n . p) - p] (1/r^3 - i k / r^2) }`
//! `H = (c k^2 / 4 pi) e^{ikr} (n x p) (1 - 1/(i k r)) / r`
//!
//! The quasi-static limit `kr -> 0` gives the electrostatic dipole field, and the far field
//! is `E_theta = k^2 p sin(theta) e^{ikr} / (4 pi eps_0 r)`. The time-averaged power through
//! any sphere equals the Larmor power `mu_0 omega^4 p^2 / (12 pi c)`, independent of `r`.
//!
//! Terms: PH-07-026, PH-07-025, PH-07-023

use echo_core::units::{Frequency, Length, Power};

use super::{DipoleMoment, MagneticField, WaveError};
use crate::plasma::ElectricField;
use crate::plasma::constants::{EPSILON_0, MU_0, SPEED_OF_LIGHT};

/// A complex field value with real and imaginary parts in the same unit.
///
/// Terms: PH-07-026
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Phasor<Q> {
    /// Real part.
    pub re: Q,
    /// Imaginary part.
    pub im: Q,
}

/// Field components of the Hertz dipole at one point, in the spherical basis `(r, theta, phi)`.
///
/// Terms: PH-07-026
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DipoleFields {
    /// Radial electric component.
    pub e_r: Phasor<ElectricField>,
    /// Polar electric component.
    pub e_theta: Phasor<ElectricField>,
    /// Azimuthal magnetic component.
    pub h_phi: Phasor<MagneticField>,
}

/// Complex multiplication of `(a_re + i a_im)(b_re + i b_im)`.
fn mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// Evaluates the full Hertz dipole field at distance `r` and angle `theta` for a dipole of
/// amplitude `p` along `z` oscillating at `frequency`.
///
/// # Errors
/// Returns [`WaveError::InvalidConfig`] when `r` or the frequency is not positive.
///
/// Terms: PH-07-026, PH-07-025
pub fn fields(
    p: DipoleMoment,
    frequency: Frequency,
    r: Length,
    theta: f64,
) -> Result<DipoleFields, WaveError> {
    let rr = r.value();
    let omega = 2.0 * std::f64::consts::PI * frequency.value();
    if !(rr > 0.0 && omega > 0.0) {
        return Err(WaveError::InvalidConfig(
            "distance and frequency must be positive",
        ));
    }
    let k = omega / SPEED_OF_LIGHT;
    let pm = p.value();
    let (s, c) = theta.sin_cos();
    let kr = k * rr;
    let phase = (kr.cos(), kr.sin());
    let four_pi = 4.0 * std::f64::consts::PI;
    // (1/r^3 - i k / r^2)
    let g = (1.0 / (rr * rr * rr), -k / (rr * rr));
    // e^{ikr} (1/r^3 - i k/r^2)
    let eg = mul(phase, g);
    // E_r = p cos(theta) 2 e^{ikr} (1/r^3 - ik/r^2) / (4 pi eps0)
    let e_r = (
        2.0 * pm * c * eg.0 / (four_pi * EPSILON_0),
        2.0 * pm * c * eg.1 / (four_pi * EPSILON_0),
    );
    // E_theta = p sin(theta) [ -k^2 e^{ikr} / r + e^{ikr}(1/r^3 - ik/r^2) ] / (4 pi eps0)
    let far = (-k * k / rr, 0.0);
    let et = mul(phase, far);
    let e_theta = (
        pm * s * (et.0 + eg.0) / (four_pi * EPSILON_0),
        pm * s * (et.1 + eg.1) / (four_pi * EPSILON_0),
    );
    // H = (c k^2 / 4 pi) e^{ikr} (n x p)(1 - 1/(ikr)) / r, with n x p = -p sin(theta) phi_hat
    // (for p along z). So H_phi = -(c k^2 p sin(theta) / 4 pi r) e^{ikr} (1 + i/(kr)).
    // The sign matches E_theta above: the radial Poynting flux is then positive.
    let shape = (1.0, 1.0 / kr);
    let hm = mul(phase, shape);
    let h_pref = -SPEED_OF_LIGHT * k * k * pm * s / (four_pi * rr);
    let h_phi = (h_pref * hm.0, h_pref * hm.1);
    Ok(DipoleFields {
        e_r: Phasor {
            re: ElectricField::new(e_r.0),
            im: ElectricField::new(e_r.1),
        },
        e_theta: Phasor {
            re: ElectricField::new(e_theta.0),
            im: ElectricField::new(e_theta.1),
        },
        h_phi: Phasor {
            re: MagneticField::new(h_phi.0),
            im: MagneticField::new(h_phi.1),
        },
    })
}

/// Time-averaged radial power flux `S_r = (1/2) Re(E x H*)_r` at a point, W m^-2.
///
/// Terms: PH-07-023
pub fn radial_flux(f: &DipoleFields) -> f64 {
    // S_r = 1/2 Re(E_theta H_phi^*) for the (r, theta, phi) right-handed frame.
    let (er, ei) = (f.e_theta.re.value(), f.e_theta.im.value());
    let (hr, hi) = (f.h_phi.re.value(), f.h_phi.im.value());
    // E H* = (er + i ei)(hr - i hi)
    0.5 * (er * hr + ei * hi)
}

/// Time-averaged power through a sphere of radius `r`, by quadrature over `theta`.
/// The integral is over `phi` (factor `2 pi`) and `theta` with the weight `sin(theta)`.
/// The quadrature is the composite Simpson rule with `n` intervals (`n` even).
///
/// Terms: PH-07-026
pub fn sphere_power(
    p: DipoleMoment,
    frequency: Frequency,
    r: Length,
    n: usize,
) -> Result<Power, WaveError> {
    if n < 2 || n % 2 != 0 {
        return Err(WaveError::InvalidConfig("n must be even and at least 2"));
    }
    let h = std::f64::consts::PI / n as f64;
    let mut sum = 0.0;
    for m in 0..=n {
        let theta = h * m as f64;
        let f = fields(p, frequency, r, theta)?;
        let w = if m == 0 || m == n {
            1.0
        } else if m % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * radial_flux(&f) * r.value().powi(2) * theta.sin();
    }
    let integral = sum * h / 3.0;
    Ok(Power::new(2.0 * std::f64::consts::PI * integral))
}

/// Larmor power of a Hertz dipole of amplitude `p`, `mu_0 omega^4 p^2 / (12 pi c)`, W.
///
/// Terms: PH-07-026
pub fn larmor_power(p: DipoleMoment, frequency: Frequency) -> Power {
    let omega = 2.0 * std::f64::consts::PI * frequency.value();
    let pm = p.value();
    Power::new(MU_0 * omega.powi(4) * pm * pm / (12.0 * std::f64::consts::PI * SPEED_OF_LIGHT))
}
