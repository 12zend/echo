//! Oregonator: the three-variable well-mixed model of the Belousov–Zhabotinsky (BZ) oscillator.
//!
//! Dimensionless form (Field & Noyes 1974 scaling, as written in card PH-11-032 T1):
//!
//! ```text
//! eps  dx/dt  = q y - x y + x (1 - x)
//! eps2 dy/dt  = -q y - x y + f z
//! dz/dt       = x - z
//! ```
//!
//! `x`, `y`, `z` are dimensionless concentrations, `eps`, `eps2` (`eps'`), `q`, `f` are the
//! mechanism constants. The time variable is dimensionless. The constants are supplied by the
//! caller; this module contains no literature values.
//!
//! Terms: PH-11-032

/// Three-variable Oregonator with dimensionless constants `eps`, `eps2`, `q`, `f`.
///
/// Terms: PH-11-032
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Oregonator {
    /// Time-scale ratio `eps` (dimensionless).
    pub eps: f64,
    /// Time-scale ratio `eps'` (dimensionless, very small: the system is stiff).
    pub eps2: f64,
    /// Rate-constant ratio `q` (dimensionless).
    pub q: f64,
    /// Stoichiometric factor `f` (dimensionless).
    pub f: f64,
}

impl Oregonator {
    /// Right-hand side `d/dt (x, y, z)` at `s = (x, y, z)`.
    ///
    /// Terms: PH-11-032
    pub fn rhs(&self, [x, y, z]: [f64; 3]) -> [f64; 3] {
        [
            (self.q * y - x * y + x * (1.0 - x)) / self.eps,
            (-self.q * y - x * y + self.f * z) / self.eps2,
            x - z,
        ]
    }

    /// One classical fourth-order Runge–Kutta step of dimensionless length `dt`.
    ///
    /// The step is stable only for `dt` of order `eps2` (the fastest rate is `1 / eps2`);
    /// the caller chooses `dt`.
    ///
    /// Terms: PH-11-032
    pub fn rk4_step(&self, s: [f64; 3], dt: f64) -> [f64; 3] {
        let k1 = self.rhs(s);
        let k2 = self.rhs(add_scaled(s, k1, 0.5 * dt));
        let k3 = self.rhs(add_scaled(s, k2, 0.5 * dt));
        let k4 = self.rhs(add_scaled(s, k3, dt));
        let mut out = [0.0; 3];
        for c in 0..3 {
            out[c] = s[c] + dt / 6.0 * (k1[c] + 2.0 * k2[c] + 2.0 * k3[c] + k4[c]);
        }
        out
    }
}

fn add_scaled(s: [f64; 3], k: [f64; 3], h: f64) -> [f64; 3] {
    [s[0] + h * k[0], s[1] + h * k[1], s[2] + h * k[2]]
}
