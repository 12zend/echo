//! Local reaction kinetics `(u, v) -> (f, g)` for two-component reaction–diffusion.
//!
//! All models are dimensionless. Their parameter values are passed in by the caller;
//! the models here carry no physical constants.
//!
//! Terms: PH-19-006, PH-19-007, PH-19-031, PH-11-030

/// Local two-variable kinetics with an analytic Jacobian (used by the linear analysis).
///
/// Terms: PH-11-030
pub trait Kinetics {
    /// Reaction rates `(f, g)` at `s = (u, v)`.
    ///
    /// Terms: PH-11-030
    fn rate(&self, s: [f64; 2]) -> [f64; 2];

    /// Jacobian `[[f_u, f_v], [g_u, g_v]]` at `s`.
    ///
    /// Terms: PH-11-030
    fn jacobian(&self, s: [f64; 2]) -> [[f64; 2]; 2];
}

/// Schnakenberg kinetics: `f = a - u + u^2 v`, `g = b - u^2 v`.
///
/// The homogeneous steady state is `u* = a + b`, `v* = b / (a + b)^2`.
///
/// Terms: PH-19-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Schnakenberg {
    /// Parameter `a` (dimensionless).
    pub a: f64,
    /// Parameter `b` (dimensionless).
    pub b: f64,
}

impl Schnakenberg {
    /// The homogeneous steady state `(u*, v*)`.
    ///
    /// Terms: PH-19-007
    pub fn steady_state(&self) -> [f64; 2] {
        let s = self.a + self.b;
        [s, self.b / (s * s)]
    }
}

impl Kinetics for Schnakenberg {
    fn rate(&self, [u, v]: [f64; 2]) -> [f64; 2] {
        let uuv = u * u * v;
        [self.a - u + uuv, self.b - uuv]
    }

    fn jacobian(&self, [u, v]: [f64; 2]) -> [[f64; 2]; 2] {
        [[-1.0 + 2.0 * u * v, u * u], [-2.0 * u * v, -u * u]]
    }
}

/// Barkley excitable medium: `f = (1/eps) u (1 - u) (u - (v + b)/a)`, `g = u - v`.
///
/// Terms: PH-19-031
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Barkley {
    /// Parameter `a` (dimensionless).
    pub a: f64,
    /// Parameter `b` (dimensionless).
    pub b: f64,
    /// Time-scale ratio `eps` (dimensionless, small for excitable media).
    pub eps: f64,
}

impl Kinetics for Barkley {
    fn rate(&self, [u, v]: [f64; 2]) -> [f64; 2] {
        let w = u - (v + self.b) / self.a;
        [u * (1.0 - u) * w / self.eps, u - v]
    }

    fn jacobian(&self, [u, v]: [f64; 2]) -> [[f64; 2]; 2] {
        let w = u - (v + self.b) / self.a;
        let fu = ((1.0 - 2.0 * u) * w + u * (1.0 - u)) / self.eps;
        let fv = -u * (1.0 - u) / (self.a * self.eps);
        [[fu, fv], [1.0, -1.0]]
    }
}

/// Gray–Scott kinetics: `f = -u v^2 + F (1 - u)`, `g = u v^2 - (F + k) v`.
///
/// Terms: PH-19-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrayScott {
    /// Feed rate `F` (dimensionless).
    pub feed: f64,
    /// Kill rate `k` (dimensionless).
    pub kill: f64,
}

impl Kinetics for GrayScott {
    fn rate(&self, [u, v]: [f64; 2]) -> [f64; 2] {
        let uvv = u * v * v;
        [
            -uvv + self.feed * (1.0 - u),
            uvv - (self.feed + self.kill) * v,
        ]
    }

    fn jacobian(&self, [u, v]: [f64; 2]) -> [[f64; 2]; 2] {
        [
            [-v * v - self.feed, -2.0 * u * v],
            [v * v, 2.0 * u * v - (self.feed + self.kill)],
        ]
    }
}
