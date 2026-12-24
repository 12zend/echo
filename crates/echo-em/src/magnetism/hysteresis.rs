//! Jiles-Atherton magnetic hysteresis.
//!
//! The model follows the phenomenological form of Jiles & Atherton,
//! *J. Magn. Magn. Mater.* 61 (1986) 48-60 (exact printed equations and edition
//! unverified). The anhysteretic magnetization is
//! `M_an(H_e) = M_s L(H_e / a)`, `H_e = H + alpha M`, with Langevin `L`.
//! The irreversible part obeys
//! `dM_irr/dH = (M_an - M_irr) / (k delta - alpha (M_an - M_irr))`,
//! where `delta = sign(dH)`, with `dM_irr/dH = 0` while `delta (M_an - M_irr) < 0`, and the total magnetization is
//! `M = (1 - c) M_irr + c M_an`.
//! Eliminating the implicit `M` dependence gives
//! `dM/dH = [(1-c) A + c f] / (1 - c alpha f)`, `f = (M_s/a) L'(H_e/a)`.
//! With `k = 0` the pinning vanishes and `M = M_an` everywhere (reversible).
//!
//! Terms: PH-07-022

use super::thermal::{langevin, langevin_derivative};
use super::{EnergyDensity, MagneticFieldStrength, MagnetismError, Magnetization};
use super::{nonnegative, positive};
use crate::plasma::constants::MU_0;

/// Parameters of the Jiles-Atherton model.
///
/// Terms: PH-07-022
#[derive(Debug, Clone, Copy)]
pub struct JilesAtherton {
    saturation: Magnetization,
    a: MagneticFieldStrength,
    k: MagneticFieldStrength,
    c: f64,
    alpha: f64,
}

impl JilesAtherton {
    /// Creates a model; requires `M_s > 0`, `a > 0`, `k >= 0`, `0 <= c <= 1`,
    /// finite `alpha`.
    ///
    /// Terms: PH-07-022
    pub fn new(
        saturation: Magnetization,
        a: MagneticFieldStrength,
        k: MagneticFieldStrength,
        c: f64,
        alpha: f64,
    ) -> Result<Self, MagnetismError> {
        if !positive(saturation.value()) || !saturation.value().is_finite() {
            return Err(MagnetismError::InvalidParameter("saturation"));
        }
        if !positive(a.value()) || !a.value().is_finite() {
            return Err(MagnetismError::InvalidParameter("a"));
        }
        if !nonnegative(k.value()) || !k.value().is_finite() {
            return Err(MagnetismError::InvalidParameter("k"));
        }
        if !c.is_finite() || !(0.0..=1.0).contains(&c) {
            return Err(MagnetismError::InvalidParameter("c"));
        }
        if !alpha.is_finite() {
            return Err(MagnetismError::InvalidParameter("alpha"));
        }
        Ok(Self {
            saturation,
            a,
            k,
            c,
            alpha,
        })
    }

    fn solve_reversible(&self, h: f64) -> Result<f64, MagnetismError> {
        // Solve M = M_an(H + alpha M) for M in [-M_s, M_s].
        let ms = self.saturation.value();
        let g =
            |m: f64| self.saturation.value() * langevin((h + self.alpha * m) / self.a.value()) - m;
        let (mut lo, mut hi) = (-ms, ms);
        if g(lo) < 0.0 || g(hi) > 0.0 {
            return Err(MagnetismError::NoConvergence);
        }
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if g(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(0.5 * (lo + hi))
    }

    fn derivatives(
        &self,
        h: f64,
        m: f64,
        m_irr: f64,
        delta: f64,
    ) -> Result<(f64, f64), MagnetismError> {
        let ms = self.saturation.value();
        let a_field = self.a.value();
        let he = h + self.alpha * m;
        let man = ms * langevin(he / a_field);
        let f = ms / a_field * langevin_derivative(he / a_field);
        let numerator = man - m_irr;
        let denom = self.k.value() * delta - self.alpha * numerator;
        if denom.abs() < 1.0e-14 * ms.max(1.0) {
            return Err(MagnetismError::NoConvergence);
        }
        // Pinned walls do not move against the driving field: just after a reversal, while
        // (M_an - M_irr) and dH have opposite signs, the irreversible part stays constant.
        // Without this the equation gives an unphysical negative susceptibility.
        let irreversible = if numerator * delta > 0.0 {
            numerator / denom
        } else {
            0.0
        };
        let dm = ((1.0 - self.c) * irreversible + self.c * f) / (1.0 - self.c * self.alpha * f);
        Ok((dm, irreversible))
    }

    fn integrate_branch(
        &self,
        h_start: f64,
        h_end: f64,
        m_start: f64,
        m_irr_start: f64,
        steps: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, f64, f64), MagnetismError> {
        let dh = (h_end - h_start) / steps as f64;
        let delta = if dh >= 0.0 { 1.0 } else { -1.0 };
        let mut h = h_start;
        let mut m = m_start;
        let mut m_irr = m_irr_start;
        let mut hs = Vec::with_capacity(steps + 1);
        let mut ms = Vec::with_capacity(steps + 1);
        hs.push(h);
        ms.push(m);
        for _ in 0..steps {
            let k1 = self.derivatives(h, m, m_irr, delta)?;
            let k2 = self.derivatives(
                h + 0.5 * dh,
                m + 0.5 * dh * k1.0,
                m_irr + 0.5 * dh * k1.1,
                delta,
            )?;
            let k3 = self.derivatives(
                h + 0.5 * dh,
                m + 0.5 * dh * k2.0,
                m_irr + 0.5 * dh * k2.1,
                delta,
            )?;
            let k4 = self.derivatives(h + dh, m + dh * k3.0, m_irr + dh * k3.1, delta)?;
            m += dh / 6.0 * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0);
            m_irr += dh / 6.0 * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1);
            h += dh;
            hs.push(h);
            ms.push(m);
        }
        Ok((hs, ms, m, m_irr))
    }

    fn reversible_branch(
        &self,
        h_start: f64,
        h_end: f64,
        steps: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), MagnetismError> {
        let mut hs = Vec::with_capacity(steps + 1);
        let mut ms = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let h = h_start + (h_end - h_start) * i as f64 / steps as f64;
            hs.push(h);
            ms.push(self.solve_reversible(h)?);
        }
        Ok((hs, ms))
    }

    /// Sweeps the field for `cycles` full loops (`-H_max -> +H_max -> -H_max`) and
    /// returns the branches of the last cycle.
    ///
    /// The initial state is demagnetized (`M = M_irr = 0` at `-H_max`). RK4 is used
    /// with `points_per_branch` steps per branch; `k = 0` takes the exact reversible
    /// branch `M = M_an(H + alpha M)`.
    ///
    /// Terms: PH-07-022
    pub fn sweep(
        &self,
        h_max: MagneticFieldStrength,
        points_per_branch: usize,
        cycles: usize,
    ) -> Result<HysteresisLoop, MagnetismError> {
        let hmax = h_max.value();
        if !positive(hmax) || !hmax.is_finite() {
            return Err(MagnetismError::InvalidParameter("h_max"));
        }
        if points_per_branch < 2 || cycles == 0 {
            return Err(MagnetismError::InvalidParameter("points or cycles"));
        }
        let steps = points_per_branch - 1;
        if self.k.value() == 0.0 {
            let (asc_h, asc_m) = self.reversible_branch(-hmax, hmax, steps)?;
            let (desc_h, desc_m) = self.reversible_branch(hmax, -hmax, steps)?;
            return Ok(HysteresisLoop::from_raw(asc_h, asc_m, desc_h, desc_m));
        }
        let mut m = 0.0;
        let mut m_irr = 0.0;
        let mut last_up = None;
        let mut last_down = None;
        for _ in 0..cycles {
            let (asc_h, asc_m, m_end, m_irr_end) =
                self.integrate_branch(-hmax, hmax, m, m_irr, steps)?;
            let (desc_h, desc_m, m_back, m_irr_back) =
                self.integrate_branch(hmax, -hmax, m_end, m_irr_end, steps)?;
            m = m_back;
            m_irr = m_irr_back;
            last_up = Some((asc_h, asc_m));
            last_down = Some((desc_h, desc_m));
        }
        let (asc_h, asc_m) = last_up.ok_or(MagnetismError::NoConvergence)?;
        let (desc_h, desc_m) = last_down.ok_or(MagnetismError::NoConvergence)?;
        Ok(HysteresisLoop::from_raw(asc_h, asc_m, desc_h, desc_m))
    }
}

/// One closed hysteresis loop: ascending branch (`-H_max -> +H_max`) followed by
/// the descending branch (`+H_max -> -H_max`).
///
/// Terms: PH-07-022
#[derive(Debug, Clone)]
pub struct HysteresisLoop {
    /// Field on the ascending branch, A m^-1.
    pub ascending_h: Vec<MagneticFieldStrength>,
    /// Magnetization on the ascending branch, A m^-1.
    pub ascending_m: Vec<Magnetization>,
    /// Field on the descending branch, A m^-1.
    pub descending_h: Vec<MagneticFieldStrength>,
    /// Magnetization on the descending branch, A m^-1.
    pub descending_m: Vec<Magnetization>,
}

impl HysteresisLoop {
    fn from_raw(asc_h: Vec<f64>, asc_m: Vec<f64>, desc_h: Vec<f64>, desc_m: Vec<f64>) -> Self {
        Self {
            ascending_h: asc_h.into_iter().map(MagneticFieldStrength::new).collect(),
            ascending_m: asc_m.into_iter().map(Magnetization::new).collect(),
            descending_h: desc_h.into_iter().map(MagneticFieldStrength::new).collect(),
            descending_m: desc_m.into_iter().map(Magnetization::new).collect(),
        }
    }

    /// Trapezoidal loop area `oint H dM`, (A m^-1)^2, positive for a counter-clockwise
    /// `M(H)` loop with the ascending branch below the descending branch.
    ///
    /// Terms: PH-07-022
    pub fn area_h_dm(&self) -> f64 {
        let mut h = Vec::with_capacity(self.ascending_h.len() + self.descending_h.len());
        let mut m = Vec::with_capacity(self.ascending_m.len() + self.descending_m.len());
        for v in &self.ascending_h {
            h.push(v.value());
        }
        for v in &self.ascending_m {
            m.push(v.value());
        }
        for v in &self.descending_h {
            h.push(v.value());
        }
        for v in &self.descending_m {
            m.push(v.value());
        }
        let n = h.len();
        let mut sum = 0.0;
        for i in 0..n {
            let j = (i + 1) % n;
            sum += 0.5 * (h[i] + h[j]) * (m[j] - m[i]);
        }
        sum
    }

    /// Energy dissipated per unit volume per cycle: `mu0 oint H dM = oint H dB`
    /// for a closed loop, J m^-3.
    ///
    /// Terms: PH-07-022
    pub fn loss_density(&self) -> EnergyDensity {
        EnergyDensity::new(MU_0 * self.area_h_dm())
    }

    /// Maximum relative mismatch between the endpoints that should meet in a
    /// periodic loop, divided by `scale` (typically `M_s`).
    ///
    /// Terms: PH-07-022
    pub fn closure_error(&self, scale: f64) -> f64 {
        let mut err = 0.0f64;
        if let (Some(a), Some(b)) = (self.ascending_m.first(), self.descending_m.last()) {
            err = err.max((a.value() - b.value()).abs());
        }
        if let (Some(a), Some(b)) = (self.ascending_m.last(), self.descending_m.first()) {
            err = err.max((a.value() - b.value()).abs());
        }
        err / scale
    }

    /// Remanent magnetization `M_r` (at `H = 0` on the descending branch) and
    /// coercivity magnitude `|H_c|` (where `M = 0` on the descending branch).
    ///
    /// Returns `InvalidParameter` if the sweep does not cross both axes.
    ///
    /// Terms: PH-07-022
    pub fn remanence_and_coercivity(
        &self,
    ) -> Result<(Magnetization, MagneticFieldStrength), MagnetismError> {
        let h = &self.descending_h;
        let m = &self.descending_m;
        if h.len() < 2 {
            return Err(MagnetismError::InvalidParameter("loop"));
        }
        let mut mr = None;
        for i in 0..h.len() - 1 {
            let h0 = h[i].value();
            let h1 = h[i + 1].value();
            if (h0 >= 0.0 && h1 <= 0.0) || (h0 <= 0.0 && h1 >= 0.0) {
                let frac = if h1 == h0 {
                    0.0
                } else {
                    (0.0 - h0) / (h1 - h0)
                };
                let val = m[i].value() + frac * (m[i + 1].value() - m[i].value());
                mr = Some(Magnetization::new(val));
                break;
            }
        }
        let mut hc = None;
        for i in 0..h.len() - 1 {
            let m0 = m[i].value();
            let m1 = m[i + 1].value();
            if (m0 >= 0.0 && m1 <= 0.0) || (m0 <= 0.0 && m1 >= 0.0) {
                let frac = if m1 == m0 {
                    0.0
                } else {
                    (0.0 - m0) / (m1 - m0)
                };
                let val = h[i].value() + frac * (h[i + 1].value() - h[i].value());
                hc = Some(MagneticFieldStrength::new(val.abs()));
                break;
            }
        }
        match (mr, hc) {
            (Some(r), Some(c)) => Ok((r, c)),
            _ => Err(MagnetismError::InvalidParameter("loop does not cross axes")),
        }
    }
}
