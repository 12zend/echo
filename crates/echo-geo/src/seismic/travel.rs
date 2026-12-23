//! Travelling times in horizontally layered media by Snell's law ray tracing:
//! direct waves, reflections and head waves (refraction along an interface).
//!
//! Each layer has a constant velocity for P or S. For a ray with horizontal slowness `p`
//! (Snell's invariant `sin(theta_i) / c_i = p`), the vertical slowness in layer `i` is
//! `q_i = sqrt(1 / c_i^2 - p^2)`. A ray that goes down to a reflector and back up to the
//! surface covers
//!
//! - horizontal distance `X(p) = 2 sum h_i p c_i / sqrt(1 - (p c_i)^2)`
//! - travel time `T(p) = 2 sum h_i q_i`
//!
//! and `p` is found by bisection on `X(p) = offset`. For a refracted (head) wave travelling
//! along the top of layer `k` with `p = 1 / c_k` (when `c_k` exceeds every velocity above it),
//! `T = offset / c_k + 2 sum_{i<k} h_i sqrt(1/c_i^2 - 1/c_k^2)`.
//!
//! The flat-layer ray theory is that of the T1 model of card PH-13-005 (Aki & Richards,
//! 2002; source text not opened, `unverified`; the equations come directly from Snell's law).
//!
//! Terms: PH-13-005, PH-17-024

use echo_core::units::{Density, Length, Time, Velocity};

use crate::seismic::SeismicError;

/// Body-wave type.
///
/// Terms: PH-13-005
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveType {
    /// Compressional (P) wave.
    P,
    /// Shear (S) wave.
    S,
}

/// One horizontal layer with constant P and S velocity and density.
///
/// Terms: PH-13-005
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    /// Layer thickness (m).
    /// Terms: PH-13-005
    pub thickness: Length,
    /// P-wave velocity (m s^-1).
    /// Terms: PH-13-005
    pub vp: Velocity,
    /// S-wave velocity (m s^-1).
    /// Terms: PH-13-005
    pub vs: Velocity,
    /// Density (kg m^-3).
    /// Terms: PH-13-005
    pub rho: Density,
}

impl Layer {
    /// Velocity of `wave` in this layer.
    /// Terms: PH-13-005
    pub fn velocity(&self, wave: WaveType) -> Velocity {
        match wave {
            WaveType::P => self.vp,
            WaveType::S => self.vs,
        }
    }
}

/// A stack of horizontal layers, ordered from the surface downward.
///
/// The travel-time functions only use the layers above the reflector or refractor interface;
/// rays are shot from the surface and received back at the surface.
///
/// Terms: PH-13-005
#[derive(Clone, Debug, PartialEq)]
pub struct LayeredModel {
    layers: Vec<Layer>,
}

impl LayeredModel {
    /// Creates a layered model. Requires at least one layer with positive thickness and
    /// positive velocities and density.
    ///
    /// Terms: PH-13-005
    pub fn new(layers: Vec<Layer>) -> Result<Self, SeismicError> {
        if layers.is_empty() {
            return Err(SeismicError("the layered model has no layers".into()));
        }
        for (i, layer) in layers.iter().enumerate() {
            let h = layer.thickness.value();
            let vp = layer.vp.value();
            let vs = layer.vs.value();
            let rho = layer.rho.value();
            if !(h.is_finite() && h > 0.0) {
                return Err(SeismicError(format!(
                    "layer {i}: thickness must be positive"
                )));
            }
            if !(vp.is_finite() && vp > 0.0 && vs.is_finite() && vs > 0.0) {
                return Err(SeismicError(format!(
                    "layer {i}: velocities must be positive"
                )));
            }
            if !(rho.is_finite() && rho > 0.0) {
                return Err(SeismicError(format!("layer {i}: density must be positive")));
            }
        }
        Ok(Self { layers })
    }

    /// Layers from top to bottom.
    /// Terms: PH-13-005
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// Direct wave along the surface in the top layer: `t = offset / c_0`.
    ///
    /// Terms: PH-13-005
    pub fn direct_time(&self, offset: Length, wave: WaveType) -> Result<Time, SeismicError> {
        let x = offset.value();
        if !(x.is_finite() && x >= 0.0) {
            return Err(SeismicError(
                "offset must be finite and non-negative".into(),
            ));
        }
        let v = self.layers[0].velocity(wave).value();
        Ok(Time::new(x / v))
    }

    /// Travel time of a reflected ray from the surface back to the surface at `offset`, with
    /// the reflection at the bottom of layer `interface - 1` (i.e. `interface` is the index of
    /// the first layer below the reflector, so `1 <= interface <= layers.len()`).
    ///
    /// For a uniform top layer this reduces to the image-source time
    /// `sqrt(offset^2 + (2 h)^2) / c`.
    ///
    /// Terms: PH-13-005
    pub fn reflected_time(
        &self,
        interface: usize,
        offset: Length,
        wave: WaveType,
    ) -> Result<Time, SeismicError> {
        let x = offset.value();
        if !(x.is_finite() && x >= 0.0) {
            return Err(SeismicError(
                "offset must be finite and non-negative".into(),
            ));
        }
        if interface == 0 || interface > self.layers.len() {
            return Err(SeismicError(format!(
                "reflection interface {interface} is outside 1..={}",
                self.layers.len()
            )));
        }
        let above = &self.layers[..interface];
        if x == 0.0 {
            let t: f64 = above
                .iter()
                .map(|l| 2.0 * l.thickness.value() / l.velocity(wave).value())
                .sum();
            return Ok(Time::new(t));
        }
        // The largest velocity above the reflector bounds the ray parameter from above.
        let vmax = above
            .iter()
            .map(|l| l.velocity(wave).value())
            .fold(0.0_f64, f64::max);
        let p_max = 1.0 / vmax;
        let x_of = |p: f64| -> f64 {
            above
                .iter()
                .map(|l| {
                    let v = l.velocity(wave).value();
                    let s = p * v;
                    let denom = (1.0 - s * s).max(1e-30).sqrt();
                    2.0 * l.thickness.value() * s / denom
                })
                .sum()
        };
        let mut lo = 0.0_f64;
        // Stay just inside the branch point so the square root remains finite.
        let mut hi = p_max * (1.0 - 1e-14);
        if x_of(hi) < x {
            return Err(SeismicError(
                "offset exceeds the maximum reachable reflection distance".into(),
            ));
        }
        for _ in 0..120 {
            let mid = 0.5 * (lo + hi);
            if x_of(mid) < x {
                lo = mid;
            } else {
                hi = mid;
            }
            if hi - lo < 1e-15 * p_max.max(1e-30) {
                break;
            }
        }
        let p = 0.5 * (lo + hi);
        let t: f64 = above
            .iter()
            .map(|l| {
                let v = l.velocity(wave).value();
                let s = p * v;
                let cos = (1.0 - s * s).max(0.0).sqrt();
                2.0 * l.thickness.value() / (v * cos)
            })
            .sum();
        Ok(Time::new(t))
    }

    /// Critical distance at which the head wave refracted along the top of layer `refractor`
    /// first exists: `x_c = 2 sum_{i<k} h_i c_i / sqrt(c_k^2 - c_i^2)`.
    ///
    /// Returns an error unless `refractor >= 1` and its velocity is strictly greater than the
    /// velocity of every layer above it.
    ///
    /// Terms: PH-13-005
    pub fn head_wave_critical_distance(
        &self,
        refractor: usize,
        wave: WaveType,
    ) -> Result<Length, SeismicError> {
        self.validate_refractor(refractor, wave)?;
        let vk = self.layers[refractor].velocity(wave).value();
        let xc: f64 = self.layers[..refractor]
            .iter()
            .map(|l| {
                let vi = l.velocity(wave).value();
                2.0 * l.thickness.value() * vi / (vk * vk - vi * vi).sqrt()
            })
            .sum();
        Ok(Length::new(xc))
    }

    fn validate_refractor(&self, refractor: usize, wave: WaveType) -> Result<(), SeismicError> {
        if refractor == 0 || refractor >= self.layers.len() {
            return Err(SeismicError(format!(
                "refractor layer {refractor} is outside 1..{}",
                self.layers.len().saturating_sub(1)
            )));
        }
        let vk = self.layers[refractor].velocity(wave).value();
        for (i, layer) in self.layers[..refractor].iter().enumerate() {
            let vi = layer.velocity(wave).value();
            if vi >= vk {
                return Err(SeismicError(format!(
                    "layer {i} is not slower than the refractor (no head wave)"
                )));
            }
        }
        Ok(())
    }

    /// Head (refracted) wave time along the top of layer `refractor` at surface `offset`.
    ///
    /// `T = offset / c_k + 2 sum_{i<k} h_i sqrt(1/c_i^2 - 1/c_k^2)`. Returns an error if the
    /// refractor is not faster than the overburden, or if `offset` is shorter than the critical
    /// distance.
    ///
    /// Terms: PH-13-005
    pub fn head_wave_time(
        &self,
        refractor: usize,
        offset: Length,
        wave: WaveType,
    ) -> Result<Time, SeismicError> {
        let x = offset.value();
        if !(x.is_finite() && x >= 0.0) {
            return Err(SeismicError(
                "offset must be finite and non-negative".into(),
            ));
        }
        self.validate_refractor(refractor, wave)?;
        let xc = self.head_wave_critical_distance(refractor, wave)?.value();
        if x < xc * (1.0 - 1e-12) {
            return Err(SeismicError(format!(
                "offset {x} m is inside the critical distance {xc} m"
            )));
        }
        let vk = self.layers[refractor].velocity(wave).value();
        let t: f64 = x / vk
            + self.layers[..refractor]
                .iter()
                .map(|l| {
                    let vi = l.velocity(wave).value();
                    2.0 * l.thickness.value() * (1.0 / (vi * vi) - 1.0 / (vk * vk)).max(0.0).sqrt()
                })
                .sum::<f64>();
        Ok(Time::new(t))
    }
}
