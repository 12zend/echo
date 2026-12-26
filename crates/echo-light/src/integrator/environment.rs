//! Direction- and wavelength-dependent environment radiance (T-0080): the sky as a table of
//! Stokes components `I`, `Q`, `U` on a grid of elevation, azimuth and wavelength.
//!
//! Directions. `d` is the unit vector from the scene towards the sky point; the light that
//! arrives from it propagates along `−d`. The zenith is `ẑ` (the `zenith` of the map). The
//! azimuth reference `x̂` (the `reference` of the map, perpendicular to `ẑ`) gives azimuth `0`,
//! and `ŷ = ẑ × x̂` gives azimuth `π/2`. The elevation is `asin(d·ẑ)`, in `[−π/2, π/2]`.
//!
//! Polarization frame (ADR-0005 §1). The Stokes components of the sky at `d` are expressed in
//! the frame with propagation `−d` and S1 axis on the meridian `m(d) = ẑ − (ẑ·d) d`, normalized.
//! The meridian lies in the vertical plane through `d` and the zenith, so `S1 > 0` means the
//! light is polarized along the vertical. Directly at the zenith `m` is undefined, and the map
//! takes the azimuth reference `x̂` as the meridian there (|m| < 10⁻⁹). Near the zenith the
//! meridian turns quickly with the azimuth, so the convention is only a choice of basis.
//!
//! Interpolation. The grid holds `I, Q, U` relative to the meridian of each node. A query
//! takes the nodes of its cell (bilinear in elevation and azimuth, linear in wavelength). Each
//! corner is first rotated about the query propagation axis from its own meridian to the
//! query's meridian (the same rotation as [`frame_change`], by `2θ` in `(Q, U)`), and only then
//! blended. Without this step, the blend of `Q` and `U` near the zenith would mix values that
//! refer to different axes. The residual error is the blend of the rotated values and is
//! measured in `tests/environment.rs`.
//!
//! Elevation nodes may repeat. A repeated node at the horizon gives a discontinuity there: a
//! query uses the segment `[e_i, e_{i+1})` that contains it, so the first of two equal nodes
//! applies below the horizon and the second above.
//!
//! Terms: PH-08-024, PH-08-106, PH-08-087

use std::f64::consts::{FRAC_PI_2, TAU};

use echo_core::math::Vec3;
use echo_core::units::{Length, SpectralRadiance};

use crate::polarization::{Frame, Mueller, frame_rotation};

/// Environment radiance as a table of Stokes components `[I, Q, U]` in each direction and at
/// each wavelength. Set on a scene with [`super::Scene::set_environment_map`], it overrides
/// the uniform and spectral environments.
///
/// Terms: PH-08-024, PH-08-106
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentMap {
    zenith: Vec3<f64>,
    reference: Vec3<f64>,
    y_axis: Vec3<f64>,
    /// Wavelength nodes in metres, nondecreasing.
    wavelengths: Vec<f64>,
    /// Elevation nodes in radians, nondecreasing, in `[−π/2, π/2]`. Repeats are allowed.
    elevations: Vec<f64>,
    /// Azimuth nodes in radians, nondecreasing, in `[0, 2π)`. Periodic.
    azimuths: Vec<f64>,
    /// Values `[I, Q, U]` in SI units, indexed by `(λ · n_e + e) · n_a + a`.
    values: Vec<[f64; 3]>,
}

impl EnvironmentMap {
    /// Builds a map from its nodes.
    ///
    /// `values` is indexed by `(λ, elevation, azimuth)` in that order, last index fastest. Each
    /// value is the Stokes triple `[I, Q, U]` relative to the meridian of its node.
    ///
    /// # Panics
    /// Panics if `zenith` or `reference` is zero or they are not orthogonal, if a node list is
    /// empty or not sorted, if an elevation is outside `[−π/2, π/2]`, if an azimuth is outside
    /// `[0, 2π)`, or if `values` has the wrong length.
    ///
    /// Terms: PH-08-024
    pub fn new(
        zenith: Vec3<f64>,
        reference: Vec3<f64>,
        wavelengths: &[Length],
        elevations: &[f64],
        azimuths: &[f64],
        values: &[[SpectralRadiance; 3]],
    ) -> Self {
        assert!(
            zenith.norm() > 0.0 && reference.norm() > 0.0,
            "zenith and reference must be non-zero"
        );
        let z = zenith.normalized();
        let r = reference.normalized();
        assert!(
            z.dot(r).abs() < 1e-9,
            "zenith and reference must be orthogonal"
        );
        assert!(!wavelengths.is_empty(), "at least one wavelength node");
        assert!(!elevations.is_empty(), "at least one elevation node");
        assert!(!azimuths.is_empty(), "at least one azimuth node");
        let wavelengths: Vec<f64> = wavelengths.iter().map(|l| l.value()).collect();
        assert!(
            sorted(&wavelengths),
            "wavelength nodes must be nondecreasing"
        );
        assert!(sorted(elevations), "elevation nodes must be nondecreasing");
        assert!(
            elevations
                .iter()
                .all(|&e| (-FRAC_PI_2..=FRAC_PI_2).contains(&e)),
            "elevation nodes must lie in [-pi/2, pi/2]"
        );
        assert!(sorted(azimuths), "azimuth nodes must be nondecreasing");
        assert!(
            azimuths.iter().all(|&a| (0.0..TAU).contains(&a)),
            "azimuth nodes must lie in [0, 2 pi)"
        );
        assert_eq!(
            values.len(),
            wavelengths.len() * elevations.len() * azimuths.len(),
            "values must cover every node"
        );
        Self {
            zenith: z,
            reference: r,
            y_axis: z.cross(r),
            wavelengths,
            elevations: elevations.to_vec(),
            azimuths: azimuths.to_vec(),
            values: values
                .iter()
                .map(|v| [v[0].value(), v[1].value(), v[2].value()])
                .collect(),
        }
    }

    /// Meridian at sky direction `dir`: the vertical direction perpendicular to `dir`, unit.
    /// At the zenith the azimuth reference is returned (see the module docs).
    ///
    /// Terms: PH-08-024
    pub fn meridian(&self, dir: Vec3<f64>) -> Vec3<f64> {
        let d = dir.normalized();
        let m = self.zenith - d * self.zenith.dot(d);
        if m.norm() < 1e-9 {
            self.reference
        } else {
            m.normalized()
        }
    }

    /// Frame in which the Stokes components of the sky at `dir` are expressed: propagation
    /// `−dir`, S1 axis on the meridian.
    ///
    /// Terms: PH-08-024, PH-08-033
    pub fn stokes_frame(&self, dir: Vec3<f64>) -> Frame {
        let d = dir.normalized();
        Frame::new(-d, self.meridian(d))
    }

    /// Stokes components `[I, Q, U]` of the sky at `dir` and wavelength `lambda`, in the frame of
    /// [`Self::stokes_frame`]. Bilinear in direction and linear in wavelength, clamped outside
    /// the grid.
    ///
    /// Terms: PH-08-024, PH-08-106
    pub fn radiance_stokes(&self, lambda: Length, dir: Vec3<f64>) -> [SpectralRadiance; 3] {
        let d = dir.normalized();
        let (elev, azim) = self.local_angles(d);
        let (e0, e1, te) = bracket(&self.elevations, elev);
        let (a0, a1, ta) = bracket_periodic(&self.azimuths, azim);
        let (l0, l1, tl) = bracket(&self.wavelengths, lambda.value());
        let query = self.meridian(d);
        let mut out = [0.0_f64; 3];
        for (ie, we) in [(e0, 1.0 - te), (e1, te)] {
            for (ia, wa) in [(a0, 1.0 - ta), (a1, ta)] {
                let w = we * wa;
                if w == 0.0 {
                    continue;
                }
                let corner = self.node_direction(self.elevations[ie], self.azimuths[ia]);
                let rot = rotation_mueller(self.meridian(corner), query, d);
                let v0 = self.value(l0, ie, ia);
                let v1 = self.value(l1, ie, ia);
                let blended: [f64; 4] = std::array::from_fn(|k| (1.0 - tl) * v0[k] + tl * v1[k]);
                let rotated = rot.apply_components(&blended);
                for k in 0..3 {
                    out[k] += w * rotated[k];
                }
            }
        }
        out.map(SpectralRadiance::new)
    }

    /// Intensity `I` of the sky at `dir` and wavelength `lambda`.
    ///
    /// Fast scalar path: `I` (`S0`) is invariant under Stokes frame rotations, so no corner
    /// meridian or rotation matrix needs to be computed.
    ///
    /// Terms: PH-08-024
    #[inline]
    pub fn radiance(&self, lambda: Length, dir: Vec3<f64>) -> SpectralRadiance {
        let d = dir.normalized();
        let (elev, azim) = self.local_angles(d);
        let (e0, e1, te) = bracket(&self.elevations, elev);
        let (a0, a1, ta) = bracket_periodic(&self.azimuths, azim);
        let (l0, l1, tl) = bracket(&self.wavelengths, lambda.value());
        let ne = self.elevations.len();
        let na = self.azimuths.len();
        let base0 = l0 * ne;
        let base1 = l1 * ne;
        let mut out = 0.0_f64;
        for (ie, we) in [(e0, 1.0 - te), (e1, te)] {
            for (ia, wa) in [(a0, 1.0 - ta), (a1, ta)] {
                let w = we * wa;
                if w == 0.0 {
                    continue;
                }
                let i0 = self.values[(base0 + ie) * na + ia][0];
                let i1 = self.values[(base1 + ie) * na + ia][0];
                out += w * ((1.0 - tl) * i0 + tl * i1);
            }
        }
        SpectralRadiance::new(out)
    }

    /// Elevation and azimuth of a unit direction.
    #[inline]
    fn local_angles(&self, d: Vec3<f64>) -> (f64, f64) {
        let elev = d.dot(self.zenith).clamp(-1.0, 1.0).asin();
        let azim = d
            .dot(self.y_axis)
            .atan2(d.dot(self.reference))
            .rem_euclid(TAU);
        // `rem_euclid` can return `TAU` for a tiny negative input.
        (elev, if azim >= TAU { 0.0 } else { azim })
    }

    /// Unit direction at elevation `elev` and azimuth `azim`.
    #[inline]
    fn node_direction(&self, elev: f64, azim: f64) -> Vec3<f64> {
        let (sa, ca) = azim.sin_cos();
        let (se, ce) = elev.sin_cos();
        let horizontal = self.reference * ca + self.y_axis * sa;
        horizontal * ce + self.zenith * se
    }

    /// Stored triple at wavelength node `l`, elevation node `e`, azimuth node `a`.
    #[inline]
    fn value(&self, l: usize, e: usize, a: usize) -> [f64; 4] {
        let v = self.values[(l * self.elevations.len() + e) * self.azimuths.len() + a];
        [v[0], v[1], v[2], 0.0]
    }
}

/// Frame rotation Mueller matrix turning reference `from` into `to` about propagation `−dir`,
/// computed algebraically with double-angle identities (no `atan2`/`sin_cos`).
#[inline]
fn rotation_mueller(from: Vec3<f64>, to: Vec3<f64>, dir: Vec3<f64>) -> Mueller {
    let a = from - dir * from.dot(dir);
    let b = to - dir * to.dot(dir);
    if a.norm_sq() == 0.0 || b.norm_sq() == 0.0 {
        return frame_rotation(0.0);
    }
    let s = a.cross(b).dot(-dir);
    let c = a.dot(b);
    let denom = c * c + s * s;
    if denom == 0.0 {
        return frame_rotation(0.0);
    }
    let c2 = (c * c - s * s) / denom;
    let s2 = (2.0 * s * c) / denom;
    Mueller::from_rows([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, c2, s2, 0.0],
        [0.0, -s2, c2, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

fn sorted(v: &[f64]) -> bool {
    v.windows(2).all(|w| w[0] <= w[1])
}

/// Cell of a non-periodic node list containing `x`: `(i, j, t)` with the weight `1 − t` on node
/// `i` and `t` on node `j`. The cell is `[n_i, n_j)` for the largest `i` with `n_i ≤ x`, so a
/// repeated node selects the later segment. Clamped outside the list.
#[inline]
fn bracket(nodes: &[f64], x: f64) -> (usize, usize, f64) {
    let n = nodes.len();
    if n == 1 {
        return (0, 0, 0.0);
    }
    let idx = nodes.partition_point(|&v| v <= x);
    if idx == 0 {
        (0, 0, 0.0)
    } else if idx == n {
        (n - 2, n - 1, 1.0)
    } else {
        let i = idx - 1;
        (i, i + 1, (x - nodes[i]) / (nodes[i + 1] - nodes[i]))
    }
}

/// Cell of a periodic node list in `[0, 2π)` containing `x` in `[0, 2π)`: `(i, j, t)` where
/// `j` may wrap to `0`.
#[inline]
fn bracket_periodic(nodes: &[f64], x: f64) -> (usize, usize, f64) {
    let n = nodes.len();
    if n == 1 {
        return (0, 0, 0.0);
    }
    let span = |last: f64| nodes[0] + TAU - last;
    let idx = nodes.partition_point(|&v| v <= x);
    if idx == 0 {
        let last = nodes[n - 1];
        (n - 1, 0, (x + TAU - last) / span(last))
    } else if idx == n {
        let last = nodes[n - 1];
        (n - 1, 0, (x - last) / span(last))
    } else {
        let i = idx - 1;
        (i, i + 1, (x - nodes[i]) / (nodes[i + 1] - nodes[i]))
    }
}
