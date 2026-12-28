//! Vessels with a liquid in them, for the flows on a table.

use std::f64::consts::PI;

use echo_core::math::Mat3;
use echo_core::units::Length;
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;

use crate::rgb;
use crate::shapes::{Surf, V, v};

/// Index of window glass and of water for all colours: a picture then needs fewer paths, and the fringes of
/// dispersion are left out.
pub(super) const GLASS: f64 = 1.517;
pub(super) const WATER: f64 = 1.333;
/// Glycerol at 20 °C.
pub(super) const GLYCEROL: f64 = 1.473;

/// Face between a body of the index `inside` and what lies on its outer side.
pub(super) fn face(
    inside: f64,
    outside: Option<f64>,
    absorption: impl Fn(Length) -> f64,
) -> Result<Material, String> {
    let glass = |n: f64| Glass::from_function("clear", [0.3, 0.9], move |_| n);
    let m = MediumSpec::new(rgb::sampled(absorption), crate::flat(0.0), 0.0)
        .map_err(|e| format!("{e:?}"))?;
    Ok(Material::surface(SpectralSurface::Dielectric {
        glass: glass(inside),
        alpha: 0.0,
        exterior: outside.map(glass),
        scattering: Scattering::Single,
    })
    .with_interior(m))
}

/// Round glass of the inner radius `inner` and the wall `wall` that stands on `y = 0`, `tall` metres high, with a
/// liquid of the index `n` from the floor `base` up to `level`. Glass and liquid touch.
pub(super) struct Jar {
    pub(super) inner: f64,
    pub(super) wall: f64,
    pub(super) base: f64,
    pub(super) tall: f64,
    pub(super) level: f64,
    pub(super) n: f64,
}

impl Jar {
    /// The same with the middle of its foot at `at`.
    pub(super) fn standing(
        &self,
        at: V,
        absorption: impl Fn(Length) -> f64 + Copy,
    ) -> Result<Vec<Primitive>, String> {
        let to = crate::Placement {
            position: at,
            ..crate::Placement::default()
        };
        Ok(crate::Parts::from(self.build(absorption)?)
            .placed(&to)?
            .primitives)
    }

    pub(super) fn build(
        &self,
        absorption: impl Fn(Length) -> f64 + Copy,
    ) -> Result<Vec<Primitive>, String> {
        let (r, w, k) = (self.inner, self.wall, 128);
        let lip = 0.5 * w;
        let round: Vec<(f64, f64)> = (0..=8)
            .map(|i| {
                let (s, c) = (PI * f64::from(i) / 8.0).sin_cos();
                (r + lip + lip * c, self.tall - lip + lip * s)
            })
            .collect();
        let mut shell = vec![(0.0, 0.0), (r + w - 0.3 * w, 0.0), (r + w, 0.3 * w)];
        shell.extend(round);
        shell.push((r, self.level));
        // Liquid climbs the wall a little: the meniscus of water on clean glass.
        let edge = [(r, self.level), (r - 4e-4, self.level - 9e-4)];
        let rise = (r - 3e-3).max(0.3 * r);
        let top = [
            edge[0],
            edge[1],
            (r - 1.2e-3, self.level - 1.6e-3),
            (rise, self.level - 2.0e-3),
            (0.0, self.level - 2.0e-3),
        ];
        Ok(vec![
            Surf::lathe(&shell, k).round(face(GLASS, None, |_| 0.0)?)?,
            Surf::lathe(&[(0.0, self.base), (r, self.base), (r, self.level)], k).with(face(
                self.n,
                Some(GLASS),
                absorption,
            )?)?,
            Surf::lathe(&top, k).with(face(self.n, None, absorption)?)?,
        ])
    }
}

/// Glass tube from `a` to `b` of the inner radius `r`, filled with a liquid of the index `n`.
pub(super) fn filled_tube(a: V, b: V, r: f64, wall: f64, n: f64) -> Result<Vec<Primitive>, String> {
    let rod = |r: f64| {
        let path: Vec<V> = (0..=40)
            .map(|i| a + (b - a) * (f64::from(i) / 40.0))
            .collect();
        Surf::tube(&path, 72, |_| r)
    };
    let mut inside = rod(r);
    // The ends stay inside of the glass.
    let middle = (a + b) * 0.5;
    inside.map(|p| middle + (p - middle) * (1.0 - 1e-4));
    Ok(vec![
        rod(r + wall).round(face(GLASS, None, |_| 0.0)?)?,
        inside.round(face(n, Some(GLASS), |_| 0.0)?)?,
    ])
}

/// Rotation by `angle` about `y`.
pub(super) fn about_y(angle: f64) -> Mat3<f64> {
    let (s, c) = angle.sin_cos();
    Mat3::from_rows([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
}

/// Ball of the radius `r` around `c`.
pub(super) fn ball(c: V, r: f64, fine: usize) -> Surf {
    let mut s = Surf::lathe(
        &(0..=fine)
            .map(|i| {
                let (s, c) = (PI * (i as f64 / fine as f64 - 0.5)).sin_cos();
                (if i % fine == 0 { 0.0 } else { r * c }, r * s)
            })
            .collect::<Vec<_>>(),
        2 * fine,
    );
    s.map(|p| p + c);
    s
}

/// Values on a grid in the plane, to be filled by scattered points and read back smoothly.
pub(super) struct Plane {
    pub(super) lo: [f64; 2],
    pub(super) h: f64,
    pub(super) n: [usize; 2],
    pub(super) values: Vec<f64>,
}

impl Plane {
    pub(super) fn new(lo: [f64; 2], hi: [f64; 2], h: f64) -> Self {
        let n = [0, 1].map(|k| ((hi[k] - lo[k]) / h).ceil() as usize + 2);
        Self {
            lo,
            h,
            n,
            values: vec![0.0; n[0] * n[1]],
        }
    }

    /// Cell and shares of the four corners around a place.
    fn corners(&self, x: f64, y: f64) -> Option<[(usize, f64); 4]> {
        let (a, b) = ((x - self.lo[0]) / self.h, (y - self.lo[1]) / self.h);
        if a < 0.0 || b < 0.0 {
            return None;
        }
        let (i, j) = (a as usize, b as usize);
        if i + 1 >= self.n[0] || j + 1 >= self.n[1] {
            return None;
        }
        let (s, t) = (a - i as f64, b - j as f64);
        let k = j * self.n[0] + i;
        Some([
            (k, (1.0 - s) * (1.0 - t)),
            (k + 1, s * (1.0 - t)),
            (k + self.n[0], (1.0 - s) * t),
            (k + self.n[0] + 1, s * t),
        ])
    }

    pub(super) fn splat(&mut self, x: f64, y: f64, amount: f64) {
        for (k, w) in self.corners(x, y).into_iter().flatten() {
            self.values[k] += amount * w;
        }
    }

    pub(super) fn at(&self, x: f64, y: f64) -> f64 {
        self.corners(x, y)
            .map_or(0.0, |c| c.iter().map(|(k, w)| self.values[*k] * w).sum())
    }
}

/// Box of planks, cards and the like with its edges cut.
pub(super) fn slab(lo: [f64; 3], hi: [f64; 3], cut: f64) -> Surf {
    Surf::block(v(lo[0], lo[1], lo[2]), v(hi[0], hi[1], hi[2]), cut)
}

/// The surface with its front towards `to`, by the first of its triangles that shows a side.
pub(super) fn facing(mut s: Surf, to: V) -> Surf {
    let front = s.t.iter().find_map(|t| {
        let [a, b, c] = t.map(|i| s.v[i as usize]);
        let n = (b - a).cross(c - a);
        let along = n.dot(to);
        (n.norm() > 1e-18 && along.abs() > 0.3 * n.norm()).then_some(along > 0.0)
    });
    if front == Some(false) {
        s.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    s
}

/// Soft box, some 20 000 cd/m² bright: light finds its way into a full glass only from something large and
/// bright.
pub(super) fn soft_box(lo: [f64; 3], hi: [f64; 3]) -> Result<Primitive, String> {
    let light = crate::rgb::sampled(|l| 2e8 * crate::rgb::d65(l) / 100.0);
    slab(lo, hi, 0.001).with(
        echo_light::integrator::Material::lambertian(crate::flat(0.8))
            .with_emission_spectrum(light),
    )
}

/// The same on the left of the eye, out of the picture.
pub(super) fn side_light() -> Result<Primitive, String> {
    soft_box([-0.50, 0.10, 0.10], [-0.49, 0.60, 0.70])
}
