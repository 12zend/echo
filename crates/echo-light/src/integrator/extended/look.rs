//! What a ray sees first that is not a mirror or a window: its colour, direction and distance, without any
//! random number. It guides the removal of grain from pictures.
//!
//! Terms: PH-08-007, PH-08-005, PH-08-008

use echo_core::math::Vec3;
use echo_core::units::Length;

use super::super::path::Frame;
use super::super::scene::Scene;
use super::super::surface::SpectralSurface;
use super::surface::{Backing, Extended};
use crate::geometry::{Ray, offset_ray_origin};

/// Wavelengths that stand for red, green and blue, m.
const RGB: [f64; 3] = [610e-9, 545e-9, 465e-9];

/// First matte surface along a ray.
///
/// Terms: PH-08-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    /// Reflectance in the red, green and blue; 1 when nothing was met.
    pub albedo: [f64; 3],
    /// Unit normal towards the ray, zero when nothing was met.
    pub normal: Vec3<f64>,
    /// Length of the way, m.
    pub distance: f64,
}

/// Follows `ray` through windows and off mirrors to the first other surface.
///
/// Terms: PH-08-007, PH-08-005, PH-08-008
pub fn look(scene: &Scene, mut ray: Ray) -> Look {
    let mut far = 0.0;
    let mut tint = [1.0; 3];
    let rgb = RGB.map(Length::new);
    for _ in 0..10 {
        let Some((hit, i)) = scene.intersect_indexed(&ray) else {
            break;
        };
        far += hit.t;
        let p = &scene.primitives()[i];
        let n = if hit.front_face {
            hit.normal
        } else {
            -hit.normal
        };
        let found = |albedo: [f64; 3], normal: Vec3<f64>| Look {
            albedo: std::array::from_fn(|k| (albedo[k] * tint[k]).clamp(0.0, 1.0)),
            normal,
            distance: far,
        };
        let mirror = ray.dir - n * (2.0 * ray.dir.dot(n));
        let next = match &p.material.surface {
            SpectralSurface::Lambert { albedo } => {
                let map = p.reflectance_factor(hit.point, ray.dir, &rgb);
                let c = std::array::from_fn(|k| albedo.eval(rgb[k]) * map.map_or(1.0, |m| m[k]));
                return found(c, n);
            }
            SpectralSurface::Conductor {
                alpha, n: re, k, ..
            } => {
                let f = rgb.map(|l| {
                    let (n, k) = (re.eval(l), k.eval(l));
                    ((n - 1.0).powi(2) + k * k) / ((n + 1.0).powi(2) + k * k)
                });
                if *alpha > 0.08 {
                    return found(f, n);
                }
                (0..3).for_each(|k| tint[k] *= f[k]);
                mirror
            }
            SpectralSurface::Dielectric { glass, .. } => {
                let e = glass.refractive_index(rgb[1]).unwrap_or(1.5);
                let e = if hit.front_face { 1.0 / e } else { e };
                let c = -ray.dir.dot(n);
                let k = 1.0 - e * e * (1.0 - c * c);
                if k <= 0.0 {
                    mirror
                } else {
                    ray.dir * e + n * (e * c - k.sqrt())
                }
            }
            SpectralSurface::Extended(e) => match &**e {
                Extended::Real(m) => {
                    let place = m.place(&p.shape, hit.point, hit.tag);
                    let smooth = if hit.smooth.dot(hit.normal) > 0.0 {
                        hit.smooth
                    } else {
                        hit.normal
                    };
                    let s = m.normal(&place, smooth, hit.tag, hit.t);
                    return found(
                        m.colour(&place, hit.tag, &rgb),
                        if hit.front_face { s } else { -s },
                    );
                }
                Extended::Coat(c) => return found(rgb.map(|l| c.base.eval(l)), n),
                Extended::Sheet(_) => ray.dir,
                Extended::Film(f) => match f.backing {
                    Backing::Metal { .. } => return found([0.8; 3], n),
                    Backing::Clear { .. } => ray.dir,
                },
                other => {
                    let c = Frame::new(n).to_local(-ray.dir).z;
                    return found(rgb.map(|l| other.reflectance(hit.point, c, l)), n);
                }
            },
        };
        let side = if next.dot(hit.normal) >= 0.0 {
            hit.normal
        } else {
            -hit.normal
        };
        ray = Ray::new(offset_ray_origin(hit.point, side), next.normalized());
    }
    Look {
        albedo: tint,
        normal: Vec3::zero(),
        distance: 1e5 + far,
    }
}
