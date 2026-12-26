//! Lamps of a scene for next-event estimation: glowing surfaces and glowing gas.
//!
//! One light is chosen with a probability that follows its power and its distance, then a point
//! on it. The same density enters the weight of paths that hit the light by chance, so both
//! strategies add up to one.
//!
//! Terms: PH-08-085, PH-08-087

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::units::Length;

use super::super::scene::{PrimitiveShape, Scene};
use super::Draw;
use super::volume::Volume;
use crate::geometry::{Shape, uniform_sphere_direction};

/// Wavelength at which the power of the lamps is compared.
const PROBE_M: f64 = 580e-9;

#[derive(Debug, Clone)]
enum Kind {
    /// Triangles of primitive `.0` with the cumulative share of their areas.
    Mesh(usize, Vec<f64>),
    /// Whole sphere.
    Sphere(usize),
    /// Glowing volume.
    Gas(usize),
}

#[derive(Debug, Clone)]
struct Lamp {
    kind: Kind,
    /// Centre and radius of a sphere around the lamp.
    center: Vec3<f64>,
    radius: f64,
    area: f64,
    power: f64,
}

/// Table of the lamps of a scene.
#[derive(Debug, Clone, Default)]
pub(crate) struct Lights {
    lamps: Vec<Lamp>,
    /// Lamp of each primitive.
    of_primitive: Vec<Option<usize>>,
    of_volume: Vec<Option<usize>>,
}

/// Point on a lamp.
pub(crate) enum LightPoint {
    /// Surface point: primitive, point, normal.
    Surface(usize, Vec3<f64>, Vec3<f64>),
    /// Point in volume `.0`; the caller samples it, the value is the chance of the choice.
    Gas(usize, f64),
}

impl Lights {
    pub(crate) fn new(scene: &Scene) -> Self {
        let mut out = Self::default();
        for (i, p) in scene.primitives().iter().enumerate() {
            let m = &p.material;
            // Parts that are cut away would have to be rejected; such lamps are found by chance.
            let whole = p.clip.is_none() && p.excluded.is_empty() && p.masks.is_empty();
            let radiance = m.peak_emission(Length::new(PROBE_M));
            let lamp = (whole && radiance > 0.0)
                .then_some(())
                .and_then(|()| match &p.shape {
                    PrimitiveShape::Mesh(mesh) => {
                        let t = mesh.mesh();
                        let mut sum = 0.0;
                        let cdf: Vec<f64> = t
                            .triangles
                            .iter()
                            .map(|k| {
                                let [a, b, c] = k.map(|x| t.vertices[x as usize]);
                                sum += 0.5 * (b - a).cross(c - a).norm();
                                sum
                            })
                            .collect();
                        let (lo, hi) = bounds(&t.vertices)?;
                        (sum > 0.0).then(|| Lamp {
                            kind: Kind::Mesh(i, cdf),
                            center: (lo + hi) * 0.5,
                            radius: (hi - lo).norm() * 0.5,
                            area: sum,
                            power: radiance * sum,
                        })
                    }
                    PrimitiveShape::Analytic(Shape::Sphere(s)) => {
                        let area = 4.0 * PI * s.radius * s.radius;
                        Some(Lamp {
                            kind: Kind::Sphere(i),
                            center: s.center,
                            radius: s.radius,
                            area,
                            power: radiance * area,
                        })
                    }
                    // Glowing copies are found by chance.
                    PrimitiveShape::Analytic(_) | PrimitiveShape::Many(_) => None,
                });
            out.of_primitive
                .push(lamp.is_some().then_some(out.lamps.len()));
            out.lamps.extend(lamp);
        }
        for (i, v) in scene.volumes().iter().enumerate() {
            let lamp = (v.is_emissive() && v.power() > 0.0)
                .then(|| v.world_sphere())
                .flatten()
                .map(|(center, radius)| Lamp {
                    kind: Kind::Gas(i),
                    center,
                    radius,
                    area: 0.0,
                    power: v.power() * PI,
                });
            out.of_volume
                .push(lamp.is_some().then_some(out.lamps.len()));
            out.lamps.extend(lamp);
        }
        out
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.lamps.is_empty()
    }

    fn weight(&self, k: usize, from: Vec3<f64>) -> f64 {
        let l = &self.lamps[k];
        let d = l.center - from;
        l.power / d.dot(d).max(l.radius * l.radius).max(1e-12)
    }

    /// Chance that lamp `k` is chosen at `from`.
    fn chance(&self, k: usize, from: Vec3<f64>) -> f64 {
        let total: f64 = (0..self.lamps.len()).map(|j| self.weight(j, from)).sum();
        self.weight(k, from) / total
    }

    pub(crate) fn sample(
        &self,
        scene: &Scene,
        from: Vec3<f64>,
        draw: &mut Draw,
    ) -> Option<LightPoint> {
        let total: f64 = (0..self.lamps.len()).map(|j| self.weight(j, from)).sum();
        let mut u = draw.next() * total;
        let k = (0..self.lamps.len())
            .find(|&j| {
                u -= self.weight(j, from);
                u < 0.0
            })
            .or(self.lamps.len().checked_sub(1))?;
        let lamp = &self.lamps[k];
        let chance = self.weight(k, from) / total;
        match &lamp.kind {
            Kind::Mesh(i, cdf) => {
                let PrimitiveShape::Mesh(mesh) = &scene.primitives()[*i].shape else {
                    return None;
                };
                let t = mesh.mesh();
                let at = draw.next() * lamp.area;
                let j = cdf.partition_point(|&c| c <= at).min(cdf.len() - 1);
                let [a, b, c] = t.triangles[j].map(|x| t.vertices[x as usize]);
                let (r, v) = (draw.next().sqrt(), draw.next());
                let p = a * (1.0 - r) + b * (r * (1.0 - v)) + c * (r * v);
                let n = (b - a).cross(c - a).normalized();
                Some(LightPoint::Surface(*i, p, n))
            }
            Kind::Sphere(i) => {
                let n = uniform_sphere_direction(draw.next(), draw.next());
                let p = lamp.center + n * lamp.radius;
                Some(LightPoint::Surface(*i, p, n))
            }
            Kind::Gas(i) => Some(LightPoint::Gas(*i, chance)),
        }
    }

    /// Density per solid angle at `from` of the point at the distance `r` on primitive `i`.
    pub(crate) fn surface_pdf(&self, i: usize, from: Vec3<f64>, r: f64, cos: f64) -> f64 {
        match self.of_primitive.get(i) {
            Some(Some(k)) if cos > 0.0 => self.chance(*k, from) / self.lamps[*k].area * r * r / cos,
            _ => 0.0,
        }
    }

    /// Chance that volume `i` is chosen at `from`.
    pub(crate) fn gas_chance(&self, i: usize, from: Vec3<f64>) -> f64 {
        match self.of_volume.get(i) {
            Some(Some(k)) => self.chance(*k, from),
            _ => 0.0,
        }
    }
}

fn bounds(points: &[Vec3<f64>]) -> Option<(Vec3<f64>, Vec3<f64>)> {
    let first = *points.first()?;
    Some(points.iter().fold((first, first), |(lo, hi), p| {
        (
            Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z)),
            Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z)),
        )
    }))
}

impl Volume {
    /// Sphere around the box in the world.
    fn world_sphere(&self) -> Option<(Vec3<f64>, f64)> {
        let (b, map) = self.local_box();
        let corners: Option<Vec<_>> = (0..8)
            .map(|c| {
                let s = |bit: usize, lo: f64, hi: f64| if c >> bit & 1 == 1 { hi } else { lo };
                let q = Vec3::new(
                    s(0, b.min.x, b.max.x),
                    s(1, b.min.y, b.max.y),
                    s(2, b.min.z, b.max.z),
                );
                super::volume::solve(&map, q)
            })
            .collect();
        let (lo, hi) = bounds(&corners?)?;
        Some(((lo + hi) * 0.5, (hi - lo).norm() * 0.5))
    }
}
