//! Real-ray trace through a sequential spherical lens.
//!
//! Each surface is intersected with the ray. The root on the vertex side of the
//! sphere is used. A hit outside the semi-aperture blocks the ray (vignetting).
//! Refraction uses the vector form of Snell's law. Total internal reflection
//! ends the trace.
//!
//! Terms: PH-08-041, PH-08-042, PH-08-047

use echo_core::units::Length;

use super::Lens;

/// Ray in lens coordinates: origin and unit direction.
///
/// Terms: PH-08-041
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    /// Origin (position).
    pub origin: [Length<f64>; 3],
    /// Direction (dimensionless). Normalized internally.
    pub direction: [f64; 3],
}

/// Result of tracing a ray through a lens.
///
/// Terms: PH-08-041
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TraceOutcome {
    /// The ray left the last surface. The origin is the hit point on that surface.
    Transmitted(Ray),
    /// No forward intersection with the given surface.
    Missed {
        /// Index of the surface where the ray was lost.
        surface: usize,
    },
    /// The ray hit the given surface outside its semi-aperture.
    Blocked {
        /// Index of the surface that clipped the ray.
        surface: usize,
    },
    /// Total internal reflection at the given surface.
    TotalInternalReflection {
        /// Index of the surface where the reflection occurred.
        surface: usize,
    },
}

/// Ray parameter below which an intersection counts as the current point.
const EPS: f64 = 1.0e-12;

impl Lens {
    /// Traces `ray` through the lens. `indices` comes from
    /// [`Lens::refractive_indices`] at the ray's wavelength.
    ///
    /// Terms: PH-08-041, PH-08-042
    pub fn trace(&self, ray: &Ray, indices: &[f64]) -> TraceOutcome {
        assert_eq!(
            indices.len(),
            self.surfaces().len() + 1,
            "one refractive index per medium is required"
        );
        let mut p = ray.origin.map(|l| l.value());
        let mut d = normalize(ray.direction);
        let mut z_vertex = 0.0_f64;

        for (i, s) in self.surfaces().iter().enumerate() {
            let r = s.radius.value();
            let (hit, mut normal) = if r == 0.0 {
                if d[2].abs() < 1.0e-300 {
                    return TraceOutcome::Missed { surface: i };
                }
                let t = (z_vertex - p[2]) / d[2];
                if t <= EPS {
                    return TraceOutcome::Missed { surface: i };
                }
                (add(p, scale(d, t)), [0.0, 0.0, 1.0])
            } else {
                let centre = [0.0, 0.0, z_vertex + r];
                let oc = sub(p, centre);
                // The direction is unit, so the quadratic has a = 1.
                let b = 2.0 * dot(d, oc);
                let c = dot(oc, oc) - r * r;
                let disc = b * b - 4.0 * c;
                if disc < 0.0 {
                    return TraceOutcome::Missed { surface: i };
                }
                let sq = disc.sqrt();
                let roots = [0.5 * (-b - sq), 0.5 * (-b + sq)];
                // Pick the nearest forward root on the vertex side of the sphere.
                // The vertex side has sign(z - z_c) = -sign(R).
                let found = roots.iter().find_map(|&t| {
                    if t <= EPS {
                        return None;
                    }
                    let h = add(p, scale(d, t));
                    ((h[2] - centre[2]) * r <= 0.0).then_some(h)
                });
                match found {
                    None => return TraceOutcome::Missed { surface: i },
                    Some(h) => (h, scale(sub(h, centre), 1.0 / r.abs())),
                }
            };

            // Normal faces the incoming ray.
            if dot(normal, d) > 0.0 {
                normal = scale(normal, -1.0);
            }

            let a = s.semi_aperture.value();
            if hit[0] * hit[0] + hit[1] * hit[1] > a * a {
                return TraceOutcome::Blocked { surface: i };
            }

            // Vector Snell law. `cos_i = -n . d` with `n . d < 0`.
            let eta = indices[i] / indices[i + 1];
            let cos_i = -dot(normal, d);
            let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
            if k < 0.0 {
                return TraceOutcome::TotalInternalReflection { surface: i };
            }
            let cos_t = k.sqrt();
            d = normalize(add(scale(d, eta), scale(normal, eta * cos_i - cos_t)));
            p = hit;
            z_vertex += s.thickness.value();
        }

        TraceOutcome::Transmitted(Ray {
            origin: p.map(Length::new),
            direction: d,
        })
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn normalize(a: [f64; 3]) -> [f64; 3] {
    scale(a, 1.0 / dot(a, a).sqrt())
}
