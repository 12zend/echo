//! Rigid walls for the granular DEM: planes, vertical cylinders and triangles.
//!
//! Each wall is one-sided in the sense that its normal points into the region
//! where particles are allowed. The contact uses the same Hertz-Mindlin law as
//! particle-particle contacts with the wall material as the second body.
//!
//! Terms: PH-04-023, PH-04-025, PH-04-060

use echo_core::units::Length;

use super::contact::{
    Material, MaterialSi, combined_friction, combined_restitution, combined_rolling_friction,
    effective_modulus, effective_shear_modulus, hertz_force_mag, hertz_tangent_stiffness,
    mindlin_tangential_stiffness, normal_damping_coefficient,
};
use super::math::Vec3;
use super::particle::Particle;

/// Geometry of a rigid wall.
///
/// Terms: PH-04-023
#[derive(Clone, Copy, Debug)]
pub(crate) enum WallKind {
    /// A plane: `normal · (x - point) >= 0` is the allowed half-space.
    Plane { point: Vec3, normal: Vec3 },
    /// A vertical cylinder (axis parallel to y) with a circular cross-section
    /// in the x-z plane.
    Cylinder {
        center_x: f64,
        center_z: f64,
        radius: f64,
        inside: bool,
    },
    /// A one-sided triangular facet; the positive side is given by
    /// `(b - a) x (c - a)`.
    Triangle {
        a: Vec3,
        b: Vec3,
        c: Vec3,
        normal: Vec3,
    },
}

/// A rigid wall with its own contact material.
///
/// Terms: PH-04-023, PH-04-025, PH-04-060
#[derive(Clone, Copy, Debug)]
pub struct Wall {
    pub(crate) kind: WallKind,
    pub(crate) material: MaterialSi,
}

impl Wall {
    /// A plane passing through `point` with the allowed side in direction
    /// `normal` (the vector need not be normalized).
    ///
    /// # Panics
    ///
    /// Panics if `normal` is zero or non-finite.
    ///
    /// Terms: PH-04-023, PH-04-025, PH-04-060
    pub fn plane(point: [Length; 3], normal: [f64; 3], material: Material) -> Self {
        let p = Vec3::from_array(point.map(|x| x.value()));
        let n = Vec3::from_array(normal);
        let len = n.norm();
        assert!(
            len.is_finite() && len > 0.0,
            "wall normal must be non-zero and finite"
        );
        Self {
            kind: WallKind::Plane {
                point: p,
                normal: n / len,
            },
            material: MaterialSi::from_material(&material),
        }
    }

    /// A vertical cylinder (axis along y) confining particles inside
    /// (`distance from axis <= radius`). `center` is the `(x, z)` axis
    /// position.
    ///
    /// Terms: PH-04-025
    pub fn cylinder_inside(center: [Length; 2], radius: Length, material: Material) -> Self {
        let r = radius.value();
        assert!(
            r.is_finite() && r > 0.0,
            "cylinder radius must be positive and finite"
        );
        Self {
            kind: WallKind::Cylinder {
                center_x: center[0].value(),
                center_z: center[1].value(),
                radius: r,
                inside: true,
            },
            material: MaterialSi::from_material(&material),
        }
    }

    /// A vertical cylinder (axis along y) with particles outside it
    /// (`distance from axis >= radius`). `center` is the `(x, z)` axis
    /// position.
    ///
    /// Terms: PH-04-025
    pub fn cylinder_outside(center: [Length; 2], radius: Length, material: Material) -> Self {
        let r = radius.value();
        assert!(
            r.is_finite() && r > 0.0,
            "cylinder radius must be positive and finite"
        );
        Self {
            kind: WallKind::Cylinder {
                center_x: center[0].value(),
                center_z: center[1].value(),
                radius: r,
                inside: false,
            },
            material: MaterialSi::from_material(&material),
        }
    }

    /// A triangular facet with vertices `a`, `b`, `c`; the allowed side is
    /// `(b - a) x (c - a)`.
    ///
    /// # Panics
    ///
    /// Panics if the triangle is degenerate.
    ///
    /// Terms: PH-04-025
    pub fn triangle(a: [Length; 3], b: [Length; 3], c: [Length; 3], material: Material) -> Self {
        let pa = Vec3::from_array(a.map(|x| x.value()));
        let pb = Vec3::from_array(b.map(|x| x.value()));
        let pc = Vec3::from_array(c.map(|x| x.value()));
        let normal = (pb - pa).cross(pc - pa);
        let len = normal.norm();
        assert!(
            len.is_finite() && len > 0.0,
            "triangle must be non-degenerate"
        );
        Self {
            kind: WallKind::Triangle {
                a: pa,
                b: pb,
                c: pc,
                normal: normal / len,
            },
            material: MaterialSi::from_material(&material),
        }
    }
}

/// Signed geometric contact information for a sphere and a wall.
///
/// Terms: PH-04-023
#[derive(Clone, Copy, Debug)]
struct WallGeometry {
    /// Unit normal pointing from the wall into the allowed side.
    normal: Vec3,
    /// Overlap distance `delta > 0`.
    overlap: f64,
}

/// Closest point on triangle `abc` to point `p` (Ericson, *Real-Time
/// Collision Detection*, 2005, §5.1.5).
///
/// Terms: PH-04-025
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Signed distance / overlap between a sphere and a wall.
///
/// Terms: PH-04-023, PH-04-025
fn wall_geometry(wall: &Wall, pos: Vec3, radius: f64) -> Option<WallGeometry> {
    match wall.kind {
        WallKind::Plane { point, normal } => {
            let signed = normal.dot(pos - point);
            let overlap = radius - signed;
            if overlap > 0.0 {
                Some(WallGeometry { normal, overlap })
            } else {
                None
            }
        }
        WallKind::Cylinder {
            center_x,
            center_z,
            radius: wall_radius,
            inside,
        } => {
            let dx = pos.x - center_x;
            let dz = pos.z - center_z;
            let r = (dx * dx + dz * dz).sqrt();
            if inside {
                let overlap = r + radius - wall_radius;
                if overlap > 0.0 {
                    let normal = if r > 1e-15 {
                        Vec3::new(-dx / r, 0.0, -dz / r)
                    } else {
                        Vec3::new(1.0, 0.0, 0.0)
                    };
                    Some(WallGeometry { normal, overlap })
                } else {
                    None
                }
            } else {
                let overlap = wall_radius + radius - r;
                if overlap > 0.0 {
                    let normal = if r > 1e-15 {
                        Vec3::new(dx / r, 0.0, dz / r)
                    } else {
                        Vec3::new(-1.0, 0.0, 0.0)
                    };
                    Some(WallGeometry { normal, overlap })
                } else {
                    None
                }
            }
        }
        WallKind::Triangle { a, b, c, normal } => {
            let cp = closest_point_on_triangle(pos, a, b, c);
            let diff = pos - cp;
            let dist = diff.norm();
            // Determine whether the closest feature is the interior face or an
            // edge/vertex. For the interior face use the face normal directly.
            let on_face_region = {
                let ab = b - a;
                let ac = c - a;
                let ap = cp - a;
                let d1 = ab.dot(ap);
                let d2 = ac.dot(ap);
                let bp = cp - b;
                let d3 = ab.dot(bp);
                let d4 = ac.dot(bp);
                let cpv = cp - c;
                let d5 = ab.dot(cpv);
                let d6 = ac.dot(cpv);
                let vc = d1 * d4 - d3 * d2;
                let vb = d5 * d2 - d1 * d6;
                let va = d3 * d6 - d5 * d4;
                va >= 0.0 && vb >= 0.0 && vc >= 0.0
            };
            if on_face_region {
                let signed = normal.dot(pos - a);
                let overlap = radius - signed;
                if overlap > 0.0 && signed > -radius {
                    Some(WallGeometry { normal, overlap })
                } else {
                    None
                }
            } else if dist < radius && diff.dot(normal) >= 0.0 {
                let overlap = radius - dist;
                let n = if dist > 1e-15 { diff / dist } else { normal };
                Some(WallGeometry { normal: n, overlap })
            } else {
                None
            }
        }
    }
}

/// Returns whether a sphere at `pos` with `radius` geometrically touches the
/// wall (ignoring velocity and force history).
///
/// Terms: PH-04-023
pub(crate) fn wall_touches(wall: &Wall, pos: Vec3, radius: f64) -> bool {
    wall_geometry(wall, pos, radius).is_some()
}

/// Result of a particle-wall contact evaluation.
///
/// Terms: PH-04-023
#[derive(Clone, Copy, Debug)]
pub(crate) struct WallContactResult {
    /// Tangential force on the particle, stored for history.
    pub(crate) ft: Vec3,
    /// Total contact force on the particle from the wall.
    pub(crate) force_on_particle: Vec3,
    /// Torque on the particle about its centre.
    pub(crate) torque_on_particle: Vec3,
}

/// Evaluates the contact between a sphere and a wall.
///
/// `old_ft` is the tangential force stored from the previous step. `dt` is
/// the step size used for the tangential spring update; use zero for the
/// initial force evaluation.
///
/// Terms: PH-04-023, PH-04-025
pub(crate) fn wall_contact(
    wall: &Wall,
    particle: &Particle,
    particle_material: &MaterialSi,
    old_ft: Vec3,
    dt: f64,
) -> Option<WallContactResult> {
    let geometry = wall_geometry(wall, particle.position, particle.radius)?;
    let n = geometry.normal;
    let overlap = geometry.overlap;

    let r_star = particle.radius;
    let m_star = particle.mass;
    let mat_w = &wall.material;
    let e_star = effective_modulus(particle_material, mat_w);
    let g_star = effective_shear_modulus(particle_material, mat_w);
    let restitution = combined_restitution(particle_material, mat_w);

    let f_elastic = hertz_force_mag(e_star, r_star, overlap);
    let k_tangent = hertz_tangent_stiffness(e_star, r_star, overlap);
    let gamma = normal_damping_coefficient(restitution, m_star, k_tangent);

    // Velocity of the material point of the sphere at the contact.
    let v_contact = particle.velocity + particle.angular_velocity.cross(n * (-particle.radius));
    let v_n = v_contact.dot(n);
    let v_t = v_contact - n * v_n;

    let f_n = (f_elastic - gamma * v_n).max(0.0);

    let mut ft = old_ft - n * old_ft.dot(n);
    if dt > 0.0 {
        let k_t = mindlin_tangential_stiffness(g_star, r_star, overlap);
        ft -= v_t * (k_t * dt);
    }
    let mu = combined_friction(particle_material, mat_w);
    let cap = mu * f_n;
    let ft_norm = ft.norm();
    if ft_norm > cap {
        ft = if ft_norm > 0.0 {
            ft * (cap / ft_norm)
        } else {
            Vec3::zero()
        };
    }

    let force_on_particle = n * f_n + ft;
    let mut torque_on_particle = (n * (-particle.radius)).cross(force_on_particle);

    // Rolling resistance on a fixed wall opposes the particle spin.
    let rolling = combined_rolling_friction(particle_material, mat_w);
    if rolling > 0.0 && f_n > 0.0 {
        let omega = particle.angular_velocity;
        let omega_norm = omega.norm();
        if omega_norm > 1e-12 {
            let couple = omega * (rolling * r_star * f_n / omega_norm);
            torque_on_particle -= couple;
        }
    }

    Some(WallContactResult {
        ft,
        force_on_particle,
        torque_on_particle,
    })
}
