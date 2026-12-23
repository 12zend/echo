//! Simple solid contacts (plane, sphere, capped cylinder) used by the cloth
//! solver.
//!
//! Contacts are unilateral: a penetrating vertex is projected to the solid
//! boundary and its inward normal velocity is removed. Coulomb friction is
//! applied as a tangential velocity impulse limited by `μ J_n`, where `J_n`
//! is the normal impulse accumulated while resolving the contact in the
//! step. This is a hard-contact impulse model (not a compliant penalty
//! model); the time step must be small enough that tunneling does not occur.
//!
//! Terms: PH-04-063

use echo_core::math::Vec3;
use echo_core::units::Length;

use crate::cloth::ClothError;

/// A convex solid against which the sheet can contact.
///
/// Positions are metres. The cylinder is upright along +z, with its bottom
/// disk centred at `base`, radius `radius`, and height `height`; its solid
/// region includes the top and bottom caps.
///
/// Terms: PH-04-063
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ContactSurface {
    /// Half-space on the positive-normal side of a plane.
    Plane {
        /// A point on the plane, metres.
        point: Vec3<f64>,
        /// Unit normal pointing into the free space, metres (dimensionless
        /// direction).
        normal: Vec3<f64>,
    },
    /// Solid sphere.
    Sphere {
        /// Centre, metres.
        center: Vec3<f64>,
        /// Sphere radius.
        radius: Length,
    },
    /// Upright capped circular cylinder.
    Cylinder {
        /// Centre of the bottom disk, metres.
        base: Vec3<f64>,
        /// Cylinder radius.
        radius: Length,
        /// Cylinder height along +z.
        height: Length,
    },
}

impl ContactSurface {
    /// Creates a plane half-space. `normal` is normalised.
    ///
    /// Terms: PH-04-063
    pub fn plane(point: Vec3<f64>, normal: Vec3<f64>) -> Result<Self, ClothError> {
        let n = normal.norm();
        if !n.is_finite()
            || n <= 0.0
            || !point.x.is_finite()
            || !point.y.is_finite()
            || !point.z.is_finite()
        {
            return Err(ClothError::InvalidContact(
                "plane needs a finite point and non-zero normal".into(),
            ));
        }
        Ok(Self::Plane {
            point,
            normal: normal * (1.0 / n),
        })
    }

    /// Creates a solid sphere.
    ///
    /// Terms: PH-04-063
    pub fn sphere(center: Vec3<f64>, radius: Length) -> Result<Self, ClothError> {
        let r = radius.value();
        if !r.is_finite() || r <= 0.0 {
            return Err(ClothError::InvalidContact(
                "sphere radius must be positive and finite".into(),
            ));
        }
        Ok(Self::Sphere { center, radius })
    }

    /// Creates an upright capped cylinder from its bottom-disk centre.
    ///
    /// Terms: PH-04-063
    pub fn cylinder(base: Vec3<f64>, radius: Length, height: Length) -> Result<Self, ClothError> {
        let r = radius.value();
        let h = height.value();
        if !r.is_finite() || r <= 0.0 || !h.is_finite() || h <= 0.0 {
            return Err(ClothError::InvalidContact(
                "cylinder radius and height must be positive and finite".into(),
            ));
        }
        Ok(Self::Cylinder {
            base,
            radius,
            height,
        })
    }

    /// Penetration depth of a point inside the solid, metres (zero when the
    /// point lies on or outside the surface).
    ///
    /// Terms: PH-04-063
    pub fn penetration(&self, point: Vec3<f64>) -> Length {
        match self.project(point) {
            Some((projected, _)) => Length::new((projected - point).norm()),
            None => Length::new(0.0),
        }
    }

    /// If `p` (metres) lies inside the solid, returns the closest boundary
    /// point and the outward unit normal there.
    pub(crate) fn project(&self, p: Vec3<f64>) -> Option<(Vec3<f64>, Vec3<f64>)> {
        match *self {
            Self::Plane { point, normal } => {
                let n_len = normal.norm();
                if n_len <= 0.0 {
                    return None;
                }
                let n = normal * (1.0 / n_len);
                let d = (p - point).dot(n);
                if d < 0.0 { Some((p - n * d, n)) } else { None }
            }
            Self::Sphere { center, radius } => {
                let r_solid = radius.value();
                let v = p - center;
                let dist = v.norm();
                if dist < r_solid {
                    if dist > 1.0e-15 {
                        let n = v * (1.0 / dist);
                        Some((center + n * r_solid, n))
                    } else {
                        let n = Vec3::new(0.0, 0.0, 1.0);
                        Some((center + n * r_solid, n))
                    }
                } else {
                    None
                }
            }
            Self::Cylinder {
                base,
                radius,
                height,
            } => {
                let r_solid = radius.value();
                let h = height.value();
                let x = p.x - base.x;
                let y = p.y - base.y;
                let z = p.z - base.z;
                let r = (x * x + y * y).sqrt();
                if r > r_solid || z < 0.0 || z > h {
                    return None;
                }
                let d_top = h - z;
                let d_bottom = z;
                let d_side = r_solid - r;
                if d_top <= d_bottom && d_top <= d_side {
                    let n = Vec3::new(0.0, 0.0, 1.0);
                    Some((Vec3::new(p.x, p.y, base.z + h), n))
                } else if d_bottom <= d_side {
                    let n = Vec3::new(0.0, 0.0, -1.0);
                    Some((Vec3::new(p.x, p.y, base.z), n))
                } else {
                    let n_xy = if r > 1.0e-15 {
                        Vec3::new(x / r, y / r, 0.0)
                    } else {
                        Vec3::new(1.0, 0.0, 0.0)
                    };
                    let projected =
                        Vec3::new(base.x + n_xy.x * r_solid, base.y + n_xy.y * r_solid, p.z);
                    Some((projected, n_xy))
                }
            }
        }
    }
}
