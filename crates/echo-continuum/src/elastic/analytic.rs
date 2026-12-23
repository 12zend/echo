//! Classical analytic elasticity solutions used as references: Lamé's
//! thick-walled cylinder, Kirsch's circular hole and Inglis' elliptical hole.
//!
//! Terms: PH-04-028, PH-04-001, PH-04-043

use echo_core::units::{Length, Pressure};

use super::material::ElasticError;

/// End condition for the thick-walled cylinder.
///
/// Terms: PH-04-001, PH-04-028
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CylinderEndCondition {
    /// Open ends: axial stress `σ_zz = 0`.
    PlaneStress,
    /// Long closed/constrained cylinder: axial strain `ε_zz = 0` and
    /// `σ_zz = ν (σ_rr + σ_θθ)`.
    PlaneStrain,
}

/// Metric components of the stress field around a circular hole.
///
/// Terms: PH-04-028
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolarStress {
    /// Radial normal stress `σ_rr` (Pa).
    pub radial: Pressure,
    /// Hoop (circumferential) normal stress `σ_θθ` (Pa).
    pub hoop: Pressure,
    /// Shear stress `τ_rθ` (Pa).
    pub shear: Pressure,
}

/// Lamé solution for a thick-walled cylinder under internal and external
/// pressure.
///
/// `σ_rr = A − B/r²`, `σ_θθ = A + B/r²` with
/// `A = (p_i a² − p_o b²)/(b² − a²)`,
/// `B = (p_i − p_o) a² b²/(b² − a²)`.
/// The radial displacement is
/// `u_r = [(1−ν) A r + (1+ν) B/r]/E` for plane stress and
/// `u_r = (1+ν)[(1−2ν) A r + B/r]/E` for plane strain.
///
/// Terms: PH-04-001
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LameCylinder {
    inner_radius: Length,
    outer_radius: Length,
    inner_pressure: Pressure,
    outer_pressure: Pressure,
    young: Pressure,
    poisson: f64,
    end_condition: CylinderEndCondition,
    a_coeff: f64,
    b_coeff: f64,
}

impl LameCylinder {
    /// Creates a Lamé cylinder solution.
    ///
    /// Requires `0 < a < b`, `E > 0`, `ν ∈ (-1, 1/2)`, and finite pressures.
    ///
    /// Terms: PH-04-001
    pub fn new(
        inner_radius: Length,
        outer_radius: Length,
        inner_pressure: Pressure,
        outer_pressure: Pressure,
        young: Pressure,
        poisson: f64,
        end_condition: CylinderEndCondition,
    ) -> Result<Self, ElasticError> {
        let a = inner_radius.value();
        let b = outer_radius.value();
        let e = young.value();
        let pi = inner_pressure.value();
        let po = outer_pressure.value();
        if !(a.is_finite() && b.is_finite() && a > 0.0 && b > a) {
            return Err(ElasticError::InvalidInput(
                "cylinder radii must satisfy 0 < a < b".into(),
            ));
        }
        if !e.is_finite() || e <= 0.0 {
            return Err(ElasticError::InvalidMaterial(
                "Young's modulus must be positive and finite".into(),
            ));
        }
        if !poisson.is_finite() || poisson <= -1.0 || poisson >= 0.5 {
            return Err(ElasticError::InvalidMaterial(
                "Poisson's ratio must lie in (-1, 0.5)".into(),
            ));
        }
        if !pi.is_finite() || !po.is_finite() {
            return Err(ElasticError::InvalidInput(
                "pressures must be finite".into(),
            ));
        }
        let denom = b * b - a * a;
        let a_coeff = (pi * a * a - po * b * b) / denom;
        let b_coeff = (pi - po) * a * a * b * b / denom;
        Ok(Self {
            inner_radius,
            outer_radius,
            inner_pressure,
            outer_pressure,
            young,
            poisson,
            end_condition,
            a_coeff,
            b_coeff,
        })
    }

    /// Inner radius (m).
    ///
    /// Terms: PH-04-001
    pub fn inner_radius(&self) -> Length {
        self.inner_radius
    }

    /// Outer radius (m).
    ///
    /// Terms: PH-04-001
    pub fn outer_radius(&self) -> Length {
        self.outer_radius
    }

    /// Internal pressure (Pa).
    ///
    /// Terms: PH-04-001
    pub fn inner_pressure(&self) -> Pressure {
        self.inner_pressure
    }

    /// External pressure (Pa).
    ///
    /// Terms: PH-04-001
    pub fn outer_pressure(&self) -> Pressure {
        self.outer_pressure
    }

    /// Young's modulus used by the displacement and energy fields (Pa).
    ///
    /// Terms: PH-04-001
    pub fn young(&self) -> Pressure {
        self.young
    }

    /// Poisson's ratio used by the displacement and energy fields.
    ///
    /// Terms: PH-04-043
    pub fn poisson(&self) -> f64 {
        self.poisson
    }

    /// End condition of the cylinder.
    ///
    /// Terms: PH-04-001
    pub fn end_condition(&self) -> CylinderEndCondition {
        self.end_condition
    }

    /// Lamé constant `A` (Pa).
    ///
    /// Terms: PH-04-001
    pub fn a_coefficient(&self) -> Pressure {
        Pressure::new(self.a_coeff)
    }

    /// Lamé constant `B` (Pa m²).
    ///
    /// Terms: PH-04-001
    pub fn b_coefficient(&self) -> f64 {
        self.b_coeff
    }

    fn check_radius(&self, r: Length) -> Result<f64, ElasticError> {
        let rv = r.value();
        let a = self.inner_radius.value();
        let b = self.outer_radius.value();
        if !rv.is_finite() || rv < a * (1.0 - 1e-14) || rv > b * (1.0 + 1e-14) {
            return Err(ElasticError::InvalidInput(format!(
                "radius {rv} lies outside the cylinder wall [{a}, {b}]"
            )));
        }
        Ok(rv)
    }

    /// Radial stress `σ_rr(r)` (Pa).
    ///
    /// Terms: PH-04-001
    pub fn radial_stress(&self, r: Length) -> Result<Pressure, ElasticError> {
        let rv = self.check_radius(r)?;
        Ok(Pressure::new(self.a_coeff - self.b_coeff / (rv * rv)))
    }

    /// Hoop stress `σ_θθ(r)` (Pa).
    ///
    /// Terms: PH-04-001
    pub fn hoop_stress(&self, r: Length) -> Result<Pressure, ElasticError> {
        let rv = self.check_radius(r)?;
        Ok(Pressure::new(self.a_coeff + self.b_coeff / (rv * rv)))
    }

    /// Axial stress `σ_zz(r)` (Pa): zero for plane stress, `ν(σ_rr + σ_θθ)`
    /// for plane strain.
    ///
    /// Terms: PH-04-001, PH-04-043
    pub fn axial_stress(&self, r: Length) -> Result<Pressure, ElasticError> {
        let rv = self.check_radius(r)?;
        match self.end_condition {
            CylinderEndCondition::PlaneStress => Ok(Pressure::new(0.0)),
            CylinderEndCondition::PlaneStrain => {
                let sr = self.a_coeff - self.b_coeff / (rv * rv);
                let st = self.a_coeff + self.b_coeff / (rv * rv);
                Ok(Pressure::new(self.poisson * (sr + st)))
            }
        }
    }

    /// Radial displacement `u_r(r)` (m).
    ///
    /// Terms: PH-04-001
    pub fn radial_displacement(&self, r: Length) -> Result<Length, ElasticError> {
        let rv = self.check_radius(r)?;
        let e = self.young.value();
        let nu = self.poisson;
        let u = match self.end_condition {
            CylinderEndCondition::PlaneStress => {
                ((1.0 - nu) * self.a_coeff * rv + (1.0 + nu) * self.b_coeff / rv) / e
            }
            CylinderEndCondition::PlaneStrain => {
                (1.0 + nu) * ((1.0 - 2.0 * nu) * self.a_coeff * rv + self.b_coeff / rv) / e
            }
        };
        Ok(Length::new(u))
    }

    /// Elastic strain energy per unit axial length (J m⁻¹) in plane stress or
    /// plane strain, integrated over the wall.
    ///
    /// Uses `w = (1/2E)[σ_rr² + σ_θθ² − 2ν σ_rr σ_θθ]` (plane stress) and the
    /// corresponding plane-strain density with `σ_zz = ν(σ_rr + σ_θθ)`.
    ///
    /// Terms: PH-04-001
    pub fn strain_energy_per_length(&self) -> Result<f64, ElasticError> {
        // Integrate analytically using σ_rr = A − B/r², σ_θθ = A + B/r².
        let a = self.inner_radius.value();
        let b = self.outer_radius.value();
        let (ca, cb) = (self.a_coeff, self.b_coeff);
        let e = self.young.value();
        let nu = self.poisson;
        let int_r = 0.5 * (b * b - a * a);
        let int_inv_r = (b / a).ln();
        let int_inv_r3 = 0.5 * (1.0 / (a * a) - 1.0 / (b * b));
        let int_sr2 = ca * ca * int_r - 2.0 * ca * cb * int_inv_r + cb * cb * int_inv_r3;
        let int_st2 = ca * ca * int_r + 2.0 * ca * cb * int_inv_r + cb * cb * int_inv_r3;
        let int_srst = ca * ca * int_r - cb * cb * int_inv_r3;
        let density_integrand = match self.end_condition {
            CylinderEndCondition::PlaneStress => {
                (int_sr2 + int_st2 - 2.0 * nu * int_srst) / (2.0 * e)
            }
            CylinderEndCondition::PlaneStrain => {
                // Plane-strain energy density (ε_z = 0):
                // w = (1+ν)/(2E)[(1−ν)(σr² + σθ²) − 2ν σr σθ].
                (1.0 + nu) / (2.0 * e) * ((1.0 - nu) * (int_sr2 + int_st2) - 2.0 * nu * int_srst)
            }
        };
        // ∫ ... r dr already included through int_r, int_inv_r, int_inv_r3.
        Ok(2.0 * core::f64::consts::PI * density_integrand)
    }
}

/// Kirsch solution: infinite plate with a circular hole of radius `a` under
/// remote uniaxial tension `σ₀` along the x-axis.
///
/// In polar coordinates centred on the hole:
/// ```text
/// σ_rr = σ₀/2 (1 − a²/r²) + σ₀/2 (1 − 4a²/r² + 3a⁴/r⁴) cos 2θ
/// σ_θθ = σ₀/2 (1 + a²/r²) − σ₀/2 (1 + 3a⁴/r⁴) cos 2θ
/// τ_rθ = −σ₀/2 (1 + 2a²/r² − 3a⁴/r⁴) sin 2θ
/// ```
/// At the hole edge `σ_θθ(a, ±π/2) = 3 σ₀`, giving `K_t = 3`.
///
/// Terms: PH-04-028
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KirschHole {
    remote_stress: Pressure,
    hole_radius: Length,
}

impl KirschHole {
    /// Creates a Kirsch solution for a hole radius `a > 0` and remote tension
    /// `σ₀`.
    ///
    /// Terms: PH-04-028
    pub fn new(remote_stress: Pressure, hole_radius: Length) -> Result<Self, ElasticError> {
        let s = remote_stress.value();
        let a = hole_radius.value();
        if !s.is_finite() {
            return Err(ElasticError::InvalidInput(
                "remote stress must be finite".into(),
            ));
        }
        if !a.is_finite() || a <= 0.0 {
            return Err(ElasticError::InvalidInput(
                "hole radius must be positive and finite".into(),
            ));
        }
        Ok(Self {
            remote_stress,
            hole_radius,
        })
    }

    /// Stress concentration factor of the circular hole, `K_t = 3`.
    ///
    /// Terms: PH-04-028
    pub fn stress_concentration(&self) -> f64 {
        3.0
    }

    /// Metric stress components at radius `r ≥ a` and polar angle `θ` measured
    /// from the tensile-loading axis.
    ///
    /// Terms: PH-04-028
    pub fn stress(&self, r: Length, theta: f64) -> Result<PolarStress, ElasticError> {
        let rv = r.value();
        let a = self.hole_radius.value();
        if !rv.is_finite() || rv < a * (1.0 - 1e-14) {
            return Err(ElasticError::InvalidInput(
                "radius must lie outside the hole (r >= a)".into(),
            ));
        }
        if !theta.is_finite() {
            return Err(ElasticError::InvalidInput("angle must be finite".into()));
        }
        let s = self.remote_stress.value();
        let a2 = a * a;
        let r2 = rv * rv;
        let ar2 = a2 / r2;
        let c2 = (2.0 * theta).cos();
        let s2 = (2.0 * theta).sin();
        let radial = 0.5 * s * (1.0 - ar2) + 0.5 * s * (1.0 - 4.0 * ar2 + 3.0 * ar2 * ar2) * c2;
        let hoop = 0.5 * s * (1.0 + ar2) - 0.5 * s * (1.0 + 3.0 * ar2 * ar2) * c2;
        let shear = -0.5 * s * (1.0 + 2.0 * ar2 - 3.0 * ar2 * ar2) * s2;
        Ok(PolarStress {
            radial: Pressure::new(radial),
            hoop: Pressure::new(hoop),
            shear: Pressure::new(shear),
        })
    }

    /// Hoop stress at the hole edge `r = a` as a function of angle.
    ///
    /// Terms: PH-04-028
    pub fn hoop_stress_at_edge(&self, theta: f64) -> Result<Pressure, ElasticError> {
        Ok(self.stress(self.hole_radius, theta)?.hoop)
    }
}

/// Inglis' stress concentration factor for an elliptical hole in an infinite
/// plate: `K_t = 1 + 2a/b`, where `a` is the semi-axis perpendicular to the
/// applied tension and `b` the semi-axis parallel to it.
///
/// With `a = b` this returns `K_t = 3`, matching the circular Kirsch result.
///
/// Terms: PH-04-028
pub fn elliptical_hole_stress_concentration(
    semi_axis_perpendicular: Length,
    semi_axis_parallel: Length,
) -> Result<f64, ElasticError> {
    let a = semi_axis_perpendicular.value();
    let b = semi_axis_parallel.value();
    if !(a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0) {
        return Err(ElasticError::InvalidInput(
            "elliptical hole semi-axes must be positive and finite".into(),
        ));
    }
    Ok(1.0 + 2.0 * a / b)
}
