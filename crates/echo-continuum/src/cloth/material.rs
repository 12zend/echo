//! Orthotropic plane-stress sheet material.
//!
//! The membrane constitutive law is the plane-stress orthotropic law with
//! engineering constants `E1` (warp), `E2` (weft), `ν12` and `G12`:
//!
//! ```text
//! S = [ 1/E1   -ν12/E1   0    ]
//!     [-ν12/E1  1/E2      0    ]
//!     [ 0        0        1/G12]
//! ```
//!
//! and `Q = S^-1`. The reciprocal Poisson ratio is `ν21 = ν12 E2 / E1`.
//! The bending rigidity `D` is an explicit physical input in N·m (plate
//! bending rigidity per unit width, e.g. `E t^3 / (12 (1 - ν^2))` for an
//! isotropic plate, PH-04-063 §2 T1). It is not inferred from the membrane
//! constants unless the caller chooses the `isotropic_from_section` helper.
//!
//! Terms: PH-04-062, PH-04-063

use echo_core::units::{Dim, Dimensionless, Energy, Length, Pressure, Quantity};
use typenum::consts::{N2, P1, Z0};

use crate::cloth::ClothError;

/// Plate bending rigidity per unit width, N·m (same dimension as energy).
///
/// Terms: PH-04-063
pub type BendingRigidity<T = f64> = Energy<T>;

/// Areal mass density, kg m^-2.
///
/// Terms: PH-04-063
pub type ArealDensity<T = f64> = Quantity<Dim<N2, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Membrane tension per unit width, N m^-1 (kg s^-2).
///
/// Terms: PH-04-062
pub type LineTension<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Orthotropic thin-sheet material.
///
/// Terms: PH-04-062, PH-04-063
#[derive(Debug, Clone, PartialEq)]
pub struct SheetMaterial {
    pub(crate) e1: f64,
    pub(crate) e2: f64,
    pub(crate) g12: f64,
    pub(crate) nu12: f64,
    pub(crate) thickness: f64,
    pub(crate) areal_density: f64,
    pub(crate) bending_rigidity: f64,
    pub(crate) bending_poisson: f64,
    /// Angle of the warp direction from the mesh x axis, radians.
    pub(crate) warp_angle: f64,
    // Plane-stress stiffness components in material axes.
    pub(crate) q11: f64,
    pub(crate) q22: f64,
    pub(crate) q12: f64,
    pub(crate) q66: f64,
}

impl SheetMaterial {
    /// Creates an orthotropic sheet material.
    ///
    /// `warp_modulus` is `E1`, `weft_modulus` is `E2`, `shear_modulus` is
    /// `G12`, `poisson` is the major Poisson ratio `ν12`, `thickness` is the
    /// sheet thickness, `areal_density` is kg m^-2, and `bending_rigidity` is
    /// the plate bending rigidity `D` in N·m.
    ///
    /// Terms: PH-04-062, PH-04-063
    pub fn orthotropic(
        warp_modulus: Pressure,
        weft_modulus: Pressure,
        shear_modulus: Pressure,
        poisson: Dimensionless,
        thickness: Length,
        areal_density: ArealDensity,
        bending_rigidity: BendingRigidity,
    ) -> Result<Self, ClothError> {
        let e1 = warp_modulus.value();
        let e2 = weft_modulus.value();
        let g12 = shear_modulus.value();
        let nu12 = poisson.value();
        let t = thickness.value();
        let rho_a = areal_density.value();
        let d = bending_rigidity.value();
        let positive = [e1, e2, g12, t, rho_a, d];
        if positive.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(ClothError::InvalidMaterial(
                "moduli, thickness, areal density and bending rigidity must be positive and finite"
                    .into(),
            ));
        }
        if !nu12.is_finite() {
            return Err(ClothError::InvalidMaterial(
                "Poisson ratio must be finite".into(),
            ));
        }
        let nu21 = nu12 * e2 / e1;
        let denom = 1.0 - nu12 * nu21;
        if denom <= 0.0 {
            return Err(ClothError::InvalidMaterial(
                "1 - nu12*nu21 must be positive (plane-stress stability)".into(),
            ));
        }
        let q11 = e1 / denom;
        let q22 = e2 / denom;
        let q12 = nu12 * e2 / denom;
        let q66 = g12;
        Ok(Self {
            e1,
            e2,
            g12,
            nu12,
            thickness: t,
            areal_density: rho_a,
            bending_rigidity: d,
            bending_poisson: nu12,
            warp_angle: 0.0,
            q11,
            q22,
            q12,
            q66,
        })
    }

    /// Creates an isotropic sheet material from Young's modulus and Poisson
    /// ratio (`G = E / (2 (1 + ν))`).
    ///
    /// Terms: PH-04-062
    pub fn isotropic(
        young_modulus: Pressure,
        poisson: Dimensionless,
        thickness: Length,
        areal_density: ArealDensity,
        bending_rigidity: BendingRigidity,
    ) -> Result<Self, ClothError> {
        let e = young_modulus.value();
        let nu = poisson.value();
        if !e.is_finite() || e <= 0.0 {
            return Err(ClothError::InvalidMaterial(
                "Young's modulus must be positive and finite".into(),
            ));
        }
        if !(nu > -1.0 && nu < 1.0) {
            return Err(ClothError::InvalidMaterial(
                "isotropic Poisson ratio must lie in (-1, 1)".into(),
            ));
        }
        let g = e / (2.0 * (1.0 + nu));
        Self::orthotropic(
            young_modulus,
            young_modulus,
            Pressure::new(g),
            poisson,
            thickness,
            areal_density,
            bending_rigidity,
        )
    }

    /// Creates an isotropic sheet material and derives its plate bending
    /// rigidity from `D = E t^3 / (12 (1 - ν^2))` (plate bending theory,
    /// PH-04-063 §2 T1).
    ///
    /// Terms: PH-04-063
    pub fn isotropic_from_section(
        young_modulus: Pressure,
        poisson: Dimensionless,
        thickness: Length,
        areal_density: ArealDensity,
    ) -> Result<Self, ClothError> {
        let e = young_modulus.value();
        let nu = poisson.value();
        let t = thickness.value();
        if !e.is_finite() || e <= 0.0 || !t.is_finite() || t <= 0.0 || !(nu > -1.0 && nu < 1.0) {
            return Err(ClothError::InvalidMaterial(
                "E, t must be positive and nu in (-1, 1)".into(),
            ));
        }
        let d = e * t * t * t / (12.0 * (1.0 - nu * nu));
        Self::isotropic(
            young_modulus,
            poisson,
            thickness,
            areal_density,
            BendingRigidity::new(d),
        )
    }

    /// Sets the material (warp) axis angle in radians measured from the mesh
    /// x axis toward +y.
    ///
    /// Terms: PH-04-062
    pub fn with_warp_angle(mut self, angle: Dimensionless) -> Self {
        self.warp_angle = angle.value();
        self
    }

    /// Sets the Poisson ratio used in the isotropic plate bending coupling
    /// term.
    ///
    /// Terms: PH-04-063
    pub fn with_bending_poisson(mut self, nu_b: Dimensionless) -> Result<Self, ClothError> {
        let v = nu_b.value();
        if !(-1.0 < v && v < 1.0) {
            return Err(ClothError::InvalidMaterial(
                "bending Poisson ratio must lie in (-1, 1)".into(),
            ));
        }
        self.bending_poisson = v;
        Ok(self)
    }

    /// Thickness in metres.
    pub fn thickness(&self) -> Length {
        Length::new(self.thickness)
    }

    /// Areal density in kg m^-2.
    pub fn areal_density(&self) -> ArealDensity {
        ArealDensity::new(self.areal_density)
    }

    /// Plate bending rigidity in N·m.
    pub fn bending_rigidity(&self) -> BendingRigidity {
        BendingRigidity::new(self.bending_rigidity)
    }

    /// Warp modulus in Pa.
    pub fn warp_modulus(&self) -> Pressure {
        Pressure::new(self.e1)
    }

    /// Weft modulus in Pa.
    pub fn weft_modulus(&self) -> Pressure {
        Pressure::new(self.e2)
    }

    /// In-plane shear modulus in Pa.
    pub fn shear_modulus(&self) -> Pressure {
        Pressure::new(self.g12)
    }

    /// Major Poisson ratio.
    pub fn poisson(&self) -> Dimensionless {
        Dimensionless::new(self.nu12)
    }

    /// Warp angle in radians.
    pub fn warp_angle(&self) -> Dimensionless {
        Dimensionless::new(self.warp_angle)
    }

    /// Bending Poisson ratio.
    pub fn bending_poisson(&self) -> Dimensionless {
        Dimensionless::new(self.bending_poisson)
    }

    pub(crate) fn bending_stiffness_scale(&self) -> f64 {
        self.bending_rigidity
    }

    pub(crate) fn bending_nu(&self) -> f64 {
        self.bending_poisson
    }

    /// Applies the plane-stress orthotropic stiffness `S = Q : E` in material
    /// axes. `E` and `S` are symmetric 2x2 tensors in Voigt order
    /// `(11, 22, 12)`; the shear term uses the tensor shear strain
    /// (`S12 = 2 G12 E12`).
    ///
    /// Terms: PH-04-062
    pub(crate) fn apply_q_material(&self, e11: f64, e22: f64, e12: f64) -> (f64, f64, f64) {
        let s11 = self.q11 * e11 + self.q12 * e22;
        let s22 = self.q12 * e11 + self.q22 * e22;
        let s12 = 2.0 * self.q66 * e12;
        (s11, s22, s12)
    }

    /// Applies `S = Q : E` with `E` and `S` expressed in rest-mesh axes,
    /// rotating to the warp/weft material axes and back.
    ///
    /// Terms: PH-04-062
    pub(crate) fn apply_q_mesh(&self, e11: f64, e22: f64, e12: f64) -> (f64, f64, f64) {
        let (c, s) = (self.warp_angle.cos(), self.warp_angle.sin());
        // Mesh -> material axes.
        let em11 = c * c * e11 + s * s * e22 + 2.0 * c * s * e12;
        let em22 = s * s * e11 + c * c * e22 - 2.0 * c * s * e12;
        let em12 = -c * s * e11 + c * s * e22 + (c * c - s * s) * e12;
        let (sm11, sm22, sm12) = self.apply_q_material(em11, em22, em12);
        // Material -> mesh axes.
        let s11 = c * c * sm11 + s * s * sm22 - 2.0 * c * s * sm12;
        let s22 = s * s * sm11 + c * c * sm22 + 2.0 * c * s * sm12;
        let s12 = c * s * (sm11 - sm22) + (c * c - s * s) * sm12;
        (s11, s22, s12)
    }

    /// Plane-stress stiffness `Q` in material axes for tests and callers.
    ///
    /// Terms: PH-04-062
    pub fn plane_stress_q(&self) -> [[f64; 3]; 3] {
        [
            [self.q11, self.q12, 0.0],
            [self.q12, self.q22, 0.0],
            [0.0, 0.0, self.q66],
        ]
    }
}
