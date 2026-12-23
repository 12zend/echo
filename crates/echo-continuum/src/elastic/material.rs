//! Linear elastic stress–strain relations: isotropic, cubic and orthotropic.
//!
//! The constitutive relation is stored as a 6×6 stiffness matrix in Voigt
//! notation with the ordering
//!
//! ```text
//! [xx, yy, zz, yz, zx, xy]
//! ```
//!
//! and **engineering** shear strains `γ_ij = 2 ε_ij` for the columns, so that
//!
//! ```text
//! [σ_xx, σ_yy, σ_zz, τ_yz, τ_zx, τ_xy]^T = C · [ε_xx, ε_yy, ε_zz, γ_yz, γ_zx, γ_xy]^T.
//! ```
//!
//! `C` is symmetric positive definite for a thermodynamically stable material.
//!
//! Terms: PH-04-001, PH-04-042, PH-04-043, PH-01-019, PH-01-020

#![allow(clippy::needless_range_loop)]

use echo_core::math::{Mat3, Quat, Vec3};
use echo_core::units::Pressure;

/// Errors from elasticity constitutive models and finite element solves.
///
/// Terms: PH-04-001
#[derive(Clone, Debug, PartialEq)]
pub enum ElasticError {
    /// A material constant or tensor is outside its physical range.
    InvalidMaterial(String),
    /// A mesh is degenerate or references a missing node.
    InvalidMesh(String),
    /// A linear solve did not converge.
    SolveNotConverged {
        /// Number of iterations performed.
        iterations: usize,
        /// Final residual norm.
        residual: f64,
    },
    /// Input dimensions or values are not usable.
    InvalidInput(String),
    /// The deformation has non-positive volume (det F <= 0).
    InvertedElement {
        /// Element index.
        element: usize,
    },
}

impl core::fmt::Display for ElasticError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidMaterial(msg) => write!(f, "invalid elastic material: {msg}"),
            Self::InvalidMesh(msg) => write!(f, "invalid mesh: {msg}"),
            Self::SolveNotConverged {
                iterations,
                residual,
            } => write!(
                f,
                "linear solve did not converge after {iterations} iterations (residual {residual:e})"
            ),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::InvertedElement { element } => {
                write!(f, "element {element} has non-positive volume (det F <= 0)")
            }
        }
    }
}

impl std::error::Error for ElasticError {}

/// Strain tensor (dimensionless, symmetric).
///
/// The fields are tensor components: `yz` is `ε_yz = γ_yz / 2`.
///
/// Terms: PH-04-001, PH-01-020
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strain {
    /// Normal strain `ε_xx`.
    pub xx: f64,
    /// Normal strain `ε_yy`.
    pub yy: f64,
    /// Normal strain `ε_zz`.
    pub zz: f64,
    /// Tensorial shear strain `ε_yz`.
    pub yz: f64,
    /// Tensorial shear strain `ε_zx`.
    pub zx: f64,
    /// Tensorial shear strain `ε_xy`.
    pub xy: f64,
}

impl Strain {
    /// Creates a strain tensor from its six independent components.
    ///
    /// Terms: PH-04-001
    pub const fn new(xx: f64, yy: f64, zz: f64, yz: f64, zx: f64, xy: f64) -> Self {
        Self {
            xx,
            yy,
            zz,
            yz,
            zx,
            xy,
        }
    }

    /// Converts to the Voigt engineering-strain vector
    /// `[ε_xx, ε_yy, ε_zz, 2ε_yz, 2ε_zx, 2ε_xy]`.
    ///
    /// Terms: PH-04-001
    pub fn engineering(&self) -> [f64; 6] {
        [
            self.xx,
            self.yy,
            self.zz,
            2.0 * self.yz,
            2.0 * self.zx,
            2.0 * self.xy,
        ]
    }

    /// Builds a tensor from a Voigt engineering-strain vector.
    ///
    /// Terms: PH-04-001
    pub fn from_engineering(v: [f64; 6]) -> Self {
        Self {
            xx: v[0],
            yy: v[1],
            zz: v[2],
            yz: 0.5 * v[3],
            zx: 0.5 * v[4],
            xy: 0.5 * v[5],
        }
    }

    /// Volumetric strain `tr(ε) = ε_xx + ε_yy + ε_zz`.
    ///
    /// Terms: PH-04-001, PH-04-043
    pub fn volumetric(&self) -> f64 {
        self.xx + self.yy + self.zz
    }
}

/// Symmetric stress tensor (Pa).
///
/// Terms: PH-04-001, PH-01-019
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stress {
    /// Normal stress `σ_xx`.
    pub xx: Pressure,
    /// Normal stress `σ_yy`.
    pub yy: Pressure,
    /// Normal stress `σ_zz`.
    pub zz: Pressure,
    /// Shear stress `τ_yz`.
    pub yz: Pressure,
    /// Shear stress `τ_zx`.
    pub zx: Pressure,
    /// Shear stress `τ_xy`.
    pub xy: Pressure,
}

impl Stress {
    /// Creates a stress tensor from its six independent components.
    ///
    /// Terms: PH-04-001
    pub const fn new(
        xx: Pressure,
        yy: Pressure,
        zz: Pressure,
        yz: Pressure,
        zx: Pressure,
        xy: Pressure,
    ) -> Self {
        Self {
            xx,
            yy,
            zz,
            yz,
            zx,
            xy,
        }
    }

    /// Converts to the Voigt stress vector
    /// `[σ_xx, σ_yy, σ_zz, τ_yz, τ_zx, τ_xy]`.
    ///
    /// Terms: PH-04-001
    pub fn voigt(&self) -> [Pressure; 6] {
        [self.xx, self.yy, self.zz, self.yz, self.zx, self.xy]
    }

    /// Builds a stress tensor from a Voigt vector.
    ///
    /// Terms: PH-04-001
    pub fn from_voigt(v: [Pressure; 6]) -> Self {
        Self::new(v[0], v[1], v[2], v[3], v[4], v[5])
    }

    /// Von Mises equivalent stress
    /// `sqrt(½[(σ_xx−σ_yy)² + (σ_yy−σ_zz)² + (σ_zz−σ_xx)²] + 3(τ_yz² + τ_zx² + τ_xy²))`.
    ///
    /// Terms: PH-04-006
    pub fn von_mises(&self) -> Pressure {
        let (sx, sy, sz) = (self.xx.value(), self.yy.value(), self.zz.value());
        let (tyz, tzx, txy) = (self.yz.value(), self.zx.value(), self.xy.value());
        let q = 0.5 * ((sx - sy).powi(2) + (sy - sz).powi(2) + (sz - sx).powi(2))
            + 3.0 * (tyz * tyz + tzx * tzx + txy * txy);
        Pressure::new(q.max(0.0).sqrt())
    }
}

/// Linear elastic stiffness tensor stored as a symmetric 6×6 Voigt matrix (Pa).
///
/// Terms: PH-04-001, PH-04-042
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stiffness {
    c: [[f64; 6]; 6],
}

/// Inverts a 6×6 matrix with partial pivoting.
fn invert6(a: &[[f64; 6]; 6]) -> Result<[[f64; 6]; 6], ElasticError> {
    let mut m = [[0.0f64; 12]; 6];
    for i in 0..6 {
        for j in 0..6 {
            m[i][j] = a[i][j];
            m[i][6 + j] = if i == j { 1.0 } else { 0.0 };
        }
    }
    for col in 0..6 {
        let mut pivot = col;
        for row in (col + 1)..6 {
            if m[row][col].abs() > m[pivot][col].abs() {
                pivot = row;
            }
        }
        if !m[pivot][col].is_finite() || m[pivot][col].abs() < 1e-300 {
            return Err(ElasticError::InvalidMaterial(
                "stiffness matrix is singular".into(),
            ));
        }
        if pivot != col {
            m.swap(pivot, col);
        }
        let d = m[col][col];
        for j in 0..12 {
            m[col][j] /= d;
        }
        for row in 0..6 {
            if row == col {
                continue;
            }
            let factor = m[row][col];
            if factor != 0.0 {
                for j in 0..12 {
                    m[row][j] -= factor * m[col][j];
                }
            }
        }
    }
    let mut out = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = m[i][6 + j];
        }
    }
    Ok(out)
}

/// Cholesky factorisation of a symmetric 6×6 matrix, used as a definiteness check.
fn cholesky6(a: &[[f64; 6]; 6]) -> Result<[[f64; 6]; 6], ElasticError> {
    let mut l = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let mut sum = a[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(ElasticError::InvalidMaterial(
                        "stiffness matrix is not positive definite".into(),
                    ));
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    Ok(l)
}

/// Checks that a Voigt matrix is finite, symmetric and positive definite.
fn validate_voigt(c: &[[f64; 6]; 6]) -> Result<(), ElasticError> {
    for i in 0..6 {
        for j in 0..6 {
            if !c[i][j].is_finite() {
                return Err(ElasticError::InvalidMaterial(
                    "non-finite stiffness entry".into(),
                ));
            }
        }
    }
    let scale = c
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0f64, |acc, v| acc.max(v.abs()));
    if scale == 0.0 {
        return Err(ElasticError::InvalidMaterial(
            "stiffness matrix is zero".into(),
        ));
    }
    for i in 0..6 {
        for j in (i + 1)..6 {
            if (c[i][j] - c[j][i]).abs() > 1e-12 * scale {
                return Err(ElasticError::InvalidMaterial(
                    "stiffness matrix is not symmetric".into(),
                ));
            }
        }
    }
    // Symmetrise the tiny floating-point asymmetry before the factorisation.
    let mut s = *c;
    for i in 0..6 {
        for j in (i + 1)..6 {
            let avg = 0.5 * (c[i][j] + c[j][i]);
            s[i][j] = avg;
            s[j][i] = avg;
        }
    }
    cholesky6(&s).map(|_| ())
}

impl Stiffness {
    /// Builds a stiffness tensor from its 6×6 Voigt entries (Pa).
    ///
    /// The matrix must be symmetric and positive definite.
    ///
    /// Terms: PH-04-001, PH-04-042
    pub fn from_voigt(entries: [[Pressure; 6]; 6]) -> Result<Self, ElasticError> {
        let mut c = [[0.0f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                c[i][j] = entries[i][j].value();
            }
        }
        validate_voigt(&c)?;
        Ok(Self { c })
    }

    /// Returns the 6×6 Voigt stiffness entries (Pa).
    ///
    /// Terms: PH-04-001
    pub fn voigt(&self) -> [[Pressure; 6]; 6] {
        let mut out = [[Pressure::new(0.0); 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                out[i][j] = Pressure::new(self.c[i][j]);
            }
        }
        out
    }

    /// Isotropic linear elastic stiffness from Young's modulus `E` and
    /// Poisson's ratio `ν`.
    ///
    /// `λ = E ν / ((1 + ν)(1 − 2ν))`, `μ = E / (2(1 + ν))`,
    /// `C₁₁ = λ + 2μ`, `C₁₂ = λ`, `C₄₄ = μ`.
    /// Requires `E > 0` and `−1 < ν < 1/2` (the incompressible limit `ν = 1/2`
    /// has unbounded `λ`; use the Neo-Hookean model for rubber).
    ///
    /// Terms: PH-04-001, PH-04-043
    pub fn isotropic(young: Pressure, poisson: f64) -> Result<Self, ElasticError> {
        let e = young.value();
        if !e.is_finite() || e <= 0.0 {
            return Err(ElasticError::InvalidMaterial(
                "Young's modulus must be positive and finite".into(),
            ));
        }
        if !poisson.is_finite() || poisson <= -1.0 || poisson >= 0.5 {
            return Err(ElasticError::InvalidMaterial(format!(
                "Poisson's ratio must lie in (-1, 0.5), got {poisson}"
            )));
        }
        let lambda = e * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
        let mu = e / (2.0 * (1.0 + poisson));
        let c11 = lambda + 2.0 * mu;
        let c12 = lambda;
        let c44 = mu;
        let c = [
            [c11, c12, c12, 0.0, 0.0, 0.0],
            [c12, c11, c12, 0.0, 0.0, 0.0],
            [c12, c12, c11, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c44, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c44, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, c44],
        ];
        validate_voigt(&c)?;
        Ok(Self { c })
    }

    /// Shear modulus `G = E / (2(1 + ν))` and Lamé constants of an isotropic material.
    ///
    /// Terms: PH-04-001, PH-04-043
    pub fn lame_constants(&self) -> Result<(Pressure, Pressure), ElasticError> {
        // For an isotropic matrix the diagonal normal entry is λ + 2μ and the
        // shear diagonal is μ; check the isotropic pattern before extracting.
        let c = self.c;
        let is_iso = (c[0][0] - c[1][1]).abs() < 1e-9 * c[0][0].abs()
            && (c[1][1] - c[2][2]).abs() < 1e-9 * c[0][0].abs()
            && (c[0][1] - c[0][2]).abs() < 1e-9 * c[0][0].abs()
            && (c[0][1] - c[1][2]).abs() < 1e-9 * c[0][0].abs()
            && (c[3][3] - c[4][4]).abs() < 1e-9 * c[0][0].abs()
            && (c[4][4] - c[5][5]).abs() < 1e-9 * c[0][0].abs()
            && c[0][3].abs() < 1e-9 * c[0][0].abs();
        if !is_iso {
            return Err(ElasticError::InvalidMaterial(
                "material is not isotropic".into(),
            ));
        }
        let mu = c[3][3];
        let lambda = c[0][1];
        Ok((Pressure::new(lambda), Pressure::new(mu)))
    }

    /// Cubic crystal stiffness from `C₁₁`, `C₁₂`, `C₄₄` (Pa).
    ///
    /// Terms: PH-04-042
    pub fn cubic(c11: Pressure, c12: Pressure, c44: Pressure) -> Result<Self, ElasticError> {
        let (a, b, d) = (c11.value(), c12.value(), c44.value());
        if !(a.is_finite() && b.is_finite() && d.is_finite()) {
            return Err(ElasticError::InvalidMaterial(
                "cubic constants must be finite".into(),
            ));
        }
        let c = [
            [a, b, b, 0.0, 0.0, 0.0],
            [b, a, b, 0.0, 0.0, 0.0],
            [b, b, a, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, d, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, d, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, d],
        ];
        validate_voigt(&c)?;
        Ok(Self { c })
    }

    /// Orthotropic stiffness from the nine independent engineering constants:
    /// `youngs = [E₁, E₂, E₃]` (Pa), `poissons = [ν₁₂, ν₁₃, ν₂₃]` and
    /// `shears = [G₁₂, G₁₃, G₂₃]` (Pa).
    ///
    /// The compliance matrix uses `S₁₁ = 1/E₁`, `S₁₂ = −ν₁₂/E₁`, etc.; the
    /// minor Poisson ratios follow from symmetry of `S`. Positive definiteness
    /// of `S` is checked.
    ///
    /// Terms: PH-04-042
    pub fn orthotropic(
        youngs: [Pressure; 3],
        poissons: [f64; 3],
        shears: [Pressure; 3],
    ) -> Result<Self, ElasticError> {
        let e = [youngs[0].value(), youngs[1].value(), youngs[2].value()];
        let g = [shears[0].value(), shears[1].value(), shears[2].value()];
        if e.iter()
            .chain(g.iter())
            .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(ElasticError::InvalidMaterial(
                "orthotropic moduli must be positive and finite".into(),
            ));
        }
        let (nu12, nu13, nu23) = (poissons[0], poissons[1], poissons[2]);
        if ![nu12, nu13, nu23].iter().all(|v| v.is_finite()) {
            return Err(ElasticError::InvalidMaterial(
                "Poisson ratios must be finite".into(),
            ));
        }
        let s = [
            [1.0 / e[0], -nu12 / e[0], -nu13 / e[0], 0.0, 0.0, 0.0],
            [-nu12 / e[0], 1.0 / e[1], -nu23 / e[1], 0.0, 0.0, 0.0],
            [-nu13 / e[0], -nu23 / e[1], 1.0 / e[2], 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / g[2], 0.0, 0.0], // G₂₃
            [0.0, 0.0, 0.0, 0.0, 1.0 / g[1], 0.0], // G₁₃
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / g[0]], // G₁₂
        ];
        cholesky6(&s).map_err(|_| {
            ElasticError::InvalidMaterial(
                "orthotropic compliance matrix is not positive definite".into(),
            )
        })?;
        let c = invert6(&s)?;
        validate_voigt(&c)?;
        Ok(Self { c })
    }

    /// Compliance matrix `S = C⁻¹` in engineering Voigt notation (Pa⁻¹).
    ///
    /// Terms: PH-04-001
    pub fn compliance(&self) -> Result<[[f64; 6]; 6], ElasticError> {
        invert6(&self.c)
    }

    /// Rotates the material axes by the unit quaternion `q` and expresses the
    /// stiffness in the original coordinates.
    ///
    /// With `σ' = T_s σ` and `ε'_eng = T_e ε_eng` for `v' = R v`,
    /// `C' = T_s C T_e⁻¹`.
    ///
    /// Terms: PH-04-042
    pub fn rotated(&self, q: Quat<f64>) -> Result<Self, ElasticError> {
        if !q.w.is_finite() || q.norm() <= 0.0 {
            return Err(ElasticError::InvalidInput(
                "rotation quaternion must be finite and non-zero".into(),
            ));
        }
        let r = Mat3::from_quat(q.normalized()).rows;
        self.rotated_by_matrix(&r)
    }

    fn rotated_by_matrix(&self, r: &[[f64; 3]; 3]) -> Result<Self, ElasticError> {
        let ts = stress_transform(r);
        let te = strain_transform(r);
        let te_inv = invert6(&te)?;
        let mut tmp = [[0.0f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += ts[i][k] * self.c[k][j];
                }
                tmp[i][j] = sum;
            }
        }
        let mut out = [[0.0f64; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += tmp[i][k] * te_inv[k][j];
                }
                out[i][j] = sum;
            }
        }
        // Remove round-off asymmetry and validate.
        for i in 0..6 {
            for j in (i + 1)..6 {
                let avg = 0.5 * (out[i][j] + out[j][i]);
                out[i][j] = avg;
                out[j][i] = avg;
            }
        }
        validate_voigt(&out)?;
        Ok(Self { c: out })
    }

    /// Young's modulus `E(n)` in the unit direction `n` (dimensionless components).
    ///
    /// `1/E(n) = S'₁₁` after rotating the stiffness so that the first axis
    /// points along `n`.
    ///
    /// Terms: PH-04-042
    pub fn young_modulus(&self, direction: Vec3<f64>) -> Result<Pressure, ElasticError> {
        let norm = direction.norm();
        if !norm.is_finite() || norm <= 0.0 {
            return Err(ElasticError::InvalidInput(
                "direction must have non-zero length".into(),
            ));
        }
        let n = direction * (1.0 / norm);
        let helper = if n.x.abs() < 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let m = helper.cross(n).normalized();
        let p = n.cross(m);
        let r = [n, m, p].map(|v| [v.x, v.y, v.z]);
        let rotated = self.rotated_by_matrix(&r)?;
        let s = rotated.compliance()?;
        if s[0][0] <= 0.0 || !s[0][0].is_finite() {
            return Err(ElasticError::InvalidMaterial(
                "non-positive directional compliance".into(),
            ));
        }
        Ok(Pressure::new(1.0 / s[0][0]))
    }

    /// Applies the stiffness to a strain tensor: `σ = C : ε`.
    ///
    /// Terms: PH-04-001
    pub fn stress(&self, strain: &Strain) -> Stress {
        let v = self.stress_voigt(strain.engineering());
        Stress::new(
            Pressure::new(v[0]),
            Pressure::new(v[1]),
            Pressure::new(v[2]),
            Pressure::new(v[3]),
            Pressure::new(v[4]),
            Pressure::new(v[5]),
        )
    }

    /// Applies the stiffness to an engineering Voigt strain vector.
    ///
    /// Terms: PH-04-001
    pub fn stress_voigt(&self, engineering: [f64; 6]) -> [f64; 6] {
        let mut out = [0.0f64; 6];
        for (i, value) in out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (j, eps) in engineering.iter().enumerate() {
                sum += self.c[i][j] * eps;
            }
            *value = sum;
        }
        out
    }

    /// Applies the compliance to a stress tensor: `ε = C⁻¹ : σ`.
    ///
    /// Terms: PH-04-001
    pub fn strain(&self, stress: &Stress) -> Result<Strain, ElasticError> {
        let s = self.compliance()?;
        let sv = stress.voigt();
        let mut eng = [0.0f64; 6];
        for (i, value) in eng.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (j, sig) in sv.iter().enumerate() {
                sum += s[i][j] * sig.value();
            }
            *value = sum;
        }
        Ok(Strain::from_engineering(eng))
    }

    /// Elastic strain energy density `½ ε : C : ε` (Pa = J m⁻³).
    ///
    /// Terms: PH-04-001
    pub fn energy_density(&self, strain: &Strain) -> Pressure {
        let eps = strain.engineering();
        let sigma = self.stress_voigt(eps);
        let mut sum = 0.0;
        for i in 0..6 {
            sum += eps[i] * sigma[i];
        }
        Pressure::new(0.5 * sum)
    }

    /// Internal accessor used by the finite element assembly.
    pub(crate) fn raw(&self) -> &[[f64; 6]; 6] {
        &self.c
    }
}

/// Zener anisotropy ratio `A = 2 C₄₄ / (C₁₁ − C₁₂)` of a cubic crystal
/// (`A = 1` for an isotropic material).
///
/// Terms: PH-04-042
pub fn zener_anisotropy(c11: Pressure, c12: Pressure, c44: Pressure) -> Result<f64, ElasticError> {
    let denom = c11.value() - c12.value();
    if !denom.is_finite() || denom == 0.0 {
        return Err(ElasticError::InvalidMaterial(
            "C11 - C12 must be non-zero".into(),
        ));
    }
    let a = 2.0 * c44.value() / denom;
    if !a.is_finite() || a <= 0.0 {
        return Err(ElasticError::InvalidMaterial(
            "anisotropy ratio must be positive and finite".into(),
        ));
    }
    Ok(a)
}

/// Maps a row-major 3×3 rotation to the stress Voigt transformation
/// `σ'_a = Σ_b T_s[a][b] σ_b`.
fn stress_transform(r: &[[f64; 3]; 3]) -> [[f64; 6]; 6] {
    const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1)];
    let mut t = [[0.0f64; 6]; 6];
    for (a, &(i, j)) in PAIRS.iter().enumerate() {
        for (b, &(p, q)) in PAIRS.iter().enumerate() {
            let v = if p == q {
                r[i][p] * r[j][p]
            } else if i == j {
                2.0 * r[i][p] * r[i][q]
            } else {
                r[i][p] * r[j][q] + r[i][q] * r[j][p]
            };
            t[a][b] = v;
        }
    }
    t
}

/// Maps a row-major 3×3 rotation to the engineering-strain Voigt
/// transformation `ε'_eng,a = Σ_b T_e[a][b] ε_eng,b`.
fn strain_transform(r: &[[f64; 3]; 3]) -> [[f64; 6]; 6] {
    const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1)];
    let mut t = [[0.0f64; 6]; 6];
    for (a, &(i, j)) in PAIRS.iter().enumerate() {
        for (b, &(p, q)) in PAIRS.iter().enumerate() {
            let v = if p == q {
                if i == j {
                    r[i][p] * r[j][p]
                } else {
                    r[i][p] * r[j][p] + r[j][p] * r[i][p]
                }
            } else if i == j {
                r[i][p] * r[i][q]
            } else {
                r[i][p] * r[j][q] + r[i][q] * r[j][p]
            };
            t[a][b] = v;
        }
    }
    t
}
