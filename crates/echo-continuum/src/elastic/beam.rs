//! Euler–Bernoulli and Timoshenko beams, Euler buckling and a discrete
//! buckling eigenvalue check.
//!
//! The Timoshenko beam element includes shear deformation with the shear
//! correction factor `κ` (classical value 5/6 for a rectangular section). In
//! the slender limit `L/h → ∞` the shear term vanishes and the deflections
//! approach the Euler–Bernoulli values.
//!
//! Terms: PH-04-001, PH-04-012, PH-04-013

use core::f64::consts::PI;

use echo_core::units::{Area, Energy, Force, Length, Pressure};

use super::material::ElasticError;
use super::units::{FlexuralRigidity, SecondMomentOfArea, ShearRigidity};

/// Classical Timoshenko shear correction factor for a rectangular section.
///
/// Value `5/6` is the classical textbook factor; the source text was not
/// re-opened in this task, so treat it as **unverified**.
///
/// Terms: PH-04-001
pub const RECTANGULAR_SHEAR_CORRECTION: f64 = 5.0 / 6.0;

/// End conditions for Euler column buckling.
///
/// Terms: PH-04-012
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndCondition {
    /// Pinned–pinned: effective length factor `K = 1`.
    PinnedPinned,
    /// Fixed–free: `K = 2`.
    FixedFree,
    /// Fixed–fixed: `K = 0.5`.
    FixedFixed,
    /// Fixed–pinned: `K ≈ 0.6991556596` (root of `tan(kL) = kL`).
    FixedPinned,
}

impl EndCondition {
    /// Effective length factor `K` in `P_cr = π² E I / (K L)²`.
    ///
    /// The fixed–pinned value is the smallest positive root of
    /// `tan(x) = x`, `x = 4.493409457909064`, giving `K = π / x ≈ 0.69916`.
    ///
    /// Terms: PH-04-012
    pub fn effective_length_factor(self) -> f64 {
        match self {
            Self::PinnedPinned => 1.0,
            Self::FixedFree => 2.0,
            Self::FixedFixed => 0.5,
            Self::FixedPinned => PI / 4.493_409_457_909_064,
        }
    }
}

/// Geometry and elastic constants of a prismatic beam section.
///
/// Terms: PH-04-001, PH-04-012
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeamSection {
    /// Young's modulus `E` (Pa).
    pub young: Pressure,
    /// Shear modulus `G` (Pa).
    pub shear: Pressure,
    /// Cross-sectional area `A` (m²).
    pub area: Area,
    /// Second moment of area about the bending axis `I` (m⁴).
    pub second_moment: SecondMomentOfArea,
    /// Shear correction factor `κ` (dimensionless, `5/6` for a rectangle).
    pub shear_correction: f64,
}

impl BeamSection {
    /// Creates a beam section from elastic and geometric properties.
    ///
    /// Terms: PH-04-001
    pub fn new(
        young: Pressure,
        shear: Pressure,
        area: Area,
        second_moment: SecondMomentOfArea,
        shear_correction: f64,
    ) -> Result<Self, ElasticError> {
        let e = young.value();
        let g = shear.value();
        let a = area.value();
        let i = second_moment.value();
        if !(e.is_finite() && e > 0.0) || !(g.is_finite() && g > 0.0) {
            return Err(ElasticError::InvalidMaterial(
                "Young's and shear moduli must be positive and finite".into(),
            ));
        }
        if !(a.is_finite() && a > 0.0) || !(i.is_finite() && i > 0.0) {
            return Err(ElasticError::InvalidInput(
                "area and second moment of area must be positive and finite".into(),
            ));
        }
        if !(shear_correction.is_finite() && shear_correction > 0.0) {
            return Err(ElasticError::InvalidInput(
                "shear correction factor must be positive and finite".into(),
            ));
        }
        Ok(Self {
            young,
            shear,
            area,
            second_moment,
            shear_correction,
        })
    }

    /// Rectangular section of width `b` and height `h` with isotropic `E`, `ν`,
    /// `I = b h³ / 12`, `G = E / (2(1 + ν))`, `κ = 5/6`.
    ///
    /// Terms: PH-04-001
    pub fn rectangular(
        young: Pressure,
        poisson: f64,
        width: Length,
        height: Length,
    ) -> Result<Self, ElasticError> {
        let e = young.value();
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
        let (b, h) = (width.value(), height.value());
        if !(b.is_finite() && b > 0.0) || !(h.is_finite() && h > 0.0) {
            return Err(ElasticError::InvalidInput(
                "section width and height must be positive".into(),
            ));
        }
        let g = e / (2.0 * (1.0 + poisson));
        let area = Area::new(b * h);
        let i = SecondMomentOfArea::new(b * h * h * h / 12.0);
        Self::new(
            young,
            Pressure::new(g),
            area,
            i,
            RECTANGULAR_SHEAR_CORRECTION,
        )
    }

    /// Flexural rigidity `E I` (N m²).
    ///
    /// Terms: PH-04-001
    pub fn flexural_rigidity(&self) -> FlexuralRigidity {
        self.young * self.second_moment
    }

    /// Shear rigidity `κ G A` (N).
    ///
    /// Terms: PH-04-001
    pub fn shear_rigidity(&self) -> ShearRigidity {
        self.shear * self.area * self.shear_correction
    }
}

/// Euler critical buckling load `P_cr = π² E I / (K L)²` (N).
///
/// Terms: PH-04-012
pub fn euler_buckling_load(
    section: &BeamSection,
    length: Length,
    end_condition: EndCondition,
) -> Result<Force, ElasticError> {
    let l = length.value();
    if !l.is_finite() || l <= 0.0 {
        return Err(ElasticError::InvalidInput(
            "beam length must be positive and finite".into(),
        ));
    }
    let ei = section.flexural_rigidity().value();
    let k = end_condition.effective_length_factor();
    Ok(Force::new(PI * PI * ei / (k * l * k * l)))
}

/// Euler–Bernoulli cantilever tip deflection `F L³ / (3 E I)` (m).
///
/// Terms: PH-04-001
pub fn cantilever_euler_bernoulli_deflection(
    section: &BeamSection,
    length: Length,
    tip_force: Force,
) -> Result<Length, ElasticError> {
    validate_load_length(section, length, tip_force)?;
    let (l, f, ei) = (
        length.value(),
        tip_force.value(),
        section.flexural_rigidity().value(),
    );
    Ok(Length::new(f * l * l * l / (3.0 * ei)))
}

/// Timoshenko cantilever tip deflection including shear:
/// `δ = F L³ / (3 E I) + F L / (κ G A)` (m).
///
/// Terms: PH-04-001
pub fn cantilever_timoshenko_deflection(
    section: &BeamSection,
    length: Length,
    tip_force: Force,
) -> Result<Length, ElasticError> {
    validate_load_length(section, length, tip_force)?;
    let (l, f) = (length.value(), tip_force.value());
    let ei = section.flexural_rigidity().value();
    let kga = section.shear_rigidity().value();
    Ok(Length::new(f * l * l * l / (3.0 * ei) + f * l / kga))
}

/// Euler–Bernoulli simply supported centre deflection
/// `F L³ / (48 E I)` (m).
///
/// Terms: PH-04-001
pub fn simply_supported_euler_bernoulli_deflection(
    section: &BeamSection,
    length: Length,
    centre_force: Force,
) -> Result<Length, ElasticError> {
    validate_load_length(section, length, centre_force)?;
    let (l, f, ei) = (
        length.value(),
        centre_force.value(),
        section.flexural_rigidity().value(),
    );
    Ok(Length::new(f * l * l * l / (48.0 * ei)))
}

/// Timoshenko simply supported centre deflection including shear:
/// `δ = F L³ / (48 E I) + F L / (4 κ G A)` (m).
///
/// Terms: PH-04-001
pub fn simply_supported_timoshenko_deflection(
    section: &BeamSection,
    length: Length,
    centre_force: Force,
) -> Result<Length, ElasticError> {
    validate_load_length(section, length, centre_force)?;
    let (l, f) = (length.value(), centre_force.value());
    let ei = section.flexural_rigidity().value();
    let kga = section.shear_rigidity().value();
    Ok(Length::new(
        f * l * l * l / (48.0 * ei) + f * l / (4.0 * kga),
    ))
}

fn validate_load_length(
    section: &BeamSection,
    length: Length,
    force: Force,
) -> Result<(), ElasticError> {
    let l = length.value();
    if !l.is_finite() || l <= 0.0 {
        return Err(ElasticError::InvalidInput(
            "beam length must be positive and finite".into(),
        ));
    }
    if !force.value().is_finite() {
        return Err(ElasticError::InvalidInput("force must be finite".into()));
    }
    if section.flexural_rigidity().value() <= 0.0 {
        return Err(ElasticError::InvalidMaterial(
            "flexural rigidity must be positive".into(),
        ));
    }
    Ok(())
}

/// Result of a one-dimensional beam finite element solve.
///
/// Terms: PH-04-001
#[derive(Clone, Debug)]
pub struct BeamSolution {
    /// Nodal transverse deflections `w` (m), positive in the load direction.
    pub deflection: Vec<Length>,
    /// Nodal section rotations `θ` (rad).
    pub rotation: Vec<f64>,
    /// Total elastic energy `½ uᵀ K u` (J).
    pub energy: Energy,
    /// Quasi-static work of the applied load `½ F w_load` (J).
    pub external_work: Energy,
    /// Number of elements.
    pub elements: usize,
}

/// Solves a Timoshenko cantilever with a transverse tip force using two-node
/// beam elements with consistent shear deformation.
///
/// Terms: PH-04-001
pub fn solve_cantilever_beam(
    section: &BeamSection,
    length: Length,
    elements: usize,
    tip_force: Force,
) -> Result<BeamSolution, ElasticError> {
    if elements == 0 {
        return Err(ElasticError::InvalidInput(
            "elements must be at least 1".into(),
        ));
    }
    validate_load_length(section, length, tip_force)?;
    let n_nodes = elements + 1;
    let ndof = 2 * n_nodes;
    let mut k = vec![0.0f64; ndof * ndof];
    let le = length.value() / elements as f64;
    for e in 0..elements {
        let local = timoshenko_element(section, le);
        let dofs = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3];
        assemble_dense(&mut k, ndof, &dofs, &local);
    }
    let mut f = vec![0.0f64; ndof];
    f[2 * elements] = tip_force.value();
    // Fixed w and θ at node 0.
    let constrained = [0usize, 1];
    let (u, energy) = solve_with_constraints(k, f.clone(), ndof, &constrained)?;
    let work = 0.5 * f[2 * elements] * u[2 * elements];
    let deflection = (0..n_nodes).map(|i| Length::new(u[2 * i])).collect();
    let rotation = (0..n_nodes).map(|i| u[2 * i + 1]).collect();
    Ok(BeamSolution {
        deflection,
        rotation,
        energy: Energy::new(energy),
        external_work: Energy::new(work),
        elements,
    })
}

/// Solves a Timoshenko simply supported beam with a centre point force.
/// `elements` must be even so that the centre is a node.
///
/// Terms: PH-04-001
pub fn solve_simply_supported_beam(
    section: &BeamSection,
    length: Length,
    elements: usize,
    centre_force: Force,
) -> Result<BeamSolution, ElasticError> {
    if elements == 0 || elements % 2 != 0 {
        return Err(ElasticError::InvalidInput(
            "simply supported beam needs a positive even number of elements".into(),
        ));
    }
    validate_load_length(section, length, centre_force)?;
    let n_nodes = elements + 1;
    let ndof = 2 * n_nodes;
    let mut k = vec![0.0f64; ndof * ndof];
    let le = length.value() / elements as f64;
    for e in 0..elements {
        let local = timoshenko_element(section, le);
        let dofs = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3];
        assemble_dense(&mut k, ndof, &dofs, &local);
    }
    let mut f = vec![0.0f64; ndof];
    let centre = elements / 2;
    f[2 * centre] = centre_force.value();
    let constrained = [0usize, 2 * elements];
    let (u, energy) = solve_with_constraints(k, f.clone(), ndof, &constrained)?;
    let work = 0.5 * f[2 * centre] * u[2 * centre];
    let deflection = (0..n_nodes).map(|i| Length::new(u[2 * i])).collect();
    let rotation = (0..n_nodes).map(|i| u[2 * i + 1]).collect();
    Ok(BeamSolution {
        deflection,
        rotation,
        energy: Energy::new(energy),
        external_work: Energy::new(work),
        elements,
    })
}

/// Timoshenko 2-node beam element stiffness (4×4) for DOFs
/// `[w₁, θ₁, w₂, θ₂]`.
fn timoshenko_element(section: &BeamSection, le: f64) -> [[f64; 4]; 4] {
    let ei = section.flexural_rigidity().value();
    let kga = section.shear_rigidity().value();
    let phi = 12.0 * ei / (kga * le * le);
    let factor = ei / (le * le * le * (1.0 + phi));
    let l = le;
    let l2 = l * l;
    [
        [
            factor * 12.0,
            factor * 6.0 * l,
            -factor * 12.0,
            factor * 6.0 * l,
        ],
        [
            factor * 6.0 * l,
            factor * (4.0 + phi) * l2,
            -factor * 6.0 * l,
            factor * (2.0 - phi) * l2,
        ],
        [
            -factor * 12.0,
            -factor * 6.0 * l,
            factor * 12.0,
            -factor * 6.0 * l,
        ],
        [
            factor * 6.0 * l,
            factor * (2.0 - phi) * l2,
            -factor * 6.0 * l,
            factor * (4.0 + phi) * l2,
        ],
    ]
}

fn assemble_dense(k: &mut [f64], ndof: usize, dofs: &[usize; 4], local: &[[f64; 4]; 4]) {
    for (a, &da) in dofs.iter().enumerate() {
        for (b, &db) in dofs.iter().enumerate() {
            k[da * ndof + db] += local[a][b];
        }
    }
}

fn solve_with_constraints(
    k_full: Vec<f64>,
    f_full: Vec<f64>,
    ndof: usize,
    constrained: &[usize],
) -> Result<(Vec<f64>, f64), ElasticError> {
    let mut is_fixed = vec![false; ndof];
    for &c in constrained {
        is_fixed[c] = true;
    }
    let free: Vec<usize> = (0..ndof).filter(|&i| !is_fixed[i]).collect();
    let n = free.len();
    let mut a = vec![0.0f64; n * n];
    let mut b = vec![0.0f64; n];
    for (i, &fi) in free.iter().enumerate() {
        b[i] = f_full[fi];
        for (j, &fj) in free.iter().enumerate() {
            a[i * n + j] = k_full[fi * ndof + fj];
        }
    }
    let mut x = vec![0.0f64; n];
    gaussian_solve(&mut a, &mut b, n, &mut x)?;
    let mut u = vec![0.0f64; ndof];
    for (i, &fi) in free.iter().enumerate() {
        u[fi] = x[i];
    }
    // Energy = ½ uᵀ K u.
    let mut energy = 0.0;
    for i in 0..ndof {
        for j in 0..ndof {
            energy += 0.5 * u[i] * k_full[i * ndof + j] * u[j];
        }
    }
    Ok((u, energy))
}

/// Solves `A x = b` by Gaussian elimination with partial pivoting.
fn gaussian_solve(
    a: &mut [f64],
    b: &mut [f64],
    n: usize,
    x: &mut [f64],
) -> Result<(), ElasticError> {
    for col in 0..n {
        let mut pivot = col;
        for row in (col + 1)..n {
            if a[row * n + col].abs() > a[pivot * n + col].abs() {
                pivot = row;
            }
        }
        if !a[pivot * n + col].is_finite() || a[pivot * n + col].abs() < 1e-300 {
            return Err(ElasticError::InvalidMaterial(
                "beam system matrix is singular".into(),
            ));
        }
        if pivot != col {
            for j in 0..n {
                a.swap(col * n + j, pivot * n + j);
            }
            b.swap(col, pivot);
        }
        let d = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / d;
            if factor != 0.0 {
                for j in col..n {
                    a[row * n + j] -= factor * a[col * n + j];
                }
                b[row] -= factor * b[col];
            }
        }
    }
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        let d = a[i * n + i];
        if !d.is_finite() || d.abs() < 1e-300 {
            return Err(ElasticError::InvalidMaterial(
                "beam system matrix is singular".into(),
            ));
        }
        x[i] = sum / d;
    }
    Ok(())
}

/// Critical load of a simply supported Euler–Bernoulli column computed from a
/// finite element generalized eigenproblem `K u = P K_g u`.
///
/// Uses consistent Hermite beam elements and the standard consistent
/// geometric stiffness matrix, so the result converges to `π² E I / L²` from
/// above as `elements` increases. This is an independent numerical check of
/// [`euler_buckling_load`].
///
/// Terms: PH-04-012
pub fn simply_supported_buckling_load(
    section: &BeamSection,
    length: Length,
    elements: usize,
) -> Result<Force, ElasticError> {
    if elements < 2 {
        return Err(ElasticError::InvalidInput(
            "buckling analysis needs at least two elements".into(),
        ));
    }
    let l = length.value();
    if !l.is_finite() || l <= 0.0 {
        return Err(ElasticError::InvalidInput(
            "beam length must be positive and finite".into(),
        ));
    }
    let ei = section.flexural_rigidity().value();
    let le = l / elements as f64;
    let n_nodes = elements + 1;
    let ndof = 2 * n_nodes;
    let mut ke = vec![0.0f64; ndof * ndof];
    let mut kg = vec![0.0f64; ndof * ndof];
    for e in 0..elements {
        let l = le;
        let l2 = l * l;
        let k_loc = [
            [12.0, 6.0 * l, -12.0, 6.0 * l],
            [6.0 * l, 4.0 * l2, -6.0 * l, 2.0 * l2],
            [-12.0, -6.0 * l, 12.0, -6.0 * l],
            [6.0 * l, 2.0 * l2, -6.0 * l, 4.0 * l2],
        ];
        let ke_factor = ei / (l * l * l);
        let kg_factor = 1.0 / (30.0 * l);
        let kg_loc = [
            [36.0, 3.0 * l, -36.0, 3.0 * l],
            [3.0 * l, 4.0 * l2, -3.0 * l, -l2],
            [-36.0, -3.0 * l, 36.0, -3.0 * l],
            [3.0 * l, -l2, -3.0 * l, 4.0 * l2],
        ];
        let dofs = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3];
        for a in 0..4 {
            for b in 0..4 {
                ke[dofs[a] * ndof + dofs[b]] += ke_factor * k_loc[a][b];
                kg[dofs[a] * ndof + dofs[b]] += kg_factor * kg_loc[a][b];
            }
        }
    }
    // Pinned ends: w at nodes 0 and elements are fixed; rotations free.
    let constrained = [0usize, 2 * elements];
    let mut is_fixed = vec![false; ndof];
    for &c in &constrained {
        is_fixed[c] = true;
    }
    let free: Vec<usize> = (0..ndof).filter(|&i| !is_fixed[i]).collect();
    let n = free.len();
    let mut kef = vec![0.0f64; n * n];
    let mut kgf = vec![0.0f64; n * n];
    for (i, &fi) in free.iter().enumerate() {
        for (j, &fj) in free.iter().enumerate() {
            kef[i * n + j] = ke[fi * ndof + fj];
            kgf[i * n + j] = kg[fi * ndof + fj];
        }
    }
    // Initial guess: fundamental sine mode on the w DOFs (θ left at zero).
    let mut u = vec![0.0f64; n];
    for (i, &fi) in free.iter().enumerate() {
        if fi % 2 == 0 {
            let node = fi / 2;
            u[i] = (PI * node as f64 / elements as f64).sin();
        }
    }
    let norm0 = u.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut u {
        *v /= norm0;
    }
    let mut p_old = f64::INFINITY;
    let mut lam = 0.0f64;
    for _ in 0..500 {
        // rhs = K_g u
        let mut rhs = vec![0.0f64; n];
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                sum += kgf[i * n + j] * u[j];
            }
            rhs[i] = sum;
        }
        let mut a = kef.clone();
        let mut x = vec![0.0f64; n];
        gaussian_solve(&mut a, &mut rhs, n, &mut x)?;
        let x_norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !x_norm.is_finite() || x_norm == 0.0 {
            return Err(ElasticError::InvalidMaterial(
                "buckling power iteration collapsed".into(),
            ));
        }
        for (i, v) in u.iter_mut().enumerate() {
            *v = x[i] / x_norm;
        }
        // Rayleigh quotient of the original generalized problem.
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..n {
            let mut ke_u = 0.0;
            let mut kg_u = 0.0;
            for j in 0..n {
                ke_u += kef[i * n + j] * u[j];
                kg_u += kgf[i * n + j] * u[j];
            }
            num += u[i] * ke_u;
            den += u[i] * kg_u;
        }
        if den <= 0.0 || !num.is_finite() || !den.is_finite() {
            return Err(ElasticError::InvalidMaterial(
                "buckling Rayleigh quotient is not positive".into(),
            ));
        }
        lam = num / den;
        if (lam - p_old).abs() <= 1e-12 * lam.abs().max(1.0) {
            break;
        }
        p_old = lam;
    }
    Ok(Force::new(lam))
}
