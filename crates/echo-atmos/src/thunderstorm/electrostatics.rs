//! Finite-difference electrostatics solvers used by the thunder models.
//!
//! The solvers use second-order central differences on uniform grids:
//!
//! - [`solve_poisson_planar`]: 1D planar Poisson equation with Dirichlet potentials.
//! - [`solve_poisson_spherical`]: radial Poisson equation with spherical symmetry
//!   (`(1/r^2) d/dr(r^2 dphi/dr) = -rho/eps0`) and a fixed outer potential.
//! - [`LaplaceGrid2D`]: 2D Laplace equation with arbitrary fixed interior and boundary
//!   nodes, relaxed by successive over-relaxation (SOR). Used by the dielectric
//!   breakdown model.
//!
//! Terms: PH-09-024, PH-09-025

use echo_core::units::Length;

use super::{
    ChargeDensity, ElectricField, ElectricPotential, Permittivity, ThunderstormError, finite,
};

/// Solves the 1D planar Poisson equation `d^2 phi/dx^2 = -rho/eps0` on a uniform
/// node grid with Dirichlet potentials at both ends.
///
/// `charge_density` has one value per grid node; `spacing` is the node spacing.
/// Nodes 0 and `n-1` carry `phi_left` and `phi_right`; the interior values are
/// returned. The equation is discretized as
/// `(-phi_{i-1} + 2 phi_i - phi_{i+1}) / dx^2 = rho_i / eps0`.
///
/// Terms: PH-09-024
pub fn solve_poisson_planar(
    charge_density: &[ChargeDensity],
    spacing: Length,
    permittivity: Permittivity,
    phi_left: ElectricPotential,
    phi_right: ElectricPotential,
) -> Result<Vec<ElectricPotential>, ThunderstormError> {
    let n = charge_density.len();
    if n < 3 {
        return Err(ThunderstormError::Degenerate(
            "planar Poisson grid needs at least 3 nodes",
        ));
    }
    let dx = spacing.value();
    let eps = permittivity.value();
    if dx <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "grid spacing must be positive",
        ));
    }
    if eps <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "permittivity must be positive",
        ));
    }
    finite(phi_left.value(), "left potential")?;
    finite(phi_right.value(), "right potential")?;
    for rho in charge_density {
        finite(rho.value(), "charge density")?;
    }

    let m = n - 2;
    let scale = dx * dx / eps;
    let mut lower = vec![-1.0_f64; m];
    let mut diag = vec![2.0_f64; m];
    let mut upper = vec![-1.0_f64; m];
    let mut rhs = vec![0.0_f64; m];
    lower[0] = 0.0;
    upper[m - 1] = 0.0;
    for k in 0..m {
        rhs[k] = scale * charge_density[k + 1].value();
    }
    rhs[0] += phi_left.value();
    rhs[m - 1] += phi_right.value();
    let interior = thomas(&mut lower, &mut diag, &mut upper, &mut rhs)?;

    let mut phi = Vec::with_capacity(n);
    phi.push(phi_left);
    for value in interior {
        phi.push(ElectricPotential::new(value));
    }
    phi.push(phi_right);
    Ok(phi)
}

/// Computes face electric fields `E_{i+1/2} = -(phi_{i+1} - phi_i) / dx` from node
/// potentials. The returned vector has `phi.len() - 1` entries.
///
/// Terms: PH-09-024
pub fn electric_field_from_potential(
    phi: &[ElectricPotential],
    spacing: Length,
) -> Result<Vec<ElectricField>, ThunderstormError> {
    if phi.len() < 2 {
        return Err(ThunderstormError::Degenerate(
            "electric field needs at least 2 potential nodes",
        ));
    }
    let dx = spacing.value();
    if dx <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "grid spacing must be positive",
        ));
    }
    for p in phi {
        finite(p.value(), "potential")?;
    }
    let mut fields = Vec::with_capacity(phi.len() - 1);
    for i in 0..phi.len() - 1 {
        let e = -(phi[i + 1].value() - phi[i].value()) / dx;
        fields.push(ElectricField::new(e));
    }
    Ok(fields)
}

/// Solves the radial Poisson equation with spherical symmetry,
/// `(1/r^2) d/dr(r^2 dphi/dr) = -rho/eps0`, on a uniform node grid
/// `r_i = i dr`, `i = 0..n`.
///
/// `charge_density` has one value per node. The value at the outermost node is
/// set to `phi_outer`; the origin uses the regular symmetry condition
/// `dphi/dr(0) = 0`.
///
/// Terms: PH-09-024
pub fn solve_poisson_spherical(
    charge_density: &[ChargeDensity],
    spacing: Length,
    permittivity: Permittivity,
    phi_outer: ElectricPotential,
) -> Result<Vec<ElectricPotential>, ThunderstormError> {
    let n = charge_density.len();
    if n < 3 {
        return Err(ThunderstormError::Degenerate(
            "spherical Poisson grid needs at least 3 nodes",
        ));
    }
    let dr = spacing.value();
    let eps = permittivity.value();
    if dr <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "grid spacing must be positive",
        ));
    }
    if eps <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "permittivity must be positive",
        ));
    }
    finite(phi_outer.value(), "outer potential")?;
    for rho in charge_density {
        finite(rho.value(), "charge density")?;
    }

    let m = n - 1;
    let scale = dr * dr / eps;
    let mut lower = vec![0.0_f64; m];
    let mut diag = vec![0.0_f64; m];
    let mut upper = vec![0.0_f64; m];
    let mut rhs = vec![0.0_f64; m];

    // Node 0: radial Laplacian at r = 0 is 3 phi'' = 6 (phi_1 - phi_0) / dr^2.
    diag[0] = 6.0;
    upper[0] = -6.0;
    rhs[0] = scale * charge_density[0].value();

    for i in 1..m {
        let fi = i as f64;
        lower[i] = -(fi - 1.0) / fi;
        diag[i] = 2.0;
        upper[i] = -(fi + 1.0) / fi;
        rhs[i] = scale * charge_density[i].value();
    }
    if m >= 2 {
        // The last unknown is at r = (n-2) dr and sees the fixed outer node.
        let i = m - 1;
        let fi = i as f64;
        rhs[i] += ((fi + 1.0) / fi) * phi_outer.value();
        upper[i] = 0.0;
    }
    let interior = thomas(&mut lower, &mut diag, &mut upper, &mut rhs)?;

    let mut phi: Vec<ElectricPotential> =
        interior.into_iter().map(ElectricPotential::new).collect();
    phi.push(phi_outer);
    Ok(phi)
}

/// Computes node radial electric fields from spherical node potentials.
///
/// At the origin the field is zero by symmetry; interior nodes use the central
/// difference; the outermost node uses a second-order one-sided difference.
///
/// Terms: PH-09-024
pub fn radial_electric_field(
    phi: &[ElectricPotential],
    spacing: Length,
) -> Result<Vec<ElectricField>, ThunderstormError> {
    let n = phi.len();
    if n < 3 {
        return Err(ThunderstormError::Degenerate(
            "radial field needs at least 3 potential nodes",
        ));
    }
    let dr = spacing.value();
    if dr <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "grid spacing must be positive",
        ));
    }
    for p in phi {
        finite(p.value(), "potential")?;
    }
    let mut e = Vec::with_capacity(n);
    e.push(ElectricField::new(0.0));
    for i in 1..n - 1 {
        let value = -(phi[i + 1].value() - phi[i - 1].value()) / (2.0 * dr);
        e.push(ElectricField::new(value));
    }
    // Second-order one-sided derivative at the outer boundary.
    let last =
        -(3.0 * phi[n - 1].value() - 4.0 * phi[n - 2].value() + phi[n - 3].value()) / (2.0 * dr);
    e.push(ElectricField::new(last));
    Ok(e)
}

/// 2D Laplace solver on a uniform rectangular node grid.
///
/// Fixed nodes carry Dirichlet potentials; free nodes are relaxed with SOR.
/// All outer-edge nodes must be fixed before [`LaplaceGrid2D::solve`]. Fixed
/// interior nodes are allowed and are used as the discharge tree electrodes.
///
/// Terms: PH-09-025
#[derive(Debug, Clone)]
pub struct LaplaceGrid2D {
    nx: usize,
    ny: usize,
    spacing: Length,
    potential: Vec<f64>,
    fixed: Vec<bool>,
    omega: f64,
}

impl LaplaceGrid2D {
    /// Creates a grid of `nx * ny` nodes with spacing `spacing`, all free and at
    /// zero potential.
    ///
    /// Terms: PH-09-025
    pub fn new(nx: usize, ny: usize, spacing: Length) -> Result<Self, ThunderstormError> {
        if nx < 3 || ny < 3 {
            return Err(ThunderstormError::Degenerate(
                "2D Laplace grid needs at least 3x3 nodes",
            ));
        }
        let h = spacing.value();
        if h <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "grid spacing must be positive",
            ));
        }
        if nx.checked_mul(ny).is_none() {
            return Err(ThunderstormError::Degenerate("grid size overflow"));
        }
        let n = nx * ny;
        Ok(Self {
            nx,
            ny,
            spacing,
            potential: vec![0.0; n],
            fixed: vec![false; n],
            omega: 1.8,
        })
    }

    /// Number of nodes in x.
    /// Terms: PH-09-024
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Number of nodes in y.
    /// Terms: PH-09-024
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Grid spacing.
    /// Terms: PH-09-024
    pub fn spacing(&self) -> Length {
        self.spacing
    }

    /// Sets the SOR relaxation factor. Returns an error outside `(0, 2)`.
    /// Terms: PH-09-024
    pub fn set_omega(&mut self, omega: f64) -> Result<(), ThunderstormError> {
        if omega <= 0.0 || omega >= 2.0 {
            return Err(ThunderstormError::InvalidInput(
                "SOR relaxation factor must lie in (0, 2)",
            ));
        }
        self.omega = omega;
        Ok(())
    }

    /// Sets a node to a fixed Dirichlet potential.
    ///
    /// Terms: PH-09-025
    pub fn set_fixed(
        &mut self,
        i: usize,
        j: usize,
        value: ElectricPotential,
    ) -> Result<(), ThunderstormError> {
        finite(value.value(), "potential")?;
        let idx = self.index(i, j)?;
        self.potential[idx] = value.value();
        self.fixed[idx] = true;
        Ok(())
    }

    /// Returns whether a node is fixed.
    /// Terms: PH-09-024
    pub fn is_fixed(&self, i: usize, j: usize) -> Result<bool, ThunderstormError> {
        let idx = self.index(i, j)?;
        Ok(self.fixed[idx])
    }

    /// Returns a node potential.
    ///
    /// Terms: PH-09-025
    pub fn potential(&self, i: usize, j: usize) -> Result<ElectricPotential, ThunderstormError> {
        let idx = self.index(i, j)?;
        Ok(ElectricPotential::new(self.potential[idx]))
    }

    /// Returns a node potential as a raw SI value (used internally by the DBM).
    /// Terms: PH-09-024
    pub fn potential_value(&self, i: usize, j: usize) -> Result<f64, ThunderstormError> {
        let idx = self.index(i, j)?;
        Ok(self.potential[idx])
    }

    /// Returns the electric-field vector `(Ex, Ey)` at a node in V/m.
    ///
    /// Interior nodes use central differences; nodes next to a boundary use
    /// second-order one-sided differences. This is exact for linear potentials.
    ///
    /// Terms: PH-09-025
    pub fn electric_field(
        &self,
        i: usize,
        j: usize,
    ) -> Result<(ElectricField, ElectricField), ThunderstormError> {
        self.index(i, j)?;
        let h = self.spacing.value();
        let ex = if i == 0 {
            -(self.potential[self.idx(i + 1, j)] - self.potential[self.idx(i, j)]) / h
        } else if i == self.nx - 1 {
            -(self.potential[self.idx(i, j)] - self.potential[self.idx(i - 1, j)]) / h
        } else {
            -(self.potential[self.idx(i + 1, j)] - self.potential[self.idx(i - 1, j)]) / (2.0 * h)
        };
        let ey = if j == 0 {
            -(self.potential[self.idx(i, j + 1)] - self.potential[self.idx(i, j)]) / h
        } else if j == self.ny - 1 {
            -(self.potential[self.idx(i, j)] - self.potential[self.idx(i, j - 1)]) / h
        } else {
            -(self.potential[self.idx(i, j + 1)] - self.potential[self.idx(i, j - 1)]) / (2.0 * h)
        };
        Ok((ElectricField::new(ex), ElectricField::new(ey)))
    }

    /// Returns the electric-field magnitude at a node in V/m.
    ///
    /// Terms: PH-09-025
    pub fn electric_field_magnitude(
        &self,
        i: usize,
        j: usize,
    ) -> Result<ElectricField, ThunderstormError> {
        let (ex, ey) = self.electric_field(i, j)?;
        Ok(ElectricField::new(
            (ex.value() * ex.value() + ey.value() * ey.value()).sqrt(),
        ))
    }

    /// Relaxes all free nodes with SOR until the maximum potential change per
    /// sweep is at most `tolerance` (in volts).
    ///
    /// Returns the number of sweeps performed. The potential field is kept and
    /// can be reused as the initial guess after fixing more nodes.
    ///
    /// Terms: PH-09-025
    pub fn solve(
        &mut self,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<usize, ThunderstormError> {
        if tolerance <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "tolerance must be positive",
            ));
        }
        if max_iterations == 0 {
            return Err(ThunderstormError::InvalidInput(
                "max_iterations must be positive",
            ));
        }
        // Every edge node must be fixed; free nodes only in the interior.
        for i in 0..self.nx {
            for j in [0, self.ny - 1] {
                if !self.fixed[self.idx(i, j)] {
                    return Err(ThunderstormError::Degenerate(
                        "every outer-edge node must be fixed",
                    ));
                }
            }
        }
        for j in 0..self.ny {
            for i in [0, self.nx - 1] {
                if !self.fixed[self.idx(i, j)] {
                    return Err(ThunderstormError::Degenerate(
                        "every outer-edge node must be fixed",
                    ));
                }
            }
        }

        let omega = self.omega;
        let nx = self.nx;
        for iteration in 0..max_iterations {
            let mut max_delta = 0.0_f64;
            for j in 1..self.ny - 1 {
                for i in 1..nx - 1 {
                    let idx = j * nx + i;
                    if self.fixed[idx] {
                        continue;
                    }
                    let avg = 0.25
                        * (self.potential[idx - 1]
                            + self.potential[idx + 1]
                            + self.potential[idx - nx]
                            + self.potential[idx + nx]);
                    let old = self.potential[idx];
                    let new = old + omega * (avg - old);
                    self.potential[idx] = new;
                    let delta = (new - old).abs();
                    if delta > max_delta {
                        max_delta = delta;
                    }
                }
            }
            if max_delta <= tolerance {
                return Ok(iteration + 1);
            }
        }
        let mut last_delta = 0.0_f64;
        // Recompute one sweep's maximum change to report a meaningful residual.
        for j in 1..self.ny - 1 {
            for i in 1..nx - 1 {
                let idx = j * nx + i;
                if self.fixed[idx] {
                    continue;
                }
                let avg = 0.25
                    * (self.potential[idx - 1]
                        + self.potential[idx + 1]
                        + self.potential[idx - nx]
                        + self.potential[idx + nx]);
                last_delta = last_delta.max((avg - self.potential[idx]).abs());
            }
        }
        Err(ThunderstormError::NotConverged {
            iterations: max_iterations,
            residual: last_delta,
        })
    }

    fn idx(&self, i: usize, j: usize) -> usize {
        j * self.nx + i
    }

    fn index(&self, i: usize, j: usize) -> Result<usize, ThunderstormError> {
        if i >= self.nx || j >= self.ny {
            return Err(ThunderstormError::OutOfRange {
                name: "grid index",
                value: i.max(j) as f64,
                min: 0.0,
                max: (self.nx.max(self.ny) - 1) as f64,
            });
        }
        Ok(self.idx(i, j))
    }
}

/// Solves a tridiagonal linear system in place using the Thomas algorithm.
fn thomas(
    lower: &mut [f64],
    diag: &mut [f64],
    upper: &mut [f64],
    rhs: &mut [f64],
) -> Result<Vec<f64>, ThunderstormError> {
    let n = diag.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if lower.len() != n || upper.len() != n || rhs.len() != n {
        return Err(ThunderstormError::Degenerate(
            "tridiagonal system length mismatch",
        ));
    }
    let mut c = vec![0.0_f64; n];
    let mut d = vec![0.0_f64; n];
    let mut pivot = diag[0];
    if pivot.abs() < 1e-300 {
        return Err(ThunderstormError::Degenerate(
            "zero pivot in tridiagonal solve",
        ));
    }
    c[0] = upper[0] / pivot;
    d[0] = rhs[0] / pivot;
    for i in 1..n {
        pivot = diag[i] - lower[i] * c[i - 1];
        if pivot.abs() < 1e-300 {
            return Err(ThunderstormError::Degenerate(
                "zero pivot in tridiagonal solve",
            ));
        }
        c[i] = upper[i] / pivot;
        d[i] = (rhs[i] - lower[i] * d[i - 1]) / pivot;
    }
    let mut x = vec![0.0_f64; n];
    x[n - 1] = d[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = d[i] - c[i] * x[i + 1];
    }
    Ok(x)
}
