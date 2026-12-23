//! Coupled linear oscillators with a general mass matrix and stiffness matrix.
//!
//! The system is
//!
//! ```text
//! M x'' + K x = 0
//! ```
//!
//! where `M = diag(m_1, ..., m_n)` and `K` is symmetric (not necessarily
//! diagonal or with equal springs). The normal modes solve the generalized
//! symmetric eigenvalue problem
//!
//! ```text
//! K phi = omega^2 M phi.
//! ```
//!
//! The implementation transforms to `A = M^(-1/2) K M^(-1/2)`, diagonalises the
//! symmetric matrix `A` with cyclic Jacobi rotations, transforms the
//! eigenvectors back, and normalises each mode shape to unit maximum absolute
//! displacement component. Frequencies are sorted in ascending order. Time
//! integration uses velocity Verlet on `x'' = -M^(-1) K x`.
//!
//! Terms: PH-03-046, PH-03-057

use echo_core::units::{Acceleration, Dimensionless, Energy, Length, Mass, Time, Velocity};

use crate::oscillator::SpringConstant;

use super::{AngularFrequency, OscillationError, ensure_finite, ensure_positive};

/// Normal modes of a coupled oscillator.
///
/// `shapes[k][i]` is the dimensionless displacement amplitude of mass `i` in
/// mode `k` (maximum absolute component equal to 1). Modes are ordered by
/// increasing frequency.
///
/// Terms: PH-03-046, PH-03-057
#[derive(Debug, Clone, PartialEq)]
pub struct CoupledModes {
    /// Angular frequencies `omega_k` (rad s^-1), ascending.
    pub frequencies: Vec<AngularFrequency>,
    /// Mode shapes with one component per mass.
    pub shapes: Vec<Vec<Dimensionless>>,
}

/// A linear system of `n` masses coupled by a symmetric stiffness matrix.
///
/// Terms: PH-03-046, PH-03-057
#[derive(Debug, Clone, PartialEq)]
pub struct CoupledOscillator {
    masses: Vec<Mass>,
    stiffness: Vec<Vec<SpringConstant>>,
}

impl CoupledOscillator {
    /// Creates a coupled oscillator from positive masses and a symmetric
    /// stiffness matrix.
    ///
    /// # Errors
    ///
    /// Returns an [`OscillationError`] when the input is empty, rectangularly
    /// inconsistent, contains non-finite values, non-positive masses, or a
    /// stiffness matrix that is not symmetric within `1e-12` relative tolerance.
    ///
    /// Terms: PH-03-046, PH-03-057
    #[allow(clippy::needless_range_loop)]
    pub fn new(
        masses: Vec<Mass>,
        stiffness: Vec<Vec<SpringConstant>>,
    ) -> Result<Self, OscillationError> {
        let n = masses.len();
        if n == 0 {
            return Err(OscillationError::OutOfRange { name: "masses" });
        }
        if stiffness.len() != n || stiffness.iter().any(|row| row.len() != n) {
            return Err(OscillationError::OutOfRange { name: "stiffness" });
        }
        for mass in &masses {
            ensure_positive(mass.value(), "mass")?;
        }
        for row in &stiffness {
            for value in row {
                ensure_finite(value.value(), "stiffness")?;
            }
        }
        for i in 0..n {
            for j in (i + 1)..n {
                let a = stiffness[i][j].value();
                let b = stiffness[j][i].value();
                let scale = a.abs().max(b.abs()).max(1.0);
                if (a - b).abs() > 1e-12 * scale {
                    return Err(OscillationError::OutOfRange { name: "stiffness" });
                }
            }
        }
        Ok(Self { masses, stiffness })
    }

    /// Number of masses (degrees of freedom).
    ///
    /// Terms: PH-03-046, PH-03-057
    pub fn len(&self) -> usize {
        self.masses.len()
    }

    /// Whether the system has no masses (never true for a constructed system).
    ///
    /// Terms: PH-03-046, PH-03-057
    pub fn is_empty(&self) -> bool {
        self.masses.is_empty()
    }

    /// Masses (kg).
    ///
    /// Terms: PH-03-046, PH-03-057
    pub fn masses(&self) -> &[Mass] {
        &self.masses
    }

    /// Stiffness matrix (N m^-1).
    ///
    /// Terms: PH-03-046, PH-03-057
    pub fn stiffness(&self) -> &[Vec<SpringConstant>] {
        &self.stiffness
    }

    /// Computes all normal modes via the symmetric eigenvalue problem
    /// `M^(-1/2) K M^(-1/2) u = omega^2 u`.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::OutOfRange`] if `K` has a significantly
    /// negative eigenvalue (< `-1e-10` times the largest diagonal magnitude), or
    /// [`OscillationError::NotConverged`] if the Jacobi rotations do not
    /// converge.
    ///
    /// Terms: PH-03-046, PH-03-057
    #[allow(clippy::needless_range_loop)]
    pub fn modes(&self) -> Result<CoupledModes, OscillationError> {
        let n = self.masses.len();
        let mass_values: Vec<f64> = self.masses.iter().map(|m| m.value()).collect();
        let inv_sqrt_mass: Vec<f64> = mass_values.iter().map(|m| m.sqrt().recip()).collect();
        let mut a = vec![vec![0.0; n]; n];
        let mut scale = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let value = self.stiffness[i][j].value() * inv_sqrt_mass[i] * inv_sqrt_mass[j];
                a[i][j] = value;
                scale = scale.max(value.abs());
            }
        }
        // Symmetrise tiny asymmetries already rejected by the constructor.
        for i in 0..n {
            for j in (i + 1)..n {
                let average = 0.5 * (a[i][j] + a[j][i]);
                a[i][j] = average;
                a[j][i] = average;
            }
        }
        let (eigenvalues, eigenvectors) = jacobi_eigen_symmetric(&mut a)?;
        let negative_tolerance = 1e-10 * scale.max(1.0);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| eigenvalues[i].total_cmp(&eigenvalues[j]));
        let mut frequencies = Vec::with_capacity(n);
        let mut shapes = Vec::with_capacity(n);
        for &index in &order {
            let lambda = eigenvalues[index];
            if lambda < -negative_tolerance {
                return Err(OscillationError::OutOfRange { name: "stiffness" });
            }
            frequencies.push(AngularFrequency::new(lambda.max(0.0).sqrt()));
            let mut shape: Vec<f64> = (0..n)
                .map(|i| eigenvectors[i][index] * inv_sqrt_mass[i])
                .collect();
            let max_abs = shape
                .iter()
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            if max_abs > 0.0 {
                for value in &mut shape {
                    *value /= max_abs;
                }
            }
            // Deterministic sign: the first clearly non-zero component is positive.
            if let Some(first) = shape.iter().find(|value| value.abs() > 1e-12) {
                if *first < 0.0 {
                    for value in &mut shape {
                        *value = -*value;
                    }
                }
            }
            shapes.push(shape.into_iter().map(Dimensionless::new).collect());
        }
        Ok(CoupledModes {
            frequencies,
            shapes,
        })
    }

    /// Accelerations `a = -M^(-1) K x`.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::OutOfRange`] if the state length differs from
    /// the number of masses, or [`OscillationError::NonFinite`] for non-finite
    /// values.
    ///
    /// Terms: PH-03-046, PH-03-057
    #[allow(clippy::needless_range_loop)]
    pub fn acceleration(&self, x: &[Length]) -> Result<Vec<Acceleration>, OscillationError> {
        let n = self.masses.len();
        if x.len() != n {
            return Err(OscillationError::OutOfRange { name: "x" });
        }
        for value in x {
            ensure_finite(value.value(), "x")?;
        }
        let mut acceleration = Vec::with_capacity(n);
        for i in 0..n {
            let mut force = 0.0;
            for j in 0..n {
                force += self.stiffness[i][j].value() * x[j].value();
            }
            acceleration.push(Acceleration::new(-force / self.masses[i].value()));
        }
        Ok(acceleration)
    }

    /// One velocity-Verlet step updating `x` and `v` in place.
    ///
    /// # Errors
    ///
    /// Returns an [`OscillationError`] for mismatched lengths, non-finite state
    /// or a non-finite time step.
    ///
    /// Terms: PH-03-046, PH-03-057
    pub fn verlet_step(
        &self,
        x: &mut [Length],
        v: &mut [Velocity],
        dt: Time,
    ) -> Result<(), OscillationError> {
        let h = dt.value();
        ensure_finite(h, "dt")?;
        if x.len() != self.masses.len() || v.len() != self.masses.len() {
            return Err(OscillationError::OutOfRange { name: "state" });
        }
        for value in v.iter() {
            ensure_finite(value.value(), "v")?;
        }
        let a0 = self.acceleration(x)?;
        let mut x_next = Vec::with_capacity(x.len());
        for i in 0..x.len() {
            let xi = x[i].value() + v[i].value() * h + 0.5 * a0[i].value() * h * h;
            ensure_finite(xi, "x")?;
            x_next.push(Length::new(xi));
        }
        let a1 = self.acceleration(&x_next)?;
        for i in 0..x.len() {
            x[i] = x_next[i];
            let vi = v[i].value() + 0.5 * (a0[i].value() + a1[i].value()) * h;
            v[i] = Velocity::new(vi);
        }
        Ok(())
    }

    /// Total energy `1/2 v^T M v + 1/2 x^T K x`.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::OutOfRange`] for mismatched lengths.
    ///
    /// Terms: PH-03-046, PH-03-057
    pub fn energy(&self, x: &[Length], v: &[Velocity]) -> Result<Energy, OscillationError> {
        let n = self.masses.len();
        if x.len() != n || v.len() != n {
            return Err(OscillationError::OutOfRange { name: "state" });
        }
        let mut kinetic = 0.0;
        let mut potential = 0.0;
        for i in 0..n {
            kinetic += 0.5 * self.masses[i].value() * v[i].value() * v[i].value();
            for j in 0..n {
                potential += 0.5 * self.stiffness[i][j].value() * x[i].value() * x[j].value();
            }
        }
        Ok(Energy::new(kinetic + potential))
    }
}

/// Cyclic Jacobi diagonalisation of a real symmetric matrix.
///
/// Returns `(eigenvalues, eigenvectors)` where column `k` of `eigenvectors` is
/// the orthonormal eigenvector for `eigenvalues[k]`.
#[allow(clippy::needless_range_loop)]
fn jacobi_eigen_symmetric(
    a: &mut [Vec<f64>],
) -> Result<(Vec<f64>, Vec<Vec<f64>>), OscillationError> {
    let n = a.len();
    let mut eigenvectors = vec![vec![0.0; n]; n];
    for i in 0..n {
        eigenvectors[i][i] = 1.0;
    }
    let mut scale = 0.0_f64;
    for row in a.iter() {
        for value in row {
            scale = scale.max(value.abs());
        }
    }
    if scale == 0.0 {
        return Ok((vec![0.0; n], eigenvectors));
    }
    let tolerance = 1e-14 * scale;
    let mut converged = false;
    for _sweep in 0..100 {
        let mut off_diagonal = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                off_diagonal += a[i][j] * a[i][j];
            }
        }
        if off_diagonal.sqrt() <= tolerance {
            converged = true;
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() <= 1e-300 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let app = a[p][p];
                let aqq = a[q][q];
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }
                for r in 0..n {
                    let vrp = eigenvectors[r][p];
                    let vrq = eigenvectors[r][q];
                    eigenvectors[r][p] = c * vrp - s * vrq;
                    eigenvectors[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    if !converged {
        let mut off_diagonal = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                off_diagonal += a[i][j] * a[i][j];
            }
        }
        if off_diagonal.sqrt() > 10.0 * tolerance {
            return Err(OscillationError::NotConverged {
                name: "coupled_modes",
            });
        }
    }
    let eigenvalues = (0..n).map(|i| a[i][i]).collect();
    Ok((eigenvalues, eigenvectors))
}
