//! 接触熱抵抗を含む 1 次元の 2 物体伝熱（PH-06-038）。
//!
//! - 定常：厚さ `L_1`、`L_2` の二つの平板が接触コンダクタンス `h_c` で接する
//!   複合壁の解析解。熱流束 `q'' = (T_1 − T_2)/(L_1/k_1 + 1/h_c + L_2/k_2)`、
//!   界面の温度跳び `T_{1i} − T_{2i} = q''/h_c`。
//! - 過渡：左右の平板を有限体積に分け、界面の面コンダクタンス
//!   `1/[(Δx_1/2)/k_1 + 1/h_c + (Δx_2/2)/k_2]` を挟んだ陰的 Crank–Nicolson。
//!   外側の面は温度固定。物性（k、ρ、c_p）は左右で異なってよい。
//!   時間の刻みについて 2 次、格子について 2 次の収束を試験で確認する。
//!
//! Terms: PH-06-038

use echo_core::units::{Density, Length, Temperature, Time};

use super::{
    Conductivity, ContactError, HeatFlux, HeatTransferCoefficient, SpecificHeat, require_positive,
};

/// A slab of material for 1D heat conduction.
///
/// Terms: PH-06-038
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Slab {
    /// Thickness, m.
    ///
    /// Terms: PH-06-038
    pub thickness: Length,
    /// Thermal conductivity, W/(m K).
    ///
    /// Terms: PH-06-038
    pub conductivity: Conductivity,
    /// Mass density, kg/m³.
    ///
    /// Terms: PH-06-038
    pub density: Density,
    /// Specific heat capacity, J/(kg K).
    ///
    /// Terms: PH-06-038
    pub specific_heat: SpecificHeat,
}

impl Slab {
    fn validate(&self) -> Result<(), ContactError> {
        require_positive(self.thickness.value(), "slab thickness")?;
        require_positive(self.conductivity.value(), "slab conductivity")?;
        require_positive(self.density.value(), "slab density")?;
        require_positive(self.specific_heat.value(), "slab specific heat")?;
        Ok(())
    }
}

/// Steady solution of two contacting slabs.
///
/// Terms: PH-06-038
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteadyContactResult {
    /// Heat flux from left to right, W/m².
    ///
    /// Terms: PH-06-038
    pub heat_flux: HeatFlux,
    /// Temperature at the left side of the interface, K.
    ///
    /// Terms: PH-06-038
    pub left_interface_temperature: Temperature,
    /// Temperature at the right side of the interface, K.
    ///
    /// Terms: PH-06-038
    pub right_interface_temperature: Temperature,
    /// Temperature jump `T_left_interface − T_right_interface`, K.
    ///
    /// Terms: PH-06-038
    pub temperature_jump: Temperature,
}

/// Steady 1D heat flow through two slabs with an interface conductance.
///
/// # Errors
///
/// Returns [`ContactError::OutOfRange`] for non-positive properties or
/// conductance, or non-finite boundary temperatures.
///
/// Terms: PH-06-038
pub fn steady_contact_slabs(
    left: &Slab,
    right: &Slab,
    conductance: HeatTransferCoefficient,
    left_surface_temperature: Temperature,
    right_surface_temperature: Temperature,
) -> Result<SteadyContactResult, ContactError> {
    left.validate()?;
    right.validate()?;
    require_positive(conductance.value(), "contact conductance")?;
    if !left_surface_temperature.value().is_finite()
        || !right_surface_temperature.value().is_finite()
    {
        return Err(ContactError::OutOfRange {
            quantity: "boundary temperature",
            bound: "finite",
        });
    }
    let k1 = left.conductivity.value();
    let k2 = right.conductivity.value();
    let l1 = left.thickness.value();
    let l2 = right.thickness.value();
    let h = conductance.value();
    let t_left = left_surface_temperature.value();
    let t_right = right_surface_temperature.value();
    let resistance = l1 / k1 + 1.0 / h + l2 / k2;
    let q = (t_left - t_right) / resistance;
    let t_left_face = t_left - q * l1 / k1;
    let t_right_face = t_right + q * l2 / k2;
    Ok(SteadyContactResult {
        heat_flux: HeatFlux::new(q),
        left_interface_temperature: Temperature::new(t_left_face),
        right_interface_temperature: Temperature::new(t_right_face),
        temperature_jump: Temperature::new(t_left_face - t_right_face),
    })
}

/// Complete specification of a transient two-slab contact problem.
///
/// Terms: PH-06-038
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactTransientProblem {
    /// Left slab.
    ///
    /// Terms: PH-06-038
    pub left: Slab,
    /// Right slab.
    ///
    /// Terms: PH-06-038
    pub right: Slab,
    /// Interface contact conductance, W/(m² K).
    ///
    /// Terms: PH-06-038
    pub conductance: HeatTransferCoefficient,
    /// Fixed outer temperature at `x = 0`, K.
    ///
    /// Terms: PH-06-038
    pub left_boundary_temperature: Temperature,
    /// Fixed outer temperature at `x = L_1 + L_2`, K.
    ///
    /// Terms: PH-06-038
    pub right_boundary_temperature: Temperature,
    /// Initial temperature in the left slab, K.
    ///
    /// Terms: PH-06-038
    pub initial_left_temperature: Temperature,
    /// Initial temperature in the right slab, K.
    ///
    /// Terms: PH-06-038
    pub initial_right_temperature: Temperature,
    /// Number of finite-volume cells in the left slab (>= 1).
    ///
    /// Terms: PH-06-038
    pub left_cells: usize,
    /// Number of finite-volume cells in the right slab (>= 1).
    ///
    /// Terms: PH-06-038
    pub right_cells: usize,
    /// Crank-Nicolson time step, s.
    ///
    /// Terms: PH-06-038
    pub time_step: Time,
    /// Number of time steps.
    ///
    /// Terms: PH-06-038
    pub steps: usize,
}

/// Final state of the transient two-slab solve.
///
/// Terms: PH-06-038
#[derive(Debug, Clone, PartialEq)]
pub struct ContactTransientResult {
    /// Cell centre positions in the left slab, m.
    ///
    /// Terms: PH-06-038
    pub left_positions: Vec<Length>,
    /// Cell centre positions in the right slab, m.
    ///
    /// Terms: PH-06-038
    pub right_positions: Vec<Length>,
    /// Final temperatures at the left cell centres, K.
    ///
    /// Terms: PH-06-038
    pub left_temperatures: Vec<Temperature>,
    /// Final temperatures at the right cell centres, K.
    ///
    /// Terms: PH-06-038
    pub right_temperatures: Vec<Temperature>,
    /// Interface heat flux from left to right at the final time, W/m².
    ///
    /// Terms: PH-06-038
    pub interface_flux: HeatFlux,
    /// Extrapolated temperature at the left face of the interface, K.
    ///
    /// Terms: PH-06-038
    pub left_interface_temperature: Temperature,
    /// Extrapolated temperature at the right face of the interface, K.
    ///
    /// Terms: PH-06-038
    pub right_interface_temperature: Temperature,
    /// Interface temperature jump at the final time, K.
    ///
    /// Terms: PH-06-038
    pub interface_jump: Temperature,
    /// Elapsed time, s.
    ///
    /// Terms: PH-06-038
    pub time: Time,
}

fn validate_problem(problem: &ContactTransientProblem) -> Result<(), ContactError> {
    problem.left.validate()?;
    problem.right.validate()?;
    require_positive(problem.conductance.value(), "contact conductance")?;
    require_positive(problem.time_step.value(), "time step")?;
    if problem.left_cells == 0 || problem.right_cells == 0 {
        return Err(ContactError::OutOfRange {
            quantity: "cell count",
            bound: "left_cells >= 1 and right_cells >= 1",
        });
    }
    if problem.steps == 0 {
        return Err(ContactError::OutOfRange {
            quantity: "step count",
            bound: "steps >= 1",
        });
    }
    for v in [
        problem.left_boundary_temperature.value(),
        problem.right_boundary_temperature.value(),
        problem.initial_left_temperature.value(),
        problem.initial_right_temperature.value(),
    ] {
        if !v.is_finite() {
            return Err(ContactError::OutOfRange {
                quantity: "temperature",
                bound: "finite",
            });
        }
    }
    Ok(())
}

fn solve_tridiagonal(
    lower: &[f64],
    diagonal: &mut [f64],
    upper: &[f64],
    rhs: &mut [f64],
) -> Result<Vec<f64>, ContactError> {
    let n = diagonal.len();
    if n == 0 || lower.len() != n || upper.len() != n || rhs.len() != n {
        return Err(ContactError::NoSolution {
            quantity: "tridiagonal system size",
        });
    }
    for i in 1..n {
        if diagonal[i - 1].abs() < 1.0e-300 {
            return Err(ContactError::NoSolution {
                quantity: "tridiagonal pivots",
            });
        }
        let factor = lower[i] / diagonal[i - 1];
        diagonal[i] -= factor * upper[i - 1];
        rhs[i] -= factor * rhs[i - 1];
    }
    if diagonal[n - 1].abs() < 1.0e-300 {
        return Err(ContactError::NoSolution {
            quantity: "tridiagonal pivots",
        });
    }
    let mut x = vec![0.0; n];
    x[n - 1] = rhs[n - 1] / diagonal[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = (rhs[i] - upper[i] * x[i + 1]) / diagonal[i];
    }
    Ok(x)
}

/// Runs the transient Crank-Nicolson two-slab solve.
///
/// # Errors
///
/// Returns [`ContactError::OutOfRange`] for invalid geometry, properties,
/// time step or counts, and [`ContactError::NoSolution`] if the tridiagonal
/// system is singular.
///
/// Terms: PH-06-038
pub fn simulate_contact_transient(
    problem: &ContactTransientProblem,
) -> Result<ContactTransientResult, ContactError> {
    validate_problem(problem)?;
    let n1 = problem.left_cells;
    let n2 = problem.right_cells;
    let n = n1 + n2;
    let l1 = problem.left.thickness.value();
    let l2 = problem.right.thickness.value();
    let k1 = problem.left.conductivity.value();
    let k2 = problem.right.conductivity.value();
    let dx1 = l1 / n1 as f64;
    let dx2 = l2 / n2 as f64;
    let cap1 = problem.left.density.value() * problem.left.specific_heat.value() * dx1;
    let cap2 = problem.right.density.value() * problem.right.specific_heat.value() * dx2;
    let h_contact = problem.conductance.value();

    // Face conductances g[0..n+1]: face 0 is the left outer boundary, face n
    // the right outer boundary, face n1 the contact interface.
    let mut g = vec![0.0; n + 1];
    g[0] = k1 / (0.5 * dx1);
    for value in g.iter_mut().take(n1).skip(1) {
        *value = k1 / dx1;
    }
    g[n1] = 1.0 / (0.5 * dx1 / k1 + 1.0 / h_contact + 0.5 * dx2 / k2);
    for value in g.iter_mut().take(n).skip(n1 + 1) {
        *value = k2 / dx2;
    }
    g[n] = k2 / (0.5 * dx2);

    let mut capacity = vec![0.0; n];
    for c in capacity.iter_mut().take(n1) {
        *c = cap1;
    }
    for c in capacity.iter_mut().skip(n1) {
        *c = cap2;
    }

    let dt = problem.time_step.value();
    let mut temperatures = vec![0.0; n];
    for t in temperatures.iter_mut().take(n1) {
        *t = problem.initial_left_temperature.value();
    }
    for t in temperatures.iter_mut().skip(n1) {
        *t = problem.initial_right_temperature.value();
    }
    let t_left_bc = problem.left_boundary_temperature.value();
    let t_right_bc = problem.right_boundary_temperature.value();

    let mut lower = vec![0.0; n];
    let mut diagonal = vec![0.0; n];
    let mut upper = vec![0.0; n];
    let mut rhs = vec![0.0; n];

    for _ in 0..problem.steps {
        for i in 0..n {
            let g_left = g[i];
            let g_right = g[i + 1];
            let cap_over_dt = capacity[i] / dt;
            lower[i] = if i > 0 { -0.5 * g_left } else { 0.0 };
            diagonal[i] = cap_over_dt + 0.5 * (g_left + g_right);
            upper[i] = if i + 1 < n { -0.5 * g_right } else { 0.0 };
            let mut value = (cap_over_dt - 0.5 * (g_left + g_right)) * temperatures[i];
            if i > 0 {
                value += 0.5 * g_left * temperatures[i - 1];
            }
            if i + 1 < n {
                value += 0.5 * g_right * temperatures[i + 1];
            }
            if i == 0 {
                value += g_left * t_left_bc;
            }
            if i + 1 == n {
                value += g_right * t_right_bc;
            }
            rhs[i] = value;
        }
        let next = solve_tridiagonal(&lower, &mut diagonal, &upper, &mut rhs)?;
        temperatures = next;
    }

    let g_interface = g[n1];
    let flux = g_interface * (temperatures[n1 - 1] - temperatures[n1]);
    let left_face = temperatures[n1 - 1] - flux * (0.5 * dx1 / k1);
    let right_face = temperatures[n1] + flux * (0.5 * dx2 / k2);

    let left_positions = (0..n1)
        .map(|i| Length::new((i as f64 + 0.5) * dx1))
        .collect();
    let right_positions = (0..n2)
        .map(|j| Length::new(l1 + (j as f64 + 0.5) * dx2))
        .collect();
    let left_temperatures = temperatures[..n1]
        .iter()
        .map(|&t| Temperature::new(t))
        .collect();
    let right_temperatures = temperatures[n1..]
        .iter()
        .map(|&t| Temperature::new(t))
        .collect();

    Ok(ContactTransientResult {
        left_positions,
        right_positions,
        left_temperatures,
        right_temperatures,
        interface_flux: HeatFlux::new(flux),
        left_interface_temperature: Temperature::new(left_face),
        right_interface_temperature: Temperature::new(right_face),
        interface_jump: Temperature::new(left_face - right_face),
        time: Time::new(dt * problem.steps as f64),
    })
}
