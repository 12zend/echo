//! Local bifurcations: normal forms (saddle-node, pitchfork, Hopf) and
//! continuation of a one-dimensional equilibrium branch.
//!
//! Terms: PH-19-024

use echo_core::units::Dimensionless;

use super::DynamicsError;

/// A one-dimensional equilibrium and its linear growth rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Equilibrium1D {
    /// Equilibrium state `x*`.
    pub state: Dimensionless,
    /// Linear growth rate `f'(x*)`; negative is linearly stable.
    pub linear_rate: Dimensionless,
}

impl Equilibrium1D {
    /// Whether the equilibrium is linearly stable (`f'(x*) < 0`).
    ///
    /// Terms: PH-19-024
    pub fn is_stable(&self) -> bool {
        self.linear_rate.value() < 0.0
    }
}

/// Equilibria of the saddle-node normal form `dx/dt = μ + x²`.
///
/// For `μ < 0` there are two equilibria `x = ±√(−μ)` (the minus branch stable);
/// for `μ > 0` there are none; at `μ = 0` one semistable point `x = 0` with zero
/// linear rate is returned.
///
/// Terms: PH-19-024
pub fn saddle_node_equilibria(mu: Dimensionless) -> Vec<Equilibrium1D> {
    let mu_v = mu.value();
    if mu_v < 0.0 {
        let x = (-mu_v).sqrt();
        vec![
            Equilibrium1D {
                state: Dimensionless::new(-x),
                linear_rate: Dimensionless::new(-2.0 * x),
            },
            Equilibrium1D {
                state: Dimensionless::new(x),
                linear_rate: Dimensionless::new(2.0 * x),
            },
        ]
    } else if mu_v == 0.0 {
        vec![Equilibrium1D {
            state: Dimensionless::new(0.0),
            linear_rate: Dimensionless::new(0.0),
        }]
    } else {
        Vec::new()
    }
}

/// Equilibria of the pitchfork normal form `dx/dt = μ x − x³`.
///
/// `x = 0` exists for every `μ` with rate `μ`. For `μ > 0` the two symmetric
/// equilibria `x = ±√μ` appear with rate `−2μ` (stable), while `x = 0` becomes
/// unstable.
///
/// Terms: PH-19-024
pub fn pitchfork_equilibria(mu: Dimensionless) -> Vec<Equilibrium1D> {
    let mu_v = mu.value();
    let mut out = vec![Equilibrium1D {
        state: Dimensionless::new(0.0),
        linear_rate: Dimensionless::new(mu_v),
    }];
    if mu_v > 0.0 {
        let x = mu_v.sqrt();
        out.push(Equilibrium1D {
            state: Dimensionless::new(-x),
            linear_rate: Dimensionless::new(-2.0 * mu_v),
        });
        out.push(Equilibrium1D {
            state: Dimensionless::new(x),
            linear_rate: Dimensionless::new(-2.0 * mu_v),
        });
    }
    out
}

/// Limit cycle of the Hopf normal form `r' = μ r − r³`, `θ' = ω`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HopfCycle {
    /// Radius `√μ` of the stable limit cycle.
    pub radius: Dimensionless,
    /// Angular frequency `ω`.
    pub angular_frequency: Dimensionless,
    /// Period `2π / ω` in normalised time.
    pub period: Dimensionless,
}

/// Limit cycle of the Hopf normal form for `μ > 0`; `None` for `μ ≤ 0`.
///
/// Terms: PH-19-024, PH-19-025
pub fn hopf_limit_cycle(
    mu: Dimensionless,
    omega: Dimensionless,
) -> Result<Option<HopfCycle>, DynamicsError> {
    if omega.value().is_nan() || omega.value() <= 0.0 {
        return Err(DynamicsError::NonPositiveParameter);
    }
    let mu_v = mu.value();
    if mu_v <= 0.0 {
        return Ok(None);
    }
    let radius = mu_v.sqrt();
    Ok(Some(HopfCycle {
        radius: Dimensionless::new(radius),
        angular_frequency: omega,
        period: Dimensionless::new(2.0 * std::f64::consts::PI / omega.value()),
    }))
}

/// Cartesian RHS of the Hopf normal form in normalised coordinates:
/// `x' = μ x − ω y − (x² + y²) x`, `y' = ω x + μ y − (x² + y²) y`.
///
/// Terms: PH-19-024, PH-19-025
pub fn hopf_rhs(
    state: [Dimensionless; 2],
    mu: Dimensionless,
    omega: Dimensionless,
) -> [Dimensionless; 2] {
    let (x, y) = (state[0].value(), state[1].value());
    let (mu_v, omega_v) = (mu.value(), omega.value());
    let r2 = x * x + y * y;
    [
        Dimensionless::new(mu_v * x - omega_v * y - r2 * x),
        Dimensionless::new(omega_v * x + mu_v * y - r2 * y),
    ]
}

/// One point on a numerically continued equilibrium branch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BranchPoint {
    /// Parameter value `μ`.
    pub parameter: Dimensionless,
    /// Equilibrium state `x*(μ)`.
    pub state: Dimensionless,
    /// Linear growth rate `∂f/∂x` at the equilibrium.
    pub linear_rate: Dimensionless,
}

/// Continues a scalar equilibrium branch `f(x; μ) = 0` from `parameter_start`
/// to `parameter_end` with Newton corrections seeded by the previous point.
///
/// The closures take `(μ, x)` and return `f` and `∂f/∂x`. Fails with
/// `DidNotConverge` where the branch has a vertical tangent or a singular
/// Jacobian (e.g. exactly at a transcritical point).
///
/// Terms: PH-19-024
pub fn continue_scalar_equilibrium<F, J>(
    rhs: F,
    linear_rate: J,
    parameter_start: Dimensionless,
    parameter_end: Dimensionless,
    steps: usize,
    initial_state: Dimensionless,
) -> Result<Vec<BranchPoint>, DynamicsError>
where
    F: Fn(Dimensionless, Dimensionless) -> Dimensionless,
    J: Fn(Dimensionless, Dimensionless) -> Dimensionless,
{
    if steps == 0 {
        return Err(DynamicsError::OutOfRange);
    }
    let mut out = Vec::with_capacity(steps + 1);
    let mut x = initial_state;
    for k in 0..=steps {
        let frac = k as f64 / steps as f64;
        let mu = Dimensionless::new(
            parameter_start.value() + frac * (parameter_end.value() - parameter_start.value()),
        );
        x = newton_equilibrium(&rhs, &linear_rate, mu, x)?;
        let rate = linear_rate(mu, x);
        out.push(BranchPoint {
            parameter: mu,
            state: x,
            linear_rate: rate,
        });
    }
    Ok(out)
}

fn newton_equilibrium<F, J>(
    rhs: &F,
    linear_rate: &J,
    mu: Dimensionless,
    initial: Dimensionless,
) -> Result<Dimensionless, DynamicsError>
where
    F: Fn(Dimensionless, Dimensionless) -> Dimensionless,
    J: Fn(Dimensionless, Dimensionless) -> Dimensionless,
{
    let mut x = initial;
    for _ in 0..80 {
        let f = rhs(mu, x).value();
        let j = linear_rate(mu, x).value();
        if j.abs() < 1.0e-14 || !j.is_finite() {
            return Err(DynamicsError::DidNotConverge);
        }
        let dx = f / j;
        x = Dimensionless::new(x.value() - dx);
        if dx.abs() < 1.0e-13 {
            return Ok(x);
        }
    }
    Err(DynamicsError::DidNotConverge)
}
