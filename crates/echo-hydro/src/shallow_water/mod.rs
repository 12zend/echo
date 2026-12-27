//! One- and two-dimensional shallow-water flow (PH-05-039, PH-05-067, PH-05-068,
//! PH-05-038).
//!
//! The solver integrates the depth-averaged shallow-water equations
//! `h_t + div(h u) = 0`,
//! `(h u)_t + div(h u u + g h^2/2 I) = -g h grad b + friction + Coriolis`,
//! on a structured Cartesian grid with a finite-volume scheme. The bed `b` is stored
//! at cell centres and treated with hydrostatic reconstruction (Audusse et al., 2004,
//! *SIAM J. Sci. Comput.* 26, 272–297; the text is not verified here), which keeps a
//! lake at rest, including wet/dry shorelines, well balanced. Advection is first or
//! second order (MUSCL with an MC limiter) in space and second order (SSP-RK2) in
//! time. Wet/dry interfaces are tracked by a depth threshold and a non-negative HLL
//! flux. Manning bottom friction and the Coriolis term are source terms.
//!
//! Scope and limits: the shallow-water approximation is non-dispersive; it applies
//! when the wavelength is much larger than the depth. Dispersion, vertical structure,
//! turbulence, air entrainment and three-dimensional breaking are out of scope
//! (PH-05-039 §11, PH-05-067 §11). Breaking is represented only through the shock
//! (bore) that the conservative scheme resolves (PH-05-038 as a bore approximation).
//!
//! Terms: PH-05-039, PH-05-067, PH-05-068, PH-05-038

pub mod channel;
pub mod riemann;
pub mod solver;
pub mod tsunami;

use echo_core::units::{Acceleration, Dim, Frequency, Length, Quantity, Velocity};
use typenum::{N1, P2, Z0};

/// Discharge per unit width `q = h u`, units m^2 s^-1.
///
/// Terms: PH-05-067, PH-05-068
pub type UnitDischarge<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Manning's roughness coefficient `n`, in SI units `s m^-1/3`.
///
/// The dimension has a fractional length exponent, which the integer-exponent
/// `echo_core::units::Quantity` cannot express directly, so this is a small newtype
/// that keeps the unit explicit.
///
/// Terms: PH-05-068
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct ManningRoughness(f64);

impl ManningRoughness {
    /// Creates a roughness coefficient from a value in `s m^-1/3`.
    ///
    /// Terms: PH-05-068
    #[inline]
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    /// Returns the value in `s m^-1/3`.
    ///
    /// Terms: PH-05-068
    #[inline]
    pub fn value(self) -> f64 {
        self.0
    }
}

/// Errors from the shallow-water solver and channel relations.
///
/// Terms: PH-05-039, PH-05-067, PH-05-068
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShallowWaterError {
    /// A grid dimension or spacing is zero, negative or not finite.
    InvalidGrid,
    /// A bed or state array has the wrong length or a non-finite / negative value.
    InvalidField,
    /// A configuration parameter (gravity, CFL, roughness, threshold) is invalid.
    InvalidConfig,
    /// A time step is negative, non-finite or too large for the CFL condition.
    InvalidTimeStep,
    /// A scalar root-finder or ODE step failed to converge.
    NoConvergence,
    /// The requested channel relation is outside its applicability range.
    OutOfRange,
}

impl std::fmt::Display for ShallowWaterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidGrid => write!(
                f,
                "grid dimensions and spacings must be positive and finite"
            ),
            Self::InvalidField => write!(f, "field has invalid length or values"),
            Self::InvalidConfig => write!(f, "invalid shallow-water configuration"),
            Self::InvalidTimeStep => write!(f, "invalid or unstable time step"),
            Self::NoConvergence => write!(f, "iteration did not converge"),
            Self::OutOfRange => write!(f, "value is outside the applicability range"),
        }
    }
}

impl std::error::Error for ShallowWaterError {}

/// Structured Cartesian grid with cell-centred finite volumes.
///
/// Terms: PH-05-039
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    nx: usize,
    ny: usize,
    dx: Length<f64>,
    dy: Length<f64>,
}

impl Grid {
    /// Builds a grid with `nx` by `ny` cells of size `dx` by `dy`.
    ///
    /// Terms: PH-05-039
    pub fn new(
        nx: usize,
        ny: usize,
        dx: Length<f64>,
        dy: Length<f64>,
    ) -> Result<Self, ShallowWaterError> {
        let x = dx.value();
        let y = dy.value();
        if nx == 0 || ny == 0 || !x.is_finite() || !y.is_finite() || x <= 0.0 || y <= 0.0 {
            return Err(ShallowWaterError::InvalidGrid);
        }
        Ok(Self { nx, ny, dx, dy })
    }

    /// Number of cells in x.
    ///
    /// Terms: PH-05-039
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Number of cells in y.
    ///
    /// Terms: PH-05-039
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Cell spacing in x.
    ///
    /// Terms: PH-05-039
    pub fn dx(&self) -> Length<f64> {
        self.dx
    }

    /// Cell spacing in y.
    ///
    /// Terms: PH-05-039
    pub fn dy(&self) -> Length<f64> {
        self.dy
    }

    /// Total number of cells.
    ///
    /// Terms: PH-05-039
    pub fn cell_count(&self) -> usize {
        self.nx * self.ny
    }

    /// x coordinate of the centre of column `i` (cells start at x = 0).
    ///
    /// Terms: PH-05-039
    pub fn centre_x(&self, i: usize) -> Length<f64> {
        Length::new((i as f64 + 0.5) * self.dx.value())
    }

    /// y coordinate of the centre of row `j` (cells start at y = 0).
    ///
    /// Terms: PH-05-039
    pub fn centre_y(&self, j: usize) -> Length<f64> {
        Length::new((j as f64 + 0.5) * self.dy.value())
    }
}

/// Spatial reconstruction order.
///
/// Terms: PH-05-039
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpatialOrder {
    /// Piecewise-constant face values (first order).
    First,
    /// MUSCL reconstruction with a monotonised central limiter (second order).
    Second,
}

/// Boundary condition on one side of the grid.
///
/// Terms: PH-05-039
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryCondition {
    /// Solid wall (zero normal velocity; reflected normal momentum).
    Closed,
    /// Zero-gradient outflow (ghost state copies the interior). Only for water that leaves: what flows in is
    /// extrapolated from inside, and with a returning flow the volume can grow without bound. See [`Self::Sea`].
    Transmissive,
    /// Water outside with a known state. Waves from inside pass out into it, and it drives what comes in.
    Sea {
        /// Height of the surface outside, on the scale of the bed.
        surface: Length<f64>,
        /// Speed of the water outside towards the grid.
        inflow: Velocity<f64>,
    },
    /// Periodic wrap.
    Periodic,
}

/// Boundary conditions on the four sides of the grid.
///
/// Terms: PH-05-039
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Boundaries {
    /// West (x-min) side.
    pub west: BoundaryCondition,
    /// East (x-max) side.
    pub east: BoundaryCondition,
    /// South (y-min) side.
    pub south: BoundaryCondition,
    /// North (y-max) side.
    pub north: BoundaryCondition,
}

impl Boundaries {
    /// All four sides have the same condition.
    ///
    /// Terms: PH-05-039
    pub const fn all(condition: BoundaryCondition) -> Self {
        Self {
            west: condition,
            east: condition,
            south: condition,
            north: condition,
        }
    }

    /// All four sides are closed walls.
    ///
    /// Terms: PH-05-039
    pub const fn closed() -> Self {
        Self::all(BoundaryCondition::Closed)
    }

    /// All four sides are transmissive.
    ///
    /// Terms: PH-05-039
    pub const fn transmissive() -> Self {
        Self::all(BoundaryCondition::Transmissive)
    }

    /// All four sides are periodic.
    ///
    /// Terms: PH-05-039
    pub const fn periodic() -> Self {
        Self::all(BoundaryCondition::Periodic)
    }
}

/// Configuration of the shallow-water solver.
///
/// Values are passed in; no physical default is hidden here. `ShallowWaterConfig::new`
/// only sets neutral numerical defaults (second order, CFL 0.4, dry threshold 1e-12 m,
/// zero Coriolis frequency, closed boundaries, no friction).
///
/// Terms: PH-05-039, PH-05-068
#[derive(Debug, Clone, PartialEq)]
pub struct ShallowWaterConfig {
    /// Gravitational acceleration `g`.
    pub gravity: Acceleration<f64>,
    /// Manning roughness `n`; `None` means frictionless.
    pub manning: Option<ManningRoughness>,
    /// Coriolis parameter `f` (signed; zero on a non-rotating frame).
    pub coriolis_frequency: Frequency<f64>,
    /// Spatial reconstruction order.
    pub order: SpatialOrder,
    /// Courant number used by [`solver::ShallowWater2D::advance`] and
    /// [`solver::ShallowWater2D::max_stable_dt`].
    pub cfl: f64,
    /// Depth below which a cell is treated as dry for velocity reconstruction and
    /// friction. Mass is still conserved exactly; this only affects fluxes/velocities.
    pub dry_threshold: Length<f64>,
    /// Boundary conditions.
    pub boundaries: Boundaries,
}

impl ShallowWaterConfig {
    /// Creates a neutral configuration with the given gravity.
    ///
    /// Terms: PH-05-039
    pub fn new(gravity: Acceleration<f64>) -> Self {
        Self {
            gravity,
            manning: None,
            coriolis_frequency: Frequency::new(0.0),
            order: SpatialOrder::Second,
            cfl: 0.4,
            dry_threshold: Length::new(1.0e-12),
            boundaries: Boundaries::closed(),
        }
    }
}
