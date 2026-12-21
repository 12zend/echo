//! Harmonic oscillator: one particle on a spring, `x'' = -(k/m) x` (`docs/01_architecture.md` §3.1).
//!
//! The state is the pair (position, velocity), held in two fields of the state store.
//! The integrator is velocity Verlet (Störmer–Verlet): second order and symplectic.
//!
//! Exact discrete solution, used by the tests as an independent reference. Let
//! `θ = ω h` and `Θ = arccos(1 − θ²/2)`. One velocity-Verlet step satisfies
//! `x_{n+1} − 2 cos Θ · x_n + x_{n−1} = 0`, so from rest at `x_0 = A`:
//!
//! - `x_n = A cos(nΘ)`
//! - `v_n = −A ω (sin Θ / θ) sin(nΘ)`
//!
//! Compared with the continuous solution, the phase error after time `t` is at most
//! `ω t (Θ − θ)` with `Θ − θ ≈ θ³/24`. The velocity amplitude has relative error
//! `1 − sin Θ / θ ≈ θ²/8`. The energy `½mv² + ½kx²` oscillates with relative amplitude
//! `1 − (sin Θ / θ)² ≈ θ²/4` and does not drift.
//!
//! Terms: PH-03-016, PH-01-033, PH-30-023

use core::f64::consts::TAU;

use echo_core::process::{
    Budget, ParamId, Process, ProcessError, StepCtx, StepReport, Tier, WorldView,
};
use echo_core::state::{FieldId, FieldSet, FieldSpec, ProcessId, StateError, StateStore};
use echo_core::terms::{PH_01_033, PH_03_016, PH_30_023, TermId};
use echo_core::units::{
    Acceleration, Dim, Dimension, Energy, Length, Mass, Quantity, Time, Velocity,
};
use typenum::consts::{N1, N2, P1, Z0};

/// Spring constant, M^1 T^-2 (N m^-1 = kg s^-2).
///
/// Terms: PH-03-016
pub type SpringConstant<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

type LengthDim = Dim<P1, Z0, Z0, Z0, Z0, Z0, Z0>;
type VelocityDim = Dim<P1, Z0, N1, Z0, Z0, Z0, Z0>;

const TERMS: &[TermId] = &[PH_03_016, PH_01_033, PH_30_023];

/// Acceleration of the spring at position `x`: `a = -(k / m) x`.
///
/// Terms: PH-03-016
fn acceleration(x: Length, mass: Mass, stiffness: SpringConstant) -> Acceleration {
    -(stiffness * x) / mass
}

/// One velocity-Verlet step of length `dt`. Returns the new `(position, velocity)`.
///
/// This is a pure function, so long integrations can call it without the state store.
///
/// Terms: PH-30-023, PH-03-016
pub fn verlet_step(
    x: Length,
    v: Velocity,
    dt: Time,
    mass: Mass,
    stiffness: SpringConstant,
) -> (Length, Velocity) {
    let a0 = acceleration(x, mass, stiffness);
    let x1 = x + v * dt + a0 * (dt * dt * 0.5);
    let a1 = acceleration(x1, mass, stiffness);
    let v1 = v + (a0 + a1) * (dt * 0.5);
    (x1, v1)
}

/// Mechanical energy `½ m v² + ½ k x²`.
///
/// Terms: PH-03-016, PH-01-033
pub fn energy(x: Length, v: Velocity, mass: Mass, stiffness: SpringConstant) -> Energy {
    (mass * v * v) * 0.5 + (stiffness * x * x) * 0.5
}

/// A harmonic oscillator process with its state in two single-element fields.
///
/// The fields are `"<name>.position"` (length) and `"<name>.velocity"` (velocity).
/// The process id is `"mech.harmonic_oscillator.<name>"`. Each step reports the
/// mechanical energy budget with `external = 0`.
///
/// Terms: PH-03-016, PH-01-033, PH-30-023
pub struct HarmonicOscillator {
    id: ProcessId,
    position: FieldId,
    velocity: FieldId,
    fields: FieldSet,
    mass: Mass,
    stiffness: SpringConstant,
    steps_per_period: u32,
}

impl HarmonicOscillator {
    /// Creates an oscillator named `name`. Each step covers `1 / steps_per_period` of the
    /// period `2π sqrt(m / k)`.
    ///
    /// The names are leaked to `'static` once per oscillator, because [`FieldId`] and
    /// [`ProcessId`] hold `&'static str`.
    ///
    /// # Panics
    ///
    /// Panics unless `mass` and `stiffness` are positive and finite and `steps_per_period >= 1`.
    ///
    /// Terms: PH-03-016
    pub fn new(name: &str, mass: Mass, stiffness: SpringConstant, steps_per_period: u32) -> Self {
        let (m, k) = (mass.value(), stiffness.value());
        assert!(m.is_finite() && m > 0.0, "mass must be positive and finite");
        assert!(
            k.is_finite() && k > 0.0,
            "stiffness must be positive and finite"
        );
        assert!(steps_per_period >= 1, "steps_per_period must be at least 1");
        let position = FieldId(format!("{name}.position").leak());
        let velocity = FieldId(format!("{name}.velocity").leak());
        let fields: FieldSet = Box::leak(Box::new([position, velocity]));
        Self {
            id: ProcessId(format!("mech.harmonic_oscillator.{name}").leak()),
            position,
            velocity,
            fields,
            mass,
            stiffness,
            steps_per_period,
        }
    }

    /// Registers the position and velocity fields in `store`, with initial values `x0` and `v0`.
    ///
    /// Terms: PH-01-006
    pub fn register(
        &self,
        store: &mut StateStore,
        x0: Length,
        v0: Velocity,
    ) -> Result<(), StateError> {
        store.register::<LengthDim>(
            FieldSpec {
                id: self.position,
                owner: self.id,
                dim: LengthDim::SIG,
                len: 1,
            },
            vec![x0],
        )?;
        store.register::<VelocityDim>(
            FieldSpec {
                id: self.velocity,
                owner: self.id,
                dim: VelocityDim::SIG,
                len: 1,
            },
            vec![v0],
        )
    }

    /// Position field.
    pub fn position_field(&self) -> FieldId {
        self.position
    }

    /// Velocity field.
    pub fn velocity_field(&self) -> FieldId {
        self.velocity
    }

    /// Period `2π sqrt(m / k)`.
    ///
    /// Terms: PH-03-016
    pub fn period(&self) -> Time {
        Time::new(TAU * (self.mass.value() / self.stiffness.value()).sqrt())
    }

    /// Number of steps per period, which fixes the stable step at `period / steps_per_period`.
    pub fn steps_per_period(&self) -> u32 {
        self.steps_per_period
    }
}

impl Process for HarmonicOscillator {
    fn id(&self) -> ProcessId {
        self.id
    }

    fn terms(&self) -> &'static [TermId] {
        TERMS
    }

    fn reads(&self) -> FieldSet {
        self.fields
    }

    fn writes(&self) -> FieldSet {
        self.fields
    }

    /// Only one implementation exists, so the oscillator reports tier 1 only.
    fn tiers(&self) -> &'static [Tier] {
        &[Tier::T1]
    }

    fn params(&self) -> &'static [ParamId] {
        &[]
    }

    fn stable_dt(&self, _view: &WorldView<'_>, _tier: Tier) -> Time {
        self.period() / f64::from(self.steps_per_period)
    }

    fn step(
        &mut self,
        ctx: &mut StepCtx<'_>,
        dt: Time,
        _tier: Tier,
    ) -> Result<StepReport, ProcessError> {
        let (xs, vs) = ctx.write2::<LengthDim, VelocityDim>(self.position, self.velocity)?;
        let ([x], [v]) = (xs, vs) else {
            return Err(ProcessError::Failed {
                process: self.id,
                reason: "position and velocity must each have exactly one element".to_owned(),
            });
        };
        let (x0, v0) = (*x, *v);
        let (x1, v1) = verlet_step(x0, v0, dt, self.mass, self.stiffness);
        *x = x1;
        *v = v1;
        let e_before = energy(x0, v0, self.mass, self.stiffness);
        let e_after = energy(x1, v1, self.mass, self.stiffness);
        Ok(StepReport {
            budgets: vec![Budget::energy(e_before, e_after, Energy::new(0.0))],
            substeps: 1,
        })
    }
}
