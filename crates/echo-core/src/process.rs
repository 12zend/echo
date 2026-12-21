//! `Process` trait, step context and conservation budgets (`docs/01_architecture.md` §3.1).
//!
//! A process declares the fields it reads and writes. [`StepCtx`] and [`WorldView`]
//! enforce those declarations in debug builds. [`StepReport`] returns the
//! conserved-quantity budgets of each step so the coupler can monitor them.
//!
//! Terms: PH-01-021, PH-01-011, PH-01-012, PH-01-013, PH-01-015, PH-01-040

use core::fmt;

use crate::state::{Access, FieldId, FieldSet, MutPair, ProcessId, StateError, StateStore};
use crate::terms::TermId;
use crate::units::{
    AngularMomentum, DimSig, Dimension, ElectricCharge, Energy, Mass, Momentum, Quantity, Time,
};

/// Implementation tier of a process (reference, fast, GPU, and so on).
///
/// Terms: PH-01-006
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Tier {
    /// Tier 0: coarsest, cheapest model.
    T0,
    /// Tier 1.
    T1,
    /// Tier 2.
    T2,
    /// Tier 3: finest, most expensive model.
    T3,
}

/// Identifier of a parameter in `echo-params` (`"<domain>.<name>"`).
///
/// Typed lookup arrives with T-0005.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParamId(pub &'static str);

/// A diagnostic a process exposes for visualisation.
///
/// Terms: PH-01-006
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiagnosticView {
    /// Human-readable name of the diagnostic.
    pub name: &'static str,
    /// Field the diagnostic reads.
    pub field: FieldId,
}

/// Read-only view of the state, used by `Process::stable_dt`.
///
/// Reads are checked against the process's declared `reads` in debug builds.
///
/// Terms: PH-01-003
pub struct WorldView<'a> {
    store: &'a StateStore,
    process: ProcessId,
    reads: FieldSet,
}

impl<'a> WorldView<'a> {
    /// Creates a view for `process`, which may read the fields in `reads`.
    pub fn new(store: &'a StateStore, process: ProcessId, reads: FieldSet) -> Self {
        Self {
            store,
            process,
            reads,
        }
    }

    /// Reads the values of a declared field.
    ///
    /// Terms: PH-01-006
    pub fn read<D>(&self, id: FieldId) -> Result<&'a [Quantity<D>], StateError>
    where
        D: Dimension + Send + Sync,
    {
        check_declared(self.process, self.reads, &[], id, Access::Read)?;
        self.store.get::<D>(id)
    }

    /// Returns the world time.
    ///
    /// Terms: PH-01-003
    pub fn time(&self) -> Time {
        self.store.time()
    }
}

/// Mutable context of one `Process::step` call.
///
/// Reads are allowed on `reads` and `writes`. Writes are allowed on `writes` only.
/// Violations return [`StateError::Undeclared`] in debug builds.
///
/// Terms: PH-01-006, PH-01-021
pub struct StepCtx<'a> {
    store: &'a mut StateStore,
    process: ProcessId,
    reads: FieldSet,
    writes: FieldSet,
}

impl<'a> StepCtx<'a> {
    /// Creates the context for one step of `process`.
    ///
    /// Called by the scheduler (T-0012).
    pub fn new(
        store: &'a mut StateStore,
        process: ProcessId,
        reads: FieldSet,
        writes: FieldSet,
    ) -> Self {
        Self {
            store,
            process,
            reads,
            writes,
        }
    }

    /// Reads the values of a field declared in `reads` or `writes`.
    ///
    /// Terms: PH-01-006
    pub fn read<D>(&self, id: FieldId) -> Result<&[Quantity<D>], StateError>
    where
        D: Dimension + Send + Sync,
    {
        check_declared(self.process, self.reads, self.writes, id, Access::Read)?;
        self.store.get::<D>(id)
    }

    /// Mutably borrows a field declared in `writes`.
    ///
    /// Terms: PH-01-006
    pub fn write<D>(&mut self, id: FieldId) -> Result<&mut [Quantity<D>], StateError>
    where
        D: Dimension + Send + Sync,
    {
        check_declared(self.process, self.reads, self.writes, id, Access::Write)?;
        self.store.get_mut::<D>(id)
    }

    /// Mutably borrows two distinct fields declared in `writes`.
    ///
    /// Terms: PH-01-006
    pub fn write2<D1, D2>(
        &mut self,
        a: FieldId,
        b: FieldId,
    ) -> Result<MutPair<'_, D1, D2>, StateError>
    where
        D1: Dimension + Send + Sync,
        D2: Dimension + Send + Sync,
    {
        check_declared(self.process, self.reads, self.writes, a, Access::Write)?;
        check_declared(self.process, self.reads, self.writes, b, Access::Write)?;
        self.store.write2::<D1, D2>(a, b)
    }

    /// Returns the world time.
    ///
    /// Terms: PH-01-003
    pub fn time(&self) -> Time {
        self.store.time()
    }
}

/// Checks that `id` is declared for `access`. Compiled out in release builds.
#[inline]
fn check_declared(
    process: ProcessId,
    reads: FieldSet,
    writes: FieldSet,
    id: FieldId,
    access: Access,
) -> Result<(), StateError> {
    #[cfg(debug_assertions)]
    {
        let declared = match access {
            Access::Read => reads.contains(&id) || writes.contains(&id),
            Access::Write => writes.contains(&id),
        };
        if !declared {
            return Err(StateError::Undeclared {
                process,
                field: id,
                access,
            });
        }
    }
    #[cfg(not(debug_assertions))]
    let _ = (process, reads, writes, id, access);
    Ok(())
}

/// A physical process: one or more glossary terms, with declared field access.
///
/// Terms: PH-01-006, PH-01-021
pub trait Process: Send + Sync {
    /// Identifier, e.g. `"fluid.incompressible_ns"`.
    fn id(&self) -> ProcessId;
    /// Glossary terms this process is responsible for.
    fn terms(&self) -> &'static [TermId];
    /// Fields this process reads.
    fn reads(&self) -> FieldSet;
    /// Fields this process writes. Only the owner may declare a write.
    fn writes(&self) -> FieldSet;
    /// Tiers this process implements.
    fn tiers(&self) -> &'static [Tier];
    /// Parameters this process depends on.
    fn params(&self) -> &'static [ParamId];
    /// Largest stable step for the current state at the given tier.
    fn stable_dt(&self, view: &WorldView<'_>, tier: Tier) -> Time;
    /// Advances the state by `dt` and returns the conservation budgets of the step.
    fn step(
        &mut self,
        ctx: &mut StepCtx<'_>,
        dt: Time,
        tier: Tier,
    ) -> Result<StepReport, ProcessError>;
    /// Diagnostics for visualisation. Empty by default.
    fn diagnostics(&self) -> &'static [DiagnosticView] {
        &[]
    }
}

/// Conserved quantities that a budget can track.
///
/// Each kind has a fixed SI dimension, given by [`Conserved::dim`].
///
/// Terms: PH-01-021, PH-01-011, PH-01-012, PH-01-013, PH-01-014, PH-01-015
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Conserved {
    /// Mass, kg.
    Mass,
    /// Energy, J.
    Energy,
    /// x component of linear momentum, kg m s^-1.
    MomentumX,
    /// y component of linear momentum, kg m s^-1.
    MomentumY,
    /// z component of linear momentum, kg m s^-1.
    MomentumZ,
    /// z component of angular momentum, kg m^2 s^-1.
    AngularMomentumZ,
    /// Electric charge, A s.
    Charge,
}

impl Conserved {
    /// The SI dimension of this quantity.
    pub fn dim(self) -> DimSig {
        match self {
            Conserved::Mass => DimSig([0, 1, 0, 0, 0, 0, 0]),
            Conserved::Energy => DimSig([2, 1, -2, 0, 0, 0, 0]),
            Conserved::MomentumX | Conserved::MomentumY | Conserved::MomentumZ => {
                DimSig([1, 1, -1, 0, 0, 0, 0])
            }
            Conserved::AngularMomentumZ => DimSig([2, 1, -1, 0, 0, 0, 0]),
            Conserved::Charge => DimSig([0, 0, 1, 1, 0, 0, 0]),
        }
    }
}

/// Budget of one conserved quantity over one step.
///
/// The residual `after - before - external` should vanish for a conserving
/// process. `before`, `after` and `external` are SI values whose dimension is
/// fixed by `kind`. Construct them with the typed constructors and read them
/// back with the typed accessors.
///
/// Terms: PH-01-021
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Budget {
    /// Which conserved quantity this budget tracks.
    pub kind: Conserved,
    /// Total before the step (SI).
    pub before: f64,
    /// Total after the step (SI).
    pub after: f64,
    /// Net inflow from boundaries or external sources over the step (SI).
    pub external: f64,
}

impl Budget {
    /// Mass budget, kg.
    ///
    /// Terms: PH-01-015, PH-01-021
    pub fn mass(before: Mass, after: Mass, external: Mass) -> Self {
        Self::new(
            Conserved::Mass,
            before.value(),
            after.value(),
            external.value(),
        )
    }

    /// Energy budget, J.
    ///
    /// Terms: PH-01-011, PH-01-021
    pub fn energy(before: Energy, after: Energy, external: Energy) -> Self {
        Self::new(
            Conserved::Energy,
            before.value(),
            after.value(),
            external.value(),
        )
    }

    /// x-momentum budget.
    ///
    /// Terms: PH-01-012, PH-01-021
    pub fn momentum_x(before: Momentum, after: Momentum, external: Momentum) -> Self {
        Self::new(
            Conserved::MomentumX,
            before.value(),
            after.value(),
            external.value(),
        )
    }

    /// y-momentum budget.
    ///
    /// Terms: PH-01-012, PH-01-021
    pub fn momentum_y(before: Momentum, after: Momentum, external: Momentum) -> Self {
        Self::new(
            Conserved::MomentumY,
            before.value(),
            after.value(),
            external.value(),
        )
    }

    /// z-momentum budget.
    ///
    /// Terms: PH-01-012, PH-01-021
    pub fn momentum_z(before: Momentum, after: Momentum, external: Momentum) -> Self {
        Self::new(
            Conserved::MomentumZ,
            before.value(),
            after.value(),
            external.value(),
        )
    }

    /// z-component angular momentum budget.
    ///
    /// Terms: PH-01-013, PH-01-021
    pub fn angular_momentum_z(
        before: AngularMomentum,
        after: AngularMomentum,
        external: AngularMomentum,
    ) -> Self {
        Self::new(
            Conserved::AngularMomentumZ,
            before.value(),
            after.value(),
            external.value(),
        )
    }

    /// Electric charge budget, A s.
    ///
    /// Terms: PH-01-014, PH-01-021
    pub fn charge(before: ElectricCharge, after: ElectricCharge, external: ElectricCharge) -> Self {
        Self::new(
            Conserved::Charge,
            before.value(),
            after.value(),
            external.value(),
        )
    }

    fn new(kind: Conserved, before: f64, after: f64, external: f64) -> Self {
        Self {
            kind,
            before,
            after,
            external,
        }
    }

    /// `after - before - external` in SI units. Zero for a conserving step.
    ///
    /// Terms: PH-01-021
    pub fn residual(&self) -> f64 {
        self.after - self.before - self.external
    }

    /// The `before` total as a typed quantity, or `None` if `D` does not match `kind`.
    ///
    /// Terms: PH-01-021
    pub fn before_as<D: Dimension>(&self) -> Option<Quantity<D>> {
        self.typed::<D>(self.before)
    }

    /// The `after` total as a typed quantity, or `None` if `D` does not match `kind`.
    ///
    /// Terms: PH-01-021
    pub fn after_as<D: Dimension>(&self) -> Option<Quantity<D>> {
        self.typed::<D>(self.after)
    }

    /// The `external` flow as a typed quantity, or `None` if `D` does not match `kind`.
    ///
    /// Terms: PH-01-021
    pub fn external_as<D: Dimension>(&self) -> Option<Quantity<D>> {
        self.typed::<D>(self.external)
    }

    fn typed<D: Dimension>(&self, value: f64) -> Option<Quantity<D>> {
        (D::SIG == self.kind.dim()).then(|| Quantity::new(value))
    }
}

/// What one `Process::step` call reports back to the coupler.
///
/// Terms: PH-01-021
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepReport {
    /// Conservation budgets for this step.
    pub budgets: Vec<Budget>,
    /// Number of internal substeps taken to cover `dt`.
    pub substeps: u32,
}

/// Errors returned by `Process::step`.
///
/// Terms: PH-01-021
#[derive(Debug, Clone, PartialEq)]
pub enum ProcessError {
    /// A state access failed.
    State(StateError),
    /// The process could not advance the state.
    Failed {
        /// Process that failed.
        process: ProcessId,
        /// Reason, for diagnostics.
        reason: String,
    },
}

impl fmt::Display for ProcessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProcessError::State(e) => write!(f, "{e}"),
            ProcessError::Failed { process, reason } => {
                write!(f, "process `{process}` failed: {reason}")
            }
        }
    }
}

impl std::error::Error for ProcessError {}

impl From<StateError> for ProcessError {
    fn from(e: StateError) -> Self {
        ProcessError::State(e)
    }
}
