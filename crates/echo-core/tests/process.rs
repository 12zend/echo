//! Tests for `echo_core::process`: a first-order decay process driven through
//! `Box<dyn Process>`, its mass budget, and its agreement with the analytic solution.
//!
//! Terms: PH-01-006, PH-01-021, PH-01-044

use echo_core::process::{
    Budget, Conserved, DiagnosticView, ParamId, Process, ProcessError, StepCtx, StepReport, Tier,
    WorldView,
};
use echo_core::state::{FieldId, FieldSet, FieldSpec, ProcessId, StateStore};
use echo_core::terms::{PH_01_006, PH_01_015, PH_01_021, PH_01_044, TermId};
use echo_core::units::{Dim, Dimension, Mass, Quantity, Time};
use typenum::consts::{P1, Z0};

type MassDim = Dim<Z0, P1, Z0, Z0, Z0, Z0, Z0>;

const DECAY_ID: ProcessId = ProcessId("decay.first_order");
const X: FieldId = FieldId("decay.x");
const ESCAPED: FieldId = FieldId("decay.escaped");
const DECAY_READS: FieldSet = &[X, ESCAPED];
const DECAY_WRITES: FieldSet = &[X, ESCAPED];
const DECAY_TERMS: &[TermId] = &[PH_01_006, PH_01_015, PH_01_021, PH_01_044];

/// Uniform first-order decay `dx/dt = -x / tau`, with the removed mass moved to `escaped`.
///
/// The ODE is linear, so the exponential integrator `x <- x exp(-dt/tau)` is exact.
/// Mass is conserved between `x` and `escaped`, which the step reports as a budget.
struct Decay {
    tau: Time,
}

impl Process for Decay {
    fn id(&self) -> ProcessId {
        DECAY_ID
    }

    fn terms(&self) -> &'static [TermId] {
        DECAY_TERMS
    }

    fn reads(&self) -> FieldSet {
        DECAY_READS
    }

    fn writes(&self) -> FieldSet {
        DECAY_WRITES
    }

    fn tiers(&self) -> &'static [Tier] {
        &[Tier::T0]
    }

    fn params(&self) -> &'static [ParamId] {
        &[]
    }

    fn stable_dt(&self, _view: &WorldView<'_>, _tier: Tier) -> Time {
        // Exact integrator: any step is stable, so report the time scale itself.
        self.tau
    }

    fn step(
        &mut self,
        ctx: &mut StepCtx<'_>,
        dt: Time,
        _tier: Tier,
    ) -> Result<StepReport, ProcessError> {
        let x0: Vec<Mass> = ctx.read::<MassDim>(X)?.to_vec();
        let e0: Vec<Mass> = ctx.read::<MassDim>(ESCAPED)?.to_vec();
        let before: f64 = x0.iter().chain(e0.iter()).map(|m| m.value()).sum();

        let factor = (-dt.value() / self.tau.value()).exp();
        let (xs, es) = ctx.write2::<MassDim, MassDim>(X, ESCAPED)?;
        let mut after = 0.0;
        for ((x, e), &x_prev) in xs.iter_mut().zip(es.iter_mut()).zip(x0.iter()) {
            let x_next = x_prev * factor;
            *e += x_prev - x_next;
            *x = x_next;
            after += x.value() + e.value();
        }

        Ok(StepReport {
            budgets: vec![Budget::mass(
                Mass::new(before),
                Mass::new(after),
                Mass::new(0.0),
            )],
            substeps: 1,
        })
    }

    fn diagnostics(&self) -> &'static [DiagnosticView] {
        &[DiagnosticView {
            name: "remaining mass",
            field: X,
        }]
    }
}

fn masses(values: &[f64]) -> Vec<Quantity<MassDim>> {
    values.iter().map(|&v| Quantity::new(v)).collect()
}

fn setup() -> StateStore {
    let mut store = StateStore::new();
    store
        .register(
            FieldSpec {
                id: X,
                owner: DECAY_ID,
                dim: MassDim::SIG,
                len: 3,
            },
            masses(&[1.0, 2.0, 3.0]),
        )
        .unwrap();
    store
        .register(
            FieldSpec {
                id: ESCAPED,
                owner: DECAY_ID,
                dim: MassDim::SIG,
                len: 3,
            },
            masses(&[0.0, 0.0, 0.0]),
        )
        .unwrap();
    store
}

fn values(store: &StateStore, id: FieldId) -> Vec<f64> {
    store
        .get::<MassDim>(id)
        .unwrap()
        .iter()
        .map(|q| q.value())
        .collect()
}

/// Runs one step of a boxed process on the store, then advances the world time.
fn run_step(
    proc: &mut Box<dyn Process>,
    store: &mut StateStore,
    dt: Time,
) -> Result<StepReport, ProcessError> {
    let report = {
        let mut ctx = StepCtx::new(store, proc.id(), proc.reads(), proc.writes());
        proc.step(&mut ctx, dt, Tier::T0)?
    };
    let t = store.time().value() + dt.value();
    store.set_time(Time::new(t));
    Ok(report)
}

#[test]
fn process_is_declared_consistently_with_the_store() {
    let store = setup();
    let proc: Box<dyn Process> = Box::new(Decay {
        tau: Time::new(2.0),
    });
    store
        .validate_declarations(proc.as_ref())
        .expect("owner writes its own fields");
    assert_eq!(proc.terms().len(), 4);
    assert_eq!(proc.diagnostics()[0].name, "remaining mass");
    assert_eq!(proc.tiers(), &[Tier::T0]);
}

#[test]
fn single_step_reports_a_conserving_mass_budget() {
    let mut store = setup();
    let mut proc: Box<dyn Process> = Box::new(Decay {
        tau: Time::new(2.0),
    });
    let dt = Time::new(0.5);

    let report = run_step(&mut proc, &mut store, dt).unwrap();

    assert_eq!(report.substeps, 1);
    assert_eq!(report.budgets.len(), 1);
    let budget = report.budgets[0];
    assert_eq!(budget.kind, Conserved::Mass);
    assert!(
        budget.residual().abs() < 1e-12,
        "residual {}",
        budget.residual()
    );
    let total: Option<Mass> = budget.before_as();
    assert!((total.unwrap().value() - 6.0).abs() < 1e-12);
    // Mass is not a momentum, so the momentum accessor must not return a value.
    let as_momentum: Option<echo_core::units::Momentum> = budget.before_as();
    assert!(as_momentum.is_none());
    assert!((store.time().value() - 0.5).abs() < 1e-15);
}

#[test]
fn decay_follows_the_analytic_solution_and_conserves_mass() {
    let mut store = setup();
    let tau = 2.0;
    let mut proc: Box<dyn Process> = Box::new(Decay {
        tau: Time::new(tau),
    });

    let total_end = 2.0 * tau;
    let steps = 1000;
    let dt = Time::new(total_end / steps as f64);
    let initial = [1.0, 2.0, 3.0];
    // Escaped mass starts at zero, so the total mass is the sum of the initial x.
    let total_initial: f64 = initial.iter().sum();

    let mut worst_residual: f64 = 0.0;
    for _ in 0..steps {
        let report = run_step(&mut proc, &mut store, dt).unwrap();
        for budget in &report.budgets {
            worst_residual = worst_residual.max(budget.residual().abs());
        }
    }

    // Analytic solution: x(t) = x0 exp(-t / tau) for each element.
    let t = store.time().value();
    assert!((t - total_end).abs() < 1e-12);
    let remaining = values(&store, X);
    let escaped = values(&store, ESCAPED);
    let decay = (-t / tau).exp();
    for (i, &x0) in initial.iter().enumerate() {
        let expected = x0 * decay;
        assert!(
            (remaining[i] - expected).abs() <= 1e-12 * x0,
            "element {i}: got {}, expected {expected}",
            remaining[i]
        );
        assert!((remaining[i] + escaped[i] - x0).abs() <= 1e-12 * x0);
    }

    // Mass balance: the budget residual stays at round-off level over the run.
    assert!(
        worst_residual <= 1e-12 * total_initial,
        "worst residual {worst_residual}"
    );
    let total_now: f64 = remaining.iter().chain(escaped.iter()).sum();
    assert!((total_now - total_initial).abs() <= 1e-12 * total_initial);
}

#[test]
fn undeclared_writes_are_caught_by_the_context() {
    // Only meaningful in debug builds, where declaration checks run.
    #[cfg(debug_assertions)]
    {
        let mut store = setup();
        const ONLY_X: FieldSet = &[X];
        let mut ctx = StepCtx::new(&mut store, DECAY_ID, ONLY_X, ONLY_X);
        let err = ctx.write::<MassDim>(ESCAPED).unwrap_err();
        assert!(matches!(
            err,
            echo_core::state::StateError::Undeclared { .. }
        ));
    }
}

#[test]
fn step_error_converts_from_state_error() {
    // An empty store: the declared fields are unknown, so the step's first read fails
    // with a state error. This holds in debug and release builds alike.
    let mut store = StateStore::new();
    let mut proc = Decay {
        tau: Time::new(1.0),
    };
    let mut ctx = StepCtx::new(&mut store, DECAY_ID, DECAY_READS, DECAY_WRITES);
    let err = proc
        .step(&mut ctx, Time::new(0.1), Tier::T0)
        .expect_err("unregistered fields must fail");
    assert!(matches!(
        err,
        ProcessError::State(echo_core::state::StateError::UnknownField(_))
    ));
}

#[test]
fn term_ids_are_the_glossary_constants() {
    assert_eq!(PH_01_021.0, "PH-01-021");
    assert_eq!(PH_01_044.0, "PH-01-044");
}
