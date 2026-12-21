//! Tests for `echo_core::scheduler`: substep counts, exact sync times, Lie ordering,
//! budget aggregation and declaration errors. Uses small dummy processes, since
//! `echo-mech` depends on this crate.
//!
//! Terms: PH-01-003, PH-01-006, PH-01-021

use echo_core::process::{
    Budget, ParamId, Process, ProcessError, StepCtx, StepReport, Tier, WorldView,
};
use echo_core::scheduler::{Scheduler, SchedulerError};
use echo_core::state::{FieldId, FieldSet, FieldSpec, ProcessId, StateError, StateStore};
use echo_core::terms::{PH_01_021, TermId};
use echo_core::units::{Dim, Dimension, Length, Mass, Time, Velocity};
use typenum::consts::{P1, Z0};

type LengthDim = Dim<P1, Z0, Z0, Z0, Z0, Z0, Z0>;
type MassDim = Dim<Z0, P1, Z0, Z0, Z0, Z0, Z0>;

const X: FieldId = FieldId("sched.x");
const Y: FieldId = FieldId("sched.y");
const M: FieldId = FieldId("sched.m");
const INTEGRATOR: ProcessId = ProcessId("sched.integrator");
const COPIER: ProcessId = ProcessId("sched.copier");
const LEDGER: ProcessId = ProcessId("sched.ledger");
const TERMS: &[TermId] = &[PH_01_021];

/// What a dummy process does in each substep.
#[derive(Clone, Copy)]
enum Kind {
    /// `x += rate * dt`.
    Integrate { rate: f64 },
    /// `y = x`.
    Copy,
    /// `m += 1 kg`, reporting a mass budget with `external = 0.5 kg`.
    Ledger,
}

struct Dummy {
    id: ProcessId,
    kind: Kind,
    stable: Time,
    tiers: &'static [Tier],
    reads: FieldSet,
    writes: FieldSet,
}

impl Process for Dummy {
    fn id(&self) -> ProcessId {
        self.id
    }
    fn terms(&self) -> &'static [TermId] {
        TERMS
    }
    fn reads(&self) -> FieldSet {
        self.reads
    }
    fn writes(&self) -> FieldSet {
        self.writes
    }
    fn tiers(&self) -> &'static [Tier] {
        self.tiers
    }
    fn params(&self) -> &'static [ParamId] {
        &[]
    }
    fn stable_dt(&self, _view: &WorldView<'_>, _tier: Tier) -> Time {
        self.stable
    }
    fn step(
        &mut self,
        ctx: &mut StepCtx<'_>,
        dt: Time,
        _tier: Tier,
    ) -> Result<StepReport, ProcessError> {
        match self.kind {
            Kind::Integrate { rate } => {
                let xs = ctx.write::<LengthDim>(X)?;
                xs[0] += Velocity::new(rate) * dt;
                Ok(StepReport {
                    budgets: Vec::new(),
                    substeps: 1,
                })
            }
            Kind::Copy => {
                let x = ctx.read::<LengthDim>(X)?[0];
                ctx.write::<LengthDim>(Y)?[0] = x;
                Ok(StepReport {
                    budgets: Vec::new(),
                    substeps: 1,
                })
            }
            Kind::Ledger => {
                let ms = ctx.write::<MassDim>(M)?;
                let before = ms[0];
                ms[0] = before + Mass::new(1.0);
                let after = ms[0];
                Ok(StepReport {
                    budgets: vec![Budget::mass(before, after, Mass::new(0.5))],
                    substeps: 1,
                })
            }
        }
    }
}

const TIER1: &[Tier] = &[Tier::T1];

fn integrator(rate: f64, stable_s: f64) -> Box<dyn Process> {
    Box::new(Dummy {
        id: INTEGRATOR,
        kind: Kind::Integrate { rate },
        stable: Time::new(stable_s),
        tiers: TIER1,
        reads: &[X],
        writes: &[X],
    })
}

fn copier(stable_s: f64) -> Box<dyn Process> {
    Box::new(Dummy {
        id: COPIER,
        kind: Kind::Copy,
        stable: Time::new(stable_s),
        tiers: TIER1,
        reads: &[X],
        writes: &[Y],
    })
}

fn ledger(stable_s: f64) -> Box<dyn Process> {
    Box::new(Dummy {
        id: LEDGER,
        kind: Kind::Ledger,
        stable: Time::new(stable_s),
        tiers: TIER1,
        reads: &[M],
        writes: &[M],
    })
}

fn base_store() -> StateStore {
    let mut s = StateStore::new();
    s.register::<LengthDim>(
        FieldSpec {
            id: X,
            owner: INTEGRATOR,
            dim: LengthDim::SIG,
            len: 1,
        },
        vec![Length::new(0.0)],
    )
    .unwrap();
    s.register::<LengthDim>(
        FieldSpec {
            id: Y,
            owner: COPIER,
            dim: LengthDim::SIG,
            len: 1,
        },
        vec![Length::new(0.0)],
    )
    .unwrap();
    s.register::<MassDim>(
        FieldSpec {
            id: M,
            owner: LEDGER,
            dim: MassDim::SIG,
            len: 1,
        },
        vec![Mass::new(0.0)],
    )
    .unwrap();
    s
}

#[test]
fn substeps_are_ceil_of_interval_over_stable_dt_and_sync_times_are_exact() {
    let mut sched = Scheduler::new(base_store());
    // stable_dt = 0.3 ms, so ceil(10 ms / 0.3 ms) = ceil(33.3) = 34 substeps.
    sched.add(integrator(1.0, 0.3e-3), Tier::T1).unwrap();
    let reports = sched.advance(Time::new(0.01), 100).unwrap();

    assert_eq!(reports.len(), 100);
    for (k, r) in reports.iter().enumerate() {
        // t0 = 0, so t_k = k * delta with delta = 0.01, computed by multiplication.
        assert_eq!(r.time.value(), (k as f64 + 1.0) * 0.01);
        assert_eq!(r.processes[0].substeps, 34);
    }
    assert_eq!(sched.store().time().value(), 100.0 * 0.01);
    // x grows by rate * total time = 1 m/s * 1 s.
    let x = sched.store().get::<LengthDim>(X).unwrap()[0].value();
    assert!((x - 1.0).abs() < 1e-12, "x = {x}");
}

#[test]
fn stable_step_that_divides_interval_gives_exact_count_despite_rounding() {
    // 0.01 / 0.001 is 10 in exact arithmetic; the tolerance keeps it from becoming 11.
    let mut sched = Scheduler::new(base_store());
    sched.add(integrator(1.0, 1.0e-3), Tier::T1).unwrap();
    let reports = sched.advance(Time::new(0.01), 3).unwrap();
    for r in &reports {
        assert_eq!(r.processes[0].substeps, 10);
    }
}

#[test]
fn sync_times_start_from_t0_and_use_multiplication() {
    let mut store = base_store();
    store.set_time(Time::new(0.25));
    let mut sched = Scheduler::new(store);
    sched.add(integrator(0.0, 0.1), Tier::T1).unwrap();
    let delta = 0.1;
    let reports = sched.advance(Time::new(delta), 7).unwrap();
    for (k, r) in reports.iter().enumerate() {
        assert_eq!(r.time.value(), 0.25 + (k as f64 + 1.0) * delta);
    }
    assert_eq!(sched.store().time().value(), 0.25 + 7.0 * delta);
}

#[test]
fn processes_run_in_registration_order() {
    // The integrator moves x by 1 m in one interval. The copier then sees the new x
    // only if it is registered after the integrator (Lie splitting).
    let run = |copier_first: bool| -> f64 {
        let mut sched = Scheduler::new(base_store());
        if copier_first {
            sched.add(copier(0.5), Tier::T1).unwrap();
            sched.add(integrator(1.0, 0.5), Tier::T1).unwrap();
        } else {
            sched.add(integrator(1.0, 0.5), Tier::T1).unwrap();
            sched.add(copier(0.5), Tier::T1).unwrap();
        }
        sched.advance(Time::new(1.0), 1).unwrap();
        sched.store().get::<LengthDim>(Y).unwrap()[0].value()
    };
    assert_eq!(run(false), 1.0);
    assert_eq!(run(true), 0.0);
}

#[test]
fn budgets_are_summed_over_substeps() {
    // delta / stable = 0.3 / 0.1 = 3 substeps. Each substep: before = m, after = m + 1 kg,
    // external = 0.5 kg. Aggregate: before from the first substep, after from the last,
    // external summed.
    let mut sched = Scheduler::new(base_store());
    sched.add(ledger(0.1), Tier::T1).unwrap();
    let reports = sched.advance(Time::new(0.3), 1).unwrap();
    let p = &reports[0].processes[0];
    assert_eq!(p.substeps, 3);
    assert_eq!(p.budgets.len(), 1);
    let b = p.budgets[0];
    assert_eq!(b.before, 0.0);
    assert_eq!(b.after, 3.0);
    assert!((b.external - 1.5).abs() < 1e-12);
}

#[test]
fn two_processes_writing_the_same_field_are_rejected() {
    let mut sched = Scheduler::new(base_store());
    sched.add(integrator(1.0, 0.5), Tier::T1).unwrap();

    // Same owner: passes the ownership check, so the duplicate-writer check reports it.
    let same_owner = Box::new(Dummy {
        id: INTEGRATOR,
        kind: Kind::Integrate { rate: 2.0 },
        stable: Time::new(0.5),
        tiers: TIER1,
        reads: &[X],
        writes: &[X],
    });
    assert!(matches!(
        sched.add(same_owner, Tier::T1),
        Err(SchedulerError::DuplicateWriter { field, .. }) if field == X
    ));

    // Another process that is not the owner: rejected by the ownership check.
    let intruder = Box::new(Dummy {
        id: COPIER,
        kind: Kind::Integrate { rate: 2.0 },
        stable: Time::new(0.5),
        tiers: TIER1,
        reads: &[X],
        writes: &[X],
    });
    assert!(matches!(
        sched.add(intruder, Tier::T1),
        Err(SchedulerError::State(StateError::NotOwner { field, .. })) if field == X
    ));
}

#[test]
fn unsupported_tier_is_rejected() {
    let mut sched = Scheduler::new(base_store());
    assert!(matches!(
        sched.add(integrator(1.0, 0.5), Tier::T0),
        Err(SchedulerError::UnsupportedTier { tier: Tier::T0, .. })
    ));
}

#[test]
fn invalid_interval_and_stable_dt_are_rejected() {
    let mut sched = Scheduler::new(base_store());
    sched.add(integrator(1.0, 0.5), Tier::T1).unwrap();
    assert!(matches!(
        sched.advance(Time::new(0.0), 1),
        Err(SchedulerError::InvalidInterval(_))
    ));
    assert!(matches!(
        sched.advance(Time::new(f64::NAN), 1),
        Err(SchedulerError::InvalidInterval(_))
    ));

    let mut bad = Scheduler::new(base_store());
    bad.add(integrator(1.0, 0.0), Tier::T1).unwrap();
    assert!(matches!(
        bad.advance(Time::new(0.1), 1),
        Err(SchedulerError::InvalidStableDt { .. })
    ));
}

#[test]
fn zero_sync_count_returns_nothing_and_keeps_time() {
    let mut sched = Scheduler::new(base_store());
    sched.add(integrator(1.0, 0.5), Tier::T1).unwrap();
    let reports = sched.advance(Time::new(0.1), 0).unwrap();
    assert!(reports.is_empty());
    assert_eq!(sched.store().time().value(), 0.0);
}
