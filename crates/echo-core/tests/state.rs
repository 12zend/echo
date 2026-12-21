//! Tests for `echo_core::state`: registration, typed access, dimension checks,
//! two-field borrowing and declaration checks.
//!
//! Terms: PH-01-006, PH-01-007, PH-01-021

use echo_core::process::{
    Budget, DiagnosticView, ParamId, Process, ProcessError, StepCtx, StepReport, Tier, WorldView,
};
use echo_core::state::{Access, FieldId, FieldSet, FieldSpec, ProcessId, StateError, StateStore};
use echo_core::terms::TermId;
use echo_core::units::{Dim, Dimension, Quantity, Time};
use typenum::consts::{N1, P1, Z0};

type LengthDim = Dim<P1, Z0, Z0, Z0, Z0, Z0, Z0>;
type TimeDim = Dim<Z0, Z0, P1, Z0, Z0, Z0, Z0>;
type VelocityDim = Dim<P1, Z0, N1, Z0, Z0, Z0, Z0>;

const POS: FieldId = FieldId("osc.position");
const VEL: FieldId = FieldId("osc.velocity");
const OSC: ProcessId = ProcessId("mech.oscillator");
const OTHER: ProcessId = ProcessId("mech.other");

fn spec_for<D: Dimension>(id: FieldId, owner: ProcessId, len: usize) -> FieldSpec {
    FieldSpec {
        id,
        owner,
        dim: D::SIG,
        len,
    }
}

fn lengths(values: &[f64]) -> Vec<Quantity<LengthDim>> {
    values.iter().map(|&v| Quantity::new(v)).collect()
}

fn velocities(values: &[f64]) -> Vec<Quantity<VelocityDim>> {
    values.iter().map(|&v| Quantity::new(v)).collect()
}

fn store_with_pos_and_vel() -> StateStore {
    let mut store = StateStore::new();
    store
        .register(
            spec_for::<LengthDim>(POS, OSC, 3),
            lengths(&[1.0, 2.0, 3.0]),
        )
        .unwrap();
    store
        .register(
            spec_for::<VelocityDim>(VEL, OSC, 3),
            velocities(&[4.0, 5.0, 6.0]),
        )
        .unwrap();
    store
}

#[test]
fn register_and_read_back_values_and_spec() {
    let store = store_with_pos_and_vel();

    let xs = store.get::<LengthDim>(POS).unwrap();
    let values: Vec<f64> = xs.iter().map(|q| q.value()).collect();
    assert_eq!(values, vec![1.0, 2.0, 3.0]);

    let spec = store.spec(POS).expect("registered");
    assert_eq!(spec.owner, OSC);
    assert_eq!(spec.len, 3);
    assert_eq!(spec.dim, LengthDim::SIG);
    assert!(store.spec(FieldId("nope")).is_none());
}

#[test]
fn duplicate_registration_is_an_error() {
    let mut store = store_with_pos_and_vel();
    let err = store
        .register(spec_for::<LengthDim>(POS, OSC, 1), lengths(&[0.0]))
        .unwrap_err();
    assert_eq!(err, StateError::DuplicateField(POS));
}

#[test]
fn reading_with_another_dimension_reports_both_signatures() {
    let store = store_with_pos_and_vel();

    // VEL is m s^-1; asking for a time (s) must fail and name both dimensions.
    let err = store.get::<TimeDim>(VEL).unwrap_err();
    match &err {
        StateError::DimensionMismatch {
            field,
            expected,
            found,
        } => {
            assert_eq!(*field, VEL);
            assert_eq!(*expected, TimeDim::SIG);
            assert_eq!(*found, VelocityDim::SIG);
        }
        other => panic!("unexpected error: {other:?}"),
    }
    let message = err.to_string();
    assert!(message.contains("m s^-1"), "message was: {message}");
    assert!(message.contains("`s`"), "message was: {message}");
}

#[test]
fn mutable_access_checks_dimension_too() {
    let mut store = store_with_pos_and_vel();
    assert!(store.get_mut::<LengthDim>(POS).is_ok());
    assert!(matches!(
        store.get_mut::<TimeDim>(POS),
        Err(StateError::DimensionMismatch { .. })
    ));
}

#[test]
fn register_rejects_dimension_and_length_mismatch() {
    let mut store = StateStore::new();

    let wrong_dim = store.register(spec_for::<TimeDim>(FieldId("a.t"), OSC, 1), lengths(&[1.0]));
    assert!(matches!(
        wrong_dim,
        Err(StateError::DimensionMismatch { .. })
    ));

    let wrong_len = store.register(
        spec_for::<LengthDim>(FieldId("a.x"), OSC, 2),
        lengths(&[1.0]),
    );
    assert_eq!(
        wrong_len,
        Err(StateError::LengthMismatch {
            field: FieldId("a.x"),
            expected: 2,
            found: 1,
        })
    );
}

#[test]
fn unknown_field_is_an_error() {
    let store = store_with_pos_and_vel();
    assert_eq!(
        store.get::<LengthDim>(FieldId("missing")).unwrap_err(),
        StateError::UnknownField(FieldId("missing"))
    );
}

#[test]
fn write2_borrows_two_fields_in_either_order() {
    let mut store = store_with_pos_and_vel();

    {
        let (xs, vs) = store.write2::<LengthDim, VelocityDim>(POS, VEL).unwrap();
        xs[0] = Quantity::new(10.0);
        vs[2] = Quantity::new(60.0);
    }
    {
        // Reversed argument order: VEL has the higher slot index, POS the lower.
        let (vs, xs) = store.write2::<VelocityDim, LengthDim>(VEL, POS).unwrap();
        vs[0] = Quantity::new(40.0);
        xs[1] = Quantity::new(20.0);
    }

    let xs: Vec<f64> = store
        .get::<LengthDim>(POS)
        .unwrap()
        .iter()
        .map(|q| q.value())
        .collect();
    let vs: Vec<f64> = store
        .get::<VelocityDim>(VEL)
        .unwrap()
        .iter()
        .map(|q| q.value())
        .collect();
    assert_eq!(xs, vec![10.0, 20.0, 3.0]);
    assert_eq!(vs, vec![40.0, 5.0, 60.0]);
}

#[test]
fn write2_rejects_the_same_field_twice() {
    let mut store = store_with_pos_and_vel();
    let err = store
        .write2::<LengthDim, LengthDim>(POS, POS)
        .map(|_| ())
        .unwrap_err();
    assert_eq!(err, StateError::SameField(POS));
}

#[test]
fn write2_checks_dimensions_of_both_fields() {
    let mut store = store_with_pos_and_vel();
    let err = store
        .write2::<LengthDim, LengthDim>(POS, VEL)
        .map(|_| ())
        .unwrap_err();
    assert!(matches!(
        err,
        StateError::DimensionMismatch { field, .. } if field == VEL
    ));
}

#[test]
fn time_is_zero_until_set() {
    let mut store = StateStore::new();
    assert_eq!(store.time().value(), 0.0);
    store.set_time(Time::new(12.5));
    assert_eq!(store.time().value(), 12.5);
}

/// Undeclared-access checks only run in debug builds (`cfg(debug_assertions)`).
#[cfg(debug_assertions)]
mod declarations {
    use super::*;

    const READS: FieldSet = &[POS, VEL];
    const WRITES: FieldSet = &[POS];

    #[test]
    fn read_of_an_undeclared_field_is_rejected() {
        let mut store = store_with_pos_and_vel();
        store
            .register(
                spec_for::<LengthDim>(FieldId("other.x"), OTHER, 1),
                lengths(&[7.0]),
            )
            .unwrap();
        let ctx = StepCtx::new(&mut store, OSC, READS, WRITES);
        let err = ctx.read::<LengthDim>(FieldId("other.x")).unwrap_err();
        assert_eq!(
            err,
            StateError::Undeclared {
                process: OSC,
                field: FieldId("other.x"),
                access: Access::Read,
            }
        );
    }

    #[test]
    fn write_of_a_field_only_read_is_rejected() {
        let mut store = store_with_pos_and_vel();
        let mut ctx = StepCtx::new(&mut store, OSC, READS, WRITES);
        // VEL is readable but not writable.
        let err = ctx.write::<VelocityDim>(VEL).unwrap_err();
        assert_eq!(
            err,
            StateError::Undeclared {
                process: OSC,
                field: VEL,
                access: Access::Write,
            }
        );
        // Declared writes succeed.
        assert!(ctx.write::<LengthDim>(POS).is_ok());
        // Declared reads succeed for both read and written fields.
        assert!(ctx.read::<VelocityDim>(VEL).is_ok());
        assert!(ctx.read::<LengthDim>(POS).is_ok());
    }

    #[test]
    fn write2_checks_declarations() {
        let mut store = store_with_pos_and_vel();
        let mut ctx = StepCtx::new(&mut store, OSC, READS, WRITES);
        let err = ctx
            .write2::<LengthDim, VelocityDim>(POS, VEL)
            .map(|_| ())
            .unwrap_err();
        assert!(matches!(
            err,
            StateError::Undeclared { field, access: Access::Write, .. } if field == VEL
        ));
    }

    #[test]
    fn world_view_reads_only_declared_fields() {
        let store = store_with_pos_and_vel();
        let view = WorldView::new(&store, OSC, READS);
        assert!(view.read::<LengthDim>(POS).is_ok());
        assert!(view.read::<VelocityDim>(VEL).is_ok());
        let view_without = WorldView::new(&store, OSC, &[POS]);
        assert!(matches!(
            view_without.read::<VelocityDim>(VEL),
            Err(StateError::Undeclared {
                access: Access::Read,
                ..
            })
        ));
    }
}

/// A process that declares a write to a field owned by someone else.
struct Intruder;

const INTRUDER_WRITES: FieldSet = &[POS];

impl Process for Intruder {
    fn id(&self) -> ProcessId {
        OTHER
    }
    fn terms(&self) -> &'static [TermId] {
        &[]
    }
    fn reads(&self) -> FieldSet {
        &[]
    }
    fn writes(&self) -> FieldSet {
        INTRUDER_WRITES
    }
    fn tiers(&self) -> &'static [Tier] {
        &[Tier::T0]
    }
    fn params(&self) -> &'static [ParamId] {
        &[]
    }
    fn stable_dt(&self, _view: &WorldView<'_>, _tier: Tier) -> Time {
        Time::new(1.0)
    }
    fn step(
        &mut self,
        _ctx: &mut StepCtx<'_>,
        _dt: Time,
        _tier: Tier,
    ) -> Result<StepReport, ProcessError> {
        Ok(StepReport::default())
    }
    fn diagnostics(&self) -> &'static [DiagnosticView] {
        &[]
    }
}

#[test]
fn validate_declarations_rejects_writes_to_foreign_fields() {
    let store = store_with_pos_and_vel();
    let err = store.validate_declarations(&Intruder).unwrap_err();
    assert_eq!(
        err,
        StateError::NotOwner {
            process: OTHER,
            field: POS,
            owner: OSC,
        }
    );
}

#[test]
fn budget_dimensions_match_the_typed_quantities() {
    // The dimension of each kind must agree with the matching alias.
    use echo_core::process::Conserved;
    use echo_core::units::{AngularMomentum, ElectricCharge, Energy, Mass, Momentum};

    assert_eq!(Conserved::Mass.dim(), <Mass as QuantityDim>::sig());
    assert_eq!(Conserved::Energy.dim(), <Energy as QuantityDim>::sig());
    assert_eq!(Conserved::MomentumX.dim(), <Momentum as QuantityDim>::sig());
    assert_eq!(
        Conserved::AngularMomentumZ.dim(),
        <AngularMomentum as QuantityDim>::sig()
    );
    assert_eq!(
        Conserved::Charge.dim(),
        <ElectricCharge as QuantityDim>::sig()
    );

    let b = Budget::energy(Energy::new(10.0), Energy::new(12.0), Energy::new(2.0));
    assert_eq!(b.residual(), 0.0);
    let typed: Option<Energy> = b.before_as();
    assert_eq!(typed.map(|e| e.value()), Some(10.0));
    let wrong: Option<Mass> = b.before_as();
    assert!(wrong.is_none());
}

/// Helper to read the dimension signature of an alias type in tests.
trait QuantityDim {
    fn sig() -> echo_core::units::DimSig;
}

impl<D: Dimension, T> QuantityDim for Quantity<D, T> {
    fn sig() -> echo_core::units::DimSig {
        D::SIG
    }
}

#[test]
fn budget_residual_detects_a_violation() {
    use echo_core::units::Mass;
    let ok = Budget::mass(Mass::new(2.0), Mass::new(2.5), Mass::new(0.5));
    assert_eq!(ok.residual(), 0.0);
    let bad = Budget::mass(Mass::new(2.0), Mass::new(1.5), Mass::new(0.5));
    assert_eq!(bad.residual(), -1.0);
}
