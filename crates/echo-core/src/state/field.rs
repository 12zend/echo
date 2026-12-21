//! Identifiers and specifications of state fields.

use core::fmt;

use crate::units::DimSig;

/// Identifier of a state field, `"<process namespace>.<quantity>"` (e.g. `"osc.position"`).
///
/// Terms: PH-01-006
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FieldId(pub &'static str);

impl fmt::Display for FieldId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// Identifier of a process, e.g. `"mech.harmonic_oscillator"`.
///
/// Terms: PH-01-006
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ProcessId(pub &'static str);

impl fmt::Display for ProcessId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// A static list of field identifiers, as declared by `Process::reads` and `Process::writes`.
///
/// Terms: PH-01-006
pub type FieldSet = &'static [FieldId];

/// Static description of a registered field.
///
/// Terms: PH-01-006, PH-01-007
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldSpec {
    /// Field name.
    pub id: FieldId,
    /// The only process allowed to declare this field as written.
    pub owner: ProcessId,
    /// SI dimension of the stored values (run-time form of the `Dimension` type).
    pub dim: DimSig,
    /// Number of elements (grid points or particles for a scalar field).
    pub len: usize,
}
