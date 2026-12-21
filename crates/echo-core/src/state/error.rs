//! Errors raised by the state store and by declaration checks.

use core::fmt;

use super::{FieldId, ProcessId};
use crate::units::DimSig;

/// Kind of access a process performed on a field.
///
/// Terms: PH-01-006
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    /// Read access (`StepCtx::read`, `WorldView::read`).
    Read,
    /// Write access (`StepCtx::write`, `StepCtx::write2`).
    Write,
}

impl fmt::Display for Access {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Access::Read => f.write_str("read"),
            Access::Write => f.write_str("write"),
        }
    }
}

/// Errors of the state store.
///
/// Terms: PH-01-006, PH-01-021
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateError {
    /// A field with the same name is already registered.
    DuplicateField(FieldId),
    /// No field with this name is registered.
    UnknownField(FieldId),
    /// The requested dimension differs from the dimension of the field.
    DimensionMismatch {
        /// Field that was accessed.
        field: FieldId,
        /// Dimension requested by the caller.
        expected: DimSig,
        /// Dimension the field was registered with.
        found: DimSig,
    },
    /// The initial data length differs from the length in the field specification.
    LengthMismatch {
        /// Field being registered.
        field: FieldId,
        /// Length in the field specification.
        expected: usize,
        /// Length of the supplied data.
        found: usize,
    },
    /// The process accessed a field it did not declare (debug builds only).
    Undeclared {
        /// Process that performed the access.
        process: ProcessId,
        /// Field that was accessed.
        field: FieldId,
        /// Kind of access that was attempted.
        access: Access,
    },
    /// A process declared a write to a field owned by another process.
    NotOwner {
        /// Process that declared the write.
        process: ProcessId,
        /// Field that was declared.
        field: FieldId,
        /// Owner recorded in the field specification.
        owner: ProcessId,
    },
    /// `write2` was called with the same field twice.
    SameField(FieldId),
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StateError::DuplicateField(id) => write!(f, "field `{id}` is already registered"),
            StateError::UnknownField(id) => write!(f, "field `{id}` is not registered"),
            StateError::DimensionMismatch {
                field,
                expected,
                found,
            } => write!(
                f,
                "field `{field}` has dimension `{found}`, but dimension `{expected}` was requested"
            ),
            StateError::LengthMismatch {
                field,
                expected,
                found,
            } => write!(
                f,
                "field `{field}` expects {expected} elements, but {found} were supplied"
            ),
            StateError::Undeclared {
                process,
                field,
                access,
            } => write!(
                f,
                "process `{process}` has no declared {access} access to field `{field}`"
            ),
            StateError::NotOwner {
                process,
                field,
                owner,
            } => write!(
                f,
                "process `{process}` declares a write to field `{field}`, which is owned by `{owner}`"
            ),
            StateError::SameField(id) => {
                write!(
                    f,
                    "write2 needs two distinct fields, but `{id}` was given twice"
                )
            }
        }
    }
}

impl std::error::Error for StateError {}
