//! Errors of the scheduler.

use core::fmt;

use crate::process::{ProcessError, Tier};
use crate::state::{FieldId, ProcessId, StateError};
use crate::units::Time;

/// Errors returned by [`super::Scheduler`].
///
/// Terms: PH-01-021
#[derive(Debug, Clone, PartialEq)]
pub enum SchedulerError {
    /// A declaration check or state access failed.
    State(StateError),
    /// A process step failed.
    Process(ProcessError),
    /// The process does not implement the requested tier.
    UnsupportedTier {
        /// Process that was added.
        process: ProcessId,
        /// Tier that was requested.
        tier: Tier,
    },
    /// Two processes declare a write to the same field.
    DuplicateWriter {
        /// Field declared as written twice.
        field: FieldId,
        /// Process that declared the write first.
        first: ProcessId,
        /// Process that declared the write second.
        second: ProcessId,
    },
    /// The sync interval is not a positive, finite time.
    InvalidInterval(Time),
    /// `stable_dt` returned a time that is not positive and finite.
    InvalidStableDt {
        /// Process that reported the bad step size.
        process: ProcessId,
        /// The reported step size.
        value: Time,
    },
    /// A sync interval needs more substeps than fit into `u32`.
    TooManySubsteps {
        /// Process that needs the substeps.
        process: ProcessId,
        /// Ratio of the sync interval to the stable step, before rounding up.
        ratio: f64,
    },
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SchedulerError::State(e) => write!(f, "{e}"),
            SchedulerError::Process(e) => write!(f, "{e}"),
            SchedulerError::UnsupportedTier { process, tier } => {
                write!(f, "process `{process}` does not implement tier {tier:?}")
            }
            SchedulerError::DuplicateWriter {
                field,
                first,
                second,
            } => write!(
                f,
                "field `{field}` is declared as written by both `{first}` and `{second}`"
            ),
            SchedulerError::InvalidInterval(t) => write!(
                f,
                "sync interval must be positive and finite, got {} s",
                t.value()
            ),
            SchedulerError::InvalidStableDt { process, value } => write!(
                f,
                "process `{process}` reported a stable step of {} s, which is not positive and finite",
                value.value()
            ),
            SchedulerError::TooManySubsteps { process, ratio } => write!(
                f,
                "process `{process}` needs {ratio} substeps per sync interval, more than u32 allows"
            ),
        }
    }
}

impl std::error::Error for SchedulerError {}

impl From<StateError> for SchedulerError {
    fn from(e: StateError) -> Self {
        SchedulerError::State(e)
    }
}

impl From<ProcessError> for SchedulerError {
    fn from(e: ProcessError) -> Self {
        SchedulerError::Process(e)
    }
}
