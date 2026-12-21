//! Minimal scheduler: Lie splitting over fixed sync intervals (`docs/01_architecture.md` §4).
//!
//! Each sync interval `Δ` is covered by running the registered processes one after
//! another, in registration order. Process `p` with stable step `stable_dt` takes
//! `n = ceil(Δ / stable_dt)` substeps of `dt = Δ / n`, so every process reaches the
//! sync point exactly. Nothing runs in parallel, so results are deterministic.
//!
//! During a sync interval the world time is the interval start for every process.
//! At the end of the interval it is set to `t0 + k·Δ`, computed by multiplication.
//!
//! Strang splitting and parallel execution are not implemented yet.
//!
//! Terms: PH-01-021, PH-01-003

mod error;

use crate::process::{Budget, Process, StepCtx, Tier, WorldView};
use crate::state::{FieldId, ProcessId, StateStore};
use crate::units::Time;

pub use error::SchedulerError;

/// Relative tolerance under which `Δ / stable_dt` counts as an integer.
///
/// Without it, rounding in the division could add one spurious substep when the
/// ratio is an integer in exact arithmetic (e.g. 10.000000000000002).
const RATIO_TOLERANCE: f64 = 1e-9;

/// One registered process and the tier it runs at.
struct Entry {
    process: Box<dyn Process>,
    tier: Tier,
}

/// Substep summary of one process over one sync interval.
///
/// Terms: PH-01-021
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessSyncReport {
    /// Process this summary belongs to.
    pub process: ProcessId,
    /// Number of substeps taken in the interval.
    pub substeps: u32,
    /// Budgets summed over the substeps: `before` from the first substep,
    /// `after` from the last, `external` summed over all of them.
    pub budgets: Vec<Budget>,
}

/// Result of one sync interval.
///
/// Terms: PH-01-021
#[derive(Debug, Clone, PartialEq)]
pub struct SyncReport {
    /// World time at the end of the interval.
    pub time: Time,
    /// One entry per registered process, in registration order.
    pub processes: Vec<ProcessSyncReport>,
}

/// Runs registered processes over sync intervals with Lie splitting.
///
/// Terms: PH-01-003, PH-01-021
pub struct Scheduler {
    store: StateStore,
    entries: Vec<Entry>,
    /// Fields declared as written, with the process that declared them.
    write_owners: Vec<(FieldId, ProcessId)>,
}

impl Scheduler {
    /// Creates a scheduler over `store`, with no processes.
    ///
    /// Terms: PH-01-006
    pub fn new(store: StateStore) -> Self {
        Self {
            store,
            entries: Vec::new(),
            write_owners: Vec::new(),
        }
    }

    /// Registers a process at `tier`. Processes run in registration order.
    ///
    /// Checks that the tier is implemented, that the declarations match the store
    /// (`StateStore::validate_declarations`), and that no other registered process
    /// already declares a write to the same field.
    ///
    /// Terms: PH-01-006, PH-01-021
    pub fn add(&mut self, process: Box<dyn Process>, tier: Tier) -> Result<(), SchedulerError> {
        let pid = process.id();
        if !process.tiers().contains(&tier) {
            return Err(SchedulerError::UnsupportedTier { process: pid, tier });
        }
        self.store.validate_declarations(process.as_ref())?;
        for &field in process.writes() {
            if let Some(&(_, first)) = self.write_owners.iter().find(|(f, _)| *f == field) {
                return Err(SchedulerError::DuplicateWriter {
                    field,
                    first,
                    second: pid,
                });
            }
        }
        self.write_owners
            .extend(process.writes().iter().map(|&field| (field, pid)));
        self.entries.push(Entry { process, tier });
        Ok(())
    }

    /// Advances the world by `n_sync` sync intervals of length `sync_interval`.
    ///
    /// Interval `k` (counting from 1) ends at `t0 + k·Δ`, where `t0` is the world time
    /// at the call. If an error occurs, the state is left partly advanced.
    ///
    /// Terms: PH-01-003, PH-01-021
    pub fn advance(
        &mut self,
        sync_interval: Time,
        n_sync: u32,
    ) -> Result<Vec<SyncReport>, SchedulerError> {
        let delta = sync_interval.value();
        if !(delta.is_finite() && delta > 0.0) {
            return Err(SchedulerError::InvalidInterval(sync_interval));
        }
        let t0 = self.store.time().value();
        let mut reports = Vec::with_capacity(n_sync as usize);
        for k in 0..n_sync {
            let k = f64::from(k);
            let t_start = t0 + k * delta;
            let t_end = t0 + (k + 1.0) * delta;
            self.store.set_time(Time::new(t_start));
            let mut processes = Vec::with_capacity(self.entries.len());
            for entry in &mut self.entries {
                processes.push(run_interval(&mut self.store, entry, delta)?);
            }
            self.store.set_time(Time::new(t_end));
            reports.push(SyncReport {
                time: Time::new(t_end),
                processes,
            });
        }
        Ok(reports)
    }

    /// Read access to the state store.
    pub fn store(&self) -> &StateStore {
        &self.store
    }

    /// Mutable access to the state store, e.g. to register fields after construction.
    pub fn store_mut(&mut self) -> &mut StateStore {
        &mut self.store
    }
}

/// Runs one process over one sync interval of length `delta` (seconds).
fn run_interval(
    store: &mut StateStore,
    entry: &mut Entry,
    delta: f64,
) -> Result<ProcessSyncReport, SchedulerError> {
    let pid = entry.process.id();
    let reads = entry.process.reads();
    let writes = entry.process.writes();

    let stable = {
        let view = WorldView::new(&*store, pid, reads);
        entry.process.stable_dt(&view, entry.tier)
    };
    let stable_s = stable.value();
    if !(stable_s.is_finite() && stable_s > 0.0) {
        return Err(SchedulerError::InvalidStableDt {
            process: pid,
            value: stable,
        });
    }

    let ratio = delta / stable_s;
    let n = substep_count(ratio).ok_or(SchedulerError::TooManySubsteps {
        process: pid,
        ratio,
    })?;
    let dt = Time::new(delta / f64::from(n));

    let mut budgets: Vec<Budget> = Vec::new();
    for _ in 0..n {
        let mut ctx = StepCtx::new(store, pid, reads, writes);
        let report = entry.process.step(&mut ctx, dt, entry.tier)?;
        accumulate(&mut budgets, &report.budgets);
    }
    Ok(ProcessSyncReport {
        process: pid,
        substeps: n,
        budgets,
    })
}

/// `ceil(ratio)`, except that ratios within `RATIO_TOLERANCE` of an integer count as that
/// integer. Returns `None` if the count is zero or does not fit into `u32`.
fn substep_count(ratio: f64) -> Option<u32> {
    let nearest = ratio.round();
    let n = if (ratio - nearest).abs() <= RATIO_TOLERANCE * nearest {
        nearest
    } else {
        ratio.ceil()
    };
    (n >= 1.0 && n <= f64::from(u32::MAX)).then_some(n as u32)
}

/// Adds one substep's budgets to the running total of the interval.
///
/// `before` keeps the first substep's value, `after` takes the latest, `external` sums.
fn accumulate(total: &mut Vec<Budget>, step: &[Budget]) {
    for b in step {
        match total.iter_mut().find(|t| t.kind == b.kind) {
            Some(t) => {
                t.after = b.after;
                t.external += b.external;
            }
            None => total.push(*b),
        }
    }
}
