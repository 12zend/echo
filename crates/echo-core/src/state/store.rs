//! `StateStore`: registered fields with dimension-checked typed access.

use std::any::Any;
use std::collections::HashMap;

use super::{FieldId, FieldSpec, StateError};
use crate::process::Process;
use crate::units::{Dimension, Quantity, Time};

/// One registered field: its specification and its values (`Vec<Quantity<D>>` behind `Any`).
struct Entry {
    spec: FieldSpec,
    data: Box<dyn Any + Send + Sync>,
}

/// Two distinct fields borrowed mutably at once, as returned by `write2`.
///
/// Terms: PH-01-006
pub type MutPair<'a, D1, D2> = (&'a mut [Quantity<D1>], &'a mut [Quantity<D2>]);

/// World state: a set of named, dimensioned fields and the world time.
///
/// Values are kept in registration order. The index maps a [`FieldId`] to its
/// slot, which lets [`StateStore::write2`] split the slot vector to borrow two
/// distinct fields mutably without `unsafe`.
///
/// Terms: PH-01-006, PH-01-003
pub struct StateStore {
    time: Time,
    entries: Vec<Entry>,
    index: HashMap<FieldId, usize>,
}

impl Default for StateStore {
    fn default() -> Self {
        Self {
            time: Time::new(0.0),
            entries: Vec::new(),
            index: HashMap::new(),
        }
    }
}

fn mismatch<D: Dimension>(spec: &FieldSpec) -> StateError {
    StateError::DimensionMismatch {
        field: spec.id,
        expected: D::SIG,
        found: spec.dim,
    }
}

fn check_dim<D: Dimension>(spec: &FieldSpec) -> Result<(), StateError> {
    if spec.dim == D::SIG {
        Ok(())
    } else {
        Err(mismatch::<D>(spec))
    }
}

/// Borrows the values of an entry as `&mut [Quantity<D>]` after checking the dimension.
fn slot_mut<D>(entry: &mut Entry) -> Result<&mut [Quantity<D>], StateError>
where
    D: Dimension + Send + Sync,
{
    let spec = entry.spec;
    check_dim::<D>(&spec)?;
    entry
        .data
        .downcast_mut::<Vec<Quantity<D>>>()
        .map(Vec::as_mut_slice)
        .ok_or_else(|| mismatch::<D>(&spec))
}

impl StateStore {
    /// Creates an empty store at time zero.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a field with its initial values.
    ///
    /// Fails if the name is already registered, if `D` differs from `spec.dim`,
    /// or if `init.len()` differs from `spec.len`.
    ///
    /// Terms: PH-01-006, PH-01-007
    pub fn register<D>(&mut self, spec: FieldSpec, init: Vec<Quantity<D>>) -> Result<(), StateError>
    where
        D: Dimension + Send + Sync,
    {
        if self.index.contains_key(&spec.id) {
            return Err(StateError::DuplicateField(spec.id));
        }
        check_dim::<D>(&spec)?;
        if init.len() != spec.len {
            return Err(StateError::LengthMismatch {
                field: spec.id,
                expected: spec.len,
                found: init.len(),
            });
        }
        self.index.insert(spec.id, self.entries.len());
        self.entries.push(Entry {
            spec,
            data: Box::new(init),
        });
        Ok(())
    }

    /// Returns the values of a field, checking that `D` matches its dimension.
    ///
    /// Terms: PH-01-006
    pub fn get<D>(&self, id: FieldId) -> Result<&[Quantity<D>], StateError>
    where
        D: Dimension + Send + Sync,
    {
        let entry = &self.entries[self.position(id)?];
        check_dim::<D>(&entry.spec)?;
        entry
            .data
            .downcast_ref::<Vec<Quantity<D>>>()
            .map(Vec::as_slice)
            .ok_or_else(|| mismatch::<D>(&entry.spec))
    }

    /// Returns the values of a field mutably, checking that `D` matches its dimension.
    ///
    /// Terms: PH-01-006
    pub fn get_mut<D>(&mut self, id: FieldId) -> Result<&mut [Quantity<D>], StateError>
    where
        D: Dimension + Send + Sync,
    {
        let idx = self.position(id)?;
        slot_mut::<D>(&mut self.entries[idx])
    }

    /// Mutably borrows two distinct fields at once.
    ///
    /// Fails with [`StateError::SameField`] if `a == b`, and with the usual
    /// dimension and lookup errors otherwise.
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
        if a == b {
            return Err(StateError::SameField(a));
        }
        let ia = self.position(a)?;
        let ib = self.position(b)?;
        let (lo, hi) = if ia < ib { (ia, ib) } else { (ib, ia) };
        let (head, tail) = self.entries.split_at_mut(hi);
        let (e_lo, e_hi) = (&mut head[lo], &mut tail[0]);
        let (entry_a, entry_b) = if ia < ib { (e_lo, e_hi) } else { (e_hi, e_lo) };
        let xa = slot_mut::<D1>(entry_a)?;
        let xb = slot_mut::<D2>(entry_b)?;
        Ok((xa, xb))
    }

    /// Returns the specification of a registered field.
    ///
    /// Terms: PH-01-006
    pub fn spec(&self, id: FieldId) -> Option<&FieldSpec> {
        self.index.get(&id).map(|&idx| &self.entries[idx].spec)
    }

    /// Returns the world time. Zero until the scheduler sets it.
    ///
    /// Terms: PH-01-003
    pub fn time(&self) -> Time {
        self.time
    }

    /// Sets the world time. Intended for the scheduler (T-0012).
    ///
    /// Terms: PH-01-003
    pub fn set_time(&mut self, t: Time) {
        self.time = t;
    }

    /// Checks a process's declarations against the store.
    ///
    /// Every declared field must be registered, and every written field must be
    /// owned by the declaring process. The scheduler calls this at registration.
    ///
    /// Terms: PH-01-021
    pub fn validate_declarations(&self, process: &dyn Process) -> Result<(), StateError> {
        let pid = process.id();
        for &id in process.reads() {
            self.position(id)?;
        }
        for &id in process.writes() {
            let spec = self.spec(id).ok_or(StateError::UnknownField(id))?;
            if spec.owner != pid {
                return Err(StateError::NotOwner {
                    process: pid,
                    field: id,
                    owner: spec.owner,
                });
            }
        }
        Ok(())
    }

    /// Returns the slot index of a field, or `UnknownField`.
    fn position(&self, id: FieldId) -> Result<usize, StateError> {
        self.index
            .get(&id)
            .copied()
            .ok_or(StateError::UnknownField(id))
    }
}
