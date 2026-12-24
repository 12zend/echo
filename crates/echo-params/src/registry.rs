//! The parameter registry: loads `params/**/*.toml` and answers typed lookups of defaults.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use echo_core::units::{DimSig, Dimension, Quantity};
use sha2::{Digest, Sha256};

use crate::def::{ParamDef, parse_def};
use crate::error::ParamError;
use crate::overrides::{Overrides, ParamSet};

/// Version tag written at the head of the canonical form hashed by [`Registry::defaults_hash`].
const HASH_FORMAT: &str = "echo-params defaults v1";

/// A quantity type that a parameter value can be read into.
///
/// Implemented for every `Quantity<D, f64>` whose dimension `D` is a [`Dimension`],
/// so `get::<Velocity>(id)` works with the aliases from `echo_core::units`.
///
/// Terms: PH-01-040
pub trait ParamQuantity: Sized {
    /// The SI dimension of this quantity type.
    fn dim_sig() -> DimSig;
    /// Wraps an SI value.
    fn from_si_value(value: f64) -> Self;
}

impl<D: Dimension> ParamQuantity for Quantity<D, f64> {
    fn dim_sig() -> DimSig {
        D::SIG
    }

    fn from_si_value(value: f64) -> Self {
        Quantity::new(value)
    }
}

/// All parameters defined under `params/`, with their defaults.
///
/// A registry is immutable. Overrides produce a [`ParamSet`] via
/// [`Registry::with_overrides`], and the registry itself always reports defaults.
///
/// Terms: PH-01-039, PH-30-037
#[derive(Debug, Clone)]
pub struct Registry {
    defs: Arc<BTreeMap<String, ParamDef>>,
    /// Derived parameters, inputs before outputs.
    order: Arc<Vec<String>>,
    locked: bool,
}

impl Registry {
    /// Loads every `*.toml` file under `dir`, recursively.
    ///
    /// Files are read in path order, so the result does not depend on the
    /// directory iteration order of the file system. A table is a parameter
    /// when it has a `label` key. Other tables are namespaces and are
    /// descended into.
    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self, ParamError> {
        let dir = dir.as_ref();
        let mut files = Vec::new();
        collect_toml_files(dir, &mut files)?;
        files.sort();

        let mut sources = Vec::with_capacity(files.len());
        for path in &files {
            let text = fs::read_to_string(path).map_err(|source| ParamError::Io {
                path: path.display().to_string(),
                source,
            })?;
            let name = path.strip_prefix(dir).unwrap_or(path).display().to_string();
            sources.push((name, text));
        }
        Self::from_sources(sources)
    }

    /// Builds a registry from `(file name, TOML text)` pairs, in the given order.
    ///
    /// The file name is only used in error messages.
    pub fn from_toml_strs(sources: &[(&str, &str)]) -> Result<Self, ParamError> {
        Self::from_sources(
            sources
                .iter()
                .map(|(name, text)| (name.to_string(), text.to_string()))
                .collect(),
        )
    }

    fn from_sources(sources: Vec<(String, String)>) -> Result<Self, ParamError> {
        let mut defs: BTreeMap<String, ParamDef> = BTreeMap::new();
        let mut origin: BTreeMap<String, String> = BTreeMap::new();
        for (file, text) in sources {
            let table: toml::Table = text.parse().map_err(|source| ParamError::Toml {
                file: file.clone(),
                source,
            })?;
            let mut found = Vec::new();
            collect_params(&file, &table, "", &mut found)?;
            for (id, def) in found {
                if let Some(first) = origin.get(&id) {
                    return Err(ParamError::DuplicateId {
                        id,
                        first: first.clone(),
                        second: file,
                    });
                }
                origin.insert(id.clone(), file.clone());
                defs.insert(id, def);
            }
        }
        let order = derivation_order(&defs, &origin)?;
        Ok(Self {
            defs: Arc::new(defs),
            order: Arc::new(order),
            locked: false,
        })
    }

    /// Number of parameters.
    pub fn len(&self) -> usize {
        self.defs.len()
    }

    /// Whether the registry holds no parameters.
    pub fn is_empty(&self) -> bool {
        self.defs.is_empty()
    }

    /// Iterates over parameter ids in sorted order.
    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.defs.keys().map(String::as_str)
    }

    /// The definition of parameter `id`.
    pub fn def(&self, id: &str) -> Result<&ParamDef, ParamError> {
        self.defs
            .get(id)
            .ok_or_else(|| ParamError::UnknownId(id.to_string()))
    }

    /// The default value of `id` as a typed quantity.
    ///
    /// Fails when the quantity type's dimension differs from the declared unit.
    pub fn get<Q: ParamQuantity>(&self, id: &str) -> Result<Q, ParamError> {
        let def = self.def(id)?;
        check_dimension::<Q>(def)?;
        Ok(Q::from_si_value(def.default))
    }

    /// The default value of a dimensionless parameter as a raw `f64`.
    pub fn get_f64(&self, id: &str) -> Result<f64, ParamError> {
        let def = self.def(id)?;
        check_dimensionless(def)?;
        Ok(def.default)
    }

    /// SHA-256 (lowercase hex) of the canonical form of all defaults.
    ///
    /// The canonical form lists `(id, unit_str, default bits)` for every parameter in
    /// id order. It does not depend on overrides, ranges or propagation modes.
    /// `params/DEFAULTS.lock` stores this value.
    pub fn defaults_hash(&self) -> String {
        hash_defs(&self.defs)
    }

    /// Applies overrides and returns the resulting parameter set.
    ///
    /// Fails for unknown ids, non-finite or out-of-range values, and propagation
    /// modes the parameter does not declare.
    pub fn with_overrides(&self, overrides: &Overrides) -> Result<ParamSet, ParamError> {
        let set = ParamSet::new(Arc::clone(&self.defs), &self.order, overrides)?;
        if self.locked {
            if let Some(first) = set.non_default().iter().find(|n| n.derived_from.is_empty()) {
                return Err(ParamError::Locked(first.id.clone()));
            }
        }
        Ok(set)
    }

    /// The same registry, locked to reality: [`Registry::with_overrides`] then rejects every
    /// override that departs from a default (`docs/04` §8).
    ///
    /// Terms: PH-30-037
    pub fn locked(mut self) -> Self {
        self.locked = true;
        self
    }

    /// Whether the registry is locked to reality.
    pub fn is_locked(&self) -> bool {
        self.locked
    }

    /// Every parameter that follows from `id` through the declared derivations, inputs before
    /// outputs.
    pub fn dependents<'a>(&'a self, id: &'a str) -> Vec<&'a str> {
        let mut reached = vec![id];
        for d in self.order.iter() {
            let inputs = &self.defs[d].derived;
            if inputs.iter().any(|(i, _)| reached.contains(&i.as_str())) {
                reached.push(d);
            }
        }
        reached.remove(0);
        reached
    }
}

pub(crate) fn hash_defs(defs: &BTreeMap<String, ParamDef>) -> String {
    let mut hasher = Sha256::new();
    hasher.update(HASH_FORMAT.as_bytes());
    hasher.update(b"\n");
    for (id, def) in defs {
        let line = format!("{id}\t{}\t{:016x}\n", def.unit_str, def.default.to_bits());
        hasher.update(line.as_bytes());
    }
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

pub(crate) fn check_dimension<Q: ParamQuantity>(def: &ParamDef) -> Result<(), ParamError> {
    let requested = Q::dim_sig();
    if requested == def.unit {
        Ok(())
    } else {
        Err(ParamError::DimensionMismatch {
            id: def.id.clone(),
            requested,
            declared: def.unit,
        })
    }
}

pub(crate) fn check_dimensionless(def: &ParamDef) -> Result<(), ParamError> {
    if def.unit == DimSig::DIMENSIONLESS {
        Ok(())
    } else {
        Err(ParamError::NotDimensionless {
            id: def.id.clone(),
            unit: def.unit_str.clone(),
        })
    }
}

fn collect_toml_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), ParamError> {
    let entries = fs::read_dir(dir).map_err(|source| ParamError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    for entry in entries {
        let path = entry
            .map_err(|source| ParamError::Io {
                path: dir.display().to_string(),
                source,
            })?
            .path();
        if path.is_dir() {
            collect_toml_files(&path, out)?;
        } else if path.extension().is_some_and(|ext| ext == "toml") {
            out.push(path);
        }
    }
    Ok(())
}

/// Walks a parsed file and collects `(id, definition)` for every parameter table.
fn collect_params(
    file: &str,
    table: &toml::Table,
    prefix: &str,
    out: &mut Vec<(String, ParamDef)>,
) -> Result<(), ParamError> {
    for (key, value) in table {
        let id = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        let sub = value.as_table().ok_or_else(|| ParamError::Schema {
            file: file.to_string(),
            id: id.clone(),
            message: "expected a table `[<id>]`, found a plain value".into(),
        })?;
        if sub.contains_key("label") {
            out.push((id.clone(), parse_def(file, &id, sub)?));
        } else {
            collect_params(file, sub, &id, out)?;
        }
    }
    Ok(())
}

/// Orders the derived parameters so that inputs come first. Fails on unknown inputs and cycles.
fn derivation_order(
    defs: &BTreeMap<String, ParamDef>,
    origin: &BTreeMap<String, String>,
) -> Result<Vec<String>, ParamError> {
    let schema = |id: &str, message: String| ParamError::Schema {
        file: origin[id].clone(),
        id: id.to_string(),
        message,
    };
    let mut pending: Vec<&ParamDef> = defs.values().filter(|d| !d.derived.is_empty()).collect();
    for def in &pending {
        for (input, _) in &def.derived {
            match defs.get(input) {
                None => {
                    let message = format!("`derived` names the unknown parameter `{input}`");
                    return Err(schema(&def.id, message));
                }
                Some(d) if d.default == 0.0 => {
                    let message = format!("`derived` input `{input}` has the default 0");
                    return Err(schema(&def.id, message));
                }
                Some(_) => {}
            }
        }
    }
    let mut order: Vec<String> = Vec::with_capacity(pending.len());
    while !pending.is_empty() {
        let (ready, waiting): (Vec<&ParamDef>, Vec<&ParamDef>) = pending.iter().partition(|d| {
            d.derived
                .iter()
                .all(|(i, _)| defs[i].derived.is_empty() || order.contains(i))
        });
        if ready.is_empty() {
            return Err(schema(&waiting[0].id, "`derived` forms a cycle".into()));
        }
        order.extend(ready.iter().map(|d| d.id.clone()));
        pending = waiting;
    }
    Ok(order)
}
