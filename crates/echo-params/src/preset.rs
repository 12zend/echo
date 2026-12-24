//! Named combinations of overrides (`presets/*.toml`, `docs/04` §8).

use std::fs;
use std::path::Path;

use toml::Value;

use crate::def::Propagation;
use crate::error::ParamError;
use crate::overrides::Overrides;
use crate::registry::Registry;

/// A named set of overrides.
///
/// ```toml
/// label       = "火星並みの重力"
/// description = "..."
///
/// [params]
/// "env.planet.surface_gravity" = 3.7                              # default mode
/// "const.c" = { value = 3.0e7, propagation = "direct" }
/// ```
///
/// Terms: PH-01-039, PH-30-037
#[derive(Debug, Clone, PartialEq)]
pub struct Preset {
    /// File stem, used on the command line.
    pub name: String,
    /// Human-readable label (Japanese).
    pub label: String,
    /// What the preset changes, and what it does not.
    pub description: String,
    /// The overrides.
    pub overrides: Overrides,
}

impl Preset {
    /// Parses one preset file.
    pub fn from_toml_str(name: &str, text: &str) -> Result<Self, ParamError> {
        let invalid = |m: String| ParamError::Invalid(format!("preset `{name}`: {m}"));
        let table: toml::Table = text.parse().map_err(|source| ParamError::Toml {
            file: format!("{name}.toml"),
            source,
        })?;
        if let Some(k) = table
            .keys()
            .find(|k| !["label", "description", "params"].contains(&k.as_str()))
        {
            return Err(invalid(format!("unknown key `{k}`")));
        }
        let string = |key: &str| {
            table
                .get(key)
                .and_then(Value::as_str)
                .map(str::to_string)
                .ok_or_else(|| invalid(format!("`{key}` must be a string")))
        };
        let params = table
            .get("params")
            .and_then(Value::as_table)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| invalid("`[params]` must list at least one parameter".into()))?;
        let mut overrides = Overrides::new();
        for (id, entry) in params {
            let bad = || {
                invalid(format!(
                    "`{id}` must be a number or {{ value = ..., propagation = ... }}"
                ))
            };
            if let Some(v) = number(entry) {
                overrides.set(id, v);
                continue;
            }
            let t = entry.as_table().ok_or_else(bad)?;
            let value = t.get("value").and_then(number).ok_or_else(bad)?;
            let mode = t
                .get("propagation")
                .and_then(Value::as_str)
                .and_then(Propagation::parse)
                .ok_or_else(bad)?;
            overrides.set_with_mode(id, value, mode);
        }
        Ok(Self {
            name: name.to_string(),
            label: string("label")?,
            description: string("description")?,
            overrides,
        })
    }

    /// Loads every `*.toml` of `dir` in name order and checks it against `registry`.
    pub fn load_dir(dir: impl AsRef<Path>, registry: &Registry) -> Result<Vec<Self>, ParamError> {
        let dir = dir.as_ref();
        let io = |path: &Path, source| ParamError::Io {
            path: path.display().to_string(),
            source,
        };
        let mut paths = Vec::new();
        for entry in fs::read_dir(dir).map_err(|e| io(dir, e))? {
            let path = entry.map_err(|e| io(dir, e))?.path();
            if path.extension().is_some_and(|e| e == "toml") {
                paths.push(path);
            }
        }
        paths.sort();
        paths
            .iter()
            .map(|path| {
                let text = fs::read_to_string(path).map_err(|e| io(path, e))?;
                let name = path.file_stem().unwrap_or_default().to_string_lossy();
                let preset = Self::from_toml_str(&name, &text)?;
                registry.with_overrides(&preset.overrides)?;
                Ok(preset)
            })
            .collect()
    }
}

pub(crate) fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Float(f) => Some(*f),
        Value::Integer(i) => Some(*i as f64),
        _ => None,
    }
}
