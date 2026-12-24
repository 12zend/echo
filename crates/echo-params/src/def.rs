//! Parameter definitions: the fields of one `[<id>]` table in `params/**/*.toml`.

use echo_core::units::DimSig;
use toml::Value;

use crate::error::ParamError;
use crate::unit::parse_unit;

/// How a change to a parameter is allowed to propagate (`docs/04_counterfactual_parameters.md` §3).
///
/// This module only records and validates the mode. Recomputing the dependency
/// graph is left to later tasks.
///
/// Terms: PH-01-039
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Propagation {
    /// Recompute every derived quantity along the dependency graph.
    Consistent,
    /// Apply only to the region, object or process the override names.
    Local,
    /// Replace the value only where it is read, without recomputing derived quantities.
    Direct,
}

impl Propagation {
    /// The TOML spelling of this mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Propagation::Consistent => "consistent",
            Propagation::Local => "local",
            Propagation::Direct => "direct",
        }
    }

    pub(crate) fn parse(text: &str) -> Option<Self> {
        match text {
            "consistent" => Some(Propagation::Consistent),
            "local" => Some(Propagation::Local),
            "direct" => Some(Propagation::Direct),
            _ => None,
        }
    }
}

impl core::fmt::Display for Propagation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One parameter, as declared in a `params/` file.
///
/// Terms: PH-01-039
#[derive(Debug, Clone, PartialEq)]
pub struct ParamDef {
    /// Dotted id, e.g. `const.G` for `[const.G]`.
    pub id: String,
    /// Human-readable label (Japanese).
    pub label: String,
    /// Parsed SI dimension of `unit_str`.
    pub unit: DimSig,
    /// Unit string exactly as written in the file.
    pub unit_str: String,
    /// Default value in SI units. Equals reality (`docs/04` §1).
    pub default: f64,
    /// Standard uncertainty of the default, if the source gives one.
    pub uncertainty: Option<f64>,
    /// Source citation (document, database and edition).
    pub source: String,
    /// Allowed range `(lo, hi)` for overrides, in SI units.
    pub range: (f64, f64),
    /// Propagation modes this parameter may be overridden with. Never empty.
    pub propagation: Vec<Propagation>,
    /// Ids or id patterns this parameter affects (recorded only).
    pub affects: Vec<String>,
    /// The law that gives this parameter from others: `(input id, power)`.
    ///
    /// The value scales as the product of `(input / its default)^power`. It is applied when an
    /// input changes in the [`Propagation::Consistent`] mode. Empty for a free parameter.
    pub derived: Vec<(String, f64)>,
    /// Quantities that depend on this parameter in nature but are kept at their real values
    /// (measured tables and the like). Listed as warnings in the consistent mode.
    pub not_recomputed: Vec<String>,
    /// Whether the parameter may be animated with keyframes.
    pub keyframable: bool,
    /// Term ids (`PH-xx-yyy`) this parameter is used by.
    pub terms: Vec<String>,
}

const KNOWN_KEYS: [&str; 12] = [
    "label",
    "unit",
    "default",
    "uncertainty",
    "source",
    "range",
    "propagation",
    "affects",
    "derived",
    "not_recomputed",
    "keyframable",
    "terms",
];

/// Builds a [`ParamDef`] from the table `[id]` found in `file`.
pub(crate) fn parse_def(file: &str, id: &str, table: &toml::Table) -> Result<ParamDef, ParamError> {
    let schema = |message: String| ParamError::Schema {
        file: file.to_string(),
        id: id.to_string(),
        message,
    };

    if let Some(key) = table.keys().find(|k| !KNOWN_KEYS.contains(&k.as_str())) {
        return Err(schema(format!("unknown key `{key}`")));
    }

    let label = req_str(table, "label").map_err(schema)?;
    let unit_str = req_str(table, "unit").map_err(schema)?;
    let unit = parse_unit(&unit_str)?;

    let default = req_f64(table, "default").map_err(schema)?;
    if !default.is_finite() {
        return Err(schema(format!("default {default} is not finite")));
    }

    let uncertainty = match table.get("uncertainty") {
        None => None,
        Some(v) => {
            let u = as_f64(v).ok_or_else(|| schema("`uncertainty` must be a number".into()))?;
            if !(u.is_finite() && u >= 0.0) {
                return Err(schema(format!("uncertainty {u} must be finite and >= 0")));
            }
            Some(u)
        }
    };

    let source = req_str(table, "source").map_err(schema)?;
    if source.trim().is_empty() {
        return Err(schema("`source` must not be empty".into()));
    }

    let range = {
        let items = req_array(table, "range").map_err(schema)?;
        let nums: Vec<f64> = items.iter().filter_map(as_f64).collect();
        match nums.as_slice() {
            [lo, hi] if lo.is_finite() && hi.is_finite() && lo <= hi => (*lo, *hi),
            _ => {
                return Err(schema(
                    "`range` must be [lo, hi] with two finite numbers and lo <= hi".into(),
                ));
            }
        }
    };
    if default < range.0 || default > range.1 {
        return Err(schema(format!(
            "default {default} is outside its range [{}, {}]",
            range.0, range.1
        )));
    }

    let propagation = {
        let items = req_array(table, "propagation").map_err(schema)?;
        let mut modes = Vec::new();
        for item in items {
            let text = item
                .as_str()
                .ok_or_else(|| schema("`propagation` must be an array of strings".into()))?;
            let mode = Propagation::parse(text)
                .ok_or_else(|| schema(format!("unknown propagation mode `{text}`")))?;
            if modes.contains(&mode) {
                return Err(schema(format!("propagation mode `{text}` is listed twice")));
            }
            modes.push(mode);
        }
        if modes.is_empty() {
            return Err(schema("`propagation` must not be empty".into()));
        }
        modes
    };

    let derived = match table.get("derived") {
        None => Vec::new(),
        Some(Value::Table(t)) => t
            .iter()
            .map(|(input, power)| match as_f64(power) {
                Some(p) if p.is_finite() && p != 0.0 => Ok((input.clone(), p)),
                _ => Err(schema(format!(
                    "`derived` power of `{input}` must be a finite nonzero number"
                ))),
            })
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err(schema("`derived` must be a table `{ id = power }`".into())),
    };

    Ok(ParamDef {
        id: id.to_string(),
        label,
        unit,
        unit_str,
        default,
        uncertainty,
        source,
        range,
        propagation,
        affects: opt_str_array(table, "affects").map_err(schema)?,
        derived,
        not_recomputed: opt_str_array(table, "not_recomputed").map_err(schema)?,
        keyframable: match table.get("keyframable") {
            None => false,
            Some(Value::Boolean(b)) => *b,
            Some(_) => return Err(schema("`keyframable` must be a boolean".into())),
        },
        terms: opt_str_array(table, "terms").map_err(schema)?,
    })
}

fn as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Float(f) => Some(*f),
        Value::Integer(i) => Some(*i as f64),
        _ => None,
    }
}

fn req_str(table: &toml::Table, key: &str) -> Result<String, String> {
    match table.get(key) {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(_) => Err(format!("`{key}` must be a string")),
        None => Err(format!("missing required key `{key}`")),
    }
}

fn req_f64(table: &toml::Table, key: &str) -> Result<f64, String> {
    match table.get(key) {
        Some(v) => as_f64(v).ok_or_else(|| format!("`{key}` must be a number")),
        None => Err(format!("missing required key `{key}`")),
    }
}

fn req_array<'a>(table: &'a toml::Table, key: &str) -> Result<&'a Vec<Value>, String> {
    match table.get(key) {
        Some(Value::Array(a)) => Ok(a),
        Some(_) => Err(format!("`{key}` must be an array")),
        None => Err(format!("missing required key `{key}`")),
    }
}

fn opt_str_array(table: &toml::Table, key: &str) -> Result<Vec<String>, String> {
    match table.get(key) {
        None => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| format!("`{key}` must be an array of strings"))
            })
            .collect(),
        Some(_) => Err(format!("`{key}` must be an array of strings")),
    }
}
