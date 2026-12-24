//! Scene-level overrides and the resulting parameter set.

use std::collections::BTreeMap;
use std::sync::Arc;

use echo_core::units::DimSig;

use crate::def::{ParamDef, Propagation};
use crate::error::ParamError;
use crate::registry::{ParamQuantity, check_dimension, check_dimensionless, hash_defs};

/// One requested change to a parameter.
///
/// Terms: PH-01-039
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Override {
    /// The new value in SI units.
    pub value: f64,
    /// The propagation mode to apply. `None` selects the parameter's first declared mode.
    pub propagation: Option<Propagation>,
}

/// A set of overrides keyed by parameter id, typically taken from a scene file.
///
/// ```
/// use echo_params::{Overrides, Propagation};
///
/// let mut o = Overrides::new();
/// o.set("const.G", 6.6e-11);
/// o.set_with_mode("const.G", 6.6e-11, Propagation::Local);
/// ```
///
/// Terms: PH-01-039
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Overrides {
    entries: BTreeMap<String, Override>,
}

impl Overrides {
    /// An empty override set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `id` to `value`, using the parameter's default propagation mode.
    pub fn set(&mut self, id: impl Into<String>, value: f64) -> &mut Self {
        self.entries.insert(
            id.into(),
            Override {
                value,
                propagation: None,
            },
        );
        self
    }

    /// Sets `id` to `value` with an explicit propagation mode.
    pub fn set_with_mode(
        &mut self,
        id: impl Into<String>,
        value: f64,
        propagation: Propagation,
    ) -> &mut Self {
        self.entries.insert(
            id.into(),
            Override {
                value,
                propagation: Some(propagation),
            },
        );
        self
    }

    /// Adds every entry of `other`; an entry of `other` replaces one with the same id.
    pub fn merge(&mut self, other: &Overrides) -> &mut Self {
        self.entries
            .extend(other.entries.iter().map(|(k, v)| (k.clone(), *v)));
        self
    }

    /// Number of overridden parameters.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no parameter is overridden.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates over `(id, override)` in id order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Override)> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v))
    }
}

/// An override that changed a parameter, as recorded in a [`ParamSet`].
#[derive(Debug, Clone, PartialEq)]
pub struct NonDefault {
    /// The parameter id.
    pub id: String,
    /// The unit string of the parameter.
    pub unit: String,
    /// The default value (SI).
    pub default: f64,
    /// The value in effect (SI).
    pub value: f64,
    /// The propagation mode in effect.
    pub propagation: Propagation,
    /// The changed inputs this value was recomputed from. Empty when it was set directly.
    pub derived_from: Vec<String>,
}

/// The parameter values in effect for one render: defaults plus validated overrides.
///
/// Terms: PH-01-039, PH-30-037
#[derive(Debug, Clone)]
pub struct ParamSet {
    defs: Arc<BTreeMap<String, ParamDef>>,
    values: BTreeMap<String, f64>,
    modes: BTreeMap<String, Propagation>,
    /// Recomputed parameters and the changed inputs of each.
    derived: BTreeMap<String, Vec<String>>,
}

impl ParamSet {
    pub(crate) fn new(
        defs: Arc<BTreeMap<String, ParamDef>>,
        order: &[String],
        overrides: &Overrides,
    ) -> Result<Self, ParamError> {
        let mut values: BTreeMap<String, f64> =
            defs.iter().map(|(id, d)| (id.clone(), d.default)).collect();
        let mut modes = BTreeMap::new();
        for (id, ov) in overrides.iter() {
            let def = defs
                .get(id)
                .ok_or_else(|| ParamError::UnknownId(id.to_string()))?;
            if !ov.value.is_finite() {
                return Err(ParamError::NotFinite {
                    id: id.to_string(),
                    value: ov.value,
                });
            }
            let (lo, hi) = def.range;
            if ov.value < lo || ov.value > hi {
                return Err(ParamError::OutOfRange {
                    id: id.to_string(),
                    value: ov.value,
                    lo,
                    hi,
                });
            }
            let mode = match ov.propagation {
                None => def.propagation[0],
                Some(mode) if def.propagation.contains(&mode) => mode,
                Some(mode) => {
                    return Err(ParamError::PropagationNotAllowed {
                        id: id.to_string(),
                        mode: mode.to_string(),
                        allowed: def
                            .propagation
                            .iter()
                            .map(|m| m.as_str())
                            .collect::<Vec<_>>()
                            .join(", "),
                    });
                }
            };
            values.insert(id.to_string(), ov.value);
            modes.insert(id.to_string(), mode);
        }
        let mut derived: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for id in order {
            // A value set by the user wins over its derivation.
            if modes.contains_key(id) {
                continue;
            }
            let def = &defs[id];
            let mut factor = 1.0;
            let mut inputs = Vec::new();
            for (input, power) in &def.derived {
                let spreads = derived.contains_key(input)
                    || modes.get(input) == Some(&Propagation::Consistent);
                if spreads && values[input].to_bits() != defs[input].default.to_bits() {
                    factor *= (values[input] / defs[input].default).powf(*power);
                    inputs.push(input.clone());
                }
            }
            if inputs.is_empty() {
                continue;
            }
            let value = def.default * factor;
            if !value.is_finite() {
                return Err(ParamError::NotDerivable {
                    id: id.clone(),
                    inputs: inputs.join(", "),
                    value,
                });
            }
            values.insert(id.clone(), value);
            derived.insert(id.clone(), inputs);
        }
        Ok(Self {
            defs,
            values,
            modes,
            derived,
        })
    }

    /// The value of `id` in effect as a typed quantity.
    pub fn get<Q: ParamQuantity>(&self, id: &str) -> Result<Q, ParamError> {
        let def = self.def(id)?;
        check_dimension::<Q>(def)?;
        Ok(Q::from_si_value(self.value_unchecked(id)))
    }

    /// The value of a dimensionless parameter in effect, as a raw `f64`.
    pub fn get_f64(&self, id: &str) -> Result<f64, ParamError> {
        let def = self.def(id)?;
        check_dimensionless(def)?;
        Ok(self.value_unchecked(id))
    }

    /// The value of `id` in effect as a raw number in SI units, whatever its dimension.
    ///
    /// Prefer [`ParamSet::get`]. This is for code whose own interface takes plain SI numbers.
    pub fn si_value(&self, id: &str) -> Result<f64, ParamError> {
        self.def(id)?;
        Ok(self.value_unchecked(id))
    }

    /// The unit signature of `id`.
    pub fn unit(&self, id: &str) -> Result<DimSig, ParamError> {
        Ok(self.def(id)?.unit)
    }

    /// Hash of the defaults. Identical to [`crate::Registry::defaults_hash`] and
    /// independent of the overrides, so it identifies the parameter schema used.
    pub fn defaults_hash(&self) -> String {
        hash_defs(&self.defs)
    }

    /// Every override whose value differs from the default, in id order.
    ///
    /// Reproduction metadata lists these.
    pub fn non_default(&self) -> Vec<NonDefault> {
        self.defs
            .values()
            .filter_map(|def| {
                let value = self.value_unchecked(&def.id);
                if value.to_bits() == def.default.to_bits() {
                    return None;
                }
                Some(NonDefault {
                    id: def.id.clone(),
                    unit: def.unit_str.clone(),
                    default: def.default,
                    value,
                    propagation: *self.modes.get(&def.id).unwrap_or(&Propagation::Consistent),
                    derived_from: self.derived.get(&def.id).cloned().unwrap_or_default(),
                })
            })
            .collect()
    }

    /// What the consistent mode could not follow: quantities kept at their real values although
    /// they depend on a changed parameter, and recomputed values outside their usual range.
    ///
    /// Terms: PH-30-037
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        for n in self.non_default() {
            let def = &self.defs[&n.id];
            if n.propagation == Propagation::Consistent {
                out.extend(
                    def.not_recomputed.iter().map(|what| {
                        format!("{}: 再計算していない（現実の値のまま）：{what}", n.id)
                    }),
                );
            }
            let (lo, hi) = def.range;
            if !n.derived_from.is_empty() && !(lo..=hi).contains(&n.value) {
                out.push(format!(
                    "{}: 導出した値 {:e} {} は、想定範囲 [{lo:e}, {hi:e}] の外にある",
                    n.id, n.value, n.unit
                ));
            }
        }
        out
    }

    /// How far this set is from reality. Zero at the defaults.
    ///
    /// Each parameter set by the user counts its distance from the default times its reach. The
    /// distance is `|log2(value / default)|`, or the change over half the allowed range when the
    /// ratio has no logarithm (a zero or a change of sign) or when the range starts below zero.
    /// The reach is one plus the number of parameters recomputed from it. Recomputed values are
    /// counted only there. The score is an index for people, not a physical quantity.
    ///
    /// Terms: PH-30-037
    pub fn divergence_score(&self) -> f64 {
        self.non_default()
            .iter()
            .filter(|n| n.derived_from.is_empty())
            .map(|n| {
                let (lo, hi) = self.defs[&n.id].range;
                let distance = if lo >= 0.0 && n.default > 0.0 && n.value > 0.0 {
                    (n.value / n.default).log2().abs()
                } else {
                    (n.value - n.default).abs() / (0.5 * (hi - lo))
                };
                distance * (1.0 + self.reach(&n.id) as f64)
            })
            .sum()
    }

    /// Number of recomputed parameters that follow from `id`.
    fn reach(&self, id: &str) -> usize {
        let mut reached = vec![id];
        loop {
            let before = reached.len();
            for (d, inputs) in &self.derived {
                if !reached.contains(&d.as_str())
                    && inputs.iter().any(|i| reached.contains(&i.as_str()))
                {
                    reached.push(d);
                }
            }
            if reached.len() == before {
                return before - 1;
            }
        }
    }

    fn def(&self, id: &str) -> Result<&ParamDef, ParamError> {
        self.defs
            .get(id)
            .ok_or_else(|| ParamError::UnknownId(id.to_string()))
    }

    fn value_unchecked(&self, id: &str) -> f64 {
        self.values[id]
    }
}
