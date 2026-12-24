//! Parameters that change with time (`docs/04` §8).

use toml::Value;

use crate::def::Propagation;
use crate::error::ParamError;
use crate::overrides::Overrides;
use crate::preset::number;
use crate::registry::Registry;

/// How a track goes from one key to the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    /// Straight line in the value.
    Linear,
    /// Straight line in the logarithm of the value. All keys must be positive.
    Log,
    /// Holds each value until the next key.
    Step,
}

/// The keys of one parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    /// The parameter id.
    pub param: String,
    /// The propagation mode, or `None` for the parameter's default mode.
    pub propagation: Option<Propagation>,
    /// The interpolation between keys.
    pub interpolation: Interpolation,
    /// `(time in seconds, value in SI units)`, strictly increasing in time.
    pub keys: Vec<(f64, f64)>,
}

impl Track {
    /// The value at `time`. Before the first and after the last key the value is held.
    pub fn value(&self, time: f64) -> f64 {
        let next = self.keys.partition_point(|&(t, _)| t <= time);
        if next == 0 {
            return self.keys[0].1;
        }
        let (t0, a) = self.keys[next - 1];
        let Some(&(t1, b)) = self.keys.get(next) else {
            return a;
        };
        let u = (time - t0) / (t1 - t0);
        match self.interpolation {
            Interpolation::Linear => a + (b - a) * u,
            Interpolation::Log => a * (b / a).powf(u),
            Interpolation::Step => a,
        }
    }
}

/// A set of tracks, read from TOML.
///
/// ```toml
/// [[track]]
/// param         = "env.planet.surface_gravity"
/// interpolation = "linear"            # or "log", "step"
/// propagation   = "consistent"        # optional
/// keys          = [[0.0, 9.798286553478626], [10.0, 3.7]]
/// ```
///
/// Terms: PH-01-039, PH-30-037
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Keyframes {
    /// One track per parameter.
    pub tracks: Vec<Track>,
}

impl Keyframes {
    /// Parses the tracks and checks them against `registry`: the parameters must be declared
    /// `keyframable`, and every key must be an allowed value.
    pub fn from_toml_str(text: &str, registry: &Registry) -> Result<Self, ParamError> {
        let table: toml::Table = text.parse().map_err(|source| ParamError::Toml {
            file: "keyframes".into(),
            source,
        })?;
        let invalid = |m: String| ParamError::Invalid(format!("keyframes: {m}"));
        let items = table
            .get("track")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("expected at least one `[[track]]`".into()))?;
        let mut tracks: Vec<Track> = Vec::new();
        for item in items {
            let text = |key: &str| item.get(key).and_then(Value::as_str);
            let param = text("param")
                .ok_or_else(|| invalid("a track needs `param`".into()))?
                .to_string();
            if !registry.def(&param)?.keyframable {
                return Err(invalid(format!("`{param}` is not keyframable")));
            }
            if tracks.iter().any(|t| t.param == param) {
                return Err(invalid(format!("`{param}` has two tracks")));
            }
            let interpolation = match text("interpolation") {
                None | Some("linear") => Interpolation::Linear,
                Some("log") => Interpolation::Log,
                Some("step") => Interpolation::Step,
                Some(other) => {
                    return Err(invalid(format!("unknown interpolation `{other}`")));
                }
            };
            let propagation = match text("propagation") {
                None => None,
                Some(m) => Some(
                    Propagation::parse(m)
                        .ok_or_else(|| invalid(format!("unknown propagation mode `{m}`")))?,
                ),
            };
            let keys: Vec<(f64, f64)> = item
                .get("keys")
                .and_then(Value::as_array)
                .and_then(|keys| {
                    keys.iter()
                        .map(|k| match k.as_array()?.as_slice() {
                            [t, v] => Some((number(t)?, number(v)?)),
                            _ => None,
                        })
                        .collect()
                })
                .filter(|k: &Vec<_>| !k.is_empty())
                .ok_or_else(|| {
                    invalid(format!("`{param}`: `keys` must be [[time, value], ...]"))
                })?;
            if keys.windows(2).any(|w| w[1].0 <= w[0].0) || keys.iter().any(|k| !k.0.is_finite()) {
                return Err(invalid(format!("`{param}`: key times must increase")));
            }
            if interpolation == Interpolation::Log && keys.iter().any(|k| k.1 <= 0.0) {
                return Err(invalid(format!("`{param}`: log keys must be positive")));
            }
            let track = Track {
                param,
                propagation,
                interpolation,
                keys,
            };
            // The interpolated values stay between the keys, so checking the keys is enough.
            for &(t, _) in &track.keys {
                registry.with_overrides(&overrides(std::slice::from_ref(&track), t))?;
            }
            tracks.push(track);
        }
        Ok(Self { tracks })
    }

    /// The overrides in effect at `time` (s).
    pub fn at(&self, time: f64) -> Overrides {
        overrides(&self.tracks, time)
    }

    /// The first and the last key time (s).
    pub fn span(&self) -> (f64, f64) {
        self.tracks
            .iter()
            .flat_map(|t| &t.keys)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), k| {
                (lo.min(k.0), hi.max(k.0))
            })
    }
}

fn overrides(tracks: &[Track], time: f64) -> Overrides {
    let mut out = Overrides::new();
    for t in tracks {
        match t.propagation {
            None => out.set(&t.param, t.value(time)),
            Some(mode) => out.set_with_mode(&t.param, t.value(time), mode),
        };
    }
    out
}
