//! The options that every command shares: which world is rendered (`docs/04` §8).
//!
//! `--set id=value[@mode]`, `--preset name`, `--keyframes file --time s`, `--frames n` and
//! `--reality`. Every command that draws writes `world.json` next to its images: the parameters
//! that depart from reality, where they came from, what was not recomputed, and the divergence
//! score.
//!
//! Terms: PH-01-039, PH-30-037, PH-31-017

use std::fs;
use std::path::{Path, PathBuf};

use echo_lab::{ImageKind, LabImage, png};
use echo_params::{Keyframes, Overrides, ParamSet, Preset, Propagation, Registry};
use serde_json::{Value, json};

use crate::{CliError, err, load_registry};

/// File name of the record written by [`World::record`].
pub const WORLD_FILE: &str = "world.json";
/// Project file in the parent of the parameter directory. `reality_only = true` locks it.
pub const PROJECT_FILE: &str = "echo-project.toml";

/// Help text of the shared options.
pub const WORLD_USAGE: &str = "options of every command that draws:
       --set <param>=<SI value>[@consistent|local|direct]   change one parameter (repeatable)
       --preset <name>                                      apply presets/<name>.toml (repeatable)
       --keyframes <file> [--time <s>]                      take the parameters at one time
       --keyframes <file> --frames <n>                      draw n frames over the keys, into <out>/frame_0000 ...
       --play <start>:<end> --frames <n>                    let the phenomena of the scene go on: n frames
       --reality                                            reject every departure from the defaults
       echo-cli compare <command ...>                       draw reality and the changed world side by side
       echo-cli presets                                     list the presets";

/// The shared options, separated from the arguments of a command.
#[derive(Debug, Clone, Default)]
pub struct World {
    /// Overrides of `--set`, applied last.
    pub set: Overrides,
    /// Preset names, applied in order.
    pub presets: Vec<String>,
    /// Keyframe file.
    pub keyframes: Option<PathBuf>,
    /// Time (s) at which the keyframes are read.
    pub time: Option<f64>,
    /// Number of frames to draw.
    pub frames: Option<usize>,
    /// First and last time (s) of a series of pictures of the phenomena.
    pub play: Option<(f64, f64)>,
    /// Time (s) by which the phenomena have gone on.
    pub clock: f64,
    /// Rejects departures from the defaults.
    pub reality: bool,
}

impl World {
    /// Splits `args` into the shared options and the rest.
    pub fn split(args: &[String]) -> Result<(Self, Vec<String>), CliError> {
        let mut world = Self::default();
        let mut rest = Vec::new();
        let mut it = args.iter();
        while let Some(arg) = it.next() {
            let mut value = || {
                it.next()
                    .ok_or_else(|| CliError(format!("{arg} needs a value")))
            };
            match arg.as_str() {
                "--set" => parse_set(value()?, &mut world.set)?,
                "--preset" => world.presets.push(value()?.clone()),
                "--keyframes" => world.keyframes = Some(PathBuf::from(value()?)),
                "--time" => world.time = Some(value()?.parse().map_err(err)?),
                "--frames" => world.frames = Some(value()?.parse().map_err(err)?),
                "--play" => {
                    let text = value()?;
                    let bad = || CliError(format!("--play needs <start>:<end> in seconds: {text}"));
                    let (a, b) = text.split_once(':').ok_or_else(bad)?;
                    let number = |s: &str| s.parse::<f64>().map_err(|_| bad());
                    world.play = Some((number(a)?, number(b)?));
                }
                "--reality" => world.reality = true,
                _ => rest.push(arg.clone()),
            }
        }
        if world.keyframes.is_none() && world.time.is_some() {
            return Err(CliError("--time needs --keyframes".into()));
        }
        if world.keyframes.is_none() && world.play.is_none() && world.frames.is_some() {
            return Err(CliError("--frames needs --keyframes or --play".into()));
        }
        if world.play.is_some() && world.frames.is_none() {
            return Err(CliError("--play needs --frames".into()));
        }
        if world.time.is_some() && world.frames.is_some() {
            return Err(CliError("--time and --frames exclude each other".into()));
        }
        if world.frames == Some(0) {
            return Err(CliError("--frames must be positive".into()));
        }
        Ok((world, rest))
    }

    /// Loads the registry of `params`, locked when asked here or by the project file.
    pub fn registry(&self, params: &Path) -> Result<Registry, CliError> {
        let registry = load_registry(params)?;
        Ok(if self.reality || project_is_locked(params)? {
            registry.locked()
        } else {
            registry
        })
    }

    /// The overrides in effect: presets, then keyframes, then `--set`.
    pub fn overrides(&self, params: &Path, registry: &Registry) -> Result<Overrides, CliError> {
        let mut out = Overrides::new();
        for name in &self.presets {
            let path = presets_dir(params).join(format!("{name}.toml"));
            let text = read(&path)?;
            let preset = Preset::from_toml_str(name, &text).map_err(err)?;
            out.merge(&preset.overrides);
        }
        if let Some(path) = &self.keyframes {
            let keys = Keyframes::from_toml_str(&read(path)?, registry).map_err(err)?;
            out.merge(&keys.at(self.time.unwrap_or(keys.span().0)));
        }
        out.merge(&self.set);
        Ok(out)
    }

    /// The times of the frames, evenly spaced from the first to the last key.
    pub fn frame_times(&self, params: &Path) -> Result<Option<Vec<f64>>, CliError> {
        let Some(n) = self.frames else {
            return Ok(None);
        };
        let (lo, hi) = match (self.play, &self.keyframes) {
            (Some(span), _) => span,
            (None, Some(path)) => Keyframes::from_toml_str(&read(path)?, &self.registry(params)?)
                .map_err(err)?
                .span(),
            (None, None) => return Ok(None),
        };
        let step = if n > 1 {
            (hi - lo) / (n - 1) as f64
        } else {
            0.0
        };
        Ok(Some((0..n).map(|i| lo + step * i as f64).collect()))
    }
}

/// Writes `world.json`: how `params` departs from reality.
///
/// Terms: PH-30-037
pub fn record(dir: &Path, params: &ParamSet) -> Result<(), CliError> {
    fs::create_dir_all(dir).map_err(err)?;
    let text = serde_json::to_string_pretty(&describe(params)).map_err(err)?;
    fs::write(dir.join(WORLD_FILE), text + "\n").map_err(err)
}

/// The departures of `params` from reality.
pub fn describe(params: &ParamSet) -> Value {
    let changed = params.non_default();
    json!({
        "badge": if changed.is_empty() { "現実" } else { "反事実" },
        "divergence_score": params.divergence_score(),
        "defaults_hash": params.defaults_hash(),
        "non_default": changed.iter().map(|n| json!({
            "id": n.id, "unit": n.unit, "default": n.default, "value": n.value,
            "propagation": n.propagation.as_str(), "derived_from": n.derived_from,
        })).collect::<Vec<_>>(),
        "warnings": params.warnings(),
    })
}

/// The presets that belong to the parameter directory `params`.
pub fn load_presets(params: &Path) -> Result<Vec<Preset>, CliError> {
    Preset::load_dir(presets_dir(params), &load_registry(params)?).map_err(err)
}

fn presets_dir(params: &Path) -> PathBuf {
    sibling(params, "presets")
}

fn sibling(params: &Path, name: &str) -> PathBuf {
    params.parent().unwrap_or(Path::new("")).join(name)
}

fn project_is_locked(params: &Path) -> Result<bool, CliError> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Project {
        #[serde(default)]
        reality_only: bool,
    }
    let path = sibling(params, PROJECT_FILE);
    if !path.exists() {
        return Ok(false);
    }
    let project: Project = toml::from_str(&read(&path)?).map_err(err)?;
    Ok(project.reality_only)
}

fn read(path: &Path) -> Result<String, CliError> {
    fs::read_to_string(path).map_err(|e| CliError(format!("cannot read {}: {e}", path.display())))
}

fn parse_set(text: &str, out: &mut Overrides) -> Result<(), CliError> {
    let bad = || CliError(format!("--set needs <param>=<value>[@mode]: {text}"));
    let (id, value) = text.split_once('=').ok_or_else(bad)?;
    let (value, mode) = match value.split_once('@') {
        None => (value, None),
        Some((v, m)) => (v, Some(m)),
    };
    let value: f64 = value.parse().map_err(|_| bad())?;
    match mode {
        None => out.set(id, value),
        Some("consistent") => out.set_with_mode(id, value, Propagation::Consistent),
        Some("local") => out.set_with_mode(id, value, Propagation::Local),
        Some("direct") => out.set_with_mode(id, value, Propagation::Direct),
        Some(_) => return Err(bad()),
    };
    Ok(())
}

/// Compares the pictures of the same name in two directories. For each it writes
/// `compare_<name>.png` into `out`: reality, the changed world, and the difference map (grey is
/// no difference). Returns `(name, mean absolute difference of the encoded values)`.
///
/// Both pictures keep their own exposure, as each camera would.
///
/// Terms: PH-31-017
pub fn compare_dirs(
    reality: &Path,
    changed: &Path,
    out: &Path,
) -> Result<Vec<(String, f64)>, CliError> {
    let mut names: Vec<String> = fs::read_dir(reality)
        .map_err(err)?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.ends_with(".png") || n.ends_with(".ppm"))
        .collect();
    names.sort();
    let mut report = Vec::new();
    for name in names {
        if !changed.join(&name).exists() {
            continue;
        }
        let a = decode(&reality.join(&name))?;
        let b = decode(&changed.join(&name))?;
        if (a.width, a.height) != (b.width, b.height) {
            continue;
        }
        let gap = 4;
        let width = 3 * a.width + 2 * gap;
        let mut pixels = vec![[1.0f32; 3]; width * a.height];
        let mut total = 0.0;
        for y in 0..a.height {
            for x in 0..a.width {
                let (p, q) = (a.pixels[y * a.width + x], b.pixels[y * a.width + x]);
                let row = y * width;
                pixels[row + x] = linear(p);
                pixels[row + a.width + gap + x] = linear(q);
                let mut d = [0.0f64; 3];
                for c in 0..3 {
                    d[c] = f64::from(q[c]) - f64::from(p[c]);
                    total += d[c].abs();
                }
                pixels[row + 2 * (a.width + gap) + x] = linear(d.map(|v| (0.5 + 0.5 * v) as f32));
            }
        }
        let mean = total / (3 * a.width * a.height) as f64;
        let stem = name.rsplit_once('.').map_or(name.as_str(), |(s, _)| s);
        let picture = LabImage {
            name: format!("compare_{stem}"),
            caption: "現実｜反事実｜差（灰色は差なし）".into(),
            kind: ImageKind::Diagnostic,
            width,
            height: a.height,
            pixels,
        };
        fs::write(
            out.join(format!("compare_{stem}.png")),
            png::encode(&picture),
        )
        .map_err(err)?;
        report.push((name, mean));
    }
    Ok(report)
}

fn linear(encoded: [f32; 3]) -> [f32; 3] {
    encoded.map(|v| {
        if v <= 0.040_45 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    })
}

struct Picture {
    width: usize,
    height: usize,
    /// Encoded sRGB values from 0 to 1.
    pixels: Vec<[f32; 3]>,
}

fn decode(path: &Path) -> Result<Picture, CliError> {
    let bytes = fs::read(path).map_err(err)?;
    let bad = || CliError(format!("cannot decode {}", path.display()));
    let (width, height, rgb) = if bytes.starts_with(b"P6") {
        decode_ppm(&bytes).ok_or_else(bad)?
    } else {
        png::decode_stored(&bytes).ok_or_else(bad)?
    };
    let pixels = rgb
        .chunks_exact(3)
        .map(|p| [p[0], p[1], p[2]].map(|v| f32::from(v) / 255.0))
        .collect();
    Ok(Picture {
        width,
        height,
        pixels,
    })
}

fn decode_ppm(bytes: &[u8]) -> Option<(usize, usize, Vec<u8>)> {
    let mut at = 2;
    let mut numbers = [0usize; 3];
    for n in &mut numbers {
        while bytes.get(at)?.is_ascii_whitespace() {
            at += 1;
        }
        let start = at;
        while bytes.get(at)?.is_ascii_digit() {
            at += 1;
        }
        *n = std::str::from_utf8(&bytes[start..at]).ok()?.parse().ok()?;
    }
    let [width, height, max] = numbers;
    let data = bytes.get(at + 1..)?;
    (max == 255 && data.len() == 3 * width * height).then(|| (width, height, data.to_vec()))
}
