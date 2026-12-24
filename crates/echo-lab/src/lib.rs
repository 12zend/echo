//! `echo-lab` — phenomenon labs (ADR-0008).
//!
//! A [`Lab`] is the smallest runnable test scene of one or more glossary terms. It reads its
//! inputs from the counterfactual parameter registry, runs a model of a domain crate and returns
//! a [`LabOutput`]: what an observer sees or hears (images, audio), or a diagnostic picture of
//! something no camera can see, plus [`Check`]s against values that do not come from the model.
//!
//! [`verify::verify_labs`] enforces the rules that `docs/00_vision.md` §4 sets for a reproduced
//! term: a check for every term, an observable, live parameters whose defaults are reality, and
//! determinism.
//!
//! Terms: PH-30-016, PH-30-037, PH-31-017

pub mod color;
pub mod png;
pub mod quick;
pub mod verify;

use echo_params::{ParamError, ParamSet};

/// Error of a lab run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabError(pub String);

impl core::fmt::Display for LabError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LabError {}

impl From<ParamError> for LabError {
    fn from(e: ParamError) -> Self {
        LabError(e.to_string())
    }
}

/// Wraps any displayable error of a domain crate: `model.step().map_err(lab_err)?`.
pub fn lab_err(e: impl core::fmt::Display) -> LabError {
    LabError(e.to_string())
}

/// Where the expected value of a [`Check`] comes from (`docs/06` §1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Evidence {
    /// L1: closed-form or exact solution, derived independently of the model code.
    Analytic,
    /// L2: conservation law, symmetry or bound.
    Invariant,
    /// L3: observed order of convergence, or a refined or different numerical method.
    Convergence,
    /// L5: published measurement; the source is named in the check.
    Measured,
}

impl Evidence {
    /// Short name used in reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Evidence::Analytic => "analytic",
            Evidence::Invariant => "invariant",
            Evidence::Convergence => "convergence",
            Evidence::Measured => "measured",
        }
    }
}

/// A comparison of a model result with a value that does not come from the model.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    /// What is compared, with its unit.
    pub name: String,
    /// Terms this check is evidence for.
    pub terms: Vec<&'static str>,
    /// Kind of evidence.
    pub evidence: Evidence,
    /// How the expected value is obtained (formula or citation).
    pub basis: &'static str,
    /// Value computed by the model.
    pub value: f64,
    /// Independent expected value.
    pub expected: f64,
    /// Largest accepted `|value - expected|`, in the unit of the values.
    pub tolerance: f64,
}

impl Check {
    /// A check with an absolute tolerance.
    pub fn absolute(
        name: impl Into<String>,
        terms: &[&'static str],
        (evidence, basis): (Evidence, &'static str),
        value: f64,
        expected: f64,
        tolerance: f64,
    ) -> Self {
        Self {
            name: name.into(),
            terms: terms.to_vec(),
            evidence,
            basis,
            value,
            expected,
            tolerance,
        }
    }

    /// A check with a tolerance relative to `|expected|`.
    pub fn relative(
        name: impl Into<String>,
        terms: &[&'static str],
        evidence: (Evidence, &'static str),
        value: f64,
        expected: f64,
        tolerance: f64,
    ) -> Self {
        let abs = tolerance * expected.abs();
        Self::absolute(name, terms, evidence, value, expected, abs)
    }

    /// True when the value is finite and within the tolerance.
    pub fn passed(&self) -> bool {
        self.value.is_finite()
            && self.expected.is_finite()
            && (self.value - self.expected).abs() <= self.tolerance
    }
}

/// Whether an image shows light that reaches an observer or a mapped quantity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageKind {
    /// Colour computed from spectra through the CIE 1931 observer (linear sRGB, one exposure).
    Camera,
    /// False colour or line drawing of a quantity; the caption states quantity, unit and range.
    Diagnostic,
}

/// An image of a lab, linear RGB in row order from the top left, 1.0 = display white.
#[derive(Debug, Clone, PartialEq)]
pub struct LabImage {
    /// File stem.
    pub name: String,
    /// What the image shows (quantity, unit, range, or exposure).
    pub caption: String,
    /// Camera picture or diagnostic.
    pub kind: ImageKind,
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// `width * height` linear sRGB pixels.
    pub pixels: Vec<[f32; 3]>,
}

impl LabImage {
    /// A camera picture from CIE XYZ per pixel; `white_y` is the luminance mapped to white.
    pub fn from_xyz(
        name: impl Into<String>,
        caption: impl Into<String>,
        width: usize,
        height: usize,
        xyz: &[[f64; 3]],
        white_y: f64,
    ) -> Result<Self, LabError> {
        check_size(width, height, xyz.len())?;
        if !(white_y.is_finite() && white_y > 0.0) {
            return Err(LabError(format!("white_y must be positive, got {white_y}")));
        }
        let pixels = xyz
            .iter()
            .map(|c| color::xyz_to_linear_srgb(c.map(|v| v / white_y)).map(|v| v as f32))
            .collect();
        Ok(Self {
            name: name.into(),
            caption: caption.into(),
            kind: ImageKind::Camera,
            width,
            height,
            pixels,
        })
    }

    /// A white-balanced camera picture of lit objects. `white` is the XYZ of a perfect white
    /// under the light of the scene; it becomes display white. Use [`LabImage::from_xyz`] for
    /// light sources, whose own colour is the subject.
    pub fn from_xyz_balanced(
        name: impl Into<String>,
        caption: impl Into<String>,
        width: usize,
        height: usize,
        xyz: &[[f64; 3]],
        white: [f64; 3],
    ) -> Result<Self, LabError> {
        let balanced: Vec<[f64; 3]> = xyz
            .iter()
            .map(|c| color::white_balance(*c, white))
            .collect();
        Self::from_xyz(name, caption, width, height, &balanced, 1.0)
    }

    /// Like [`LabImage::from_xyz_balanced`] for models that work with a relative illuminant: `lamp`
    /// is the XYZ of the illuminant on any scale, and the luminance `white_y` becomes display
    /// white. A perfect white under that light is shown without a colour cast.
    pub fn from_xyz_lit(
        name: impl Into<String>,
        caption: impl Into<String>,
        width: usize,
        height: usize,
        xyz: &[[f64; 3]],
        white_y: f64,
        lamp: [f64; 3],
    ) -> Result<Self, LabError> {
        let white = lamp.map(|v| v * white_y / lamp[1]);
        Self::from_xyz_balanced(name, caption, width, height, xyz, white)
    }

    /// A false-colour diagnostic of a scalar field; values are mapped linearly from `lo..=hi`.
    pub fn false_color(
        name: impl Into<String>,
        caption: impl Into<String>,
        width: usize,
        height: usize,
        field: &[f64],
        (lo, hi): (f64, f64),
    ) -> Result<Self, LabError> {
        check_size(width, height, field.len())?;
        if !(lo.is_finite() && hi.is_finite() && hi > lo) {
            return Err(LabError(format!("bad colour range {lo}..{hi}")));
        }
        let pixels = field
            .iter()
            .map(|v| color::false_color((v - lo) / (hi - lo)))
            .collect();
        Ok(Self {
            name: name.into(),
            caption: caption.into(),
            kind: ImageKind::Diagnostic,
            width,
            height,
            pixels,
        })
    }
}

fn check_size(width: usize, height: usize, len: usize) -> Result<(), LabError> {
    if width == 0 || height == 0 || width * height != len {
        return Err(LabError(format!(
            "{width}x{height} image with {len} pixels"
        )));
    }
    Ok(())
}

/// A curve `y(x)`; axis labels carry the units.
#[derive(Debug, Clone, PartialEq)]
pub struct Series {
    /// File stem.
    pub name: String,
    /// Label and unit of x.
    pub x_label: String,
    /// Label and unit of y.
    pub y_label: String,
    /// Samples in drawing order.
    pub points: Vec<(f64, f64)>,
}

impl Series {
    /// Builds a curve.
    pub fn new(
        name: impl Into<String>,
        x_label: impl Into<String>,
        y_label: impl Into<String>,
        points: Vec<(f64, f64)>,
    ) -> Self {
        Self {
            name: name.into(),
            x_label: x_label.into(),
            y_label: y_label.into(),
            points,
        }
    }
}

/// Mono sound pressure at a microphone.
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    /// File stem.
    pub name: String,
    /// Samples per second.
    pub sample_rate: u32,
    /// Sound pressure in pascal.
    pub pressure_pa: Vec<f32>,
    /// Pressure mapped to digital full scale, Pa.
    pub full_scale_pa: f32,
}

/// Everything a lab run produces.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LabOutput {
    /// Pictures.
    pub images: Vec<LabImage>,
    /// Curves.
    pub series: Vec<Series>,
    /// Sounds.
    pub audio: Vec<Audio>,
    /// Comparisons with independent values.
    pub checks: Vec<Check>,
    /// Model limits reached in this run (extrapolation, unverified inputs).
    pub warnings: Vec<String>,
}

/// A runnable phenomenon lab.
#[derive(Debug, Clone, Copy)]
pub struct Lab {
    /// Unique id, `<domain>.<name>` in snake case.
    pub id: &'static str,
    /// Title (Japanese).
    pub title: &'static str,
    /// Terms the lab reproduces; each needs at least one check.
    pub terms: &'static [&'static str],
    /// Counterfactual parameters read by the lab. Each must change the output.
    pub params: &'static [&'static str],
    /// Runs the lab. Must be deterministic and take a few seconds at most.
    pub run: fn(&ParamSet) -> Result<LabOutput, LabError>,
}
