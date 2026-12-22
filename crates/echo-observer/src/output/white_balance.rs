//! White balance of the preview develop stage: linearised Bradford chromatic adaptation
//! of CIE XYZ pixels to the D65 white.
//!
//! This is a **non-physical develop step** (ADR-0003 §4). It is applied to preview
//! output only. Production output (spectral EXR, RAW, ACES) keeps the physical values,
//! and the applied step is recorded in [`WhiteBalanceRecord`].
//!
//! Sources:
//! - ICC.1:2022 (Image technology colour management — Architecture, profile format, and data
//!   structure), Annex E.3.
//!   Equation (E.1) gives the linearised Bradford cone-response matrix. The adaptation
//!   matrix is built with the von Kries-type scaling of Equation (E.2):
//!   `M_A = M^-1 · diag(ρd/ρs, γd/γs, βd/βs) · M`, where `(ρ, γ, β) = M · XYZ` of the white.
//!   Matrix values: <https://www.color.org/specification/ICC.1-2022-05.pdf>, p.99.
//! - D65 white `(0.95047, 1, 1.08883)`: CIE 1931 2° D65 tristimulus, as used by
//!   IEC 61966-2-1:1999 (see [`crate::output::color`]).
//!
//! Terms: PH-28-009

use echo_core::spectral::{Spectrum, spectrum_to_xyz};
use echo_core::units::Length;
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use echo_optmat::emission::sun::SunModel;

use super::OutputError;

/// Linearised Bradford cone-response matrix, ICC.1:2022 Annex E.3 Equation (E.1), p.99.
///
/// Terms: PH-28-009
pub const BRADFORD_M: [[f64; 3]; 3] = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// D65 white point, `Y = 1`, CIE 1931 2° tristimulus (the destination of this stage).
///
/// Terms: PH-28-009
pub const D65_WHITE_XYZ: [f64; 3] = [0.95047, 1.0, 1.08883];

/// Source of the white that is adapted to D65.
///
/// Terms: PH-28-009
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SourceWhite {
    /// XYZ of the illuminant (for example the Sun T0 spectrum). Normalised to `Y = 1`
    /// internally.
    Illuminant([f64; 3]),
    /// Grey-world assumption: the mean XYZ of the image is taken as the source white.
    GreyWorld,
}

/// What the develop stage did, for the preview metadata.
///
/// Terms: PH-28-009
#[derive(Debug, Clone, PartialEq)]
pub struct WhiteBalanceRecord {
    /// `"illuminant"` or `"grey-world"`.
    pub method: &'static str,
    /// Source white actually used, normalised to `Y = 1`.
    pub source_white_xyz: [f64; 3],
    /// Destination white, always D65.
    pub destination: &'static str,
    /// Matrix source, for the record.
    pub matrix_source: &'static str,
}

impl WhiteBalanceRecord {
    /// Renders the record as `key = value` lines for a preview metadata sidecar.
    pub fn to_metadata_string(&self) -> String {
        format!(
            "develop.white_balance.method = {}\n\
             develop.white_balance.source_white_xyz = [{:.10}, {:.10}, {:.10}]\n\
             develop.white_balance.destination = {}\n\
             develop.white_balance.matrix_source = {}\n",
            self.method,
            self.source_white_xyz[0],
            self.source_white_xyz[1],
            self.source_white_xyz[2],
            self.destination,
            self.matrix_source,
        )
    }
}

/// Bradford adaptation matrix that maps `source_white` exactly onto `dest_white`.
///
/// Uses ICC.1:2022 Annex E.3 Equation (E.2): `M_A = M^-1 · diag(ρd/ρs, γd/γs, βd/βs) · M`.
///
/// Terms: PH-28-009
pub fn adaptation_matrix(source_white: [f64; 3], dest_white: [f64; 3]) -> [[f64; 3]; 3] {
    let rs = mat_vec(&BRADFORD_M, source_white);
    let rd = mat_vec(&BRADFORD_M, dest_white);
    let scale = [
        [rd[0] / rs[0], 0.0, 0.0],
        [0.0, rd[1] / rs[1], 0.0],
        [0.0, 0.0, rd[2] / rs[2]],
    ];
    mat_mul(&invert3(&BRADFORD_M), &mat_mul(&scale, &BRADFORD_M))
}

/// Applies a 3×3 matrix to one XYZ value.
///
/// Terms: PH-28-009
pub fn apply(matrix: &[[f64; 3]; 3], xyz: [f64; 3]) -> [f64; 3] {
    mat_vec(matrix, xyz)
}

/// XYZ of the disk-averaged Sun (T0) spectrum at `T_eff`, normalised to `Y = 1`.
///
/// The spectrum is Planck's law at `T_eff` on the 1 nm grid over 360–830 nm, which is the
/// disk-averaged radiance of [`SunModel`] (see `echo_optmat::emission::sun`).
///
/// Terms: PH-28-009, PH-08-059
pub fn sun_white_xyz(sun: &SunModel, constants: &PlanckConstants) -> Result<[f64; 3], OutputError> {
    let points: Vec<(Length, f64)> = (360..=830)
        .map(|nm| {
            let lambda = Length::new(f64::from(nm) * 1e-9);
            (
                lambda,
                spectral_radiance(constants, lambda, sun.t_eff).value(),
            )
        })
        .collect();
    let spectrum = Spectrum::new(&points).map_err(|e| OutputError::Format(e.to_string()))?;
    normalise_y(spectrum_to_xyz(&spectrum))
}

/// Adapts CIE XYZ pixels (row-major, as in [`crate::output::LinearSrgbImage::from_xyz`])
/// to the D65 white and returns the record of the step.
///
/// Returns [`OutputError::Format`] if the source white has zero luminance.
///
/// Terms: PH-28-009
pub fn white_balance(
    xyz: &[[f64; 3]],
    source: SourceWhite,
) -> Result<(Vec<[f64; 3]>, WhiteBalanceRecord), OutputError> {
    let (method, source_white) = match source {
        SourceWhite::Illuminant(white) => ("illuminant", normalise_y(white)?),
        SourceWhite::GreyWorld => {
            if xyz.is_empty() {
                return Err(OutputError::Empty);
            }
            let n = xyz.len() as f64;
            let mean = xyz.iter().fold([0.0; 3], |acc, p| {
                [acc[0] + p[0], acc[1] + p[1], acc[2] + p[2]]
            });
            (
                "grey-world",
                normalise_y([mean[0] / n, mean[1] / n, mean[2] / n])?,
            )
        }
    };
    let matrix = adaptation_matrix(source_white, D65_WHITE_XYZ);
    let adapted = xyz.iter().map(|&p| apply(&matrix, p)).collect();
    let record = WhiteBalanceRecord {
        method,
        source_white_xyz: source_white,
        destination: "D65",
        matrix_source: "ICC.1:2022 Annex E.3 Eq. (E.1), (E.2)",
    };
    Ok((adapted, record))
}

/// Scales XYZ so that `Y = 1`. Fails when `Y` is not positive.
fn normalise_y(xyz: [f64; 3]) -> Result<[f64; 3], OutputError> {
    if !(xyz[1].is_finite() && xyz[1] > 0.0) {
        return Err(OutputError::Format(
            "white has non-positive luminance".to_owned(),
        ));
    }
    Ok([xyz[0] / xyz[1], 1.0, xyz[2] / xyz[1]])
}

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

fn mat_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// Inverse of a 3×3 matrix by the adjugate. The Bradford matrix is invertible (det ≠ 0).
fn invert3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            // Cofactor of (j, i) divided by det.
            let r0 = (j + 1) % 3;
            let r1 = (j + 2) % 3;
            let c0 = (i + 1) % 3;
            let c1 = (i + 2) % 3;
            (m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]) / det
        })
    })
}
