//! Air columns: open and closed pipes (standing waves), end corrections, and the Helmholtz
//! resonator.
//!
//! Terms: PH-17-011 (standing waves in pipes), PH-17-012 (resonance), PH-17-033 (Helmholtz).

use std::f64::consts::PI;

use echo_core::units::{Area, Frequency, Length, Velocity, Volume};

use super::InstrumentError;
use super::linalg::tridiagonal_eigenvalue;

/// Low-frequency end correction for a pipe end in a flange (infinite baffle), δ = 8a / (3π) per end.
///
/// This is the Rayleigh (1896) estimate of the flanged end. The number 8/(3π) ≈ 0.8488 is taken
/// from the card, and the source text is not checked yet (unverified). Terms: PH-17-033
pub const FLANGED_END_CORRECTION_PER_RADIUS: f64 = 8.0 / (3.0 * PI);

/// Low-frequency end correction for a pipe end with no flange, δ ≈ 0.6133 a per end.
///
/// Levine and Schwinger (1948), Phys. Rev. 73, 383. The value is taken from the card and
/// is not checked against the text yet (unverified). Terms: PH-17-033
pub const UNFLANGED_END_CORRECTION_PER_RADIUS: f64 = 0.6133;

/// Whether a pipe end sits in an infinite flange or is free.
///
/// Terms: PH-17-033
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndKind {
    /// The end opens into a wall (flanged).
    Flanged,
    /// The end opens into free air with no flange.
    Unflanged,
}

/// End correction δ for one pipe end of radius `radius`.
///
/// Terms: PH-17-033
pub fn end_correction(kind: EndKind, radius: Length) -> Length {
    let k = match kind {
        EndKind::Flanged => FLANGED_END_CORRECTION_PER_RADIUS,
        EndKind::Unflanged => UNFLANGED_END_CORRECTION_PER_RADIUS,
    };
    Length::new(k * radius.value())
}

/// Frequency of mode `n` of a pipe open at both ends, f_n = n c / (2 L_eff).
///
/// The pressure is zero at both ends (approximately, with the end corrections in `length_eff`).
/// Terms: PH-17-011
///
/// # Errors
/// [`InstrumentError::ModeZero`] when `n == 0`.
pub fn open_open_frequency(
    speed: Velocity,
    length_eff: Length,
    n: u32,
) -> Result<Frequency, InstrumentError> {
    if n == 0 {
        return Err(InstrumentError::ModeZero);
    }
    Ok(Frequency::new(
        f64::from(n) * speed.value() / (2.0 * length_eff.value()),
    ))
}

/// Frequency of mode `n` of a pipe closed at one end and open at the other, f_n = (2n − 1) c / (4 L_eff).
///
/// Only the odd multiples of the fundamental exist.
/// Terms: PH-17-011
///
/// # Errors
/// [`InstrumentError::ModeZero`] when `n == 0`.
pub fn closed_open_frequency(
    speed: Velocity,
    length_eff: Length,
    n: u32,
) -> Result<Frequency, InstrumentError> {
    if n == 0 {
        return Err(InstrumentError::ModeZero);
    }
    let odd = f64::from(2 * n - 1);
    Ok(Frequency::new(
        odd * speed.value() / (4.0 * length_eff.value()),
    ))
}

/// Which ends of a 1-D pipe are closed (rigid, zero velocity) or open (zero pressure).
///
/// Terms: PH-17-011
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipeEnds {
    /// Both ends closed: ∂p/∂x = 0 at both ends.
    ClosedClosed,
    /// One end closed at x = 0, the other open (p = 0) at x = L.
    ClosedOpen,
}

/// Eigenfrequencies of a 1-D pipe from a cell-centred finite-volume discretization of
/// the wave equation, returned in ascending order.
///
/// The eigenproblem is −p'' = (ω / c)² p. A closed end has zero flux. An open end is p = 0 at the
/// face. The result converges to the closed-form values of [`open_open_frequency`]-type expressions,
/// with the closed-closed zero mode (ω = 0) left out.
///
/// Terms: PH-17-011
///
/// # Errors
/// [`InstrumentError::OutOfRange`] when `cells < 2` or `count` is larger than `cells`.
pub fn fd_pipe_frequencies(
    length: Length,
    speed: Velocity,
    cells: usize,
    ends: PipeEnds,
    count: usize,
) -> Result<Vec<Frequency>, InstrumentError> {
    if cells < 2 {
        return Err(InstrumentError::OutOfRange("cells must be >= 2"));
    }
    if count > cells {
        return Err(InstrumentError::OutOfRange("count must be <= cells"));
    }
    let h = length.value() / cells as f64;
    let inv_h2 = 1.0 / (h * h);
    let mut diag = vec![2.0 * inv_h2; cells];
    let off = vec![-inv_h2; cells - 1];
    // The face at x = 0 is a zero-flux face (closed end): the first cell has one neighbour.
    diag[0] = inv_h2;
    if ends == PipeEnds::ClosedOpen {
        // Last cell: the open end is a Dirichlet face at distance h/2, which doubles its coefficient.
        diag[cells - 1] = 3.0 * inv_h2;
    } else {
        diag[cells - 1] = inv_h2;
    }
    // Skip the zero mode of closed-closed when counting (it is the first eigenvalue, λ = 0).
    let skip = usize::from(ends == PipeEnds::ClosedClosed);
    let c = speed.value();
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let lambda = tridiagonal_eigenvalue(&diag, &off, k + skip);
        out.push(Frequency::new(c * lambda.max(0.0).sqrt() / (2.0 * PI)));
    }
    Ok(out)
}

/// Effective neck length L + δ_inner + δ_outer of a Helmholtz neck of radius `radius`.
///
/// Terms: PH-17-033
pub fn helmholtz_effective_neck_length(
    neck_length: Length,
    radius: Length,
    inner: EndKind,
    outer: EndKind,
) -> Length {
    let d_in = end_correction(inner, radius).value();
    let d_out = end_correction(outer, radius).value();
    Length::new(neck_length.value() + d_in + d_out)
}

/// Helmholtz resonator frequency f = (c / 2π) sqrt(S / (V L_eff)).
///
/// Derivation: the neck air of mass ρ S L_eff on a spring of stiffness ρ c² S² / V gives
/// ω² = c² S / (V L_eff). The density cancels.
///
/// Terms: PH-17-033
pub fn helmholtz_frequency(
    speed: Velocity,
    cavity_volume: Volume,
    neck_area: Area,
    neck_effective_length: Length,
) -> Frequency {
    let s = neck_area.value();
    let v = cavity_volume.value();
    let l = neck_effective_length.value();
    Frequency::new(speed.value() / (2.0 * PI) * (s / (v * l)).sqrt())
}
