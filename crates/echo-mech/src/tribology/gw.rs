//! Greenwood–Williamson statistical model of the real contact area (elastic asperities).
//!
//! Each asperity is a sphere of radius `R_s` at height `z` above the mean plane, with
//! heights distributed by the normalised density `φ(z)` (`∫ φ dz = 1`, `z` in m). Asperities
//! touch when `z > d`, where `d` is the separation of the mean planes. The elastic
//! Hertz contact of one asperity with the flat (PH-25-002, `F = (4/3) E* R^(1/2) δ^(3/2)`,
//! `δ = z − d`) is summed over the asperities (PH-25-001, T2):
//!
//! - `A_r = π η R_s A_n ∫_d^∞ (z − d) φ(z) dz`
//! - `F   = (4/3) E* R_s^(1/2) η A_n ∫_d^∞ (z − d)^(3/2) φ(z) dz`
//!
//! Here `η` is the asperity density per unit nominal area (m⁻²). Greenwood & Williamson,
//! Proc. R. Soc. A 295 (1966) 300–319. The equations above are the ones written on
//! card PH-25-001; the exact prefactors are the card's values and are not re-verified
//! against the original paper in this implementation (status: unverified against the
//! original text, consistent with the card).
//!
//! Property of the model (measured, not an approximation the code makes): only for the
//! exponential height density is `A_r/F` independent of the separation, so the real area
//! is exactly proportional to the load. For a Gaussian density the ratio changes by about
//! 13 % between separations 2σ and 3σ, so "A_r proportional to F" holds only approximately.
//!
//! The integrals are evaluated by composite Simpson quadrature over `[d, z_max]`. Exact
//! results for the exponential height distribution `φ(z) = λ e^(−λz)` are used as the
//! test reference (see `tests/tribology_gw.rs`).
//!
//! Terms: PH-25-001, PH-25-002

use echo_core::units::{Area, Dim, Force, Length, Pressure, Quantity};
use typenum::consts::{N2, Z0};

/// Number of asperities per unit nominal area, `η` (m⁻²).
pub type AsperityDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Statistical surface parameters for the GW model. Terms: PH-25-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GwSurface {
    /// Asperity density `η` per unit nominal area.
    pub asperity_density: AsperityDensity,
    /// Asperity (summit) radius `R_s`.
    pub asperity_radius: Length,
    /// Reduced modulus `E*` of the contacting pair (PH-25-002).
    pub reduced_modulus: Pressure,
    /// Nominal (apparent) contact area `A_n`.
    pub nominal_area: Area,
}

/// Result of the GW sum at one separation. Terms: PH-25-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GwContact {
    /// Real (true) contact area `A_r`.
    pub real_area: Area,
    /// Normal load `F` carried by the asperities.
    pub load: Force,
}

/// Composite Simpson rule on `[a, b]` with `n` panels (`n` is rounded up to even).
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let n = if n % 2 == 0 { n } else { n + 1 };
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let x = a + i as f64 * h;
        sum += if i % 2 == 1 { 4.0 * f(x) } else { 2.0 * f(x) };
    }
    sum * h / 3.0
}

/// Evaluate the GW real area and load at mean-plane separation `separation`, for the
/// normalised height density `pdf` (1/m), integrated up to the height `z_max`
/// (`z_max > separation`). `panels` is the Simpson panel count.
///
/// Terms: PH-25-001, PH-25-002
pub fn gw_contact(
    surface: GwSurface,
    pdf: impl Fn(f64) -> f64,
    separation: Length,
    z_max: Length,
    panels: usize,
) -> GwContact {
    let d = separation.value();
    let zm = z_max.value();
    let eta = surface.asperity_density.value();
    let r = surface.asperity_radius.value();
    let es = surface.reduced_modulus.value();
    let a_n = surface.nominal_area.value();

    let first_moment = simpson(|z| (z - d) * pdf(z), d, zm, panels);
    let three_halves = simpson(|z| (z - d).powf(1.5) * pdf(z), d, zm, panels);

    let real_area = std::f64::consts::PI * eta * r * a_n * first_moment;
    let load = 4.0 / 3.0 * es * r.sqrt() * eta * a_n * three_halves;
    GwContact {
        real_area: Area::new(real_area),
        load: Force::new(load),
    }
}
