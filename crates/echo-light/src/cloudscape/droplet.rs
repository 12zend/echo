//! Optics of cloud droplets from Mie theory: extinction from the liquid water content, and the
//! phase function as a table for [`TabulatedPhase`].
//!
//! The droplets are monodisperse spheres of one radius (the effective radius `r_e`). Extinction
//! of a monodisperse population with liquid water content `LWC` is
//! `σ_ext = 3 LWC Q_ext / (4 ρ_w r_e)`, from `N π r² Q_ext` with `N = 3 LWC / (4 π r³ ρ_w)`.
//! The phase function is `m₁₁(μ) = (|S₁|² + |S₂|²) / 2` of the Mie amplitudes, normalised by
//! [`TabulatedPhase::new`]. Nodes are placed in the scattering angle `θ` (uniform), because the
//! forward peak of a large droplet has a width of order `1/x` in `θ`.
//!
//! Sources: Bohren & Huffman (1983) for the Mie amplitudes (through `echo-optmat`). The form
//! `σ_ext = 3 LWC Q_ext / (4 ρ_w r_e)` is the standard cloud-optics relation (Hansen & Travis,
//! *Space Sci. Rev.* 16, 527 (1974); unverified: the text was not opened). The water density
//! `ρ_w = 1000 kg m⁻³` is the usual value (unverified).
//!
//! The phase function is computed at one wavelength. The cloud uses it for every sampled
//! wavelength (see the limits in [`crate::cloudscape`]).
//!
//! Terms: PH-08-014, PH-08-022, PH-09-036

use echo_core::units::{InverseLength, Length};
use echo_optmat::fresnel::ComplexIor;
use echo_optmat::mie::{self, MieError};

use crate::volume::heterogeneous::{HeterogeneousError, TabulatedPhase};

/// Density of liquid water, kg m⁻³ (usual value; unverified citation).
pub const WATER_DENSITY: f64 = 1000.0;

/// Errors from the droplet optics.
#[derive(Debug, Clone, PartialEq)]
pub enum DropletError {
    /// The Mie series failed (size parameter or index out of range).
    Mie(MieError),
    /// The phase table could not be built.
    Phase(HeterogeneousError),
    /// A parameter was non-finite or non-positive.
    InvalidParameter { name: &'static str, value: f64 },
}

impl From<MieError> for DropletError {
    fn from(e: MieError) -> Self {
        Self::Mie(e)
    }
}

impl From<HeterogeneousError> for DropletError {
    fn from(e: HeterogeneousError) -> Self {
        Self::Phase(e)
    }
}

/// Optics of a droplet population at one wavelength.
///
/// Terms: PH-08-014, PH-08-022
#[derive(Debug, Clone, PartialEq)]
pub struct DropletOptics {
    /// Extinction efficiency `Q_ext` of one droplet.
    pub q_ext: f64,
    /// Scattering efficiency `Q_sca` of one droplet.
    pub q_sca: f64,
    /// Phase function table, normalised.
    pub phase: TabulatedPhase,
}

/// Mie optics of a monodisperse water sphere of radius `radius` at the vacuum wavelength
/// `wavelength` (in air), with the phase table on `nodes` angles (`nodes ≥ 3`).
///
/// Terms: PH-08-014, PH-08-022
pub fn droplet_optics(
    radius: Length,
    wavelength: Length,
    index: ComplexIor,
    nodes: usize,
) -> Result<DropletOptics, DropletError> {
    if nodes < 3 {
        return Err(DropletError::InvalidParameter {
            name: "phase nodes",
            value: nodes as f64,
        });
    }
    let x = mie::size_parameter(radius, wavelength, 1.0);
    let m = mie::relative_index(index, 1.0)?;
    let coefs = mie::coefficients(x, m)?;
    let eff = mie::efficiencies(x, m)?;
    // θ uniform in [0, π]; μ = cos θ increases as θ decreases, so reverse the order.
    let mut mu = Vec::with_capacity(nodes);
    let mut p = Vec::with_capacity(nodes);
    for i in (0..nodes).rev() {
        let theta = std::f64::consts::PI * i as f64 / (nodes - 1) as f64;
        let mu_i = theta.cos();
        let (s1, s2) = mie::amplitudes(&coefs, mu_i);
        let m11 = mie::mueller_matrix(s1, s2)[0][0];
        mu.push(mu_i);
        p.push(m11);
    }
    let phase = TabulatedPhase::new(&mu, &p)?;
    Ok(DropletOptics {
        q_ext: eff.q_ext,
        q_sca: eff.q_sca,
        phase,
    })
}

/// Extinction coefficient of a monodisperse droplet population,
/// `σ_ext = 3 LWC Q_ext / (4 ρ_w r_e)`.
///
/// `lwc` is the liquid water content in kg m⁻³ (1 g m⁻³ = 10⁻³ kg m⁻³), `radius` is the effective
/// radius, and `q_ext` the extinction efficiency from [`droplet_optics`].
///
/// Terms: PH-09-036
pub fn extinction_from_water(
    lwc: f64,
    radius: Length,
    q_ext: f64,
) -> Result<InverseLength, DropletError> {
    let r = radius.value();
    if !(lwc.is_finite() && lwc >= 0.0) {
        return Err(DropletError::InvalidParameter {
            name: "liquid water content",
            value: lwc,
        });
    }
    if !(r.is_finite() && r > 0.0) {
        return Err(DropletError::InvalidParameter {
            name: "effective radius",
            value: r,
        });
    }
    Ok(InverseLength::new(
        3.0 * lwc * q_ext / (4.0 * WATER_DENSITY * r),
    ))
}
