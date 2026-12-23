//! Optics of a droplet population with a gamma size distribution, averaged over sizes. A real cloud
//! has a spread of radii, and a single 10 µm sphere has a phase function with a fine oscillating
//! structure whose position differs between wavelengths. Averaging over the distribution removes
//! that structure.
//!
//! The distribution is `n(r) ∝ r^α e^{−r/b}` with effective radius `r_eff` and effective variance
//! `v_eff`: `α = 1/v_eff − 3`, `b = r_eff v_eff` (the Hansen & Travis 1974 form, *Space Sci. Rev.*
//! 16, 527; unverified citation, the text was not opened). For `v_eff = 0.1` this gives `α = 7`.
//!
//! Weights. The extinction is area-weighted, `Σ n π r² Q_ext`, and normalised per unit liquid water
//! content `Σ n (4/3) π r³ ρ_w`. The phase function is weighted by the number of droplets times
//! `m₁₁` (the `1/k²` factor is the same for every size), and the table is normalised.
//!
//! Terms: PH-08-014, PH-08-022, PH-09-036

use echo_core::units::Length;
use echo_optmat::fresnel::ComplexIor;
use echo_optmat::mie;

use crate::cloudscape::droplet::{DropletError, WATER_DENSITY};
use crate::volume::heterogeneous::TabulatedPhase;

/// Optics of a droplet population at one wavelength.
///
/// Terms: PH-08-014, PH-08-022
#[derive(Debug, Clone, PartialEq)]
pub struct PopulationOptics {
    /// Extinction per unit liquid water content, `Σ n C_ext / Σ n m` in m² kg⁻¹. Multiply by the
    /// LWC (kg m⁻³) to get the extinction coefficient in m⁻¹.
    pub extinction_per_lwc: f64,
    /// Single-scattering albedo `Σ n C_sca / Σ n C_ext` (1 without absorption).
    pub albedo: f64,
    /// Asymmetry factor `⟨cos θ⟩` of the averaged phase function, from the table.
    pub asymmetry: f64,
    /// Phase function averaged over the distribution, normalised by the table.
    pub phase: TabulatedPhase,
}

/// Gamma-distributed population of water spheres at vacuum wavelength `wavelength`, refractive
/// index `index`, effective radius `r_eff` and effective variance `v_eff`. The sizes are a uniform
/// grid on `(0, 4 r_eff]` with `sizes` points, and the phase table has `nodes` angles (uniform in
/// `√(θ/π)`, so the forward peak is resolved). Requires `sizes ≥ 2` and `nodes ≥ 3`.
///
/// Terms: PH-08-014, PH-08-022, PH-09-036
pub fn gamma_population(
    r_eff: Length,
    v_eff: f64,
    wavelength: Length,
    index: ComplexIor,
    sizes: usize,
    nodes: usize,
) -> Result<PopulationOptics, DropletError> {
    let re = r_eff.value();
    if !(re.is_finite() && re > 0.0) {
        return Err(DropletError::InvalidParameter {
            name: "effective radius",
            value: re,
        });
    }
    if !(v_eff.is_finite() && v_eff > 0.0 && v_eff < 1.0 / 3.0) {
        return Err(DropletError::InvalidParameter {
            name: "effective variance",
            value: v_eff,
        });
    }
    if sizes < 2 {
        return Err(DropletError::InvalidParameter {
            name: "sizes",
            value: sizes as f64,
        });
    }
    if nodes < 3 {
        return Err(DropletError::InvalidParameter {
            name: "phase nodes",
            value: nodes as f64,
        });
    }
    let pi = std::f64::consts::PI;
    let alpha = 1.0 / v_eff - 3.0;
    let b = re * v_eff;
    let dr = 4.0 * re / sizes as f64;
    let m = mie::relative_index(index, 1.0)?;
    let k_medium = 2.0 * pi / wavelength.value();

    // Angles θ_i = π t_i² with t_i uniform (clustered near θ = 0). The table wants ascending μ,
    // which is θ descending.
    let thetas: Vec<f64> = (0..nodes)
        .map(|i| {
            let t = i as f64 / (nodes - 1) as f64;
            pi * t * t
        })
        .collect();
    let mus: Vec<f64> = thetas.iter().rev().map(|th| th.cos()).collect();

    let mut p = vec![0.0; nodes];
    let (mut ext_sum, mut sca_sum, mut mass_sum) = (0.0, 0.0, 0.0);
    for s in 0..sizes {
        let r = (s as f64 + 0.5) * dr;
        let n = r.powf(alpha) * (-r / b).exp() * dr;
        let x = k_medium * r;
        let coefs = mie::coefficients(x, m)?;
        let eff = mie::efficiencies(x, m)?;
        let area = pi * r * r;
        let mass = 4.0 / 3.0 * pi * r * r * r * WATER_DENSITY;
        ext_sum += n * area * eff.q_ext;
        sca_sum += n * area * eff.q_sca;
        mass_sum += n * mass;
        for (j, &mu) in mus.iter().enumerate() {
            let (s1, s2) = mie::amplitudes(&coefs, mu);
            // m₁₁ in the convention of `mie::mueller_matrix`: ½(|S₁|² + |S₂|²).
            p[j] += n * 0.5 * (s1.norm_sqr() + s2.norm_sqr());
        }
    }
    let phase = TabulatedPhase::new(&mus, &p)?;

    // ⟨cos θ⟩ over the sphere, from the table on a fine θ grid with the sin θ weight.
    let grid = 200_000usize;
    let h = pi / grid as f64;
    let (mut asym, mut norm) = (0.0, 0.0);
    for k in 0..=grid {
        let th = k as f64 * h;
        let w = if k == 0 || k == grid { 0.5 } else { 1.0 };
        let mu = th.cos();
        let f = phase.value(mu) * th.sin();
        asym += w * f * mu;
        norm += w * f;
    }
    Ok(PopulationOptics {
        extinction_per_lwc: ext_sum / mass_sum,
        albedo: sca_sum / ext_sum,
        asymmetry: asym / norm,
        phase,
    })
}
