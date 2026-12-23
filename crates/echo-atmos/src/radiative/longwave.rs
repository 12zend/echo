//! Longwave radiative transfer without scattering: absorption and emission only.
//!
//! The atmosphere is a stack of homogeneous layers, each isothermal with a
//! blackbody emission `sigma T_i^4` (times the band weight for spectral
//! calculations). The net flux at every interface is integrated over the
//! hemisphere analytically with the exponential integrals `E_3`:
//!
//! ```text
//! F^+(tau_k) = U_s 2 E_3(tau_N - tau_k)
//!            + sum_{j>=k} 2 E_j [E_3(tau_j - tau_k) - E_3(tau_{j+1} - tau_k)]
//! F^-(tau_k) = sum_{j<k} 2 E_j [E_3(tau_k - tau_{j+1}) - E_3(tau_k - tau_j)]
//! ```
//!
//! where `tau_0 = 0` is the top, `tau_{j+1} - tau_j` is the absorption optical
//! depth of layer `j`, `E_j` its emitted blackbody flux and `U_s` the upward
//! flux emitted (and reflected) by the surface. These expressions are the
//! formal solution of the plane-parallel transfer equation integrated over
//! angle; they do not use the Eddington or two-stream approximation. A layer
//! with finite optical depth but a single temperature represents the
//! piecewise-constant limit of the continuous problem; refining the layers
//! converges to the continuous profile (see the tests).
//!
//! Terms: PH-09-034, PH-09-035

use super::expint::expint_en;
use super::{
    Flux, OpticalDepth, RadiativeError, StefanBoltzmann, Temperature, ensure_nonnegative,
    ensure_positive, ensure_unit_interval,
};
use echo_core::units::Dimensionless;

/// Longwave fluxes at every interface of the layered atmosphere.
///
/// Arrays have `N + 1` entries for `N` layers, ordered from the top of the
/// atmosphere (index 0) to the surface (index `N`).
///
/// Terms: PH-09-034, PH-09-035
#[derive(Debug, Clone, PartialEq)]
pub struct LongwaveFluxes {
    /// Upward flux `F^+` in `W m^-2`.
    pub upward: Vec<Flux>,
    /// Downward flux `F^-` in `W m^-2`.
    pub downward: Vec<Flux>,
}

impl LongwaveFluxes {
    /// Number of atmospheric layers (`interfaces - 1`).
    ///
    /// Terms: PH-09-035
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.upward.len().saturating_sub(1)
    }

    /// Net upward longwave flux `F^+ - F^-` at every interface.
    ///
    /// Terms: PH-09-035
    #[must_use]
    pub fn net_upward(&self) -> Vec<Flux> {
        self.upward
            .iter()
            .zip(&self.downward)
            .map(|(&u, &d)| u - d)
            .collect()
    }

    /// Outgoing longwave radiation at the top of the atmosphere (`F^+` at index 0).
    ///
    /// Terms: PH-09-035
    #[must_use]
    pub fn olr(&self) -> Flux {
        self.upward[0]
    }

    /// Net longwave heating `W m^-2` absorbed by each layer (positive is heating).
    ///
    /// For layer `i` between interfaces `i` (top) and `i + 1` (bottom) this is
    /// `F_up(i + 1) - F_up(i)`, the convergence of net upward flux.
    ///
    /// Terms: PH-09-035
    #[must_use]
    pub fn layer_heating(&self) -> Vec<Flux> {
        let net = self.net_upward();
        net.windows(2).map(|w| w[1] - w[0]).collect()
    }

    /// Net longwave heating `W m^-2` absorbed by the surface (downward minus upward).
    ///
    /// Positive warms the surface; negative is radiative cooling. With a black
    /// surface this equals `D_s - sigma T_s^4`.
    ///
    /// Terms: PH-06-056
    #[must_use]
    pub fn surface_heating(&self) -> Flux {
        let n = self.upward.len() - 1;
        self.downward[n] - self.upward[n]
    }

    /// Net longwave loss `W m^-2` from the surface (upward minus downward).
    ///
    /// Equal to `-surface_heating`; positive at night.
    ///
    /// Terms: PH-06-056
    #[must_use]
    pub fn surface_net_loss(&self) -> Flux {
        -self.surface_heating()
    }

    /// Total net downward longwave flux at the top of the atmosphere, i.e. `-OLR`.
    ///
    /// Terms: PH-09-035
    #[must_use]
    pub fn toa_net_downward(&self) -> Flux {
        -self.olr()
    }
}

/// Exact angle-integrated longwave fluxes for a single grey band.
///
/// `layer_taus[i]` is the absorption optical depth of layer `i` (ordered from
/// top to bottom), `layer_temperatures[i]` its isothermal temperature, and
/// `surface_temperature` the blackbody-emitting surface temperature. The
/// surface has longwave emissivity `surface_emissivity` (reflectivity
/// `1 - eps`). `sigma` is the Stefan-Boltzmann constant.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] if lengths differ, any optical
/// depth is negative, any temperature is negative or non-finite, emissivity is
/// outside `[0, 1]`, or `sigma` is not positive.
///
/// Terms: PH-09-034
pub fn longwave_exact(
    layer_taus: &[OpticalDepth],
    layer_temperatures: &[Temperature],
    surface_temperature: Temperature,
    surface_emissivity: Dimensionless,
    sigma: StefanBoltzmann,
) -> Result<LongwaveFluxes, RadiativeError> {
    if layer_taus.len() != layer_temperatures.len() {
        return Err(RadiativeError::InvalidInput(format!(
            "layer_taus length {} differs from layer_temperatures length {}",
            layer_taus.len(),
            layer_temperatures.len()
        )));
    }
    let taus: Vec<f64> = layer_taus
        .iter()
        .map(|t| {
            let v = t.value();
            ensure_nonnegative("optical_depth", v)?;
            Ok(v)
        })
        .collect::<Result<_, RadiativeError>>()?;
    let mut emissions = Vec::with_capacity(layer_temperatures.len());
    let sigma_v = sigma.value();
    ensure_positive("sigma", sigma_v)?;
    for &t in layer_temperatures {
        let tv = t.value();
        ensure_nonnegative("temperature", tv)?;
        emissions.push(sigma_v * tv.powi(4));
    }
    let ts = surface_temperature.value();
    ensure_nonnegative("surface_temperature", ts)?;
    let eps = surface_emissivity.value();
    ensure_unit_interval("surface_emissivity", eps)?;

    let band = ExactBand::new(&taus)?;
    let (u, d) = band.fluxes(&emissions, sigma_v * ts.powi(4), eps);
    Ok(LongwaveFluxes {
        upward: u.into_iter().map(Flux::new).collect(),
        downward: d.into_iter().map(Flux::new).collect(),
    })
}

/// Precomputed `E_3` table for one band of a layered atmosphere.
#[derive(Debug, Clone)]
pub(crate) struct ExactBand {
    tau: Vec<f64>,
    e3: Vec<Vec<f64>>,
}

impl ExactBand {
    /// Builds the cumulative optical depth grid and the `E_3` table.
    pub(crate) fn new(taus: &[f64]) -> Result<Self, RadiativeError> {
        let mut tau = Vec::with_capacity(taus.len() + 1);
        tau.push(0.0);
        let mut total = 0.0;
        for &t in taus {
            ensure_nonnegative("optical_depth", t)?;
            total += t;
            tau.push(total);
        }
        let n = tau.len();
        let mut e3 = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..=i {
                e3[i][j] = expint_en(3, tau[i] - tau[j]);
            }
        }
        Ok(Self { tau, e3 })
    }

    /// Number of layers.
    pub(crate) fn layers(&self) -> usize {
        self.tau.len() - 1
    }

    /// Fluxes `(upward, downward)` at all interfaces for given emissions.
    ///
    /// `layer_emissions[j]` is the blackbody flux emitted by layer `j` in this
    /// band (already multiplied by the band weight), `surface_emission` is the
    /// blackbody flux of the surface in this band, and `surface_emissivity` is
    /// the surface emissivity.
    pub(crate) fn fluxes(
        &self,
        layer_emissions: &[f64],
        surface_emission: f64,
        surface_emissivity: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let n = self.layers();
        debug_assert_eq!(layer_emissions.len(), n);
        let e3 = &self.e3;

        let mut downward = vec![0.0; n + 1];
        for k in 1..=n {
            let mut sum = 0.0;
            for j in 0..k {
                let diff = e3[k][j + 1] - e3[k][j];
                sum += 2.0 * layer_emissions[j] * diff;
            }
            downward[k] = sum;
        }

        let surface_upward =
            surface_emissivity * surface_emission + (1.0 - surface_emissivity) * downward[n];

        let mut upward = vec![0.0; n + 1];
        for k in 0..=n {
            let mut sum = surface_upward * 2.0 * e3[n][k];
            for j in k..n {
                let diff = e3[j][k] - e3[j + 1][k];
                sum += 2.0 * layer_emissions[j] * diff;
            }
            upward[k] = sum;
        }
        (upward, downward)
    }

    /// Linear heating matrix mapping source blackbody fluxes to node heating.
    ///
    /// Rows are nodes `0..N` (the N layers and then the surface), columns are
    /// sources `0..N` (layer blackbody emissions `sigma T_i^4` and then the
    /// surface emission `sigma T_s^4`). Each entry has units `W m^-2` heating
    /// per `W m^-2` source flux. Because the transfer is linear in the
    /// emissions, multiplying this matrix by the emission vector gives the net
    /// longwave heating (positive absorbed) of every layer and the surface.
    pub(crate) fn heating_matrix(&self, surface_emissivity: f64) -> Vec<Vec<f64>> {
        let n = self.layers();
        let nodes = n + 1;
        let mut matrix = vec![vec![0.0; nodes]; nodes];

        for col in 0..nodes {
            let mut emissions = vec![0.0; n];
            let surface_emission = if col < n {
                emissions[col] = 1.0;
                0.0
            } else {
                1.0
            };
            let (u, d) = self.fluxes(&emissions, surface_emission, surface_emissivity);
            for i in 0..n {
                let f_bottom = u[i + 1] - d[i + 1];
                let f_top = u[i] - d[i];
                matrix[i][col] += f_bottom - f_top;
            }
            matrix[n][col] += d[n] - u[n];
        }
        matrix
    }
}
