//! Layered plane-parallel atmospheric column for grey, windowed-grey and
//! k-distribution radiative transfer.
//!
//! The absorption and scattering coefficients are always supplied by the
//! caller. No real-gas absorption table is built in. A grey atmosphere is one
//! longwave band with weight 1 and a height-dependent absorption coefficient.
//! A windowed-grey atmosphere adds one or more bands with weight fractions and
//! their own absorption coefficients (a transparent window band simply has zero
//! absorption). A k-distribution is represented in the same way by several
//! weighted bands with different absorption coefficients. The weights are black
//! body flux fractions and must sum to one; they are treated as independent of
//! temperature (grey-band / constant-fraction k-distribution).
//!
//! Layers are ordered from the top of the atmosphere (index 0) to the layer
//! adjacent to the surface (index `N - 1`), matching the transfer functions.
//!
//! Terms: PH-09-034, PH-09-035

use echo_core::units::{Dimensionless, InverseLength, Length, Temperature};

use super::longwave::{ExactBand, LongwaveFluxes};
use super::shortwave::{ShortwaveResult, TwoStreamScheme, shortwave_two_stream};
use super::{
    Flux, OpticalDepth, RadiativeError, StefanBoltzmann, ensure_finite, ensure_nonnegative,
    ensure_positive, ensure_unit_interval,
};

/// One longwave band (or k-distribution quadrature point) of the column.
///
/// `weight` is the fraction of the blackbody flux in this band; the weights of
/// all bands must sum to one. `absorption[i]` is the longwave absorption
/// coefficient (`m^-1`) in layer `i`.
///
/// Terms: PH-09-034
#[derive(Debug, Clone, PartialEq)]
pub struct LongwaveBand {
    /// Blackbody flux fraction of this band.
    pub weight: Dimensionless,
    /// Absorption coefficient in each layer, top to bottom.
    pub absorption: Vec<InverseLength>,
}

/// Shortwave optical properties of one layer.
///
/// Terms: PH-09-035
#[derive(Debug, Clone, PartialEq)]
pub struct ShortwaveLayer {
    /// Extinction coefficient (`m^-1`), absorption plus scattering.
    pub extinction: InverseLength,
    /// Single-scattering albedo in `[0, 1]`.
    pub single_scattering_albedo: Dimensionless,
    /// Asymmetry parameter `g` of the scattering phase function.
    pub asymmetry: Dimensionless,
}

/// A layered plane-parallel atmosphere with caller-supplied optical properties.
///
/// Terms: PH-09-034, PH-09-035
#[derive(Debug, Clone, PartialEq)]
pub struct RadiativeColumn {
    /// Layer geometric thicknesses (`m`), top to bottom.
    pub layer_thicknesses: Vec<Length>,
    /// Longwave bands / k-distribution groups.
    pub longwave_bands: Vec<LongwaveBand>,
    /// Shortwave optical properties for each layer, top to bottom.
    pub shortwave_layers: Vec<ShortwaveLayer>,
    /// Lambertian surface shortwave albedo in `[0, 1]`.
    pub surface_shortwave_albedo: Dimensionless,
    /// Surface longwave emissivity in `[0, 1]`.
    pub surface_longwave_emissivity: Dimensionless,
}

impl RadiativeColumn {
    /// Number of atmospheric layers.
    ///
    /// Terms: PH-09-034
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layer_thicknesses.len()
    }

    /// Validates dimensions and physical ranges.
    ///
    /// When `scheme` is given, the shortwave asymmetry parameter is checked
    /// against that scheme's domain. Pass `None` when only the longwave
    /// properties are used.
    ///
    /// # Errors
    ///
    /// Returns [`RadiativeError::InvalidInput`] for an empty or ragged column,
    /// non-positive thicknesses, negative absorption/extinction, invalid
    /// albedo/emissivity/asymmetry, or longwave band weights that do not sum to
    /// one.
    ///
    /// Terms: PH-09-034, PH-09-035
    pub fn validate(&self, scheme: Option<TwoStreamScheme>) -> Result<(), RadiativeError> {
        let n = self.layer_thicknesses.len();
        if n == 0 {
            return Err(RadiativeError::InvalidInput(
                "column must contain at least one layer".to_owned(),
            ));
        }
        for &t in &self.layer_thicknesses {
            ensure_positive("layer_thickness", t.value())?;
        }
        let albedo = self.surface_shortwave_albedo.value();
        ensure_unit_interval("surface_shortwave_albedo", albedo)?;
        let emissivity = self.surface_longwave_emissivity.value();
        ensure_unit_interval("surface_longwave_emissivity", emissivity)?;

        if self.longwave_bands.is_empty() {
            return Err(RadiativeError::InvalidInput(
                "column must contain at least one longwave band".to_owned(),
            ));
        }
        let mut weight_sum = 0.0;
        for band in &self.longwave_bands {
            let w = band.weight.value();
            ensure_nonnegative("longwave band weight", w)?;
            weight_sum += w;
            if band.absorption.len() != n {
                return Err(RadiativeError::InvalidInput(format!(
                    "longwave band absorption has {} layers, expected {n}",
                    band.absorption.len()
                )));
            }
            for &k in &band.absorption {
                ensure_nonnegative("longwave_absorption", k.value())?;
            }
        }
        if (weight_sum - 1.0).abs() > 1.0e-9 {
            return Err(RadiativeError::InvalidInput(format!(
                "longwave band weights must sum to 1, got {weight_sum}"
            )));
        }

        if self.shortwave_layers.len() != n {
            return Err(RadiativeError::InvalidInput(format!(
                "shortwave layers have {} layers, expected {n}",
                self.shortwave_layers.len()
            )));
        }
        for layer in &self.shortwave_layers {
            ensure_nonnegative("shortwave_extinction", layer.extinction.value())?;
            let omega = layer.single_scattering_albedo.value();
            ensure_unit_interval("single_scattering_albedo", omega)?;
            let g = layer.asymmetry.value();
            ensure_finite("asymmetry", g)?;
            match scheme {
                None => {
                    if !(g > -1.0 && g < 1.0) {
                        return Err(RadiativeError::InvalidInput(format!(
                            "asymmetry must lie in (-1, 1), got {g}"
                        )));
                    }
                }
                Some(TwoStreamScheme::Eddington) => {
                    if g.abs() > 1.0 / 3.0 + 1.0e-12 {
                        return Err(RadiativeError::InvalidInput(format!(
                            "Eddington scheme requires |g| <= 1/3, got {g}"
                        )));
                    }
                }
                Some(TwoStreamScheme::DeltaEddington) => {
                    if !(0.0..1.0).contains(&g) {
                        return Err(RadiativeError::InvalidInput(format!(
                            "delta-Eddington scheme requires 0 <= g < 1, got {g}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Longwave absorption optical depth of every layer in every band.
    ///
    /// Terms: PH-09-034
    #[must_use]
    pub fn longwave_optical_depths(&self) -> Vec<Vec<OpticalDepth>> {
        self.longwave_bands
            .iter()
            .map(|band| {
                band.absorption
                    .iter()
                    .zip(&self.layer_thicknesses)
                    .map(|(&k, &dz)| OpticalDepth::new(k.value() * dz.value()))
                    .collect()
            })
            .collect()
    }

    /// Shortwave extinction optical depth of every layer.
    ///
    /// Terms: PH-09-035
    #[must_use]
    pub fn shortwave_optical_depths(&self) -> Vec<OpticalDepth> {
        self.shortwave_layers
            .iter()
            .zip(&self.layer_thicknesses)
            .map(|(layer, &dz)| OpticalDepth::new(layer.extinction.value() * dz.value()))
            .collect()
    }

    /// Geometric heights of the layer centres above the surface in metres.
    ///
    /// The returned vector uses the layer order top to bottom, so the values
    /// decrease with index.
    ///
    /// Terms: PH-09-034
    #[must_use]
    pub fn layer_center_heights(&self) -> Vec<Length> {
        let n = self.layer_thicknesses.len();
        let mut heights = vec![Length::new(0.0); n];
        let mut base = 0.0;
        for i in (0..n).rev() {
            let thickness = self.layer_thicknesses[i].value();
            heights[i] = Length::new(base + 0.5 * thickness);
            base += thickness;
        }
        heights
    }

    /// Longwave fluxes of the full column (sum over bands) for given
    /// temperatures.
    ///
    /// Each layer is isothermal at `layer_temperatures[i]`; the surface has
    /// temperature `surface_temperature` and emissivity
    /// [`Self::surface_longwave_emissivity`].
    ///
    /// # Errors
    ///
    /// Returns [`RadiativeError::InvalidInput`] for invalid column geometry,
    /// temperature length or non-physical values.
    ///
    /// Terms: PH-09-034
    pub fn longwave_fluxes(
        &self,
        layer_temperatures: &[Temperature],
        surface_temperature: Temperature,
        sigma: StefanBoltzmann,
    ) -> Result<LongwaveFluxes, RadiativeError> {
        let n = self.layer_count();
        self.validate(None)?;
        if layer_temperatures.len() != n {
            return Err(RadiativeError::InvalidInput(format!(
                "layer temperatures have {} entries, expected {n}",
                layer_temperatures.len()
            )));
        }
        let sigma_v = sigma.value();
        ensure_positive("sigma", sigma_v)?;
        let ts = surface_temperature.value();
        ensure_nonnegative("surface_temperature", ts)?;
        let mut temperatures = Vec::with_capacity(n);
        for &t in layer_temperatures {
            let tv = t.value();
            ensure_nonnegative("temperature", tv)?;
            temperatures.push(tv);
        }
        let eps = self.surface_longwave_emissivity.value();
        let mut upward = vec![0.0; n + 1];
        let mut downward = vec![0.0; n + 1];
        for (band, taus) in self
            .longwave_bands
            .iter()
            .zip(self.longwave_optical_depths())
        {
            let w = band.weight.value();
            let raw_taus: Vec<f64> = taus.iter().map(|t| t.value()).collect();
            let kernel = ExactBand::new(&raw_taus)?;
            let emissions: Vec<f64> = temperatures
                .iter()
                .map(|&t| w * sigma_v * t.powi(4))
                .collect();
            let surface_emission = w * sigma_v * ts.powi(4);
            let (u, d) = kernel.fluxes(&emissions, surface_emission, eps);
            for i in 0..=n {
                upward[i] += u[i];
                downward[i] += d[i];
            }
        }
        Ok(LongwaveFluxes {
            upward: upward.into_iter().map(Flux::new).collect(),
            downward: downward.into_iter().map(Flux::new).collect(),
        })
    }

    /// Shortwave fluxes of the full column via the two-stream solver.
    ///
    /// # Errors
    ///
    /// Returns [`RadiativeError::InvalidInput`] for an invalid column or
    /// forcing.
    ///
    /// Terms: PH-09-035
    pub fn shortwave_fluxes(
        &self,
        incoming_flux: Flux,
        solar_zenith_cosine: Dimensionless,
        scheme: TwoStreamScheme,
    ) -> Result<ShortwaveResult, RadiativeError> {
        self.validate(Some(scheme))?;
        let n = self.layer_count();
        let taus = self.shortwave_optical_depths();
        let ssa: Vec<Dimensionless> = self
            .shortwave_layers
            .iter()
            .map(|l| l.single_scattering_albedo)
            .collect();
        let asym: Vec<Dimensionless> = self.shortwave_layers.iter().map(|l| l.asymmetry).collect();
        debug_assert_eq!(ssa.len(), n);
        shortwave_two_stream(
            &taus,
            &ssa,
            &asym,
            self.surface_shortwave_albedo,
            incoming_flux,
            solar_zenith_cosine,
            scheme,
        )
    }
}
