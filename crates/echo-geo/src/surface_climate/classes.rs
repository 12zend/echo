//! Surface class fractions from climate (T-0237).
//!
//! The inputs at a place are the warmest monthly mean and the current temperature of the zonal
//! climate ([`crate::surface_climate::ebm::ZonalClimate`]), the precipitation `P` (mm yr⁻¹, from
//! a latitude-shape function), the potential evaporation `E₀` (mm yr⁻¹, from the monthly temperatures),
//! and the surface elevation (from the caller's terrain), which lowers the temperature by the
//! lapse rate.
//!
//! The classes follow the Köppen temperature and the Budyko dryness-index thresholds:
//! - ice: the warmest month below 0 °C (Köppen's `EF`, ice cap);
//! - tundra: the warmest month from 0 to 10 °C (Köppen's `ET`);
//! - otherwise, the dryness index `E₀/P` splits forest (below 1, Budyko's humid boundary), grass
//!   (from 1 to a desert threshold) and desert (above it, provisional).
//!
//! The boundaries are logistic transitions, not steps: the fractions are a partition of unity
//! (they sum to 1 at every place) and they change continuously with the inputs. The snow cover
//! is an overlay on the ground, a fraction in `[0, 1]` from the temperature at the time of the view.
//!
//! What is not modelled: the distance from the sea (no continentality), the soil and the
//! precipitation seasonality, the mountain snow line beyond the lapse rate.
//!
//! Terms: PH-08-007, PH-09-035

use crate::surface_climate::ClimateError;

/// Temperature lapse rate of the ICAO standard atmosphere (0.0065 K m⁻¹, ICAO Doc 7488;
/// unverified text). Used for the temperature fall with elevation.
pub const LAPSE_RATE_K_PER_M: f64 = 0.0065;

/// Seconds in a Julian year (365.25 d), exact by definition.
pub const SECONDS_PER_YEAR: f64 = 365.25 * 86_400.0;

/// Potential evapotranspiration per kelvin of biotemperature (mm yr⁻¹ °C⁻¹), Holdridge's life zone
/// system. [status: 58.93 from memory, the source text was not opened]
pub const HOLDRIDGE_MM_PER_C: f64 = 58.93;

/// Potential evapotranspiration (mm yr⁻¹) from the monthly mean temperatures (°C):
/// `58.93 × biotemperature`, where the biotemperature is the yearly mean of the monthly
/// temperatures limited to 0–30 °C (Holdridge).
///
/// The radiative form `R/L` needs the net radiation at the surface. The zonal model only has the
/// net radiation at the top of the atmosphere, which is negative outside the tropics (heat is
/// carried there by the flow), so it cannot be used for the evaporation.
///
/// Terms: PH-09-035
pub fn potential_evaporation_mm_per_yr(monthly_mean_c: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut n) = (0.0, 0);
    for t in monthly_mean_c {
        sum += t.clamp(0.0, 30.0);
        n += 1;
    }
    HOLDRIDGE_MM_PER_C * sum / f64::from(n.max(1))
}

/// Dryness index `E₀ / P` (Budyko). With no precipitation the index is the largest finite value.
///
/// Terms: PH-08-007
pub fn dryness_index(evaporation_mm_per_yr: f64, precipitation_mm_per_yr: f64) -> f64 {
    if precipitation_mm_per_yr <= 0.0 {
        return 1.0e6;
    }
    evaporation_mm_per_yr / precipitation_mm_per_yr
}

/// One Gaussian band of the precipitation shape, in the absolute latitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrecipitationBand {
    /// Centre (|latitude|, rad).
    pub center_rad: f64,
    /// Width (rad, standard deviation of the Gaussian).
    pub width_rad: f64,
    /// Amplitude (mm yr⁻¹); negative for a dry band.
    pub amplitude_mm_per_yr: f64,
}

/// Zonal-mean precipitation as a function of the absolute latitude: a baseline plus Gaussian
/// bands (the equatorial convergence zone, the subtropical subsidence, the mid-latitudes).
///
/// The default values are provisional (`暫定`): they reproduce the shape, not a source. Their
/// text was not checked against a published zonal climatology.
///
/// Terms: PH-09-035
#[derive(Clone, Debug, PartialEq)]
pub struct PrecipitationShape {
    /// Baseline (mm yr⁻¹).
    pub baseline_mm_per_yr: f64,
    /// Bands added to the baseline.
    pub bands: Vec<PrecipitationBand>,
    /// Floor of the result (mm yr⁻¹), so that the dryness index stays finite.
    pub floor_mm_per_yr: f64,
}

impl PrecipitationShape {
    /// The provisional shape (`暫定`, unverified): the convergence zone at the equator, the dry
    /// subtropics at 25°, and the mid-latitude maximum at 55°.
    ///
    /// Terms: PH-09-035
    pub fn provisional() -> Self {
        let deg = std::f64::consts::PI / 180.0;
        Self {
            baseline_mm_per_yr: 200.0,
            bands: vec![
                PrecipitationBand {
                    center_rad: 0.0,
                    width_rad: 8.0 * deg,
                    amplitude_mm_per_yr: 1500.0,
                },
                PrecipitationBand {
                    center_rad: 25.0 * deg,
                    width_rad: 7.0 * deg,
                    amplitude_mm_per_yr: -150.0,
                },
                PrecipitationBand {
                    center_rad: 55.0 * deg,
                    width_rad: 12.0 * deg,
                    amplitude_mm_per_yr: 600.0,
                },
            ],
            floor_mm_per_yr: 10.0,
        }
    }

    /// Precipitation (mm yr⁻¹) at latitude `lat_rad`; symmetric in the hemispheres.
    ///
    /// Terms: PH-09-035
    pub fn at(&self, lat_rad: f64) -> f64 {
        let a = lat_rad.abs();
        let value = self.baseline_mm_per_yr
            + self
                .bands
                .iter()
                .map(|b| {
                    let z = (a - b.center_rad) / b.width_rad;
                    b.amplitude_mm_per_yr * (-0.5 * z * z).exp()
                })
                .sum::<f64>();
        value.max(self.floor_mm_per_yr)
    }
}

/// Thresholds and transition widths of the classification.
///
/// Terms: PH-08-007
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassParams {
    /// Lapse rate (K m⁻¹).
    pub lapse_k_per_m: f64,
    /// Warmest-month threshold for ice (°C). Köppen's `EF` boundary.
    pub ice_warm_c: f64,
    /// Warmest-month threshold for tundra (°C). Köppen's `ET` boundary.
    pub tundra_warm_c: f64,
    /// Dryness index above which the land is forest-free (Budyko's humid boundary, 1).
    pub forest_dryness: f64,
    /// Dryness index above which the land is desert (provisional, unverified).
    pub desert_dryness: f64,
    /// Width of the temperature transitions (K).
    pub temperature_width_k: f64,
    /// Width of the dryness transitions (dimensionless).
    pub dryness_width: f64,
    /// Width of the snow transition around 0 °C (K).
    pub snow_width_k: f64,
}

impl ClassParams {
    /// The thresholds above with the lapse rate of the standard atmosphere and transitions of
    /// 1 K, 0.1 and 1 K. The desert threshold 4 is the lower limit of the arid province in Holdridge's
    /// system (unverified).
    ///
    /// Terms: PH-08-007
    pub fn provisional() -> Self {
        Self {
            lapse_k_per_m: LAPSE_RATE_K_PER_M,
            ice_warm_c: 0.0,
            tundra_warm_c: 10.0,
            forest_dryness: 1.0,
            desert_dryness: 4.0,
            temperature_width_k: 1.0,
            dryness_width: 0.1,
            snow_width_k: 1.0,
        }
    }

    /// Checks the thresholds and widths.
    ///
    /// # Errors
    /// If a width is not positive, a threshold is not finite, or the dryness thresholds are not
    /// ordered.
    ///
    /// Terms: PH-08-007
    pub fn validate(&self) -> Result<(), ClimateError> {
        let finite = [
            self.lapse_k_per_m,
            self.ice_warm_c,
            self.tundra_warm_c,
            self.forest_dryness,
            self.desert_dryness,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !finite {
            return Err(ClimateError("thresholds must be finite".into()));
        }
        if !(self.temperature_width_k > 0.0 && self.dryness_width > 0.0 && self.snow_width_k > 0.0)
        {
            return Err(ClimateError("transition widths must be positive".into()));
        }
        if self.lapse_k_per_m < 0.0 {
            return Err(ClimateError("the lapse rate must not be negative".into()));
        }
        if self.ice_warm_c >= self.tundra_warm_c {
            return Err(ClimateError(
                "the ice threshold must be below the tundra threshold".into(),
            ));
        }
        if self.forest_dryness >= self.desert_dryness {
            return Err(ClimateError(
                "the forest threshold must be below the desert threshold".into(),
            ));
        }
        Ok(())
    }
}

/// Climate of one place.
///
/// Terms: PH-08-007
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaceClimate {
    /// Warmest monthly mean at sea level (°C), from the zonal model.
    pub warmest_month_c: f64,
    /// Mean temperature at sea level (°C) at the time of the view, which decides the snow on the
    /// ground. The delay of the melting is not modelled.
    pub current_c: f64,
    /// Dryness index `E₀/P` (dimensionless).
    pub dryness: f64,
    /// Surface elevation (m). Negative values (below sea level) are treated as sea level.
    pub elevation_m: f64,
}

/// Surface fractions at one place. The partition (ice, tundra, forest, grassland, desert) sums
/// to 1; the snow cover is an overlay on the ground and is not part of the partition.
///
/// Terms: PH-08-007
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceFractions {
    /// Ice sheet and permanent ice (`EF`).
    pub ice: f64,
    /// Tundra (`ET`).
    pub tundra: f64,
    /// Forest.
    pub forest: f64,
    /// Grassland (steppe).
    pub grassland: f64,
    /// Desert.
    pub desert: f64,
    /// Snow cover on the ground at the time of the view, in `[0, 1]` (an overlay, not a partition).
    pub snow_cover: f64,
}

impl SurfaceFractions {
    /// Sum of the partition (ice, tundra, forest, grassland, desert).
    pub fn partition_sum(&self) -> f64 {
        self.ice + self.tundra + self.forest + self.grassland + self.desert
    }
}

fn logistic(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Classifies one place.
///
/// The partition is sequential, so it sums to 1 by construction:
/// `ice = S(−T_w)`, `tundra = (1−ice) S(T_tundra − T_w)`, and the rest splits by the dryness
/// index, where `S` is the logistic function scaled by the transition width.
///
/// # Errors
/// If the parameters are invalid or an input is not finite.
///
/// Terms: PH-08-007
pub fn classify(
    climate: &PlaceClimate,
    params: &ClassParams,
) -> Result<SurfaceFractions, ClimateError> {
    params.validate()?;
    let values = [
        climate.warmest_month_c,
        climate.current_c,
        climate.dryness,
        climate.elevation_m,
    ];
    if values.iter().any(|v| !v.is_finite()) {
        return Err(ClimateError("climate inputs must be finite".into()));
    }
    let lapse = params.lapse_k_per_m * climate.elevation_m.max(0.0);
    let warm = climate.warmest_month_c - lapse;
    let now = climate.current_c - lapse;
    let tw = params.temperature_width_k;
    let dw = params.dryness_width;

    let ice = logistic((params.ice_warm_c - warm) / tw);
    let tundra = (1.0 - ice) * logistic((params.tundra_warm_c - warm) / tw);
    let rest = (1.0 - ice) * (1.0 - logistic((params.tundra_warm_c - warm) / tw));
    // Desert: the dryness above the desert threshold; grassland between the two thresholds;
    // forest below the forest threshold. Written as a sequential partition of `rest`.
    let desert = rest * logistic((climate.dryness - params.desert_dryness) / dw);
    let not_desert = rest - desert;
    let grassland = not_desert * logistic((climate.dryness - params.forest_dryness) / dw);
    let forest = not_desert - grassland;
    let snow_cover = logistic((0.0 - now) / params.snow_width_k);
    Ok(SurfaceFractions {
        ice,
        tundra,
        forest,
        grassland,
        desert,
        snow_cover,
    })
}
