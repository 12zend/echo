//! Ensemble scattering by ice crystals and binned sky distributions.
//!
//! Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
//!
//! The incoming beam is parallel sunlight from the direction `s`; for each
//! Monte Carlo sample the crystal orientation is drawn from an
//! [`OrientationDistribution`] and the entry point uniformly over the crystal's
//! projected silhouette. Each sample crystal intercepts power proportional to
//! its projected area `A_proj`; an outgoing ray with power fraction `w` thus
//! contributes `A_proj w / N` to the differential scattering cross-section
//! (units m² per ray, per crystal). Dividing by a cell's solid angle gives the
//! distribution per unit solid angle (m² sr⁻¹) in [`SkyDistribution`].

use core::f64::consts::{FRAC_PI_2, PI};

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::Length;

use super::HaloError;
use super::crystal::{HexPrism, PathKind, TraceConfig, trace_ray};
use super::orientation::OrientationDistribution;

const TWO_PI: f64 = 2.0 * PI;

/// Unit vector pointing from the observer toward the sun at the given solar
/// elevation (radians above the horizon), with solar azimuth 0 along `+x`.
///
/// Terms: PH-08-054
pub fn sun_direction(sun_elevation: f64) -> Result<Vec3<f64>, HaloError> {
    if !(sun_elevation.is_finite() && (-FRAC_PI_2..=FRAC_PI_2).contains(&sun_elevation)) {
        return Err(HaloError::InvalidSunElevation);
    }
    Ok(Vec3::new(sun_elevation.cos(), 0.0, sun_elevation.sin()))
}

/// One outgoing ray of an ensemble with its cross-section weight.
///
/// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightedRay {
    /// Sky direction (unit vector from observer toward the sky), world frame.
    pub direction: Vec3<f64>,
    /// `S0` differential cross-section contribution, m² (incident irradiance
    /// times this weight gives outgoing power into the ray's direction).
    pub s0: f64,
    /// `S1` differential cross-section contribution, m², relative to the
    /// scattering plane.
    pub s1: f64,
    /// Entry/exit classification.
    pub path: PathKind,
    /// Number of internal reflections before exit.
    pub internal_reflections: u32,
}

/// Ensemble of scattered rays from a Monte Carlo beam through the orientation
/// distribution.
///
/// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
#[derive(Clone, Debug, PartialEq)]
pub struct ScatteredEnsemble {
    /// Outgoing rays with cross-section weights (m²).
    pub rays: Vec<WeightedRay>,
    /// Number of traced crystal samples.
    pub samples: u32,
    /// Wavelength passed to the refractive-index function.
    pub wavelength: Length,
    /// Sun direction (unit vector toward the sun).
    pub sun_direction: Vec3<f64>,
    /// Mean projected silhouette area over the sampled orientations, m².
    pub mean_projected_area: f64,
    /// Truncated cross-section (m²): incident energy removed by depth/power
    /// cutoffs.
    pub truncated_cross_section: f64,
}

impl ScatteredEnsemble {
    /// Total outgoing cross-section `Σ s0`, m².
    ///
    /// Terms: PH-08-054
    pub fn outgoing_cross_section(&self) -> f64 {
        self.rays.iter().map(|r| r.s0).sum()
    }

    /// Outgoing plus truncated cross-section, m². Equal to
    /// `mean_projected_area` (incident = outgoing + truncated).
    ///
    /// Terms: PH-08-054
    pub fn total_cross_section(&self) -> f64 {
        self.outgoing_cross_section() + self.truncated_cross_section
    }

    /// Bins the rays on a sky grid, returning the differential scattering
    /// cross-section per unit solid angle (m² sr⁻¹) in every cell.
    ///
    /// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
    pub fn to_sky_distribution(&self, grid: &SkyGrid) -> Result<SkyDistribution, HaloError> {
        grid.validate()?;
        let n_el = grid.n_elevation();
        let n_az = grid.n_azimuth();
        let mut s0 = vec![0.0; n_el * n_az];
        let mut s1 = vec![0.0; n_el * n_az];
        for ray in &self.rays {
            if let Some((i_el, i_az)) = grid.find_cell(ray.direction) {
                let omega = grid.cell_solid_angle(i_el, i_az);
                if omega > 0.0 {
                    let idx = i_el * n_az + i_az;
                    s0[idx] += ray.s0 / omega;
                    s1[idx] += ray.s1 / omega;
                }
            }
        }
        Ok(SkyDistribution {
            grid: grid.clone(),
            s0,
            s1,
            outgoing_cross_section: self.outgoing_cross_section(),
            truncated_cross_section: self.truncated_cross_section,
            mean_projected_area: self.mean_projected_area,
            samples: self.samples,
        })
    }
}

/// Crystals (shape), orientation distribution, and trace limits making up a
/// halo-scattering model.
///
/// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HaloModel {
    /// Crystal shape.
    pub shape: HexPrism,
    /// Orientation distribution.
    pub orientation: OrientationDistribution,
    /// Trace limits and truncation controls.
    pub trace: TraceConfig,
}

impl HaloModel {
    /// Creates a validated halo model.
    ///
    /// Terms: PH-08-054
    pub fn new(
        shape: HexPrism,
        orientation: OrientationDistribution,
        trace: TraceConfig,
    ) -> Result<Self, HaloError> {
        shape.validate()?;
        orientation.validate()?;
        trace.validate()?;
        Ok(Self {
            shape,
            orientation,
            trace,
        })
    }

    /// Traces `samples` crystal samples for a given solar elevation, wavelength,
    /// and refractive-index function.
    ///
    /// The ice index is evaluated as `ice_index(wavelength)` and must be finite
    /// and greater than 1. Sampling is deterministic for a given seed/stream of
    /// `rng` and the loop index is used as the counter `pixel`, so results do
    /// not depend on evaluation order or threads.
    ///
    /// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
    pub fn scatter_at(
        &self,
        sun_elevation: f64,
        wavelength: Length,
        ice_index: &dyn Fn(Length) -> f64,
        samples: u32,
        rng: &Rng,
    ) -> Result<ScatteredEnsemble, HaloError> {
        if samples == 0 {
            return Err(HaloError::InvalidSampleCount);
        }
        let wl = wavelength.value();
        if !(wl.is_finite() && wl > 0.0) {
            return Err(HaloError::InvalidWavelength);
        }
        let n_ice = ice_index(wavelength);
        if !(n_ice.is_finite() && n_ice > 1.0) {
            return Err(HaloError::InvalidRefractiveIndex);
        }
        let sun = sun_direction(sun_elevation)?;
        let n_samples = f64::from(samples);
        let mut rays = Vec::new();
        let mut truncated = 0.0;
        let mut mean_area = 0.0;
        for index in 0..samples {
            let orientation = self.orientation.sample(rng, index, 0);
            let trace = trace_ray(
                &self.shape,
                &orientation,
                sun,
                n_ice,
                &self.trace,
                rng,
                index,
                0,
            )?;
            let area = trace.projected_area.value();
            let weight = area / n_samples;
            mean_area += weight;
            truncated += trace.truncated_s0 * weight;
            for ray in &trace.rays {
                rays.push(WeightedRay {
                    direction: ray.direction,
                    s0: ray.s0 * weight,
                    s1: ray.s1 * weight,
                    path: ray.path,
                    internal_reflections: ray.internal_reflections,
                });
            }
        }
        Ok(ScatteredEnsemble {
            rays,
            samples,
            wavelength,
            sun_direction: sun,
            mean_projected_area: mean_area,
            truncated_cross_section: truncated,
        })
    }

    /// Convenience: traces the ensemble and bins it on `grid`, producing the
    /// differential scattering cross-section per solid angle (m² sr⁻¹) of the
    /// sky direction.
    ///
    /// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
    #[allow(clippy::too_many_arguments)]
    pub fn sky_distribution(
        &self,
        sun_elevation: f64,
        wavelength: Length,
        ice_index: &dyn Fn(Length) -> f64,
        samples: u32,
        grid: &SkyGrid,
        rng: &Rng,
    ) -> Result<SkyDistribution, HaloError> {
        let ensemble = self.scatter_at(sun_elevation, wavelength, ice_index, samples, rng)?;
        ensemble.to_sky_distribution(grid)
    }
}

/// Rectangular grid over sky directions in elevation and azimuth (radians).
///
/// `elevations` has `n_elevation + 1` edges from `-π/2` to `+π/2`;
/// `azimuths` has `n_azimuth + 1` edges from `-π` to `+π`.
///
/// Terms: PH-08-054
#[derive(Clone, Debug, PartialEq)]
pub struct SkyGrid {
    /// Elevation bin edges (radians, increasing, within `[-π/2, π/2]`).
    pub elevations: Vec<f64>,
    /// Azimuth bin edges (radians, increasing, within `[-π, π]`).
    pub azimuths: Vec<f64>,
}

impl SkyGrid {
    /// Uniform grid with `n_elevation` elevation bins and `n_azimuth` azimuth
    /// bins covering the full sphere.
    ///
    /// Terms: PH-08-054
    pub fn uniform(n_elevation: usize, n_azimuth: usize) -> Result<Self, HaloError> {
        if n_elevation == 0 || n_azimuth == 0 {
            return Err(HaloError::InvalidGrid);
        }
        let elevations = (0..=n_elevation)
            .map(|i| -FRAC_PI_2 + PI * i as f64 / n_elevation as f64)
            .collect();
        let azimuths = (0..=n_azimuth)
            .map(|i| -PI + TWO_PI * i as f64 / n_azimuth as f64)
            .collect();
        Ok(Self {
            elevations,
            azimuths,
        })
    }

    /// Custom increasing edges. Fails with [`HaloError::InvalidGrid`] unless
    /// each axis has at least two strictly increasing finite edges and stays
    /// within the allowed ranges.
    ///
    /// Terms: PH-08-054
    pub fn from_edges(elevations: Vec<f64>, azimuths: Vec<f64>) -> Result<Self, HaloError> {
        let grid = Self {
            elevations,
            azimuths,
        };
        grid.validate()?;
        Ok(grid)
    }

    pub(crate) fn validate(&self) -> Result<(), HaloError> {
        if self.elevations.len() < 2 || self.azimuths.len() < 2 {
            return Err(HaloError::InvalidGrid);
        }
        if !self.elevations.iter().all(|v| v.is_finite())
            || !self.azimuths.iter().all(|v| v.is_finite())
        {
            return Err(HaloError::InvalidGrid);
        }
        if self.elevations[0] < -FRAC_PI_2 - 1e-12
            || self.elevations[self.elevations.len() - 1] > FRAC_PI_2 + 1e-12
            || self.azimuths[0] < -PI - 1e-12
            || self.azimuths[self.azimuths.len() - 1] > PI + 1e-12
        {
            return Err(HaloError::InvalidGrid);
        }
        if self.elevations.windows(2).any(|w| w[1] <= w[0])
            || self.azimuths.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(HaloError::InvalidGrid);
        }
        Ok(())
    }

    /// Number of elevation bins.
    ///
    /// Terms: PH-08-054
    pub fn n_elevation(&self) -> usize {
        self.elevations.len() - 1
    }

    /// Number of azimuth bins.
    ///
    /// Terms: PH-08-054
    pub fn n_azimuth(&self) -> usize {
        self.azimuths.len() - 1
    }

    /// Solid angle of one cell, sr:
    /// `(sin el_{i+1} − sin el_i) (az_{j+1} − az_j)`.
    ///
    /// Terms: PH-08-054
    pub fn cell_solid_angle(&self, i_el: usize, i_az: usize) -> f64 {
        (self.elevations[i_el + 1].sin() - self.elevations[i_el].sin())
            * (self.azimuths[i_az + 1] - self.azimuths[i_az])
    }

    /// Unit sky-direction vector at the centre of a cell.
    ///
    /// Terms: PH-08-054
    pub fn cell_center_direction(&self, i_el: usize, i_az: usize) -> Vec3<f64> {
        let el = 0.5 * (self.elevations[i_el] + self.elevations[i_el + 1]);
        let az = 0.5 * (self.azimuths[i_az] + self.azimuths[i_az + 1]);
        Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin())
    }

    /// Locates the cell containing a sky direction, or `None` outside the grid.
    ///
    /// Terms: PH-08-054
    pub fn find_cell(&self, direction: Vec3<f64>) -> Option<(usize, usize)> {
        let n = direction.norm();
        if !(n.is_finite() && n > 1e-12) {
            return None;
        }
        let u = direction * (1.0 / n);
        let elevation = u.z.clamp(-1.0, 1.0).asin();
        let mut azimuth = u.y.atan2(u.x);
        let az_start = self.azimuths[0];
        if azimuth < az_start {
            azimuth += TWO_PI;
        }
        let n_el = self.n_elevation();
        let n_az = self.n_azimuth();
        // A grid may cover only part of the sky. The tolerance keeps the poles and the ±π seam of
        // a full grid inside.
        let tol = 1e-12;
        if elevation < self.elevations[0] - tol
            || elevation > self.elevations[n_el] + tol
            || azimuth > self.azimuths[n_az] + tol
        {
            return None;
        }
        let i_el = self
            .elevations
            .partition_point(|&e| e <= elevation)
            .saturating_sub(1)
            .min(n_el - 1);
        let i_az = self
            .azimuths
            .partition_point(|&a| a <= azimuth)
            .saturating_sub(1)
            .min(n_az - 1);
        Some((i_el, i_az))
    }
}

/// Sky-direction scattering distribution from an ensemble.
///
/// `s0` and `s1` hold the differential scattering cross-section per unit solid
/// angle (m² sr⁻¹), row-major with elevation index first and azimuth second.
///
/// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
#[derive(Clone, Debug, PartialEq)]
pub struct SkyDistribution {
    /// Sky grid used for binning.
    pub grid: SkyGrid,
    /// `S0` differential cross-section per solid angle, m² sr⁻¹, row-major
    /// `[i_el * n_azimuth + i_az]`.
    pub s0: Vec<f64>,
    /// `S1` differential cross-section per solid angle, m² sr⁻¹, same layout.
    pub s1: Vec<f64>,
    /// Total outgoing cross-section before binning, m².
    pub outgoing_cross_section: f64,
    /// Truncated cross-section, m².
    pub truncated_cross_section: f64,
    /// Mean projected area over sampled crystals, m².
    pub mean_projected_area: f64,
    /// Number of traced crystal samples.
    pub samples: u32,
}

impl SkyDistribution {
    /// Value of `S0` per solid angle (m² sr⁻¹) in the cell containing
    /// `direction`, or `None` for an invalid direction.
    ///
    /// Terms: PH-08-054
    pub fn s0_at_direction(&self, direction: Vec3<f64>) -> Option<f64> {
        let (i_el, i_az) = self.grid.find_cell(direction)?;
        Some(self.s0[i_el * self.grid.n_azimuth() + i_az])
    }

    /// Value of `S1` per solid angle (m² sr⁻¹) in the cell containing
    /// `direction`.
    ///
    /// Terms: PH-08-054
    pub fn s1_at_direction(&self, direction: Vec3<f64>) -> Option<f64> {
        let (i_el, i_az) = self.grid.find_cell(direction)?;
        Some(self.s1[i_el * self.grid.n_azimuth() + i_az])
    }

    /// Integral of the binned `S0` density over the sphere, m². Should equal
    /// `outgoing_cross_section`.
    ///
    /// Terms: PH-08-054
    pub fn integrated_s0(&self) -> f64 {
        let n_az = self.grid.n_azimuth();
        let mut total = 0.0;
        for i_el in 0..self.grid.n_elevation() {
            for i_az in 0..n_az {
                total += self.s0[i_el * n_az + i_az] * self.grid.cell_solid_angle(i_el, i_az);
            }
        }
        total
    }
}
