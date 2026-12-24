//! Landscape evolution on a regular grid: flow routing, stream-power erosion, hillslope
//! diffusion, sediment transport with deposition, and uplift (T-0281).
//!
//! One call to [`Landscape::step`] does, in order:
//! 1. route the flow on the pit-filled surface (D8 for the erosion, multiple flow for the
//!    sediment, [`flow`]);
//! 2. implicit stream-power erosion `K A^m S^n` with the uplift `U Δt` ([`erosion::fluvial_erosion`]);
//! 3. transport the eroded sediment over the multiple-flow receivers and deposit the fraction set
//!    by the transport length `L_s` ([`erosion::transport_and_deposit`]);
//! 4. explicit hillslope diffusion with coefficient `κ` ([`erosion::hillslope_diffusion`]).
//!
//! The uplift is added once per step: in step 2 when the erosion is on (`K > 0`), otherwise in
//! the sub-steps of step 4. This keeps the discrete steady states exact for each process
//! (`E = U` for the erosion; `κ ∇²z = −U` for the diffusion). When both are on, the splitting
//! error is first order in `Δt`: of order `U Δt κ / Δx²` at the nodes next to an outlet, which
//! is accepted (wave-15 decision for T-0281). Mass balance holds exactly for each step: the
//! volume above base changes by `U_i Δt` per non-outlet node, minus the sediment that leaves at
//! the outlets. Diffusion conserves volume only when no outlet is present, so the balance tests
//! use `κ = 0`.
//!
//! Sources of the equations: stream power `E = K A^m S^n` (Howard 1994, Water Resour. Res. 30;
//! Whipple & Tucker 1999, J. Geophys. Res. 104(B8), 17661–17674, doi:10.1029/1999JB900120;
//! unverified: text not opened); diffusion (Culling 1960, J. Geol.; unverified). The values of
//! `K`, `κ`, `m`, `n` are not fixed in the code: the caller passes them.
//!
//! Terms: PH-13-013, PH-13-014, PH-13-015, PH-13-034

pub mod erosion;
pub mod flow;
pub mod grid;
pub mod initial;

use echo_core::units::{Dim, Length, Quantity, Time, Velocity, Volume};
use typenum::consts::{N1, P2, Z0};

pub use grid::{Dem, LandscapeError};
pub use initial::value_noise_dem;

use erosion::{fluvial_erosion, hillslope_diffusion, transport_and_deposit};
use flow::route;

/// Hillslope diffusivity `κ` (m² s⁻¹).
///
/// Terms: PH-13-013
pub type Diffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Parameters of the landscape model.
///
/// `erodibility` is `K` in `E = K A^m S^n`. Its unit is m^(1−2m) s⁻¹, which depends on `m`, so it
/// is a plain `f64` (the dimension is not representable for general `m`). Set it to `0` to switch
/// fluvial erosion off. Use the SI unit s⁻¹ with `m = 1/2`; a value per year must be divided by
/// the number of seconds in a year.
///
/// Terms: PH-13-013
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandscapeParams {
    /// Uplift rate `U` of the non-outlet nodes (unless a field is set, see
    /// [`Landscape::set_uplift_field`]).
    pub uplift: Velocity,
    /// Erodibility `K` (unit m^(1−2m) s⁻¹). Must be finite and `≥ 0`.
    pub erodibility: f64,
    /// Drainage-area exponent `m` (`≥ 0`).
    pub area_exponent_m: f64,
    /// Slope exponent `n` (`> 0`).
    pub slope_exponent_n: f64,
    /// Hillslope diffusivity `κ`. Zero disables diffusion.
    pub hillslope_diffusivity: Diffusivity,
    /// Transport length `L_s` of the sediment. `f64::INFINITY` transports everything.
    pub transport_length: Length,
}

impl LandscapeParams {
    fn validate(&self) -> Result<(), LandscapeError> {
        let finite_nonneg = |x: f64| x.is_finite() && x >= 0.0;
        if !finite_nonneg(self.erodibility) {
            return Err(LandscapeError::InvalidParameter(
                "erodibility must be finite and >= 0",
            ));
        }
        if !finite_nonneg(self.area_exponent_m) {
            return Err(LandscapeError::InvalidParameter(
                "area exponent m must be finite and >= 0",
            ));
        }
        if !(self.slope_exponent_n.is_finite() && self.slope_exponent_n > 0.0) {
            return Err(LandscapeError::InvalidParameter(
                "slope exponent n must be > 0",
            ));
        }
        if !finite_nonneg(self.hillslope_diffusivity.value()) {
            return Err(LandscapeError::InvalidParameter(
                "diffusivity must be finite and >= 0",
            ));
        }
        let ls = self.transport_length.value();
        if ls.is_nan() || ls <= 0.0 {
            return Err(LandscapeError::InvalidParameter(
                "transport length must be > 0",
            ));
        }
        if !self.uplift.value().is_finite() {
            return Err(LandscapeError::InvalidParameter("uplift must be finite"));
        }
        Ok(())
    }
}

/// A landscape with its state and the cumulative outflow at the outlets.
///
/// Terms: PH-13-013, PH-13-014, PH-13-015
#[derive(Clone, Debug)]
pub struct Landscape {
    dem: Dem,
    params: LandscapeParams,
    uplift_field: Option<Vec<f64>>,
    transport_field: Option<Vec<f64>>,
    elapsed: f64,
    outflow: f64,
}

impl Landscape {
    /// Creates a landscape from an elevation grid and the parameters.
    ///
    /// # Errors
    /// Returns [`LandscapeError::InvalidParameter`] if a parameter is out of range.
    ///
    /// Terms: PH-13-013
    pub fn new(dem: Dem, params: LandscapeParams) -> Result<Self, LandscapeError> {
        params.validate()?;
        Ok(Self {
            dem,
            params,
            uplift_field: None,
            transport_field: None,
            elapsed: 0.0,
            outflow: 0.0,
        })
    }

    /// Sets a per-node transport length `L_s` (row-major, one value per node, may be
    /// `f64::INFINITY`). Replaces the uniform `params.transport_length`. A long transport length
    /// on mountains lets the sediment leave the range; a short one on plains deposits it.
    ///
    /// # Errors
    /// Returns [`LandscapeError::InvalidGrid`] if the length differs from the number of nodes,
    /// and [`LandscapeError::InvalidParameter`] if a value is not positive.
    ///
    /// Terms: PH-13-015
    pub fn set_transport_length_field(&mut self, field: &[Length]) -> Result<(), LandscapeError> {
        if field.len() != self.dem.heights().len() {
            return Err(LandscapeError::InvalidGrid(
                "transport length field length differs from the grid",
            ));
        }
        let values: Vec<f64> = field.iter().map(|v| v.value()).collect();
        if values.iter().any(|v| v.is_nan() || *v <= 0.0) {
            return Err(LandscapeError::InvalidParameter(
                "transport length must be > 0",
            ));
        }
        self.transport_field = Some(values);
        Ok(())
    }

    /// Sets a per-node uplift rate (row-major, one value per node). Replaces the uniform
    /// `params.uplift`. Outlets ignore it.
    ///
    /// # Errors
    /// Returns [`LandscapeError::InvalidGrid`] if the length differs from the number of nodes,
    /// and [`LandscapeError::InvalidParameter`] if a value is not finite.
    ///
    /// Terms: PH-13-013
    pub fn set_uplift_field(&mut self, field: &[Velocity]) -> Result<(), LandscapeError> {
        if field.len() != self.dem.heights().len() {
            return Err(LandscapeError::InvalidGrid(
                "uplift field length differs from the grid",
            ));
        }
        let values: Vec<f64> = field.iter().map(|v| v.value()).collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(LandscapeError::InvalidParameter("uplift must be finite"));
        }
        self.uplift_field = Some(values);
        Ok(())
    }

    /// The current elevation grid.
    #[must_use]
    pub fn dem(&self) -> &Dem {
        &self.dem
    }

    /// The parameters.
    #[must_use]
    pub fn params(&self) -> &LandscapeParams {
        &self.params
    }

    /// Simulated time since creation.
    #[must_use]
    pub fn elapsed(&self) -> Time {
        Time::new(self.elapsed)
    }

    /// Sediment volume that has left through the outlets since creation.
    ///
    /// Terms: PH-13-014
    #[must_use]
    pub fn total_outflow(&self) -> Volume {
        Volume::new(self.outflow)
    }

    /// Total volume above the datum: `Σ z · cell²` over all nodes (m³).
    ///
    /// Terms: PH-13-013
    #[must_use]
    pub fn volume(&self) -> Volume {
        let a = self.cell_area();
        Volume::new(self.dem.heights().iter().sum::<f64>() * a)
    }

    /// Number of non-outlet nodes, which are the nodes that receive uplift (uniform uplift).
    #[must_use]
    pub fn uplifted_nodes(&self) -> usize {
        self.dem.outlets().iter().filter(|&&o| !o).count()
    }

    /// Uplift rate of every node (m s⁻¹): the field if set, else the uniform rate; outlets 0.
    #[must_use]
    pub fn uplift_rates(&self) -> Vec<f64> {
        let u = self.params.uplift.value();
        let base: Vec<f64> = match &self.uplift_field {
            Some(f) => f.clone(),
            None => vec![u; self.dem.heights().len()],
        };
        base.iter()
            .zip(self.dem.outlets())
            .map(|(&r, &o)| if o { 0.0 } else { r })
            .collect()
    }

    /// Advances the landscape by `dt`. Returns the sediment volume that left the outlets in
    /// this step (m³).
    ///
    /// # Errors
    /// Returns [`LandscapeError::InvalidParameter`] if `dt` is not positive and finite.
    ///
    /// Terms: PH-13-013, PH-13-014, PH-13-015
    pub fn step(&mut self, dt: Time) -> Result<Volume, LandscapeError> {
        let dt = dt.value();
        if !(dt.is_finite() && dt > 0.0) {
            return Err(LandscapeError::InvalidParameter(
                "dt must be positive and finite",
            ));
        }
        let (nx, ny) = (self.dem.nx(), self.dem.ny());
        let cell = self.dem.cell().value();
        let area = self.cell_area();
        let outlet = self.dem.outlets().to_vec();

        let net = route(self.dem.heights(), nx, ny, cell, &outlet);
        let law = erosion::StreamPower {
            k: self.params.erodibility,
            m: self.params.area_exponent_m,
            n: self.params.slope_exponent_n,
        };
        // Uplift is applied once per step, by the operator that is active: the implicit
        // erosion when it runs (so the outlet-adjacent slopes stay consistent), otherwise the
        // diffusion sub-steps (so the diffusion steady state is exact).
        let rates = self.uplift_rates();
        let zeros = vec![0.0; rates.len()];
        let erosion_on = self.params.erodibility > 0.0;
        let (uplift_erosion, uplift_diffusion): (Vec<f64>, &[f64]) = if erosion_on {
            (rates.iter().map(|r| r * dt).collect(), &zeros)
        } else {
            (zeros.clone(), &rates)
        };
        let eroded = fluvial_erosion(
            self.dem.heights_mut(),
            &net,
            &outlet,
            &uplift_erosion,
            dt,
            law,
        );
        let ls: Vec<f64> = match &self.transport_field {
            Some(f) => f.clone(),
            None => vec![self.params.transport_length.value(); eroded.len()],
        };
        let (deposit, out) = transport_and_deposit(&eroded, &net, &outlet, area, &ls);
        for (z, d) in self.dem.heights_mut().iter_mut().zip(&deposit) {
            *z += d;
        }
        let diffusive_out = hillslope_diffusion(
            self.dem.heights_mut(),
            (nx, ny),
            cell,
            &outlet,
            self.params.hillslope_diffusivity.value(),
            uplift_diffusion,
            dt,
        );
        let total_out = out + diffusive_out;
        self.elapsed += dt;
        self.outflow += total_out;
        Ok(Volume::new(total_out))
    }

    /// Advances by `steps` steps of length `dt`. Returns the total outflow of the run (m³).
    ///
    /// # Errors
    /// As [`Landscape::step`].
    ///
    /// Terms: PH-13-013
    pub fn run(&mut self, dt: Time, steps: usize) -> Result<Volume, LandscapeError> {
        let mut total = 0.0;
        for _ in 0..steps {
            total += self.step(dt)?.value();
        }
        Ok(Volume::new(total))
    }

    fn cell_area(&self) -> f64 {
        let c = self.dem.cell().value();
        c * c
    }
}
