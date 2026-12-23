//! Cloud charge separation by non-inductive collisions and conservative transport.
//!
//! The model follows the T1 tier of PH-09-024: graupel and ice crystals collide,
//! transferring a charge `Delta q(T)` that reverses sign at a parameterized
//! reversal temperature. The two species are then advected with different
//! vertical velocities (updraft minus their fall speeds), which separates the
//! charge in the column. Transport is a first-order upwind finite-volume scheme,
//! so the total charge changes only through boundary fluxes.
//!
//! Terms: PH-09-024

use core::fmt;

use echo_core::units::{Area, ElectricCharge, Length, Temperature, Time, Velocity, Volume};

use crate::us1976::NumberDensity;

use super::{
    ChargeDensity, Conductivity, ElectricField, ElectricPotential, Permittivity, ThunderstormError,
    finite, positive_temperature,
};

/// Collision kernel in cubic metres per second (m^3/s).
/// Terms: PH-09-024
pub type CollisionKernel = <Volume as core::ops::Div<Time>>::Output;

/// Charge transfer law `Delta q(T)` from ice to graupel per collision.
///
/// The law is linear around the reversal temperature and saturates at
/// `+-charge_scale`:
/// `Delta q(T) = charge_scale * clamp((T - T_rev) / temperature_scale, -1, 1)`.
/// Above `T_rev` graupel gains positive charge and ice gains negative charge;
/// below `T_rev` the signs reverse. The parameters are supplied by the caller
/// (laboratory coefficients are not adopted here).
///
/// Terms: PH-09-024
#[derive(Debug, Clone, PartialEq)]
pub struct ChargeTransferLaw {
    /// Temperature at which the transferred charge changes sign.
    pub reversal_temperature: Temperature,
    /// Temperature span over which the transfer grows from zero to saturation.
    pub temperature_scale: Temperature,
    /// Charge magnitude at saturation.
    pub charge_scale: ElectricCharge,
    /// Lowest temperature accepted by the parameterization (K).
    pub min_temperature: Temperature,
    /// Highest temperature accepted by the parameterization (K).
    pub max_temperature: Temperature,
}

impl ChargeTransferLaw {
    /// Builds a transfer law and validates its ranges.
    ///
    /// Terms: PH-09-024
    pub fn new(
        reversal_temperature: Temperature,
        temperature_scale: Temperature,
        charge_scale: ElectricCharge,
        min_temperature: Temperature,
        max_temperature: Temperature,
    ) -> Result<Self, ThunderstormError> {
        let rev = positive_temperature(reversal_temperature, "reversal temperature")?;
        positive_temperature(temperature_scale, "temperature scale")?;
        let q = finite(charge_scale.value(), "charge scale")?;
        if q <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "charge scale must be positive",
            ));
        }
        let t_min = positive_temperature(min_temperature, "min temperature")?;
        let t_max = positive_temperature(max_temperature, "max temperature")?;
        if t_min >= t_max {
            return Err(ThunderstormError::InvalidInput(
                "min temperature must be below max temperature",
            ));
        }
        if rev < t_min || rev > t_max {
            return Err(ThunderstormError::OutOfRange {
                name: "reversal temperature",
                value: rev,
                min: t_min,
                max: t_max,
            });
        }
        Ok(Self {
            reversal_temperature,
            temperature_scale,
            charge_scale,
            min_temperature,
            max_temperature,
        })
    }

    /// Charge transferred from an ice crystal to graupel in one collision at
    /// temperature `temperature`. Returns an error outside the declared
    /// temperature range of the parameterization.
    ///
    /// Terms: PH-09-024
    pub fn charge_transfer(
        &self,
        temperature: Temperature,
    ) -> Result<ElectricCharge, ThunderstormError> {
        let t = finite(temperature.value(), "temperature")?;
        let t_min = self.min_temperature.value();
        let t_max = self.max_temperature.value();
        if t < t_min || t > t_max {
            return Err(ThunderstormError::OutOfRange {
                name: "temperature",
                value: t,
                min: t_min,
                max: t_max,
            });
        }
        let x = ((t - self.reversal_temperature.value()) / self.temperature_scale.value())
            .clamp(-1.0, 1.0);
        Ok(ElectricCharge::new(self.charge_scale.value() * x))
    }
}

/// Charge relaxation time `tau = eps0 / sigma` for a uniform medium.
///
/// Terms: PH-09-024
pub fn relaxation_time(
    permittivity: Permittivity,
    conductivity: Conductivity,
) -> Result<Time, ThunderstormError> {
    let eps = finite(permittivity.value(), "permittivity")?;
    let sigma = finite(conductivity.value(), "conductivity")?;
    if eps <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "permittivity must be positive",
        ));
    }
    if sigma <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "conductivity must be positive",
        ));
    }
    Ok(Time::new(eps / sigma))
}

/// Breakdown field of air scaled by relative air density.
///
/// The breakdown field is proportional to gas density (Raizer, Gas Discharge
/// Physics, T1-tier approximation; the sea-level value is supplied by the caller).
/// `relative_air_density` is `rho / rho_0`; it must be positive and finite.
///
/// Terms: PH-09-025
pub fn breakdown_field(
    sea_level_field: ElectricField,
    relative_air_density: f64,
) -> Result<ElectricField, ThunderstormError> {
    let e0 = finite(sea_level_field.value(), "sea-level breakdown field")?;
    if e0 <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "sea-level breakdown field must be positive",
        ));
    }
    let ratio = finite(relative_air_density, "relative air density")?;
    if ratio <= 0.0 {
        return Err(ThunderstormError::OutOfRange {
            name: "relative air density",
            value: ratio,
            min: f64::MIN_POSITIVE,
            max: f64::INFINITY,
        });
    }
    Ok(ElectricField::new(e0 * ratio))
}

/// Boundary condition of the vertical charge column.
///
/// Terms: PH-09-024
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnBoundary {
    /// No charge crosses the top or bottom boundary.
    Closed,
    /// Charge may leave through the top or bottom; no charge enters.
    OpenOutflow,
}

/// Static configuration of a one-dimensional charge column.
///
/// Terms: PH-09-024
#[derive(Debug, Clone, PartialEq)]
pub struct ChargeColumnConfig {
    /// Cell height (m). All cells have the same height.
    pub cell_height: Length,
    /// Horizontal cross-sectional area of the column (m^2).
    pub area: Area,
    /// Vacuum permittivity (F/m).
    pub permittivity: Permittivity,
    /// Collision kernel (m^3/s).
    pub collision_kernel: CollisionKernel,
    /// Downward terminal fall speed of graupel (m/s).
    pub graupel_fall_speed: Velocity,
    /// Downward terminal fall speed of ice crystals (m/s).
    pub ice_fall_speed: Velocity,
    /// Boundary condition.
    pub boundary: ColumnBoundary,
}

/// One-dimensional charge column with graupel and ice species.
///
/// Arrays are ordered from the ground (index 0) upward. Charge densities are
/// cell averages in C/m^3.
///
/// Terms: PH-09-024
#[derive(Debug, Clone)]
pub struct ChargeColumn {
    config: ChargeColumnConfig,
    law: ChargeTransferLaw,
    rho_graupel: Vec<ChargeDensity>,
    rho_ice: Vec<ChargeDensity>,
    n_graupel: Vec<NumberDensity>,
    n_ice: Vec<NumberDensity>,
    temperature: Vec<Temperature>,
    updraft: Vec<Velocity>,
    lost_charge: ElectricCharge,
}

impl ChargeColumn {
    /// Creates a neutral column. All arrays must have the same length `>= 2`.
    ///
    /// Terms: PH-09-024
    pub fn new(
        config: ChargeColumnConfig,
        law: ChargeTransferLaw,
        temperature: Vec<Temperature>,
        updraft: Vec<Velocity>,
        n_graupel: Vec<NumberDensity>,
        n_ice: Vec<NumberDensity>,
    ) -> Result<Self, ThunderstormError> {
        let dz = finite(config.cell_height.value(), "cell height")?;
        if dz <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "cell height must be positive",
            ));
        }
        let area = finite(config.area.value(), "area")?;
        if area <= 0.0 {
            return Err(ThunderstormError::InvalidInput("area must be positive"));
        }
        let eps = finite(config.permittivity.value(), "permittivity")?;
        if eps <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "permittivity must be positive",
            ));
        }
        let kernel = finite(config.collision_kernel.value(), "collision kernel")?;
        if kernel < 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "collision kernel must be non-negative",
            ));
        }
        let n = temperature.len();
        if n < 2 {
            return Err(ThunderstormError::Degenerate(
                "charge column needs at least 2 cells",
            ));
        }
        if updraft.len() != n || n_graupel.len() != n || n_ice.len() != n {
            return Err(ThunderstormError::Degenerate(
                "charge column array lengths differ",
            ));
        }
        for t in &temperature {
            positive_temperature(*t, "temperature")?;
            if t.value() < law.min_temperature.value() || t.value() > law.max_temperature.value() {
                return Err(ThunderstormError::OutOfRange {
                    name: "temperature",
                    value: t.value(),
                    min: law.min_temperature.value(),
                    max: law.max_temperature.value(),
                });
            }
        }
        for u in &updraft {
            finite(u.value(), "updraft")?;
        }
        for ng in &n_graupel {
            let v = finite(ng.value(), "graupel number density")?;
            if v < 0.0 {
                return Err(ThunderstormError::InvalidInput(
                    "number density must be non-negative",
                ));
            }
        }
        for ni in &n_ice {
            let v = finite(ni.value(), "ice number density")?;
            if v < 0.0 {
                return Err(ThunderstormError::InvalidInput(
                    "number density must be non-negative",
                ));
            }
        }
        for v in [config.graupel_fall_speed, config.ice_fall_speed] {
            let x = finite(v.value(), "fall speed")?;
            if x < 0.0 {
                return Err(ThunderstormError::InvalidInput(
                    "fall speed must be non-negative",
                ));
            }
        }
        Ok(Self {
            config,
            law,
            rho_graupel: vec![ChargeDensity::new(0.0); n],
            rho_ice: vec![ChargeDensity::new(0.0); n],
            n_graupel,
            n_ice,
            temperature,
            updraft,
            lost_charge: ElectricCharge::new(0.0),
        })
    }

    /// Number of cells.
    /// Terms: PH-09-024
    pub fn len(&self) -> usize {
        self.rho_graupel.len()
    }

    /// Returns true when the column has no cells (never in normal use).
    /// Terms: PH-09-024
    pub fn is_empty(&self) -> bool {
        self.rho_graupel.is_empty()
    }

    /// Graupel charge density in each cell.
    /// Terms: PH-09-024
    pub fn graupel_charge_density(&self) -> &[ChargeDensity] {
        &self.rho_graupel
    }

    /// Ice charge density in each cell.
    /// Terms: PH-09-024
    pub fn ice_charge_density(&self) -> &[ChargeDensity] {
        &self.rho_ice
    }

    /// Net charge density in each cell (graupel + ice).
    /// Terms: PH-09-024
    pub fn net_charge_density(&self) -> Vec<ChargeDensity> {
        self.rho_graupel
            .iter()
            .zip(&self.rho_ice)
            .map(|(g, i)| ChargeDensity::new(g.value() + i.value()))
            .collect()
    }

    /// Cumulative signed charge that left the column through its boundaries.
    /// Terms: PH-09-024
    pub fn lost_charge(&self) -> ElectricCharge {
        self.lost_charge
    }

    /// Total charge currently inside the column (C).
    /// Terms: PH-09-024
    pub fn total_charge(&self) -> ElectricCharge {
        let sum: f64 = self
            .rho_graupel
            .iter()
            .zip(&self.rho_ice)
            .map(|(g, i)| g.value() + i.value())
            .sum();
        ElectricCharge::new(sum * self.config.cell_height.value() * self.config.area.value())
    }

    /// Advances charging and upwind advection by `dt`.
    ///
    /// The explicit scheme requires `max(|u|) dt / dz <= 1`; larger steps return
    /// [`ThunderstormError::OutOfRange`]. Charging transfers charge between the
    /// two species in the same cell and therefore conserves the local total.
    /// Advection is updated in flux form; the returned value is the signed
    /// charge that left through the boundaries during the step (positive out).
    ///
    /// Terms: PH-09-024
    pub fn step(&mut self, dt: Time) -> Result<ElectricCharge, ThunderstormError> {
        let dt_s = finite(dt.value(), "time step")?;
        if dt_s <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "time step must be positive",
            ));
        }
        let n = self.len();
        let dz = self.config.cell_height.value();
        let area = self.config.area.value();
        let kernel = self.config.collision_kernel.value();

        let mut u_g = Vec::with_capacity(n);
        let mut u_i = Vec::with_capacity(n);
        let mut max_speed = 0.0_f64;
        for idx in 0..n {
            let ug = self.updraft[idx].value() - self.config.graupel_fall_speed.value();
            let ui = self.updraft[idx].value() - self.config.ice_fall_speed.value();
            max_speed = max_speed.max(ug.abs()).max(ui.abs());
            u_g.push(ug);
            u_i.push(ui);
        }
        let cfl = max_speed * dt_s / dz;
        if cfl > 1.0 {
            return Err(ThunderstormError::OutOfRange {
                name: "CFL number",
                value: cfl,
                min: 0.0,
                max: 1.0,
            });
        }

        // Non-inductive charging at each cell.
        for idx in 0..n {
            let dq = self.law.charge_transfer(self.temperature[idx])?.value();
            let ng = self.n_graupel[idx].value();
            let ni = self.n_ice[idx].value();
            let transferred = ng * ni * kernel * dq * dt_s;
            self.rho_graupel[idx] = ChargeDensity::new(self.rho_graupel[idx].value() + transferred);
            self.rho_ice[idx] = ChargeDensity::new(self.rho_ice[idx].value() - transferred);
        }

        // Conservative upwind advection for both species.
        let lost_g = advect_upwind(
            &mut self.rho_graupel,
            &u_g,
            dt_s,
            dz,
            area,
            self.config.boundary,
        );
        let lost_i = advect_upwind(
            &mut self.rho_ice,
            &u_i,
            dt_s,
            dz,
            area,
            self.config.boundary,
        );
        let lost = lost_g + lost_i;
        self.lost_charge = ElectricCharge::new(self.lost_charge.value() + lost);
        Ok(ElectricCharge::new(lost))
    }

    /// Computes vertical electric fields at the `n + 1` cell faces by integrating
    /// Gauss's law upward from `e_bottom`.
    ///
    /// `E_{k+1} = E_k + rho_k dz / eps0`. The returned vector includes both
    /// boundaries.
    ///
    /// Terms: PH-09-024
    pub fn gauss_face_fields(
        &self,
        e_bottom: ElectricField,
    ) -> Result<Vec<ElectricField>, ThunderstormError> {
        let e0 = finite(e_bottom.value(), "bottom electric field")?;
        let dz = self.config.cell_height.value();
        let eps = self.config.permittivity.value();
        let n = self.len();
        let mut fields = Vec::with_capacity(n + 1);
        fields.push(ElectricField::new(e0));
        let mut e = e0;
        for idx in 0..n {
            let rho = self.rho_graupel[idx].value() + self.rho_ice[idx].value();
            e += rho * dz / eps;
            fields.push(ElectricField::new(e));
        }
        Ok(fields)
    }

    /// Ground potential at the bottom boundary, for use with
    /// [`crate::thunderstorm::electrostatics`] (always zero in this model).
    /// Terms: PH-09-024
    pub fn ground_potential() -> ElectricPotential {
        ElectricPotential::new(0.0)
    }
}

impl fmt::Display for ChargeColumn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ChargeColumn(cells={}, Q={} C, lost={} C)",
            self.len(),
            self.total_charge().value(),
            self.lost_charge.value()
        )
    }
}

/// First-order upwind advection in flux form. Returns signed outward charge.
fn advect_upwind(
    rho: &mut [ChargeDensity],
    velocity: &[f64],
    dt: f64,
    dz: f64,
    area: f64,
    boundary: ColumnBoundary,
) -> f64 {
    let n = rho.len();
    let mut fluxes = vec![0.0_f64; n + 1]; // face k between k-1 and k; 0 bottom, n top
    for face in 1..n {
        let u = 0.5 * (velocity[face - 1] + velocity[face]);
        let rho_up = if u >= 0.0 {
            rho[face - 1].value()
        } else {
            rho[face].value()
        };
        fluxes[face] = u * rho_up;
    }
    match boundary {
        ColumnBoundary::Closed => {
            fluxes[0] = 0.0;
            fluxes[n] = 0.0;
        }
        ColumnBoundary::OpenOutflow => {
            // Bottom outward normal is -z: charge leaves only when u < 0.
            let u_bottom = velocity[0];
            fluxes[0] = if u_bottom < 0.0 {
                u_bottom * rho[0].value()
            } else {
                0.0
            };
            // Top outward normal is +z: charge leaves only when u > 0.
            let u_top = velocity[n - 1];
            fluxes[n] = if u_top > 0.0 {
                u_top * rho[n - 1].value()
            } else {
                0.0
            };
        }
    }
    for i in 0..n {
        let old = rho[i].value();
        rho[i] = ChargeDensity::new(old - dt / dz * (fluxes[i + 1] - fluxes[i]));
    }
    // Outward flux integrated over area and time (signed positive out).
    // At bottom flux is upward signed; outward is -fluxes[0]; at top outward is +fluxes[n].
    (fluxes[n] - fluxes[0]) * area * dt
}
