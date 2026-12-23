//! Terminal fall speeds from the drag force balance.
//!
//! A particle of mass `m` and cross-sectional area `A` falling at terminal
//! speed `v` in air of density `rho_a` satisfies
//!
//! ```text
//! m g = 0.5 rho_a C_D(Re) A v^2,    Re = rho_a v D / mu,
//! ```
//!
//! where `D` is the characteristic diameter, `mu` the dynamic viscosity and
//! `C_D` a caller-supplied drag correlation valid on a stated Reynolds-number
//! interval. Air buoyancy is neglected (documented limitation; it is below
//! 0.2 % for ice in air). The root is found by bisection on the monotone
//! positive branch inside the correlation's validity interval; a solution
//! outside the interval is an error, never a silent extrapolation.
//!
//! The built-in spherical drag curve is the piecewise approximation
//! `C_D = (24/Re)(1 + 0.15 Re^0.687)` for `0.01 <= Re <= 1000` and `C_D = 0.44`
//! for `1000 < Re <= 2e5`. This is the standard Schiller–Naumann form plus the
//! Newton-regime constant, quoted here as an approximation for the visible
//! fall regime; the original papers were not opened for this implementation
//! (unverified coefficients, but all fall outside the accepted checks are
//! rejected by the range check).
//!
//! Terms: PH-09-017, PH-09-046, PH-09-047

use core::f64::consts::PI;

use echo_core::units::{Acceleration, Area, Density, Dimensionless, Length, Mass, Velocity};

use crate::ice::error::{IceError, IceResult, nonnegative, positive};
use crate::ice::units::DynamicViscosity;

/// Valid Reynolds-number interval and drag coefficient function.
///
/// Terms: PH-09-046
pub struct DragLaw<'a> {
    /// Smallest Reynolds number where the correlation is valid.
    pub re_min: Dimensionless,
    /// Largest Reynolds number where the correlation is valid.
    pub re_max: Dimensionless,
    /// Drag coefficient `C_D(Re)`. It must return a positive finite value.
    pub coefficient: &'a dyn Fn(Dimensionless) -> Dimensionless,
}

impl<'a> DragLaw<'a> {
    /// Creates a drag law for `[re_min, re_max]`.
    ///
    /// Terms: PH-09-046
    pub fn new(
        re_min: Dimensionless,
        re_max: Dimensionless,
        coefficient: &'a dyn Fn(Dimensionless) -> Dimensionless,
    ) -> IceResult<Self> {
        let lo = nonnegative(re_min.value(), "re_min")?;
        let hi = positive(re_max.value(), "re_max")?;
        if hi <= lo {
            return Err(IceError::InvalidArgument("re_range"));
        }
        Ok(Self {
            re_min: Dimensionless::new(lo),
            re_max: Dimensionless::new(hi),
            coefficient,
        })
    }
}

fn sphere_cd_value(re: f64) -> f64 {
    if re <= 1000.0 {
        24.0 / re * (1.0 + 0.15 * re.powf(0.687))
    } else {
        0.44
    }
}

fn sphere_cd(re: Dimensionless) -> Dimensionless {
    Dimensionless::new(sphere_cd_value(re.value()))
}

const SPHERE_CD_FN: fn(Dimensionless) -> Dimensionless = sphere_cd;

/// Built-in spherical drag law valid for `0.01 <= Re <= 2e5`.
///
/// The coefficients are an approximate standard drag curve (unverified against
/// the original literature, see the module note). Queries outside the range
/// return [`IceError::ReynoldsOutOfRange`].
///
/// Terms: PH-09-046
pub fn sphere_drag_law() -> DragLaw<'static> {
    DragLaw {
        re_min: Dimensionless::new(0.01),
        re_max: Dimensionless::new(2.0e5),
        coefficient: &SPHERE_CD_FN,
    }
}

/// Returns the built-in spherical drag coefficient at `reynolds` with a range
/// check `0.01 <= Re <= 2e5`.
///
/// Terms: PH-09-046
pub fn sphere_drag_coefficient(reynolds: Dimensionless) -> IceResult<Dimensionless> {
    let re = positive(reynolds.value(), "reynolds")?;
    let law = sphere_drag_law();
    let lo = law.re_min.value();
    let hi = law.re_max.value();
    if !(lo..=hi).contains(&re) {
        return Err(IceError::ReynoldsOutOfRange {
            reynolds: re,
            min: lo,
            max: hi,
        });
    }
    Ok(Dimensionless::new(sphere_cd_value(re)))
}

/// Terminal velocity from the drag force balance with a caller-supplied drag
/// law.
///
/// `characteristic_diameter` is the length used in `Re = rho_a v D / mu`
/// (the sphere diameter for a spherical particle); `cross_section` is the
/// projected area used in the drag force. `mass == 0` returns zero velocity.
/// If the force balance has no root in the drag law's Reynolds interval, the
/// error reports the nearest interval endpoint as `reynolds`.
///
/// Terms: PH-09-017, PH-09-046, PH-09-047
pub fn terminal_velocity(
    mass: Mass,
    cross_section: Area,
    characteristic_diameter: Length,
    air_density: Density,
    dynamic_viscosity: DynamicViscosity,
    gravity: Acceleration,
    drag: &DragLaw<'_>,
) -> IceResult<Velocity> {
    let m = nonnegative(mass.value(), "mass")?;
    let area = positive(cross_section.value(), "cross_section")?;
    let diameter = positive(characteristic_diameter.value(), "characteristic_diameter")?;
    let rho = positive(air_density.value(), "air_density")?;
    let mu = positive(dynamic_viscosity.value(), "dynamic_viscosity")?;
    let g = positive(gravity.value(), "gravity")?;
    let re_min = nonnegative(drag.re_min.value(), "re_min")?;
    let re_max = positive(drag.re_max.value(), "re_max")?;
    if re_max <= re_min {
        return Err(IceError::InvalidArgument("re_range"));
    }
    if m == 0.0 {
        return Ok(Velocity::new(0.0));
    }

    let coefficient = |re: f64| -> IceResult<f64> {
        let cd = (drag.coefficient)(Dimensionless::new(re)).value();
        if cd.is_finite() && cd > 0.0 {
            Ok(cd)
        } else {
            Err(IceError::InvalidArgument("drag_coefficient"))
        }
    };

    let residual = |v: f64| -> IceResult<f64> {
        let re = rho * v * diameter / mu;
        let cd = coefficient(re)?;
        let drag_force = 0.5 * rho * cd * area * v * v;
        Ok(drag_force - m * g)
    };

    let v_to_re = |v: f64| rho * v * diameter / mu;
    let re_to_v = |re: f64| re * mu / (rho * diameter);
    let v_lo = re_to_v(re_min);
    let v_hi = re_to_v(re_max);
    let f_lo = residual(v_lo.max(f64::MIN_POSITIVE))?;
    if f_lo > 0.0 {
        return Err(IceError::ReynoldsOutOfRange {
            reynolds: re_min,
            min: re_min,
            max: re_max,
        });
    }
    let f_hi = residual(v_hi)?;
    if f_hi < 0.0 {
        return Err(IceError::ReynoldsOutOfRange {
            reynolds: re_max,
            min: re_min,
            max: re_max,
        });
    }
    if f_hi == 0.0 {
        return Ok(Velocity::new(v_hi));
    }
    if f_lo == 0.0 {
        return Ok(Velocity::new(v_lo));
    }

    let mut lo = v_lo;
    let mut hi = v_hi;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let f_mid = residual(mid)?;
        if f_mid == 0.0 {
            lo = mid;
            hi = mid;
            break;
        }
        if f_mid < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1.0e-14 * mid.max(1.0) {
            break;
        }
    }
    let v = 0.5 * (lo + hi);
    let re = v_to_re(v);
    if !(re_min..=re_max).contains(&re) {
        return Err(IceError::ReynoldsOutOfRange {
            reynolds: re,
            min: re_min,
            max: re_max,
        });
    }
    Ok(Velocity::new(v))
}

/// Terminal velocity of a spherical particle using the built-in spherical drag
/// law. `density` is the bulk particle density (kg m^-3) and `diameter` its
/// diameter.
///
/// Terms: PH-09-017, PH-09-046
pub fn terminal_velocity_sphere(
    diameter: Length,
    density: Density,
    air_density: Density,
    dynamic_viscosity: DynamicViscosity,
    gravity: Acceleration,
) -> IceResult<Velocity> {
    let d = positive(diameter.value(), "diameter")?;
    let rho_p = positive(density.value(), "density")?;
    let mass = Mass::new(PI / 6.0 * rho_p * d * d * d);
    let area = Area::new(PI / 4.0 * d * d);
    let law = sphere_drag_law();
    terminal_velocity(
        mass,
        area,
        Length::new(d),
        air_density,
        dynamic_viscosity,
        gravity,
        &law,
    )
}

/// Terminal velocity of a hailstone modelled as a sphere with the built-in
/// drag curve. `diameter` is the hail diameter and `density` the bulk hail
/// density (dry/wet hail densities differ; the caller chooses the value).
///
/// Terms: PH-09-046
pub fn hail_terminal_velocity(
    diameter: Length,
    density: Density,
    air_density: Density,
    dynamic_viscosity: DynamicViscosity,
    gravity: Acceleration,
) -> IceResult<Velocity> {
    terminal_velocity_sphere(diameter, density, air_density, dynamic_viscosity, gravity)
}

/// Terminal velocity of a snowflake or rimed ice particle with arbitrary mass,
/// projected area and characteristic diameter, using the built-in spherical
/// drag curve as a first approximation.
///
/// The caller can pass a shape-specific [`DragLaw`] to [`terminal_velocity`]
/// for a more faithful non-spherical drag correlation.
///
/// Terms: PH-09-017, PH-09-047
pub fn snowflake_terminal_velocity(
    mass: Mass,
    cross_section: Area,
    characteristic_diameter: Length,
    air_density: Density,
    dynamic_viscosity: DynamicViscosity,
    gravity: Acceleration,
) -> IceResult<Velocity> {
    let law = sphere_drag_law();
    terminal_velocity(
        mass,
        cross_section,
        characteristic_diameter,
        air_density,
        dynamic_viscosity,
        gravity,
        &law,
    )
}
