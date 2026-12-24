//! Upper atmosphere and atmospheric chemistry: contrails, photochemical smog, acid rain,
//! the ozone layer, noctilucent clouds, transient luminous events and airglow.
//!
//! Terms: PH-09-055, PH-09-058, PH-09-059, PH-09-060, PH-09-062, PH-09-063,
//! PH-09-064

use core::f64::consts::PI;
use std::fmt;

use echo_core::units::{Frequency, Pressure, Temperature, Time, Velocity};

/// Errors of the upper-atmosphere and chemistry models.
#[derive(Debug, Clone, PartialEq)]
pub enum UpperError {
    /// A quantity must be positive.
    NonPositive {
        /// Name of the quantity.
        quantity: &'static str,
    },
    /// A quantity is outside the model's domain.
    OutOfRange {
        /// Name of the quantity.
        quantity: &'static str,
        /// Explanation.
        detail: &'static str,
    },
}

impl fmt::Display for UpperError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositive { quantity } => write!(f, "{quantity} must be positive"),
            Self::OutOfRange { quantity, detail } => {
                write!(f, "{quantity} is out of range: {detail}")
            }
        }
    }
}

impl std::error::Error for UpperError {}

fn positive(x: f64, quantity: &'static str) -> Result<f64, UpperError> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(UpperError::NonPositive { quantity })
    }
}

/// Boltzmann constant (J K^-1), exact SI 2019.
pub const K_B: f64 = 1.380_649e-23;
/// Planck constant times speed of light divided by elementary charge (eV nm).
pub const HC_EV_NM: f64 = 1_239.841_984;
/// Molar mass of water (kg mol^-1), IUPAC, unverified.
const M_WATER_MOLAR: f64 = 0.018_015_28;
/// Avogadro constant (mol^-1), exact SI 2019.
const N_A: f64 = 6.022_140_76e23;
/// Molecular mass of water (kg).
const M_WATER: f64 = M_WATER_MOLAR / N_A;

/// Saturation vapour pressure over ice (Pa), Murphy & Koop (2005) equation as printed in
/// the card PH-09-055 (coefficients unverified against the paper).
///
/// `ln e_i = 9.550426 - 5723.265/T + 3.53068 ln T - 0.00728332 T`.
///
/// Terms: PH-09-055, PH-09-062
pub fn ice_saturation_pressure(temperature: Temperature) -> Result<Pressure, UpperError> {
    let t = positive(temperature.value(), "temperature")?;
    let ln_e = 9.550_426 - 5723.265 / t + 3.530_68 * t.ln() - 0.007_283_32 * t;
    Ok(Pressure::new(ln_e.exp()))
}

/// Saturation vapour pressure over liquid water (Pa), Murphy & Koop (2005) form
/// (unverified against the paper).
///
/// Terms: PH-09-055, PH-09-058
pub fn water_saturation_pressure(temperature: Temperature) -> Result<Pressure, UpperError> {
    let t = positive(temperature.value(), "temperature")?;
    let base = 54.842_763 - 6763.22 / t - 4.210 * t.ln() + 0.000_367 * t;
    let extra = 53.878 - 1331.22 / t - 9.445_23 * t.ln() + 0.014_025 * t;
    let ln_e = base + (0.0415 * (t - 218.8)).tanh() * extra;
    Ok(Pressure::new(ln_e.exp()))
}

/// Derivative `de_w/dT` (Pa K^-1) of the liquid-water saturation curve, by a central
/// difference with a 1e-3 K step.
///
/// Terms: PH-09-055
pub fn water_saturation_slope(temperature: Temperature) -> Result<f64, UpperError> {
    let t = positive(temperature.value(), "temperature")?;
    let h = 1.0e-3;
    let hi = water_saturation_pressure(Temperature::new(t + h))?.value();
    let lo = water_saturation_pressure(Temperature::new(t - h))?.value();
    Ok((hi - lo) / (2.0 * h))
}

/// Schmidt–Appleman mixing-line slope `G = EI cp p / (eps Q (1 - eta))` in Pa K^-1.
///
/// Terms: PH-09-055
#[allow(clippy::too_many_arguments)]
pub fn contrail_mixing_slope(
    emission_index: f64,
    cp_air: f64,
    pressure: Pressure,
    epsilon: f64,
    heat_of_combustion: f64,
    propulsion_efficiency: f64,
) -> Result<f64, UpperError> {
    let ei = positive(emission_index, "emission_index")?;
    let cp = positive(cp_air, "cp_air")?;
    let p = positive(pressure.value(), "pressure")?;
    let eps = positive(epsilon, "epsilon")?;
    let q = positive(heat_of_combustion, "heat_of_combustion")?;
    if !(0.0..1.0).contains(&propulsion_efficiency) {
        return Err(UpperError::OutOfRange {
            quantity: "propulsion_efficiency",
            detail: "must be in [0, 1)",
        });
    }
    Ok(ei * cp * p / (eps * q * (1.0 - propulsion_efficiency)))
}

/// Tangency temperature `T*` where `de_w/dT = G` (bisection on the convex saturation
/// curve), in kelvin.
///
/// Terms: PH-09-055
pub fn contrail_tangency_temperature(slope: f64) -> Result<Temperature, UpperError> {
    let g = positive(slope, "slope")?;
    let mut a = 180.0_f64;
    let mut b = 320.0_f64;
    if water_saturation_slope(Temperature::new(a))? > g
        || water_saturation_slope(Temperature::new(b))? < g
    {
        return Err(UpperError::OutOfRange {
            quantity: "slope",
            detail: "outside the liquid saturation slope range 180-320 K",
        });
    }
    for _ in 0..80 {
        let m = 0.5 * (a + b);
        if water_saturation_slope(Temperature::new(m))? < g {
            a = m;
        } else {
            b = m;
        }
    }
    Ok(Temperature::new(0.5 * (a + b)))
}

/// Critical ambient temperature (K) below which the mixing line touches the liquid
/// saturation curve:
/// `T_amb = T* - (e_w(T*) - e_amb) / G`.
///
/// Never above the tangency temperature `T*`: warmer air lies on the part of the saturation curve
/// that is steeper than the mixing line, which then does not touch it.
///
/// Terms: PH-09-055
pub fn contrail_threshold_temperature(
    ambient_vapor_pressure: Pressure,
    slope: f64,
) -> Result<Temperature, UpperError> {
    let e_amb = positive(ambient_vapor_pressure.value(), "ambient_vapor_pressure")?;
    let g = positive(slope, "slope")?;
    let t_star = contrail_tangency_temperature(g)?;
    let e_star = water_saturation_pressure(t_star)?.value();
    Ok(Temperature::new(
        t_star.value() - ((e_star - e_amb) / g).max(0.0),
    ))
}

/// Whether a contrail forms: ambient temperature is below the Schmidt–Appleman threshold.
///
/// Terms: PH-09-055
#[must_use]
pub fn contrail_forms(
    ambient_temperature: Temperature,
    threshold_temperature: Temperature,
) -> bool {
    ambient_temperature.value() <= threshold_temperature.value()
}

/// Whether a contrail persists: ambient air is ice-supersaturated (`e >= e_i(T)`).
///
/// Terms: PH-09-055
pub fn contrail_persists(
    ambient_temperature: Temperature,
    ambient_vapor_pressure: Pressure,
) -> Result<bool, UpperError> {
    let e_i = ice_saturation_pressure(ambient_temperature)?.value();
    Ok(ambient_vapor_pressure.value() >= e_i)
}

// ---------------------------------------------------------------------------
// PH-09-058 smog and PH-09-059 acid rain
// ---------------------------------------------------------------------------

/// Photostationary ozone by the Leighton relation `[O3] = J_NO2 [NO2] / (k1 [NO])`.
/// All concentrations are number densities (m^-3); `k1` is m^3 molecule^-1 s^-1 and
/// `j_no2` is s^-1. Returns an error at zero NO because the relation diverges.
///
/// Terms: PH-09-058
pub fn leighton_ozone(j_no2: f64, k1: f64, no2: f64, no: f64) -> Result<f64, UpperError> {
    let j = positive(j_no2, "j_no2")?;
    let k = positive(k1, "k1")?;
    let no2 = positive(no2, "no2")?;
    let no = positive(no, "no")?;
    Ok(j * no2 / (k * no))
}

/// State of the reduced NOx–O3 photostationary chemistry (number densities, m^-3).
///
/// Terms: PH-09-058
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmogState {
    /// NO number density.
    pub no: f64,
    /// NO2 number density.
    pub no2: f64,
    /// O3 number density.
    pub o3: f64,
}

/// Time derivatives of the reduced photostationary chemistry (m^-3 s^-1).
///
/// R1: NO2 + hv -> NO + O3 (rate `j_no2`); R3: NO + O3 -> NO2 + O2 (`k1`).
///
/// Terms: PH-09-058
#[must_use]
pub fn smog_derivative(state: SmogState, j_no2: f64, k1_m3: f64) -> (f64, f64, f64) {
    let photolysis = j_no2 * state.no2;
    let recombine = k1_m3 * state.no * state.o3;
    let net = photolysis - recombine;
    (net, -net, net)
}

/// One RK4 step of the smog chemistry.
///
/// Terms: PH-09-058
pub fn smog_step(
    state: SmogState,
    j_no2: f64,
    k1_m3: f64,
    dt: f64,
) -> Result<SmogState, UpperError> {
    let h = positive(dt, "dt")?;
    let d1 = smog_derivative(state, j_no2, k1_m3);
    let s2 = SmogState {
        no: state.no + 0.5 * h * d1.0,
        no2: state.no2 + 0.5 * h * d1.1,
        o3: state.o3 + 0.5 * h * d1.2,
    };
    let d2 = smog_derivative(s2, j_no2, k1_m3);
    let s3 = SmogState {
        no: state.no + 0.5 * h * d2.0,
        no2: state.no2 + 0.5 * h * d2.1,
        o3: state.o3 + 0.5 * h * d2.2,
    };
    let d3 = smog_derivative(s3, j_no2, k1_m3);
    let s4 = SmogState {
        no: state.no + h * d3.0,
        no2: state.no2 + h * d3.1,
        o3: state.o3 + h * d3.2,
    };
    let d4 = smog_derivative(s4, j_no2, k1_m3);
    let no = state.no + h / 6.0 * (d1.0 + 2.0 * d2.0 + 2.0 * d3.0 + d4.0);
    let no2 = state.no2 + h / 6.0 * (d1.1 + 2.0 * d2.1 + 2.0 * d3.1 + d4.1);
    let o3 = state.o3 + h / 6.0 * (d1.2 + 2.0 * d2.2 + 2.0 * d3.2 + d4.2);
    if !(no.is_finite() && no2.is_finite() && o3.is_finite()) {
        return Err(UpperError::OutOfRange {
            quantity: "smog state",
            detail: "non-finite",
        });
    }
    Ok(SmogState { no, no2, o3 })
}

/// Hydrogen ion concentration (mol L^-1) for pure CO2–water:
/// `[H+] = sqrt(K_a1 K_H p_CO2)`.
///
/// Terms: PH-09-059
pub fn acid_carbon_hydrogen(p_co2_atm: f64, henry: f64, ka1: f64) -> Result<f64, UpperError> {
    let p = positive(p_co2_atm, "p_co2_atm")?;
    let kh = positive(henry, "henry")?;
    let k1 = positive(ka1, "ka1")?;
    Ok((k1 * kh * p).sqrt())
}

/// Hydrogen ion concentration (mol L^-1) with strong acids from the charge balance
/// `[H+] = K_a1 K_H p_CO2 / [H+] + 2[SO4^2-] + [NO3^-]` (positive root of a quadratic).
/// `sulfate` and `nitrate` are mol L^-1.
///
/// Terms: PH-09-059
pub fn acid_strong_hydrogen(
    p_co2_atm: f64,
    henry: f64,
    ka1: f64,
    sulfate: f64,
    nitrate: f64,
) -> Result<f64, UpperError> {
    let c_co2 = {
        let p = positive(p_co2_atm, "p_co2_atm")?;
        let kh = positive(henry, "henry")?;
        let k1 = positive(ka1, "ka1")?;
        k1 * kh * p
    };
    if sulfate < 0.0 || nitrate < 0.0 || !sulfate.is_finite() || !nitrate.is_finite() {
        return Err(UpperError::OutOfRange {
            quantity: "strong acid concentration",
            detail: "must be finite and non-negative",
        });
    }
    let b = 2.0 * sulfate + nitrate;
    Ok(0.5 * (b + (b * b + 4.0 * c_co2).sqrt()))
}

/// Full carbonic-acid equilibrium including water autoionization and the second
/// carbonate dissociation, solved by bisection on the charge balance:
/// `[H+] = Kw/[H+] + [HCO3-] + 2[CO3^2-] + 2[SO4^2-] + [NO3^-]`.
///
/// Terms: PH-09-059
#[allow(clippy::too_many_arguments)]
pub fn acid_full_hydrogen(
    p_co2_atm: f64,
    henry: f64,
    ka1: f64,
    ka2: f64,
    kw: f64,
    sulfate: f64,
    nitrate: f64,
) -> Result<f64, UpperError> {
    let p = positive(p_co2_atm, "p_co2_atm")?;
    let kh = positive(henry, "henry")?;
    let k1 = positive(ka1, "ka1")?;
    let k2 = positive(ka2, "ka2")?;
    let kwv = positive(kw, "kw")?;
    let c_co2 = kh * p;
    let strong = 2.0 * sulfate + nitrate;
    let charge = |h: f64| -> f64 {
        let hco3 = k1 * c_co2 / h;
        let co3 = k1 * k2 * c_co2 / (h * h);
        h - (kwv / h + hco3 + 2.0 * co3 + strong)
    };
    let mut lo = 1.0e-14_f64;
    let mut hi = 1.0_f64;
    if charge(lo) >= 0.0 {
        return Ok(lo);
    }
    if charge(hi) <= 0.0 {
        return Err(UpperError::OutOfRange {
            quantity: "pH",
            detail: "outside [0, 14]",
        });
    }
    for _ in 0..120 {
        let m = 0.5 * (lo + hi);
        if charge(m) > 0.0 {
            hi = m;
        } else {
            lo = m;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// pH from hydrogen ion concentration (mol L^-1).
///
/// Terms: PH-09-059
#[must_use]
pub fn ph_from_hydrogen(h: f64) -> f64 {
    -h.log10()
}

// ---------------------------------------------------------------------------
// PH-09-060 Chapman ozone
// ---------------------------------------------------------------------------

/// Molecules per square metre in one Dobson unit (`2.687e20 m^-2`, from
/// 1 DU = 2.687e16 molecule cm^-2; card PH-09-060).
pub const MOLECULES_PER_M2_PER_DU: f64 = 2.687e20;

/// One layer of the reduced Chapman + chlorine-catalytic column model.
///
/// Terms: PH-09-060
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OzoneLayer {
    /// Geometric height (m).
    pub altitude_m: f64,
    /// O3 number density (m^-3).
    pub o3: f64,
    /// O(3P) number density (m^-3).
    pub o: f64,
    /// Catalytic Cl cycle rate (cycles m^-3 s^-1).
    pub cl_cycle: f64,
    /// O2 photolysis rate J2 (s^-1).
    pub j2: f64,
    /// O3 photolysis rate J3 (s^-1).
    pub j3: f64,
}

/// Reduced vertical ozone profile.
///
/// Terms: PH-09-060
#[derive(Debug, Clone, PartialEq)]
pub struct OzoneColumn {
    /// Layers from the ground upward.
    pub layers: Vec<OzoneLayer>,
    /// Total ozone column in Dobson units.
    pub column_du: f64,
    /// Altitude of maximum O3 number density (m).
    pub peak_altitude_m: f64,
}

const OZONE_AIR_DENSITY_SEA: f64 = 2.687e25;
const OZONE_SCALE_HEIGHT_M: f64 = 6500.0;
const OZONE_K2: f64 = 6.0e-46;
const OZONE_K4: f64 = 8.0e-21;
const OZONE_KA_CL: f64 = 1.2e-17;
const OZONE_KB_CL: f64 = 3.0e-17;
const OZONE_J2_TOP: f64 = 1.0e-8;
const OZONE_J2_CENTRE_M: f64 = 32_000.0;
const OZONE_J2_WIDTH_M: f64 = 5000.0;
const OZONE_J3_TOP: f64 = 2.0e-2;
const OZONE_CL_MIXING_RATIO: f64 = 3.0e-10;

/// Air number density in the reduced column (m^-3): exponential scale height 6.5 km.
///
/// Terms: PH-09-060, PH-09-064
#[must_use]
pub fn exponential_air_density(altitude_m: f64) -> f64 {
    OZONE_AIR_DENSITY_SEA * (-altitude_m.max(0.0) / OZONE_SCALE_HEIGHT_M).exp()
}

/// Solve the steady Chapman + chlorine cycle layer for (O, O3).
fn ozone_layer_solve(j2: f64, j3: f64, n_o2: f64, n_air: f64, cl_y: f64) -> (f64, f64, f64) {
    if j2 <= 0.0 || j3 <= 0.0 || n_o2 <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let production = j2 * n_o2;
    let a = OZONE_K2 * n_o2 * n_air;
    if cl_y <= 0.0 {
        let b = -j2;
        let c = -j3 * production / OZONE_K4;
        let disc = (b * b - 4.0 * a * c).max(0.0);
        let o = (-b + disc.sqrt()) / (2.0 * a);
        let o3 = ((a * o - production) / j3).max(0.0);
        return (o, o3, 0.0);
    }
    let y_of = |x: f64| -> f64 { (a * x - production) / j3 };
    let f = |x: f64| -> f64 {
        let y = y_of(x);
        if y < 0.0 {
            return -production;
        }
        let cycle = if y > 0.0 {
            cl_y * x * y / (x / OZONE_KA_CL + y / OZONE_KB_CL)
        } else {
            0.0
        };
        OZONE_K4 * x * y + cycle - production
    };
    let lo = 1.0e-8_f64;
    let hi = 1.0e18_f64;
    let mut prev_x = lo;
    let mut prev_f = f(lo);
    for i in 1..=300 {
        let x = lo * (hi / lo).powf(i as f64 / 300.0);
        let fx = f(x);
        if prev_f <= 0.0 && fx >= 0.0 {
            let mut a0 = prev_x;
            let mut b0 = x;
            for _ in 0..70 {
                let mid = (a0 * b0).sqrt();
                if f(mid) >= 0.0 {
                    b0 = mid;
                } else {
                    a0 = mid;
                }
            }
            let o = (a0 * b0).sqrt();
            let o3 = y_of(o).max(0.0);
            let cycle = cl_y * o * o3 / (o / OZONE_KA_CL + o3 / OZONE_KB_CL);
            return (o, o3, cycle);
        }
        prev_x = x;
        prev_f = fx;
    }
    (0.0, 0.0, 0.0)
}

/// Reduced Chapman + catalytic-chlorine ozone column.
///
/// `j2_scale`, `j3_scale` and `cl_loading_scale` are the counterfactual multipliers.
///
/// Terms: PH-09-060
pub fn ozone_column(
    j2_scale: f64,
    j3_scale: f64,
    cl_loading_scale: f64,
) -> Result<OzoneColumn, UpperError> {
    let j2s = nonneg(j2_scale, "j2_scale")?;
    let j3s = positive(j3_scale, "j3_scale")?;
    if cl_loading_scale < 0.0 || !cl_loading_scale.is_finite() {
        return Err(UpperError::OutOfRange {
            quantity: "cl_loading_scale",
            detail: "must be finite and non-negative",
        });
    }
    let dz = 500.0_f64;
    let n_layers = 121usize;
    let mut layers = Vec::with_capacity(n_layers);
    let mut column_molecules_m2 = 0.0;
    let mut peak_altitude_m = 0.0_f64;
    let mut peak_o3 = -1.0_f64;
    for i in 0..n_layers {
        let z = i as f64 * dz;
        let n_air = exponential_air_density(z);
        let n_o2 = 0.21 * n_air;
        let gauss = (-((z - OZONE_J2_CENTRE_M) / OZONE_J2_WIDTH_M).powi(2)).exp();
        let j2 = OZONE_J2_TOP * j2s * gauss;
        let j3 = OZONE_J3_TOP * j3s;
        let cl_y = OZONE_CL_MIXING_RATIO * cl_loading_scale * n_air;
        let (o, o3, cl_cycle) = ozone_layer_solve(j2, j3, n_o2, n_air, cl_y);
        if o3 > peak_o3 {
            peak_o3 = o3;
            peak_altitude_m = z;
        }
        column_molecules_m2 += o3 * dz;
        layers.push(OzoneLayer {
            altitude_m: z,
            o3,
            o,
            cl_cycle,
            j2,
            j3,
        });
    }
    Ok(OzoneColumn {
        layers,
        column_du: column_molecules_m2 / MOLECULES_PER_M2_PER_DU,
        peak_altitude_m,
    })
}

// ---------------------------------------------------------------------------
// PH-09-062 noctilucent clouds
// ---------------------------------------------------------------------------

/// Mean thermal speed of a water molecule `sqrt(8 k_B T / (pi m_w))` (m s^-1).
///
/// Terms: PH-09-062
pub fn water_thermal_speed(temperature: Temperature) -> Result<Velocity, UpperError> {
    let t = positive(temperature.value(), "temperature")?;
    Ok(Velocity::new((8.0 * K_B * t / (PI * M_WATER)).sqrt()))
}

/// Free-molecular ice growth rate `dr/dt = alpha vbar rho_v_excess / (4 rho_ice)`
/// where `vapor_density` and `saturation_density` are kg m^-3.
///
/// Terms: PH-09-062
pub fn nlc_growth_rate(
    temperature: Temperature,
    vapor_density: f64,
    saturation_density: f64,
    accommodation: f64,
    ice_density: f64,
) -> Result<Velocity, UpperError> {
    let vbar = water_thermal_speed(temperature)?.value();
    let acc = positive(accommodation, "accommodation")?;
    let rho_i = positive(ice_density, "ice_density")?;
    if vapor_density < 0.0 || saturation_density < 0.0 {
        return Err(UpperError::OutOfRange {
            quantity: "density",
            detail: "must be non-negative",
        });
    }
    Ok(Velocity::new(
        acc * vbar * (vapor_density - saturation_density) / (4.0 * rho_i),
    ))
}

/// State of the coupled NLC growth parcel: particle radius (m) and vapour mass density
/// (kg m^-3).
///
/// Terms: PH-09-062
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NlcState {
    /// Particle radius (m).
    pub radius: f64,
    /// Water vapour mass density (kg m^-3).
    pub vapor_density: f64,
}

/// Ballistic-free molecular speed with vapor depletion, per `nuclei` (m^-3).
///
/// Terms: PH-09-062
impl NlcState {
    /// One RK4 step with `nuclei` particles per m^3; water mass per m^3 is conserved.
    ///
    /// Terms: PH-09-062
    pub fn step(
        &self,
        temperature: Temperature,
        saturation_density: f64,
        accommodation: f64,
        ice_density: f64,
        nuclei: f64,
        dt: f64,
    ) -> Result<NlcState, UpperError> {
        let h = positive(dt, "dt")?;
        let n = if nuclei >= 0.0 && nuclei.is_finite() {
            nuclei
        } else {
            return Err(UpperError::OutOfRange {
                quantity: "nuclei",
                detail: "must be non-negative",
            });
        };
        let deriv = |s: NlcState| -> Result<(f64, f64), UpperError> {
            let dr = nlc_growth_rate(
                temperature,
                s.vapor_density,
                saturation_density,
                accommodation,
                ice_density,
            )?
            .value();
            let d_rho_v = -n * 4.0 * PI * s.radius * s.radius * ice_density * dr;
            Ok((dr, d_rho_v))
        };
        let s0 = *self;
        let (k1r, k1v) = deriv(s0)?;
        let (k2r, k2v) = deriv(NlcState {
            radius: s0.radius + 0.5 * h * k1r,
            vapor_density: s0.vapor_density + 0.5 * h * k1v,
        })?;
        let (k3r, k3v) = deriv(NlcState {
            radius: s0.radius + 0.5 * h * k2r,
            vapor_density: s0.vapor_density + 0.5 * h * k2v,
        })?;
        let (k4r, k4v) = deriv(NlcState {
            radius: s0.radius + h * k3r,
            vapor_density: s0.vapor_density + h * k3v,
        })?;
        let radius = s0.radius + h / 6.0 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r);
        let vapor_density = s0.vapor_density + h / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        if radius <= 0.0 || vapor_density < 0.0 || !radius.is_finite() || !vapor_density.is_finite()
        {
            return Err(UpperError::OutOfRange {
                quantity: "NLC state",
                detail: "non-finite or non-positive",
            });
        }
        Ok(NlcState {
            radius,
            vapor_density,
        })
    }
}

// ---------------------------------------------------------------------------
// PH-09-063 transient luminous events
// ---------------------------------------------------------------------------

/// Vacuum permittivity (F m^-1), CODATA 2022, unverified.
pub const EPSILON_0: f64 = 8.854_187_812_8e-12;

/// Quasi-electrostatic electric field (V m^-1) above a vertical charge dipole with charge
/// moment change `charge_moment` (C m), half-separation `source_height` (m) and altitude
/// `altitude` (m) > source_height:
/// `E = M z / (pi epsilon_0 (z^2 - h^2)^2)`.
///
/// Terms: PH-09-063
pub fn sprite_electric_field(
    charge_moment: f64,
    source_height: f64,
    altitude: f64,
) -> Result<f64, UpperError> {
    let z = positive(altitude, "altitude")?;
    let h = positive(source_height, "source_height")?;
    if z <= h {
        return Err(UpperError::OutOfRange {
            quantity: "altitude",
            detail: "must be above the dipole half-separation",
        });
    }
    let m = charge_moment;
    if !m.is_finite() {
        return Err(UpperError::OutOfRange {
            quantity: "charge_moment",
            detail: "must be finite",
        });
    }
    let d2 = z * z - h * h;
    Ok(m.abs() * z / (PI * EPSILON_0 * d2 * d2))
}

/// Electric potential (V) of the same dipole at altitude `altitude`:
/// `V = M / (2 pi epsilon_0 (z^2 - h^2))`.
///
/// Terms: PH-09-063
pub fn sprite_potential(
    charge_moment: f64,
    source_height: f64,
    altitude: f64,
) -> Result<f64, UpperError> {
    let z = positive(altitude, "altitude")?;
    let h = positive(source_height, "source_height")?;
    if z <= h {
        return Err(UpperError::OutOfRange {
            quantity: "altitude",
            detail: "must be above the dipole half-separation",
        });
    }
    Ok(charge_moment.abs() / (2.0 * PI * EPSILON_0 * (z * z - h * h)))
}

/// Reduced electric field `E/N` in Td (`1 Td = 1e-21 V m^2`).
///
/// Terms: PH-09-063
#[must_use]
pub fn reduced_field_td(electric_field: f64, number_density: f64) -> f64 {
    if number_density <= 0.0 {
        return 0.0;
    }
    electric_field / number_density * 1.0e21
}

/// Emission intensity of the ionized region: proportional to `N (E/N - threshold)^2`
/// above the threshold and zero below it.
///
/// Terms: PH-09-063
#[must_use]
pub fn sprite_intensity(number_density: f64, electric_field: f64, threshold_td: f64) -> f64 {
    let excess = reduced_field_td(electric_field, number_density) - threshold_td;
    if excess <= 0.0 {
        0.0
    } else {
        number_density * 1.0e-25 * excess / 30.0 * excess / 30.0
    }
}

// ---------------------------------------------------------------------------
// PH-09-064 airglow
// ---------------------------------------------------------------------------

/// Photon energy in electronvolts for a wavelength in nanometres (`hc/e = 1239.84 eV nm`).
///
/// Terms: PH-09-064
pub fn photon_energy_ev(wavelength_nm: f64) -> Result<f64, UpperError> {
    let l = positive(wavelength_nm, "wavelength_nm")?;
    Ok(HC_EV_NM / l)
}

/// Steady-state volume emission rate `epsilon = A P / (A + q)` from
/// `P = (A + sum k n) n_excited`.
///
/// Terms: PH-09-064
pub fn airglow_emission(
    production: f64,
    einstein_a: f64,
    quenching: f64,
) -> Result<f64, UpperError> {
    let p = nonneg(production, "production")?;
    let a = positive(einstein_a, "einstein_a")?;
    let q = nonneg(quenching, "quenching")?;
    Ok(a * p / (a + q))
}

fn nonneg(x: f64, quantity: &'static str) -> Result<f64, UpperError> {
    if x.is_finite() && x >= 0.0 {
        Ok(x)
    } else {
        Err(UpperError::OutOfRange {
            quantity,
            detail: "must be finite and non-negative",
        })
    }
}

/// Gaussian production profile `P0 exp(-((z - peak)/width)^2)` (m^-3 s^-1).
///
/// Terms: PH-09-064
#[must_use]
pub fn gaussian_production(z: f64, peak: f64, width: f64, p0: f64) -> f64 {
    let x = (z - peak) / width;
    p0 * (-x * x).exp()
}

/// Spherical-shell slant factor for a layer at height `layer_height` seen at elevation
/// `elevation_rad` above the horizon: `1 / sqrt(1 - (R/(R+h) cos(elevation))^2)`.
///
/// Terms: PH-09-064
pub fn van_rhijn_factor(
    elevation_rad: f64,
    layer_height: f64,
    earth_radius: f64,
) -> Result<f64, UpperError> {
    let h = positive(layer_height, "layer_height")?;
    let r = positive(earth_radius, "earth_radius")?;
    let ratio = r / (r + h) * elevation_rad.cos();
    let denom = (1.0 - ratio * ratio).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return Err(UpperError::OutOfRange {
            quantity: "elevation",
            detail: "invalid slant factor",
        });
    }
    Ok(1.0 / denom)
}

/// Tidal forcing at a frequency (helper) using `Time` for the period.
///
/// Terms: PH-09-064
pub fn wave_frequency(period: Time) -> Result<Frequency, UpperError> {
    let t = positive(period.value(), "period")?;
    Ok(Frequency::new(2.0 * PI / t))
}
