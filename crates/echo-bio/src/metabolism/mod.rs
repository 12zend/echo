//! Metabolism, enzyme kinetics, oxygen transport, photosynthesis, homeostasis and energy
//! pathways.
//!
//! Models are the textbook/T0–T1 tiers of the §14 cards, kept small enough for the labs.
//! Public quantities use the typed SI units of `echo_core::units`; dimensionless ratios
//! and non-aliased coefficients are `f64` with their SI unit in the doc comment.
//!
//! Terms: PH-14-001, PH-14-002, PH-14-003, PH-14-004, PH-14-022,
//! PH-14-033, PH-14-034, PH-14-035, PH-14-036

use echo_core::units::{
    AmountOfSubstance, Density, Dim, Energy, Length, Pressure, Quantity, Temperature, Time,
};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

/// Molar concentration, mol m^-3.
///
/// Terms: PH-14-022
pub type MolarConcentration<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, P1, Z0>, T>;

/// Volumetric molar rate, mol m^-3 s^-1.
///
/// Terms: PH-14-022
pub type MolarRateDensity<T = f64> = Quantity<Dim<N3, Z0, N1, Z0, Z0, P1, Z0>, T>;

/// Areal molar rate (photon flux or assimilation), mol m^-2 s^-1.
///
/// Terms: PH-14-034
pub type ArealMolarRate<T = f64> = Quantity<Dim<N2, Z0, N1, Z0, Z0, P1, Z0>, T>;

/// Molar energy, J mol^-1.
///
/// Terms: PH-14-001
pub type MolarEnergy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, N1, Z0>, T>;

/// Volumetric heat source, W m^-3.
///
/// Terms: PH-14-001
pub type PowerDensity<T = f64> = Quantity<Dim<N1, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Magnitude of glucose combustion enthalpy, 2.80 MJ mol^-1.
///
/// Source: NIST Chemistry WebBook (version not checked, 未照合); value from the
/// PH-14-001 card.
///
/// Terms: PH-14-001
pub const GLUCOSE_COMBUSTION: MolarEnergy = MolarEnergy::new(2.80e6);

/// Molar volume of an ideal gas at 0 °C and 101.325 kPa, m^3 mol^-1 (22.414 L mol^-1).
///
/// Terms: PH-14-003
pub const MOLAR_VOLUME_STP: f64 = 22.414e-3;

// ---------------------------------------------------------------------------
// Elementary composition and stoichiometry
// ---------------------------------------------------------------------------

/// Counts of carbon, hydrogen and oxygen atoms in one molecule (dimensionless).
///
/// Terms: PH-14-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Composition {
    /// Number of C atoms.
    pub c: f64,
    /// Number of H atoms.
    pub h: f64,
    /// Number of O atoms.
    pub o: f64,
}

/// Glucose, C6H12O6.
///
/// Terms: PH-14-001
pub const GLUCOSE: Composition = Composition {
    c: 6.0,
    h: 12.0,
    o: 6.0,
};
/// Oxygen, O2.
///
/// Terms: PH-14-003
pub const OXYGEN: Composition = Composition {
    c: 0.0,
    h: 0.0,
    o: 2.0,
};
/// Carbon dioxide, CO2.
///
/// Terms: PH-14-003
pub const CARBON_DIOXIDE: Composition = Composition {
    c: 1.0,
    h: 0.0,
    o: 2.0,
};
/// Water, H2O.
///
/// Terms: PH-14-003
pub const WATER: Composition = Composition {
    c: 0.0,
    h: 2.0,
    o: 1.0,
};
/// Lactate, C3H6O3.
///
/// Terms: PH-14-036
pub const LACTATE: Composition = Composition {
    c: 3.0,
    h: 6.0,
    o: 3.0,
};
/// Ethanol, C2H5OH.
///
/// Terms: PH-14-036
pub const ETHANOL: Composition = Composition {
    c: 2.0,
    h: 6.0,
    o: 1.0,
};

/// Element residual `Σ reactants − Σ products` for C, H, O (dimensionless atom counts).
///
/// A balanced reaction gives `[0.0, 0.0, 0.0]`, independent of the reaction rate.
///
/// Terms: PH-14-001, PH-14-003
pub fn element_residual(
    reactants: &[(f64, Composition)],
    products: &[(f64, Composition)],
) -> [f64; 3] {
    let mut residual = [0.0; 3];
    for &(coefficient, species) in reactants {
        residual[0] += coefficient * species.c;
        residual[1] += coefficient * species.h;
        residual[2] += coefficient * species.o;
    }
    for &(coefficient, species) in products {
        residual[0] -= coefficient * species.c;
        residual[1] -= coefficient * species.h;
        residual[2] -= coefficient * species.o;
    }
    residual
}

/// Enthalpy of the reverse of combustion (assimilation), J mol^-1.
///
/// Photosynthesis fixes CO2 with the opposite sign of catabolic combustion.
///
/// Terms: PH-14-002
pub fn assimilation_enthalpy(combustion: MolarEnergy) -> MolarEnergy {
    MolarEnergy::new(-combustion.value())
}

/// Heat power density `Q = (−ΔH) · v · f_heat` in W m^-3.
///
/// `molar_enthalpy` is the reaction enthalpy in J mol^-1 (negative for an endothermic
/// reaction, so heat release is positive); `heat_fraction` is dimensionless.
///
/// Terms: PH-14-001, PH-14-003
pub fn heat_rate(
    molar_rate: MolarRateDensity,
    molar_enthalpy: MolarEnergy,
    heat_fraction: f64,
) -> PowerDensity {
    PowerDensity::new(-molar_enthalpy.value() * molar_rate.value() * heat_fraction)
}

// ---------------------------------------------------------------------------
// Enzyme kinetics (PH-14-022)
// ---------------------------------------------------------------------------

/// Michaelis–Menten rate `v = V_max [S] / (K_m + [S])` in mol m^-3 s^-1.
///
/// Terms: PH-14-022
pub fn michaelis_menten(
    substrate: MolarConcentration,
    v_max: MolarRateDensity,
    k_m: MolarConcentration,
) -> MolarRateDensity {
    let s = substrate.value();
    let denom = k_m.value() + s;
    if s <= 0.0 || denom <= 0.0 {
        return MolarRateDensity::new(0.0);
    }
    MolarRateDensity::new(v_max.value() * s / denom)
}

/// Rate constants of the full enzyme mechanism `E + S ⇌ ES → E + P`.
///
/// Terms: PH-14-022
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mechanism {
    /// Association rate constant `k1`, m^3 mol^-1 s^-1.
    pub k1: f64,
    /// Dissociation rate constant `k_{-1}`, s^-1.
    pub k_minus1: f64,
    /// Catalytic rate constant `k_cat`, s^-1.
    pub k_cat: f64,
}

/// One sample of the full enzyme mechanism ODE.
///
/// Terms: PH-14-022
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MechanismSample {
    /// Time, s.
    pub time: Time,
    /// Free substrate concentration, mol m^-3.
    pub substrate: MolarConcentration,
    /// Free enzyme concentration, mol m^-3.
    pub free_enzyme: MolarConcentration,
    /// Enzyme–substrate complex concentration, mol m^-3.
    pub complex: MolarConcentration,
    /// Product concentration, mol m^-3.
    pub product: MolarConcentration,
}

fn mechanism_derivative(y: [f64; 4], m: &Mechanism) -> [f64; 4] {
    let [s, e, es, _p] = y;
    let association = m.k1 * e * s;
    let dissociation = m.k_minus1 * es;
    let catalysis = m.k_cat * es;
    [
        -association + dissociation,
        -association + dissociation + catalysis,
        association - dissociation - catalysis,
        catalysis,
    ]
}

fn mechanism_sample(time: f64, y: [f64; 4]) -> MechanismSample {
    MechanismSample {
        time: Time::new(time),
        substrate: MolarConcentration::new(y[0]),
        free_enzyme: MolarConcentration::new(y[1]),
        complex: MolarConcentration::new(y[2]),
        product: MolarConcentration::new(y[3]),
    }
}

/// Integrates the full mass-action enzyme ODE with classical RK4.
///
/// State `[S, E, ES, P]` starts at `[s0, e_total, 0, 0]`. Steps must be at least 0 and
/// `dt` is the step in seconds; non-positive `dt` returns only the initial state.
///
/// Terms: PH-14-022
pub fn simulate_mechanism(
    s0: MolarConcentration,
    e_total: MolarConcentration,
    mechanism: &Mechanism,
    dt: Time,
    steps: usize,
) -> Vec<MechanismSample> {
    let h = dt.value();
    let mut y = [s0.value(), e_total.value(), 0.0, 0.0];
    let mut out = Vec::with_capacity(steps + 1);
    out.push(mechanism_sample(0.0, y));
    if !h.is_finite() || h <= 0.0 {
        return out;
    }
    for i in 1..=steps {
        let k1 = mechanism_derivative(y, mechanism);
        let mut y2 = y;
        let mut y3 = y;
        let mut y4 = y;
        for j in 0..4 {
            y2[j] += 0.5 * h * k1[j];
        }
        let k2 = mechanism_derivative(y2, mechanism);
        for j in 0..4 {
            y3[j] += 0.5 * h * k2[j];
        }
        let k3 = mechanism_derivative(y3, mechanism);
        for j in 0..4 {
            y4[j] += h * k3[j];
        }
        let k4 = mechanism_derivative(y4, mechanism);
        for j in 0..4 {
            y[j] += h / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
        }
        out.push(mechanism_sample(i as f64 * h, y));
    }
    out
}

/// Photons emitted by `amount` of reaction with the given quantum yield.
///
/// `avogadro` is N_A in mol^-1; the result is a dimensionless photon count.
///
/// Terms: PH-14-022
pub fn photons_emitted(amount: AmountOfSubstance, quantum_yield: f64, avogadro: f64) -> f64 {
    amount.value() * quantum_yield * avogadro
}

/// Gaussian emission line shape (peak value 1) for a FWHM in the same unit as wavelength.
///
/// Terms: PH-14-022
pub fn emission_line_shape(wavelength: Length, peak: Length, fwhm: Length) -> f64 {
    let width = fwhm.value();
    if !width.is_finite() || width <= 0.0 {
        return 0.0;
    }
    let x = (wavelength.value() - peak.value()) / width;
    (-(4.0 * std::f64::consts::LN_2) * x * x).exp()
}

// ---------------------------------------------------------------------------
// Oxygen transport (PH-14-033)
// ---------------------------------------------------------------------------

/// Allosteric oxygen saturation of haemoglobin (Hill equation), dimensionless 0..1.
///
/// `p_o2` and `p50` in Pa, `n` the Hill coefficient.
///
/// Terms: PH-14-033
pub fn hill_saturation(p_o2: Pressure, p50: Pressure, hill_n: f64) -> f64 {
    let p = p_o2.value();
    let half = p50.value();
    if p <= 0.0 || half <= 0.0 || hill_n <= 0.0 {
        return 0.0;
    }
    let r = (p / half).powf(hill_n);
    r / (1.0 + r)
}

/// Blood oxygen content in mol m^-3.
///
/// `hb` is haemoglobin mass concentration in kg m^-3; `hufner` is the O2 binding
/// capacity of haemoglobin in mol kg^-1; `solubility` is dissolved O2 in
/// mol m^-3 Pa^-1. Both coefficients are passed in SI units.
///
/// Terms: PH-14-033
pub fn oxygen_content(
    p_o2: Pressure,
    hb: Density,
    p50: Pressure,
    hill_n: f64,
    hufner: f64,
    solubility: f64,
) -> MolarConcentration {
    let saturation = hill_saturation(p_o2, p50, hill_n);
    let bound = hufner * hb.value() * saturation;
    let dissolved = solubility * p_o2.value();
    MolarConcentration::new(bound + dissolved)
}

/// Integrates the relaxation ODE `dS/dt = k (r^n (1 - S) - S)` with RK4 and returns `S`.
///
/// For `P > 0` the fixed point is the Hill saturation `r^n / (1 + r^n)`, reached
/// independently of the closed-form evaluation.
///
/// Terms: PH-14-033
pub fn hill_relaxation(
    p_o2: Pressure,
    p50: Pressure,
    hill_n: f64,
    rate_constant: f64,
    dt: Time,
    steps: usize,
) -> f64 {
    let p = p_o2.value();
    let half = p50.value();
    if p <= 0.0 || half <= 0.0 || hill_n <= 0.0 {
        return 0.0;
    }
    let rn = (p / half).powf(hill_n);
    let derivative = |s: f64| rate_constant * (rn * (1.0 - s) - s);
    let h = dt.value();
    let mut s = 0.0;
    if !h.is_finite() || h <= 0.0 {
        return s;
    }
    for _ in 0..steps {
        let k1 = derivative(s);
        let k2 = derivative(s + 0.5 * h * k1);
        let k3 = derivative(s + 0.5 * h * k2);
        let k4 = derivative(s + h * k3);
        s += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    s
}

/// Standard P50 at 37 °C, pH 7.4, P_CO2 40 mmHg: 26.8 mmHg in Pa (West, 未照合).
///
/// Terms: PH-14-033
pub const P50_STANDARD: Pressure = Pressure::new(26.8 * 133.322);

/// Standard Hill coefficient (West/Hall, 未照合).
///
/// Terms: PH-14-033
pub const HILL_N_STANDARD: f64 = 2.7;

/// Standard adult haemoglobin concentration 15 g dL^-1 = 150 kg m^-3 (未照合).
///
/// Terms: PH-14-033
pub const HB_STANDARD: Density = Density::new(150.0);

/// Hüfner binding capacity 1.34 mL O2 g^-1 Hb converted to mol kg^-1 at STP
/// (`1.34e-6 m^3 g^-1 / 22.414e-3 m^3 mol^-1`; West, 未照合).
///
/// Terms: PH-14-033
pub const HUFNER: f64 = 1.34e-6 * 1.0e3 / MOLAR_VOLUME_STP;

/// Oxygen solubility 0.003 mL dL^-1 mmHg^-1 in mol m^-3 Pa^-1 (West, 未照合).
///
/// Terms: PH-14-033
pub const O2_SOLUBILITY: f64 = 0.003 * 1.0e-2 / (133.322 * MOLAR_VOLUME_STP);

// ---------------------------------------------------------------------------
// Photosynthesis (PH-14-034)
// ---------------------------------------------------------------------------

/// Photon energy `E = h c / λ` in J (CODATA 2022 constants passed in SI).
///
/// Terms: PH-14-034
pub fn photon_energy(wavelength: Length, planck: f64, speed_of_light: f64) -> Energy {
    Energy::new(planck * speed_of_light / wavelength.value())
}

/// Molar photon energy `E N_A` in J mol^-1.
///
/// Terms: PH-14-034
pub fn photon_molar_energy(
    wavelength: Length,
    planck: f64,
    speed_of_light: f64,
    avogadro: f64,
) -> MolarEnergy {
    MolarEnergy::new(planck * speed_of_light / wavelength.value() * avogadro)
}

/// Parameters of the Farquhar–von Caemmerer–Berry (FvCB) C3 model.
///
/// Terms: PH-14-034
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FarquharParams {
    /// Rubisco maximum carboxylation rate `V_cmax`, mol CO2 m^-2 s^-1.
    pub v_cmax: ArealMolarRate,
    /// Electron transport capacity `J_max`, mol e^- m^-2 s^-1.
    pub j_max: ArealMolarRate,
    /// Initial electron-transport quantum yield, mol e^- per mol photon (dimensionless).
    pub alpha: f64,
    /// Non-rectangular hyperbola curvature (dimensionless, 0 < θ ≤ 1).
    pub theta: f64,
    /// Day respiration rate `R_d`, mol CO2 m^-2 s^-1.
    pub r_d: ArealMolarRate,
    /// Rubisco Michaelis constant for CO2, Pa.
    pub k_c: Pressure,
    /// Rubisco Michaelis constant for O2, Pa.
    pub k_o: Pressure,
    /// Intercellular O2 partial pressure, Pa.
    pub o_i: Pressure,
    /// CO2 compensation point in the absence of respiration, Pa.
    pub gamma_star: Pressure,
}

/// Electron transport `J` from incident PAR (non-rectangular hyperbola).
///
/// `par` and the result are mol e^- m^-2 s^-1 (or mol photon m^-2 s^-1 for PAR).
///
/// Terms: PH-14-034
pub fn electron_transport(
    par: ArealMolarRate,
    j_max: ArealMolarRate,
    alpha: f64,
    theta: f64,
) -> ArealMolarRate {
    let light = alpha * par.value();
    let jm = j_max.value();
    let j = if theta > 1.0e-12 {
        let disc = (light + jm).powi(2) - 4.0 * theta * light * jm;
        (light + jm - disc.max(0.0).sqrt()) / (2.0 * theta)
    } else {
        light.min(jm)
    };
    ArealMolarRate::new(j.max(0.0))
}

/// Rubisco-limited carboxylation rate `W_c`, mol CO2 m^-2 s^-1.
///
/// `W_c = V_cmax C_i / (C_i + K_c (1 + O_i / K_o))`.
///
/// Terms: PH-14-034
pub fn rubisco_limited(c_i: Pressure, p: &FarquharParams) -> ArealMolarRate {
    let c = c_i.value();
    let k_c = p.k_c.value();
    let k_o = p.k_o.value();
    if c <= 0.0 || k_c <= 0.0 || k_o <= 0.0 {
        return ArealMolarRate::new(0.0);
    }
    let denom = c + k_c * (1.0 + p.o_i.value() / k_o);
    ArealMolarRate::new(p.v_cmax.value() * c / denom)
}

/// Electron-transport-limited carboxylation rate `W_j`, mol CO2 m^-2 s^-1.
///
/// `W_j = J C_i / (4 C_i + 8 Γ*)`.
///
/// Terms: PH-14-034
pub fn electron_limited(c_i: Pressure, j: ArealMolarRate, gamma_star: Pressure) -> ArealMolarRate {
    let c = c_i.value();
    let denom = 4.0 * c + 8.0 * gamma_star.value();
    if c <= 0.0 || denom <= 0.0 {
        return ArealMolarRate::new(0.0);
    }
    ArealMolarRate::new(j.value() * c / denom)
}

/// Net assimilation `A = min(W_c, W_j) − R_d`, mol CO2 m^-2 s^-1.
///
/// Terms: PH-14-034
pub fn net_assimilation(c_i: Pressure, par: ArealMolarRate, p: &FarquharParams) -> ArealMolarRate {
    let j = electron_transport(par, p.j_max, p.alpha, p.theta);
    let w_c = rubisco_limited(c_i, p);
    let w_j = electron_limited(c_i, j, p.gamma_star);
    let gross = w_c.value().min(w_j.value());
    ArealMolarRate::new(gross - p.r_d.value())
}

/// Leaf reflectance model with chlorophyll absorption bands at 430 nm and 662 nm.
///
/// The band peaks are from the PH-14-034 card (Lichtenthaler / Taiz & Zeiger, 未照合);
/// the Gaussian widths and optical depths are a small textbook-shaped approximation
/// for the leaf colour, not measured spectra. `chlorophyll_scale` is dimensionless.
///
/// Terms: PH-14-034, PH-14-002
pub fn leaf_reflectance(wavelength: Length, chlorophyll_scale: f64) -> f64 {
    let nm = wavelength.value() * 1.0e9;
    let band = |center: f64, width: f64| -> f64 { (-0.5 * ((nm - center) / width).powi(2)).exp() };
    let absorption = band(430.0, 45.0) * 4.0 + band(662.0, 35.0) * 3.5;
    let optical_depth = chlorophyll_scale.max(0.0) * (absorption + 0.15);
    0.08 + 0.5 * (-optical_depth).exp()
}

// ---------------------------------------------------------------------------
// Respiration and fermentation energy accounting (PH-14-035, PH-14-036)
// ---------------------------------------------------------------------------

/// Splits a molar free-energy release into ATP-stored and heat parts, J mol^-1.
///
/// `atp_per_glucose` is the mol ATP per mol glucose (dimensionless); `free_energy`
/// is the positive magnitude of the pathway's free-energy release. The heat part is
/// `free_energy − atp_per_glucose * atp_energy` and can be negative if the assumed
/// yield exceeds the available energy.
///
/// Terms: PH-14-035, PH-14-036
pub fn energy_partition(
    atp_per_glucose: f64,
    atp_energy: MolarEnergy,
    free_energy: MolarEnergy,
) -> (MolarEnergy, MolarEnergy) {
    let stored = MolarEnergy::new(atp_per_glucose * atp_energy.value());
    let heat = MolarEnergy::new(free_energy.value() - stored.value());
    (stored, heat)
}

/// Integrates the first-order decay `dC/dt = -k C` with classical RK4.
///
/// Returns `(time, concentration)` samples starting at `t = 0`; `k` is in s^-1.
///
/// Terms: PH-14-001
pub fn integrate_first_order(
    initial: MolarConcentration,
    k: f64,
    dt: Time,
    steps: usize,
) -> Vec<(Time, MolarConcentration)> {
    let h = dt.value();
    let mut c = initial.value();
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), MolarConcentration::new(c)));
    if !h.is_finite() || h <= 0.0 {
        return out;
    }
    let derivative = |v: f64| -k * v;
    for i in 1..=steps {
        let k1 = derivative(c);
        let k2 = derivative(c + 0.5 * h * k1);
        let k3 = derivative(c + 0.5 * h * k2);
        let k4 = derivative(c + h * k3);
        c += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((Time::new(i as f64 * h), MolarConcentration::new(c)));
    }
    out
}

/// Integrates substrate depletion by Michaelis–Menten rate `dC/dt = -V_max C/(K_m+C)`.
///
/// Terms: PH-14-035, PH-14-022
pub fn integrate_mm_depletion(
    initial: MolarConcentration,
    v_max: MolarRateDensity,
    k_m: MolarConcentration,
    dt: Time,
    steps: usize,
) -> Vec<(Time, MolarConcentration)> {
    let h = dt.value();
    let vmax = v_max.value();
    let km = k_m.value();
    let derivative = |c: f64| {
        if c <= 0.0 || km <= 0.0 {
            0.0
        } else {
            -vmax * c / (km + c)
        }
    };
    let mut c = initial.value();
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), MolarConcentration::new(c)));
    if !h.is_finite() || h <= 0.0 {
        return out;
    }
    for i in 1..=steps {
        let k1 = derivative(c);
        let k2 = derivative(c + 0.5 * h * k1);
        let k3 = derivative(c + 0.5 * h * k2);
        let k4 = derivative(c + h * k3);
        c += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((Time::new(i as f64 * h), MolarConcentration::new(c)));
    }
    out
}

/// Integrates NADH redox balance `d[NADH]/dt = v_gapdh − k_reox [NADH]` with RK4.
///
/// `v_gapdh` is mol m^-3 s^-1, `k_reox` is s^-1, `initial` is mol m^-3.
///
/// Terms: PH-14-036
pub fn simulate_nadh(
    v_gapdh: MolarRateDensity,
    k_reox: f64,
    initial: MolarConcentration,
    dt: Time,
    steps: usize,
) -> Vec<(Time, MolarConcentration)> {
    let h = dt.value();
    let source = v_gapdh.value();
    let derivative = |n: f64| source - k_reox * n;
    let mut n = initial.value();
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), MolarConcentration::new(n)));
    if !h.is_finite() || h <= 0.0 {
        return out;
    }
    for i in 1..=steps {
        let k1 = derivative(n);
        let k2 = derivative(n + 0.5 * h * k1);
        let k3 = derivative(n + 0.5 * h * k2);
        let k4 = derivative(n + h * k3);
        n += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((Time::new(i as f64 * h), MolarConcentration::new(n)));
    }
    out
}

// ---------------------------------------------------------------------------
// Homeostasis (PH-14-004)
// ---------------------------------------------------------------------------

/// Integrates proportional control `τ de/dt = −(1 + K) e + d` with RK4.
///
/// `initial_deviation`, `disturbance` are temperatures (K, used as a deviation);
/// `gain` K is dimensionless and `tau` is the uncontrolled time constant in s.
///
/// Terms: PH-14-004
pub fn integrate_proportional_control(
    initial_deviation: Temperature,
    disturbance: Temperature,
    gain: f64,
    tau: Time,
    dt: Time,
    steps: usize,
) -> Vec<(Time, Temperature)> {
    let h = dt.value();
    let tau_s = tau.value();
    let d = disturbance.value();
    let derivative = |e: f64| {
        if tau_s > 0.0 {
            (-(1.0 + gain) * e + d) / tau_s
        } else {
            0.0
        }
    };
    let mut e = initial_deviation.value();
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), Temperature::new(e)));
    if !h.is_finite() || h <= 0.0 {
        return out;
    }
    for i in 1..=steps {
        let k1 = derivative(e);
        let k2 = derivative(e + 0.5 * h * k1);
        let k3 = derivative(e + 0.5 * h * k2);
        let k4 = derivative(e + h * k3);
        e += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((Time::new(i as f64 * h), Temperature::new(e)));
    }
    out
}

/// Steady-state deviation of proportional control `e_ss = d / (1 + K)`.
///
/// Terms: PH-14-004
pub fn steady_state_deviation(disturbance: Temperature, gain: f64) -> Temperature {
    Temperature::new(disturbance.value() / (1.0 + gain))
}
