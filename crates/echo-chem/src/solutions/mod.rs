//! Solutions, dissolution, precipitation, complexes, humidity equilibria, supercritical fluids,
//! solubility and Henry's law (§11).
//!
//! Models are the T0–T1 tiers of the PH-11 cards, kept small enough for the labs. Public
//! quantities use the typed SI units of `echo_core::units`; dimensionless ratios, activities and
//! coefficients are `f64` with their unit written in the doc comment.
//!
//! Terms: PH-11-016, PH-11-018, PH-11-019, PH-11-020, PH-11-039, PH-11-042,
//! PH-11-043, PH-11-044, PH-11-061, PH-11-062, PH-11-063

use core::f64::consts::PI;

use echo_core::units::{
    AmountOfSubstance, Area, Density, Dim, Energy, Length, Mass, Pressure, Quantity, Temperature,
    Time, Volume,
};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

/// Molar concentration, mol m^-3.
///
/// Terms: PH-11-016
pub type MolarConcentration<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, P1, Z0>, T>;

/// Molar rate, mol s^-1.
///
/// Terms: PH-11-016
pub type MolarRate<T = f64> = Quantity<Dim<Z0, Z0, N1, Z0, Z0, P1, Z0>, T>;

/// Molar energy, J mol^-1.
///
/// Terms: PH-11-062
pub type MolarEnergy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, N1, Z0>, T>;

/// Diffusion coefficient, m^2 s^-1.
///
/// Terms: PH-11-016
pub type DiffusionCoefficient<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Surface tension or interfacial energy, N m^-1 = J m^-2.
///
/// Terms: PH-11-018
pub type SurfaceTension<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Molality, mol kg^-1.
///
/// Terms: PH-11-063
pub type Molality<T = f64> = Quantity<Dim<Z0, Z0, Z0, Z0, Z0, P1, N1>, T>;

/// Errors for inputs outside the validity range of a model or for solver failures.
///
/// Terms: PH-11-016
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolutionsError {
    /// A parameter is non-finite, non-positive where positive is required, or otherwise invalid.
    InvalidInput(&'static str),
    /// A root or iteration did not converge.
    NotConverged(&'static str),
}

impl core::fmt::Display for SolutionsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::NotConverged(msg) => write!(f, "not converged: {msg}"),
        }
    }
}

impl std::error::Error for SolutionsError {}

/// Result type of this module.
///
/// Terms: PH-11-016
pub type SolutionsResult<T> = core::result::Result<T, SolutionsError>;

fn positive(value: f64, name: &'static str) -> SolutionsResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(SolutionsError::InvalidInput(name))
    }
}

fn nonnegative(value: f64, name: &'static str) -> SolutionsResult<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(SolutionsError::InvalidInput(name))
    }
}

// ---------------------------------------------------------------------------
// PH-11-016: dissolution (Noyes–Whitney)
// ---------------------------------------------------------------------------

/// Molar dissolution flux of a solid surface by the Noyes–Whitney equation:
/// `dm/dt = D A (c_s - c_b) / delta`, returned as mol s^-1 (mass flux divided by molar mass).
///
/// `diffusion` is m^2 s^-1, `area` m^2, `c_s` and `c_b` mol m^-3, `delta` m. The sign is
/// positive while the bulk is undersaturated (`c_b < c_s`), and zero at saturation.
///
/// Terms: PH-11-016
pub fn noyes_whitney_rate(
    diffusion: DiffusionCoefficient,
    area: Area,
    c_s: MolarConcentration,
    c_b: MolarConcentration,
    delta: Length,
) -> SolutionsResult<MolarRate> {
    positive(diffusion.value(), "diffusion coefficient")?;
    nonnegative(area.value(), "area")?;
    nonnegative(c_s.value(), "saturation concentration")?;
    nonnegative(c_b.value(), "bulk concentration")?;
    positive(delta.value(), "boundary layer thickness")?;
    Ok(MolarRate::new(
        diffusion.value() * area.value() * (c_s.value() - c_b.value()) / delta.value(),
    ))
}

/// Analytic relaxation of the bulk concentration `dc/dt = k (c_sat - c)`.
///
/// `k` is the volumetric rate constant in s^-1 (`D A / (delta V)`).
///
/// Terms: PH-11-016
pub fn dissolution_analytic(
    k: f64,
    c_sat: MolarConcentration,
    c_initial: MolarConcentration,
    time: Time,
) -> SolutionsResult<MolarConcentration> {
    nonnegative(k, "rate constant")?;
    nonnegative(c_sat.value(), "saturation concentration")?;
    nonnegative(c_initial.value(), "initial concentration")?;
    nonnegative(time.value(), "time")?;
    Ok(MolarConcentration::new(
        c_sat.value() + (c_initial.value() - c_sat.value()) * (-k * time.value()).exp(),
    ))
}

/// Integrates `dc/dt = k (c_sat - c)` with classical RK4, returning `(time, c)` samples.
///
/// Terms: PH-11-016
pub fn dissolution_rk4(
    k: f64,
    c_sat: MolarConcentration,
    c_initial: MolarConcentration,
    dt: Time,
    steps: usize,
) -> SolutionsResult<Vec<(Time, MolarConcentration)>> {
    nonnegative(k, "rate constant")?;
    nonnegative(c_sat.value(), "saturation concentration")?;
    nonnegative(c_initial.value(), "initial concentration")?;
    positive(dt.value(), "time step")?;
    let h = dt.value();
    let mut c = c_initial.value();
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), MolarConcentration::new(c)));
    let rhs = |x: f64| k * (c_sat.value() - x);
    for i in 1..=steps {
        let k1 = rhs(c);
        let k2 = rhs(c + 0.5 * h * k1);
        let k3 = rhs(c + 0.5 * h * k2);
        let k4 = rhs(c + h * k3);
        c += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((Time::new(i as f64 * h), MolarConcentration::new(c)));
    }
    Ok(out)
}

/// Remaining solid amount after `dissolved` concentration is reached in `volume`.
///
/// Terms: PH-11-016
pub fn remaining_solid(
    total_solute: AmountOfSubstance,
    volume: Volume,
    dissolved: MolarConcentration,
) -> SolutionsResult<AmountOfSubstance> {
    nonnegative(total_solute.value(), "total solute")?;
    positive(volume.value(), "volume")?;
    nonnegative(dissolved.value(), "dissolved concentration")?;
    let remaining = total_solute.value() - dissolved.value() * volume.value();
    Ok(AmountOfSubstance::new(remaining))
}

// ---------------------------------------------------------------------------
// PH-11-018: precipitation / classical nucleation
// ---------------------------------------------------------------------------

/// Critical radius and free-energy barrier of a spherical nucleus (classical nucleation theory).
///
/// Terms: PH-11-018
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CriticalNucleus {
    /// Critical radius r* = 2 gamma v_m / (k_B T ln S), m.
    pub radius: Length,
    /// Barrier Delta G* = 16 pi gamma^3 v_m^2 / (3 (k_B T ln S)^2), J.
    pub barrier: Energy,
}

/// Classical nucleation theory (Volmer–Weber): r* and Delta G* for supersaturation S > 1.
///
/// `surface_tension` is J m^-2, `molecular_volume` m^3 per molecule, `supersaturation` S = c/c_sat
/// dimensionless, `temperature` K and `k_b` J K^-1.
///
/// Terms: PH-11-018
pub fn classical_nucleation(
    surface_tension: SurfaceTension,
    molecular_volume: Volume,
    supersaturation: f64,
    temperature: Temperature,
    k_b: f64,
) -> SolutionsResult<CriticalNucleus> {
    positive(surface_tension.value(), "surface tension")?;
    positive(molecular_volume.value(), "molecular volume")?;
    positive(temperature.value(), "temperature")?;
    positive(k_b, "Boltzmann constant")?;
    if !(supersaturation.is_finite() && supersaturation > 1.0) {
        return Err(SolutionsError::InvalidInput(
            "supersaturation must exceed 1",
        ));
    }
    let drive = k_b * temperature.value() * supersaturation.ln();
    let gamma = surface_tension.value();
    let vm = molecular_volume.value();
    let radius = 2.0 * gamma * vm / drive;
    let barrier = 16.0 * PI * gamma.powi(3) * vm * vm / (3.0 * drive * drive);
    Ok(CriticalNucleus {
        radius: Length::new(radius),
        barrier: Energy::new(barrier),
    })
}

/// Free-energy cost Delta G(r) = 4 pi r^2 gamma - (4/3) pi r^3 Delta g_v of a spherical cluster,
/// with Delta g_v = k_B T ln S / v_m (J m^-3).
///
/// Terms: PH-11-018
pub fn nucleus_free_energy(
    radius: Length,
    surface_tension: SurfaceTension,
    molecular_volume: Volume,
    supersaturation: f64,
    temperature: Temperature,
    k_b: f64,
) -> SolutionsResult<Energy> {
    positive(radius.value(), "radius")?;
    positive(surface_tension.value(), "surface tension")?;
    positive(molecular_volume.value(), "molecular volume")?;
    positive(temperature.value(), "temperature")?;
    positive(k_b, "Boltzmann constant")?;
    if !(supersaturation.is_finite() && supersaturation > 1.0) {
        return Err(SolutionsError::InvalidInput(
            "supersaturation must exceed 1",
        ));
    }
    let drive_volume = k_b * temperature.value() * supersaturation.ln() / molecular_volume.value();
    let r = radius.value();
    let g =
        4.0 * PI * r * r * surface_tension.value() - (4.0 / 3.0) * PI * r * r * r * drive_volume;
    Ok(Energy::new(g))
}

// ---------------------------------------------------------------------------
// PH-11-020: crystallization and Wulff shape
// ---------------------------------------------------------------------------

/// Area of the 2D Wulff cross-section defined by `|x| <= h100`, `|y| <= h100` and
/// `|x +- y| / sqrt(2) <= h110`, in square metres when `h100`, `h110` are in metres.
///
/// Terms: PH-11-020
pub fn wulff_area(h100: f64, h110: f64) -> SolutionsResult<f64> {
    positive(h100, "h100")?;
    positive(h110, "h110")?;
    let s2 = core::f64::consts::SQRT_2;
    if h110 >= h100 * s2 {
        Ok(4.0 * h100 * h100)
    } else if h110 >= h100 / s2 {
        let leg = 2.0 * h100 - s2 * h110;
        Ok(4.0 * h100 * h100 - 2.0 * leg * leg)
    } else {
        Ok(2.0 * (s2 * h110).powi(2))
    }
}

/// Vertices of the 2D Wulff cross-section (counter-clockwise) for the {100} and {110} planes.
///
/// Terms: PH-11-020
pub fn wulff_polygon(h100: f64, h110: f64) -> SolutionsResult<Vec<(f64, f64)>> {
    positive(h100, "h100")?;
    positive(h110, "h110")?;
    let mut poly = vec![(-h100, -h100), (h100, -h100), (h100, h100), (-h100, h100)];
    let s = core::f64::consts::SQRT_2 * h110;
    let planes: [(f64, f64, f64); 4] = [
        (1.0, 1.0, s),
        (1.0, -1.0, s),
        (-1.0, 1.0, s),
        (-1.0, -1.0, s),
    ];
    for (a, b, limit) in planes {
        let mut clipped = Vec::with_capacity(poly.len() + 1);
        for i in 0..poly.len() {
            let p = poly[i];
            let q = poly[(i + 1) % poly.len()];
            let fp = a * p.0 + b * p.1 - limit;
            let fq = a * q.0 + b * q.1 - limit;
            if fp <= 0.0 {
                clipped.push(p);
            }
            if (fp < 0.0 && fq > 0.0) || (fp > 0.0 && fq < 0.0) {
                let t = fp / (fp - fq);
                clipped.push((p.0 + t * (q.0 - p.0), p.1 + t * (q.1 - p.1)));
            }
        }
        poly = clipped;
    }
    Ok(poly)
}

/// Lattice density of the rock-salt structure: rho = 4 M / (N_A a^3), kg m^-3.
///
/// `molar_mass` kg mol^-1, `lattice_constant` m, `n_a` mol^-1.
///
/// Terms: PH-11-020
pub fn rock_salt_density(
    molar_mass: f64,
    lattice_constant: Length,
    n_a: f64,
) -> SolutionsResult<Density> {
    positive(molar_mass, "molar mass")?;
    positive(lattice_constant.value(), "lattice constant")?;
    positive(n_a, "Avogadro constant")?;
    let a = lattice_constant.value();
    Ok(Density::new(4.0 * molar_mass / (n_a * a * a * a)))
}

// ---------------------------------------------------------------------------
// PH-11-019: precipitation equilibrium (solubility product)
// ---------------------------------------------------------------------------

/// Equilibrium of a 1:1 sparingly soluble salt with solubility product `k_sp` in (mol m^-3)^2.
///
/// Terms: PH-11-019
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrecipitateState {
    /// Precipitated amount per volume, mol m^-3.
    pub precipitate: MolarConcentration,
    /// Residual metal ion concentration, mol m^-3.
    pub metal: MolarConcentration,
    /// Residual ligand ion concentration, mol m^-3.
    pub ligand: MolarConcentration,
}

/// Solves the 1:1 precipitation equilibrium by bisection on the mass balance.
///
/// `c_metal` and `c_ligand` are analytical concentrations in mol m^-3 and `k_sp` is the
/// solubility product in (mol m^-3)^2 (for AgCl, K_sp = 1.8e-10 (mol L^-1)^2 = 1.8e-4 (mol m^-3)^2).
///
/// Terms: PH-11-019
pub fn precipitate_equilibrium(
    c_metal: MolarConcentration,
    c_ligand: MolarConcentration,
    k_sp: f64,
) -> SolutionsResult<PrecipitateState> {
    nonnegative(c_metal.value(), "metal concentration")?;
    nonnegative(c_ligand.value(), "ligand concentration")?;
    positive(k_sp, "solubility product")?;
    let cm = c_metal.value();
    let cl = c_ligand.value();
    let limit = cm.min(cl);
    let residual = |x: f64| (cm - x) * (cl - x) - k_sp;
    if residual(0.0) <= 0.0 {
        return Ok(PrecipitateState {
            precipitate: MolarConcentration::new(0.0),
            metal: c_metal,
            ligand: c_ligand,
        });
    }
    // At x = limit the product (cm-x)(cl-x) is <= 0 < k_sp, so the root is bracketed.
    let (mut lo, mut hi) = (0.0_f64, limit);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if residual(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let x = 0.5 * (lo + hi);
    Ok(PrecipitateState {
        precipitate: MolarConcentration::new(x),
        metal: MolarConcentration::new(cm - x),
        ligand: MolarConcentration::new(cl - x),
    })
}

/// Solubility product from the saturated 1:1 concentrations: K_sp = c^2.
///
/// Terms: PH-11-019
pub fn ksp_from_solubility(solubility: MolarConcentration) -> SolutionsResult<f64> {
    nonnegative(solubility.value(), "solubility")?;
    Ok(solubility.value() * solubility.value())
}

// ---------------------------------------------------------------------------
// PH-11-039: complex formation
// ---------------------------------------------------------------------------

/// Concentrations of a 1:1 metal–ligand complex at equilibrium, mol m^-3.
///
/// Terms: PH-11-039
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComplexState {
    /// Free metal ion, mol m^-3.
    pub metal: MolarConcentration,
    /// Free ligand, mol m^-3.
    pub ligand: MolarConcentration,
    /// Complex ML, mol m^-3.
    pub complex: MolarConcentration,
}

/// Solves `K_f = [ML] / ([M][L])` with `K_f` in m^3 mol^-1 by Newton iteration on `x = [ML]`.
///
/// Terms: PH-11-039
pub fn complex_1to1(
    metal_total: MolarConcentration,
    ligand_total: MolarConcentration,
    k_f: f64,
) -> SolutionsResult<ComplexState> {
    nonnegative(metal_total.value(), "metal total")?;
    nonnegative(ligand_total.value(), "ligand total")?;
    positive(k_f, "formation constant")?;
    let m0 = metal_total.value();
    let l0 = ligand_total.value();
    if m0 == 0.0 || l0 == 0.0 {
        return Ok(ComplexState {
            metal: metal_total,
            ligand: ligand_total,
            complex: MolarConcentration::new(0.0),
        });
    }
    let f = |x: f64| k_f * (m0 - x) * (l0 - x) - x;
    let df = |x: f64| -k_f * (m0 + l0 - 2.0 * x) - 1.0;
    let limit = m0.min(l0);
    let mut x = limit * 0.5;
    for _ in 0..80 {
        let step = f(x) / df(x);
        x -= step;
        if x < 0.0 {
            x = 0.0;
        }
        if x > limit {
            x = limit;
        }
        if step.abs() <= 1e-14 * (1.0 + x) {
            break;
        }
    }
    if !x.is_finite() {
        return Err(SolutionsError::NotConverged("complex equilibrium"));
    }
    Ok(ComplexState {
        metal: MolarConcentration::new(m0 - x),
        ligand: MolarConcentration::new(l0 - x),
        complex: MolarConcentration::new(x),
    })
}

// ---------------------------------------------------------------------------
// PH-11-042: salting out (Setschenow)
// ---------------------------------------------------------------------------

/// Solubility with salt added: `log10(s0 / s) = k_s C_s`.
///
/// `s0` mol m^-3, `k_s` m^3 mol^-1, `salt` mol m^-3.
///
/// Terms: PH-11-042
pub fn setschemow_solubility(
    s0: MolarConcentration,
    k_s: f64,
    salt: MolarConcentration,
) -> SolutionsResult<MolarConcentration> {
    positive(s0.value(), "salt-free solubility")?;
    if !k_s.is_finite() {
        return Err(SolutionsError::InvalidInput("Setschenow constant"));
    }
    nonnegative(salt.value(), "salt concentration")?;
    let log10_ratio = k_s * salt.value();
    Ok(MolarConcentration::new(
        s0.value() * 10.0_f64.powf(-log10_ratio),
    ))
}

/// Dissolved and precipitated solute after salting out, mol m^-3.
///
/// Terms: PH-11-042
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaltingState {
    /// Solute remaining in solution, mol m^-3.
    pub dissolved: MolarConcentration,
    /// Solute precipitated, mol m^-3.
    pub precipitated: MolarConcentration,
}

/// Mass balance of salting out for a total solute concentration `total`.
///
/// Terms: PH-11-042
pub fn salting_out_state(
    total: MolarConcentration,
    s0: MolarConcentration,
    k_s: f64,
    salt: MolarConcentration,
) -> SolutionsResult<SaltingState> {
    nonnegative(total.value(), "total solute")?;
    let s = setschemow_solubility(s0, k_s, salt)?.value();
    let dissolved = total.value().min(s);
    Ok(SaltingState {
        dissolved: MolarConcentration::new(dissolved),
        precipitated: MolarConcentration::new(total.value() - dissolved),
    })
}

// ---------------------------------------------------------------------------
// PH-11-043 / PH-11-044: deliquescence and efflorescence
// ---------------------------------------------------------------------------

/// Deliquescence fraction: 1 when RH > DRH, else 0 (T0 threshold of PH-11-043).
///
/// `rh_percent` and `drh_percent` are percent relative humidity (0..100).
///
/// Terms: PH-11-043
pub fn deliquescence_fraction(rh_percent: f64, drh_percent: f64) -> SolutionsResult<f64> {
    if !(0.0..=100.0).contains(&rh_percent) || !(0.0..=100.0).contains(&drh_percent) {
        return Err(SolutionsError::InvalidInput("relative humidity in percent"));
    }
    Ok(if rh_percent > drh_percent { 1.0 } else { 0.0 })
}

/// Equilibrium water activity of a saturated solution from the deliquescence RH (percent).
///
/// Terms: PH-11-043
pub fn saturated_water_activity(drh_percent: f64) -> SolutionsResult<f64> {
    if !(0.0..=100.0).contains(&drh_percent) {
        return Err(SolutionsError::InvalidInput("DRH"));
    }
    Ok(drh_percent / 100.0)
}

/// Efflorescence dehydration rate factor `max(1 - RH / ERH, 0)` in s^-1 when multiplied by k.
///
/// Terms: PH-11-044
pub fn efflorescence_rate_factor(rh_percent: f64, erh_percent: f64) -> SolutionsResult<f64> {
    if !(0.0..=100.0).contains(&rh_percent) {
        return Err(SolutionsError::InvalidInput("relative humidity in percent"));
    }
    positive(erh_percent, "efflorescence RH")?;
    if erh_percent > 100.0 {
        return Err(SolutionsError::InvalidInput("efflorescence RH"));
    }
    Ok((1.0 - rh_percent / erh_percent).max(0.0))
}

/// Analytic remaining hydrate-water fraction under `d theta/dt = -k f theta`.
///
/// Terms: PH-11-044
pub fn efflorescence_analytic(
    theta0: f64,
    k: f64,
    rh_percent: f64,
    erh_percent: f64,
    time: Time,
) -> SolutionsResult<f64> {
    nonnegative(theta0, "initial water fraction")?;
    nonnegative(k, "dehydration rate")?;
    nonnegative(time.value(), "time")?;
    let factor = efflorescence_rate_factor(rh_percent, erh_percent)?;
    Ok(theta0 * (-k * factor * time.value()).exp())
}

/// RK4 integration of `d theta/dt = -k f theta`, returning `(time, theta)` samples.
///
/// Terms: PH-11-044
pub fn efflorescence_rk4(
    theta0: f64,
    k: f64,
    rh_percent: f64,
    erh_percent: f64,
    dt: Time,
    steps: usize,
) -> SolutionsResult<Vec<(Time, f64)>> {
    nonnegative(theta0, "initial water fraction")?;
    nonnegative(k, "dehydration rate")?;
    positive(dt.value(), "time step")?;
    let factor = efflorescence_rate_factor(rh_percent, erh_percent)?;
    let rate = k * factor;
    let h = dt.value();
    let mut theta = theta0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), theta));
    let rhs = |x: f64| -rate * x;
    for i in 1..=steps {
        let k1 = rhs(theta);
        let k2 = rhs(theta + 0.5 * h * k1);
        let k3 = rhs(theta + 0.5 * h * k2);
        let k4 = rhs(theta + h * k3);
        theta += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((Time::new(i as f64 * h), theta));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-11-061: supercritical fluid (Peng–Robinson)
// ---------------------------------------------------------------------------

/// Peng–Robinson equation-of-state parameters for one substance.
///
/// Terms: PH-11-061
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PengRobinson {
    /// Critical temperature, K.
    pub critical_temperature: Temperature,
    /// Critical pressure, Pa.
    pub critical_pressure: Pressure,
    /// Acentric factor (dimensionless).
    pub acentric: f64,
}

/// Peng–Robinson pressure P(T, V) in Pa for molar volume `v_m` in m^3 mol^-1.
///
/// Terms: PH-11-061
pub fn peng_robinson_pressure(
    eos: &PengRobinson,
    temperature: Temperature,
    v_m: Volume,
    r: f64,
) -> SolutionsResult<Pressure> {
    positive(temperature.value(), "temperature")?;
    positive(v_m.value(), "molar volume")?;
    positive(r, "gas constant")?;
    let tc = positive(eos.critical_temperature.value(), "critical temperature")?;
    let pc = positive(eos.critical_pressure.value(), "critical pressure")?;
    if !eos.acentric.is_finite() {
        return Err(SolutionsError::InvalidInput("acentric factor"));
    }
    let kappa = 0.37464 + 1.54226 * eos.acentric - 0.26992 * eos.acentric * eos.acentric;
    let a0 = 0.45724 * r * r * tc * tc / pc;
    let b = 0.07780 * r * tc / pc;
    let v = v_m.value();
    if v <= b {
        return Err(SolutionsError::InvalidInput("molar volume below covolume"));
    }
    let tr = temperature.value() / tc;
    let alpha = (1.0 + kappa * (1.0 - tr.sqrt())).powi(2);
    let a = a0 * alpha;
    let p = r * temperature.value() / (v - b) - a / (v * (v + b) + b * (v - b));
    Ok(Pressure::new(p))
}

/// Compressibility factor Z of a supercritical fluid from the Peng–Robinson cubic.
///
/// Solves the cubic by Newton iteration from Z = 1; valid for T > T_c where the isotherm has a
/// single real root.
///
/// Terms: PH-11-061
pub fn peng_robinson_z(
    eos: &PengRobinson,
    temperature: Temperature,
    pressure: Pressure,
    r: f64,
) -> SolutionsResult<f64> {
    let tc = positive(eos.critical_temperature.value(), "critical temperature")?;
    let pc = positive(eos.critical_pressure.value(), "critical pressure")?;
    let t = positive(temperature.value(), "temperature")?;
    let p = positive(pressure.value(), "pressure")?;
    positive(r, "gas constant")?;
    if t <= tc {
        return Err(SolutionsError::InvalidInput(
            "PR cubic root used above Tc only",
        ));
    }
    if !eos.acentric.is_finite() {
        return Err(SolutionsError::InvalidInput("acentric factor"));
    }
    let kappa = 0.37464 + 1.54226 * eos.acentric - 0.26992 * eos.acentric * eos.acentric;
    let a0 = 0.45724 * r * r * tc * tc / pc;
    let b = 0.07780 * r * tc / pc;
    let alpha = (1.0 + kappa * (1.0 - (t / tc).sqrt())).powi(2);
    let a = a0 * alpha;
    let a_cap = a * p / (r * r * t * t);
    let b_cap = b * p / (r * t);
    let f = |z: f64| {
        z * z * z - (1.0 - b_cap) * z * z + (a_cap - 3.0 * b_cap * b_cap - 2.0 * b_cap) * z
            - (a_cap * b_cap - b_cap * b_cap - b_cap * b_cap * b_cap)
    };
    let df = |z: f64| {
        3.0 * z * z - 2.0 * (1.0 - b_cap) * z + (a_cap - 3.0 * b_cap * b_cap - 2.0 * b_cap)
    };
    let mut z = 1.0;
    for _ in 0..100 {
        let step = f(z) / df(z);
        z -= step;
        if step.abs() < 1e-14 * (1.0 + z) {
            return Ok(z);
        }
    }
    Err(SolutionsError::NotConverged("PR compressibility root"))
}

/// Molar volume of a supercritical fluid from Peng–Robinson, m^3 mol^-1.
///
/// Terms: PH-11-061
pub fn peng_robinson_molar_volume(
    eos: &PengRobinson,
    temperature: Temperature,
    pressure: Pressure,
    r: f64,
) -> SolutionsResult<Volume> {
    let z = peng_robinson_z(eos, temperature, pressure, r)?;
    Ok(Volume::new(z * r * temperature.value() / pressure.value()))
}

/// Density of a supercritical fluid from Peng–Robinson, kg m^-3.
///
/// Terms: PH-11-061
pub fn peng_robinson_density(
    eos: &PengRobinson,
    temperature: Temperature,
    pressure: Pressure,
    molar_mass: f64,
    r: f64,
) -> SolutionsResult<Density> {
    positive(molar_mass, "molar mass")?;
    let v = peng_robinson_molar_volume(eos, temperature, pressure, r)?.value();
    Ok(Density::new(molar_mass / v))
}

/// Phase classification of a pure fluid: supercritical iff T > T_c and P > P_c.
///
/// Terms: PH-11-061
pub fn is_supercritical(
    eos: &PengRobinson,
    temperature: Temperature,
    pressure: Pressure,
) -> SolutionsResult<bool> {
    positive(temperature.value(), "temperature")?;
    positive(pressure.value(), "pressure")?;
    let tc = positive(eos.critical_temperature.value(), "critical temperature")?;
    let pc = positive(eos.critical_pressure.value(), "critical pressure")?;
    Ok(temperature.value() > tc && pressure.value() > pc)
}

/// Critical molar volume used by Peng–Robinson: V_c = Z_c R T_c / P_c with Z_c = 0.30740.
///
/// Terms: PH-11-061
pub fn peng_robinson_critical_volume(eos: &PengRobinson, r: f64) -> SolutionsResult<Volume> {
    let tc = positive(eos.critical_temperature.value(), "critical temperature")?;
    let pc = positive(eos.critical_pressure.value(), "critical pressure")?;
    positive(r, "gas constant")?;
    Ok(Volume::new(0.30740 * r * tc / pc))
}

// ---------------------------------------------------------------------------
// PH-11-062: temperature dependence of solubility (van 't Hoff)
// ---------------------------------------------------------------------------

/// Solute mole fraction at temperature T from the integrated van 't Hoff equation:
/// `ln x(T) = ln x0 - (Delta H / R)(1/T - 1/T0)`.
///
/// `x0` dimensionless, `delta_h` J mol^-1 (positive for endothermic dissolution),
/// `r` J mol^-1 K^-1.
///
/// Terms: PH-11-062
pub fn vant_hoff_fraction(
    x0: f64,
    delta_h: MolarEnergy,
    r: f64,
    t0: Temperature,
    temperature: Temperature,
) -> SolutionsResult<f64> {
    positive(x0, "reference mole fraction")?;
    if x0 >= 1.0 {
        return Err(SolutionsError::InvalidInput("mole fraction below 1"));
    }
    positive(t0.value(), "reference temperature")?;
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    if !delta_h.value().is_finite() {
        return Err(SolutionsError::InvalidInput("dissolution enthalpy"));
    }
    let exponent = -delta_h.value() / r * (1.0 / temperature.value() - 1.0 / t0.value());
    let x = x0 * exponent.exp();
    if x >= 1.0 {
        return Err(SolutionsError::NotConverged("mole fraction reached 1"));
    }
    Ok(x)
}

/// RK4 integration of `d ln x / dT = Delta H / (R T^2)` from T0 to T_end.
///
/// Terms: PH-11-062
pub fn vant_hoff_rk4(
    x0: f64,
    delta_h: MolarEnergy,
    r: f64,
    t0: Temperature,
    t_end: Temperature,
    steps: usize,
) -> SolutionsResult<Vec<(Temperature, f64)>> {
    positive(x0, "reference mole fraction")?;
    positive(t0.value(), "reference temperature")?;
    positive(t_end.value(), "end temperature")?;
    positive(r, "gas constant")?;
    if steps == 0 {
        return Err(SolutionsError::InvalidInput("steps"));
    }
    let h = (t_end.value() - t0.value()) / steps as f64;
    let mut lnx = x0.ln();
    let mut out = Vec::with_capacity(steps + 1);
    out.push((t0, x0));
    let rhs = |t: f64| delta_h.value() / (r * t * t);
    for i in 1..=steps {
        let t = t0.value() + (i as f64 - 1.0) * h;
        let k1 = rhs(t);
        let k2 = rhs(t + 0.5 * h);
        let k3 = rhs(t + 0.5 * h);
        let k4 = rhs(t + h);
        lnx += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        let x = lnx.exp();
        if !(x.is_finite() && x < 1.0) {
            return Err(SolutionsError::NotConverged("van 't Hoff mole fraction"));
        }
        out.push((Temperature::new(t + h), x));
    }
    Ok(out)
}

/// Moles of solute from its mole fraction and the fixed moles of solvent.
///
/// Terms: PH-11-062
pub fn moles_from_mole_fraction(
    x: f64,
    solvent_moles: AmountOfSubstance,
) -> SolutionsResult<AmountOfSubstance> {
    if !(x.is_finite() && (0.0..1.0).contains(&x)) {
        return Err(SolutionsError::InvalidInput("mole fraction in [0,1)"));
    }
    nonnegative(solvent_moles.value(), "solvent moles")?;
    Ok(AmountOfSubstance::new(
        solvent_moles.value() * x / (1.0 - x),
    ))
}

// ---------------------------------------------------------------------------
// PH-11-063: gas solubility (Henry's law)
// ---------------------------------------------------------------------------

/// Henry's law molality `c = k_H p`.
///
/// `k_h` is in mol kg^-1 Pa^-1 and `partial_pressure` in Pa.
///
/// Terms: PH-11-063
pub fn henry_molality(k_h: f64, partial_pressure: Pressure) -> SolutionsResult<Molality> {
    positive(k_h, "Henry constant")?;
    nonnegative(partial_pressure.value(), "partial pressure")?;
    Ok(Molality::new(k_h * partial_pressure.value()))
}

/// Pressure of a closed liquid + headspace system in equilibrium with Henry's law:
/// `n_total = m_w k_H p + p V_g / (R T)`.
///
/// Terms: PH-11-063
pub fn henry_closed_pressure(
    total: AmountOfSubstance,
    liquid_mass: Mass,
    headspace: Volume,
    k_h: f64,
    temperature: Temperature,
    r: f64,
) -> SolutionsResult<Pressure> {
    nonnegative(total.value(), "total gas amount")?;
    nonnegative(liquid_mass.value(), "liquid mass")?;
    nonnegative(headspace.value(), "headspace volume")?;
    positive(k_h, "Henry constant")?;
    positive(temperature.value(), "temperature")?;
    positive(r, "gas constant")?;
    let capacity = liquid_mass.value() * k_h + headspace.value() / (r * temperature.value());
    if !(capacity.is_finite() && capacity > 0.0) {
        return Err(SolutionsError::InvalidInput("capacity"));
    }
    Ok(Pressure::new(total.value() / capacity))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, rel: f64) {
        assert!((a - b).abs() <= rel * b.abs().max(1e-30), "{a} vs {b}");
    }

    #[test]
    fn dissolution_matches_analytic_and_saturation_is_zero() {
        let k = 0.02;
        let cs = MolarConcentration::new(100.0);
        let c0 = MolarConcentration::new(0.0);
        let dt = Time::new(0.1);
        let path = dissolution_rk4(k, cs, c0, dt, 500).expect("rk4");
        let last = path[path.len() - 1];
        let exact = dissolution_analytic(k, cs, c0, last.0).expect("analytic");
        near(last.1.value(), exact.value(), 1e-10);
        let rate = noyes_whitney_rate(
            DiffusionCoefficient::new(1e-9),
            Area::new(1e-4),
            cs,
            cs,
            Length::new(1e-4),
        )
        .expect("rate");
        assert_eq!(rate.value(), 0.0);
    }

    #[test]
    fn nucleation_barrier_is_a_stationary_point() {
        let gamma = SurfaceTension::new(0.03);
        let vm = Volume::new(4.48e-29);
        let kb = 1.380649e-23;
        let t = Temperature::new(300.0);
        let nuc = classical_nucleation(gamma, vm, 2.0, t, kb).expect("nucleus");
        let dr = Length::new(nuc.radius.value() * 1e-5);
        let rp = Length::new(nuc.radius.value() + dr.value());
        let rm = Length::new(nuc.radius.value() - dr.value());
        let gp = nucleus_free_energy(rp, gamma, vm, 2.0, t, kb).expect("g+");
        let gm = nucleus_free_energy(rm, gamma, vm, 2.0, t, kb).expect("g-");
        let g0 = nucleus_free_energy(nuc.radius, gamma, vm, 2.0, t, kb).expect("g0");
        assert!((gp.value() - gm.value()).abs() < 1e-12 * nuc.barrier.value().max(1.0));
        near(g0.value(), nuc.barrier.value(), 1e-12);
    }

    #[test]
    fn wulff_isotropic_shape_has_equal_vertex_radii() {
        let poly = wulff_polygon(1.0, 1.0).expect("polygon");
        let r0 = (poly[0].0 * poly[0].0 + poly[0].1 * poly[0].1).sqrt();
        for (x, y) in poly {
            near((x * x + y * y).sqrt(), r0, 1e-12);
        }
        near(
            wulff_area(1.0, 1.0).expect("area"),
            4.0 - 2.0 * (2.0 - 2.0_f64.sqrt()).powi(2),
            1e-12,
        );
    }

    #[test]
    fn precipitation_equilibrium_satisfies_ksp_and_balance() {
        let cm = MolarConcentration::new(0.5);
        let cl = MolarConcentration::new(0.5);
        let ksp = 1.8e-4;
        let st = precipitate_equilibrium(cm, cl, ksp).expect("state");
        near(st.metal.value() * st.ligand.value(), ksp, 1e-12);
        near(st.metal.value() + st.precipitate.value(), cm.value(), 1e-12);
        near(
            st.ligand.value() + st.precipitate.value(),
            cl.value(),
            1e-12,
        );
    }

    #[test]
    fn complex_equilibrium_matches_card_example() {
        // K_f = 1e4 M^-1 = 10 m^3 mol^-1, 1 mM each = 1 mol m^-3 each.
        let st = complex_1to1(
            MolarConcentration::new(1.0),
            MolarConcentration::new(1.0),
            10.0,
        )
        .expect("complex");
        near(st.complex.value(), 0.7298, 1e-4);
        near(st.metal.value() + st.complex.value(), 1.0, 1e-12);
    }

    #[test]
    fn humidity_and_solubility_checks() {
        let s = setschemow_solubility(
            MolarConcentration::new(1000.0),
            0.1,
            MolarConcentration::new(500.0),
        )
        .expect("solubility");
        near((1000.0_f64 / s.value()).log10(), 0.1 * 500.0, 1e-12);
        assert_eq!(deliquescence_fraction(75.3, 75.3).expect("f"), 0.0);
        assert_eq!(deliquescence_fraction(75.4, 75.3).expect("f"), 1.0);
        let path = efflorescence_rk4(1.0, 0.01, 30.0, 60.0, Time::new(1.0), 200).expect("rk4");
        let exact =
            efflorescence_analytic(1.0, 0.01, 30.0, 60.0, path[path.len() - 1].0).expect("exact");
        near(path[path.len() - 1].1, exact, 1e-9);
    }

    #[test]
    fn supercritical_eos_and_solubility_limits() {
        let co2 = PengRobinson {
            critical_temperature: Temperature::new(304.13),
            critical_pressure: Pressure::new(7.3773e6),
            acentric: 0.22394,
        };
        let r = 8.314462618;
        let z =
            peng_robinson_z(&co2, Temperature::new(313.15), Pressure::new(10.0e6), r).expect("z");
        let v =
            peng_robinson_molar_volume(&co2, Temperature::new(313.15), Pressure::new(10.0e6), r)
                .expect("v");
        near(
            peng_robinson_pressure(&co2, Temperature::new(313.15), v, r)
                .expect("p")
                .value(),
            10.0e6,
            1e-9,
        );
        assert!((z - 0.5).abs() < 0.5);
        assert!(is_supercritical(&co2, Temperature::new(310.0), Pressure::new(8.0e6)).expect("c"));
        let x0 = 0.0533;
        let x = vant_hoff_fraction(
            x0,
            MolarEnergy::new(26.0e3),
            r,
            Temperature::new(293.15),
            Temperature::new(303.15),
        )
        .expect("x");
        assert!(x > x0);
        let same = vant_hoff_fraction(
            x0,
            MolarEnergy::new(0.0),
            r,
            Temperature::new(293.15),
            Temperature::new(373.15),
        )
        .expect("x");
        near(same, x0, 1e-12);
        let c = henry_molality(0.034 / 1.0e5, Pressure::new(2.0e5)).expect("c");
        near(c.value(), 0.068, 1e-12);
    }
}
