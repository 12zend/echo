//! Fire dynamics: ignition, pyrolysis, smouldering, extinction, reignition, thermal runaway,
//! fire spread, charring, ash, suppression and melting/dripping (§12).
//!
//! Models are the T0–T1 tiers of the PH-12 cards. Public physical quantities use the typed SI
//! units of `echo_core::units`; heat flux, volumetric heating and transport coefficients use
//! dimensioned aliases below.
//!
//! Terms: PH-12-001, PH-12-011, PH-12-012, PH-12-015, PH-12-016, PH-12-017, PH-12-023,
//! PH-12-024, PH-12-025, PH-12-033, PH-12-036

use core::f64::consts::PI;
use core::fmt;

use echo_core::units::{
    Area, Density, Dim, Energy, Frequency, Length, Mass, Power, Quantity, Temperature, Time,
    Velocity, Volume,
};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

/// Volumetric heat release, W m^-3.
///
/// Terms: PH-12-001, PH-12-017
pub type VolumetricHeating<T = f64> = Quantity<Dim<N1, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Volumetric heat-transfer coefficient, W m^-3 K^-1.
///
/// Terms: PH-12-001, PH-12-017
pub type VolumetricHeatTransfer<T = f64> = Quantity<Dim<N1, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Heat flux, W m^-2.
///
/// Terms: PH-12-023, PH-12-036
pub type HeatFlux<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Thermal conductivity, W m^-1 K^-1.
///
/// Terms: PH-12-023
pub type ThermalConductivity<T = f64> = Quantity<Dim<P1, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Specific heat capacity, J kg^-1 K^-1.
///
/// Terms: PH-12-023, PH-12-033, PH-12-036
pub type SpecificHeat<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, N1, Z0, Z0>, T>;

/// Molar energy, J mol^-1.
///
/// Terms: PH-12-011
pub type MolarEnergy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, N1, Z0>, T>;

/// Molar gas constant R = k_B N_A, J mol^-1 K^-1 (SI 2019 defining values).
///
/// Terms: PH-12-011
pub const GAS_CONSTANT: f64 = 8.314_462_618;

/// Stefan–Boltzmann constant σ, W m^-2 K^-4 (CODATA 2022 derived exact value).
///
/// Terms: PH-12-012
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419_184e-8;

/// Error of a fire-dynamics model.
///
/// Terms: PH-12-001
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FireError {
    /// A parameter is non-finite or outside the domain of the model.
    InvalidInput(&'static str),
    /// An iteration did not converge.
    NotConverged(&'static str),
}

impl fmt::Display for FireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(m) => write!(f, "invalid input: {m}"),
            Self::NotConverged(m) => write!(f, "not converged: {m}"),
        }
    }
}

impl std::error::Error for FireError {}

/// Result type of this module.
///
/// Terms: PH-12-001
pub type FireResult<T> = core::result::Result<T, FireError>;

fn positive(v: f64, name: &'static str) -> FireResult<f64> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(FireError::InvalidInput(name))
    }
}

// ---------------------------------------------------------------------------
// PH-12-001 / PH-12-016: Semenov thermal ignition and reignition
// ---------------------------------------------------------------------------

/// Lumped (Semenov) heat balance: `q_g(T) = Q A exp(−E/(R T))`, `q_l(T) = h (T − T_a)`.
///
/// `q_a = Q A` is the volumetric heat-release prefactor (W m^-3) and the activation temperature
/// `E/R` is a [`Temperature`]. The tangent condition `q_g = q_l` and `dq_g/dT = h` gives
/// `T_c − T_a = T_c^2 / (E/R)`.
///
/// Terms: PH-12-001, PH-12-016, PH-12-017
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Semenov {
    q_a: f64,
    activation_temperature: Temperature,
    heat_loss: f64,
}

impl Semenov {
    /// Creates the heat balance. `q_a` and `h` are W m^-3 and W m^-3 K^-1, both positive.
    ///
    /// Terms: PH-12-001
    pub fn new(
        q_a: VolumetricHeating,
        activation_temperature: Temperature,
        heat_loss: VolumetricHeatTransfer,
    ) -> FireResult<Self> {
        positive(q_a.value(), "q_a")?;
        positive(activation_temperature.value(), "activation temperature")?;
        positive(heat_loss.value(), "heat loss coefficient")?;
        Ok(Self {
            q_a: q_a.value(),
            activation_temperature,
            heat_loss: heat_loss.value(),
        })
    }

    /// Volumetric heat generation at `t`, W m^-3.
    ///
    /// Terms: PH-12-001
    pub fn generation(&self, t: Temperature) -> VolumetricHeating {
        let ta = self.activation_temperature.value();
        VolumetricHeating::new(self.q_a * (-ta / t.value()).exp())
    }

    /// Volumetric heat loss `h (T − T_a)`, W m^-3.
    ///
    /// Terms: PH-12-001
    pub fn loss(&self, t: Temperature, ambient: Temperature) -> VolumetricHeating {
        VolumetricHeating::new(self.heat_loss * (t.value() - ambient.value()))
    }

    /// Tangency temperature from the quadratic `T_c^2 / T_act − T_c + T_a = 0` (lower root).
    ///
    /// Terms: PH-12-001, PH-12-016, PH-12-017
    pub fn tangency_temperature(&self, ambient: Temperature) -> FireResult<Temperature> {
        let ta = self.activation_temperature.value();
        let a = ambient.value();
        positive(a, "ambient temperature")?;
        let disc = 1.0 - 4.0 * a / ta;
        if disc < 0.0 {
            return Err(FireError::InvalidInput(
                "ambient above Tangency existence limit E/(4R)",
            ));
        }
        Ok(Temperature::new(0.5 * ta * (1.0 - disc.sqrt())))
    }

    /// Critical heat-transfer coefficient at `ambient`: `h_c = dq_g/dT` at the tangency point.
    ///
    /// Terms: PH-12-001, PH-12-016, PH-12-017
    pub fn critical_heat_loss(&self, ambient: Temperature) -> FireResult<f64> {
        let tc = self.tangency_temperature(ambient)?.value();
        let ta = self.activation_temperature.value();
        let dq = self.q_a * ta / (tc * tc) * (-ta / tc).exp();
        Ok(dq)
    }

    /// Whether the heat balance runs away (`h` below the critical value).
    ///
    /// Terms: PH-12-001, PH-12-016, PH-12-017
    pub fn runs_away(&self, ambient: Temperature) -> FireResult<bool> {
        Ok(self.heat_loss < self.critical_heat_loss(ambient)?)
    }

    /// Minimum of `q_g(T) − q_l(T)` over `T_a < T < T_a + 0.05 T_act`, by golden-section search.
    ///
    /// Used as an independent numeric check of the analytic tangency condition: at the critical
    /// heat loss the minimum (the tangent point) is zero.
    ///
    /// Terms: PH-12-001, PH-12-016
    pub fn min_net_heating(&self, ambient: Temperature) -> f64 {
        self.min_net_and_temperature(ambient).0
    }

    /// Temperature of the minimum of `q_g(T) − q_l(T)`, from the same golden-section search.
    ///
    /// Terms: PH-12-001, PH-12-016
    pub fn min_net_temperature(&self, ambient: Temperature) -> Temperature {
        self.min_net_and_temperature(ambient).1
    }

    fn min_net_and_temperature(&self, ambient: Temperature) -> (f64, Temperature) {
        let a = ambient.value();
        let span = 0.05 * self.activation_temperature.value();
        let f = |t: f64| {
            self.q_a * (-self.activation_temperature.value() / t).exp() - self.heat_loss * (t - a)
        };
        let (mut lo, mut hi) = (a + 1.0e-9 * span, a + span);
        let g = 0.5 * (5.0_f64.sqrt() - 1.0);
        let mut x1 = hi - g * (hi - lo);
        let mut x2 = lo + g * (hi - lo);
        let mut f1 = f(x1);
        let mut f2 = f(x2);
        for _ in 0..160 {
            if f1 < f2 {
                hi = x2;
                x2 = x1;
                f2 = f1;
                x1 = hi - g * (hi - lo);
                f1 = f(x1);
            } else {
                lo = x1;
                x1 = x2;
                f1 = f2;
                x2 = lo + g * (hi - lo);
                f2 = f(x2);
            }
        }
        if f1 <= f2 {
            (f1, Temperature::new(x1))
        } else {
            (f2, Temperature::new(x2))
        }
    }

    /// Time evolution `C dT/dt = q_g − h (T − T_a)` with classical RK4. `c_vol` is J m^-3 K^-1.
    ///
    /// Returns samples of `(time, temperature)`.
    ///
    /// Terms: PH-12-001, PH-12-016, PH-12-017
    pub fn integrate(
        &self,
        t0: Temperature,
        ambient: Temperature,
        c_vol: f64,
        dt: Time,
        steps: usize,
    ) -> FireResult<Vec<(Time, Temperature)>> {
        positive(c_vol, "volumetric heat capacity")?;
        positive(dt.value(), "time step")?;
        if steps == 0 || steps > 2_000_000 {
            return Err(FireError::InvalidInput("steps"));
        }
        let rate = |t: f64| {
            (self.q_a * (-self.activation_temperature.value() / t).exp()
                - self.heat_loss * (t - ambient.value()))
                / c_vol
        };
        let h = dt.value();
        let mut t = t0.value();
        let mut out = Vec::with_capacity(steps + 1);
        out.push((Time::new(0.0), Temperature::new(t)));
        for i in 1..=steps {
            let k1 = rate(t);
            let k2 = rate(t + 0.5 * h * k1);
            let k3 = rate(t + 0.5 * h * k2);
            let k4 = rate(t + h * k3);
            t += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            if !t.is_finite() || t > 1.0e7 {
                return Err(FireError::NotConverged("temperature blow-up"));
            }
            out.push((Time::new(i as f64 * h), Temperature::new(t)));
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// PH-12-017: Frank-Kamenetskii slab
// ---------------------------------------------------------------------------

/// Analytic critical Frank-Kamenetskii parameter for an infinite slab: `δ_c = 2α² / cosh²α`
/// with `coth α = α`.
///
/// Terms: PH-12-017, PH-11-054
pub fn fk_slab_delta_c_analytic() -> FireResult<f64> {
    // Solve coth(a) = a by Newton starting from the known bracket.
    let mut a = 1.2_f64;
    for _ in 0..50 {
        let coth = 1.0 / a.tanh();
        let f = coth - a;
        let df = -(1.0 / a.sinh().powi(2)) - 1.0;
        let next = a - f / df;
        if (next - a).abs() < 1.0e-14 {
            a = next;
            break;
        }
        a = next;
    }
    let c = a.cosh();
    Ok(2.0 * a * a / (c * c))
}

/// Dimensionless slab steady equation `θ'' + δ e^θ = 0`, `θ(±1) = 0`, `θ'(0) = 0`.
/// Returns the boundary value `θ(1)` for central temperature `theta0` and parameter `delta`.
fn fk_slab_shoot(theta0: f64, delta: f64, steps: usize) -> f64 {
    let h = 1.0 / steps as f64;
    let (mut th, mut dth) = (theta0, 0.0_f64);
    let acc = |t: f64| -delta * t.exp();
    for _ in 0..steps {
        let k1t = dth;
        let k1d = acc(th);
        let k2t = dth + 0.5 * h * k1d;
        let k2d = acc(th + 0.5 * h * k1t);
        let k3t = dth + 0.5 * h * k2d;
        let k3d = acc(th + 0.5 * h * k2t);
        let k4t = dth + h * k3d;
        let k4d = acc(th + h * k3t);
        th += h / 6.0 * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
        dth += h / 6.0 * (k1d + 2.0 * k2d + 2.0 * k3d + k4d);
        if th > 50.0 {
            return f64::INFINITY;
        }
    }
    th
}

/// δ on the lower branch for a given central temperature `theta0`, by bisection on θ(1)=0.
fn fk_slab_delta_for(theta0: f64, steps: usize) -> FireResult<f64> {
    let (mut lo, mut hi) = (0.0_f64, 10.0_f64);
    if fk_slab_shoot(theta0, hi, steps) > 0.0 {
        return Err(FireError::NotConverged("slab delta bracket"));
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if fk_slab_shoot(theta0, mid, steps) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Numeric critical Frank-Kamenetskii parameter: maximum over central temperature of δ(θ0),
/// each δ found by RK4 shooting of `θ'' + δ e^θ = 0`.
///
/// Terms: PH-12-017, PH-11-054
pub fn fk_slab_delta_c_shooting() -> FireResult<f64> {
    let mut best = (0.0_f64, 0.0_f64);
    // Coarse scan then golden refinement around the maximum.
    let mut theta = 0.2_f64;
    let mut best_theta = theta;
    while theta < 4.0 {
        let d = fk_slab_delta_for(theta, 200)?;
        if d > best.0 {
            best = (d, theta);
            best_theta = theta;
        }
        theta += 0.1;
    }
    let (mut lo, mut hi) = (best_theta - 0.15, best_theta + 0.15);
    let g = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut x1 = hi - g * (hi - lo);
    let mut x2 = lo + g * (hi - lo);
    let mut f1 = fk_slab_delta_for(x1, 400)?;
    let mut f2 = fk_slab_delta_for(x2, 400)?;
    for _ in 0..40 {
        if f1 > f2 {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - g * (hi - lo);
            f1 = fk_slab_delta_for(x1, 400)?;
        } else {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + g * (hi - lo);
            f2 = fk_slab_delta_for(x2, 400)?;
        }
    }
    Ok(f1.max(f2))
}

/// δ scaled by `r²`: `δ = Q E A r² exp(−E/(R T_a)) / (λ R T_a²)`, using
/// `δ = q_a T_act r² exp(−T_act/T_a) / (λ T_a²)` with `T_act = E/R`.
///
/// Terms: PH-12-017
pub fn fk_delta(
    q_a: VolumetricHeating,
    activation_temperature: Temperature,
    radius: Length,
    ambient: Temperature,
    conductivity: ThermalConductivity,
) -> FireResult<f64> {
    positive(q_a.value(), "q_a")?;
    positive(activation_temperature.value(), "activation temperature")?;
    positive(radius.value(), "radius")?;
    positive(ambient.value(), "ambient temperature")?;
    positive(conductivity.value(), "conductivity")?;
    let ta = activation_temperature.value();
    let t = ambient.value();
    Ok(
        q_a.value() * ta * radius.value().powi(2) * (-ta / t).exp()
            / (conductivity.value() * t * t),
    )
}

// ---------------------------------------------------------------------------
// PH-12-011: pyrolysis gas
// ---------------------------------------------------------------------------

/// Mass remaining after a first-order Arrhenius pyrolysis at constant temperature:
/// `m(t) = m0 exp(−k t)`.
///
/// Terms: PH-12-011
pub fn pyrolysis_remaining(m0: Mass, k: Frequency, t: Time) -> Mass {
    Mass::new(m0.value() * (-k.value() * t.value()).exp())
}

/// First-order rate constant `k(T) = A exp(−E/(R T))`, s^-1.
///
/// `activation` is the Arrhenius activation energy (J mol^-1), `prefactor` is s^-1.
///
/// Terms: PH-12-011
pub fn arrhenius_rate(
    prefactor: f64,
    activation: MolarEnergy,
    temperature: Temperature,
) -> FireResult<Frequency> {
    positive(prefactor, "prefactor")?;
    positive(activation.value(), "activation energy")?;
    positive(temperature.value(), "temperature")?;
    Ok(Frequency::new(
        prefactor * (-activation.value() / (GAS_CONSTANT * temperature.value())).exp(),
    ))
}

/// Ratio `k(T2)/k(T1) = exp((E/R)(1/T1 − 1/T2))`.
///
/// Terms: PH-12-011
pub fn arrhenius_ratio(
    activation: MolarEnergy,
    t1: Temperature,
    t2: Temperature,
) -> FireResult<f64> {
    positive(activation.value(), "activation energy")?;
    positive(t1.value(), "t1")?;
    positive(t2.value(), "t2")?;
    Ok((activation.value() / GAS_CONSTANT * (1.0 / t1.value() - 1.0 / t2.value())).exp())
}

/// Integrates `dm/dt = −k m` by RK4 and returns `(time, mass)` samples.
///
/// Terms: PH-12-011
pub fn pyrolysis_integrate(
    m0: Mass,
    k: Frequency,
    dt: Time,
    steps: usize,
) -> FireResult<Vec<(Time, Mass)>> {
    positive(dt.value(), "time step")?;
    if steps == 0 || steps > 1_000_000 {
        return Err(FireError::InvalidInput("steps"));
    }
    let h = dt.value();
    let mut m = m0.value();
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), Mass::new(m)));
    for i in 1..=steps {
        let k1 = -k.value() * m;
        let k2 = -k.value() * (m + 0.5 * h * k1);
        let k3 = -k.value() * (m + 0.5 * h * k2);
        let k4 = -k.value() * (m + h * k3);
        m += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((Time::new(i as f64 * h), Mass::new(m)));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-12-012: smouldering combustion and incandescence
// ---------------------------------------------------------------------------

/// Spectral exitance of a black body, W m^-2 m^-1, Planck's law.
///
/// Terms: PH-12-012, PH-12-036
pub fn planck_exitance(wavelength_m: f64, t: Temperature) -> f64 {
    const H: f64 = 6.626_070_15e-34;
    const C: f64 = 299_792_458.0;
    const KB: f64 = 1.380_649e-23;
    let l = wavelength_m;
    2.0 * PI * H * C * C / l.powi(5) / ((H * C / (l * KB * t.value())).exp() - 1.0)
}

/// Fraction of black-body exitance in the visible band 380–780 nm at temperature `t`.
///
/// Numerically integrated on a 1 nm grid and divided by σ T^4.
///
/// Terms: PH-12-012
pub fn visible_fraction_blackbody(t: Temperature) -> FireResult<f64> {
    positive(t.value(), "temperature")?;
    let mut sum = 0.0_f64;
    for nm in 380..=780 {
        sum += planck_exitance(nm as f64 * 1.0e-9, t) * 1.0e-9;
    }
    Ok(sum / (STEFAN_BOLTZMANN * t.value().powi(4)))
}

// ---------------------------------------------------------------------------
// PH-12-015: extinction by stretch and flammability limits
// ---------------------------------------------------------------------------

/// Local stretch rate of a spherical flame `K = (2/R) dR/dt = 2 V / R`.
///
/// Terms: PH-12-015
pub fn spherical_stretch(radius: Length, radial_speed: Velocity) -> FireResult<Frequency> {
    positive(radius.value(), "radius")?;
    Ok(Frequency::new(2.0 * radial_speed.value() / radius.value()))
}

/// Flamelet extinction criterion by stretch: `K > K_ext`.
///
/// Terms: PH-12-015
pub fn extinguished_by_stretch(stretch: Frequency, stretch_extinction: Frequency) -> bool {
    stretch.value() > stretch_extinction.value()
}

/// Flammability check against volume-fraction limits (same unit as `x_f`, e.g. vol%).
///
/// Terms: PH-12-015
pub fn inside_flammability_limits(x_f: f64, lfl: f64, ufl: f64) -> bool {
    x_f.is_finite() && x_f >= lfl && x_f <= ufl
}

// ---------------------------------------------------------------------------
// PH-12-023: fire spread (thermally thick ignition)
// ---------------------------------------------------------------------------

/// Thermally thick solid ignition time under constant heat flux:
/// `t_ig = (π/4) k ρ c (T_ig − T_0)^2 / q''^2`.
///
/// Terms: PH-12-023
pub fn thick_solid_ignition_time(
    k: ThermalConductivity,
    rho: Density,
    c: SpecificHeat,
    t_ig: Temperature,
    t0: Temperature,
    q: HeatFlux,
) -> FireResult<Time> {
    positive(k.value(), "conductivity")?;
    positive(rho.value(), "density")?;
    positive(c.value(), "specific heat")?;
    positive(q.value(), "heat flux")?;
    let dt = t_ig.value() - t0.value();
    if dt <= 0.0 {
        return Err(FireError::InvalidInput("T_ig > T_0 required"));
    }
    Ok(Time::new(
        0.25 * PI * k.value() * rho.value() * c.value() * dt * dt / (q.value() * q.value()),
    ))
}

/// Mesh and time step of the 1D surface-heating calculation.
///
/// Terms: PH-12-023, PH-12-036
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceGrid {
    /// Cell size, m.
    pub dx: Length,
    /// Time step, s.
    pub dt: Time,
    /// Number of time steps.
    pub steps: usize,
    /// Number of spatial nodes.
    pub nodes: usize,
}

/// 1D explicit heat conduction in a semi-infinite solid under constant surface flux, returning
/// the surface temperature at each sample time.
///
/// `dx` is m, `dt` s, `steps` time steps. The surface boundary uses the ghost-cell flux
/// `q = k (T_0 − T_1)/(dx/2)`.
///
/// Terms: PH-12-023, PH-12-036
pub fn surface_heating_1d(
    k: ThermalConductivity,
    rho: Density,
    c: SpecificHeat,
    t0: Temperature,
    q: HeatFlux,
    grid: SurfaceGrid,
) -> FireResult<Vec<(Time, Temperature)>> {
    let SurfaceGrid {
        dx,
        dt,
        steps,
        nodes,
    } = grid;
    positive(k.value(), "conductivity")?;
    positive(rho.value(), "density")?;
    positive(c.value(), "specific heat")?;
    positive(dx.value(), "dx")?;
    positive(dt.value(), "dt")?;
    if nodes < 4 || steps == 0 || steps > 1_000_000 {
        return Err(FireError::InvalidInput("mesh or steps"));
    }
    let alpha = k.value() / (rho.value() * c.value());
    let r = alpha * dt.value() / (dx.value() * dx.value());
    if r > 0.5 {
        return Err(FireError::InvalidInput("diffusion number > 1/2"));
    }
    let mut temp = vec![t0.value(); nodes];
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), Temperature::new(temp[0])));
    for step in 1..=steps {
        let mut next = temp.clone();
        // Surface node: heat in from flux, conduction into node 1.
        let flux_term = 2.0 * q.value() * dx.value() / k.value();
        next[0] = temp[0] + r * flux_term + 2.0 * r * (temp[1] - temp[0]);
        for i in 1..nodes - 1 {
            next[i] = temp[i] + r * (temp[i + 1] - 2.0 * temp[i] + temp[i - 1]);
        }
        next[nodes - 1] = temp[nodes - 1] + r * (temp[nodes - 2] - temp[nodes - 1]);
        temp = next;
        out.push((
            Time::new(step as f64 * dt.value()),
            Temperature::new(temp[0]),
        ));
    }
    Ok(out)
}

/// Analytic surface temperature rise of a semi-infinite solid under constant flux:
/// `T_s − T_0 = 2 q sqrt(α t / π) / k`.
///
/// Terms: PH-12-023, PH-12-036
pub fn surface_temperature_analytic(
    k: ThermalConductivity,
    rho: Density,
    c: SpecificHeat,
    q: HeatFlux,
    t: Time,
) -> Temperature {
    let alpha = k.value() / (rho.value() * c.value());
    Temperature::new(2.0 * q.value() * (alpha * t.value() / PI).sqrt() / k.value())
}

// ---------------------------------------------------------------------------
// PH-12-024 / PH-12-025: charring and ash
// ---------------------------------------------------------------------------

/// Empirical charring depth of timber `d_c = β t`.
///
/// Terms: PH-12-024
pub fn char_depth(beta: Velocity, t: Time) -> Length {
    Length::new(beta.value() * t.value())
}

/// Ash mass from the inorganic mass fraction: `m_ash = w_ash m_0`.
///
/// Terms: PH-12-025
pub fn ash_mass(initial_dry_mass: Mass, ash_fraction: f64) -> FireResult<Mass> {
    if !(ash_fraction.is_finite() && (0.0..=1.0).contains(&ash_fraction)) {
        return Err(FireError::InvalidInput("ash fraction"));
    }
    Ok(Mass::new(ash_fraction * initial_dry_mass.value()))
}

/// Inorganic mass fraction in the remaining char: `w_char = m_ash / m_char`.
///
/// Terms: PH-12-025
pub fn ash_fraction_in_char(ash: Mass, char: Mass) -> FireResult<f64> {
    positive(ash.value(), "ash mass")?;
    positive(char.value(), "char mass")?;
    Ok(ash.value() / char.value())
}

// ---------------------------------------------------------------------------
// PH-12-033: suppression by water cooling
// ---------------------------------------------------------------------------

/// Heat needed per unit mass to heat liquid water from `t0` to boiling point and evaporate it:
/// `c_p (T_b − T_0) + h_fg`.
///
/// Terms: PH-12-033
pub fn water_specific_enthalpy(
    cp: SpecificHeat,
    t0: Temperature,
    tb: Temperature,
    h_fg_specific: f64,
) -> FireResult<f64> {
    positive(cp.value(), "cp")?;
    positive(h_fg_specific, "latent heat")?;
    let dt = tb.value() - t0.value();
    if dt < 0.0 {
        return Err(FireError::InvalidInput("T_b >= T_0 required"));
    }
    Ok(cp.value() * dt + h_fg_specific)
}

/// Water mass needed to absorb `power * time` completely: `m = Q t / [c_p ΔT + h_fg]`.
///
/// `h_fg_specific` is the latent heat per unit mass (J kg^-1).
///
/// Terms: PH-12-033
pub fn water_required(
    power: Power,
    time: Time,
    cp: SpecificHeat,
    t0: Temperature,
    tb: Temperature,
    h_fg_specific: f64,
) -> FireResult<Mass> {
    positive(power.value(), "power")?;
    positive(time.value(), "time")?;
    positive(h_fg_specific, "latent heat")?;
    let per_kg = water_specific_enthalpy(cp, t0, tb, h_fg_specific)?;
    Ok(Mass::new(power.value() * time.value() / per_kg))
}

// ---------------------------------------------------------------------------
// PH-12-036: melting and dripping (Tate's law)
// ---------------------------------------------------------------------------

/// Drop detachment mass from Tate's law: `m g = 2π r σ`.
///
/// Terms: PH-12-036
pub fn tate_drop_mass(radius: Length, surface_tension: f64, gravity: f64) -> FireResult<Mass> {
    positive(radius.value(), "radius")?;
    positive(surface_tension, "surface tension")?;
    positive(gravity, "gravity")?;
    Ok(Mass::new(
        2.0 * PI * radius.value() * surface_tension / gravity,
    ))
}

/// Latent heat of melting a mass: `m L_f`.
///
/// Terms: PH-12-036
pub fn melting_energy(mass: Mass, latent_heat_fusion: f64) -> FireResult<Energy> {
    positive(latent_heat_fusion, "latent heat of fusion")?;
    Ok(Energy::new(mass.value() * latent_heat_fusion))
}

/// Volume of a drop of mass `m` and density `rho`.
///
/// Terms: PH-12-036
pub fn drop_volume(mass: Mass, rho: Density) -> FireResult<Volume> {
    positive(rho.value(), "density")?;
    Ok(Volume::new(mass.value() / rho.value()))
}

/// Cross-section area helper for tests and labs.
///
/// Terms: PH-12-036
pub fn disk_area(radius: Length) -> Area {
    Area::new(PI * radius.value() * radius.value())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fk_slab_has_the_classical_critical_value() {
        let analytic = fk_slab_delta_c_analytic().unwrap();
        let numeric = fk_slab_delta_c_shooting().unwrap();
        assert!((analytic - 0.8785).abs() < 1e-3, "{analytic}");
        assert!((numeric - analytic).abs() < 2e-3, "{numeric} vs {analytic}");
    }

    #[test]
    fn tate_mass_matches_the_card_example() {
        let m = tate_drop_mass(Length::new(0.003), 0.03, 9.80665).unwrap();
        assert!((m.value() - 5.77e-5).abs() < 1e-7);
    }
}
