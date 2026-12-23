//! Electrode kinetics: Butler–Volmer, Tafel slopes and concentration overpotential.
//!
//! Sign convention: see the module documentation of [`super`]. The current
//! density `i` is positive for oxidation, and `η = E − E_eq`.
//!
//! The Butler–Volmer form used here is
//! `i = i₀ [ r_Red exp(α_a nFη/RT) − r_Ox exp(−α_c nFη/RT) ]`,
//! where `r_Red = c_Red(0)/c_Red*` and `r_Ox = c_Ox(0)/c_Ox*` are the surface-to-bulk
//! concentration ratios (both 1 without mass-transport limitation). The cards write
//! the n = 1 case; `n` is kept explicit here. The transfer coefficients α_a and α_c
//! are independent inputs and are NOT forced to sum to one. The zero-current potential follows
//! Nernst's equation in the surface concentrations only if they do sum to one.
//!
//! Terms: PH-24-002, PH-24-003

use echo_core::units::{Dimensionless, Temperature};

use super::constants::{FARADAY, GAS_CONSTANT, thermal_voltage};
use super::units::{CurrentDensity, ResistanceArea, Voltage};
use super::{ElectrochemError, ElectrochemResult};

/// Butler–Volmer kinetics of one electrode reaction.
///
/// Terms: PH-24-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ButlerVolmer {
    i0: f64,
    alpha_a: f64,
    alpha_c: f64,
    n: u32,
    t_kelvin: f64,
}

impl ButlerVolmer {
    /// Creates a kinetic model.
    ///
    /// `i0` is the exchange current density at the bulk concentrations. `alpha_a`
    /// and `alpha_c` are the anodic and cathodic transfer coefficients, each in (0, 1).
    ///
    /// Terms: PH-24-002
    pub fn new(
        i0: CurrentDensity,
        alpha_a: f64,
        alpha_c: f64,
        n: u32,
        t: Temperature,
    ) -> ElectrochemResult<Self> {
        if !(i0.value() > 0.0 && i0.value().is_finite()) {
            return Err(ElectrochemError::InvalidInput(
                "exchange current density must be > 0",
            ));
        }
        if !(alpha_a > 0.0 && alpha_a < 1.0 && alpha_c > 0.0 && alpha_c < 1.0) {
            return Err(ElectrochemError::InvalidInput(
                "transfer coefficients must be in (0, 1)",
            ));
        }
        if n == 0 {
            return Err(ElectrochemError::InvalidInput(
                "electron number must be >= 1",
            ));
        }
        if !(t.value() > 0.0 && t.value().is_finite()) {
            return Err(ElectrochemError::InvalidInput("temperature must be > 0 K"));
        }
        Ok(Self {
            i0: i0.value(),
            alpha_a,
            alpha_c,
            n,
            t_kelvin: t.value(),
        })
    }

    /// Exchange current density at bulk concentrations.
    ///
    /// Terms: PH-24-002
    #[must_use]
    pub fn exchange_current_density(&self) -> CurrentDensity {
        CurrentDensity::new(self.i0)
    }

    /// Returns `nF/RT` in 1/V, the factor multiplying η in the exponentials.
    fn scale(&self) -> f64 {
        f64::from(self.n) * FARADAY.value() / (GAS_CONSTANT.value() * self.t_kelvin)
    }

    /// Current density at overpotential `eta` with bulk surface concentrations.
    ///
    /// Terms: PH-24-002
    #[must_use]
    pub fn current_density(&self, eta: Voltage) -> CurrentDensity {
        self.current_density_with_surface(eta, Dimensionless::new(1.0), Dimensionless::new(1.0))
    }

    /// Current density at overpotential `eta` with surface-to-bulk concentration ratios.
    ///
    /// `ratio_red` is `c_Red(0)/c_Red*` (oxidized in the anodic direction) and
    /// `ratio_ox` is `c_Ox(0)/c_Ox*` (reduced in the cathodic direction).
    ///
    /// Terms: PH-24-002, PH-24-003
    #[must_use]
    pub fn current_density_with_surface(
        &self,
        eta: Voltage,
        ratio_red: Dimensionless,
        ratio_ox: Dimensionless,
    ) -> CurrentDensity {
        let x = self.scale() * eta.value();
        let anodic = ratio_red.value() * (self.alpha_a * x).exp();
        let cathodic = ratio_ox.value() * (-self.alpha_c * x).exp();
        CurrentDensity::new(self.i0 * (anodic - cathodic))
    }

    /// Overpotential that gives current density `i` with bulk surface concentrations.
    ///
    /// The inverse is found by bisection, since the Butler–Volmer relation has no
    /// closed form for general transfer coefficients. The function is strictly
    /// increasing in η, so the root is unique. Currents that need |η| above 50 V
    /// are reported as outside the validity range.
    ///
    /// Terms: PH-24-002
    pub fn overpotential(&self, i: CurrentDensity) -> ElectrochemResult<Voltage> {
        self.overpotential_with_surface(i, Dimensionless::new(1.0), Dimensionless::new(1.0))
    }

    /// Overpotential, relative to the bulk equilibrium potential, that gives current density `i`
    /// with the surface-to-bulk concentration ratios `ratio_red` and `ratio_ox` (both > 0).
    ///
    /// The result holds the activation and the concentration parts together. They do not simply
    /// add: the exchange current falls with the surface concentration too. Far from equilibrium
    /// the concentration part is `(RT/αnF) ln r`, a factor `1/α` more than the Nernst shift
    /// `(RT/nF) ln r` of [`concentration_overpotential`].
    ///
    /// Terms: PH-24-002, PH-24-003
    pub fn overpotential_with_surface(
        &self,
        i: CurrentDensity,
        ratio_red: Dimensionless,
        ratio_ox: Dimensionless,
    ) -> ElectrochemResult<Voltage> {
        if !(ratio_red.value() > 0.0
            && ratio_ox.value() > 0.0
            && ratio_red.value().is_finite()
            && ratio_ox.value().is_finite())
        {
            return Err(ElectrochemError::InvalidInput(
                "surface concentration ratios must be > 0",
            ));
        }
        let target = i.value();
        if !target.is_finite() {
            return Err(ElectrochemError::InvalidInput(
                "current density must be finite",
            ));
        }
        let f = |eta: f64| {
            self.current_density_with_surface(Voltage::new(eta), ratio_red, ratio_ox)
                .value()
                - target
        };
        let mut lo = -1.0_f64;
        let mut hi = 1.0_f64;
        while f(lo) > 0.0 {
            lo *= 2.0;
            if lo < -50.0 {
                return Err(ElectrochemError::OutsideValidity(
                    "overpotential beyond -50 V",
                ));
            }
        }
        while f(hi) < 0.0 {
            hi *= 2.0;
            if hi > 50.0 {
                return Err(ElectrochemError::OutsideValidity(
                    "overpotential beyond +50 V",
                ));
            }
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if f(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(Voltage::new(0.5 * (lo + hi)))
    }

    /// Small-overpotential (linear) charge-transfer resistance, `RT/(nF i₀ (α_a + α_c))`.
    ///
    /// Terms: PH-24-002
    #[must_use]
    pub fn charge_transfer_resistance(&self) -> ResistanceArea {
        let r = 1.0 / (self.scale() * self.i0 * (self.alpha_a + self.alpha_c));
        ResistanceArea::new(r)
    }

    /// Tafel slope of the anodic branch, `b_a = 2.303 RT/(α_a n F)` in V per decade.
    ///
    /// Terms: PH-24-002
    #[must_use]
    pub fn tafel_slope_anodic(&self) -> Voltage {
        Voltage::new(std::f64::consts::LN_10 / (self.alpha_a * self.scale()))
    }

    /// Tafel slope of the cathodic branch, `b_c = 2.303 RT/(α_c n F)` in V per decade.
    ///
    /// Terms: PH-24-002
    #[must_use]
    pub fn tafel_slope_cathodic(&self) -> Voltage {
        Voltage::new(std::f64::consts::LN_10 / (self.alpha_c * self.scale()))
    }
}

/// Concentration overpotential of a diffusion-limited electrode (Nernst diffusion layer), for a
/// reaction fast enough to stay at equilibrium with the surface concentration. With finite
/// kinetics use [`ButlerVolmer::overpotential_with_surface`] instead of adding this term.
///
/// `η_conc = −sign(i) (RT/nF) ln(1 − |i|/i_L)`. For cathodic current (`i < 0`) this is
/// negative and tends to −∞ as |i| → i_L. For anodic current (`i > 0`) it is positive.
/// The limiting current density `i_L` is the magnitude of the limiting flux of the
/// species that is consumed by the current (see `diffusion::limiting_current_density`).
///
/// Terms: PH-24-003
pub fn concentration_overpotential(
    n: u32,
    t: Temperature,
    i: CurrentDensity,
    i_limit: CurrentDensity,
) -> ElectrochemResult<Voltage> {
    if n == 0 {
        return Err(ElectrochemError::InvalidInput(
            "electron number must be >= 1",
        ));
    }
    let limit = i_limit.value();
    if !(limit > 0.0 && limit.is_finite()) {
        return Err(ElectrochemError::InvalidInput(
            "limiting current density must be > 0",
        ));
    }
    let value = i.value();
    let ratio = value.abs() / limit;
    if ratio >= 1.0 {
        return Err(ElectrochemError::OutsideValidity(
            "current density at or above the limiting current",
        ));
    }
    let sign = if value < 0.0 { -1.0 } else { 1.0 };
    let rt_nf = thermal_voltage(t).value() / f64::from(n);
    Ok(Voltage::new(-sign * rt_nf * (1.0 - ratio).ln()))
}
