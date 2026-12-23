//! 氷 Ih の熱力学量（IAPWS R10-06(2009) §3・§4）。
//!
//! 基本式は比ギブズ自由エネルギー g(T, p)（式 (1)）。
//! g = g0(p) - s0 Tt τ + Tt Re( Σ_{k=1,2} r_k [F(τ, t_k)] )、
//! F(τ, t) = (t-τ) ln(t-τ) + (t+τ) ln(t+τ) - 2t ln t - τ²/t、
//! r_1 は定数、r_2 = r_2(p) は圧力の多項式。τ = T/Tt、π = p/pt、π0 = p0/pt。
//! 基準状態は IAPWS-95（R10-06 式 (2)）。係数は `coefficients`。
//!
//! 適用範囲：0 < T ≤ 273.16 K、0 ≤ p ≤ 210 MPa。
//!
//! Terms: PH-06-008, PH-06-019

use echo_core::units::{Density, Pressure, Temperature};

use super::coefficients::{ICE_G0, ICE_R1, ICE_R2, ICE_S0, ICE_T1, ICE_T2};
use super::{
    Conductivity, NORMAL_PRESSURE_PA, SpecificEnergy, SpecificHeat, TRIPLE_POINT_P_PA,
    TRIPLE_POINT_T_K, WaterError,
};

/// Upper temperature bound, K.
const T_MAX_K: f64 = 273.16;
/// Upper pressure bound, Pa.
const P_MAX_PA: f64 = 210.0e6;

/// Thermodynamic properties of ice Ih at one state.
///
/// Terms: PH-06-008
#[derive(Debug, Clone, Copy)]
pub struct IceProperties {
    /// Mass density.
    ///
    /// Terms: PH-06-054
    pub density: Density,
    /// Isobaric heat capacity c_p = -T (d²g/dT²)_p.
    ///
    /// Terms: PH-06-008
    pub isobaric_heat_capacity: SpecificHeat,
    /// Specific enthalpy h = g - T (dg/dT)_p.
    ///
    /// Terms: PH-06-008
    pub enthalpy: SpecificEnergy,
    /// Specific internal energy u = h - p v.
    ///
    /// Terms: PH-06-008
    pub internal_energy: SpecificEnergy,
    /// Specific entropy s = -(dg/dT)_p.
    ///
    /// Terms: PH-06-008
    pub entropy: SpecificHeat,
    /// Specific Gibbs free energy g(T, p).
    ///
    /// Terms: PH-06-019
    pub gibbs_energy: SpecificEnergy,
}

/// A minimal complex number for the Feistel-Wagner form of the ice equation.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    fn plus(self, o: Complex) -> Complex {
        Complex::new(self.re + o.re, self.im + o.im)
    }

    fn minus(self, o: Complex) -> Complex {
        Complex::new(self.re - o.re, self.im - o.im)
    }

    fn times(self, o: Complex) -> Complex {
        Complex::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    fn over(self, o: Complex) -> Complex {
        let d = o.re * o.re + o.im * o.im;
        Complex::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }

    fn scale(self, s: f64) -> Complex {
        Complex::new(self.re * s, self.im * s)
    }

    fn add_real(self, x: f64) -> Complex {
        Complex::new(self.re + x, self.im)
    }

    /// Principal value of the complex logarithm, -pi < Im <= pi.
    fn ln(self) -> Complex {
        Complex::new(
            0.5 * (self.re * self.re + self.im * self.im).ln(),
            self.im.atan2(self.re),
        )
    }
}

/// `F(tau, t)` of Eq. (1) and its first and second derivatives with respect to `tau`.
fn ice_kernel(tau: f64, t: Complex) -> (Complex, Complex, Complex) {
    let minus = t.add_real(-tau);
    let plus = t.add_real(tau);
    let f = minus
        .times(minus.ln())
        .plus(plus.times(plus.ln()))
        .minus(t.scale(2.0).times(t.ln()))
        .minus(Complex::new(tau * tau, 0.0).over(t));
    let f1 = plus
        .ln()
        .minus(minus.ln())
        .minus(Complex::new(2.0 * tau, 0.0).over(t));
    let f2 = Complex::new(1.0, 0.0)
        .over(plus)
        .plus(Complex::new(1.0, 0.0).over(minus))
        .minus(Complex::new(2.0, 0.0).over(t));
    (f, f1, f2)
}

fn t_complex(v: (f64, f64)) -> Complex {
    Complex::new(v.0, v.1)
}

/// `r_2(pi)` and its first derivative in `pi`, with `x = pi - pi0`.
fn r2_of_pi(x: f64) -> (Complex, Complex) {
    let mut r = Complex::new(0.0, 0.0);
    let mut r1 = Complex::new(0.0, 0.0);
    for (k, &(re, im)) in ICE_R2.iter().enumerate() {
        let c = Complex::new(re, im);
        r = r.plus(c.scale(x.powi(k as i32)));
        if k >= 1 {
            r1 = r1.plus(c.scale(k as f64 * x.powi(k as i32 - 1)));
        }
    }
    (r, r1)
}

/// `g0(p)` and its first derivative in `pi`, with `x = pi - pi0`. Values in J/kg.
fn g0_of_pi(x: f64) -> (f64, f64) {
    let mut g = 0.0;
    let mut g1 = 0.0;
    for (k, &c) in ICE_G0.iter().enumerate() {
        g += c * x.powi(k as i32);
        if k >= 1 {
            g1 += c * k as f64 * x.powi(k as i32 - 1);
        }
    }
    (g, g1)
}

/// Derivatives of ice Gibbs energy used by the thermodynamic relations.
struct IceDerivatives {
    g: f64,
    g_t: f64,
    g_tt: f64,
    g_p: f64,
}

fn derivatives(t_k: f64, p_pa: f64) -> IceDerivatives {
    let tau = t_k / TRIPLE_POINT_T_K;
    let pi = p_pa / TRIPLE_POINT_P_PA;
    let pi0 = NORMAL_PRESSURE_PA / TRIPLE_POINT_P_PA;
    let x = pi - pi0;
    let tt = TRIPLE_POINT_T_K;
    let pt = TRIPLE_POINT_P_PA;

    let (g0, g0p) = g0_of_pi(x);
    let (r2, r2p) = r2_of_pi(x);
    let r1 = t_complex(ICE_R1);
    let t1 = t_complex(ICE_T1);
    let t2 = t_complex(ICE_T2);

    let (f1, f1t, f1tt) = ice_kernel(tau, t1);
    let (f2, f2t, f2tt) = ice_kernel(tau, t2);

    // Real part of the sum over k of r_k F_k with r_2 = r_2(p).
    let s = r1.times(f1).plus(r2.times(f2));
    let g = g0 - ICE_S0 * tt * tau + tt * s.re;

    let g_t = -ICE_S0 + r1.times(f1t).plus(r2.times(f2t)).re;
    let g_tt = r1.times(f1tt).plus(r2.times(f2tt)).re / tt;
    let g_p = (g0p + tt * r2p.times(f2).re) / pt;

    IceDerivatives { g, g_t, g_tt, g_p }
}

fn checked_state(t_k: f64, p_pa: f64, quantity: &'static str) -> Result<(), WaterError> {
    if !(t_k > 0.0 && t_k <= T_MAX_K) {
        return Err(WaterError::OutOfRange {
            quantity,
            bound: "0 K < T <= 273.16 K",
        });
    }
    if !(0.0..=P_MAX_PA).contains(&p_pa) {
        return Err(WaterError::OutOfRange {
            quantity,
            bound: "0 <= p <= 210 MPa",
        });
    }
    Ok(())
}

/// Evaluates the properties of ice Ih at `(t, p)` from R10-06(2009).
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside 0 K < T <= 273.16 K and 0 <= p <= 210 MPa.
///
/// Terms: PH-06-008, PH-06-019
pub fn properties(t: Temperature, p: Pressure) -> Result<IceProperties, WaterError> {
    let t_k = t.value();
    let p_pa = p.value();
    checked_state(t_k, p_pa, "ice Ih properties")?;
    let d = derivatives(t_k, p_pa);
    let specific_volume = d.g_p;
    let entropy = -d.g_t;
    let enthalpy = d.g - t_k * d.g_t;
    Ok(IceProperties {
        density: Density::new(1.0 / specific_volume),
        isobaric_heat_capacity: SpecificHeat::new(-t_k * d.g_tt),
        enthalpy: SpecificEnergy::new(enthalpy),
        internal_energy: SpecificEnergy::new(enthalpy - p_pa * specific_volume),
        entropy: SpecificHeat::new(entropy),
        gibbs_energy: SpecificEnergy::new(d.g),
    })
}

/// Returns `g(T, p)` of ice Ih, J/kg, on the R10-06 reference state. Used by the
/// melting-point solver, which applies the triple-point alignment itself.
///
/// # Errors
///
/// Same range as [`properties`].
///
/// Terms: PH-06-019
pub(crate) fn gibbs_raw(t_k: f64, p_pa: f64) -> Result<f64, WaterError> {
    checked_state(t_k, p_pa, "ice Ih Gibbs energy")?;
    Ok(derivatives(t_k, p_pa).g)
}

/// Returns `(enthalpy, gibbs)` of ice Ih, J/kg, on the R10-06 reference state.
///
/// # Errors
///
/// Same range as [`properties`].
///
/// Terms: PH-06-009
pub(crate) fn enthalpy_gibbs_raw(t_k: f64, p_pa: f64) -> Result<(f64, f64), WaterError> {
    checked_state(t_k, p_pa, "ice Ih enthalpy")?;
    let d = derivatives(t_k, p_pa);
    Ok((d.g - t_k * d.g_t, d.g))
}

/// Thermal conductivity of ice Ih, W/(m K), from Yen (1981) Eq. (33):
/// `lambda = 9.828 exp(-0.0057 T)`, the regression over all temperatures of the review of
/// Yen (CRREL Report 81-10, Table 3). The report gives about 2.2 W/(m K) near 273 K; Eq. (33)
/// gives 2.07 W/(m K) at 273.15 K (the difference is reported, not adjusted).
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside 150 K to 273.16 K (the range of the data).
///
/// Terms: PH-06-002
pub fn thermal_conductivity(t: Temperature) -> Result<Conductivity, WaterError> {
    let t_k = t.value();
    if !(150.0..=TRIPLE_POINT_T_K).contains(&t_k) {
        return Err(WaterError::OutOfRange {
            quantity: "ice Ih thermal conductivity",
            bound: "150 K <= T <= 273.16 K",
        });
    }
    Ok(Conductivity::new(9.828 * (-0.0057 * t_k).exp()))
}
