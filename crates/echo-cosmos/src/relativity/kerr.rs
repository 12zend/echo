//! Kerr 時空の計量・測地線・保存量・円軌道。
//!
//! Kerr 計量は Boyer–Lindquist 座標で
//! `ds² = −(1 − 2Mr/Σ) dt² − (4 M a r sin²θ/Σ) dt dφ + (Σ/Δ) dr² + Σ dθ²
//! + (r² + a² + 2 M a² r sin²θ/Σ) sin²θ dφ²`
//! （Kerr 1963, PRL 11, 237。Bardeen, Press & Teukolsky 1972, ApJ 178, 347 の標準形。
//! 本文は未確認）。`Σ = r² + a² cos²θ`、`Δ = r² − 2Mr + a²`。
//!
//! 数値測地線はハミルトニアン `H = 1/2 g^{μν} p_μ p_ν` の正準方程式を
//! 逆計量の解析微分（二重数）と RK4 で積分する。保存量
//! `E = −p_t`、`L_z = p_φ`、Carter 定数 `Q = p_θ² + cos²θ [a²(μ²−E²) + L_z²/sin²θ]`
//! （零測地線では μ = 0）を検査できる。
//!
//! `KerrGeodesicState` と自由関数の多くは `M = GM/c² = 1` の無次元正規化座標を使う
//! （長さは M、時間は M/c、`p_φ` は M の単位）。物理単位の半径・周波数は
//! [`KerrBlackHole`] のメソッドで返す。
//!
//! Terms: PH-18-005, PH-18-006, PH-18-008, PH-18-021, PH-18-047

use echo_core::units::{Frequency, Length, Velocity};

use super::RelativityError;
use super::gravity::gravitational_radius;
use crate::GravitationalParameter;

/// 回転するブラックホール（Kerr）の物理モデル。
///
/// Terms: PH-18-021, PH-18-047
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KerrBlackHole {
    /// 質量パラメータ GM。
    pub gm: GravitationalParameter,
    /// 光速 c。
    pub c: Velocity,
    /// 無次元スピン `a* = c J / (G M²)`（`0 <= a* < 1`）。
    pub spin: f64,
}

impl KerrBlackHole {
    /// モデルを作る。`0 <= spin < 1` と `c > 0` を検査する。
    ///
    /// Terms: PH-18-021, PH-18-047
    pub fn new(
        gm: GravitationalParameter,
        c: Velocity,
        spin: f64,
    ) -> Result<Self, RelativityError> {
        validate_spin(spin)?;
        if !c.value().is_finite() || c.value() <= 0.0 {
            return Err(RelativityError::NonPositiveSpeedOfLight(c.value()));
        }
        let rg = gravitational_radius(gm, c)?.value();
        if !rg.is_finite() || rg <= 0.0 {
            return Err(RelativityError::ParameterOutOfRange {
                quantity: "GM/c^2",
                value: rg,
            });
        }
        Ok(Self { gm, c, spin })
    }

    /// 重力半径 `M = GM/c²`。
    ///
    /// Terms: PH-18-021
    pub fn gravitational_radius(&self) -> Result<Length, RelativityError> {
        gravitational_radius(self.gm, self.c)
    }

    /// 事象の地平面の半径 `r_+ = M (1 + sqrt(1 − a*²))`。
    ///
    /// Terms: PH-18-021
    pub fn horizon_radius(&self) -> Result<Length, RelativityError> {
        let rg = self.gravitational_radius()?.value();
        Ok(Length::new(rg * kerr_horizon_radius_norm(self.spin)?))
    }

    /// エルゴ球の半径 `M (1 + sqrt(1 − a*² cos²θ))`。
    ///
    /// Terms: PH-18-047
    pub fn ergosphere_radius(&self, theta_rad: f64) -> Result<Length, RelativityError> {
        validate_spin(self.spin)?;
        let rg = self.gravitational_radius()?.value();
        let cos2 = theta_rad.cos().powi(2);
        Ok(Length::new(
            rg * (1.0 + (1.0 - self.spin * self.spin * cos2).sqrt()),
        ))
    }

    /// 赤道面の光子円軌道の半径。`prograde = true` が順行、`false` が逆行。
    ///
    /// Terms: PH-18-021
    pub fn photon_orbit_radius(&self, prograde: bool) -> Result<Length, RelativityError> {
        let rg = self.gravitational_radius()?.value();
        Ok(Length::new(
            rg * kerr_photon_orbit_radius_norm(self.spin, prograde)?,
        ))
    }

    /// 赤道面の ISCO（最内安定円軌道）の半径。`prograde = true` が順行。
    ///
    /// Terms: PH-18-021
    pub fn isco_radius(&self, prograde: bool) -> Result<Length, RelativityError> {
        let rg = self.gravitational_radius()?.value();
        Ok(Length::new(
            rg * kerr_isco_radius_norm(self.spin, prograde)?,
        ))
    }

    /// 座標角速度のフレーム・ドラッギング `ω = −g_tφ / g_φφ`（物理単位 rad s⁻¹）。
    ///
    /// `r` は地平面の外、`theta_rad` は 0 と π の外（座標特異点を避ける）。
    ///
    /// Terms: PH-18-047
    pub fn frame_dragging_angular_velocity(
        &self,
        r: Length,
        theta_rad: f64,
    ) -> Result<Frequency, RelativityError> {
        validate_spin(self.spin)?;
        let rg = self.gravitational_radius()?.value();
        let r_norm = r.value() / rg;
        let omega_norm = kerr_frame_dragging_omega(self.spin, r_norm, theta_rad)?;
        Ok(Frequency::new(omega_norm * self.c.value() / rg))
    }
}

fn validate_spin(spin: f64) -> Result<(), RelativityError> {
    if !(spin.is_finite() && (0.0..1.0).contains(&spin)) {
        return Err(RelativityError::SpinOutOfRange(spin));
    }
    Ok(())
}

/// 正規化した地平面半径 `r_+/M = 1 + sqrt(1 − a*²)`（`M = 1`）。
///
/// Terms: PH-18-021
pub fn kerr_horizon_radius_norm(spin: f64) -> Result<f64, RelativityError> {
    validate_spin(spin)?;
    Ok(1.0 + (1.0 - spin * spin).sqrt())
}

/// 正規化した赤道面の光子円軌道半径 `r_ph/M`。
///
/// `r_ph/M = 2 [1 + cos((2/3) arccos(∓ a*))]`（順行 `∓ = −a*`、逆行 `∓ = +a*`）。
/// Bardeen, Press & Teukolsky (1972) の標準式（本文は未確認。数値解の試験で照合する）。
///
/// Terms: PH-18-021
pub fn kerr_photon_orbit_radius_norm(spin: f64, prograde: bool) -> Result<f64, RelativityError> {
    validate_spin(spin)?;
    let arg = if prograde { -spin } else { spin };
    let arg = arg.clamp(-1.0, 1.0);
    let angle = (2.0 / 3.0) * arg.acos();
    Ok(2.0 * (1.0 + angle.cos()))
}

/// 正規化した赤道面の ISCO 半径 `r_ISCO/M`。
///
/// `Z1 = 1 + (1−a*²)^{1/3}[(1+a*)^{1/3} + (1−a*)^{1/3}]`、
/// `Z2 = sqrt(3 a*² + Z1²)`、
/// `r_ISCO/M = 3 + Z2 ∓ sqrt((3−Z1)(3+Z1+2Z2))`（順行は −、逆行は +）。
/// Bardeen, Press & Teukolsky (1972)（本文は未確認。a*=0 で 6M、極限で 1M/9M）。
///
/// Terms: PH-18-021
pub fn kerr_isco_radius_norm(spin: f64, prograde: bool) -> Result<f64, RelativityError> {
    validate_spin(spin)?;
    let a = spin;
    let one_minus_a2 = (1.0 - a * a).cbrt();
    let z1 = 1.0 + one_minus_a2 * ((1.0 + a).cbrt() + (1.0 - a).cbrt());
    let z2 = (3.0 * a * a + z1 * z1).sqrt();
    let root = ((3.0 - z1) * (3.0 + z1 + 2.0 * z2)).max(0.0).sqrt();
    if prograde {
        Ok(3.0 + z2 - root)
    } else {
        Ok(3.0 + z2 + root)
    }
}

/// 正規化した Kerr 計量の共変成分（`M = 1`）。
///
/// 時間座標は長さの単位（`c t`）で測る。
///
/// Terms: PH-18-021, PH-18-047
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KerrMetric {
    /// `g_tt = −(1 − 2 r / Σ)`。
    pub g_tt: f64,
    /// `g_tφ`。
    pub g_tphi: f64,
    /// `g_rr = Σ / Δ`。
    pub g_rr: f64,
    /// `g_θθ = Σ`。
    pub g_thetatheta: f64,
    /// `g_φφ`。
    pub g_phiphi: f64,
}

/// 正規化した Kerr 計量の逆計量成分（`M = 1`）。
///
/// Terms: PH-18-021, PH-18-047
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KerrInverseMetric {
    /// `g^{tt}`。
    pub g_tt: f64,
    /// `g^{tφ}`。
    pub g_tphi: f64,
    /// `g^{φφ}`。
    pub g_phiphi: f64,
    /// `g^{rr} = Δ / Σ`。
    pub g_rr: f64,
    /// `g^{θθ} = 1 / Σ`。
    pub g_thetatheta: f64,
}

fn validate_bl(spin: f64, r: f64, theta: f64) -> Result<(), RelativityError> {
    validate_spin(spin)?;
    let horizon = 1.0 + (1.0 - spin * spin).sqrt();
    if !r.is_finite() || r <= horizon {
        return Err(RelativityError::RadiusNotOutsideHorizon { radius: r, horizon });
    }
    if !(theta.is_finite()) {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "theta",
            value: theta,
        });
    }
    if theta.sin().abs() < 1.0e-12 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "sin(theta)",
            value: theta.sin(),
        });
    }
    Ok(())
}

/// 正規化した Kerr 計量の共変成分を返す（`M = 1`）。
///
/// Terms: PH-18-021, PH-18-047
pub fn kerr_metric(spin: f64, r: f64, theta: f64) -> Result<KerrMetric, RelativityError> {
    validate_bl(spin, r, theta)?;
    let a = spin;
    let sin = theta.sin();
    let cos = theta.cos();
    let sigma = r * r + a * a * cos * cos;
    let delta = r * r - 2.0 * r + a * a;
    let sin2 = sin * sin;
    Ok(KerrMetric {
        g_tt: -(1.0 - 2.0 * r / sigma),
        g_tphi: -2.0 * a * r * sin2 / sigma,
        g_rr: sigma / delta,
        g_thetatheta: sigma,
        g_phiphi: (r * r + a * a + 2.0 * a * a * r * sin2 / sigma) * sin2,
    })
}

/// 正規化した Kerr 逆計量の成分を返す（`M = 1`）。
///
/// Terms: PH-18-021, PH-18-047
pub fn kerr_inverse_metric(
    spin: f64,
    r: f64,
    theta: f64,
) -> Result<KerrInverseMetric, RelativityError> {
    validate_bl(spin, r, theta)?;
    let a = spin;
    let sin = theta.sin();
    let cos = theta.cos();
    let sigma = r * r + a * a * cos * cos;
    let delta = r * r - 2.0 * r + a * a;
    let sin2 = sin * sin;
    let big_a = (r * r + a * a).powi(2) - a * a * delta * sin2;
    Ok(KerrInverseMetric {
        g_tt: -big_a / (sigma * delta),
        g_tphi: -2.0 * a * r / (sigma * delta),
        g_phiphi: (delta - a * a * sin2) / (sigma * delta * sin2),
        g_rr: delta / sigma,
        g_thetatheta: 1.0 / sigma,
    })
}

/// 正規化したフレーム・ドラッギングの角速度 `ω = −g_tφ / g_φφ`（`M = 1`）。
///
/// 物理単位では `c/M` を掛ける（[`KerrBlackHole::frame_dragging_angular_velocity`]）。
/// 遠方 `r → ∞` で `ω → 2 a* M² / r³`（`G = c = 1` 単位で `2J/r³`）。
///
/// Terms: PH-18-047
pub fn kerr_frame_dragging_omega(spin: f64, r: f64, theta: f64) -> Result<f64, RelativityError> {
    let m = kerr_metric(spin, r, theta)?;
    Ok(-m.g_tphi / m.g_phiphi)
}

/// 零測地線の動径ポテンシャル
/// `R(r) = [E(r²+a²) − a L_z]² − Δ[(L_z − a E)² + Q]`（`M = 1`）。
///
/// Terms: PH-18-021
pub fn kerr_radial_potential(
    spin: f64,
    r: f64,
    energy: f64,
    l_z: f64,
    q: f64,
) -> Result<f64, RelativityError> {
    validate_spin(spin)?;
    let a = spin;
    let delta = r * r - 2.0 * r + a * a;
    let term = energy * (r * r + a * a) - a * l_z;
    Ok(term * term - delta * ((l_z - a * energy).powi(2) + q))
}

/// 零測地線の極角ポテンシャル
/// `Θ(θ) = Q + a² E² cos²θ − L_z² cot²θ`（`M = 1`）。
///
/// Terms: PH-18-021
pub fn kerr_theta_potential(
    spin: f64,
    theta: f64,
    energy: f64,
    l_z: f64,
    q: f64,
) -> Result<f64, RelativityError> {
    validate_spin(spin)?;
    let sin = theta.sin();
    let cos = theta.cos();
    if sin.abs() < 1.0e-12 {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "sin(theta)",
            value: sin,
        });
    }
    let a = spin;
    Ok(q + a * a * energy * energy * cos * cos - l_z * l_z * cos * cos / (sin * sin))
}

/// 正規化座標（`M = 1`、時間は `M/c`）での零測地線の状態。
///
/// 座標 `r, θ, φ, t` と共変運動量 `p_t, p_r, p_θ, p_φ` を持つ。
/// 零測地線のエネルギーは `E = −p_t`、軸角運動量は `L_z = p_φ`。
///
/// Terms: PH-18-021, PH-18-047
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KerrGeodesicState {
    /// 動径座標 `r/M`。
    pub r: f64,
    /// 極角 θ（rad）。
    pub theta: f64,
    /// 方位角 φ（rad）。
    pub phi: f64,
    /// 座標時間 `c t / M`。
    pub t: f64,
    /// 共変時間運動量 `p_t = −E`。
    pub p_t: f64,
    /// 共変動径運動量 `p_r`。
    pub p_r: f64,
    /// 共変極角運動量 `p_θ`。
    pub p_theta: f64,
    /// 共変方位角運動量 `p_φ = L_z`。
    pub p_phi: f64,
}

impl KerrGeodesicState {
    /// 保存量 `E, L_z, Q` と符号から零測地線の初期状態を作る（`M = 1`）。
    ///
    /// `r` は地平面の外、`theta` は 0 と π の外。`radial_sign`、`polar_sign` は
    /// `p_r = sign × sqrt(R)/Δ`、`p_θ = sign × sqrt(Θ)` の符号（±1）。
    ///
    /// Terms: PH-18-021
    #[allow(clippy::too_many_arguments)]
    pub fn from_constants(
        spin: f64,
        r: f64,
        theta: f64,
        phi: f64,
        t: f64,
        energy: f64,
        l_z: f64,
        q: f64,
        radial_sign: f64,
        polar_sign: f64,
    ) -> Result<Self, RelativityError> {
        validate_bl(spin, r, theta)?;
        if !energy.is_finite() || energy <= 0.0 {
            return Err(RelativityError::ParameterOutOfRange {
                quantity: "energy",
                value: energy,
            });
        }
        if !(l_z.is_finite() && q.is_finite()) {
            return Err(RelativityError::ParameterOutOfRange {
                quantity: "l_z or q",
                value: l_z,
            });
        }
        if !(radial_sign.is_finite() && polar_sign.is_finite()) {
            return Err(RelativityError::ParameterOutOfRange {
                quantity: "sign",
                value: radial_sign,
            });
        }
        let big_r = kerr_radial_potential(spin, r, energy, l_z, q)?;
        let big_theta = kerr_theta_potential(spin, theta, energy, l_z, q)?;
        if big_r < -1.0e-12 || big_theta < -1.0e-12 {
            return Err(RelativityError::ParameterOutOfRange {
                quantity: "radial/theta potential",
                value: big_r.min(big_theta),
            });
        }
        let delta = r * r - 2.0 * r + spin * spin;
        Ok(Self {
            r,
            theta,
            phi,
            t,
            p_t: -energy,
            p_r: radial_sign * big_r.max(0.0).sqrt() / delta,
            p_theta: polar_sign * big_theta.max(0.0).sqrt(),
            p_phi: l_z,
        })
    }

    /// エネルギー `E = −p_t`。
    ///
    /// Terms: PH-18-021
    pub fn energy(&self) -> f64 {
        -self.p_t
    }

    /// 軸方向の角運動量 `L_z = p_φ`。
    ///
    /// Terms: PH-18-021, PH-18-047
    pub fn axial_angular_momentum(&self) -> f64 {
        self.p_phi
    }

    /// 零測地線の Carter 定数
    /// `Q = p_θ² + cos²θ [−a² E² + L_z²/sin²θ]`。
    ///
    /// Terms: PH-18-021
    pub fn carter_constant(&self, spin: f64) -> Result<f64, RelativityError> {
        validate_spin(spin)?;
        let sin = self.theta.sin();
        let cos = self.theta.cos();
        if sin.abs() < 1.0e-12 {
            return Err(RelativityError::ParameterOutOfRange {
                quantity: "sin(theta)",
                value: sin,
            });
        }
        let energy = self.energy();
        Ok(self.p_theta * self.p_theta
            + cos * cos * (-spin * spin * energy * energy + self.p_phi * self.p_phi / (sin * sin)))
    }

    /// ハミルトニアン `H = 1/2 g^{μν} p_μ p_ν`。零測地線では 0。
    ///
    /// Terms: PH-18-021
    pub fn hamiltonian(&self, spin: f64) -> Result<f64, RelativityError> {
        let m = kerr_inverse_metric(spin, self.r, self.theta)?;
        Ok(0.5
            * (m.g_tt * self.p_t * self.p_t
                + 2.0 * m.g_tphi * self.p_t * self.p_phi
                + m.g_phiphi * self.p_phi * self.p_phi
                + m.g_rr * self.p_r * self.p_r
                + m.g_thetatheta * self.p_theta * self.p_theta))
    }

    fn into_array(self) -> [f64; 8] {
        [
            self.r,
            self.theta,
            self.phi,
            self.t,
            self.p_t,
            self.p_r,
            self.p_theta,
            self.p_phi,
        ]
    }

    fn from_array(a: [f64; 8]) -> Self {
        Self {
            r: a[0],
            theta: a[1],
            phi: a[2],
            t: a[3],
            p_t: a[4],
            p_r: a[5],
            p_theta: a[6],
            p_phi: a[7],
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Dual2 {
    v: f64,
    dr: f64,
    dt: f64,
}

impl Dual2 {
    fn constant(v: f64) -> Self {
        Self {
            v,
            dr: 0.0,
            dt: 0.0,
        }
    }

    fn var_r(v: f64) -> Self {
        Self {
            v,
            dr: 1.0,
            dt: 0.0,
        }
    }

    fn var_theta(v: f64) -> Self {
        Self {
            v,
            dr: 0.0,
            dt: 1.0,
        }
    }

    fn sin(self) -> Self {
        let s = self.v.sin();
        let c = self.v.cos();
        Self {
            v: s,
            dr: c * self.dr,
            dt: c * self.dt,
        }
    }

    fn cos(self) -> Self {
        let s = self.v.sin();
        let c = self.v.cos();
        Self {
            v: c,
            dr: -s * self.dr,
            dt: -s * self.dt,
        }
    }
}

impl std::ops::Add for Dual2 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            v: self.v + rhs.v,
            dr: self.dr + rhs.dr,
            dt: self.dt + rhs.dt,
        }
    }
}

impl std::ops::Sub for Dual2 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self {
            v: self.v - rhs.v,
            dr: self.dr - rhs.dr,
            dt: self.dt - rhs.dt,
        }
    }
}

impl std::ops::Neg for Dual2 {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            v: -self.v,
            dr: -self.dr,
            dt: -self.dt,
        }
    }
}

impl std::ops::Mul for Dual2 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self {
            v: self.v * rhs.v,
            dr: self.dr * rhs.v + self.v * rhs.dr,
            dt: self.dt * rhs.v + self.v * rhs.dt,
        }
    }
}

impl std::ops::Div for Dual2 {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        let inv = 1.0 / rhs.v;
        let v = self.v * inv;
        Self {
            v,
            dr: (self.dr * rhs.v - self.v * rhs.dr) * inv * inv,
            dt: (self.dt * rhs.v - self.v * rhs.dt) * inv * inv,
        }
    }
}

struct InverseWithDerivs {
    g_tt: Dual2,
    g_tphi: Dual2,
    g_phiphi: Dual2,
    g_rr: Dual2,
    g_thetatheta: Dual2,
}

fn inverse_with_derivs(
    spin: f64,
    r: f64,
    theta: f64,
) -> Result<InverseWithDerivs, RelativityError> {
    validate_bl(spin, r, theta)?;
    let a = Dual2::constant(spin);
    let a2 = a * a;
    let r = Dual2::var_r(r);
    let theta = Dual2::var_theta(theta);
    let sin = theta.sin();
    let cos = theta.cos();
    let sin2 = sin * sin;
    let sigma = r * r + a2 * cos * cos;
    let delta = r * r - Dual2::constant(2.0) * r + a2;
    let r2a2 = r * r + a2;
    let big_a = r2a2 * r2a2 - a2 * delta * sin2;
    let common = sigma * delta;
    Ok(InverseWithDerivs {
        g_tt: -(big_a / common),
        g_tphi: -(Dual2::constant(2.0) * a * r) / common,
        g_phiphi: (delta - a2 * sin2) / (common * sin2),
        g_rr: delta / sigma,
        g_thetatheta: Dual2::constant(1.0) / sigma,
    })
}

fn geodesic_derivatives(a: [f64; 8], spin: f64) -> Result<[f64; 8], RelativityError> {
    let r = a[0];
    let theta = a[1];
    let p_t = a[4];
    let p_r = a[5];
    let p_theta = a[6];
    let p_phi = a[7];
    let inv = inverse_with_derivs(spin, r, theta)?;
    let dr = inv.g_rr.v * p_r;
    let dtheta = inv.g_thetatheta.v * p_theta;
    let dphi = inv.g_tphi.v * p_t + inv.g_phiphi.v * p_phi;
    let dt = inv.g_tt.v * p_t + inv.g_tphi.v * p_phi;
    let dp_r = -0.5
        * (inv.g_tt.dr * p_t * p_t
            + 2.0 * inv.g_tphi.dr * p_t * p_phi
            + inv.g_phiphi.dr * p_phi * p_phi
            + inv.g_rr.dr * p_r * p_r
            + inv.g_thetatheta.dr * p_theta * p_theta);
    let dp_theta = -0.5
        * (inv.g_tt.dt * p_t * p_t
            + 2.0 * inv.g_tphi.dt * p_t * p_phi
            + inv.g_phiphi.dt * p_phi * p_phi
            + inv.g_rr.dt * p_r * p_r
            + inv.g_thetatheta.dt * p_theta * p_theta);
    Ok([dr, dtheta, dphi, dt, 0.0, dp_r, dp_theta, 0.0])
}

/// 正規化座標（`M = 1`）で Kerr の零測地線を RK4 の 1 歩進める。
///
/// ハミルトニアンの正準方程式を積分する。`d_lambda` は Mino 時間ではなく
/// アフィンパラメータ（M の単位）。地平面の内側に入った場合もそのまま数値的に進めるが、
/// ステップの途中で Δ <= 0 になるとエラーを返す。
///
/// Terms: PH-18-021, PH-18-047
pub fn kerr_step(
    state: &KerrGeodesicState,
    spin: f64,
    d_lambda: f64,
) -> Result<KerrGeodesicState, RelativityError> {
    validate_spin(spin)?;
    if !(d_lambda.is_finite() && d_lambda != 0.0) {
        return Err(RelativityError::ParameterOutOfRange {
            quantity: "d_lambda",
            value: d_lambda,
        });
    }
    let y = state.into_array();
    let k1 = geodesic_derivatives(y, spin)?;
    let y2: [f64; 8] = std::array::from_fn(|i| y[i] + 0.5 * d_lambda * k1[i]);
    let k2 = geodesic_derivatives(y2, spin)?;
    let y3: [f64; 8] = std::array::from_fn(|i| y[i] + 0.5 * d_lambda * k2[i]);
    let k3 = geodesic_derivatives(y3, spin)?;
    let y4: [f64; 8] = std::array::from_fn(|i| y[i] + d_lambda * k3[i]);
    let k4 = geodesic_derivatives(y4, spin)?;
    let out: [f64; 8] = std::array::from_fn(|i| {
        y[i] + d_lambda / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
    });
    Ok(KerrGeodesicState::from_array(out))
}

/// 正規化座標（`M = 1`）で Kerr の零測地線を `steps` 歩積分し、各点を返す。
///
/// 戻り値は初期状態を含む `steps + 1` 点の列。
///
/// Terms: PH-18-021, PH-18-047
pub fn kerr_integrate(
    initial: &KerrGeodesicState,
    spin: f64,
    d_lambda: f64,
    steps: usize,
) -> Result<Vec<KerrGeodesicState>, RelativityError> {
    let mut states = Vec::with_capacity(steps + 1);
    states.push(*initial);
    let mut cur = *initial;
    for _ in 0..steps {
        cur = kerr_step(&cur, spin, d_lambda)?;
        states.push(cur);
    }
    Ok(states)
}
