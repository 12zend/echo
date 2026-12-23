//! Hertz-Mindlin contact law with normal damping, Coulomb friction and
//! rolling resistance.
//!
//! The elastic normal force is Hertz's law (Hertz 1882; Johnson, *Contact
//! Mechanics* 1985):
//!
//! `F_n = (4/3) E* sqrt(R*) delta^(3/2)`,
//! `1/E* = (1 - nu_1^2)/E_1 + (1 - nu_2^2)/E_2`,
//! `1/R* = 1/R_1 + 1/R_2`.
//!
//! The normal viscous damping follows the Hertz-Mindlin DEM form used by
//! Tsuji, Tanaka & Ishida (Powder Technol. 71, 1992) and Luding (Granular
//! Matter 10, 2008), here using the tangent stiffness
//! `k_n = dF_n/ddelta = (3/2) K delta^(1/2)`:
//!
//! `F_d = -gamma v_n`, `gamma = alpha sqrt(m* k_n)`.
//!
//! The dimensionless damping parameter `alpha(e)` is calibrated for the
//! non-tensile contact condition `F_n + F_d >= 0`. In the dimensionless ODE
//! `delta'' = -max(0, delta^(3/2) + alpha sqrt(3/2) delta^(1/4) delta')`
//! only `alpha` remains, and its inverse `e -> alpha` was computed by RK4
//! integration and fitted for `0.05 <= e <= 1` by a degree-6 polynomial in
//! `-ln e` (max error in `alpha` 1.2e-6, in `e` about 1e-5):
//!
//! `alpha = sum_{k=0}^{6} c_k (-ln e)^k`,
//! `c = [4.94898e-7, 0.581136, 0.117856, 0.0180986, 0.00249061, 1.47924e-4,
//! 4.18286e-5]`.
//!
//! The un-clamped linear spring-dashpot analytic relation
//! `sqrt(5/6)(-2 ln e)/sqrt(pi^2 + (ln e)^2)` was only accurate to about 10%
//! in `e` once negative (tensile) normal forces were excluded, which is why
//! the calibrated form is used. The bibliographic details of Tsuji et al.
//! (1992) and Luding (2008) were not opened during this task and are
//! therefore unverified.
//!
//! The tangential force is the incremental Mindlin spring (Mindlin 1949),
//!
//! `k_t = 8 G* a`, `a = sqrt(R* delta)`,
//! `1/G* = (2 - nu_1)/G_1 + (2 - nu_2)/G_2`,
//!
//! with the Coulomb bound `|F_t| <= mu F_n` (Cundall & Strack 1979). Rolling
//! resistance applies an equal and opposite pure couple of magnitude
//! `mu_r R* F_n` opposing the relative spin of a contacting pair.
//!
//! Terms: PH-04-023, PH-04-057, PH-04-058

use echo_core::units::{Dimensionless, Pressure};

use super::math::Vec3;
use super::particle::Particle;

/// Material parameters needed by the granular contact law.
///
/// No default values are provided: elasticity, friction and restitution are
/// material properties and must be supplied by the scene or test.
///
/// Terms: PH-04-023, PH-04-057, PH-04-058
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// Young's modulus `E` (Pa).
    ///
    /// Terms: PH-04-057
    pub youngs_modulus: Pressure,
    /// Poisson's ratio `nu` (dimensionless, in (-1, 0.5)).
    ///
    /// Terms: PH-04-057
    pub poisson_ratio: Dimensionless,
    /// Coefficient of restitution `e` (dimensionless, in [0.05, 1]).
    ///
    /// The lower bound is the calibrated range of the non-tensile Hertz
    /// damping law.
    ///
    /// Terms: PH-04-023
    pub restitution: Dimensionless,
    /// Coulomb friction coefficient `mu` (dimensionless, >= 0).
    ///
    /// Terms: PH-04-023
    pub friction: Dimensionless,
    /// Rolling-resistance coefficient `mu_r` (dimensionless, >= 0).
    ///
    /// Terms: PH-04-060
    pub rolling_friction: Dimensionless,
}

impl Material {
    /// Creates a validated material description.
    ///
    /// # Panics
    ///
    /// Panics if any value is non-finite or outside its documented range.
    ///
    /// Terms: PH-04-023, PH-04-057
    pub fn new(
        youngs_modulus: Pressure,
        poisson_ratio: Dimensionless,
        restitution: Dimensionless,
        friction: Dimensionless,
        rolling_friction: Dimensionless,
    ) -> Self {
        let e = youngs_modulus.value();
        let nu = poisson_ratio.value();
        let r = restitution.value();
        let mu = friction.value();
        let mr = rolling_friction.value();
        assert!(
            e.is_finite() && e > 0.0,
            "Young's modulus must be positive and finite"
        );
        assert!(
            nu.is_finite() && nu > -1.0 && nu < 0.5,
            "Poisson's ratio must lie in (-1, 0.5)"
        );
        assert!(
            r.is_finite() && (0.05..=1.0).contains(&r),
            "restitution coefficient must lie in [0.05, 1]"
        );
        assert!(
            mu.is_finite() && mu >= 0.0,
            "friction coefficient must be finite and non-negative"
        );
        assert!(
            mr.is_finite() && mr >= 0.0,
            "rolling friction must be finite and non-negative"
        );
        Self {
            youngs_modulus,
            poisson_ratio,
            restitution,
            friction,
            rolling_friction,
        }
    }
}

/// SI representation of [`Material`] used in the inner loops.
///
/// Terms: PH-04-023, PH-04-057
#[derive(Clone, Copy, Debug)]
pub(crate) struct MaterialSi {
    pub(crate) e_modulus: f64,
    pub(crate) poisson: f64,
    pub(crate) shear_modulus: f64,
    pub(crate) restitution: f64,
    pub(crate) friction: f64,
    pub(crate) rolling_friction: f64,
}

impl MaterialSi {
    /// Converts public typed material parameters to SI scalars.
    ///
    /// Terms: PH-04-023, PH-04-057
    pub(crate) fn from_material(m: &Material) -> Self {
        let e = m.youngs_modulus.value();
        let nu = m.poisson_ratio.value();
        Self {
            e_modulus: e,
            poisson: nu,
            shear_modulus: e / (2.0 * (1.0 + nu)),
            restitution: m.restitution.value(),
            friction: m.friction.value(),
            rolling_friction: m.rolling_friction.value(),
        }
    }
}

/// `(2/5) B(2/5, 1/2) = int_0^1 (1 - u^(5/2))^(-1/2) du`, the dimensionless
/// integral in the elastic Hertz contact time.
///
/// Terms: PH-04-057
pub(crate) const HERTZ_TIME_INTEGRAL: f64 = 1.471_637_592_162_352_3;

/// Effective contact modulus `E*`.
///
/// Terms: PH-04-057
pub(crate) fn effective_modulus(a: &MaterialSi, b: &MaterialSi) -> f64 {
    let inv =
        (1.0 - a.poisson * a.poisson) / a.e_modulus + (1.0 - b.poisson * b.poisson) / b.e_modulus;
    1.0 / inv
}

/// Effective shear modulus `G*` used by the Mindlin tangential spring.
///
/// Terms: PH-04-023, PH-04-057
pub(crate) fn effective_shear_modulus(a: &MaterialSi, b: &MaterialSi) -> f64 {
    let inv = (2.0 - a.poisson) / a.shear_modulus + (2.0 - b.poisson) / b.shear_modulus;
    1.0 / inv
}

/// Effective radius `R*`.
///
/// Terms: PH-04-023, PH-04-057
pub(crate) fn effective_radius(ra: f64, rb: f64) -> f64 {
    ra * rb / (ra + rb)
}

/// Effective mass `m*`.
///
/// Terms: PH-04-023, PH-04-057
pub(crate) fn effective_mass(ma: f64, mb: f64) -> f64 {
    ma * mb / (ma + mb)
}

/// Pair restitution used by the contact model: the smaller of the two.
///
/// The choice is a symmetric pair rule; the cards leave the mixing rule open.
/// Terms: PH-04-023
pub(crate) fn combined_restitution(a: &MaterialSi, b: &MaterialSi) -> f64 {
    a.restitution.min(b.restitution)
}

/// Pair friction: geometric mean `sqrt(mu_a mu_b)`.
///
/// Terms: PH-04-023
pub(crate) fn combined_friction(a: &MaterialSi, b: &MaterialSi) -> f64 {
    (a.friction * b.friction).sqrt()
}

/// Pair rolling friction: geometric mean `sqrt(mu_ra mu_rb)`.
///
/// Terms: PH-04-060
pub(crate) fn combined_rolling_friction(a: &MaterialSi, b: &MaterialSi) -> f64 {
    (a.rolling_friction * b.rolling_friction).sqrt()
}

/// Hertz stiffness coefficient `K = (4/3) E* sqrt(R*)`.
///
/// Terms: PH-04-057
pub(crate) fn hertz_stiffness(e_star: f64, r_star: f64) -> f64 {
    (4.0 / 3.0) * e_star * r_star.sqrt()
}

/// Elastic Hertz normal force for overlap `delta`.
///
/// Terms: PH-04-057, PH-04-058
pub(crate) fn hertz_force_mag(e_star: f64, r_star: f64, overlap: f64) -> f64 {
    if overlap <= 0.0 {
        return 0.0;
    }
    hertz_stiffness(e_star, r_star) * overlap.powf(1.5)
}

/// Hertz tangent stiffness `dF_n/ddelta = (3/2) K sqrt(delta)`.
///
/// Terms: PH-04-057
pub(crate) fn hertz_tangent_stiffness(e_star: f64, r_star: f64, overlap: f64) -> f64 {
    if overlap <= 0.0 {
        return 0.0;
    }
    1.5 * hertz_stiffness(e_star, r_star) * overlap.sqrt()
}

/// Mindlin tangential stiffness `k_t = 8 G* sqrt(R* delta)`.
///
/// Terms: PH-04-023, PH-04-057
pub(crate) fn mindlin_tangential_stiffness(g_star: f64, r_star: f64, overlap: f64) -> f64 {
    if overlap <= 0.0 {
        return 0.0;
    }
    8.0 * g_star * (r_star * overlap).sqrt()
}

/// Dimensionless Hertz damping parameter `alpha(e)` for the non-tensile
/// Hertz contact (calibrated polynomial in `-ln e`, see module docs).
///
/// Valid for `0.05 <= e <= 1`; [`Material::new`] enforces that range.
///
/// Terms: PH-04-023, PH-04-057
pub(crate) fn damping_alpha(restitution: f64) -> f64 {
    if restitution >= 1.0 {
        return 0.0;
    }
    // Ascending coefficients c_0 .. c_6 in s = -ln(e).
    const COEFFS: [f64; 7] = [
        4.948_984_670_505_227e-7,
        0.581_136_480_098_535_6,
        0.117_856_446_927_260_73,
        0.018_098_640_076_797_36,
        0.002_490_613_860_852_393_3,
        1.479_237_684_275_661_5e-4,
        4.182_855_602_553_732_6e-5,
    ];
    let s = -restitution.ln();
    let mut alpha = 0.0;
    for &c in COEFFS.iter().rev() {
        alpha = alpha * s + c;
    }
    alpha
}

/// Viscous normal damping coefficient `gamma = alpha sqrt(m* k_n)`.
///
/// Terms: PH-04-023, PH-04-057
pub(crate) fn normal_damping_coefficient(restitution: f64, m_star: f64, k_tangent: f64) -> f64 {
    damping_alpha(restitution) * (m_star * k_tangent).sqrt()
}

/// Result of a particle-particle contact evaluation.
///
/// Terms: PH-04-023
#[derive(Clone, Copy, Debug)]
pub(crate) struct PairContact {
    /// Tangential force on particle `j` from particle `i`, kept for history.
    pub(crate) ft: Vec3,
    /// Total contact force on particle `j` from particle `i`.
    pub(crate) force_on_j: Vec3,
    /// Torque on particle `i` about its centre.
    pub(crate) torque_on_i: Vec3,
    /// Torque on particle `j` about its centre.
    pub(crate) torque_on_j: Vec3,
}

/// Evaluates a pair contact between `pi` (index `i < j`) and `pj` (index `j`).
///
/// `old_ft` is the tangential force carried by the previous step, expressed as
/// the force on `pj` from `pi` in global coordinates. `dt` is the step size
/// used to advance the tangential spring; pass zero for the initialization
/// evaluation. Returns `None` when the spheres do not overlap.
///
/// Terms: PH-04-023, PH-04-057, PH-04-058
pub(crate) fn pair_contact(
    pi: &Particle,
    pj: &Particle,
    mat_i: &MaterialSi,
    mat_j: &MaterialSi,
    old_ft: Vec3,
    dt: f64,
) -> Option<PairContact> {
    let delta_vec = pj.position - pi.position;
    let dist = delta_vec.norm();
    if dist <= f64::EPSILON {
        return None;
    }
    let overlap = pi.radius + pj.radius - dist;
    if overlap <= 0.0 {
        return None;
    }
    let n = delta_vec / dist;
    let r_star = effective_radius(pi.radius, pj.radius);
    let m_star = effective_mass(pi.mass, pj.mass);
    let e_star = effective_modulus(mat_i, mat_j);
    let g_star = effective_shear_modulus(mat_i, mat_j);

    let f_elastic = hertz_force_mag(e_star, r_star, overlap);
    let k_tangent = hertz_tangent_stiffness(e_star, r_star, overlap);
    let restitution = combined_restitution(mat_i, mat_j);
    let gamma = normal_damping_coefficient(restitution, m_star, k_tangent);

    // Contact-point velocities relative to each sphere centre.
    let vi_c = pi.velocity + pi.angular_velocity.cross(n * pi.radius);
    let vj_c = pj.velocity + pj.angular_velocity.cross(n * (-pj.radius));
    let v_rel = vj_c - vi_c;
    let v_n = v_rel.dot(n);
    let v_t = v_rel - n * v_n;

    let f_n = (f_elastic - gamma * v_n).max(0.0);
    // Mindlin incremental tangential spring, projected onto the current plane.
    let mut ft = old_ft - n * old_ft.dot(n);
    if dt > 0.0 {
        let k_t = mindlin_tangential_stiffness(g_star, r_star, overlap);
        ft -= v_t * (k_t * dt);
    }
    let mu = combined_friction(mat_i, mat_j);
    let cap = mu * f_n;
    let ft_norm = ft.norm();
    if ft_norm > cap {
        ft = if ft_norm > 0.0 {
            ft * (cap / ft_norm)
        } else {
            Vec3::zero()
        };
    }

    let force_on_j = n * f_n + ft;
    let force_on_i = -force_on_j;
    // Soft-sphere contact: apply the tangential force at the midpoint of the
    // overlap region so the lever arms are R_i - delta/2 and R_j - delta/2.
    // The spin torque sum then equals -(x_j - x_i) x F, which makes total
    // angular momentum (orbital + spin) exactly conserved.
    let lever_i = (pi.radius - 0.5 * overlap).max(0.0);
    let lever_j = (pj.radius - 0.5 * overlap).max(0.0);
    let mut torque_on_i = (n * lever_i).cross(force_on_i);
    let mut torque_on_j = (n * (-lever_j)).cross(force_on_j);

    // Rolling resistance opposes relative spin; apply an equal/opposite couple
    // so total spin angular momentum is preserved.
    let rolling = combined_rolling_friction(mat_i, mat_j);
    if rolling > 0.0 && f_n > 0.0 {
        let omega_rel = pj.angular_velocity - pi.angular_velocity;
        let omega_norm = omega_rel.norm();
        if omega_norm > 1e-12 {
            let couple = omega_rel * (rolling * r_star * f_n / omega_norm);
            torque_on_j -= couple;
            torque_on_i += couple;
        }
    }

    Some(PairContact {
        ft,
        force_on_j,
        torque_on_i,
        torque_on_j,
    })
}
