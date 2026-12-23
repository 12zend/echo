//! Viscoelastic fluids: Oldroyd-B, normal stresses, startup and extensional limits.
//!
//! Conventions
//! - Velocity gradient `L = grad u`, `L_ij = du_i / dx_j` (s^-1).
//! - Upper-convected derivative `A^(1) = dA/dt - L A - A L^T` for homogeneous
//!   flow (the advection term is omitted in a material point).
//! - Oldroyd-B: `tau_p + lambda tau_p^(1) = 2 eta_p D = eta_p (L + L^T)` and
//!   total stress `tau = 2 eta_s D + tau_p`.
//!
//! Steady simple shear gives `tau_xy = eta_p gamma_dot`, `N_1 = 2 eta_p lambda gamma_dot^2`,
//! `N_2 = 0` (card `PH-05-077` T1). These follow directly from the upper-convected
//! equation above; the card cites Bird, Armstrong & Hassager (1987), which was
//! not opened on this branch (bibliographic detail unverified).
//!
//! Startup simple shear from rest (`gamma_dot = const`, `t >= 0`):
//! `tau_xy^p(t) = eta_p gamma_dot (1 - exp(-s))`,
//! `N_1(t) = 2 eta_p lambda gamma_dot^2 [1 - (1 + s) exp(-s)]`, `s = t / lambda`.
//!
//! Steady uniaxial extension `u = (-rate/2 x, -rate/2 y, rate z)`:
//! `N_1^p = tau_zz^p - tau_xx^p = 3 eta_p rate / ((1 - 2 lambda rate)(1 + lambda rate))`,
//! which diverges at `lambda rate -> 1/2` (and at `lambda rate -> -1` from the
//! compression side). The extensional viscosity is the total normal stress
//! difference divided by `rate`, tending to the Trouton ratio 3 as `lambda -> 0`.
//!
//! Terms: PH-05-077

use echo_core::units::{Acceleration, Density, Dimensionless, Length, Time};

use super::{
    DynamicViscosity, RheologyError, ShearRate, ShearStress, require_finite, require_non_negative,
    require_positive,
};

/// Symmetric 3x3 stress tensor in Pa.
///
/// Terms: PH-05-077
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymmetricStress {
    /// Component `tau_xx`.
    pub xx: ShearStress,
    /// Component `tau_yy`.
    pub yy: ShearStress,
    /// Component `tau_zz`.
    pub zz: ShearStress,
    /// Component `tau_xy = tau_yx`.
    pub xy: ShearStress,
    /// Component `tau_xz = tau_zx`.
    pub xz: ShearStress,
    /// Component `tau_yz = tau_zy`.
    pub yz: ShearStress,
}

impl SymmetricStress {
    /// Zero stress tensor.
    ///
    /// Terms: PH-05-077
    pub fn zero() -> Self {
        Self {
            xx: ShearStress::new(0.0),
            yy: ShearStress::new(0.0),
            zz: ShearStress::new(0.0),
            xy: ShearStress::new(0.0),
            xz: ShearStress::new(0.0),
            yz: ShearStress::new(0.0),
        }
    }

    /// Constructs a tensor from its six independent components.
    ///
    /// Terms: PH-05-077
    pub fn new(
        xx: ShearStress,
        yy: ShearStress,
        zz: ShearStress,
        xy: ShearStress,
        xz: ShearStress,
        yz: ShearStress,
    ) -> Self {
        Self {
            xx,
            yy,
            zz,
            xy,
            xz,
            yz,
        }
    }

    /// First normal stress difference in simple shear `N_1 = tau_xx - tau_yy`.
    ///
    /// Terms: PH-05-077
    pub fn first_normal_difference(&self) -> ShearStress {
        self.xx - self.yy
    }

    /// Second normal stress difference in simple shear `N_2 = tau_yy - tau_zz`.
    ///
    /// Terms: PH-05-077
    pub fn second_normal_difference(&self) -> ShearStress {
        self.yy - self.zz
    }

    fn matrix(self) -> [[f64; 3]; 3] {
        [
            [self.xx.value(), self.xy.value(), self.xz.value()],
            [self.xy.value(), self.yy.value(), self.yz.value()],
            [self.xz.value(), self.yz.value(), self.zz.value()],
        ]
    }

    fn from_matrix(m: [[f64; 3]; 3]) -> Self {
        Self {
            xx: ShearStress::new(m[0][0]),
            yy: ShearStress::new(m[1][1]),
            zz: ShearStress::new(m[2][2]),
            xy: ShearStress::new(0.5 * (m[0][1] + m[1][0])),
            xz: ShearStress::new(0.5 * (m[0][2] + m[2][0])),
            yz: ShearStress::new(0.5 * (m[1][2] + m[2][1])),
        }
    }
}

/// Velocity gradient tensor `L_ij = du_i / dx_j` in s^-1.
///
/// Terms: PH-05-077
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VelocityGradient {
    data: [[f64; 3]; 3],
}

impl VelocityGradient {
    /// Creates a gradient from a matrix of values in s^-1.
    ///
    /// # Errors
    ///
    /// Rejects non-finite entries.
    ///
    /// Terms: PH-05-077
    pub fn from_per_second(matrix: [[f64; 3]; 3]) -> Result<Self, RheologyError> {
        for row in &matrix {
            for &v in row {
                require_finite(v, "velocity gradient")?;
            }
        }
        Ok(Self { data: matrix })
    }

    /// Entries in s^-1.
    ///
    /// Terms: PH-05-077
    pub fn per_second(&self) -> [[f64; 3]; 3] {
        self.data
    }

    /// Simple shear `u_x = gamma_dot y` (`L_xy = gamma_dot`).
    ///
    /// Terms: PH-05-077
    pub fn simple_shear(shear_rate: ShearRate) -> Self {
        let g = shear_rate.value();
        Self {
            data: [[0.0, g, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }
    }

    /// Uniaxial extension `u = (-rate/2 x, -rate/2 y, rate z)`.
    ///
    /// Terms: PH-05-077
    pub fn uniaxial_extension(rate: ShearRate) -> Self {
        let r = rate.value();
        Self {
            data: [[-0.5 * r, 0.0, 0.0], [0.0, -0.5 * r, 0.0], [0.0, 0.0, r]],
        }
    }

    /// Rigid-body rotation about z with angular rate `omega`:
    /// `u = (-omega y, omega x, 0)`, so `L_xy = -omega`, `L_yx = omega`.
    ///
    /// Terms: PH-05-077
    pub fn rigid_rotation(omega: ShearRate) -> Self {
        let w = omega.value();
        Self {
            data: [[0.0, -w, 0.0], [w, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }
    }
}

/// Oldroyd-B fluid.
///
/// Terms: PH-05-077
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OldroydB {
    /// Solvent viscosity `eta_s`.
    pub solvent_viscosity: DynamicViscosity,
    /// Polymer viscosity `eta_p`.
    pub polymer_viscosity: DynamicViscosity,
    /// Relaxation time `lambda`.
    pub relaxation_time: Time,
}

/// Simple-shear stresses split into polymer and total parts.
///
/// Terms: PH-05-077
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimpleShearStress {
    /// Polymer shear stress `tau_xy^p`.
    pub polymer_shear: ShearStress,
    /// Total shear stress `eta_s gamma_dot + tau_xy^p`.
    pub total_shear: ShearStress,
    /// First normal stress difference `N_1 = tau_xx - tau_yy`.
    pub first_normal_stress_difference: ShearStress,
    /// Second normal stress difference `N_2` (zero for Oldroyd-B).
    pub second_normal_stress_difference: ShearStress,
}

/// Steady uniaxial extensional stresses.
///
/// Terms: PH-05-077
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtensionalState {
    /// Polymer normal stress difference `tau_zz^p - tau_xx^p`.
    pub polymer_normal_difference: ShearStress,
    /// Total normal stress difference including the solvent.
    pub total_normal_difference: ShearStress,
    /// Extensional viscosity `(tau_zz - tau_xx) / rate`.
    pub extensional_viscosity: DynamicViscosity,
}

impl OldroydB {
    /// Validates non-negative viscosities and relaxation time, positive total viscosity.
    ///
    /// Terms: PH-05-077
    pub fn new(
        solvent_viscosity: DynamicViscosity,
        polymer_viscosity: DynamicViscosity,
        relaxation_time: Time,
    ) -> Result<Self, RheologyError> {
        require_non_negative(solvent_viscosity.value(), "solvent viscosity")?;
        require_non_negative(polymer_viscosity.value(), "polymer viscosity")?;
        require_non_negative(relaxation_time.value(), "relaxation time")?;
        require_positive(
            solvent_viscosity.value() + polymer_viscosity.value(),
            "total viscosity",
        )?;
        Ok(Self {
            solvent_viscosity,
            polymer_viscosity,
            relaxation_time,
        })
    }

    /// Zero-shear total viscosity `eta_s + eta_p`.
    ///
    /// Terms: PH-05-077
    pub fn zero_shear_viscosity(&self) -> DynamicViscosity {
        DynamicViscosity::new(self.solvent_viscosity.value() + self.polymer_viscosity.value())
    }

    /// Polymer stress rate `d tau_p / dt` for homogeneous flow.
    ///
    /// `d tau_p/dt = L tau_p + tau_p L^T - tau_p/lambda + (eta_p/lambda)(L + L^T)`.
    ///
    /// Terms: PH-05-077
    pub fn polymer_stress_rate(
        &self,
        stress: SymmetricStress,
        gradient: &VelocityGradient,
    ) -> Result<SymmetricStress, RheologyError> {
        let eta_p = self.polymer_viscosity.value();
        let lambda = self.relaxation_time.value();
        if lambda == 0.0 {
            return Err(RheologyError::OutOfRange {
                quantity: "Oldroyd-B stress rate",
                range: "relaxation time > 0 (use integrate_step for the Newtonian lambda = 0 limit)",
            });
        }
        let l = gradient.data;
        let t = stress.matrix();
        let mut out = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut lt = 0.0;
                let mut tl = 0.0;
                for k in 0..3 {
                    lt += l[i][k] * t[k][j];
                    tl += t[i][k] * l[j][k];
                }
                // Symmetric upper-convected terms plus the source and damping.
                let source = eta_p / lambda * (l[i][j] + l[j][i]);
                out[i][j] = lt + tl - t[i][j] / lambda + source;
            }
        }
        Ok(SymmetricStress::from_matrix(out))
    }

    /// Total stress `tau = 2 eta_s D + tau_p`.
    ///
    /// Terms: PH-05-077
    pub fn total_stress(
        &self,
        polymer_stress: SymmetricStress,
        gradient: &VelocityGradient,
    ) -> SymmetricStress {
        let eta_s = self.solvent_viscosity.value();
        let l = gradient.data;
        let p = polymer_stress.matrix();
        let mut m = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = p[i][j] + eta_s * (l[i][j] + l[j][i]);
            }
        }
        SymmetricStress::from_matrix(m)
    }

    /// Integrates the polymer stress over `dt` with constant velocity gradient
    /// using classical RK4.
    ///
    /// At `lambda = 0` the constitutive equation reduces to the instantaneous
    /// Newtonian stress `tau_p = eta_p (L + L^T)` and that value is returned.
    ///
    /// # Errors
    ///
    /// Rejects a non-positive or non-finite time step.
    ///
    /// Terms: PH-05-077
    pub fn integrate_step(
        &self,
        stress: SymmetricStress,
        gradient: &VelocityGradient,
        dt: Time,
    ) -> Result<SymmetricStress, RheologyError> {
        let h = require_positive(dt.value(), "time step")?;
        if self.relaxation_time.value() == 0.0 {
            let eta_p = self.polymer_viscosity.value();
            let l = gradient.data;
            let mut m = [[0.0_f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] = eta_p * (l[i][j] + l[j][i]);
                }
            }
            return Ok(SymmetricStress::from_matrix(m));
        }
        let add = |a: SymmetricStress, b: SymmetricStress, scale: f64| {
            SymmetricStress::new(
                ShearStress::new(a.xx.value() + scale * b.xx.value()),
                ShearStress::new(a.yy.value() + scale * b.yy.value()),
                ShearStress::new(a.zz.value() + scale * b.zz.value()),
                ShearStress::new(a.xy.value() + scale * b.xy.value()),
                ShearStress::new(a.xz.value() + scale * b.xz.value()),
                ShearStress::new(a.yz.value() + scale * b.yz.value()),
            )
        };
        let k1 = self.polymer_stress_rate(stress, gradient)?;
        let k2 = self.polymer_stress_rate(add(stress, k1, 0.5 * h), gradient)?;
        let k3 = self.polymer_stress_rate(add(stress, k2, 0.5 * h), gradient)?;
        let k4 = self.polymer_stress_rate(add(stress, k3, h), gradient)?;
        Ok(SymmetricStress::new(
            ShearStress::new(
                stress.xx.value()
                    + h / 6.0
                        * (k1.xx.value()
                            + 2.0 * k2.xx.value()
                            + 2.0 * k3.xx.value()
                            + k4.xx.value()),
            ),
            ShearStress::new(
                stress.yy.value()
                    + h / 6.0
                        * (k1.yy.value()
                            + 2.0 * k2.yy.value()
                            + 2.0 * k3.yy.value()
                            + k4.yy.value()),
            ),
            ShearStress::new(
                stress.zz.value()
                    + h / 6.0
                        * (k1.zz.value()
                            + 2.0 * k2.zz.value()
                            + 2.0 * k3.zz.value()
                            + k4.zz.value()),
            ),
            ShearStress::new(
                stress.xy.value()
                    + h / 6.0
                        * (k1.xy.value()
                            + 2.0 * k2.xy.value()
                            + 2.0 * k3.xy.value()
                            + k4.xy.value()),
            ),
            ShearStress::new(
                stress.xz.value()
                    + h / 6.0
                        * (k1.xz.value()
                            + 2.0 * k2.xz.value()
                            + 2.0 * k3.xz.value()
                            + k4.xz.value()),
            ),
            ShearStress::new(
                stress.yz.value()
                    + h / 6.0
                        * (k1.yz.value()
                            + 2.0 * k2.yz.value()
                            + 2.0 * k3.yz.value()
                            + k4.yz.value()),
            ),
        ))
    }

    /// Steady simple-shear stresses.
    ///
    /// `tau_xy^p = eta_p gamma_dot`, total `tau_xy = (eta_s + eta_p) gamma_dot`,
    /// `N_1 = 2 eta_p lambda gamma_dot^2`, `N_2 = 0`.
    ///
    /// Terms: PH-05-077
    pub fn steady_simple_shear(
        &self,
        shear_rate: ShearRate,
    ) -> Result<SimpleShearStress, RheologyError> {
        let g = require_finite(shear_rate.value(), "shear rate")?;
        let eta_p = self.polymer_viscosity.value();
        let eta_total = self.zero_shear_viscosity().value();
        let lambda = self.relaxation_time.value();
        Ok(SimpleShearStress {
            polymer_shear: ShearStress::new(eta_p * g),
            total_shear: ShearStress::new(eta_total * g),
            first_normal_stress_difference: ShearStress::new(2.0 * eta_p * lambda * g * g),
            second_normal_stress_difference: ShearStress::new(0.0),
        })
    }

    /// Startup of simple shear at constant `shear_rate` from rest.
    ///
    /// `tau_xy^p(t) = eta_p gamma_dot (1 - e^{-s})`,
    /// `N_1(t) = 2 eta_p lambda gamma_dot^2 [1 - (1 + s) e^{-s}]`, `s = t/lambda`.
    ///
    /// At `lambda = 0` the Newtonian limit (`tau_xy^p = eta_p gamma_dot`, `N_1 = 0`)
    /// is returned.
    ///
    /// Terms: PH-05-077
    pub fn startup_simple_shear(
        &self,
        shear_rate: ShearRate,
        time: Time,
    ) -> Result<SimpleShearStress, RheologyError> {
        let g = require_finite(shear_rate.value(), "shear rate")?;
        let t = require_non_negative(time.value(), "startup time")?;
        let eta_p = self.polymer_viscosity.value();
        let eta_s = self.solvent_viscosity.value();
        let lambda = self.relaxation_time.value();
        if lambda == 0.0 {
            return Ok(SimpleShearStress {
                polymer_shear: ShearStress::new(eta_p * g),
                total_shear: ShearStress::new((eta_s + eta_p) * g),
                first_normal_stress_difference: ShearStress::new(0.0),
                second_normal_stress_difference: ShearStress::new(0.0),
            });
        }
        let s = t / lambda;
        let decay = (-s).exp();
        let polymer_shear = eta_p * g * (1.0 - decay);
        let normal = 2.0 * eta_p * lambda * g * g * (1.0 - (1.0 + s) * decay);
        Ok(SimpleShearStress {
            polymer_shear: ShearStress::new(polymer_shear),
            total_shear: ShearStress::new(eta_s * g + polymer_shear),
            first_normal_stress_difference: ShearStress::new(normal),
            second_normal_stress_difference: ShearStress::new(0.0),
        })
    }

    /// Steady uniaxial extension at constant rate.
    ///
    /// # Errors
    ///
    /// Returns [`RheologyError::OutOfRange`] when the denominator vanishes or
    /// changes sign (`lambda * rate >= 1/2` or `lambda * rate <= -1`).
    ///
    /// Terms: PH-05-077
    pub fn steady_uniaxial_extension(
        &self,
        rate: ShearRate,
    ) -> Result<ExtensionalState, RheologyError> {
        let r = require_finite(rate.value(), "extension rate")?;
        let eta_s = self.solvent_viscosity.value();
        let eta_p = self.polymer_viscosity.value();
        let lambda = self.relaxation_time.value();
        let lambda_r = lambda * r;
        if lambda > 0.0 && (lambda_r >= 0.5 || lambda_r <= -1.0) {
            return Err(RheologyError::OutOfRange {
                quantity: "uniaxial extension rate",
                range: "lambda * rate < 1/2 and lambda * rate > -1",
            });
        }
        let (polymer_diff, ext_visc_polymer) = if r == 0.0 {
            (0.0, 3.0 * eta_p)
        } else if lambda == 0.0 {
            (3.0 * eta_p * r, 3.0 * eta_p)
        } else {
            let denom = (1.0 - 2.0 * lambda_r) * (1.0 + lambda_r);
            let diff = 3.0 * eta_p * r / denom;
            (diff, 3.0 * eta_p / denom)
        };
        let total_diff = 3.0 * eta_s * r + polymer_diff;
        let ext_visc = 3.0 * eta_s + ext_visc_polymer;
        Ok(ExtensionalState {
            polymer_normal_difference: ShearStress::new(polymer_diff),
            total_normal_difference: ShearStress::new(total_diff),
            extensional_viscosity: DynamicViscosity::new(ext_visc),
        })
    }
}

/// Low-order rod-climbing height estimate `h ~ N_1 / (rho g)`.
///
/// This is the order-of-magnitude balance in `PH-05-077` §10; the O(1) coefficient
/// is not known from the card (unverified primary source), so the function
/// returns the estimate without an empirical factor. A negative `N_1` gives a
/// negative (depressed) height.
///
/// Terms: PH-05-077
pub fn weissenberg_climb_height(
    normal_stress_difference: ShearStress,
    density: Density,
    gravity: Acceleration,
) -> Result<Length, RheologyError> {
    let n1 = require_finite(
        normal_stress_difference.value(),
        "first normal stress difference",
    )?;
    let rho = require_positive(density.value(), "density")?;
    let g = require_positive(gravity.value(), "gravity")?;
    Ok(Length::new(n1 / (rho * g)))
}

/// Center depression depth `omega^2 R^2 / (2 g)` of a Newtonian free surface
/// rotating with angular speed `omega` in a cylinder of radius `R`.
///
/// Terms: PH-05-077
pub fn newtonian_free_surface_depression(
    angular_speed: ShearRate,
    radius: Length,
    gravity: Acceleration,
) -> Result<Length, RheologyError> {
    let omega = require_non_negative(angular_speed.value(), "angular speed")?;
    let r = require_positive(radius.value(), "radius")?;
    let g = require_positive(gravity.value(), "gravity")?;
    Ok(Length::new(omega * omega * r * r / (2.0 * g)))
}

/// Convenience constructor from dimensionless parameters for tests.
///
/// Terms: PH-05-077
impl OldroydB {
    /// Creates an Oldroyd-B fluid from numeric SI values (Pa s, Pa s, s).
    ///
    /// Terms: PH-05-077
    pub fn from_si(
        solvent_viscosity: f64,
        polymer_viscosity: f64,
        relaxation_time: f64,
    ) -> Result<Self, RheologyError> {
        Self::new(
            DynamicViscosity::new(solvent_viscosity),
            DynamicViscosity::new(polymer_viscosity),
            Time::new(relaxation_time),
        )
    }

    /// Dimensionless Weissenberg number `Wi = lambda * rate`.
    ///
    /// Terms: PH-05-077
    pub fn weissenberg_number(&self, rate: ShearRate) -> Result<Dimensionless, RheologyError> {
        let r = require_finite(rate.value(), "rate")?;
        Ok(Dimensionless::new(self.relaxation_time.value() * r))
    }
}
