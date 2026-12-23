//! Glen's flow law and the one-dimensional shallow-ice approximation (SIA).
//!
//! Glen's law (Glen, 1955, *Proc. R. Soc. A* 228; the text is unverified here) is
//! `eps_dot = A tau^n` with `n = 3` for temperate ice and `A` strongly dependent on
//! temperature. The slab solution below follows from integrating
//! `du/dz = 2 A (rho g sin(alpha) (H - z))^n` over a uniform slab of thickness `H`:
//!
//! `u(z) = 2 A / (n + 1) * (rho g sin(alpha))^n * (H^(n+1) - (H - z)^(n+1))`,
//! `q = integral_0^H u dz = 2 A / (n + 2) * (rho g sin(alpha))^n * H^(n+2)`.
//!
//! The 1-D SIA diffusion is written in finite-volume form
//!
//! `dH/dt = b - dq/dx`, `q = -K H^(n+2) |ds/dx|^(n-1) ds/dx`, `K = 2 A (rho g)^n / (n+2)`,
//!
//! where `s = b_bed + H` is the surface elevation and `b` the surface mass balance
//! (positive accumulation). Time stepping is implicit backward Euler with Newton
//! iteration and a tridiagonal solve (second-order central face flux).
//!
//! Terms: PH-10-015

use echo_core::units::{
    Acceleration, Density, Dim, Dimensionless, Frequency, Length, Pressure, Quantity, Time,
    Velocity,
};
use typenum::{N1, P2, Z0};

use super::{GlacierError, solve_tridiagonal};

/// Ice volume flux per unit width, `q`, units m^2 s^-1.
///
/// Terms: PH-10-015
pub type IceFlux<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Glen's flow-law parameters `(A, n)`.
///
/// `coefficient` is `A` in `Pa^-n s^-1` (the dimension depends on `n`, which the
/// integer-power unit system cannot express generically) and `exponent` is `n`.
///
/// Terms: PH-10-015
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlenLaw {
    coefficient: f64,
    exponent: f64,
}

impl GlenLaw {
    /// Creates a Glen law from `A` (Pa^-n s^-1) and `n`.
    ///
    /// Errors unless both are finite and strictly positive.
    ///
    /// Terms: PH-10-015
    pub fn new(coefficient: f64, exponent: f64) -> Result<Self, GlacierError> {
        if coefficient.is_finite() && coefficient > 0.0 && exponent.is_finite() && exponent > 0.0 {
            Ok(Self {
                coefficient,
                exponent,
            })
        } else {
            Err(GlacierError::InvalidParameter)
        }
    }

    /// Returns `A` in `Pa^-n s^-1`.
    ///
    /// Terms: PH-10-015
    pub fn coefficient(&self) -> f64 {
        self.coefficient
    }

    /// Returns the exponent `n`.
    ///
    /// Terms: PH-10-015
    pub fn exponent(&self) -> f64 {
        self.exponent
    }

    /// Deviatoric strain rate `eps_dot = A |tau|^(n-1) tau` in `s^-1`.
    ///
    /// Terms: PH-10-015
    pub fn strain_rate(&self, stress: Pressure<f64>) -> Frequency<f64> {
        let tau = stress.value();
        Frequency::new(self.coefficient * tau.abs().powf(self.exponent - 1.0) * tau)
    }
}

/// Flow parameters shared by the slab and SIA functions.
///
/// Terms: PH-10-015
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IceFlowParams {
    /// Glen flow law.
    pub law: GlenLaw,
    /// Ice density (about 917 kg m^-3 for glacial ice; Cuffey & Paterson 2010, unverified).
    pub density: Density<f64>,
    /// Surface gravitational acceleration.
    pub gravity: Acceleration<f64>,
}

impl IceFlowParams {
    fn validate(&self) -> Result<(), GlacierError> {
        if self.density.value().is_finite()
            && self.density.value() > 0.0
            && self.gravity.value().is_finite()
            && self.gravity.value() > 0.0
        {
            Ok(())
        } else {
            Err(GlacierError::InvalidParameter)
        }
    }

    /// `K = 2 A (rho g)^n / (n + 2)` in SI units.
    fn diffusion_factor(&self) -> f64 {
        let n = self.law.exponent();
        2.0 * self.law.coefficient() * (self.density.value() * self.gravity.value()).powf(n)
            / (n + 2.0)
    }
}

fn check_slab_inputs(
    params: &IceFlowParams,
    thickness: Length<f64>,
    slope: Dimensionless<f64>,
) -> Result<(), GlacierError> {
    params.validate()?;
    let h = thickness.value();
    let s = slope.value();
    if !h.is_finite() || h < 0.0 || !s.is_finite() || s < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(())
}

/// Basal driving stress `tau_b = rho g H sin(alpha)` of a uniform slab.
///
/// `slope` is `sin(alpha) = |ds/dx|`.
///
/// Terms: PH-10-015
pub fn basal_shear_stress(
    density: Density<f64>,
    gravity: Acceleration<f64>,
    thickness: Length<f64>,
    slope: Dimensionless<f64>,
) -> Result<Pressure<f64>, GlacierError> {
    let h = thickness.value();
    let s = slope.value();
    if !density.value().is_finite()
        || density.value() <= 0.0
        || !gravity.value().is_finite()
        || gravity.value() <= 0.0
        || !h.is_finite()
        || h < 0.0
        || !s.is_finite()
        || s < 0.0
    {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(Pressure::new(density.value() * gravity.value() * h * s))
}

/// Horizontal velocity at height `z` above the bed in a no-slip uniform slab.
///
/// `u(z) = 2A/(n+1) (rho g sin alpha)^n [H^(n+1) - (H-z)^(n+1)]`.
///
/// Terms: PH-10-015
pub fn slab_velocity_profile(
    params: &IceFlowParams,
    thickness: Length<f64>,
    slope: Dimensionless<f64>,
    height_above_bed: Length<f64>,
) -> Result<Velocity<f64>, GlacierError> {
    check_slab_inputs(params, thickness, slope)?;
    let h = thickness.value();
    let z = height_above_bed.value();
    if !z.is_finite() || z < 0.0 || z > h {
        return Err(GlacierError::InvalidParameter);
    }
    let n = params.law.exponent();
    let driving = params.density.value() * params.gravity.value() * slope.value();
    let u = 2.0 * params.law.coefficient() / (n + 1.0)
        * driving.powf(n)
        * (h.powf(n + 1.0) - (h - z).powf(n + 1.0));
    Ok(Velocity::new(u))
}

/// Surface velocity (`z = H`) of a no-slip uniform slab.
///
/// `u_s = 2A/(n+1) (rho g sin alpha)^n H^(n+1)`.
///
/// Terms: PH-10-015
pub fn slab_surface_velocity(
    params: &IceFlowParams,
    thickness: Length<f64>,
    slope: Dimensionless<f64>,
) -> Result<Velocity<f64>, GlacierError> {
    check_slab_inputs(params, thickness, slope)?;
    let h = thickness.value();
    let n = params.law.exponent();
    let driving = params.density.value() * params.gravity.value() * slope.value();
    let u = 2.0 * params.law.coefficient() / (n + 1.0) * driving.powf(n) * h.powf(n + 1.0);
    Ok(Velocity::new(u))
}

/// Depth-averaged velocity `q / H` of a no-slip uniform slab.
///
/// `u_mean = 2A/(n+2) (rho g sin alpha)^n H^(n+1)`.
///
/// Terms: PH-10-015
pub fn slab_depth_averaged_velocity(
    params: &IceFlowParams,
    thickness: Length<f64>,
    slope: Dimensionless<f64>,
) -> Result<Velocity<f64>, GlacierError> {
    check_slab_inputs(params, thickness, slope)?;
    let h = thickness.value();
    let n = params.law.exponent();
    let driving = params.density.value() * params.gravity.value() * slope.value();
    let u = 2.0 * params.law.coefficient() / (n + 2.0) * driving.powf(n) * h.powf(n + 1.0);
    Ok(Velocity::new(u))
}

/// Volume flux per unit width `q = 2A/(n+2) (rho g sin alpha)^n H^(n+2)`.
///
/// Terms: PH-10-015
pub fn slab_discharge(
    params: &IceFlowParams,
    thickness: Length<f64>,
    slope: Dimensionless<f64>,
) -> Result<IceFlux<f64>, GlacierError> {
    check_slab_inputs(params, thickness, slope)?;
    let h = thickness.value();
    let n = params.law.exponent();
    let driving = params.density.value() * params.gravity.value() * slope.value();
    let q = 2.0 * params.law.coefficient() / (n + 2.0) * driving.powf(n) * h.powf(n + 2.0);
    Ok(IceFlux::new(q))
}

/// One-dimensional SIA grid with cell-centred bed elevations and uniform spacing.
///
/// Terms: PH-10-015
#[derive(Debug, Clone, PartialEq)]
pub struct Sia1d {
    params: IceFlowParams,
    dx: Length<f64>,
    bed: Vec<Length<f64>>,
}

impl Sia1d {
    /// Builds a 1-D SIA grid on cell centres with uniform spacing `dx`.
    ///
    /// Errors if `dx` is not positive, the grid has fewer than two cells, or the
    /// parameters are invalid.
    ///
    /// Terms: PH-10-015
    pub fn new(
        params: IceFlowParams,
        dx: Length<f64>,
        bed: &[Length<f64>],
    ) -> Result<Self, GlacierError> {
        params.validate()?;
        if !dx.value().is_finite() || dx.value() <= 0.0 || bed.len() < 2 {
            return Err(GlacierError::InvalidShape);
        }
        if bed.iter().any(|b| !b.value().is_finite()) {
            return Err(GlacierError::InvalidParameter);
        }
        Ok(Self {
            params,
            dx,
            bed: bed.to_vec(),
        })
    }

    /// Number of cells.
    ///
    /// Terms: PH-10-015
    pub fn len(&self) -> usize {
        self.bed.len()
    }

    /// Returns true if the grid has no cells (never true for a constructed grid).
    ///
    /// Terms: PH-10-015
    pub fn is_empty(&self) -> bool {
        self.bed.is_empty()
    }

    /// Cell spacing.
    ///
    /// Terms: PH-10-015
    pub fn dx(&self) -> Length<f64> {
        self.dx
    }

    /// Cell-centred bed elevations.
    ///
    /// Terms: PH-10-015
    pub fn bed(&self) -> &[Length<f64>] {
        &self.bed
    }

    /// Surface elevation `s = bed + H` at cell centres.
    ///
    /// Terms: PH-10-015
    pub fn surface(&self, thickness: &[Length<f64>]) -> Result<Vec<Length<f64>>, GlacierError> {
        self.check_thickness(thickness)?;
        Ok(self
            .bed
            .iter()
            .zip(thickness)
            .map(|(b, h)| Length::new(b.value() + h.value().max(0.0)))
            .collect())
    }

    fn check_thickness(&self, thickness: &[Length<f64>]) -> Result<(), GlacierError> {
        if thickness.len() != self.bed.len() {
            return Err(GlacierError::InvalidShape);
        }
        if thickness
            .iter()
            .any(|h| !h.value().is_finite() || h.value() < 0.0)
        {
            return Err(GlacierError::InvalidParameter);
        }
        Ok(())
    }

    fn face_flux_scalar(&self, h_l: f64, h_r: f64, s_l: f64, s_r: f64) -> f64 {
        let hf = 0.5 * (h_l.max(0.0) + h_r.max(0.0));
        if hf <= 0.0 {
            return 0.0;
        }
        let n = self.params.law.exponent();
        let g = (s_r - s_l) / self.dx.value();
        let k = self.params.diffusion_factor();
        -k * hf.powf(n + 2.0) * g.abs().powf(n - 1.0) * g
    }

    fn face_flux_and_derivatives(&self, h_l: f64, h_r: f64, s_l: f64, s_r: f64) -> (f64, f64, f64) {
        let hf = 0.5 * (h_l.max(0.0) + h_r.max(0.0));
        if hf <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let n = self.params.law.exponent();
        let dx = self.dx.value();
        let g = (s_r - s_l) / dx;
        let k = self.params.diffusion_factor();
        let m = n + 2.0;
        let hf_m = hf.powf(m);
        let phi = g.abs().powf(n - 1.0) * g;
        let dphi = n * g.abs().powf(n - 1.0);
        let q = -k * hf_m * phi;
        let common = 0.5 * m * hf.powf(m - 1.0) * phi;
        let dq_dhl = -k * (common - hf_m * dphi / dx);
        let dq_dhr = -k * (common + hf_m * dphi / dx);
        (q, dq_dhl, dq_dhr)
    }

    /// Face fluxes `q` on the `N + 1` faces (zero-flux outer boundaries).
    ///
    /// Face `0` is the left boundary and face `N` the right boundary; internal
    /// face `i` lies between cells `i - 1` and `i`.
    ///
    /// Terms: PH-10-015
    pub fn face_fluxes(
        &self,
        thickness: &[Length<f64>],
    ) -> Result<Vec<IceFlux<f64>>, GlacierError> {
        self.check_thickness(thickness)?;
        let n_cells = self.bed.len();
        let mut q = vec![0.0; n_cells + 1];
        for i in 1..n_cells {
            let hl = thickness[i - 1].value();
            let hr = thickness[i].value();
            let sl = self.bed[i - 1].value() + hl;
            let sr = self.bed[i].value() + hr;
            q[i] = self.face_flux_scalar(hl, hr, sl, sr);
        }
        Ok(q.into_iter().map(IceFlux::new).collect())
    }

    /// Rate of thickness change from flux divergence alone, `-dq/dx`.
    ///
    /// Terms: PH-10-015
    pub fn flux_divergence(
        &self,
        thickness: &[Length<f64>],
    ) -> Result<Vec<Velocity<f64>>, GlacierError> {
        let q = self.face_fluxes(thickness)?;
        let dx = self.dx.value();
        let n_cells = self.bed.len();
        let mut out = Vec::with_capacity(n_cells);
        for i in 0..n_cells {
            out.push(Velocity::new(-(q[i + 1].value() - q[i].value()) / dx));
        }
        Ok(out)
    }

    /// Advances thickness by one implicit backward-Euler step with zero outer flux.
    ///
    /// `mass_balance` is `b` in m s^-1 (positive accumulation). The returned
    /// thickness is non-negative; thickness of zero cells stays zero unless
    /// accumulation is positive.
    ///
    /// Terms: PH-10-015
    pub fn step(
        &self,
        thickness: &mut [Length<f64>],
        dt: Time<f64>,
        mass_balance: &[Velocity<f64>],
    ) -> Result<(), GlacierError> {
        self.step_with_boundary_flux(
            thickness,
            dt,
            mass_balance,
            IceFlux::new(0.0),
            IceFlux::new(0.0),
        )
    }

    /// Advances thickness by one implicit backward-Euler step with prescribed face fluxes.
    ///
    /// `left_face_flux` and `right_face_flux` are the fluxes in the `+x` direction
    /// on the outer faces (positive right flux is outflow on the right; negative left
    /// flux is outflow on the left).
    ///
    /// Terms: PH-10-015
    pub fn step_with_boundary_flux(
        &self,
        thickness: &mut [Length<f64>],
        dt: Time<f64>,
        mass_balance: &[Velocity<f64>],
        left_face_flux: IceFlux<f64>,
        right_face_flux: IceFlux<f64>,
    ) -> Result<(), GlacierError> {
        self.check_thickness(thickness)?;
        if mass_balance.len() != self.bed.len() {
            return Err(GlacierError::InvalidShape);
        }
        if !dt.value().is_finite()
            || dt.value() <= 0.0
            || !left_face_flux.value().is_finite()
            || !right_face_flux.value().is_finite()
        {
            return Err(GlacierError::InvalidParameter);
        }
        let n_cells = self.bed.len();
        let dx = self.dx.value();
        let dt_val = dt.value();
        let n = self.params.law.exponent();
        let k = self.params.diffusion_factor();
        let h_old: Vec<f64> = thickness.iter().map(|h| h.value().max(0.0)).collect();
        let b: Vec<f64> = mass_balance.iter().map(|v| v.value()).collect();
        let bed: Vec<f64> = self.bed.iter().map(|v| v.value()).collect();
        let mut h = h_old.clone();

        let residual = |h: &[f64]| -> Vec<f64> {
            let mut q = vec![0.0; n_cells + 1];
            q[0] = left_face_flux.value();
            q[n_cells] = right_face_flux.value();
            for i in 1..n_cells {
                let hl = h[i - 1];
                let hr = h[i];
                let hf = 0.5 * (hl + hr);
                if hf > 0.0 {
                    let g = ((bed[i] + hr) - (bed[i - 1] + hl)) / dx;
                    q[i] = -k * hf.powf(n + 2.0) * g.abs().powf(n - 1.0) * g;
                }
            }
            let mut r = vec![0.0; n_cells];
            for i in 0..n_cells {
                r[i] = (h[i] - h_old[i]) / dt_val - b[i] + (q[i + 1] - q[i]) / dx;
            }
            r
        };

        let mut r = residual(&h);
        let scale = {
            let hmax = h_old.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0);
            let bmax = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            (hmax / dt_val).max(bmax).max(1e-12)
        };
        let mut converged = false;
        for _ in 0..60 {
            let max_r = r.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            if max_r <= 1e-11 * scale {
                converged = true;
                break;
            }
            let mut lower = vec![0.0; n_cells];
            let mut diag = vec![0.0; n_cells];
            let mut upper = vec![0.0; n_cells];
            let mut rhs = vec![0.0; n_cells];
            for i in 0..n_cells {
                diag[i] = 1.0 / dt_val;
                rhs[i] = -r[i];
                // Right face of cell i (face i + 1).
                if i + 1 < n_cells {
                    let (_, dql, dqr) = self.face_flux_and_derivatives(
                        h[i],
                        h[i + 1],
                        bed[i] + h[i],
                        bed[i + 1] + h[i + 1],
                    );
                    diag[i] += dql / dx;
                    upper[i] += dqr / dx;
                }
                // Left face of cell i (face i).
                if i > 0 {
                    let (_, dql, dqr) = self.face_flux_and_derivatives(
                        h[i - 1],
                        h[i],
                        bed[i - 1] + h[i - 1],
                        bed[i] + h[i],
                    );
                    lower[i] -= dql / dx;
                    diag[i] -= dqr / dx;
                }
            }
            let delta = match solve_tridiagonal(&lower, &diag, &upper, &rhs) {
                Some(d) => d,
                None => return Err(GlacierError::NonConvergent),
            };
            let max_delta = delta.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let old_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            let mut lambda = 1.0;
            let mut accepted = false;
            for _ in 0..25 {
                let mut trial = h.clone();
                for i in 0..n_cells {
                    trial[i] = (h[i] + lambda * delta[i]).max(0.0);
                }
                let rt = residual(&trial);
                let new_norm = rt.iter().map(|v| v * v).sum::<f64>().sqrt();
                if new_norm <= old_norm * (1.0 - 1e-4 * lambda)
                    || (lambda < 1e-8 && new_norm <= old_norm)
                {
                    h = trial;
                    r = rt;
                    accepted = true;
                    break;
                }
                lambda *= 0.5;
            }
            if !accepted {
                return Err(GlacierError::NonConvergent);
            }
            if max_delta * lambda <= 1e-12 * scale * dt_val {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(GlacierError::NonConvergent);
        }
        for (dst, val) in thickness.iter_mut().zip(h) {
            *dst = Length::new(val);
        }
        Ok(())
    }
}
