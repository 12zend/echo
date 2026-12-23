//! Two-dimensional periodic sand field and its spectral bed evolution.
//!
//! The field has `nx` cells along the wind (`x`, periodic, `nx` a power of two)
//! and `nz` cells across the wind (`z`, periodic). The bed balance
//!
//! ```text
//! ∂h/∂t = −(1/ρ_b) ∂q/∂x
//! ```
//!
//! is evolved spectrally in `x`:
//!
//! 1. Fourier transform the height along each row;
//! 2. apply the linear-theory relief speed-up `|k| h` and the slope response
//!    `∂h/∂x` to get the friction-velocity perturbation;
//! 3. evaluate the Bagnold flux with its threshold at each cell;
//! 4. solve the saturation relaxation `q + L ∂q/∂x = q_sat` exactly in Fourier
//!    space (`q_hat = q_sat_hat / (1 + i k L)`);
//! 5. take `∂q/∂x` spectrally and update `h`.
//!
//! The zero Fourier mode is untouched, so the mean height and total sand mass
//! are conserved to rounding. Slopes steeper than the angle of repose are
//! relaxed by pairwise sand transfer in [`DuneField::avalanche`], which also
//! conserves mass exactly (up to floating-point rounding of the transfers).
//!
//! Terms: PH-13-031, PH-13-032

use std::f64::consts::TAU;

use echo_core::math::complex::Complex64;
use echo_core::units::{Density, Dimensionless, Length, Mass, Time};

use super::AeolianError;
use super::flux::bagnold_flux_unchecked;
use super::model::AeolianModel;

/// In-place radix-2 fast Fourier transform (forward: `exp(−i k x)`).
fn fft(data: &mut [Complex64], inverse: bool) -> Result<(), AeolianError> {
    let n = data.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(AeolianError::InvalidParameter(
            "FFT length must be a non-zero power of two",
        ));
    }
    if n == 1 {
        return Ok(());
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            data.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let angle = TAU / len as f64 * if inverse { 1.0 } else { -1.0 };
        let root = Complex64::from_polar(1.0, angle);
        let half = len / 2;
        let mut start = 0usize;
        while start < n {
            let mut w = Complex64::ONE;
            for k in 0..half {
                let u = data[start + k];
                let v = data[start + k + half] * w;
                data[start + k] = u + v;
                data[start + k + half] = u - v;
                w = w * root;
            }
            start += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = Complex64::real(1.0 / n as f64);
        for z in data.iter_mut() {
            *z = *z * inv_n;
        }
    }
    Ok(())
}

/// Signed wavenumbers for a periodic grid of `n` cells with spacing `dx`.
///
/// The Nyquist mode (`m = n/2`) and the mean (`m = 0`) both get wavenumber 0
/// so that every real field stays real-valued under the derivative and
/// relaxation multipliers; for a smooth resolved field the Nyquist amplitude is
/// negligible. The sign convention matches [`fft`]: `e^{+i k x}` in real space
/// for forward index `m` below `n/2`, and `k` negative for modes above `n/2`.
fn wavenumbers(n: usize, dx: f64) -> Result<Vec<f64>, AeolianError> {
    if n == 0 || !n.is_power_of_two() {
        return Err(AeolianError::InvalidParameter(
            "grid length must be a non-zero power of two",
        ));
    }
    if !dx.is_finite() || dx <= 0.0 {
        return Err(AeolianError::InvalidParameter(
            "grid spacing must be finite and positive",
        ));
    }
    let mut k = vec![0.0; n];
    if n == 1 {
        return Ok(k);
    }
    let denom = n as f64 * dx;
    for (m, slot) in k.iter_mut().enumerate() {
        if m == 0 || m * 2 == n {
            *slot = 0.0;
        } else {
            let signed = if m < n - m {
                m as i64
            } else {
                m as i64 - n as i64
            };
            *slot = TAU * signed as f64 / denom;
        }
    }
    Ok(k)
}

/// Two-dimensional periodic sand bed with height `h(x, z)` in metres.
///
/// Heights are the sand-surface elevation relative to an arbitrary datum;
/// the bed mass balance depends only on height differences. `nx` must be a
/// power of two (spectral transform along the wind); `nz` may be any positive
/// number. Both directions are periodic.
///
/// Terms: PH-13-031, PH-13-032
#[derive(Debug, Clone, PartialEq)]
pub struct DuneField {
    nx: usize,
    nz: usize,
    dx: Length,
    dz: Length,
    heights: Vec<Length>,
}

impl DuneField {
    /// Builds a field from cell-centred heights in row-major order
    /// (`index = iz * nx + ix`).
    ///
    /// Terms: PH-13-031, PH-13-032
    pub fn new(
        nx: usize,
        nz: usize,
        dx: Length,
        dz: Length,
        heights: Vec<Length>,
    ) -> Result<Self, AeolianError> {
        if nx == 0 || nz == 0 || !nx.is_power_of_two() {
            return Err(AeolianError::InvalidParameter(
                "nx must be a power of two and nz positive",
            ));
        }
        let dxv = dx.value();
        let dzv = dz.value();
        if !(dxv.is_finite() && dzv.is_finite() && dxv > 0.0 && dzv > 0.0) {
            return Err(AeolianError::InvalidParameter(
                "grid spacings must be finite and positive",
            ));
        }
        if heights.len() != nx * nz {
            return Err(AeolianError::InvalidParameter(
                "height array length must equal nx * nz",
            ));
        }
        if heights.iter().any(|h| !h.value().is_finite()) {
            return Err(AeolianError::InvalidParameter("all heights must be finite"));
        }
        Ok(Self {
            nx,
            nz,
            dx,
            dz,
            heights,
        })
    }

    /// Number of cells along the wind.
    ///
    /// Terms: PH-13-031
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Number of cells across the wind.
    ///
    /// Terms: PH-13-031
    pub fn nz(&self) -> usize {
        self.nz
    }

    /// Cell width along the wind (m).
    ///
    /// Terms: PH-13-031
    pub fn dx(&self) -> Length {
        self.dx
    }

    /// Cell width across the wind (m).
    ///
    /// Terms: PH-13-031
    pub fn dz(&self) -> Length {
        self.dz
    }

    /// Cell-centred heights in row-major order (`iz * nx + ix`).
    ///
    /// Terms: PH-13-031
    pub fn heights(&self) -> &[Length] {
        &self.heights
    }

    /// Total sand mass `ρ_b Σ h dx dz` in kilograms (signed relative to the
    /// height datum).
    ///
    /// Terms: PH-13-031
    pub fn total_mass(&self, bed_density: Density) -> Result<Mass, AeolianError> {
        let rho = bed_density.value();
        if !rho.is_finite() || rho <= 0.0 {
            return Err(AeolianError::InvalidParameter(
                "bed density must be finite and positive",
            ));
        }
        let cell_volume = self.dx.value() * self.dz.value();
        let sum: f64 = self.heights.iter().map(|h| h.value()).sum();
        Ok(Mass::new(rho * cell_volume * sum))
    }

    /// Rate of change `∂h/∂t` (m s⁻¹) for a given height array (m).
    fn transport_rate(
        heights: &[f64],
        nx: usize,
        nz: usize,
        kvec: &[f64],
        model: &AeolianModel,
    ) -> Result<Vec<f64>, AeolianError> {
        let u0 = model.wind_u_star.value();
        let alpha_r = model.relief_response.into_scalar();
        let alpha_s = model.slope_response.into_scalar();
        let lag = model.saturation_length.value();
        let rho_b = model.bed_density.value();

        let mut rate = vec![0.0_f64; nx * nz];
        let mut scratch = vec![Complex64::ZERO; nx];
        let mut perturb_spec = vec![Complex64::ZERO; nx];
        let mut flux_deriv = vec![Complex64::ZERO; nx];

        for iz in 0..nz {
            let base = iz * nx;
            for ix in 0..nx {
                scratch[ix] = Complex64::real(heights[base + ix]);
            }
            fft(&mut scratch, false)?;
            for m in 0..nx {
                let k = kvec[m];
                let coeff = Complex64::new(alpha_r * k.abs(), alpha_s * k);
                perturb_spec[m] = coeff * scratch[m];
            }
            fft(&mut perturb_spec, true)?;
            for ix in 0..nx {
                let factor = 1.0 + perturb_spec[ix].re;
                let u = u0 * factor;
                if !u.is_finite() || u < 0.0 || factor <= 0.0 {
                    return Err(AeolianError::OutOfRange(
                        "linear wind perturbation made u* negative or non-finite",
                    ));
                }
                scratch[ix] = Complex64::real(bagnold_flux_unchecked(u, &model.bagnold));
            }
            fft(&mut scratch, false)?;
            for m in 0..nx {
                let k = kvec[m];
                let denom = Complex64::new(1.0, k * lag);
                let deriv = Complex64::new(0.0, k);
                flux_deriv[m] = deriv * scratch[m] / denom;
            }
            fft(&mut flux_deriv, true)?;
            for ix in 0..nx {
                rate[base + ix] = -flux_deriv[ix].re / rho_b;
            }
        }
        Ok(rate)
    }

    /// Advances the bed by one classical fourth-order Runge–Kutta step of the
    /// coupled transport model (no avalanching; call
    /// [`DuneField::avalanche`] separately).
    ///
    /// The explicit stability bound of the high-wavenumber damping
    /// `(q_0/ρ_b) c_r k / L` applies; `dt` must be finite and positive.
    ///
    /// Terms: PH-13-031, PH-13-032
    pub fn step(&mut self, dt: Time, model: &AeolianModel) -> Result<(), AeolianError> {
        model.validate()?;
        let dtv = dt.value();
        if !dtv.is_finite() || dtv <= 0.0 {
            return Err(AeolianError::InvalidParameter(
                "time step must be finite and positive",
            ));
        }
        let nx = self.nx;
        let nz = self.nz;
        let kvec = wavenumbers(nx, self.dx.value())?;
        let h: Vec<f64> = self.heights.iter().map(|v| v.value()).collect();

        let k1 = Self::transport_rate(&h, nx, nz, &kvec, model)?;
        let h2: Vec<f64> = h
            .iter()
            .zip(k1.iter())
            .map(|(&v, &k)| v + 0.5 * dtv * k)
            .collect();
        let k2 = Self::transport_rate(&h2, nx, nz, &kvec, model)?;
        let h3: Vec<f64> = h
            .iter()
            .zip(k2.iter())
            .map(|(&v, &k)| v + 0.5 * dtv * k)
            .collect();
        let k3 = Self::transport_rate(&h3, nx, nz, &kvec, model)?;
        let h4: Vec<f64> = h
            .iter()
            .zip(k3.iter())
            .map(|(&v, &k)| v + dtv * k)
            .collect();
        let k4 = Self::transport_rate(&h4, nx, nz, &kvec, model)?;

        for i in 0..self.heights.len() {
            let delta = dtv / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            let new_h = h[i] + delta;
            if !new_h.is_finite() {
                return Err(AeolianError::OutOfRange(
                    "bed update produced a non-finite height",
                ));
            }
            self.heights[i] = Length::new(new_h);
        }
        Ok(())
    }

    /// Relaxes all slopes steeper than `repose_slope = tan θ_r` by pairwise,
    /// mass-conserving sand transfer between periodic neighbours along `x`
    /// and `z`.
    ///
    /// Stops when the largest unresolved height difference across an edge,
    /// `|h_i − h_j| − tan θ_r · dist`, is at most `tolerance` (metres) and
    /// returns the number of Gauss–Seidel sweeps used. If that does not happen
    /// within `max_sweeps`, returns [`AeolianError::NotConverged`].
    ///
    /// Terms: PH-13-031
    pub fn avalanche(
        &mut self,
        repose_slope: Dimensionless,
        tolerance: Length,
        max_sweeps: usize,
    ) -> Result<usize, AeolianError> {
        let tan = repose_slope.into_scalar();
        let tol = tolerance.value();
        if !tan.is_finite() || tan < 0.0 {
            return Err(AeolianError::InvalidParameter(
                "repose slope tangent must be finite and non-negative",
            ));
        }
        if !tol.is_finite() || tol < 0.0 {
            return Err(AeolianError::InvalidParameter(
                "avalanche tolerance must be finite and non-negative",
            ));
        }
        let mut sweeps = 0usize;
        loop {
            if self.max_slope_excess(tan) <= tol {
                return Ok(sweeps);
            }
            if sweeps >= max_sweeps {
                return Err(AeolianError::NotConverged(
                    "avalanche did not reach the angle of repose",
                ));
            }
            self.sweep_slopes(tan);
            sweeps += 1;
        }
    }

    /// Largest `|h_i − h_j| − tan · dist` over all periodic edges.
    fn max_slope_excess(&self, tan: f64) -> f64 {
        let nx = self.nx;
        let nz = self.nz;
        let dx = self.dx.value();
        let dz = self.dz.value();
        let mut max_excess = 0.0_f64;
        for iz in 0..nz {
            for ix in 0..nx {
                let h = self.heights[iz * nx + ix].value();
                if nx > 1 {
                    let ix2 = (ix + 1) % nx;
                    let h2 = self.heights[iz * nx + ix2].value();
                    max_excess = max_excess.max((h - h2).abs() - tan * dx);
                }
                if nz > 1 {
                    let iz2 = (iz + 1) % nz;
                    let h2 = self.heights[iz2 * nx + ix].value();
                    max_excess = max_excess.max((h - h2).abs() - tan * dz);
                }
            }
        }
        max_excess
    }

    /// One Gauss–Seidel sweep relaxing every periodic edge to the repose slope.
    fn sweep_slopes(&mut self, tan: f64) {
        let nx = self.nx;
        let nz = self.nz;
        let dx = self.dx.value();
        let dz = self.dz.value();
        for iz in 0..nz {
            for ix in 0..nx {
                if nx > 1 {
                    let a = iz * nx + ix;
                    let b = iz * nx + (ix + 1) % nx;
                    Self::relax_pair(&mut self.heights, a, b, tan * dx);
                }
                if nz > 1 {
                    let a = iz * nx + ix;
                    let b = ((iz + 1) % nz) * nx + ix;
                    Self::relax_pair(&mut self.heights, a, b, tan * dz);
                }
            }
        }
    }

    /// Transfers sand between two cells until their height difference is at
    /// most `allowed = tan · dist`.
    fn relax_pair(heights: &mut [Length], a: usize, b: usize, allowed: f64) {
        let ha = heights[a].value();
        let hb = heights[b].value();
        let diff = ha - hb;
        let excess = diff.abs() - allowed;
        if excess <= 0.0 {
            return;
        }
        let move_amount = 0.5 * excess;
        if diff > 0.0 {
            heights[a] = Length::new(ha - move_amount);
            heights[b] = Length::new(hb + move_amount);
        } else {
            heights[a] = Length::new(ha + move_amount);
            heights[b] = Length::new(hb - move_amount);
        }
    }
}
