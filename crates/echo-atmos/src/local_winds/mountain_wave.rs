//! Linear steady mountain waves and lenticular clouds (PH-09-053, PH-09-054).
//!
//! For uniform wind `U` and Brunt-Vaisala frequency `N`, the hydrostatic linear mountain-wave
//! solution over a periodic ridge `h(x)` is
//!
//! `eta(x, z) = Re sum_k H_k exp(i (k x + m_k z))`,
//!
//! with `m_k = sign(k) N / U` chosen for upward energy propagation and `H_k` the Fourier
//! coefficients of the terrain (phase lines tilt upstream with height; reversing `U` mirrors
//! the pattern). `w = U d eta/dx`, `u' = -U d eta/dz`. The vertical wavelength is
//! `lambda_z = 2 pi |U| / N` (Scorer 1949, edition unverified; card PH-09-053).
//!
//! A lenticular cloud exists where the vertical displacement exceeds the lifting condensation
//! level `eta_LCL = (T - T_d) / (Gamma_d - Gamma_dp)` (card PH-09-054; dry adiabatic ascent
//! with the dew-point lapse rate, textbook approximations, unverified).

use std::f64::consts::PI;

use echo_core::units::{Acceleration, Frequency, Length, Temperature, Velocity};

use super::{LapseRate, LocalWindError, finite, non_negative, positive};

/// Settings of the linear hydrostatic mountain-wave model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MountainWaveSettings {
    /// Upstream wind speed (signed, positive from left to right), m s^-1.
    pub wind: Velocity,
    /// Brunt-Vaisala frequency N, s^-1 (must be positive for a stable atmosphere).
    pub brunt_vaisala: Frequency,
    /// Ridge peak height above the mean terrain, m.
    pub height: Length,
    /// Gaussian ridge half-width, m.
    pub half_width: Length,
    /// Periodic domain length, m.
    pub domain_length: Length,
    /// Number of horizontal grid points (even).
    pub nx: usize,
}

/// A grid of the linear mountain-wave field.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveField {
    /// Number of horizontal points.
    pub nx: usize,
    /// Number of vertical points.
    pub nz: usize,
    /// Domain length, m.
    pub domain_length: f64,
    /// Top height, m.
    pub z_max: f64,
    /// x coordinates (row-major `ix * nz + iz`), m.
    pub x: Vec<f64>,
    /// z coordinates (row-major `ix * nz + iz`), m.
    pub z: Vec<f64>,
    /// Vertical displacement eta, m.
    pub eta: Vec<f64>,
    /// Horizontal velocity perturbation u', m s^-1.
    pub u_pert: Vec<f64>,
    /// Vertical velocity w, m s^-1.
    pub w: Vec<f64>,
}

impl WaveField {
    /// Index of grid point `(ix, iz)`.
    pub fn index(&self, ix: usize, iz: usize) -> usize {
        ix * self.nz + iz
    }

    /// Vertical displacement at `(ix, iz)`, m.
    pub fn eta_at(&self, ix: usize, iz: usize) -> f64 {
        self.eta[self.index(ix, iz)]
    }
}

/// Vertical wavelength of a uniform hydrostatic mountain wave `2 pi |U| / N`, m.
///
/// Terms: PH-09-053
pub fn vertical_wavelength(
    wind: Velocity,
    brunt_vaisala: Frequency,
) -> Result<Length, LocalWindError> {
    let u = finite("wind", wind.value())?;
    if u == 0.0 {
        return Err(LocalWindError::OutOfRange("wind (zero)", u));
    }
    let n = positive("brunt_vaisala", brunt_vaisala.value())?;
    Ok(Length::new(2.0 * PI * u.abs() / n))
}

/// Periodic zero-mean Gaussian ridge values at the grid x coordinates.
///
/// Terms: PH-09-053
pub fn gaussian_ridge(
    height: Length,
    half_width: Length,
    domain_length: Length,
    nx: usize,
) -> Result<Vec<f64>, LocalWindError> {
    let h0 = non_negative("height", height.value())?;
    let a = positive("half_width", half_width.value())?;
    let lx = positive("domain_length", domain_length.value())?;
    if nx < 8 || nx % 2 != 0 {
        return Err(LocalWindError::Invalid("nx must be an even number >= 8"));
    }
    let mut raw = Vec::with_capacity(nx);
    for ix in 0..nx {
        let x = -0.5 * lx + ix as f64 * lx / nx as f64;
        raw.push(h0 * (-0.5 * (x / a) * (x / a)).exp());
    }
    let mean = raw.iter().sum::<f64>() / nx as f64;
    Ok(raw.into_iter().map(|v| v - mean).collect())
}

/// Computes the linear hydrostatic mountain-wave field from the terrain to `z_max`.
///
/// Terms: PH-09-053, PH-09-054
pub fn mountain_wave(
    settings: &MountainWaveSettings,
    z_max: Length,
    nz: usize,
) -> Result<WaveField, LocalWindError> {
    let u = finite("wind", settings.wind.value())?;
    if u == 0.0 {
        return Err(LocalWindError::OutOfRange("wind (zero)", u));
    }
    let n = positive("brunt_vaisala", settings.brunt_vaisala.value())?;
    let lx = positive("domain_length", settings.domain_length.value())?;
    let top = positive("z_max", z_max.value())?;
    if nz < 2 {
        return Err(LocalWindError::Invalid("nz must be at least 2"));
    }
    let nx = settings.nx;
    let terrain = gaussian_ridge(
        settings.height,
        settings.half_width,
        settings.domain_length,
        nx,
    )?;

    // Discrete Fourier transform of the zero-mean terrain, stored as (real, imag).
    let mut coeff_re = vec![0.0_f64; nx];
    let mut coeff_im = vec![0.0_f64; nx];
    let mut k = vec![0.0_f64; nx];
    let mut m = vec![0.0_f64; nx];
    let l = n / u;
    for (mode, kk) in k.iter_mut().enumerate() {
        let signed = if mode < nx / 2 {
            mode as f64
        } else {
            mode as f64 - nx as f64
        };
        *kk = 2.0 * PI * signed / lx;
        m[mode] = if mode == 0 {
            0.0
        } else if *kk > 0.0 {
            l
        } else {
            -l
        };
    }
    for (ix, h) in terrain.iter().enumerate() {
        let x = -0.5 * lx + ix as f64 * lx / nx as f64;
        for (mode, kk) in k.iter().enumerate() {
            let phase = -kk * x;
            coeff_re[mode] += h * phase.cos();
            coeff_im[mode] += h * phase.sin();
        }
    }
    for (re, im) in coeff_re.iter_mut().zip(coeff_im.iter_mut()) {
        *re /= nx as f64;
        *im /= nx as f64;
    }
    // Drop the mean mode (terrain is already zero-mean, guard rounding).
    coeff_re[0] = 0.0;
    coeff_im[0] = 0.0;

    let x_grid: Vec<f64> = (0..nx)
        .map(|ix| -0.5 * lx + ix as f64 * lx / nx as f64)
        .collect();
    let z_grid: Vec<f64> = (0..nz)
        .map(|iz| top * iz as f64 / (nz - 1) as f64)
        .collect();

    // Precompute cos/sin of k*x and m*z.
    let mut cos_kx = vec![0.0_f64; nx * nx];
    let mut sin_kx = vec![0.0_f64; nx * nx];
    for mode in 0..nx {
        for ix in 0..nx {
            let phase = k[mode] * x_grid[ix];
            cos_kx[mode * nx + ix] = phase.cos();
            sin_kx[mode * nx + ix] = phase.sin();
        }
    }
    let mut cos_mz = vec![0.0_f64; nx * nz];
    let mut sin_mz = vec![0.0_f64; nx * nz];
    for mode in 0..nx {
        for iz in 0..nz {
            let phase = m[mode] * z_grid[iz];
            cos_mz[mode * nz + iz] = phase.cos();
            sin_mz[mode * nz + iz] = phase.sin();
        }
    }

    let total = nx * nz;
    let mut eta = vec![0.0_f64; total];
    let mut u_pert = vec![0.0_f64; total];
    let mut w = vec![0.0_f64; total];
    let mut x_out = vec![0.0_f64; total];
    let mut z_out = vec![0.0_f64; total];
    for ix in 0..nx {
        for iz in 0..nz {
            let mut e = 0.0_f64;
            let mut up = 0.0_f64;
            let mut ww = 0.0_f64;
            for mode in 0..nx {
                let kr = k[mode];
                let mr = m[mode];
                let hr = coeff_re[mode];
                let hi = coeff_im[mode];
                let ckx = cos_kx[mode * nx + ix];
                let skx = sin_kx[mode * nx + ix];
                let cmz = cos_mz[mode * nz + iz];
                let smz = sin_mz[mode * nz + iz];
                let cos_phi = ckx * cmz - skx * smz;
                let sin_phi = skx * cmz + ckx * smz;
                e += hr * cos_phi - hi * sin_phi;
                // u' = m U [H_im cos phi + H_re sin phi]
                up += mr * u * (hi * cos_phi + hr * sin_phi);
                // w = k U [-H_im cos phi - H_re sin phi]
                ww += kr * u * (-hi * cos_phi - hr * sin_phi);
            }
            let idx = ix * nz + iz;
            eta[idx] = e;
            u_pert[idx] = up;
            w[idx] = ww;
            x_out[idx] = x_grid[ix];
            z_out[idx] = z_grid[iz];
        }
    }
    Ok(WaveField {
        nx,
        nz,
        domain_length: lx,
        z_max: top,
        x: x_out,
        z: z_out,
        eta,
        u_pert,
        w,
    })
}

/// Lifting condensation level from temperature and dew point,
/// `eta_LCL = (T - T_d) / (Gamma_d - Gamma_dp)`.
///
/// Terms: PH-09-054
pub fn lcl_height(
    temperature: Temperature,
    dew_point: Temperature,
    gamma_d: LapseRate,
    gamma_dp: LapseRate,
) -> Result<Length, LocalWindError> {
    let t = positive("temperature", temperature.value())?;
    let td = positive("dew point", dew_point.value())?;
    if td > t {
        return Err(LocalWindError::OutOfRange(
            "dew point above temperature",
            td - t,
        ));
    }
    let gd = positive("dry adiabatic lapse rate", gamma_d.value())?;
    let gdp = finite("dew point lapse rate", gamma_dp.value())?;
    let denom = gd - gdp;
    if denom <= 0.0 {
        return Err(LocalWindError::OutOfRange("Gamma_d - Gamma_dp", denom));
    }
    Ok(Length::new((t - td) / denom))
}

/// Cloud water proxy and condensation/deposition rate on a wave grid.
#[derive(Debug, Clone, PartialEq)]
pub struct LenticularCloud {
    /// Cloud water proxy `max(0, eta - eta_LCL)`, m.
    pub cloud: Vec<f64>,
    /// Vertical velocity w where the air is saturated, else 0, m s^-1.
    pub condensation: Vec<f64>,
}

/// Evaluates the cloud field from a mountain wave and a lifting condensation level.
///
/// Terms: PH-09-054
pub fn lenticular_cloud(field: &WaveField, lcl: Length) -> Result<LenticularCloud, LocalWindError> {
    let level = positive("lifting condensation level", lcl.value())?;
    let mut cloud = Vec::with_capacity(field.eta.len());
    let mut condensation = Vec::with_capacity(field.eta.len());
    for (eta, w) in field.eta.iter().zip(field.w.iter()) {
        let excess = (eta - level).max(0.0);
        cloud.push(excess);
        condensation.push(if excess > 0.0 { *w } else { 0.0 });
    }
    Ok(LenticularCloud {
        cloud,
        condensation,
    })
}

/// Dry adiabatic lapse rate `g / c_p` from gravity and dry air heat capacity, K m^-1.
///
/// Terms: PH-09-054
pub fn dry_lapse_rate(gravity: Acceleration, cp: f64) -> Result<LapseRate, LocalWindError> {
    let g = positive("gravity", gravity.value())?;
    let cp = positive("specific heat", cp)?;
    Ok(LapseRate::new(g / cp))
}
