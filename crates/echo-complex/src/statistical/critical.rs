//! 2D Ising model: Wolff cluster Monte Carlo and the Onsager–Yang solution.
//!
//! Hamiltonian: `H = −J Σ_{<i,j>} s_i s_j` on the square lattice with periodic
//! boundary conditions. The critical coupling is
//! `k_B T_c / J = 2 / ln(1 + √2) ≈ 2.269185` (Onsager 1944, *Phys. Rev.* 65,
//! 117; unverified: original paper not opened here).
//!
//! Spontaneous magnetization for `T < T_c` (Yang 1952, *Phys. Rev.* 85, 808;
//! unverified):
//! `m = [1 − sinh(2J/(k_B T))^{−4}]^{1/8}`.
//!
//! Internal energy per site (Onsager 1944; unverified), in units of `J`:
//! `u = −coth(2βJ) [1 + (2/π)(2 tanh²(2βJ) − 1) K(k)]`,
//! `k = 2 sinh(2βJ) / cosh²(2βJ)`, with `K` the complete elliptic integral of
//! the first kind.
//!
//! Terms: PH-19-014

use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Energy, Temperature};

use super::StatisticalError;

/// Boltzmann constant `k_B` in J K⁻¹ (CODATA 2018 exact defining value).
///
/// Terms: PH-19-014
pub const BOLTZMANN_CONSTANT: f64 = 1.380_649e-23;

/// Reduced coupling `βJ = J / (k_B T)`.
///
/// Terms: PH-19-014
pub fn reduced_coupling(
    exchange: Energy,
    temperature: Temperature,
) -> Result<Dimensionless, StatisticalError> {
    let j = exchange.value();
    let t = temperature.value();
    if !j.is_finite() || j <= 0.0 {
        return Err(StatisticalError::OutOfRange(
            "exchange coupling must be positive and finite",
        ));
    }
    if !t.is_finite() || t <= 0.0 {
        return Err(StatisticalError::OutOfRange(
            "temperature must be positive and finite",
        ));
    }
    Ok(Dimensionless::new(j / (BOLTZMANN_CONSTANT * t)))
}

/// Critical temperature `k_B T_c / J = 2 / ln(1 + √2)`.
///
/// Terms: PH-19-014
pub fn critical_temperature_reduced() -> Dimensionless {
    Dimensionless::new(2.0 / (1.0 + std::f64::consts::SQRT_2).ln())
}

/// Spontaneous magnetization from the Onsager–Yang formula (zero at and above
/// `T_c`).
///
/// Terms: PH-19-014
pub fn onsager_yang_magnetization(
    exchange: Energy,
    temperature: Temperature,
) -> Result<Dimensionless, StatisticalError> {
    let beta_j = reduced_coupling(exchange, temperature)?.into_scalar();
    let beta_c = critical_temperature_reduced().into_scalar().recip();
    if beta_j <= beta_c {
        return Ok(Dimensionless::new(0.0));
    }
    let x = 2.0 * beta_j;
    // sinh(x) can overflow far below T_c; the limit there is m = 1.
    let s = x.sinh();
    if !s.is_finite() {
        return Ok(Dimensionless::new(1.0));
    }
    let value = (1.0 - s.powi(-4)).max(0.0).powf(1.0 / 8.0);
    Ok(Dimensionless::new(value))
}

/// Complete elliptic integral of the first kind `K(k)` by the arithmetic–
/// geometric mean.
///
/// Terms: PH-19-014
fn elliptic_k(k: f64) -> f64 {
    let mut a = 1.0_f64;
    let mut b = (1.0 - k * k).max(0.0).sqrt();
    for _ in 0..64 {
        let next_a = 0.5 * (a + b);
        let next_b = (a * b).sqrt();
        a = next_a;
        b = next_b;
        if (a - b).abs() <= 1.0e-15 * a {
            break;
        }
    }
    std::f64::consts::FRAC_PI_2 / a
}

/// Onsager exact internal energy per site for the 2D square-lattice Ising
/// model with periodic boundaries.
///
/// Terms: PH-19-014
pub fn onsager_energy_per_site(
    exchange: Energy,
    temperature: Temperature,
) -> Result<Energy, StatisticalError> {
    let beta_j = reduced_coupling(exchange, temperature)?.into_scalar();
    let x = 2.0 * beta_j;
    let u_over_j = if x > 350.0 {
        // As T → 0, u/J → −2.
        -2.0
    } else {
        let tanh_x = x.tanh();
        // At the critical point the bracket has the removable limit 1 and
        // coth(x_c) = √2, giving u = −√2 J.
        if (tanh_x - std::f64::consts::FRAC_1_SQRT_2).abs() < 1.0e-13 {
            -std::f64::consts::SQRT_2
        } else {
            let sinh_x = x.sinh();
            let cosh_x = x.cosh();
            if sinh_x.abs() < 1.0e-12 {
                // T → ∞: u/J ≈ −2 βJ.
                -2.0 * beta_j
            } else {
                let coth_x = cosh_x / sinh_x;
                let k = 2.0 * sinh_x / (cosh_x * cosh_x);
                let k = k.min(1.0);
                let bracket = 1.0
                    + (2.0 / std::f64::consts::PI) * (2.0 * tanh_x * tanh_x - 1.0) * elliptic_k(k);
                -coth_x * bracket
            }
        }
    };
    Ok(Energy::new(u_over_j * exchange.value()))
}

/// Time-averaged observables from a Wolff cluster run.
///
/// Terms: PH-19-014
#[derive(Debug, Clone)]
pub struct IsingObservables {
    /// Mean signed magnetization per spin.
    pub magnetization: Dimensionless,
    /// Standard error of the signed magnetization.
    pub magnetization_stderr: Dimensionless,
    /// Mean absolute magnetization per spin.
    pub abs_magnetization: Dimensionless,
    /// Standard error of the absolute magnetization.
    pub abs_magnetization_stderr: Dimensionless,
    /// Mean energy per site.
    pub energy_per_site: Energy,
    /// Standard error of the energy per site.
    pub energy_stderr: Energy,
    /// Number of measurement sweeps.
    pub sweeps: usize,
}

/// Runs the Wolff single-cluster algorithm on an `l × l` periodic square
/// lattice and averages `|m|` and energy per site over `sweeps` measurement
/// sweeps after `warmup` discarded sweeps.
///
/// A warm-up sweep flips clusters until at least `l²` spins have been flipped; a measurement
/// sweep flips the fixed mean number of clusters found in the warm-up
/// (Wolff 1989, *Phys. Rev. Lett.* 62, 361; unverified). The cluster addition
/// probability is `p_add = 1 − exp(−2βJ)`.
///
/// Terms: PH-19-014
pub fn wolff_ising_2d(
    l: usize,
    exchange: Energy,
    temperature: Temperature,
    warmup: usize,
    sweeps: usize,
    seed: u64,
) -> Result<IsingObservables, StatisticalError> {
    if l < 2 {
        return Err(StatisticalError::InvalidSize("l must be at least 2"));
    }
    if sweeps == 0 {
        return Err(StatisticalError::InvalidSize("sweeps must be positive"));
    }
    let beta_j = reduced_coupling(exchange, temperature)?.into_scalar();
    let p_add = 1.0 - (-2.0 * beta_j).exp();
    let j = exchange.value();
    let n = l * l;

    // Spin up = +1, spin down = −1.
    let mut spins: Vec<i8> = vec![1; n];
    let rng = Rng::new(seed, 0);
    let mut stack: Vec<u32> = Vec::with_capacity(n);

    let mut sum_m = 0.0_f64;
    let mut sum_m2 = 0.0_f64;
    let mut sum_abs = 0.0_f64;
    let mut sum_abs2 = 0.0_f64;
    let mut sum_e = 0.0_f64;
    let mut sum_e2 = 0.0_f64;

    // Measuring right after "flip until l^2 spins have flipped" stops preferentially after a
    // large cluster and biases |m| upwards. The adaptive rule is therefore used only during the
    // warm-up, where it also fixes the number of clusters per measurement sweep.
    let mut warmup_clusters = 0_usize;
    let mut clusters_per_sweep = 1_usize;

    for sweep in 0..(warmup + sweeps) {
        if sweep == warmup && warmup > 0 {
            clusters_per_sweep = warmup_clusters.div_ceil(warmup).max(1);
        }
        let mut clusters = 0_usize;
        let pixel = sweep as u32;
        let mut draw = 0_u32;
        let mut flipped = 0_usize;
        while if sweep < warmup {
            flipped < n
        } else {
            clusters < clusters_per_sweep
        } {
            clusters += 1;
            let u = rng.uniform_f64(pixel, draw, 0);
            draw += 1;
            let seed_site = ((u * n as f64) as usize).min(n - 1);
            let old = spins[seed_site];
            spins[seed_site] = -old;
            stack.clear();
            stack.push(seed_site as u32);
            let mut cluster_size = 1_usize;
            while let Some(site) = stack.pop() {
                let idx = site as usize;
                let x = idx % l;
                let y = idx / l;
                let neighbours = [
                    y * l + (x + 1) % l,
                    y * l + (x + l - 1) % l,
                    ((y + 1) % l) * l + x,
                    ((y + l - 1) % l) * l + x,
                ];
                for nb in neighbours {
                    if spins[nb] == old {
                        let r = rng.uniform_f64(pixel, draw, 0);
                        draw += 1;
                        if r < p_add {
                            spins[nb] = -old;
                            stack.push(nb as u32);
                            cluster_size += 1;
                        }
                    }
                }
            }
            flipped += cluster_size;
        }
        if sweep < warmup {
            warmup_clusters += clusters;
        }

        if sweep >= warmup {
            let mut mag_sum = 0_i64;
            let mut bond_sum = 0_i64;
            for y in 0..l {
                for x in 0..l {
                    let idx = y * l + x;
                    let s = i64::from(spins[idx]);
                    mag_sum += s;
                    let right = y * l + (x + 1) % l;
                    let down = ((y + 1) % l) * l + x;
                    bond_sum += s * i64::from(spins[right]) + s * i64::from(spins[down]);
                }
            }
            let m = mag_sum as f64 / n as f64;
            let e = -j * bond_sum as f64 / n as f64;
            sum_m += m;
            sum_m2 += m * m;
            sum_abs += m.abs();
            sum_abs2 += m * m;
            sum_e += e;
            sum_e2 += e * e;
        }
    }

    let count = sweeps as f64;
    let mean_m = sum_m / count;
    let mean_abs = sum_abs / count;
    let mean_e = sum_e / count;
    let var_m = (sum_m2 / count - mean_m * mean_m).max(0.0);
    let var_abs = (sum_abs2 / count - mean_abs * mean_abs).max(0.0);
    let var_e = (sum_e2 / count - mean_e * mean_e).max(0.0);
    let denom = (count - 1.0).max(1.0).sqrt();
    Ok(IsingObservables {
        magnetization: Dimensionless::new(mean_m),
        magnetization_stderr: Dimensionless::new(var_m.sqrt() / denom),
        abs_magnetization: Dimensionless::new(mean_abs),
        abs_magnetization_stderr: Dimensionless::new(var_abs.sqrt() / denom),
        energy_per_site: Energy::new(mean_e),
        energy_stderr: Energy::new(var_e.sqrt() / denom),
        sweeps,
    })
}
