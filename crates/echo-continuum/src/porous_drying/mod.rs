//! Porous-media and drying models of §4 (`cards/s04/PH-04-054..068`).
//!
//! The models in this module are the reference (CPU, `f64`) implementations:
//!
//! - sintering (PH-04-054): Frenkel's viscous neck growth `x² = 3 γ a t / (2 η)`;
//! - consolidation (PH-04-055): Terzaghi's one-dimensional consolidation, series
//!   solution `U(T_v)` and final settlement;
//! - drying shrinkage cracking (PH-04-065): constrained-film stress, energy
//!   release rate, critical thickness and a small brittle spring network;
//! - hygroscopic deformation (PH-04-066): one-dimensional slab moisture diffusion
//!   and linear swelling strain;
//! - hydration hardening (PH-04-067): Avrami hydration, Arrhenius time constant
//!   and adiabatic temperature rise;
//! - gel swelling (PH-04-068): Flory–Rehner equilibrium, cooperative diffusion
//!   and a one-dimensional solvent diffusion solver.
//!
//! Material properties are arguments; no default material values are hidden here.
//! Numbers that have no dedicated `echo_core::units` dimension (viscosity Pa s,
//! surface energy J m⁻², diffusivity m² s⁻¹, friction coefficient Pa s m⁻²,
//! heat capacity J kg⁻¹ K⁻¹, reaction heat J kg⁻¹) are documented SI `f64` values.
//!
//! Terms: PH-04-054, PH-04-055, PH-04-065, PH-04-066, PH-04-067, PH-04-068

use echo_core::units::{Dimensionless, Length, Pressure, Temperature, Time};

/// Errors of the porous-media models.
///
/// Terms: PH-04-054, PH-04-055, PH-04-065, PH-04-066, PH-04-067, PH-04-068
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PorousDryingError {
    /// A parameter is non-finite or outside its physical domain.
    InvalidParameter(&'static str),
    /// The requested state is outside the model's validity range.
    OutOfRange(&'static str),
    /// An iterative solver did not converge.
    NoConvergence(&'static str),
}

impl core::fmt::Display for PorousDryingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidParameter(what) => write!(f, "invalid parameter: {what}"),
            Self::OutOfRange(what) => write!(f, "outside the validity range: {what}"),
            Self::NoConvergence(what) => write!(f, "no convergence: {what}"),
        }
    }
}

impl std::error::Error for PorousDryingError {}

/// Result type of this module.
pub type Result<T> = std::result::Result<T, PorousDryingError>;

fn positive(name: &'static str, value: f64) -> Result<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(PorousDryingError::InvalidParameter(name))
    }
}

fn non_negative(name: &'static str, value: f64) -> Result<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(PorousDryingError::InvalidParameter(name))
    }
}

// ---------------------------------------------------------------------------
// PH-04-054 sintering (Frenkel viscous neck growth)
// ---------------------------------------------------------------------------

/// Geometry and material of a pair of equal spheres in the initial sintering stage.
///
/// `surface_energy` is `γ` in J m⁻² (N m⁻¹), `viscosity` is `η` in Pa s.
///
/// Terms: PH-04-054
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SinteringViscous {
    /// Surface energy `γ` (J m⁻²).
    pub surface_energy: f64,
    /// Particle radius `a` (m).
    pub particle_radius: Length,
    /// Viscosity `η` (Pa s).
    pub viscosity: f64,
}

impl SinteringViscous {
    /// Creates and validates the parameters.
    ///
    /// Terms: PH-04-054
    pub fn new(surface_energy: f64, particle_radius: Length, viscosity: f64) -> Result<Self> {
        positive("surface energy", surface_energy)?;
        positive("particle radius", particle_radius.value())?;
        positive("viscosity", viscosity)?;
        Ok(Self {
            surface_energy,
            particle_radius,
            viscosity,
        })
    }

    /// Characteristic time `τ = η a / γ` (s).
    ///
    /// Terms: PH-04-054
    pub fn characteristic_time(&self) -> Time {
        Time::new(self.viscosity * self.particle_radius.value() / self.surface_energy)
    }

    /// Frenkel neck radius `x = sqrt(3 γ a t / (2 η))` (m).
    ///
    /// Valid while `x / a ≪ 1`; the function refuses results with `x > 0.3 a`.
    ///
    /// Terms: PH-04-054
    pub fn neck_radius(&self, time: Time) -> Result<Length> {
        let t = non_negative("time", time.value())?;
        let a = self.particle_radius.value();
        let x2 = 1.5 * self.surface_energy * a * t / self.viscosity;
        let x = x2.sqrt();
        if x > 0.3 * a {
            return Err(PorousDryingError::OutOfRange(
                "Frenkel law is only valid for x / a <= 0.3",
            ));
        }
        Ok(Length::new(x))
    }
}

// ---------------------------------------------------------------------------
// PH-04-055 consolidation (Terzaghi one-dimensional consolidation)
// ---------------------------------------------------------------------------

/// One-dimensional saturated consolidation layer.
///
/// `permeability` is `k` in m s⁻¹, `oedometer_modulus` is `E_oed` in Pa,
/// `water_unit_weight` is `γ_w` in N m⁻³ and `drainage_distance` is `H` in m.
///
/// Terms: PH-04-055
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerzaghiLayer {
    /// Permeability `k` (m s⁻¹).
    pub permeability: f64,
    /// One-dimensional constrained modulus `E_oed` (Pa).
    pub oedometer_modulus: Pressure,
    /// Unit weight of water `γ_w` (N m⁻³).
    pub water_unit_weight: f64,
    /// Drainage distance `H` (m).
    pub drainage_distance: Length,
}

impl TerzaghiLayer {
    /// Creates and validates the layer.
    ///
    /// Terms: PH-04-055
    pub fn new(
        permeability: f64,
        oedometer_modulus: Pressure,
        water_unit_weight: f64,
        drainage_distance: Length,
    ) -> Result<Self> {
        positive("permeability", permeability)?;
        positive("oedometer modulus", oedometer_modulus.value())?;
        positive("water unit weight", water_unit_weight)?;
        positive("drainage distance", drainage_distance.value())?;
        Ok(Self {
            permeability,
            oedometer_modulus,
            water_unit_weight,
            drainage_distance,
        })
    }

    /// Coefficient of consolidation `c_v = k E_oed / γ_w` (m² s⁻¹).
    ///
    /// Terms: PH-04-055
    pub fn coefficient_of_consolidation(&self) -> f64 {
        self.permeability * self.oedometer_modulus.value() / self.water_unit_weight
    }

    /// Dimensionless time factor `T_v = c_v t / H²`.
    ///
    /// Terms: PH-04-055
    pub fn time_factor(&self, time: Time) -> Result<Dimensionless> {
        let t = non_negative("time", time.value())?;
        let h = self.drainage_distance.value();
        Ok(Dimensionless::new(
            self.coefficient_of_consolidation() * t / (h * h),
        ))
    }
}

/// Terzaghi average degree of consolidation from the Fourier series:
///
/// `U(T_v) = 1 − Σ_{m=0}∞ 2 / M² exp(−M² T_v)`, `M = (2m + 1) π / 2`.
///
/// Terms: PH-04-055
pub fn average_consolidation(time_factor: Dimensionless) -> Result<Dimensionless> {
    let tv = non_negative("time factor", time_factor.value())?;
    if tv == 0.0 {
        return Ok(Dimensionless::new(0.0));
    }
    let mut sum = 0.0;
    for m in 0..20_000u32 {
        let mm = (2.0 * f64::from(m) + 1.0) * core::f64::consts::FRAC_PI_2;
        let term = 2.0 / (mm * mm) * (-mm * mm * tv).exp();
        sum += term;
        if term < 1e-18 {
            break;
        }
    }
    Ok(Dimensionless::new(1.0 - sum))
}

/// Excess pore pressure profile of a singly drained layer (drained at `z = 0`,
/// impermeable at `z = H`):
/// `u(z, t) = Δσ Σ 4 / ((2m+1) π) sin(M z / H) exp(−M² T_v)`,
/// with `M = (2m + 1) π / 2`. Returns `(z, u / Δσ)` samples.
///
/// Terms: PH-04-055
pub fn pore_pressure_profile(
    layer: &TerzaghiLayer,
    time: Time,
    samples: usize,
) -> Result<Vec<(Length, Dimensionless)>> {
    if samples < 2 {
        return Err(PorousDryingError::InvalidParameter("at least two samples"));
    }
    let tv = layer.time_factor(time)?.value();
    let h = layer.drainage_distance.value();
    let mut out = Vec::with_capacity(samples);
    for i in 0..samples {
        let z = h * i as f64 / (samples - 1) as f64;
        let mut value = 0.0;
        if tv == 0.0 {
            value = 1.0;
        } else {
            for m in 0..2000u32 {
                let k = 2.0 * f64::from(m) + 1.0;
                let mm = k * core::f64::consts::FRAC_PI_2;
                let term =
                    4.0 / (k * core::f64::consts::PI) * (mm * z / h).sin() * (-mm * mm * tv).exp();
                value += term;
                if term.abs() < 1e-16 {
                    break;
                }
            }
        }
        out.push((Length::new(z), Dimensionless::new(value)));
    }
    Ok(out)
}

/// Small-time approximation `U ≈ 2 sqrt(T_v / π)`.
///
/// Terms: PH-04-055
pub fn average_consolidation_small_time(time_factor: Dimensionless) -> Dimensionless {
    Dimensionless::new(2.0 * (time_factor.value().max(0.0) / core::f64::consts::PI).sqrt())
}

/// Final primary settlement
/// `S = C_c H / (1 + e_0) log10((σ'_0 + Δσ) / σ'_0)` (m).
///
/// `thickness` is the initial layer thickness `H` (m), `compression_index` is
/// `C_c`, `initial_void_ratio` is `e_0`, and the stresses are in Pa.
///
/// Terms: PH-04-055
pub fn final_settlement(
    thickness: Length,
    compression_index: f64,
    initial_void_ratio: f64,
    initial_effective_stress: Pressure,
    stress_increment: Pressure,
) -> Result<Length> {
    let h = positive("layer thickness", thickness.value())?;
    let cc = positive("compression index", compression_index)?;
    let e0 = non_negative("initial void ratio", initial_void_ratio)?;
    let s0 = positive("initial effective stress", initial_effective_stress.value())?;
    let ds = positive("stress increment", stress_increment.value())?;
    Ok(Length::new(cc * h / (1.0 + e0) * ((s0 + ds) / s0).log10()))
}

/// Settlement at dimensionless time `T_v`: `S(t) = U(T_v) S_final` (m).
///
/// Terms: PH-04-055
pub fn settlement_at_time(final_settlement: Length, time_factor: Dimensionless) -> Result<Length> {
    Ok(Length::new(
        final_settlement.value() * average_consolidation(time_factor)?.value(),
    ))
}

// ---------------------------------------------------------------------------
// PH-04-065 drying shrinkage cracking
// ---------------------------------------------------------------------------

/// Equibiaxial stress in a fully constrained thin film: `σ = E ε_s / (1 − ν)` (Pa).
///
/// Terms: PH-04-065
pub fn constrained_film_stress(
    youngs_modulus: Pressure,
    poisson_ratio: Dimensionless,
    drying_strain: Dimensionless,
) -> Result<Pressure> {
    let e = positive("Young's modulus", youngs_modulus.value())?;
    let nu = poisson_ratio.value();
    if !(nu > -1.0 && nu < 0.5) {
        return Err(PorousDryingError::InvalidParameter("Poisson's ratio"));
    }
    let eps = non_negative("drying strain", drying_strain.value())?;
    Ok(Pressure::new(e * eps / (1.0 - nu)))
}

/// Energy release rate of a channel crack in the film:
/// `G = Z σ² h / E'`, with `E' = E / (1 − ν²)` for plane strain.
///
/// `geometry_factor` is `Z` (dimensionless), `thickness` is `h` (m).
/// Returns J m⁻².
///
/// Terms: PH-04-065
pub fn film_energy_release(
    stress: Pressure,
    youngs_modulus: Pressure,
    poisson_ratio: Dimensionless,
    thickness: Length,
    geometry_factor: f64,
) -> Result<f64> {
    let e = positive("Young's modulus", youngs_modulus.value())?;
    let nu = poisson_ratio.value();
    if !(nu > -1.0 && nu < 0.5) {
        return Err(PorousDryingError::InvalidParameter("Poisson's ratio"));
    }
    let h = positive("film thickness", thickness.value())?;
    let z = positive("geometry factor", geometry_factor)?;
    let sigma = non_negative("stress", stress.value())?;
    let e_prime = e / (1.0 - nu * nu);
    Ok(z * sigma * sigma * h / e_prime)
}

/// Critical film thickness `h_c = Γ_c E' / (Z σ²)` (m): the minimum thickness
/// for which `G ≥ Γ_c` at the given equibiaxial stress.
///
/// `fracture_energy` is `Γ_c` in J m⁻².
///
/// Terms: PH-04-065
pub fn critical_thickness(
    fracture_energy: f64,
    stress: Pressure,
    youngs_modulus: Pressure,
    poisson_ratio: Dimensionless,
    geometry_factor: f64,
) -> Result<Length> {
    let gamma = positive("fracture energy", fracture_energy)?;
    let e = positive("Young's modulus", youngs_modulus.value())?;
    let nu = poisson_ratio.value();
    if !(nu > -1.0 && nu < 0.5) {
        return Err(PorousDryingError::InvalidParameter("Poisson's ratio"));
    }
    let sigma = positive("stress", stress.value())?;
    let z = positive("geometry factor", geometry_factor)?;
    let e_prime = e / (1.0 - nu * nu);
    Ok(Length::new(gamma * e_prime / (z * sigma * sigma)))
}

/// Critical equibiaxial drying strain for cracking of a film of thickness `h`:
/// `ε_c = sqrt(Γ_c / (Z E' (1 + ν)² h))`, obtained by substituting the fully
/// constrained stress `σ = E' (1 + ν) ε` into `G = Z σ² h / E' = Γ_c`.
///
/// Terms: PH-04-065
pub fn critical_drying_strain(
    fracture_energy: f64,
    youngs_modulus: Pressure,
    poisson_ratio: Dimensionless,
    thickness: Length,
    geometry_factor: f64,
) -> Result<Dimensionless> {
    let gamma = positive("fracture energy", fracture_energy)?;
    let e = positive("Young's modulus", youngs_modulus.value())?;
    let nu = poisson_ratio.value();
    if !(nu > -1.0 && nu < 0.5) {
        return Err(PorousDryingError::InvalidParameter("Poisson's ratio"));
    }
    let h = positive("film thickness", thickness.value())?;
    let z = positive("geometry factor", geometry_factor)?;
    let e_prime = e / (1.0 - nu * nu);
    let stress_to_strain = 1.0 + nu;
    Ok(Dimensionless::new(
        (gamma / (z * e_prime * stress_to_strain * stress_to_strain * h)).sqrt(),
    ))
}

/// Result of the brittle spring-network drying model.
///
/// Terms: PH-04-065
#[derive(Debug, Clone, PartialEq)]
pub struct SpringCrackResult {
    /// Number of nodes along x and y (the grid is `(nx + 1) × (ny + 1)`).
    pub nx: usize,
    /// Number of cells along y.
    pub ny: usize,
    /// Broken horizontal bonds, indexed `j * nx + i` (`i < nx`, `j <= ny`).
    pub broken_h: Vec<bool>,
    /// Broken vertical bonds, indexed `j * (nx + 1) + i` (`j < ny`, `i <= nx`).
    pub broken_v: Vec<bool>,
    /// Node displacement `(dx, dy)` in metres.
    pub displacement: Vec<[f64; 2]>,
    /// Stored elastic energy per unit thickness after the last step (J m⁻¹).
    pub elastic_energy_per_thickness: f64,
    /// Number of broken bonds.
    pub broken_count: usize,
    /// Total length of broken bonds (m).
    pub crack_length: Length,
}

/// Small 2D brittle spring network for drying cracks.
///
/// Nodes are connected by horizontal and vertical springs of rest length
/// `l (1 − ε_s)` (eigen-shrinkage), stiffness `k = E h` per unit width, and
/// anchored to a rigid substrate with a foundation stiffness
/// `k_sub = foundation_ratio · k`. The outer boundary nodes are fixed to the
/// substrate, so the undeformed-network solution is the uniform constrained
/// state with bond strain `ε_s`. A fraction `flaw_fraction` of bonds are weak
/// flaws with failure strain `flaw_strength · critical_strain`; the remaining
/// bonds fail at `critical_strain`. Equilibrium is solved with Jacobi-
/// preconditioned conjugate gradients after every failed bond is removed.
///
/// The foundation ratio and flaw parameters are model parameters of this
/// phenomenological network, not material constants; the lab sets them
/// explicitly. The network is used to show crack-network geometry, while the
/// closed-form film formulas are checked independently.
///
/// Terms: PH-04-065
#[allow(clippy::too_many_arguments)]
pub fn spring_network_cracks(
    nx: usize,
    ny: usize,
    width: Length,
    height: Length,
    youngs_modulus: Pressure,
    thickness: Length,
    drying_strain: Dimensionless,
    critical_strain: Dimensionless,
    foundation_ratio: f64,
    flaw_fraction: f64,
    flaw_strength: f64,
    seed: u64,
) -> Result<SpringCrackResult> {
    if nx == 0 || ny == 0 || nx > 40 || ny > 40 {
        return Err(PorousDryingError::InvalidParameter(
            "grid size must be in 1..=40",
        ));
    }
    let w = positive("width", width.value())?;
    let hgt = positive("height", height.value())?;
    let e = positive("Young's modulus", youngs_modulus.value())?;
    let thick = positive("thickness", thickness.value())?;
    let eps = positive("drying strain", drying_strain.value())?;
    let eps_c = positive("critical strain", critical_strain.value())?;
    let fr = non_negative("foundation ratio", foundation_ratio)?;
    if !(flaw_fraction.is_finite() && (0.0..=1.0).contains(&flaw_fraction)) {
        return Err(PorousDryingError::InvalidParameter(
            "flaw fraction in [0, 1]",
        ));
    }
    if !(flaw_strength.is_finite() && flaw_strength > 0.0 && flaw_strength <= 1.0) {
        return Err(PorousDryingError::InvalidParameter(
            "flaw strength in (0, 1]",
        ));
    }
    let lx = w / nx as f64;
    let ly = hgt / ny as f64;
    let nodes_x = nx + 1;
    let nodes_y = ny + 1;
    let n = nodes_x * nodes_y;
    let k = e * thick;
    let k_sub = fr * k;
    let rng = echo_core::rng::Rng::new(seed, 17);

    let mut alive_h = vec![true; nx * nodes_y];
    let mut alive_v = vec![true; nodes_x * ny];
    let thresholds_h: Vec<f64> = (0..nx * nodes_y)
        .map(|i| {
            let u = rng.uniform_f64(i as u32, 0, 0);
            eps_c
                * if u < flaw_fraction {
                    flaw_strength
                } else {
                    1.0
                }
        })
        .collect();
    let thresholds_v: Vec<f64> = (0..nodes_x * ny)
        .map(|i| {
            let u = rng.uniform_f64(i as u32, 1, 0);
            eps_c
                * if u < flaw_fraction {
                    flaw_strength
                } else {
                    1.0
                }
        })
        .collect();

    let mut u = vec![[0.0_f64; 2]; n];
    let mut broken_h = vec![false; nx * nodes_y];
    let mut broken_v = vec![false; nodes_x * ny];

    // All outer boundary nodes are fixed to the substrate.
    let fixed = |node: usize| -> [bool; 2] {
        let ix = node % nodes_x;
        let iy = node / nodes_x;
        let boundary = ix == 0 || ix == nx || iy == 0 || iy == ny;
        [boundary, boundary]
    };

    let solve =
        |u: &mut [[f64; 2]], alive_h: &[bool], alive_v: &[bool], rhs: &[[f64; 2]]| -> Result<()> {
            // CG on the 2-DOF-per-node SPD system with Jacobi preconditioning.
            let ndof = 2 * n;
            let mut b = vec![0.0_f64; ndof];
            for node in 0..n {
                let f = fixed(node);
                for d in 0..2 {
                    if !f[d] {
                        b[2 * node + d] = rhs[node][d];
                    }
                }
            }
            let apply = |x: &[f64], y: &mut [f64]| {
                for node in 0..n {
                    let f = fixed(node);
                    let ix = node % nodes_x;
                    let iy = node / nodes_x;
                    let mut vx = k_sub * x[2 * node];
                    let mut vy = k_sub * x[2 * node + 1];
                    if ix > 0 && alive_h[iy * nx + (ix - 1)] {
                        vx += k * (x[2 * node] - x[2 * (node - 1)]);
                    }
                    if ix < nx && alive_h[iy * nx + ix] {
                        vx += k * (x[2 * node] - x[2 * (node + 1)]);
                    }
                    if iy > 0 && alive_v[(iy - 1) * nodes_x + ix] {
                        vy += k * (x[2 * node + 1] - x[2 * (node - nodes_x) + 1]);
                    }
                    if iy < ny && alive_v[iy * nodes_x + ix] {
                        vy += k * (x[2 * node + 1] - x[2 * (node + nodes_x) + 1]);
                    }
                    y[2 * node] = if f[0] { x[2 * node] } else { vx };
                    y[2 * node + 1] = if f[1] { x[2 * node + 1] } else { vy };
                }
            };
            let diag: Vec<f64> = (0..ndof)
                .map(|g| {
                    let node = g / 2;
                    let f = fixed(node)[g % 2];
                    if f { 1.0 } else { k_sub + 2.0 * k }
                })
                .collect();
            let mut x = u.iter().flatten().copied().collect::<Vec<f64>>();
            for node in 0..n {
                let f = fixed(node);
                for d in 0..2 {
                    if f[d] {
                        x[2 * node + d] = 0.0;
                    }
                }
            }
            let mut r = vec![0.0_f64; ndof];
            apply(&x, &mut r);
            for i in 0..ndof {
                r[i] = b[i] - r[i];
            }
            let mut z = r
                .iter()
                .enumerate()
                .map(|(i, &ri)| ri / diag[i])
                .collect::<Vec<f64>>();
            let mut p = z.clone();
            let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
            let bnorm = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
            let mut ap = vec![0.0_f64; ndof];
            for _ in 0..400 {
                apply(&p, &mut ap);
                let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
                if pap <= 0.0 {
                    break;
                }
                let alpha = rz / pap;
                for i in 0..ndof {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                }
                let rnorm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
                if rnorm <= 1e-10 * bnorm {
                    break;
                }
                for i in 0..ndof {
                    z[i] = r[i] / diag[i];
                }
                let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
                let beta = if rz != 0.0 { rz_new / rz } else { 0.0 };
                for i in 0..ndof {
                    p[i] = z[i] + beta * p[i];
                }
                rz = rz_new;
            }
            for node in 0..n {
                let f = fixed(node);
                u[node] = [
                    if f[0] { 0.0 } else { x[2 * node] },
                    if f[1] { 0.0 } else { x[2 * node + 1] },
                ];
            }
            Ok(())
        };

    // Incremental drying: increase eigen-shrinkage in steps and break bonds that
    // exceed their strain threshold until no new break appears.
    let steps = 8;
    let total_eps = eps;
    let mut broken_count = 0usize;
    for step in 1..=steps {
        let eps_step = total_eps * step as f64 / steps as f64;
        let mut iterations = 0usize;
        loop {
            iterations += 1;
            // Right-hand side from eigen-shrinkage: for each alive spring with rest
            // length l(1-eps_step), the force is k ((d·n) - l*(-eps_step)) = k d·n + k l eps_step.
            // The constant offset is negative on the node if the bond pulls it: f_node = -k l eps_step * n.
            let mut rhs = vec![[0.0_f64; 2]; n];
            for j in 0..=ny {
                for i in 0..nx {
                    if alive_h[j * nx + i] {
                        let node = j * nodes_x + i;
                        rhs[node][0] -= k * lx * eps_step;
                        rhs[node + 1][0] += k * lx * eps_step;
                    }
                }
            }
            for j in 0..ny {
                for i in 0..=nx {
                    if alive_v[j * nodes_x + i] {
                        let node = j * nodes_x + i;
                        rhs[node][1] -= k * ly * eps_step;
                        rhs[node + nodes_x][1] += k * ly * eps_step;
                    }
                }
            }
            solve(&mut u, &alive_h, &alive_v, &rhs)?;
            let mut failed = false;
            for j in 0..=ny {
                for i in 0..nx {
                    let b = j * nx + i;
                    if alive_h[b] {
                        let a = j * nodes_x + i;
                        let c = a + 1;
                        let current = lx + u[c][0] - u[a][0];
                        let rest = lx * (1.0 - eps_step);
                        let strain = (current - rest) / rest;
                        if strain > thresholds_h[b] {
                            alive_h[b] = false;
                            broken_h[b] = true;
                            broken_count += 1;
                            failed = true;
                        }
                    }
                }
            }
            for j in 0..ny {
                for i in 0..=nx {
                    let b = j * nodes_x + i;
                    if alive_v[b] {
                        let a = j * nodes_x + i;
                        let c = a + nodes_x;
                        let current = ly + u[c][1] - u[a][1];
                        let rest = ly * (1.0 - eps_step);
                        let strain = (current - rest) / rest;
                        if strain > thresholds_v[b] {
                            alive_v[b] = false;
                            broken_v[b] = true;
                            broken_count += 1;
                            failed = true;
                        }
                    }
                }
            }
            if !failed || iterations > 64 {
                break;
            }
        }
    }

    // Stored elastic energy per unit thickness (J m^-1): 0.5 k Δ² + 0.5 k_sub |u|².
    let mut energy = 0.0;
    for j in 0..=ny {
        for i in 0..nx {
            if alive_h[j * nx + i] {
                let a = j * nodes_x + i;
                let c = a + 1;
                let current = lx + u[c][0] - u[a][0];
                let rest = lx * (1.0 - eps);
                energy += 0.5 * k * (current - rest) * (current - rest);
            }
        }
    }
    for j in 0..ny {
        for i in 0..=nx {
            if alive_v[j * nodes_x + i] {
                let a = j * nodes_x + i;
                let c = a + nodes_x;
                let current = ly + u[c][1] - u[a][1];
                let rest = ly * (1.0 - eps);
                energy += 0.5 * k * (current - rest) * (current - rest);
            }
        }
    }
    for d in &u {
        energy += 0.5 * k_sub * (d[0] * d[0] + d[1] * d[1]);
    }
    let mut crack_length = 0.0;
    for j in 0..=ny {
        for i in 0..nx {
            if broken_h[j * nx + i] {
                crack_length += lx;
            }
        }
    }
    for j in 0..ny {
        for i in 0..=nx {
            if broken_v[j * nodes_x + i] {
                crack_length += ly;
            }
        }
    }
    Ok(SpringCrackResult {
        nx,
        ny,
        broken_h,
        broken_v,
        displacement: u,
        elastic_energy_per_thickness: energy,
        broken_count,
        crack_length: Length::new(crack_length),
    })
}

// ---------------------------------------------------------------------------
// PH-04-066 hygroscopic deformation
// ---------------------------------------------------------------------------

/// One-dimensional moisture diffusion in a plate of half-thickness `L` with
/// constant surface moisture and uniform initial moisture.
///
/// `diffusivity` is `D` in m² s⁻¹.
///
/// Terms: PH-04-066
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoistureSlab {
    /// Half-thickness `L` (m).
    pub half_thickness: Length,
    /// Diffusion coefficient `D` (m² s⁻¹).
    pub diffusivity: f64,
}

impl MoistureSlab {
    /// Creates and validates the slab.
    ///
    /// Terms: PH-04-066
    pub fn new(half_thickness: Length, diffusivity: f64) -> Result<Self> {
        positive("half thickness", half_thickness.value())?;
        positive("diffusivity", diffusivity)?;
        Ok(Self {
            half_thickness,
            diffusivity,
        })
    }

    /// Characteristic diffusion time `L² / D` (s).
    ///
    /// Terms: PH-04-066
    pub fn diffusion_time(&self) -> Time {
        Time::new(self.half_thickness.value().powi(2) / self.diffusivity)
    }

    /// Average moisture ratio `M_t / M_∞ = 1 − Σ 8 / ((2n+1)² π²)
    /// exp(−D (2n+1)² π² t / (4 L²))`.
    ///
    /// Terms: PH-04-066
    pub fn average_moisture_ratio(&self, time: Time) -> Result<Dimensionless> {
        let t = non_negative("time", time.value())?;
        if t == 0.0 {
            return Ok(Dimensionless::new(0.0));
        }
        let l = self.half_thickness.value();
        let dt = self.diffusivity * t / (4.0 * l * l);
        let mut sum = 0.0;
        for n in 0..20_000u32 {
            let k = 2.0 * f64::from(n) + 1.0;
            let term = 8.0 / (k * k * core::f64::consts::PI * core::f64::consts::PI)
                * (-k * k * core::f64::consts::PI * core::f64::consts::PI * dt).exp();
            sum += term;
            if term < 1e-18 {
                break;
            }
        }
        Ok(Dimensionless::new((1.0 - sum).clamp(0.0, 1.0)))
    }

    /// Moisture concentration at `x ∈ [−L, L]` at time `t`, normalised by
    /// `c_surface − c_initial` (0 at initial, 1 at the surface in equilibrium).
    ///
    /// Terms: PH-04-066
    pub fn moisture_profile(&self, time: Time, samples: usize) -> Result<Vec<(f64, f64)>> {
        if samples < 2 {
            return Err(PorousDryingError::InvalidParameter("at least two samples"));
        }
        let t = non_negative("time", time.value())?;
        let l = self.half_thickness.value();
        let mut out = Vec::with_capacity(samples);
        for i in 0..samples {
            let x = -l + 2.0 * l * i as f64 / (samples - 1) as f64;
            let xi = x / l;
            let mut theta = 0.0;
            if t > 0.0 {
                for n in 0..2000u32 {
                    let k = 2.0 * f64::from(n) + 1.0;
                    let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                    let term = sign * 4.0 / (k * core::f64::consts::PI)
                        * (k * core::f64::consts::PI * xi / 2.0).cos()
                        * (-k
                            * k
                            * core::f64::consts::PI
                            * core::f64::consts::PI
                            * self.diffusivity
                            * t
                            / (4.0 * l * l))
                            .exp();
                    theta += term;
                    if term.abs() < 1e-16 {
                        break;
                    }
                }
            }
            // theta = (c - c_s)/(c_i - c_s); the normalised moisture ratio is 1 - theta.
            out.push((x, 1.0 - theta));
        }
        Ok(out)
    }
}

/// Linear hygroscopic swelling strain `ε = β (c − c_0)`.
///
/// `beta` is the dimensionless hygroscopic expansion coefficient.
///
/// Terms: PH-04-066
pub fn hygroscopic_strain(beta: f64, moisture_change: Dimensionless) -> Result<Dimensionless> {
    if !beta.is_finite() {
        return Err(PorousDryingError::InvalidParameter("expansion coefficient"));
    }
    if !moisture_change.value().is_finite() {
        return Err(PorousDryingError::InvalidParameter("moisture change"));
    }
    Ok(Dimensionless::new(beta * moisture_change.value()))
}

// ---------------------------------------------------------------------------
// PH-04-067 hydration hardening
// ---------------------------------------------------------------------------

/// Hydration parameters for an Avrami-type hydration kinetics.
///
/// `activation_energy` is `E_a` in J mol⁻¹, `reference_temperature` is `T_0`
/// in K, `time_constant_reference` is `τ_0` in s, `avrami_exponent` is `n`.
///
/// Terms: PH-04-067
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydrationKinetics {
    /// Time constant at `T_0` (`τ_0`, s).
    pub time_constant_reference: Time,
    /// Avrami exponent `n` (dimensionless, > 0).
    pub avrami_exponent: f64,
    /// Activation energy `E_a` (J mol⁻¹, >= 0).
    pub activation_energy: f64,
    /// Reference temperature `T_0` (K, > 0).
    pub reference_temperature: Temperature,
}

impl HydrationKinetics {
    /// Creates and validates the kinetics.
    ///
    /// Terms: PH-04-067
    pub fn new(
        time_constant_reference: Time,
        avrami_exponent: f64,
        activation_energy: f64,
        reference_temperature: Temperature,
    ) -> Result<Self> {
        positive("time constant", time_constant_reference.value())?;
        positive("Avrami exponent", avrami_exponent)?;
        non_negative("activation energy", activation_energy)?;
        positive("reference temperature", reference_temperature.value())?;
        Ok(Self {
            time_constant_reference,
            avrami_exponent,
            activation_energy,
            reference_temperature,
        })
    }

    /// Arrhenius time constant
    /// `τ(T) = τ_0 exp[(E_a / R) (1/T − 1/T_0)]` (s).
    ///
    /// `molar_gas_constant` is `R = N_A k_B` in J mol⁻¹ K⁻¹.
    ///
    /// Terms: PH-04-067
    pub fn time_constant(&self, temperature: Temperature, molar_gas_constant: f64) -> Result<Time> {
        let t = positive("temperature", temperature.value())?;
        let r = positive("gas constant", molar_gas_constant)?;
        let t0 = self.reference_temperature.value();
        let exponent = self.activation_energy / r * (1.0 / t - 1.0 / t0);
        let tau = self.time_constant_reference.value() * exponent.exp();
        if !tau.is_finite() || tau <= 0.0 {
            return Err(PorousDryingError::OutOfRange("time constant overflow"));
        }
        Ok(Time::new(tau))
    }

    /// Degree of hydration `α(t) = 1 − exp(−(t / τ)^n)`.
    ///
    /// Terms: PH-04-067
    pub fn degree_of_hydration(&self, time: Time, tau: Time) -> Result<Dimensionless> {
        let t = non_negative("time", time.value())?;
        let tau_v = positive("time constant", tau.value())?;
        Ok(Dimensionless::new(
            1.0 - (-(t / tau_v).powf(self.avrami_exponent)).exp(),
        ))
    }
}

/// Adiabatic temperature rise `ΔT = α H_∞ w_c / c_p` (K).
///
/// `heat_of_hydration` is `H_∞` in J kg⁻¹, `cement_mass_fraction` is `w_c`
/// (kg cement per kg mixture), `specific_heat` is `c_p` in J kg⁻¹ K⁻¹.
///
/// Terms: PH-04-067
pub fn adiabatic_temperature_rise(
    hydration: Dimensionless,
    heat_of_hydration: f64,
    cement_mass_fraction: f64,
    specific_heat: f64,
) -> Result<Temperature> {
    let alpha = non_negative("degree of hydration", hydration.value())?;
    let h = non_negative("heat of hydration", heat_of_hydration)?;
    let wc = non_negative("cement mass fraction", cement_mass_fraction)?;
    let cp = positive("specific heat", specific_heat)?;
    Ok(Temperature::new(alpha * h * wc / cp))
}

// ---------------------------------------------------------------------------
// PH-04-068 gel swelling
// ---------------------------------------------------------------------------

/// Flory–Rehner equilibrium and cooperative-diffusion parameters of a gel.
///
/// `solvent_molar_volume` is `V_1` in m³ mol⁻¹, `crosslink_density` is `ν_e`
/// in mol m⁻³, `friction_coefficient` is `f` in Pa s m⁻².
///
/// Terms: PH-04-068
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GelParameters {
    /// Flory interaction parameter `χ` (dimensionless).
    pub chi: f64,
    /// Solvent molar volume `V_1` (m³ mol⁻¹).
    pub solvent_molar_volume: f64,
    /// Crosslink density `ν_e` (mol m⁻³).
    pub crosslink_density: f64,
    /// Gel bulk modulus `K` (Pa).
    pub bulk_modulus: Pressure,
    /// Friction coefficient `f` (Pa s m⁻²).
    pub friction_coefficient: f64,
}

impl GelParameters {
    /// Creates and validates the parameters.
    ///
    /// Terms: PH-04-068
    pub fn new(
        chi: f64,
        solvent_molar_volume: f64,
        crosslink_density: f64,
        bulk_modulus: Pressure,
        friction_coefficient: f64,
    ) -> Result<Self> {
        if !chi.is_finite() {
            return Err(PorousDryingError::InvalidParameter("chi"));
        }
        positive("solvent molar volume", solvent_molar_volume)?;
        positive("crosslink density", crosslink_density)?;
        positive("bulk modulus", bulk_modulus.value())?;
        positive("friction coefficient", friction_coefficient)?;
        Ok(Self {
            chi,
            solvent_molar_volume,
            crosslink_density,
            bulk_modulus,
            friction_coefficient,
        })
    }

    /// Cooperative diffusion coefficient `D_c = K / f` (m² s⁻¹).
    ///
    /// Terms: PH-04-068
    pub fn cooperative_diffusivity(&self) -> f64 {
        self.bulk_modulus.value() / self.friction_coefficient
    }

    /// Swelling time `t ~ L² / D_c` (s).
    ///
    /// Terms: PH-04-068
    pub fn swelling_time(&self, length: Length) -> Result<Time> {
        let l = positive("length", length.value())?;
        Ok(Time::new(l * l / self.cooperative_diffusivity()))
    }
}

/// Flory–Rehner residual
/// `F(φ) = ln(1 − φ) + φ + χ φ² + V_1 ν_e (φ^(1/3) − φ/2)`.
///
/// The equilibrium polymer volume fraction `φ` is a root `F(φ) = 0` in `(0, 1)`.
///
/// Terms: PH-04-068
pub fn flory_rehner_residual(phi: Dimensionless, p: &GelParameters) -> Result<f64> {
    let x = phi.value();
    if !(x > 0.0 && x < 1.0) {
        return Err(PorousDryingError::InvalidParameter("phi in (0, 1)"));
    }
    let elastic = p.solvent_molar_volume * p.crosslink_density;
    Ok((1.0 - x).ln() + x + p.chi * x * x + elastic * (x.cbrt() - 0.5 * x))
}

/// Equilibrium polymer volume fraction from the Flory–Rehner equation by
/// bisection on `F(φ) = 0` in `(0, 1)`.
///
/// Terms: PH-04-068
pub fn flory_rehner_equilibrium(p: &GelParameters) -> Result<Dimensionless> {
    let f = |phi: f64| -> f64 {
        (1.0 - phi).ln()
            + phi
            + p.chi * phi * phi
            + p.solvent_molar_volume * p.crosslink_density * (phi.cbrt() - 0.5 * phi)
    };
    // At phi -> 0+, F > 0 (elastic term), at phi -> 1-, F -> -inf.
    let mut lo = 1e-12_f64;
    let mut hi = 1.0 - 1e-12;
    let mut flo = f(lo);
    let fhi = f(hi);
    if !(flo.is_finite() && fhi.is_finite()) || flo.signum() == fhi.signum() {
        return Err(PorousDryingError::OutOfRange(
            "Flory-Rehner root is not bracketed in (0, 1)",
        ));
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if fm == 0.0 || hi - lo <= 1e-14 {
            return Ok(Dimensionless::new(mid));
        }
        if fm.signum() == flo.signum() {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    let _ = flo;
    Err(PorousDryingError::NoConvergence("Flory-Rehner bisection"))
}

/// Equilibrium volumetric swelling ratio `V / V_dry = 1 / φ`.
///
/// Terms: PH-04-068
pub fn swelling_volume_ratio(phi: Dimensionless) -> Result<Dimensionless> {
    let x = phi.value();
    if !(x > 0.0 && x < 1.0) {
        return Err(PorousDryingError::InvalidParameter("phi in (0, 1)"));
    }
    Ok(Dimensionless::new(1.0 / x))
}

/// Result of a one-dimensional solvent diffusion run.
///
/// Terms: PH-04-068
#[derive(Debug, Clone, PartialEq)]
pub struct SwellingProfile {
    /// Sample positions across the slab (m).
    pub positions: Vec<f64>,
    /// Polymer volume fraction `φ` at the sample positions.
    pub phi: Vec<f64>,
    /// Mean polymer volume fraction.
    pub mean_phi: f64,
    /// Mean volumetric swelling ratio `1 / mean_phi`.
    pub mean_volume_ratio: f64,
    /// Shift in solvent content from the initial state, integrated over the slab
    /// per unit area (m).
    pub solvent_uptake: f64,
}

/// One-dimensional explicit diffusion of polymer volume fraction in a slab
/// `0 <= x <= thickness` with fixed surface `φ = equilibrium_phi` and initial
/// `φ = initial_phi`:
///
/// `∂φ/∂t = D_c ∂²φ/∂x²`, with `D_c = K / f` (the solvent content `1 − φ`
/// diffuses with the same coefficient).
///
/// Uses a backward-Euler tridiagonal solve (unconditionally stable), so any
/// positive `dt` is accepted. Returns the profile at `t_end`.
///
/// Terms: PH-04-068
pub fn swell_slab(
    p: &GelParameters,
    thickness: Length,
    initial_phi: Dimensionless,
    equilibrium_phi: Dimensionless,
    time_end: Time,
    nodes: usize,
    steps: usize,
) -> Result<SwellingProfile> {
    let width = positive("thickness", thickness.value())?;
    let phi0 = initial_phi.value();
    let phie = equilibrium_phi.value();
    if !(phi0 > 0.0 && phi0 < 1.0 && phie > 0.0 && phie < 1.0) {
        return Err(PorousDryingError::InvalidParameter("phi in (0, 1)"));
    }
    if nodes < 3 {
        return Err(PorousDryingError::InvalidParameter("nodes >= 3"));
    }
    let dt = positive("time", time_end.value())? / steps.max(1) as f64;
    let dc = p.cooperative_diffusivity();
    let dx = width / (nodes - 1) as f64;
    let alpha = dc * dt / (dx * dx);
    let mut phi = vec![phi0; nodes];
    phi[0] = phie;
    phi[nodes - 1] = phie;
    // Backward Euler: (1 + 2α) u_i - α u_{i-1} - α u_{i+1} = phi_i^n
    let a = -alpha;
    let b = 1.0 + 2.0 * alpha;
    let c = -alpha;
    let mut next = phi.clone();
    let last = nodes - 2;
    for _ in 0..steps.max(1) {
        next[0] = phie;
        next[nodes - 1] = phie;
        // Thomas algorithm for the interior nodes 1..=nodes-2.
        let mut cp = vec![0.0_f64; nodes];
        let mut dp = vec![0.0_f64; nodes];
        for i in 1..=last {
            let mut rhs = phi[i];
            if i == 1 {
                rhs -= a * phie;
            }
            if i == last {
                rhs -= c * phie;
            }
            let denom = if i == 1 { b } else { b - a * cp[i - 1] };
            cp[i] = if i == last { 0.0 } else { c / denom };
            dp[i] = (rhs - if i == 1 { 0.0 } else { a * dp[i - 1] }) / denom;
        }
        next[last] = dp[last];
        for i in (1..last).rev() {
            next[i] = dp[i] - cp[i] * next[i + 1];
        }
        phi = next.clone();
    }
    let mean_phi = phi.iter().sum::<f64>() / nodes as f64;
    // Trapezoidal integral of solvent content (1 - phi) over x.
    let mut solvent_uptake = 0.5 * ((1.0 - phi[0]) + (1.0 - phi[nodes - 1]));
    for value in &phi[1..nodes - 1] {
        solvent_uptake += 1.0 - value;
    }
    let solvent_uptake = solvent_uptake * dx;
    Ok(SwellingProfile {
        positions: (0..nodes).map(|i| i as f64 * dx).collect(),
        phi,
        mean_phi,
        mean_volume_ratio: 1.0 / mean_phi,
        solvent_uptake,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sintering_rejects_early_stage_violation() {
        let s = SinteringViscous::new(0.3, Length::new(2e-5), 1e4).unwrap();
        assert!(s.neck_radius(Time::new(0.02)).is_ok());
        assert!(s.neck_radius(Time::new(100.0)).is_err());
    }

    #[test]
    fn consolidation_series_limits() {
        let u = average_consolidation(Dimensionless::new(0.197)).unwrap();
        assert!((u.value() - 0.5).abs() < 0.01);
    }
}
