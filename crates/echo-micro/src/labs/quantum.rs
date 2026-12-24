//! Phenomenon labs of T-0332: quantum mechanics.
//!
//! Terms: PH-02-012, PH-02-013, PH-02-014, PH-02-015, PH-02-016, PH-02-017, PH-02-018,
//! PH-02-019, PH-02-020, PH-02-021, PH-02-035, PH-02-036

use echo_core::rng::Rng;
use echo_core::units::{AngularMomentum, ElectricCharge, Energy, Length, Mass, Temperature, Time};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::quantum as qm;
use crate::quantum::{Complex, ELECTRON_G_FACTOR};

impl From<qm::QuantumError> for LabError {
    fn from(error: qm::QuantumError) -> Self {
        LabError(error.to_string())
    }
}

/// All quantum labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "micro.quantum_box",
            title: "箱の中の電子の量子化と波動関数",
            terms: &["PH-02-012", "PH-02-013"],
            params: &["micro.quantum.box.width"],
            run: quantum_box,
        },
        Lab {
            id: "micro.quantum_tunnel",
            title: "矩形障壁の量子トンネル",
            terms: &["PH-02-016"],
            params: &[
                "micro.quantum.tunnel.energy",
                "micro.quantum.tunnel.barrier",
                "micro.quantum.tunnel.width",
            ],
            run: quantum_tunnel,
        },
        Lab {
            id: "micro.quantum_uncertainty",
            title: "波束の幅と運動量の広がり",
            terms: &["PH-02-017"],
            params: &["micro.quantum.uncertainty.sigma"],
            run: quantum_uncertainty,
        },
        Lab {
            id: "micro.quantum_qubit_spin",
            title: "二準位の重ね合わせの測定と電子スピンの歳差",
            terms: &["PH-02-014", "PH-02-019"],
            params: &["micro.quantum.qubit.phase", "micro.quantum.spin.field"],
            run: quantum_qubit_spin,
        },
        Lab {
            id: "micro.quantum_entanglement",
            title: "一重項の相関と CHSH 不等式",
            terms: &["PH-02-015"],
            params: &["micro.quantum.entanglement.angle"],
            run: quantum_entanglement,
        },
        Lab {
            id: "micro.quantum_decoherence",
            title: "位相減衰による干渉の消失",
            terms: &["PH-02-018"],
            params: &["micro.quantum.decoherence.gamma"],
            run: quantum_decoherence,
        },
        Lab {
            id: "micro.quantum_statistics",
            title: "フェルミ・ボース統計とパウリの排他原理",
            terms: &["PH-02-020", "PH-02-021", "PH-02-035"],
            params: &[
                "micro.quantum.statistics.fermi_temperature",
                "micro.quantum.statistics.boson_temperature",
                "micro.quantum.statistics.electron_density",
            ],
            run: quantum_statistics,
        },
        Lab {
            id: "micro.quantum_exchange",
            title: "二スピンの交換相互作用と超交換",
            terms: &["PH-02-036"],
            params: &[
                "micro.quantum.exchange.j",
                "micro.quantum.exchange.temperature",
            ],
            run: quantum_exchange,
        },
    ]
}

// ---------------------------------------------------------------------------
// Box: quantisation and wave function
// ---------------------------------------------------------------------------

fn quantum_box(p: &ParamSet) -> Result<LabOutput, LabError> {
    let width: Length = p.get("micro.quantum.box.width")?;
    let hbar: AngularMomentum = p.get("const.hbar")?;
    let me: Mass = p.get("const.m_e")?;
    let e_charge = p.si_value("const.e")?;
    let nx = 400usize;
    let ev = |joules: f64| joules / e_charge;

    let e1_num = qm::box_eigenvalue_numeric(1, nx, me, width, hbar)?.value();
    let e2_num = qm::box_eigenvalue_numeric(2, nx, me, width, hbar)?.value();
    // Independent closed form of the infinite-well levels.
    let l = width.value();
    let m = me.value();
    let h = hbar.value();
    let e1_expected = std::f64::consts::PI.powi(2) * h * h / (2.0 * m * l * l);

    // Initial superposition of n = 1 and n = 2 on the interior grid.
    let dx = Length::new(l / (nx as f64 + 1.0));
    let mut phi1 = Vec::with_capacity(nx);
    let mut phi2 = Vec::with_capacity(nx);
    for i in 0..nx {
        let x = Length::new((i as f64 + 1.0) * dx.value());
        phi1.push(Complex::new(qm::box_wavefunction(1, x, width), 0.0));
        phi2.push(Complex::new(qm::box_wavefunction(2, x, width), 0.0));
    }
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let mut initial = Vec::with_capacity(nx);
    for i in 0..nx {
        initial.push((phi1[i] + phi2[i]).scale(s));
    }
    let norm_scale = qm::norm_squared(&initial, dx).sqrt();
    let inv_norm = 1.0 / norm_scale;
    for value in &mut initial {
        *value = value.scale(inv_norm);
    }
    let e2_expected = 4.0 * e1_expected;

    // Balmer emission spectrum of hydrogen (visible observation of quantization).
    let c_light = p.si_value("const.c")?;
    let h_planck = p.si_value("const.h")?;
    let alpha = p.si_value("const.alpha")?;
    let mp = Mass::new(p.si_value("const.m_p")?);
    let mu = qm::reduced_mass(me, mp);
    let wl_ha = qm::hydrogen_transition_wavelength(3, 2, 1, mu, alpha, c_light, h_planck)?.value();
    let wl_hb = qm::hydrogen_transition_wavelength(4, 2, 1, mu, alpha, c_light, h_planck)?.value();
    let balmer_lines: Vec<f64> = [(3u32, 2u32), (4, 2), (5, 2), (6, 2)]
        .into_iter()
        .map(|(nu, nl)| {
            qm::hydrogen_transition_wavelength(nu, nl, 1, mu, alpha, c_light, h_planck)
                .map(|l| l.value() * 1e9)
        })
        .collect::<Result<_, _>>()?;
    let line_sigma_nm = 0.5_f64;
    let line_density = |nm: f64| -> f64 {
        balmer_lines
            .iter()
            .map(|line| (-0.5 * ((nm - line) / line_sigma_nm).powi(2)).exp())
            .sum()
    };
    let img_w = 1536usize;
    let img_h = 128usize;
    let lam_min = 380.0_f64;
    let lam_max = 700.0_f64;
    let band = (lam_max - lam_min) / img_w as f64;
    let mut column_xyz = Vec::with_capacity(img_w);
    for col in 0..img_w {
        let center = lam_min + (col as f64 + 0.5) * band;
        let lo = center - 0.5 * band;
        let hi = center + 0.5 * band;
        let xyz = echo_lab::color::xyz_of(|nm| {
            if nm >= lo && nm <= hi {
                line_density(nm)
            } else {
                0.0
            }
        });
        column_xyz.push(xyz);
    }
    let white_y = column_xyz
        .iter()
        .map(|c| c[1])
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let mut xyz_pixels = vec![[0.0_f64; 3]; img_w * img_h];
    for row in 0..img_h {
        for col in 0..img_w {
            xyz_pixels[row * img_w + col] = column_xyz[col];
        }
    }
    let spectrum_image = LabImage::from_xyz(
        "hydrogen_balmer_spectrum",
        "Hydrogen Balmer emission spectrum 380-700 nm (Hα/Hβ/Hγ/Hδ); equal line strengths, line σ=0.5 nm; CIE 1931 linear sRGB, peak Y mapped to white",
        img_w,
        img_h,
        &xyz_pixels,
        white_y,
    )?;

    // Relative phase of the two levels reaches π/2 at this time.
    let total_time = 0.5 * std::f64::consts::PI * h / (e2_expected - e1_expected);
    let total_steps = 128usize;
    let dt = Time::new(total_time / total_steps as f64);
    let potential = vec![0.0_f64; nx];

    let mut state = initial.clone();
    let mut field = vec![0.0_f64; 64 * 64];
    let mut peak = 0.0_f64;
    for row in 0..64usize {
        for col in 0..64usize {
            let idx = col * (nx - 1) / 63;
            let density = state[idx].norm2();
            field[row * 64 + col] = density;
            peak = peak.max(density);
        }
        state = qm::crank_nicolson_evolve(&state, &potential, me, dx, dt, hbar, 2)?;
    }

    let analytic_evolved: Vec<Complex> = (0..nx)
        .map(|i| {
            let phase1 = Complex::new(
                (-e1_expected * total_time / h).cos(),
                (-e1_expected * total_time / h).sin(),
            );
            let phase2 = Complex::new(
                (-e2_expected * total_time / h).cos(),
                (-e2_expected * total_time / h).sin(),
            );
            (phi1[i] * phase1 + phi2[i] * phase2).scale(s * inv_norm)
        })
        .collect();
    let overlap = qm::inner_product(&analytic_evolved, &state, dx).norm2();
    let norm_drift = (qm::norm_squared(&state, dx) - 1.0).abs();

    let mut levels = Vec::new();
    for n in 1..=4u32 {
        let en = qm::box_eigenvalue_numeric(n as usize, nx, me, width, hbar)?.value();
        levels.push((f64::from(n), ev(en)));
    }
    let prob_init: Vec<(f64, f64)> = (0..101)
        .map(|j| {
            let x = l * j as f64 / 100.0;
            let x_len = Length::new(x);
            let psi = qm::box_wavefunction(1, x_len, width);
            (x * 1e9, psi * psi * 1e-9)
        })
        .collect();

    let image = LabImage::false_color(
        "box_time_evolution",
        "|ψ(x,t)|² (nm^-1), linear 0..peak, n=1+2 superposition in a 1 nm box over half a beat; diagnostic",
        64,
        64,
        &field,
        (0.0, peak),
    )?;

    Ok(LabOutput {
        images: vec![image, spectrum_image],
        series: vec![
            Series::new("box_levels", "n", "energy (eV)", levels),
            Series::new(
                "box_ground_probability",
                "x (nm)",
                "|ψ(x)|² (nm^-1)",
                prob_init,
            ),
        ],
        checks: vec![
            Check::relative(
                "ground-state level (eV)",
                &["PH-02-012"],
                (
                    Evidence::Analytic,
                    "E_1 = π² ħ²/(2 m L²) vs Sturm bisection of the finite-difference Hamiltonian (N=400)",
                ),
                ev(e1_num),
                ev(e1_expected),
                1e-4,
            ),
            Check::relative(
                "level ratio E_2/E_1",
                &["PH-02-012"],
                (
                    Evidence::Analytic,
                    "infinite square well E_2/E_1 = 4 from two numerical eigenvalues",
                ),
                e2_num / e1_num,
                4.0,
                1e-4,
            ),
            Check::absolute(
                "norm drift after Crank-Nicolson",
                &["PH-02-013"],
                (
                    Evidence::Invariant,
                    "unitary evolution preserves ∫|ψ|² dx = 1",
                ),
                norm_drift,
                0.0,
                1e-10,
            ),
            Check::relative(
                "overlap with analytic time evolution",
                &["PH-02-013"],
                (
                    Evidence::Analytic,
                    "analytic phases exp(-i E_n t/ħ) of continuous well vs Crank-Nicolson on the grid",
                ),
                overlap,
                1.0,
                1e-5,
            ),
            Check::relative(
                "Hα vacuum wavelength (nm)",
                &["PH-02-012"],
                (
                    Evidence::Measured,
                    "Hα vacuum wavelength 656.46 nm (NIST Atomic Spectra Database; card PH-02-012, 未照合)",
                ),
                wl_ha * 1e9,
                656.46,
                1e-4,
            ),
            Check::relative(
                "Balmer Hα/Hβ wavelength ratio",
                &["PH-02-012"],
                (
                    Evidence::Analytic,
                    "Rydberg formula ratio (1/4-1/16)/(1/4-1/9) = 27/20 independent of the constants",
                ),
                wl_ha / wl_hb,
                27.0 / 20.0,
                1e-10,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Tunneling
// ---------------------------------------------------------------------------

fn rectangular_transmission_exact(e: f64, v: f64, a: f64, m: f64, h: f64) -> f64 {
    if v == 0.0 || a == 0.0 {
        return 1.0;
    }
    if (e - v).abs() <= 1e-12 * e.max(v) {
        return 1.0 / (1.0 + m * v * a * a / (2.0 * h * h));
    }
    if e < v {
        let kappa = (2.0 * m * (v - e)).sqrt() / h;
        let sinh = (kappa * a).sinh();
        1.0 / (1.0 + v * v * sinh * sinh / (4.0 * e * (v - e)))
    } else {
        let k2 = (2.0 * m * (e - v)).sqrt() / h;
        let sin = (k2 * a).sin();
        1.0 / (1.0 + v * v * sin * sin / (4.0 * e * (e - v)))
    }
}

fn quantum_tunnel(p: &ParamSet) -> Result<LabOutput, LabError> {
    let energy: Energy = p.get("micro.quantum.tunnel.energy")?;
    let barrier: Energy = p.get("micro.quantum.tunnel.barrier")?;
    let width: Length = p.get("micro.quantum.tunnel.width")?;
    let hbar: AngularMomentum = p.get("const.hbar")?;
    let me: Mass = p.get("const.m_e")?;
    let e_charge = p.si_value("const.e")?;

    let scattering = qm::barrier_scattering_rk4(energy, barrier, width, me, hbar, 800)?;
    let transmission = scattering.transmission.value();
    let reflection = scattering.reflection.value();
    let exact = rectangular_transmission_exact(
        energy.value(),
        barrier.value(),
        width.value(),
        me.value(),
        hbar.value(),
    );

    // Convergence order of the RK4 scattering solver at two resolutions.
    let coarse = qm::barrier_scattering_rk4(energy, barrier, width, me, hbar, 25)?
        .transmission
        .value();
    let fine = qm::barrier_scattering_rk4(energy, barrier, width, me, hbar, 50)?
        .transmission
        .value();
    let err_coarse = (coarse - exact).abs();
    let err_fine = (fine - exact).abs();
    let observed_order = if err_coarse > 0.0 && err_fine > 0.0 {
        (err_coarse / err_fine).log2()
    } else {
        0.0
    };

    let mut spectrum = Vec::with_capacity(81);
    for j in 0..=80 {
        let e_ev = 0.2 + 1.6 * j as f64 / 80.0;
        let e_j = e_ev * e_charge;
        let t = qm::barrier_scattering_rk4(Energy::new(e_j), barrier, width, me, hbar, 200)?
            .transmission
            .value();
        spectrum.push((e_ev, t));
    }
    let profile: Vec<(f64, f64)> = scattering
        .positions
        .iter()
        .zip(&scattering.probability_density)
        .step_by(4)
        .map(|(x, rho)| (x.value() * 1e9, rho * 1e-9))
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "tunnel_spectrum",
                "electron energy (eV)",
                "transmission T",
                spectrum,
            ),
            Series::new(
                "tunnel_probability",
                "position from barrier face (nm)",
                "|ψ(x)|² (nm^-1)",
                profile,
            ),
        ],
        checks: vec![
            Check::relative(
                "transmission T at default",
                &["PH-02-016"],
                (
                    Evidence::Analytic,
                    "rectangular barrier T = [1 + V₀² sinh²(κa)/(4E(V₀-E))]⁻¹ vs RK4 ODE scattering with 800 steps",
                ),
                transmission,
                exact,
                1e-6,
            ),
            Check::absolute(
                "probability conservation |T + R - 1|",
                &["PH-02-016"],
                (
                    Evidence::Invariant,
                    "flux conservation for a stationary 1-D scattering state",
                ),
                (transmission + reflection - 1.0).abs(),
                0.0,
                1e-10,
            ),
            Check::absolute(
                "observed RK4 convergence order",
                &["PH-02-016"],
                (
                    Evidence::Convergence,
                    "global RK4 error is O(h^4): log2((T_25-T_exact)/(T_50-T_exact))",
                ),
                observed_order,
                4.0,
                0.2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Uncertainty
// ---------------------------------------------------------------------------

fn quantum_uncertainty(p: &ParamSet) -> Result<LabOutput, LabError> {
    let sigma: Length = p.get("micro.quantum.uncertainty.sigma")?;
    let hbar: AngularMomentum = p.get("const.hbar")?;
    let h = hbar.value();
    let sig = sigma.value();
    let n = 2048usize;
    let domain = 128.0 * sig;
    let dx = Length::new(domain / n as f64);
    let mut gaussian = Vec::with_capacity(n);
    for i in 0..n {
        let x = (i as f64 - n as f64 / 2.0) * dx.value();
        gaussian.push(qm::gaussian_wavepacket(x, 0.0, sig, 0.0));
    }
    let (dx_num, dp_num) = qm::wavefunction_moments(&gaussian, dx, hbar)?;
    let ratio = dx_num.value() * dp_num.value() / (0.5 * h);

    // Ground state of an infinite well: analytic ΔxΔp/(ħ/2) = 2π sqrt(1/12 - 1/(2π²)).
    let box_state: Vec<Complex> = (0..n)
        .map(|i| {
            let x = (i as f64 / n as f64) * sig;
            let l = Length::new(sig);
            Complex::new(qm::box_wavefunction(1, Length::new(x), l), 0.0)
        })
        .collect();
    let box_dx = Length::new(sig / n as f64);
    let (bx, bp) = qm::wavefunction_moments(&box_state, box_dx, hbar)?;
    let box_ratio = bx.value() * bp.value() / (0.5 * h);
    let pi = std::f64::consts::PI;
    let box_expected = 2.0 * pi * (1.0 / 12.0 - 1.0 / (2.0 * pi * pi)).sqrt();

    let mut position_series = Vec::with_capacity(161);
    for j in 0..=160 {
        let x = (-8.0 + 16.0 * j as f64 / 160.0) * sig;
        let i = ((x / dx.value() + n as f64 / 2.0).round() as usize).min(n - 1);
        let psi = gaussian[i];
        position_series.push((x * 1e9, psi.norm2() * 1e-9));
    }
    let scale_p = h / (2.0 * sig);
    let momentum: Vec<(f64, f64)> = qm::momentum_spectrum(&gaussian, dx, hbar)?
        .into_iter()
        .filter(|(p, _)| p.abs() <= 8.0 * scale_p)
        .map(|(p, density)| (p / scale_p, density * scale_p))
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "uncertainty_position",
                "x (nm)",
                "|ψ(x)|² (nm^-1)",
                position_series,
            ),
            Series::new(
                "uncertainty_momentum",
                "p / (ħ/(2σ))",
                "|ψ̃(p)|² · (ħ/(2σ))",
                momentum,
            ),
        ],
        checks: vec![
            Check::relative(
                "Gaussian Δx Δp / (ħ/2)",
                &["PH-02-017"],
                (
                    Evidence::Analytic,
                    "Gaussian packet: Δx=σ, Δp=ħ/(2σ); computed by numeric FFT on N=2048 grid",
                ),
                ratio,
                1.0,
                1e-4,
            ),
            Check::relative(
                "box ground state Δx Δp / (ħ/2)",
                &["PH-02-017"],
                (
                    Evidence::Analytic,
                    "infinite-well ground state: Δx=L sqrt(1/12-1/(2π²)), Δp=πħ/L; numeric FFT",
                ),
                box_ratio,
                box_expected,
                1e-3,
            ),
            Check::relative(
                "Gaussian norm ∫|ψ|² dx",
                &["PH-02-017"],
                (
                    Evidence::Analytic,
                    "normalized Gaussian wave packet integral equals 1",
                ),
                qm::norm_squared(&gaussian, dx),
                1.0,
                1e-10,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Qubit superposition and spin precession
// ---------------------------------------------------------------------------

fn quantum_qubit_spin(p: &ParamSet) -> Result<LabOutput, LabError> {
    let phase = p.si_value("micro.quantum.qubit.phase")?;
    let field = p.si_value("micro.quantum.spin.field")?;
    let charge = ElectricCharge::new(p.si_value("const.e")?);
    let me = Mass::new(p.si_value("const.m_e")?);

    let state = qm::qubit_plus_phase(phase);
    let basis = qm::qubit_plus_basis();
    let probability = qm::born_probability(&state, &basis);
    let analytic_probability = 0.5 * (1.0 + phase.cos());
    let norm = state.iter().map(|c| c.norm2()).sum::<f64>();

    let trials = 50_000u32;
    let rng = Rng::new(0x51_eed_u64, 1);
    let mut success = 0u32;
    let mut cumulative = Vec::with_capacity(100);
    for i in 0..trials {
        let u = rng.uniform_f64(0, i, 0);
        if u < probability {
            success += 1;
        }
        if (i + 1) % 500 == 0 {
            cumulative.push(((i + 1) as f64, f64::from(success) / f64::from(i + 1)));
        }
    }
    let frequency = f64::from(success) / f64::from(trials);
    let sigma_stat =
        (analytic_probability * (1.0 - analytic_probability) / f64::from(trials)).sqrt();

    // Spin precession around x.
    let dt = Time::new(2.0e-14);
    let steps = 4000usize;
    let initial = [Complex::new(1.0, 0.0), Complex::ZERO];
    let path = qm::spin_evolve_rk4(initial, ELECTRON_G_FACTOR, field, charge, me, dt, steps)?;
    let mut z_series = Vec::with_capacity(201);
    let mut max_norm_err = 0.0_f64;
    for (i, s) in path.iter().enumerate() {
        let norm_err = (s[0].norm2() + s[1].norm2() - 1.0).abs();
        max_norm_err = max_norm_err.max(norm_err);
        if i % 20 == 0 {
            z_series.push((i as f64 * dt.value() * 1e12, qm::spin_z_expectation(*s)));
        }
    }
    // Downward zero crossings give the period.
    let mut crossings = Vec::new();
    for i in 0..steps {
        let za = qm::spin_z_expectation(path[i]);
        let zb = qm::spin_z_expectation(path[i + 1]);
        if za > 0.0 && zb <= 0.0 {
            let frac = za / (za - zb);
            crossings.push((i as f64 + frac) * dt.value());
        }
    }
    let period_numeric = if crossings.len() >= 2 {
        crossings[1] - crossings[0]
    } else {
        return Err(LabError(
            "spin precession: not enough zero crossings".into(),
        ));
    };
    let omega_expected = ELECTRON_G_FACTOR * charge.value() * field / (2.0 * me.value());
    let period_expected = std::f64::consts::TAU / omega_expected;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "qubit_sampling",
                "trials",
                "frequency of |+> outcome",
                cumulative,
            ),
            Series::new("spin_precession", "time (ps)", "<σ_z>", z_series),
        ],
        checks: vec![
            Check::absolute(
                "superposition norm",
                &["PH-02-014"],
                (Evidence::Invariant, "|0> + e^{iφ}|1> normalized to 1"),
                norm,
                1.0,
                1e-12,
            ),
            Check::absolute(
                "sampled |+> frequency",
                &["PH-02-014"],
                (
                    Evidence::Analytic,
                    "Born rule P_+ = (1 + cos φ)/2; 50,000 counter-RNG samples, 3σ",
                ),
                frequency,
                analytic_probability,
                3.0 * sigma_stat,
            ),
            Check::absolute(
                "spin norm drift",
                &["PH-02-019"],
                (
                    Evidence::Invariant,
                    "unitary spin evolution preserves |↑|²+|↓|²=1",
                ),
                max_norm_err,
                0.0,
                1e-10,
            ),
            Check::relative(
                "Larmor precession period (s)",
                &["PH-02-019"],
                (
                    Evidence::Analytic,
                    "T = 2π/ω with ω = g e B/(2 m_e); period from RK4 zero crossings",
                ),
                period_numeric,
                period_expected,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Entanglement and CHSH
// ---------------------------------------------------------------------------

fn expectation_from_probs(probs: &[[f64; 2]; 2]) -> f64 {
    probs[0][0] - probs[0][1] - probs[1][0] + probs[1][1]
}

fn quantum_entanglement(p: &ParamSet) -> Result<LabOutput, LabError> {
    let theta = p.si_value("micro.quantum.entanglement.angle")?;
    let state = qm::singlet_state();
    let a = 0.0;
    let a_prime = std::f64::consts::FRAC_PI_2;
    let b = theta;
    let b_prime = theta + std::f64::consts::FRAC_PI_2;
    let settings = [(a, b), (a, b_prime), (a_prime, b), (a_prime, b_prime)];
    let trials = 200_000u32;
    let mut expectations = [0.0_f64; 4];
    let mut cumulative = Vec::with_capacity(200);
    for (setting, &(angle_a, angle_b)) in settings.iter().enumerate() {
        let probs = qm::joint_probabilities(&state, angle_a, angle_b)?;
        let p00 = probs[0][0];
        let p_negative = p00 + probs[0][1] + probs[1][0];
        let rng = Rng::new(0xbe11_u64, setting as u32);
        let mut acc = 0.0_f64;
        for i in 0..trials {
            let u = rng.uniform_f64(0, i, 0);
            let product = if u < p00 {
                1.0
            } else if u < p_negative {
                -1.0
            } else {
                1.0
            };
            acc += product;
            if setting == 0 && (i + 1) % 1000 == 0 {
                cumulative.push(((i + 1) as f64, acc / (i + 1) as f64));
            }
        }
        expectations[setting] = acc / f64::from(trials);
    }
    let chsh = expectations[0] - expectations[1] + expectations[2] + expectations[3];

    let rho_a = qm::reduced_density_a(&state);
    let entropy = qm::von_neumann_entropy_2x2(&rho_a)?;
    let purity = qm::purity_2x2(&rho_a);
    let same_axis = qm::joint_probabilities(&state, 0.3, 0.3)?;
    let same_corr = expectation_from_probs(&same_axis);

    // Exact Tsirelson bound, written independently of the model.
    let tsirelson = 2.0 * std::f64::consts::SQRT_2;
    let stat_tolerance = 3.0 * (2.0 / f64::from(trials)).sqrt();

    Ok(LabOutput {
        series: vec![Series::new(
            "entanglement_correlation",
            "trials",
            "sampled E(a, b)",
            cumulative,
        )],
        checks: vec![
            Check::absolute(
                "sampled |CHSH S|",
                &["PH-02-015"],
                (
                    Evidence::Analytic,
                    "Tsirelson bound |S| <= 2√2 with optimal angles a=0, a'=π/2, b=π/4; 200,000 samples per setting, 3σ",
                ),
                chsh.abs(),
                tsirelson,
                stat_tolerance,
            ),
            Check::relative(
                "von Neumann entropy of ρ_A (nats)",
                &["PH-02-015"],
                (
                    Evidence::Analytic,
                    "singlet reduced state ρ_A = I/2 gives S = ln 2",
                ),
                entropy,
                2.0_f64.ln(),
                1e-10,
            ),
            Check::relative(
                "purity Tr(ρ_A²)",
                &["PH-02-015"],
                (
                    Evidence::Analytic,
                    "maximally mixed qubit ρ_A = I/2 has purity 1/2",
                ),
                purity,
                0.5,
                1e-12,
            ),
            Check::absolute(
                "same-axis correlation E(a,a)",
                &["PH-02-015"],
                (
                    Evidence::Analytic,
                    "singlet is anti-correlated along equal axes: E(a,a) = -cos 0 = -1",
                ),
                same_corr,
                -1.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Decoherence
// ---------------------------------------------------------------------------

fn quantum_decoherence(p: &ParamSet) -> Result<LabOutput, LabError> {
    let gamma = p.si_value("micro.quantum.decoherence.gamma")?;
    if gamma <= 0.0 || !gamma.is_finite() {
        return Err(LabError("decoherence rate must be positive".into()));
    }
    let initial = qm::pure_plus_density();
    let t_end = 3.0 / gamma;
    let steps = 300usize;
    let dt = Time::new(t_end / steps as f64);
    let path = qm::evolve_phase_damping_rk4(&initial, gamma, dt, steps)?;
    let last = path[steps];
    let coherence = last.rho[0][1].re;
    let coherence_expected = 0.5 * (-gamma * t_end).exp();
    let purity_expected = 0.5 + 0.5 * (-2.0 * gamma * t_end).exp();
    let purity = qm::purity_2x2(&last.rho);
    let mut max_trace_error = 0.0_f64;
    for state in &path {
        max_trace_error = max_trace_error.max((qm::trace_density(state) - 1.0).abs());
    }

    let mut coherence_curve = Vec::with_capacity(101);
    let mut purity_curve = Vec::with_capacity(101);
    for (i, state) in path.iter().enumerate().step_by(3) {
        let t_ns = i as f64 * dt.value() * 1e9;
        coherence_curve.push((t_ns, state.rho[0][1].re));
        purity_curve.push((t_ns, qm::purity_2x2(&state.rho)));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "decoherence_coherence",
                "time (ns)",
                "Re ρ01",
                coherence_curve,
            ),
            Series::new("decoherence_purity", "time (ns)", "Tr(ρ²)", purity_curve),
        ],
        checks: vec![
            Check::relative(
                "Re ρ01 at t = 3/Γ",
                &["PH-02-018"],
                (
                    Evidence::Analytic,
                    "ρ01(t) = ρ01(0) e^{-Γt} with ρ01(0)=1/2 vs RK4 integration of the Lindblad equation",
                ),
                coherence,
                coherence_expected,
                1e-8,
            ),
            Check::absolute(
                "max |Tr ρ - 1|",
                &["PH-02-018"],
                (
                    Evidence::Invariant,
                    "Lindblad evolution preserves the trace",
                ),
                max_trace_error,
                0.0,
                1e-10,
            ),
            Check::relative(
                "purity at t = 3/Γ",
                &["PH-02-018"],
                (
                    Evidence::Analytic,
                    "Tr(ρ²) = (1 + e^{-2Γt})/2 for a dephasing qubit; numerical density matrix",
                ),
                purity,
                purity_expected,
                1e-8,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Quantum statistics
// ---------------------------------------------------------------------------

fn quantum_statistics(p: &ParamSet) -> Result<LabOutput, LabError> {
    let t_fermi: Temperature = p.get("micro.quantum.statistics.fermi_temperature")?;
    let t_boson: Temperature = p.get("micro.quantum.statistics.boson_temperature")?;
    let density = p.si_value("micro.quantum.statistics.electron_density")?;
    let hbar: AngularMomentum = p.get("const.hbar")?;
    let me: Mass = p.get("const.m_e")?;
    let k_b = p.si_value("const.k_B")?;
    let h = p.si_value("const.h")?;
    let c = p.si_value("const.c")?;
    let sigma_sb = p.si_value("const.sigma_SB")?;
    let e_charge = p.si_value("const.e")?;

    let ef_num = qm::fermi_energy_numeric(density, me, hbar)?.value();
    let n = density;
    let m = me.value();
    let hb = hbar.value();
    let ef_analytic = hb * hb / (2.0 * m)
        * (3.0 * std::f64::consts::PI * std::f64::consts::PI * n).powf(2.0 / 3.0);
    let mu_num = qm::fermi_mu_numeric(density, me, hbar, t_fermi, k_b)?.value();
    let kt = k_b * t_fermi.value();
    let mu_analytic = ef_analytic - (std::f64::consts::PI.powi(2) / 12.0) * kt * kt / ef_analytic;
    let f_at_mu = qm::fermi_dirac(Energy::new(mu_num), Energy::new(mu_num), t_fermi, k_b);

    // Maximum fermion occupation on an energy grid (must not exceed 1).
    let mut max_occ = 0.0_f64;
    for j in 0..=400 {
        let energy = Energy::new(ef_analytic * 1.5 * j as f64 / 400.0);
        max_occ = max_occ.max(qm::fermi_dirac(energy, Energy::new(mu_num), t_fermi, k_b));
    }

    let pressure_num = qm::fermi_pressure_numeric(density, me, hbar)?.value();
    let pressure_analytic = 0.4 * n * ef_analytic;
    let planck_u = qm::planck_energy_density_numeric(t_boson, k_b, h, c)?;
    let planck_expected = 4.0 * sigma_sb * t_boson.value().powi(4) / c;

    let mut fermi_series = Vec::with_capacity(201);
    for j in 0..=200 {
        let e_ev = 10.0 * j as f64 / 200.0;
        let occ = qm::fermi_dirac(
            Energy::new(e_ev * e_charge),
            Energy::new(mu_num),
            t_fermi,
            k_b,
        );
        fermi_series.push((e_ev, occ));
    }
    let mut boson_series = Vec::with_capacity(200);
    for j in 0..200 {
        let e_ev = 0.02 + 2.0 * j as f64 / 199.0;
        let occ = qm::bose_einstein(Energy::new(e_ev * e_charge), Energy::new(0.0), t_boson, k_b)?;
        boson_series.push((e_ev, occ));
    }

    Ok(LabOutput {
        series: vec![
            Series::new("statistics_fermi", "energy (eV)", "f(E)", fermi_series),
            Series::new("statistics_boson", "energy (eV)", "n(E)", boson_series),
        ],
        checks: vec![
            Check::relative(
                "Fermi energy E_F at T=0 (eV)",
                &["PH-02-020", "PH-02-035"],
                (
                    Evidence::Analytic,
                    "E_F = (ħ²/2m)(3π²n)^{2/3}; numerical DOS quadrature and bisection",
                ),
                ef_num / e_charge,
                ef_analytic / e_charge,
                1e-4,
            ),
            Check::absolute(
                "chemical potential at finite T vs Sommerfeld (eV)",
                &["PH-02-020"],
                (
                    Evidence::Analytic,
                    "μ = E_F[1 - (π²/12)(k_BT/E_F)²]; numerical root of ∫g(E)f(E)dE = n",
                ),
                mu_num / e_charge,
                mu_analytic / e_charge,
                1e-5,
            ),
            Check::absolute(
                "occupation at E = μ",
                &["PH-02-020"],
                (
                    Evidence::Invariant,
                    "Fermi-Dirac distribution satisfies f(μ) = 1/2",
                ),
                f_at_mu,
                0.5,
                1e-12,
            ),
            Check::absolute(
                "maximum fermion occupancy (Pauli limit 1)",
                &["PH-02-035"],
                (
                    Evidence::Invariant,
                    "Pauli exclusion: 0 <= f(E) <= 1; maximum over energy grid",
                ),
                max_occ,
                1.0,
                1e-12,
            ),
            Check::relative(
                "degeneracy pressure p/(2/5 n E_F)",
                &["PH-02-020", "PH-02-035"],
                (
                    Evidence::Analytic,
                    "zero-temperature spin-1/2 free electron gas p = (2/5)nE_F; numerical (2/3)∫E g(E)dE",
                ),
                pressure_num,
                pressure_analytic,
                1e-8,
            ),
            Check::relative(
                "Planck energy density u(T) (W m^-3)",
                &["PH-02-021"],
                (
                    Evidence::Analytic,
                    "Stefan-Boltzmann u = 4σT⁴/c (σ from const.sigma_SB) vs numerical Planck integral",
                ),
                planck_u,
                planck_expected,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Exchange interaction
// ---------------------------------------------------------------------------

fn quantum_exchange(p: &ParamSet) -> Result<LabOutput, LabError> {
    let j: Energy = p.get("micro.quantum.exchange.j")?;
    let temperature: Temperature = p.get("micro.quantum.exchange.temperature")?;
    let k_b = p.si_value("const.k_B")?;
    let e_charge = p.si_value("const.e")?;

    let eigenvalues = qm::heisenberg_eigenvalues(j)?;
    let splitting = eigenvalues[3] - eigenvalues[0];
    let scale = eigenvalues
        .iter()
        .map(|e| e.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-300);
    let degeneracy = eigenvalues
        .iter()
        .filter(|e| (**e - eigenvalues[0]).abs() <= 1e-9 * scale)
        .count();

    // Two-site Hubbard model in the strong-coupling limit U/t = 100.
    let hopping = Energy::new(0.1 * e_charge);
    let interaction = Energy::new(10.0 * e_charge);
    let hubbard_j = qm::hubbard_superexchange_numeric(hopping, interaction)?.value();
    let hubbard_expected = 4.0 * hopping.value() * hopping.value() / interaction.value();

    let singlet_fraction = qm::heisenberg_singlet_fraction(j, temperature, k_b)?;
    let kt = k_b * temperature.value();
    let singlet_expected = 1.0 / (1.0 + 3.0 * (2.0 * j.value() / kt).exp());

    let mut levels = Vec::with_capacity(4);
    for (i, e) in eigenvalues.iter().enumerate() {
        levels.push(((i + 1) as f64, e / e_charge));
    }
    let mut ratio_curve = Vec::with_capacity(61);
    let t_min = 0.5 * temperature.value();
    let t_max = 1.5 * temperature.value();
    let min_e = eigenvalues[0];
    for j_idx in 0..=60 {
        let t = t_min + (t_max - t_min) * j_idx as f64 / 60.0;
        let weights: Vec<f64> = eigenvalues
            .iter()
            .map(|e| (-(e - min_e) / (k_b * t)).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        ratio_curve.push((t, weights[3] / total));
    }

    Ok(LabOutput {
        series: vec![
            Series::new("exchange_levels", "level", "energy (eV)", levels),
            Series::new(
                "exchange_singlet_fraction",
                "temperature (K)",
                "singlet fraction",
                ratio_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Heisenberg singlet-triplet splitting (eV)",
                &["PH-02-036"],
                (
                    Evidence::Analytic,
                    "H = -2J S₁·S₂: triplet E = -J/2 (×3), singlet E = 3J/2, splitting 2J; Jacobi diagonalization",
                ),
                splitting / e_charge,
                2.0 * j.value() / e_charge,
                1e-9,
            ),
            Check::absolute(
                "triplet degeneracy",
                &["PH-02-036"],
                (
                    Evidence::Analytic,
                    "three triplet states at E = -J/2 in the two-spin Heisenberg spectrum",
                ),
                degeneracy as f64,
                3.0,
                0.0,
            ),
            Check::relative(
                "Hubbard superexchange J at U/t = 100 (eV)",
                &["PH-02-036"],
                (
                    Evidence::Analytic,
                    "strong-coupling superexchange 4t²/U (Anderson 1959); exact 6-state two-site Hubbard diagonalization, O((t/U)²) ≈ 4e-4",
                ),
                hubbard_j / e_charge,
                hubbard_expected / e_charge,
                1e-3,
            ),
            Check::relative(
                "singlet population fraction at T",
                &["PH-02-036"],
                (
                    Evidence::Analytic,
                    "Boltzmann weights over triplet (g=3) and singlet (g=1): 1/(1+3 e^{2J/k_BT}); numerical spectrum",
                ),
                singlet_fraction,
                singlet_expected,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}
