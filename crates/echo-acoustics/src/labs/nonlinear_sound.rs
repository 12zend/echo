//! Phenomenon labs of nonlinear sound, bubbles, radiation forces and impedance
//! mismatch (T-0394, ADR-0008).
//!
//! Terms: PH-17-019, PH-17-020, PH-17-021, PH-17-022, PH-17-045, PH-17-046,
//! PH-17-047, PH-17-028

use core::f64::consts::{PI, TAU};

use echo_core::units::{Density, Frequency, Length, Pressure, Temperature, Velocity};
use echo_lab::color::{planck, xyz_of};
use echo_lab::{Audio, Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::instruments::tube::{PipeEnds, fd_pipe_frequencies};
use crate::nonlinear_sound as nl;
use crate::waves::Medium;
use crate::waves::fdtd3d::Grid3d;
use crate::waves::transfer::{Layer, normal_incidence, oblique_interface_reflection};

const ROOM_L: &str = "acoustics.nonlinear.room_length";
const ROOM_W: &str = "acoustics.nonlinear.room_width";
const ROOM_H: &str = "acoustics.nonlinear.room_height";
const BETA_SCALE: &str = "acoustics.nonlinear.beta_scale";
const P_RMS: &str = "acoustics.nonlinear.source_pressure_rms";
const PARTICLE_A: &str = "acoustics.nonlinear.particle_radius";
const DRIVE_P: &str = "acoustics.nonlinear.drive_pressure_amplitude";
const CAVITATION_R: &str = "acoustics.nonlinear.cavitation_radius";
const SONO_R: &str = "acoustics.nonlinear.sonoluminescence_radius";
const GAS_GAMMA: &str = "acoustics.nonlinear.gas_gamma";
const STREAM_U: &str = "acoustics.nonlinear.streaming_velocity_amplitude";
const LAYER_D: &str = "acoustics.nonlinear.interface_layer_thickness";

const AIR_RHO: f64 = 1.204;
const AIR_C: f64 = 343.2;
const WATER_RHO: f64 = 998.2;
const WATER_C: f64 = 1482.0;

/// All labs of T-0394.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "acoustics.nonlinear.low_frequency_room",
            title: "低周波音と矩形室の固有モード",
            terms: &["PH-17-019"],
            params: &[ROOM_L, ROOM_W, ROOM_H],
            run: low_frequency_room,
        },
        Lab {
            id: "acoustics.nonlinear.finite_amplitude_sound",
            title: "有限振幅の音波の波形歪みと衝撃波形成",
            terms: &["PH-17-020"],
            params: &[BETA_SCALE],
            run: finite_amplitude_sound,
        },
        Lab {
            id: "acoustics.nonlinear.radiation_pressure",
            title: "平面波の音響放射圧",
            terms: &["PH-17-021"],
            params: &[P_RMS],
            run: radiation_pressure,
        },
        Lab {
            id: "acoustics.nonlinear.acoustic_levitation",
            title: "定在波中の小球の音響浮揚",
            terms: &["PH-17-046"],
            params: &[PARTICLE_A, DRIVE_P],
            run: acoustic_levitation,
        },
        Lab {
            id: "acoustics.nonlinear.cavitation_sound",
            title: "気泡の Minnaert 共鳴音と崩壊",
            terms: &["PH-17-022"],
            params: &[CAVITATION_R],
            run: cavitation_sound,
        },
        Lab {
            id: "acoustics.nonlinear.sonoluminescence",
            title: "崩壊気泡の断熱加熱とソノルミネセンスの閃光",
            terms: &["PH-17-047"],
            params: &[SONO_R, GAS_GAMMA],
            run: sonoluminescence,
        },
        Lab {
            id: "acoustics.nonlinear.acoustic_streaming",
            title: "定在波のレイリー音響流",
            terms: &["PH-17-045"],
            params: &[STREAM_U],
            run: acoustic_streaming,
        },
        Lab {
            id: "acoustics.nonlinear.impedance_mismatch",
            title: "音響インピーダンスの不整合と薄い層の干渉",
            terms: &["PH-17-028"],
            params: &[LAYER_D],
            run: impedance_mismatch,
        },
    ]
}

/// Measured frequency from zero crossings of a sampled real signal (linear interpolation).
fn zero_crossing_frequency(samples: &[f32], sample_rate: u32) -> Option<f64> {
    let mut crossings = Vec::new();
    for i in 0..samples.len().saturating_sub(1) {
        let a = samples[i] as f64;
        let b = samples[i + 1] as f64;
        if a <= 0.0 && b > 0.0 {
            let frac = -a / (b - a);
            crossings.push((i as f64 + frac) / sample_rate as f64);
        }
    }
    if crossings.len() < 3 {
        return None;
    }
    let first = crossings[0];
    let last = *crossings.last()?;
    let cycles = (crossings.len() - 1) as f64;
    Some(cycles / (last - first))
}

// ---------------------------------------------------------------------------
// PH-17-019 low-frequency room modes
// ---------------------------------------------------------------------------

fn low_frequency_room(p: &ParamSet) -> Result<LabOutput, LabError> {
    let lx = p.si_value(ROOM_L)?;
    let ly = p.si_value(ROOM_W)?;
    let lz = p.si_value(ROOM_H)?;
    let c = Velocity::new(AIR_C);
    let dims = [Length::new(lx), Length::new(ly), Length::new(lz)];

    // Modal spectrum 20..200 Hz by direct enumeration of the analytic mode formula.
    let mut modes = Vec::new();
    let n_max = |l: f64| ((400.0 * l / AIR_C).ceil() as u32).max(1);
    for nx in 0..=n_max(lx) {
        for ny in 0..=n_max(ly) {
            for nz in 0..=n_max(lz) {
                if nx == 0 && ny == 0 && nz == 0 {
                    continue;
                }
                let f = nl::room_mode_frequency(dims, c, [nx, ny, nz]).map_err(lab_err)?;
                if (20.0..=200.0).contains(&f.value()) {
                    modes.push(f.value());
                }
            }
        }
    }
    modes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let spectrum: Vec<(f64, f64)> = modes
        .iter()
        .enumerate()
        .map(|(i, &f)| (i as f64 + 1.0, f))
        .collect();

    // Independent check: 3-D FDTD of the exact discrete (1,1,0) eigenmode, and the
    // grid is chosen so Lx/h = 20, Ly/h = 16, Lz/h = 10.
    let h = 0.25_f64;
    let (nx, ny, nz) = (20usize, 16usize, 10usize);
    let medium = Medium::new(Density::new(AIR_RHO), c);
    let mut grid = Grid3d::new((nx, ny, nz), Length::new(h), medium, 0.5).map_err(lab_err)?;
    grid.set_initial_pressure(|x, y, _z| {
        let px = PI * x.value() / lx;
        let py = PI * y.value() / ly;
        Pressure::new(100.0 * px.cos() * py.cos())
    });
    let analytic_110 = nl::room_mode_frequency(dims, c, [1, 1, 0])
        .map_err(lab_err)?
        .value();
    let dt = 0.5 * h / AIR_C;
    let probe = |g: &Grid3d| g.pressure(0, 0, 0).value();
    let mut prev = probe(&grid);
    let mut prev_t = 0.0_f64;
    let mut crossings = Vec::new();
    let steps = ((20.0 / analytic_110) / dt).ceil() as usize;
    for step in 0..steps {
        grid.step();
        let t = (step + 1) as f64 * dt;
        let now = probe(&grid);
        if prev <= 0.0 && now > 0.0 {
            let frac = -prev / (now - prev);
            crossings.push(prev_t + frac * dt);
        }
        prev = now;
        prev_t = t;
    }
    let measured = if crossings.len() >= 3 {
        let n = (crossings.len() - 1) as f64;
        n / (*crossings.last().unwrap_or(&crossings[0]) - crossings[0])
    } else {
        return Err(LabError("FDTD room mode produced too few crossings".into()));
    };
    // Independent 1-D finite-volume axial frequency (existing tube eigen-solver).
    let fd_axial = fd_pipe_frequencies(Length::new(lx), c, 200, PipeEnds::ClosedClosed, 1)
        .map_err(|e| LabError(format!("{e:?}")))?[0]
        .value();
    let analytic_axial = nl::room_mode_frequency(dims, c, [1, 0, 0])
        .map_err(lab_err)?
        .value();

    // Diagnostic image of the pressure mode shape (1,1,0) in the x-y plane.
    let (w, hpx) = (128usize, 128usize);
    let mut field = vec![0.0; w * hpx];
    for j in 0..hpx {
        let y = (j as f64 + 0.5) / hpx as f64 * ly;
        for i in 0..w {
            let x = (i as f64 + 0.5) / w as f64 * lx;
            field[i + w * j] = (PI * x / lx).cos() * (PI * y / ly).cos();
        }
    }
    let image = LabImage::false_color(
        "room_mode_shape",
        "p/|p|max of the (1,1,0) rigid-room mode in the x-y plane (range -1..1, dimensionless)",
        w,
        hpx,
        &field,
        (-1.0, 1.0),
    )?;

    // Check reads back a column mean from the image: the plane x = Lx/2 is a node.
    let node_amp = (0..hpx)
        .map(|j| 0.5 * (field[w / 2 - 1 + w * j] + field[w / 2 + w * j]).abs())
        .fold(0.0_f64, f64::max);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "room_modes_20_200_hz",
            "mode index",
            "frequency (Hz)",
            spectrum,
        )],
        checks: vec![
            Check::relative(
                "FDTD (1,1,0) mode frequency (Hz)",
                &["PH-17-019"],
                (
                    Evidence::Convergence,
                    "3-D staggered FDTD period compared with the analytic room-mode formula",
                ),
                measured,
                analytic_110,
                0.01,
            ),
            Check::relative(
                "analytic lowest axial mode vs 1-D finite-volume eigen-solver (Hz)",
                &["PH-17-019"],
                (
                    Evidence::Convergence,
                    "f = c/(2Lx) vs closed-closed tube finite-volume eigenvalue with 200 cells",
                ),
                analytic_axial,
                fd_axial,
                0.002,
            ),
            Check::absolute(
                "pressure node amplitude at the x = Lx/2 image column",
                &["PH-17-019"],
                (
                    Evidence::Invariant,
                    "cos(pi x / Lx) = 0 at the centre plane of the (1,1,0) mode",
                ),
                node_amp,
                0.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-17-020 finite-amplitude sound
// ---------------------------------------------------------------------------

fn finite_amplitude_sound(p: &ParamSet) -> Result<LabOutput, LabError> {
    let beta_scale = p.get_f64(BETA_SCALE)?;
    let beta = 1.2 * beta_scale;
    let rho = Density::new(AIR_RHO);
    let c = Velocity::new(AIR_C);
    let f = Frequency::new(1000.0);
    let p_peak = Pressure::new(141.7); // card PH-17-020 example, 134 dB rms
    let x_s = nl::shock_formation_distance(p_peak, rho, c, beta, f).map_err(lab_err)?;
    let xs_m = x_s.value();
    // At a fixed 20 m propagation distance, sigma = 20 / x_s depends on beta.
    let sigma = 20.0 / xs_m;
    let sigma = sigma.min(0.95);

    let theta: Vec<f64> = (0..=256).map(|i| TAU * i as f64 / 256.0).collect();
    let waveform: Vec<(f64, f64)> = theta
        .iter()
        .map(|&th| Ok((th, nl::fubini_waveform(sigma, th, 48).map_err(lab_err)?)))
        .collect::<Result<_, LabError>>()?;

    let harmonics: Vec<(f64, f64)> = (1..=10)
        .map(|n| {
            let ratio = if n == 1 {
                1.0
            } else {
                nl::fubini_harmonic_ratio(n, sigma).map_err(lab_err)?
            };
            Ok((n as f64, ratio))
        })
        .collect::<Result<_, LabError>>()?;

    // Independent harmonic ratio: sample the implicit Burgers waveform and take
    // the Fourier sine coefficient by midpoint quadrature.
    let nq = 4096usize;
    let mut b1 = 0.0;
    let mut b2 = 0.0;
    for k in 0..nq {
        let th = TAU * (k as f64 + 0.5) / nq as f64;
        let y = nl::implicit_waveform(sigma, th).map_err(lab_err)?;
        b1 += 2.0 * y * th.sin();
        b2 += 2.0 * y * (2.0 * th).sin();
    }
    let b1 = b1 / nq as f64;
    let b2 = b2 / nq as f64;
    let ratio_expected = b2 / b1;
    let ratio_model = nl::fubini_harmonic_ratio(2, sigma).map_err(lab_err)?;

    // Audio of the distorted plane wave at 1 kHz.
    let fs = 48_000.0_f64;
    let n_audio = 480usize;
    let mut pressure = Vec::with_capacity(n_audio);
    for i in 0..n_audio {
        let t = i as f64 / fs;
        let th = TAU * f.value() * t;
        let y = nl::fubini_waveform(sigma, th, 40).map_err(lab_err)?;
        pressure.push((p_peak.value() * y) as f32);
    }
    let audio = Audio {
        name: "distorted_1khz".into(),
        sample_rate: 48_000,
        pressure_pa: pressure,
        full_scale_pa: 400.0,
    };

    let card_xs = 45.4_f64;
    Ok(LabOutput {
        series: vec![
            Series::new(
                "waveform_rel",
                "retarded phase (rad)",
                "p / p_peak",
                waveform,
            ),
            Series::new("harmonic_ratio", "harmonic n", "p_n / p_1", harmonics),
        ],
        audio: vec![audio],
        checks: vec![
            Check::relative(
                "shock formation distance at 134 dB rms, 1 kHz (m)",
                &["PH-17-020"],
                (
                    Evidence::Analytic,
                    "card PH-17-020 numerical example: x_s = rho c^3/(beta omega p_peak) = 45.4 m",
                ),
                xs_m,
                card_xs,
                0.01,
            ),
            Check::relative(
                "second harmonic ratio p2/p1 from Fubini vs implicit Burgers waveform",
                &["PH-17-020"],
                (
                    Evidence::Analytic,
                    "Fourier coefficient of the exact implicit waveform y = sin(theta + sigma y) by quadrature",
                ),
                ratio_model,
                ratio_expected,
                2e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-17-021 radiation pressure
// ---------------------------------------------------------------------------

fn radiation_pressure(p: &ParamSet) -> Result<LabOutput, LabError> {
    let p_rms = p.si_value(P_RMS)?;
    let rho = Density::new(AIR_RHO);
    let c = Velocity::new(AIR_C);
    let p_rad = nl::plane_wave_radiation_pressure(Pressure::new(p_rms), rho, c, 1.0)
        .map_err(lab_err)?
        .value();

    // Independent time average of a sampled sinusoid: p_rms^2 = <p(t)^2>, then
    // P_rad = (1 + R) <p^2>/(rho c^2).
    let n = 1024usize;
    let mut mean_sq = 0.0;
    for k in 0..n {
        let th = TAU * k as f64 / n as f64;
        let pk = p_rms * 2.0_f64.sqrt() * th.cos();
        mean_sq += pk * pk;
    }
    mean_sq /= n as f64;
    let expected = 2.0 * mean_sq / (AIR_RHO * AIR_C * AIR_C);

    let curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let pr = 0.05 * i as f64;
            let val = nl::plane_wave_radiation_pressure(Pressure::new(pr), rho, c, 1.0)
                .map_err(lab_err)?;
            Ok((pr, val.value()))
        })
        .collect::<Result<_, LabError>>()?;
    let refl: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let r = i as f64 / 50.0;
            let val = nl::plane_wave_radiation_pressure(Pressure::new(p_rms), rho, c, r)
                .map_err(lab_err)?;
            Ok((r, val.value()))
        })
        .collect::<Result<_, LabError>>()?;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "radiation_pressure_vs_pressure",
                "p_rms (Pa)",
                "radiation pressure (Pa)",
                curve,
            ),
            Series::new(
                "radiation_pressure_vs_reflectance",
                "energy reflectance R",
                "radiation pressure (Pa)",
                refl,
            ),
        ],
        checks: vec![
            Check::relative(
                "radiation pressure vs sampled-cycle momentum flux (Pa)",
                &["PH-17-021"],
                (
                    Evidence::Analytic,
                    "numerical time average of p(t)^2 for a sinusoid, P_rad=(1+R)<p^2>/(rho c^2)",
                ),
                p_rad,
                expected,
                1e-6,
            ),
            Check::relative(
                "radiation pressure at 1 Pa rms, full reflection (Pa)",
                &["PH-17-021"],
                (
                    Evidence::Analytic,
                    "card PH-17-021 numerical example: P_rad = 2 p_rms^2/(rho0 c0^2) = 1.42e-5 Pa",
                ),
                p_rad,
                1.42e-5,
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-17-046 acoustic levitation
// ---------------------------------------------------------------------------

fn acoustic_levitation(p: &ParamSet) -> Result<LabOutput, LabError> {
    let radius = p.si_value(PARTICLE_A)?;
    let p_a = p.si_value(DRIVE_P)?;
    let rho0 = Density::new(WATER_RHO);
    let c0 = Velocity::new(WATER_C);
    let rho_p = Density::new(1050.0);
    let c_p = Velocity::new(2350.0);
    let freq = Frequency::new(1.0e6);
    let k = TAU * freq.value() / WATER_C;
    let factors = nl::gorkov_factors(rho_p, c_p, rho0, c0).map_err(lab_err)?;
    let x_max = Length::new(WATER_C / (8.0 * freq.value())); // lambda/8
    let f_max = nl::standing_wave_force(
        x_max,
        Pressure::new(p_a),
        k,
        rho0,
        c0,
        Length::new(radius),
        factors,
    )
    .map_err(lab_err)?
    .value();

    // Independent force from the central difference of the Gor'kov potential.
    let h = 1.0e-7;
    let u_plus = nl::standing_wave_potential(
        Length::new(x_max.value() + h),
        Pressure::new(p_a),
        k,
        rho0,
        c0,
        Length::new(radius),
        factors,
    )
    .map_err(lab_err)?;
    let u_minus = nl::standing_wave_potential(
        Length::new(x_max.value() - h),
        Pressure::new(p_a),
        k,
        rho0,
        c0,
        Length::new(radius),
        factors,
    )
    .map_err(lab_err)?;
    let force_fd = -(u_plus - u_minus) / (2.0 * h);

    // Weight minus buoyancy and the card's levitation ratio.
    let volume = 4.0 / 3.0 * PI * radius.powi(3);
    let weight = (rho_p.value() - WATER_RHO) * volume * 9.8;
    let lift_ratio = f_max / weight;

    let potential: Vec<(f64, f64)> = (0..=128)
        .map(|i| {
            let frac = i as f64 / 128.0;
            let x = Length::new(frac * (WATER_C / freq.value()) / 2.0);
            let u = nl::standing_wave_potential(
                x,
                Pressure::new(p_a),
                k,
                rho0,
                c0,
                Length::new(radius),
                factors,
            )
            .map_err(lab_err)?;
            Ok((x.value(), u))
        })
        .collect::<Result<_, LabError>>()?;
    let force_curve: Vec<(f64, f64)> = (0..=128)
        .map(|i| {
            let frac = i as f64 / 128.0;
            let x = Length::new(frac * (WATER_C / freq.value()) / 2.0);
            let f = nl::standing_wave_force(
                x,
                Pressure::new(p_a),
                k,
                rho0,
                c0,
                Length::new(radius),
                factors,
            )
            .map_err(lab_err)?;
            Ok((x.value(), f.value()))
        })
        .collect::<Result<_, LabError>>()?;

    // Integrate 48 particles with Stokes drag in water toward the pressure node
    // at x = lambda/4 = 3.705e-4 m inside the half-wave cell [0, lambda/2].
    let mass = rho_p.value() * volume;
    let gamma_drag = 6.0 * PI * 1.0e-3 * radius;
    let lambda = WATER_C / freq.value();
    let half_cell = 0.5 * lambda;
    let n_particles = 48usize;
    let dt = 1.0e-4_f64;
    let steps = 1800usize;
    let mut positions = Vec::with_capacity(n_particles);
    for idx in 0..n_particles {
        let mut x = (idx as f64 + 0.5) / n_particles as f64 * half_cell;
        let mut v = 0.0_f64;
        for _ in 0..steps {
            let f = nl::standing_wave_force(
                Length::new(x),
                Pressure::new(p_a),
                k,
                rho0,
                c0,
                Length::new(radius),
                factors,
            )
            .map_err(lab_err)?
            .value();
            let a = (f - gamma_drag * v) / mass;
            let half = v + 0.5 * dt * a;
            x += dt * half;
            if x < 0.0 {
                x = 0.0;
                v = 0.0;
            } else if x > half_cell {
                x = half_cell;
                v = 0.0;
            } else {
                let f2 = nl::standing_wave_force(
                    Length::new(x),
                    Pressure::new(p_a),
                    k,
                    rho0,
                    c0,
                    Length::new(radius),
                    factors,
                )
                .map_err(lab_err)?
                .value();
                let a2 = (f2 - gamma_drag * half) / mass;
                v = half + 0.5 * dt * a2;
            }
        }
        positions.push(x);
    }

    // Diagnostic image: particle density along x (columns) vs particle index (rows).
    let (w, hpx) = (128usize, 128usize);
    let mut density = vec![0.0; w * hpx];
    for (row, &x) in positions.iter().enumerate() {
        let px = (x / half_cell * w as f64) - 0.5;
        let y = (row as f64 + 0.5) / n_particles as f64 * hpx as f64;
        let iy = (y as usize).min(hpx - 1);
        for col in 0..w {
            let d = (col as f64 - px) / 1.2;
            let g = (-0.5 * d * d).exp();
            density[col + w * iy] += g;
        }
    }
    let image = LabImage::false_color(
        "particle_positions",
        "particle number density (arbitrary linear scale) after 0.18 s in a 1 MHz standing wave; x in [0, lambda/2]",
        w,
        hpx,
        &density,
        (0.0, 1.0),
    )?;
    // Read back the image column with maximum column density.
    let mut best_col = 0usize;
    let mut best = -1.0;
    for col in 0..w {
        let s: f64 = (0..hpx).map(|row| density[col + w * row]).sum();
        if s > best {
            best = s;
            best_col = col;
        }
    }
    let peak_x = (best_col as f64 + 0.5) / w as f64 * half_cell;
    let node_x = 0.25 * lambda;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("gorkov_potential", "x (m)", "U (J)", potential),
            Series::new("radiation_force", "x (m)", "F (N)", force_curve),
        ],
        checks: vec![
            Check::relative(
                "radiation force vs potential gradient (N)",
                &["PH-17-046"],
                (
                    Evidence::Invariant,
                    "central difference of U(x) from the Gor'kov potential",
                ),
                f_max,
                force_fd,
                1e-4,
            ),
            Check::relative(
                "maximum radiation force at card example (N)",
                &["PH-17-046"],
                (
                    Evidence::Analytic,
                    "card PH-17-046 numerical example: F_max = 1.70e-9 N",
                ),
                f_max,
                1.70e-9,
                0.01,
            ),
            Check::relative(
                "radiation force / net weight",
                &["PH-17-046"],
                (
                    Evidence::Analytic,
                    "card PH-17-046 numerical example: F_max / ((rho_p - rho0) V g) = 6.4",
                ),
                lift_ratio,
                6.4,
                0.02,
            ),
            Check::absolute(
                "image density peak position vs pressure node (m)",
                &["PH-17-046"],
                (
                    Evidence::Invariant,
                    "Gor'kov force vanishes at the pressure node x = lambda/4; peak read from image columns",
                ),
                peak_x,
                node_x,
                half_cell / w as f64 * 1.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-17-022 cavitation sound
// ---------------------------------------------------------------------------

fn cavitation_sound(p: &ParamSet) -> Result<LabOutput, LabError> {
    let r0 = p.si_value(CAVITATION_R)?;
    let rho = Density::new(WATER_RHO);
    let p_inf = Pressure::new(101_325.0);
    let f_m = nl::minnaert_frequency(Length::new(r0), p_inf, rho, 1.4)
        .map_err(lab_err)?
        .value();

    // Numerical Minnaert frequency: linearize the Rayleigh-Plesset equation
    // (no surface tension or viscosity so the equilibrium is exact) and integrate
    // a small perturbation.
    let fluid = nl::BubbleFluid {
        density: rho,
        ambient_pressure: p_inf,
        viscosity: 0.0,
        surface_tension: 0.0,
        vapour_pressure: Pressure::new(0.0),
        gamma: 1.4,
        gas_ref_pressure: p_inf,
        gas_ref_radius: Length::new(r0),
    };
    let period_est = 1.0 / f_m;
    let dt = period_est / 800.0;
    let mut r = r0 * 1.0001;
    let mut rdot = 0.0;
    let steps = (12.0 * period_est / dt).ceil() as usize;
    let mut prev = r - r0;
    let mut crossings = Vec::new();
    for step in 0..steps {
        nl::rp_step_rk4(&mut r, &mut rdot, &fluid, dt).map_err(lab_err)?;
        let now = r - r0;
        if prev <= 0.0 && now > 0.0 {
            let frac = -prev / (now - prev);
            crossings.push((step as f64 + frac) * dt);
        }
        prev = now;
    }
    if crossings.len() < 3 {
        return Err(LabError(
            "RP linear oscillation produced too few crossings".into(),
        ));
    }
    let measured_rp =
        (crossings.len() - 1) as f64 / (*crossings.last().unwrap_or(&crossings[0]) - crossings[0]);

    // Rayleigh collapse time: empty-bubble analytical vs numerical RP integration.
    let r_max = 50.0e-6;
    let t_c = nl::collapse_time_empty(Length::new(r_max), rho, p_inf)
        .map_err(lab_err)?
        .value();
    let t_c_num = nl::numerical_collapse_time(r_max, WATER_RHO, p_inf.value()).map_err(lab_err)?;

    // Sampled ring-down sound pressure at 1 m from the bubble (monopole).
    let fs = 96_000.0_f64;
    let sample_rate = 96_000u32;
    let d0 = 1.0e-3 * r0;
    let beta = 2.0 * 1.0e-3 / (WATER_RHO * r0 * r0);
    let omega = TAU * f_m;
    let n_samples = 4800usize;
    let mut pressure = Vec::with_capacity(n_samples);
    let p_coeff = WATER_RHO * r0 * r0 / 1.0; // r_obs = 1 m
    for i in 0..n_samples {
        let t = i as f64 / fs;
        let damp = (-beta * t).exp();
        let raw = d0 * damp * (omega * t).sin();
        // Second derivative of delta-V/(4 pi r): rho R0^2 / r * delta-R''.
        let second = -omega * omega * raw;
        pressure.push((p_coeff * second) as f32);
    }
    let audio = Audio {
        name: "minnaert_ringdown".into(),
        sample_rate,
        pressure_pa: pressure.clone(),
        full_scale_pa: 1.0,
    };
    let audio_freq = zero_crossing_frequency(&pressure, sample_rate)
        .ok_or_else(|| LabError("audio has too few zero crossings".into()))?;

    let ringdown: Vec<(f64, f64)> = (0..=400)
        .map(|i| {
            let t = i as f64 * (5.0 * period_est / 400.0);
            let damp = (-beta * t).exp();
            let raw = d0 * damp * (omega * t).sin();
            let p_t = p_coeff * (-omega * omega * raw);
            (t, p_t)
        })
        .collect();

    Ok(LabOutput {
        series: vec![Series::new(
            "ringdown_pressure",
            "time (s)",
            "pressure at 1 m (Pa)",
            ringdown,
        )],
        audio: vec![audio],
        checks: vec![
            Check::relative(
                "Minnaert frequency vs linearized RP integration (Hz)",
                &["PH-17-022"],
                (
                    Evidence::Convergence,
                    "small perturbation of Rayleigh-Plesset integrated with RK4 compared with Minnaert's formula",
                ),
                f_m,
                measured_rp,
                1e-3,
            ),
            Check::relative(
                "empty-bubble collapse time: numerical RP vs Rayleigh 0.915 formula (s)",
                &["PH-17-022"],
                (
                    Evidence::Analytic,
                    "RK4 integration of Rayleigh-Plesset collapse compared with t_c = 0.915 R sqrt(rho/p)",
                ),
                t_c_num,
                t_c,
                0.01,
            ),
            Check::relative(
                "Minnaert ring-down frequency read back from audio (Hz)",
                &["PH-17-022"],
                (
                    Evidence::Invariant,
                    "zero crossings of the emitted pressure waveform at 96 kHz",
                ),
                audio_freq,
                f_m,
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-17-047 sonoluminescence
// ---------------------------------------------------------------------------

fn blackbody_xyz(kelvin: f64) -> [f64; 3] {
    xyz_of(|nm| planck(nm, kelvin))
}

fn sonoluminescence(p: &ParamSet) -> Result<LabOutput, LabError> {
    let r_max = p.si_value(SONO_R)?;
    let gamma = p.get_f64(GAS_GAMMA)?;
    let t0 = Temperature::new(293.15);
    let compression = 10.0; // card example R_max / R = 10
    let r_min = r_max / compression;
    let t_flash = nl::adiabatic_temperature(t0, Length::new(r_max), Length::new(r_min), gamma)
        .map_err(lab_err)?
        .value();

    // Independent temperature by integrating d ln T = -3(gamma - 1) d ln R.
    let mut ln_t = t0.value().ln();
    let n = 4096usize;
    let dlnr = (r_min.ln() - r_max.ln()) / n as f64;
    for _ in 0..n {
        ln_t -= 3.0 * (gamma - 1.0) * dlnr;
    }
    let t_expected = ln_t.exp();

    // Collapse time check for a 50 um empty bubble (Rayleigh formula vs RP integration).
    let rho = Density::new(WATER_RHO);
    let p_inf = Pressure::new(101_325.0);
    let t_c = nl::collapse_time_empty(Length::new(r_max), rho, p_inf)
        .map_err(lab_err)?
        .value();
    let t_num = nl::numerical_collapse_time(r_max, WATER_RHO, p_inf.value()).map_err(lab_err)?;

    // Camera image of the flash: projected opaque bubble of radius r_min with
    // blackbody spectral radiance at T_flash.
    let (w, hpx) = (128usize, 128usize);
    let field_half = r_max / 4.0;
    let pixel_size = 2.0 * field_half / w as f64;
    let r_px = r_min / pixel_size;
    let xyz_bb = blackbody_xyz(t_flash);
    let white_y = xyz_bb[1].max(1e-300);
    let disk_xyz = xyz_bb.map(|v| v / white_y);
    let mut pixels_xyz = vec![[0.0_f64; 3]; w * hpx];
    let mut bright_count = 0usize;
    for j in 0..hpx {
        let y = (j as f64 + 0.5 - hpx as f64 / 2.0) * pixel_size;
        for i in 0..w {
            let x = (i as f64 + 0.5 - w as f64 / 2.0) * pixel_size;
            if x * x + y * y <= r_min * r_min {
                pixels_xyz[i + w * j] = disk_xyz;
                bright_count += 1;
            }
        }
    }
    let image = LabImage::from_xyz(
        "sonoluminescence_flash",
        format!(
            "blackbody flash at T = {:.0} K of a bubble compressed to R_max/10; field width {:.1} um, linear sRGB (Y = 1 white)",
            t_flash,
            (2.0 * field_half) * 1e6
        ),
        w,
        hpx,
        &pixels_xyz,
        1.0,
    )?;
    let expected_pixels = PI * r_px * r_px;

    let temp_curve: Vec<(f64, f64)> = (0..=100)
        .map(|i| {
            let frac = 0.05 + 0.95 * i as f64 / 100.0; // R/R_max from 0.05 to 1
            let r = Length::new(frac * r_max);
            let temp =
                nl::adiabatic_temperature(t0, Length::new(r_max), r, gamma).map_err(lab_err)?;
            Ok((frac, temp.value()))
        })
        .collect::<Result<_, LabError>>()?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "temperature_vs_compression",
            "R / R_max",
            "gas temperature (K)",
            temp_curve,
        )],
        checks: vec![
            Check::relative(
                "adiabatic flash temperature vs integrated entropy relation (K)",
                &["PH-17-047"],
                (
                    Evidence::Analytic,
                    "numerical integration of d ln T = -3(gamma - 1) d ln R from R_max to R_max/10",
                ),
                t_flash,
                t_expected,
                1e-6,
            ),
            Check::relative(
                "empty-bubble collapse time: RK4 RP vs Rayleigh formula (s)",
                &["PH-17-047"],
                (
                    Evidence::Analytic,
                    "Rayleigh-Plesset numerics compared with t_c = 0.915 R_max sqrt(rho/p_inf)",
                ),
                t_num,
                t_c,
                0.01,
            ),
            Check::relative(
                "bright disk area in the flash image (pixels)",
                &["PH-17-047"],
                (
                    Evidence::Invariant,
                    "count of lit pixels compared with pi (r_min / pixel_size)^2",
                ),
                bright_count as f64,
                expected_pixels,
                0.02,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-17-045 acoustic streaming
// ---------------------------------------------------------------------------

fn acoustic_streaming(p: &ParamSet) -> Result<LabOutput, LabError> {
    let u_amp = p.si_value(STREAM_U)?;
    let c = Velocity::new(AIR_C);
    let freq = 1000.0_f64;
    let omega = TAU * freq;
    let k = omega / AIR_C;
    let lambda = AIR_C / freq;
    let x_probe = 0.125 * lambda; // lambda/8
    let u_s = nl::rayleigh_streaming_velocity(Length::new(x_probe), Velocity::new(u_amp), k, c)
        .map_err(lab_err)?
        .value();

    // Independent expected value: numerical derivative of U(x) = U sin(k x)
    // plugged into u_s = -(3/(4 omega)) U dU/dx.
    let h = 1.0e-5;
    let u_plus = u_amp * (k * (x_probe + h)).sin();
    let u_minus = u_amp * (k * (x_probe - h)).sin();
    let du_dx = (u_plus - u_minus) / (2.0 * h);
    let u_mid = u_amp * (k * x_probe).sin();
    let expected = -3.0 / (4.0 * omega) * u_mid * du_dx;

    let profile: Vec<(f64, f64)> = (0..=128)
        .map(|i| {
            let x = 0.5 * lambda * i as f64 / 128.0;
            let v = nl::rayleigh_streaming_velocity(Length::new(x), Velocity::new(u_amp), k, c)
                .map_err(lab_err)?;
            Ok((x, v.value()))
        })
        .collect::<Result<_, LabError>>()?;
    let velocity_profile: Vec<(f64, f64)> = (0..=128)
        .map(|i| {
            let x = 0.5 * lambda * i as f64 / 128.0;
            (x, u_amp * (k * x).sin())
        })
        .collect();
    let scale = nl::speed_scale(Velocity::new(u_amp), c)
        .map_err(lab_err)?
        .value();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "rayleigh_streaming_velocity",
                "x (m)",
                "u_s (m s^-1)",
                profile,
            ),
            Series::new(
                "standing_wave_velocity",
                "x (m)",
                "U(x) (m s^-1)",
                velocity_profile,
            ),
        ],
        checks: vec![
            Check::relative(
                "Rayleigh streaming velocity vs -(3/(4 omega)) U dU/dx (m s^-1)",
                &["PH-17-045"],
                (
                    Evidence::Analytic,
                    "central difference of U(x) = U sin(kx) in the Rayleigh boundary-layer formula",
                ),
                u_s,
                expected,
                1e-5,
            ),
            Check::relative(
                "streaming speed scale U^2/c (m s^-1)",
                &["PH-17-045"],
                (
                    Evidence::Analytic,
                    "T0 order-of-magnitude scale u_s ~ U^2/c for a 1 m/s standing-wave amplitude",
                ),
                scale,
                u_amp * u_amp / AIR_C,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-17-028 impedance mismatch
// ---------------------------------------------------------------------------

fn impedance_mismatch(p: &ParamSet) -> Result<LabOutput, LabError> {
    let layer_d = p.si_value(LAYER_D)?;
    let air = Medium::new(Density::new(AIR_RHO), Velocity::new(AIR_C));
    let water = Medium::new(Density::new(WATER_RHO), Velocity::new(WATER_C));
    let z1 = air.impedance();
    let z2 = water.impedance();
    let coeff = nl::normal_interface(z1, z2).map_err(lab_err)?;

    // Independent intensity transmittance from the textbook formula.
    let t_formula = 4.0 * z1.value() * z2.value() / (z1.value() + z2.value()).powi(2);
    // Zero-thickness layer must reduce to the bare interface (air to the back wall).
    let z_back = crate::waves::Impedance::new(1.25e7);
    let bare_r = ((z_back.value() - z1.value()) / (z_back.value() + z1.value())).powi(2);
    let zero_layer = nl::single_layer_reflectance(
        z1,
        crate::waves::Impedance::new(water.impedance().value()),
        z_back,
        0.0,
    )
    .map_err(lab_err)?
    .value();

    // Oblique reflectance curve from the existing transfer-matrix model.
    let angle_curve: Vec<(f64, f64)> = (0..=90)
        .map(|i| {
            let s = i as f64 / 90.0;
            let r =
                oblique_interface_reflection(air, water, echo_core::units::Dimensionless::new(s));
            (s, r.abs2())
        })
        .collect();

    // Thin water film of thickness d on a glass-like wall: interference curve.
    let z_layer = water.impedance();
    let layer_curve: Vec<(f64, f64)> = (0..=160)
        .map(|i| {
            let f = 100.0 + 1900.0 * i as f64 / 160.0;
            let kd = TAU * f * layer_d / WATER_C;
            let r = nl::single_layer_reflectance(z1, z_layer, z_back, kd).map_err(lab_err)?;
            Ok((f, r.value()))
        })
        .collect::<Result<_, LabError>>()?;

    // Existing transfer matrix at normal incidence for the same single interface:
    let resp = normal_incidence(air, &[], water, Frequency::new(1000.0));
    let transfer_r2 = resp.reflection.abs2();

    // Thin-layer curve also via transfer matrix as an independent method at one point.
    let f_check = 1000.0_f64;
    let film = Layer {
        medium: water,
        thickness: Length::new(layer_d),
    };
    let glass = Medium::new(Density::new(2500.0), Velocity::new(5000.0));
    let resp_layer = normal_incidence(air, &[film], glass, Frequency::new(f_check));
    let layer_transfer_r2 = resp_layer.reflection.abs2();
    let layer_airy_r2 = nl::single_layer_reflectance(
        z1,
        water.impedance(),
        glass.impedance(),
        TAU * f_check * layer_d / WATER_C,
    )
    .map_err(lab_err)?
    .value();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "interface_reflectance_vs_sin_theta",
                "sin(theta_i)",
                "intensity reflectance |r|^2",
                angle_curve,
            ),
            Series::new(
                "thin_layer_reflectance_vs_frequency",
                "frequency (Hz)",
                "intensity reflectance |r|^2",
                layer_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "air-to-water pressure reflection coefficient r_p",
                &["PH-17-028"],
                (
                    Evidence::Analytic,
                    "card PH-17-028 numerical example r_p = 0.999444 for Z1 = 411.6, Z2 = 1.479e6",
                ),
                coeff.pressure_reflection,
                0.999_444,
                1e-4,
            ),
            Check::absolute(
                "energy conservation R_I + T_I",
                &["PH-17-028"],
                (
                    Evidence::Invariant,
                    "R_I = r_p^2 and T_I = 4 Z1 Z2/(Z1+Z2)^2 must sum to one",
                ),
                coeff.energy_reflectance + coeff.energy_transmittance,
                1.0,
                1e-12,
            ),
            Check::relative(
                "transmittance T_I vs textbook formula",
                &["PH-17-028"],
                (
                    Evidence::Analytic,
                    "4 Z1 Z2/(Z1+Z2)^2 computed independently of the model result",
                ),
                coeff.energy_transmittance,
                t_formula,
                1e-12,
            ),
            Check::absolute(
                "zero-thickness layer reflectance equals bare interface",
                &["PH-17-028"],
                (
                    Evidence::Invariant,
                    "Airy layer formula with k d = 0 must reduce to the bare interface",
                ),
                zero_layer,
                bare_r,
                1e-12,
            ),
            Check::relative(
                "normal-incidence transfer matrix reflectance vs interface formula",
                &["PH-17-028"],
                (
                    Evidence::Convergence,
                    "existing transfer-matrix solver with no layers compared with the interface r_p^2",
                ),
                transfer_r2,
                coeff.energy_reflectance,
                1e-10,
            ),
            Check::relative(
                "thin-film Airy reflectance vs transfer matrix at 1 kHz",
                &["PH-17-028"],
                (
                    Evidence::Convergence,
                    "independent Airy series sum vs 2x2 layer transfer matrix",
                ),
                layer_airy_r2,
                layer_transfer_r2,
                1e-10,
            ),
        ],
        ..LabOutput::default()
    })
}
