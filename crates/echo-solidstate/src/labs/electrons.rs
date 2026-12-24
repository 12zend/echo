//! Labs of T-0404: bands and gaps, doping, excitons and quantum dots, ferroelectrics, correlated
//! electrons, topological chains and polarons.

use core::f64::consts::PI;

use echo_lab::color::{false_color, xyz_of};
use echo_lab::quick::{
    analytic, converged, curve, invariant, log_slope, luminance, map, measured, sunlit,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::electrons::{band, correlated, exciton, ferro, polaron, topological};

const HBAR: f64 = 1.054_571_817e-34;
const M_E: f64 = 9.109_383_713_9e-31;
const EPS_0: f64 = 8.854_187_818_8e-12;
const A_0: f64 = 5.291_772_105e-11;

struct Units {
    q: f64,
    h: f64,
    c: f64,
    kb_ev: f64,
}

fn units(p: &ParamSet) -> Result<Units, LabError> {
    let q = p.si_value("const.e")?;
    Ok(Units {
        q,
        h: p.si_value("const.h")?,
        c: p.si_value("const.c")?,
        kb_ev: p.si_value("const.k_B")? / q,
    })
}

fn bands(p: &ParamSet) -> Result<LabOutput, LabError> {
    const B: &[&str] = &["PH-22-003"];
    const G: &[&str] = &["PH-22-004"];
    let u = units(p)?;
    let t = p.si_value("solidstate.electrons.hopping")? / u.q;
    let gap0 = p.si_value("solidstate.electrons.silicon_gap0")? / u.q;
    let a = 2.5e-10;
    let n = 40;
    let mut levels = band::open_chain_eigenvalues(n, t).map_err(lab_err)?;
    levels.sort_by(f64::total_cmp);
    let mut worst = 0.0_f64;
    for (j, e) in levels.iter().enumerate() {
        let k = PI * (j + 1) as f64 / (n + 1) as f64;
        worst = worst.max((e + 2.0 * t * k.cos()).abs());
    }
    let mass = band::effective_mass_ratio(1.0e6, a, t, HBAR, M_E, u.q).map_err(lab_err)?;
    let gap = |temp: f64| band::varshni_gap(temp, gap0, 4.73e-4, 636.0, 1.0).unwrap_or(f64::NAN);
    let edge = band::gap_wavelength_m(gap(300.0), u.h, u.c, u.q).map_err(lab_err)?;

    // Thin plates of direct-gap semiconductors in transmitted sunlight, gap 1.5 to 3.5 eV from
    // left to right: light above the gap is absorbed as sqrt(E - Eg).
    let gap_at = |x: f64| 1.5 + 2.0 * x;
    let hc_ev_nm = u.h * u.c / u.q * 1.0e9;
    let image = sunlit(
        "semiconductor_plates",
        "直接遷移型半導体の薄板（厚さ 2 µm）を透かした日光の色。左から右へギャップ 1.5–3.5 eV",
        (128, 128),
        128,
        |x, _| ((x * 128.0) as usize).min(127),
        |m, nm| {
            let excess = hc_ev_nm / nm - gap_at((m as f64 + 0.5) / 128.0);
            // alpha = 5e6 m^-1 per sqrt(eV), the order of GaAs and CdS (unverified).
            (-5.0e6 * excess.max(0.0).sqrt() * 2.0e-6).exp()
        },
    )?;
    let row: Vec<f64> = (0..128).map(|c| luminance(image.pixels[c])).collect();
    let half = row.iter().position(|l| *l > 0.5).unwrap_or(0);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve("dispersion", "k a (rad)", "E (eV)", (-PI, PI, 120), |ka| {
                band::tight_binding_1d(ka / a, a, t, 0.0).unwrap_or(f64::NAN)
            }),
            curve("silicon_gap", "T (K)", "Eg (eV)", (1.0, 600.0, 100), gap),
        ],
        checks: vec![
            converged(
                "largest error of the levels of a 40-site chain over t (1)",
                B,
                "diagonalized Hamiltonian against -2 t cos(pi j / (n + 1)), standing waves of the chain",
                worst / t,
                0.0,
                1e-9,
            ),
            analytic(
                "effective mass at the band bottom (m_e)",
                B,
                "hbar^2 / (2 t a^2), curvature of the parabola at k = 0",
                mass,
                HBAR * HBAR / (2.0 * t * u.q * a * a * M_E),
                1e-3,
            ),
            measured(
                "gap of silicon at 300 K (eV)",
                G,
                "1.12 eV, room-temperature absorption edge of silicon (Sze and Ng; unverified)",
                gap(300.0),
                1.12,
                0.01,
            ),
            measured(
                "absorption edge of silicon (nm)",
                G,
                "silicon becomes transparent beyond about 1.1 um (unverified)",
                edge * 1e9,
                1107.0,
                15.0,
            ),
            converged(
                "gap where the plate passes half of the light, from the image (eV)",
                G,
                "photon energy at the luminous centroid of sunlight, 560 nm",
                gap_at((half as f64 + 0.5) / 128.0),
                hc_ev_nm / 560.0,
                0.08,
            ),
        ],
        ..LabOutput::default()
    })
}

fn doping(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-22-005"];
    let u = units(p)?;
    let kb = u.kb_ev * u.q;
    let donors = p.si_value("solidstate.electrons.donor_density")?;
    let gap0 = p.si_value("solidstate.electrons.silicon_gap0")? / u.q;
    let gap = |t: f64| band::varshni_gap(t, gap0, 4.73e-4, 636.0, 1.0).unwrap_or(f64::NAN);
    let dos = |n: f64, t: f64| band::effective_dos(n, t, 300.0).unwrap_or(f64::NAN);
    let carriers = |t: f64, nd: f64| -> Result<(f64, f64, f64), LabError> {
        let (n, h, ionized, _) = band::equilibrium_carriers(
            dos(2.86e25, t),
            dos(3.10e25, t),
            gap(t) * u.q,
            0.045 * u.q,
            0.045 * u.q,
            nd,
            0.0,
            t,
            kb,
        )
        .map_err(lab_err)?;
        Ok((n, h, ionized))
    };
    let intrinsic = |t: f64| {
        band::intrinsic_density(dos(2.86e25, t), dos(3.10e25, t), gap(t), t, u.kb_ev)
            .map_err(lab_err)
    };
    let (n, h, ionized) = carriers(300.0, donors)?;
    let ni = intrinsic(300.0)?;
    // Freeze-out: at low temperature the density falls as exp(-E_d / 2 k T).
    let (t1, t2) = (28.0, 24.0);
    let (n1, n2) = (carriers(t1, 1.0e23)?.0, carriers(t2, 1.0e23)?.0);
    let slope = ((n1 / n2).ln() - 0.75 * (t1 / t2).ln()) / (1.0 / t2 - 1.0 / t1) * u.kb_ev;
    let mut points = Vec::new();
    for i in 0..=100 {
        let x = 1.0 + 0.2 * f64::from(i);
        points.push((x, carriers(1000.0 / x, donors)?.0.max(1.0).log10()));
    }
    Ok(LabOutput {
        series: vec![Series::new(
            "carrier_density",
            "1000 / T (1/K)",
            "log10 of the electron density (m^-3)",
            points,
        )],
        checks: vec![
            measured(
                "intrinsic carrier density of silicon at 300 K (1e16 m^-3)",
                D,
                "1.0e10 cm^-3 (Green 1990; Altermatt 2003 gives 0.97e10; unverified)",
                ni / 1e16,
                1.0,
                0.12,
            ),
            analytic(
                "mass action n p / n_i^2 (1)",
                D,
                "equilibrium of pair generation and recombination, any doping",
                n * h / (ni * ni),
                1.0,
                1e-6,
            ),
            invariant(
                "charge neutrality (n - p - N_D+) / N_D (1)",
                D,
                "charge neutrality",
                (n - h - ionized * donors) / donors,
                0.0,
                1e-6,
            ),
            analytic(
                "activation energy of the freeze-out (eV)",
                D,
                "n ~ (N_c N_D)^(1/2) exp(-E_d / 2kT) without compensation, E_d = 45 meV",
                slope,
                0.0225,
                0.02,
            ),
        ],
        ..LabOutput::default()
    })
}

fn dots(p: &ParamSet) -> Result<LabOutput, LabError> {
    const X: &[&str] = &["PH-22-008"];
    const Q: &[&str] = &["PH-22-009"];
    let u = units(p)?;
    let eps = p.si_value("solidstate.electrons.exciton_permittivity")?;
    let bulk = p.si_value("solidstate.electrons.dot_bulk_gap")? / u.q;
    let binding = exciton::exciton_binding_ev(eps, 0.058, 13.605_693, 1.0).map_err(lab_err)?;
    let radius = exciton::exciton_radius(eps, 0.058, A_0).map_err(lab_err)?;
    let numeric = exciton::hydrogen_1s_energy_numeric(18.0, 4000).map_err(lab_err)?;
    let gap_of = |r: f64| {
        exciton::brus_gap_ev(bulk, r, 0.13, 0.45, 10.6, HBAR, M_E, u.q, EPS_0).map_err(lab_err)
    };
    let hc_ev_nm = u.h * u.c / u.q * 1.0e9;
    // Vials of CdSe dots under ultraviolet light, radius 1.6 to 4 nm, emission line of 30 nm FWHM.
    let mut row = Vec::with_capacity(128);
    for c in 0..128 {
        let r = 1.6e-9 + 2.4e-9 * f64::from(c) / 127.0;
        let peak = hc_ev_nm / gap_of(r)?;
        let xyz = xyz_of(|nm| (-4.0 * 2.0_f64.ln() * ((nm - peak) / 30.0).powi(2)).exp());
        row.push(xyz);
    }
    let white = row.iter().map(|c| c[1]).fold(0.0, f64::max);
    let image = LabImage::from_xyz(
        "quantum_dot_vials",
        "紫外線で光る CdSe 量子ドット（左から右へ半径 1.6–4 nm、発光の半値幅 30 nm、線の強さは一定）",
        128,
        128,
        &row.repeat(128),
        white,
    )?;
    let green = (0..128)
        .max_by(|a, b| {
            let g = |c: usize| {
                let px = image.pixels[c];
                px[1] - px[0].max(px[2])
            };
            g(*a).total_cmp(&g(*b))
        })
        .unwrap_or(0);
    let green_nm = hc_ev_nm / gap_of(1.6e-9 + 2.4e-9 * green as f64 / 127.0)?;
    let shift = |r: f64| -> Result<(f64, f64), LabError> {
        let (kinetic, _) =
            exciton::brus_terms_j(r, 0.13, 0.45, 10.6, HBAR, M_E, u.q, EPS_0).map_err(lab_err)?;
        Ok((r, kinetic))
    };
    let exponent = log_slope(&[shift(2.0e-9)?, shift(4.0e-9)?]);
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "dot_emission",
                "radius (nm)",
                "emission wavelength (nm)",
                (1.6, 5.0, 60),
                |r| gap_of(r * 1e-9).map_or(f64::NAN, |e| hc_ev_nm / e),
            ),
            curve(
                "exciton_levels",
                "n",
                "level below the gap (meV)",
                (1.0, 6.0, 5),
                |n| {
                    exciton::exciton_level(0.0, binding, n.round() as u32).unwrap_or(f64::NAN) * 1e3
                },
            ),
        ],
        checks: vec![
            converged(
                "ground state of the hydrogen-like pair by shooting (Ha)",
                X,
                "exact value -1/2 of the 1s state",
                numeric,
                -0.5,
                1e-4,
            ),
            measured(
                "exciton binding energy of GaAs (meV)",
                X,
                "4.2 meV from absorption spectra (Sell 1972; unverified)",
                binding * 1e3,
                4.2,
                0.8,
            ),
            analytic(
                "binding energy times radius over the Coulomb constant (1)",
                X,
                "virial theorem: E_b = e^2 / (8 pi eps r)",
                binding * u.q * radius * 8.0 * PI * EPS_0 * eps / (u.q * u.q),
                1.0,
                1e-4,
            ),
            analytic(
                "exponent of the confinement energy with the radius (1)",
                Q,
                "ground state pi^2 hbar^2 / (2 m R^2) of the spherical well",
                exponent,
                -2.0,
                1e-9,
            ),
            measured(
                "emission of CdSe dots of 2.8 nm radius (nm)",
                Q,
                "about 620 nm for 5.5 nm diameter (sizing curves, Yu 2003; unverified); the effective-mass formula overestimates the shift by 0.1-0.15 eV",
                hc_ev_nm / gap_of(2.8e-9)?,
                620.0,
                45.0,
            ),
            converged(
                "wavelength of the greenest vial, from the image (nm)",
                Q,
                "the sRGB green primary has its dominant wavelength near 549 nm; the line is 30 nm wide",
                green_nm,
                540.0,
                20.0,
            ),
        ],
        warnings: vec!["Brus の式は半径 2 nm 未満でずれを過大に見積もる".into()],
        ..LabOutput::default()
    })
}

fn ferroelectric(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-22-010"];
    let curie = p.si_value("solidstate.electrons.curie_constant")?;
    let t0 = p.si_value("solidstate.electrons.curie_weiss_temperature")?;
    let temp = 293.0;
    let alpha = ferro::landau_alpha(curie, EPS_0).map_err(lab_err)?;
    let beta = ferro::landau_beta(alpha, t0, temp, 0.26).map_err(lab_err)?;
    let ps = |t: f64| ferro::spontaneous_polarization(t, t0, alpha, beta).unwrap_or(f64::NAN);
    // Coercive field of the uniform state: smallest field that reverses it within the run.
    let mobility = 1.0 / (4.0 * alpha * (t0 - temp)); // relaxation time 1 (arbitrary clock)
    let end = |field: f64| -> Result<f64, LabError> {
        let path = ferro::switching_trajectory(temp, t0, alpha, beta, mobility, field, 400.0, 8000)
            .map_err(lab_err)?;
        Ok(path.last().map_or(f64::NAN, |x| x.1))
    };
    let a = alpha * (t0 - temp);
    let exact = 4.0 / 3.0 * a * (a / (6.0 * beta)).sqrt();
    let (mut lo, mut hi) = (0.0, 3.0 * exact);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if end(mid)? > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    // Static loop: the branch follows the local minimum until it disappears.
    let mut loop_points = Vec::new();
    let mut pol = -ps(temp);
    for i in 0..=400 {
        let phase = f64::from(i) / 400.0;
        let field = 1.6 * exact * (2.0 * PI * phase).sin();
        for _ in 0..400 {
            let force = 2.0 * a * pol - 4.0 * beta * pol.powi(3) + field;
            pol += 0.1 * force / (4.0 * a);
        }
        if i >= 20 {
            loop_points.push((field, pol));
        }
    }
    let eps = |t: f64| ferro::paraelectric_permittivity(t, t0, alpha, EPS_0).unwrap_or(f64::NAN);
    Ok(LabOutput {
        series: vec![
            Series::new(
                "hysteresis",
                "electric field (V/m)",
                "polarization (C/m^2)",
                loop_points,
            ),
            curve(
                "spontaneous_polarization",
                "T (K)",
                "P_s (C/m^2)",
                (t0 - 200.0, t0 + 20.0, 110),
                ps,
            ),
        ],
        checks: vec![
            analytic(
                "coercive field of the uniform switch (V/m)",
                F,
                "(4/3) A sqrt(A / 6 beta), A = alpha (T0 - T): vanishing of the local minimum",
                0.5 * (lo + hi),
                exact,
                0.01,
            ),
            analytic(
                "relaxed polarization without field over P_s (1)",
                F,
                "minimum of the Landau energy, reached by the relaxation run",
                -end(0.0)? / ps(temp),
                1.0,
                1e-9,
            ),
            analytic(
                "critical exponent of the polarization (1)",
                F,
                "mean-field exponent 1/2",
                log_slope(&[(1.0, ps(t0 - 1.0)), (4.0, ps(t0 - 4.0))]),
                0.5,
                1e-9,
            ),
            measured(
                "permittivity of BaTiO3 100 K above the Curie-Weiss temperature (1)",
                F,
                "Curie-Weiss with C = 1.5e5 K gives 1500; measured curves are near 1.5e3 (unverified)",
                eps(t0 + 100.0),
                1500.0,
                150.0,
            ),
        ],
        warnings: vec!["一様な反転の抗電場は、分域を通る実際の抗電場より 1 桁以上大きい".into()],
        ..LabOutput::default()
    })
}

fn correlated_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-22-011"];
    const K: &[&str] = &["PH-22-012"];
    const C: &[&str] = &["PH-22-013"];
    let u = units(p)?;
    let mott = p.si_value("solidstate.electrons.mott_constant")?;
    let jn = p.si_value("solidstate.electrons.kondo_coupling")?;
    let tc = p.si_value("solidstate.electrons.cdw_temperature")?;
    // Donors in silicon: effective radius from eps = 11.7 and the binding of phosphorus.
    let radius =
        correlated::effective_bohr_radius(11.7, 0.26, HBAR, M_E, u.q, EPS_0).map_err(lab_err)?;
    let critical = |c: f64| correlated::mott_critical_density(radius, c).map_err(lab_err);
    let exact = correlated::two_site_hubbard_analytic(4.0, 1.0).map_err(lab_err)?;
    let diagonal = correlated::two_site_hubbard_numeric(4.0, 1.0).map_err(lab_err)?;

    let (rho0, width, phonon) = (1.0e-9, 5.0, 1.0e-16);
    let rho = |t: f64| {
        correlated::kondo_with_phonon(t, rho0, jn, width, u.kb_ev, phonon).unwrap_or(f64::NAN)
    };
    let mut lowest = 1.0;
    let mut t = 1.0;
    while t < 80.0 {
        if rho(t) < rho(lowest) {
            lowest = t;
        }
        t += 0.01;
    }
    let ratio = 2.0 * correlated::bcs_gap_zero(0.02, 0.2).map_err(lab_err)?
        / correlated::bcs_tc_kb_ev(0.02, 0.2).map_err(lab_err)?;
    let amplitude = |t: f64| correlated::landau_amplitude(t, tc, 1.0 / tc, 0.5).unwrap_or(0.0);
    // Charge of the wave over the chain (horizontal, five periods) and temperature (vertical).
    let image = map(
        "charge_density_wave",
        "電荷密度 n/n0（0.7–1.3）。横は鎖に沿う位置（5 周期）、縦は温度 0.02–1.2 T_CDW（上が高温）",
        (128, 128),
        (0.7, 1.3),
        |x, y| {
            let a = 0.25 * amplitude(tc * (0.02 + 1.18 * y));
            correlated::cdw_density(x, 1.0, 10.0 * PI, a, 0.0).unwrap_or(f64::NAN)
        },
    )?;
    let warm = image.pixels[2 * 128];
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "kondo_minimum",
                "T (K)",
                "resistivity (ohm m)",
                (1.0, 60.0, 120),
                rho,
            ),
            curve(
                "quasiparticle_weight",
                "U / U_c",
                "Z (1)",
                (0.0, 1.0, 50),
                |x| correlated::brinkman_rice_z(x, 1.0).unwrap_or(0.0),
            ),
            curve(
                "mott_density",
                "criterion constant",
                "critical density (m^-3)",
                (0.8 * mott, 1.2 * mott, 20),
                |c| critical(c).unwrap_or(f64::NAN),
            ),
            curve(
                "cdw_amplitude",
                "T (K)",
                "order parameter (1)",
                (0.02 * tc, 1.2 * tc, 80),
                amplitude,
            ),
        ],
        checks: vec![
            converged(
                "ground state of the two-site Hubbard model, U = 4 t (t)",
                M,
                "diagonalization against U/2 - sqrt(U^2/4 + 4 t^2) = 2 - sqrt(8)",
                diagonal,
                2.0 - 8.0_f64.sqrt(),
                1e-9,
            ),
            invariant(
                "closed form against diagonalization (t)",
                M,
                "same Hamiltonian",
                exact - diagonal,
                0.0,
                1e-9,
            ),
            measured(
                "critical donor density of Si:P (1e24 m^-3)",
                M,
                "3.7e18 cm^-3 (Rosenbaum 1983; unverified); with the band mass the criterion is good to a factor of three",
                critical(mott)? / 1e24,
                3.7,
                2.5,
            ),
            analytic(
                "temperature of the resistance minimum (K)",
                K,
                "(2 J N rho0 / 5 a)^(1/5) from d rho / dT = 0 of the log and the T^5 term",
                lowest,
                (2.0 * jn * rho0 / (5.0 * phonon)).powf(0.2),
                1e-3,
            ),
            analytic(
                "gap ratio 2 Delta / k Tc in weak coupling (1)",
                C,
                "2 pi exp(-gamma) = 3.528",
                ratio,
                3.528,
                0.02,
            ),
            invariant(
                "charge modulation above T_CDW, from the image (1)",
                C,
                "uniform charge maps to the middle of the colour range",
                (0..3)
                    .map(|c| f64::from((warm[c] - false_color(0.5)[c]).abs()))
                    .fold(0.0, f64::max),
                0.0,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn topological_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-22-014"];
    let ratio = p.si_value("solidstate.electrons.ssh_ratio")?;
    let sites = 40;
    let in_gap = |r: f64| -> Result<f64, LabError> {
        let e = topological::ssh_finite_chain_energies(sites, r, 1.0).map_err(lab_err)?;
        Ok(e.iter().filter(|e| e.abs() < 0.5 * (1.0 - r).abs()).count() as f64)
    };
    let winding = |r: f64| topological::ssh_winding_numeric(r, 1.0).map_err(lab_err);
    let mut points = Vec::new();
    let mut levels = topological::ssh_finite_chain_energies(sites, ratio, 1.0).map_err(lab_err)?;
    levels.sort_by(f64::total_cmp);
    for (i, e) in levels.iter().enumerate() {
        points.push((i as f64, *e));
    }
    let vf = 5.0e5;
    let berry = topological::dirac_berry_phase_numeric(1.0e8, 400).map_err(lab_err)?;
    let bulk_edge = topological::ssh_bloch(PI, 0.5, 1.0).map_err(lab_err)?;
    Ok(LabOutput {
        images: vec![map(
            "dirac_cone",
            "表面ディラック錐のエネルギー |E|（0–0.3 eV）、波数 ±1 nm^-1、v_F = 5e5 m/s",
            (128, 128),
            (0.0, 0.3),
            |x, y| {
                topological::dirac_energies((x - 0.5) * 1.4e9, (y - 0.5) * 1.4e9, HBAR, vf)
                    .map_or(f64::NAN, |e| e.0.abs().max(e.1.abs()) / 1.602_176_634e-19)
            },
        )?],
        series: vec![Series::new(
            "ssh_levels",
            "level",
            "energy over the intercell hopping (1)",
            points,
        )],
        checks: vec![
            analytic(
                "edge states of the open chain, t1/t2 = 0.5 (1)",
                T,
                "bulk-boundary correspondence: winding 1 gives one zero mode per end",
                in_gap(0.5)?,
                2.0 * f64::from(winding(0.5)?.abs()),
                1e-12,
            ),
            invariant(
                "edge states of the trivial chain, t1/t2 = 2 (1)",
                T,
                "winding 0 leaves the gap empty",
                in_gap(2.0)? + f64::from(winding(2.0)?.abs()),
                0.0,
                0.0,
            ),
            analytic(
                "Berry phase around the Dirac point (rad, modulo 2 pi)",
                T,
                "half the solid angle of the spin that turns once in the plane",
                berry.rem_euclid(2.0 * PI),
                PI,
                1e-3,
            ),
            analytic(
                "gap of the bulk chain at the zone boundary (t2)",
                T,
                "2 |t2 - t1|",
                2.0 * bulk_edge.0.hypot(bulk_edge.1),
                1.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn polaron_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-22-017"];
    let u = units(p)?;
    let omega = p.si_value("solidstate.electrons.lo_phonon_energy")? / u.q;
    let alpha = |w: f64| {
        polaron::frohlich_alpha(w, 10.9, 12.9, u.q, EPS_0, HBAR, M_E).unwrap_or(f64::NAN)
            * 0.067_f64.sqrt()
    };
    let shift = polaron::holstein_single_site_energy_numeric(1.0, 0.8, 40).map_err(lab_err)?;
    Ok(LabOutput {
        series: vec![
            curve(
                "coupling",
                "phonon energy (meV)",
                "Froehlich coupling of GaAs electrons (1)",
                (0.5 * omega * 1e3, 2.0 * omega * 1e3, 40),
                |w| alpha(w * 1e-3),
            ),
            curve(
                "mass",
                "coupling (1)",
                "polaron mass over band mass (1)",
                (0.01, 1.0, 40),
                |a| polaron::polaron_mass_ratio(a).unwrap_or(f64::NAN),
            ),
        ],
        checks: vec![
            converged(
                "energy of an electron on one vibrating site (phonon quantum)",
                T,
                "exact shift -g^2/omega of the displaced oscillator, g = 0.8",
                shift,
                -0.64,
                1e-6,
            ),
            measured(
                "Froehlich coupling of GaAs (1)",
                T,
                "0.068 (cyclotron resonance and tables; unverified)",
                alpha(0.036),
                0.068,
                0.012,
            ),
            analytic(
                "slope of the polaron mass at weak coupling (1)",
                T,
                "second-order perturbation theory: 1/6",
                (polaron::polaron_mass_ratio(1e-4).map_err(lab_err)? - 1.0) / 1e-4,
                1.0 / 6.0,
                1e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    let lab = |id, title, terms, params, run| Lab {
        id,
        title,
        terms,
        params,
        run,
    };
    vec![
        lab(
            "solidstate.bands",
            "バンドとギャップ、半導体の薄板の色",
            &["PH-22-003", "PH-22-004"],
            &[
                "solidstate.electrons.hopping",
                "solidstate.electrons.silicon_gap0",
            ],
            bands,
        ),
        lab(
            "solidstate.doping",
            "ドープしたシリコンのキャリア",
            &["PH-22-005"],
            &[
                "solidstate.electrons.donor_density",
                "solidstate.electrons.silicon_gap0",
            ],
            doping,
        ),
        lab(
            "solidstate.quantum_dots",
            "励起子と量子ドットの発光色",
            &["PH-22-008", "PH-22-009"],
            &[
                "solidstate.electrons.exciton_permittivity",
                "solidstate.electrons.dot_bulk_gap",
            ],
            dots,
        ),
        lab(
            "solidstate.ferroelectric",
            "強誘電体の自発分極と履歴",
            &["PH-22-010"],
            &[
                "solidstate.electrons.curie_constant",
                "solidstate.electrons.curie_weiss_temperature",
            ],
            ferroelectric,
        ),
        lab(
            "solidstate.correlated",
            "モット転移、近藤効果、電荷密度波",
            &["PH-22-011", "PH-22-012", "PH-22-013"],
            &[
                "solidstate.electrons.mott_constant",
                "solidstate.electrons.kondo_coupling",
                "solidstate.electrons.cdw_temperature",
            ],
            correlated_lab,
        ),
        lab(
            "solidstate.topological",
            "SSH 鎖の端状態と表面のディラック錐",
            &["PH-22-014"],
            &["solidstate.electrons.ssh_ratio"],
            topological_lab,
        ),
        lab(
            "solidstate.polaron",
            "ポーラロン",
            &["PH-22-017"],
            &["solidstate.electrons.lo_phonon_energy"],
            polaron_lab,
        ),
    ]
}
