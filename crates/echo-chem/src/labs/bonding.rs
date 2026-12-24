//! Phenomenon labs of T-0364: chemical bonding, intermolecular forces, solvation,
//! polymorphism, isotope effect and chirality (ADR-0008).
//!
//! Terms: PH-11-001, PH-11-002, PH-11-003, PH-11-004, PH-11-005, PH-11-006, PH-11-017,
//! PH-11-057, PH-11-058, PH-11-060

use std::f64::consts::{PI, TAU};

use echo_core::units::{
    Density, Dimensionless, Energy, InverseLength, Length, Mass, Temperature, Time, Volume,
};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::bonding::chirality::{
    Handedness, SODIUM_D_WAVELENGTH, biot_rotation, rotation_of, rotatory_dispersion,
    specific_rotation_from_legacy,
};
use crate::bonding::hydrogen_bond::HydrogenBond;
use crate::bonding::ionic::{RockSalt, madelung_nacl_evjen};
use crate::bonding::isotope::{kinetic_ratio_partition, kinetic_ratio_simple};
use crate::bonding::lennard_jones::LennardJones;
use crate::bonding::metal::{COPPER_COHESIVE_ENERGY, COPPER_LATTICE_CONSTANT, FccMetal};
use crate::bonding::molecular_orbital::{
    BOHR_RADIUS, HARTREE_ENERGY, h2_plus_bonding_density, h2_plus_energies, huckel_ring_levels,
    hydrogen_1s_overlap,
};
use crate::bonding::morse::MorseBond;
use crate::bonding::polymorph::{
    critical_radius, crossed_polariser_transmission, crystal_moles, free_energy_difference,
    grow_crystal, nucleation_barrier, nucleus_free_energy, transition_temperature,
};
use crate::bonding::solvation::{BornSolvation, SODIUM_HYDRATION_ENTHALPY};
use crate::bonding::{
    ATOMIC_MASS_UNIT, AVOGADRO, BOLTZMANN, ELEMENTARY_CHARGE, LIGHT_SPEED, MolarConcentration,
    MolarEnergy, MolarEntropy, PLANCK, SpecificRotation, SurfaceTension, VACUUM_PERMITTIVITY,
    molar_to_molecular, molecular_to_kj_per_mol,
};

/// Terms shared by the molecular-orbital lab.
const MO_TERMS: &[&str] = &["PH-11-001", "PH-11-002"];
/// Term of the covalent Morse lab.
const COVALENT_TERMS: &[&str] = &["PH-11-002"];
/// Term of the ionic lattice lab.
const IONIC_TERMS: &[&str] = &["PH-11-003"];
/// Term of the metallic bond lab.
const METAL_TERMS: &[&str] = &["PH-11-004"];
/// Term of the hydrogen bond lab.
const HBOND_TERMS: &[&str] = &["PH-11-005"];
/// Term of the van der Waals lab.
const VDW_TERMS: &[&str] = &["PH-11-006"];
/// Term of the solvation lab.
const SOLVATION_TERMS: &[&str] = &["PH-11-017"];
/// Term of the polymorphism lab.
const POLYMORPH_TERMS: &[&str] = &["PH-11-057"];
/// Term of the isotope lab.
const ISOTOPE_TERMS: &[&str] = &["PH-11-058"];
/// Term of the chirality lab.
const CHIRAL_TERMS: &[&str] = &["PH-11-060"];

/// Returns the labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "chem.molecular_orbitals",
            title: "分子軌道（H2+ の LCAO とベンゼンのヒュッケル軌道）",
            terms: MO_TERMS,
            params: &["chem.bond.h2_separation"],
            run: molecular_orbitals,
        },
        Lab {
            id: "chem.covalent_bond",
            title: "共有結合（H2 のモース振動）",
            terms: COVALENT_TERMS,
            params: &[
                "chem.bond.h2_well_depth",
                "chem.bond.h2_equilibrium",
                "chem.bond.h2_wavenumber",
                "chem.bond.energy_scale",
            ],
            run: covalent_bond,
        },
        Lab {
            id: "chem.ionic_lattice",
            title: "イオン結合（NaCl のマーデルング和と Born–Landé 格子エネルギー）",
            terms: IONIC_TERMS,
            params: &["chem.ionic.nearest_neighbor", "chem.ionic.born_exponent"],
            run: ionic_lattice,
        },
        Lab {
            id: "chem.metallic_bond",
            title: "金属結合（銅の fcc 凝集エネルギー）",
            terms: METAL_TERMS,
            params: &["chem.metal.nearest_neighbor", "chem.bond.energy_scale"],
            run: metallic_bond,
        },
        Lab {
            id: "chem.vdw_pair",
            title: "ファンデルワールス力（Ar の Lennard-Jones ポテンシャル）",
            terms: VDW_TERMS,
            params: &[
                "chem.vdw.epsilon",
                "chem.vdw.sigma",
                "chem.vdw.epsilon_scale",
            ],
            run: vdw_pair,
        },
        Lab {
            id: "chem.hydrogen_bond",
            title: "水素結合（水の方向性モース井戸）",
            terms: HBOND_TERMS,
            params: &[
                "chem.hbond.energy",
                "chem.hbond.distance",
                "chem.hbond.wavenumber",
                "chem.hbond.energy_scale",
            ],
            run: hydrogen_bond,
        },
        Lab {
            id: "chem.solvation",
            title: "溶媒和（Born の連続誘電体モデル）",
            terms: SOLVATION_TERMS,
            params: &[
                "chem.solvation.dielectric",
                "chem.solvation.ion_radius",
                "chem.solvation.dielectric_scale",
            ],
            run: solvation,
        },
        Lab {
            id: "chem.polymorphism",
            title: "結晶多形（転移温度・古典核生成・複屈折）",
            terms: POLYMORPH_TERMS,
            params: &[
                "chem.polymorph.delta_h",
                "chem.polymorph.delta_s",
                "chem.polymorph.gamma",
                "chem.polymorph.molecular_volume",
                "chem.polymorph.free_energy_scale",
                "chem.polymorph.gamma_scale",
                "chem.polymorph.birefringence_calcite",
                "chem.polymorph.birefringence_aragonite",
            ],
            run: polymorphism,
        },
        Lab {
            id: "chem.isotope_effect",
            title: "同位体効果（零点エネルギーと分配関数比）",
            terms: ISOTOPE_TERMS,
            params: &[
                "chem.isotope.wavenumber_h",
                "chem.isotope.wavenumber_d",
                "chem.isotope.zpe_scale",
            ],
            run: isotope_effect,
        },
        Lab {
            id: "chem.chirality",
            title: "キラリティ（Biot の旋光と交差偏光子の色）",
            terms: CHIRAL_TERMS,
            params: &[
                "chem.chirality.specific_rotation",
                "chem.chirality.rotation_scale",
                "chem.chirality.concentration",
                "chem.chirality.path_length",
            ],
            run: chirality,
        },
    ]
}

fn param(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.si_value(id)?)
}

fn j_to_ev(j: f64) -> f64 {
    j / ELEMENTARY_CHARGE
}

fn kj_mol(molar_j_per_mol: f64) -> f64 {
    molar_j_per_mol / 1000.0
}

/// Golden-section minimisation of `f` on `[lo, hi]`; returns the minimiser.
fn golden_min(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = hi - phi * (hi - lo);
    let mut d = lo + phi * (hi - lo);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..120 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - phi * (hi - lo);
            fc = f(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + phi * (hi - lo);
            fd = f(d);
        }
        if (hi - lo).abs() < 1e-14 * (1.0 + lo.abs() + hi.abs()) {
            break;
        }
    }
    0.5 * (lo + hi)
}

/// Golden-section maximisation of `f` on `[lo, hi]`; returns the maximiser.
fn golden_max(f: impl Fn(f64) -> f64, lo: f64, hi: f64) -> f64 {
    golden_min(|x| -f(x), lo, hi)
}

/// Simpson integration of `f` on `[a, b]` with `n` (even) intervals.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let n = if n % 2 == 0 { n } else { n + 1 };
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let x = a + i as f64 * h;
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(x);
    }
    sum * h / 3.0
}

/// Prolate-spheroidal numerical quadrature of the hydrogen 1s–1s overlap.
fn overlap_quadrature(separation_m: f64) -> Result<f64, LabError> {
    let rho = separation_m / BOHR_RADIUS;
    if !(rho.is_finite() && rho > 0.0) {
        return Err(LabError("bad separation".into()));
    }
    let integrand = |t: f64| -> f64 {
        let one_minus_t = 1.0 - t;
        if one_minus_t <= 0.0 {
            return 0.0;
        }
        let mu = 1.0 + t / one_minus_t;
        let dmu_dt = 1.0 / (one_minus_t * one_minus_t);
        let e = (-rho * mu).exp();
        (rho.powi(3) / 4.0) * e * (2.0 * mu * mu - 2.0 / 3.0) * dmu_dt
    };
    Ok(simpson(integrand, 0.0, 1.0, 4000))
}

/// Numeric 2x2 symmetric Jacobi eigenvalues, sorted ascending.
fn jacobi_eigen_2x2(a: [[f64; 2]; 2]) -> [f64; 2] {
    let mut m = a;
    let scale = (m[0][0].abs() + m[0][1].abs() + m[1][1].abs()).max(1e-300);
    for _ in 0..60 {
        if m[0][1].abs() <= 1e-15 * scale {
            break;
        }
        let theta = 0.5 * (2.0 * m[0][1]).atan2(m[1][1] - m[0][0]);
        let (c, s) = (theta.cos(), theta.sin());
        // Rotation J^T M J with J = [[c, s], [-s, c]].
        let m00 = c * c * m[0][0] - 2.0 * s * c * m[0][1] + s * s * m[1][1];
        let m11 = s * s * m[0][0] + 2.0 * s * c * m[0][1] + c * c * m[1][1];
        m = [[m00, 0.0], [0.0, m11]];
    }
    let mut vals = [m[0][0], m[1][1]];
    vals.sort_by(|x, y| x.total_cmp(y));
    vals
}

/// Jacobi eigenvalues of a real symmetric matrix (cyclic sweeps).
#[allow(clippy::needless_range_loop)]
fn jacobi_eigen(matrix: &mut [Vec<f64>]) -> Vec<f64> {
    let n = matrix.len();
    let scale = matrix
        .iter()
        .flat_map(|row| row.iter())
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-300);
    for _ in 0..100 {
        let mut off = 0.0;
        for (i, row) in matrix.iter().enumerate() {
            for j in (i + 1)..n {
                off += row[j] * row[j];
            }
        }
        if off.sqrt() <= 1e-14 * scale {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = matrix[p][q];
                if apq.abs() <= 1e-16 * scale {
                    continue;
                }
                let theta = 0.5 * (2.0 * apq).atan2(matrix[q][q] - matrix[p][p]);
                let (c, s) = (theta.cos(), theta.sin());
                for k in 0..n {
                    let akp = matrix[k][p];
                    let akq = matrix[k][q];
                    matrix[k][p] = c * akp - s * akq;
                    matrix[k][q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = matrix[p][k];
                    let aqk = matrix[q][k];
                    matrix[p][k] = c * apk - s * aqk;
                    matrix[q][k] = s * apk + c * aqk;
                }
            }
        }
    }
    let mut vals: Vec<f64> = (0..n).map(|i| matrix[i][i]).collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    vals
}

// ---------------------------------------------------------------------------
// 1. Molecular orbitals
// ---------------------------------------------------------------------------

fn molecular_orbitals(p: &ParamSet) -> Result<LabOutput, LabError> {
    let r = Length::new(param(p, "chem.bond.h2_separation")?);
    let overlap = hydrogen_1s_overlap(r).map_err(lab_err)?;

    // H2+ total energies as a function of separation (nm, eV).
    let mut bonding_curve = Vec::new();
    let mut antibonding_curve = Vec::new();
    for i in 0..=60 {
        let nm = 0.06 + 0.42 * i as f64 / 60.0;
        let sep = Length::new(nm * 1e-9);
        let (eg, eu) = h2_plus_energies(sep).map_err(lab_err)?;
        bonding_curve.push((nm, j_to_ev(eg.value())));
        antibonding_curve.push((nm, j_to_ev(eu.value())));
    }

    // Hückel levels of benzene in units of beta.
    let beta = Energy::new(1.0);
    let levels = huckel_ring_levels(6, beta).map_err(lab_err)?;
    let huckel_points: Vec<(f64, f64)> = levels
        .iter()
        .enumerate()
        .map(|(i, e)| (i as f64, e.value()))
        .collect();

    // Diagnostic image of the H2+ bonding orbital density in the x–z plane.
    let (w, h) = (192_usize, 192_usize);
    let half = 2.5 * r.value();
    let mut field_nm3 = Vec::with_capacity(w * h);
    let mut max_nm3 = 0.0_f64;
    for j in 0..h {
        let z = -half + 2.0 * half * (j as f64 + 0.5) / h as f64;
        for i in 0..w {
            let x = -half + 2.0 * half * (i as f64 + 0.5) / w as f64;
            let density =
                h2_plus_bonding_density(r, Length::new(x), Length::new(0.0), Length::new(z))
                    .map_err(lab_err)?;
            let nm3 = density * 1e-27;
            max_nm3 = max_nm3.max(nm3);
            field_nm3.push(nm3);
        }
    }
    if !(max_nm3.is_finite() && max_nm3 > 0.0) {
        return Err(LabError("empty orbital density".into()));
    }
    let orbital = LabImage::false_color(
        "h2_plus_orbitals",
        format!(
            "H2+ bonding MO probability density |psi|^2 (nm^-3), x-z plane through the nuclei, range 0..{max_nm3:.3e} nm^-3"
        ),
        w,
        h,
        &field_nm3,
        (0.0, max_nm3),
    )?;

    // Independent check 1: overlap integral by prolate-spheroidal quadrature.
    let s_quad = overlap_quadrature(r.value())?;

    // Independent check 2: numerical diagonalisation of the 2x2 generalized eigenproblem.
    let rho = r.value() / BOHR_RADIUS;
    let e1 = (-rho).exp();
    let e2 = (-2.0 * rho).exp();
    let s_model = overlap.value();
    let j_int = 1.0 / rho - e2 * (1.0 + 1.0 / rho);
    let k_int = e1 * (1.0 + rho);
    let haa = (-0.5 - j_int) * HARTREE_ENERGY;
    let hab = (-0.5 * s_model - k_int) * HARTREE_ENERGY;
    let rep = HARTREE_ENERGY / rho;
    // Cholesky of S = [[1, s], [s, 1]]: L = [[1, 0], [s, sqrt(1-s^2)]].
    let l00 = 1.0;
    let l10 = s_model;
    let l11 = (1.0 - s_model * s_model).sqrt();
    let inv_l00 = 1.0 / l00;
    let inv_l11 = 1.0 / l11;
    let inv_l10 = -l10 * inv_l00 * inv_l11;
    // A = L^-1 H L^-T.
    let h_mat = [[haa, hab], [hab, haa]];
    let linv = [[inv_l00, 0.0], [inv_l10, inv_l11]];
    let mut tmp = [[0.0; 2]; 2];
    for (i, tmp_row) in tmp.iter_mut().enumerate() {
        for (j, cell) in tmp_row.iter_mut().enumerate() {
            *cell = (0..2).map(|k| linv[i][k] * h_mat[k][j]).sum();
        }
    }
    let mut a_mat = [[0.0; 2]; 2];
    for (i, row) in a_mat.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..2).map(|k| tmp[i][k] * linv[j][k]).sum();
        }
    }
    let numeric_eigs = jacobi_eigen_2x2(a_mat);
    let (eg, eu) = h2_plus_energies(r).map_err(lab_err)?;
    let model_g = j_to_ev(eg.value() - rep);
    let model_u = j_to_ev(eu.value() - rep);
    let vg = j_to_ev(numeric_eigs[0]);
    let vu = j_to_ev(numeric_eigs[1]);
    let eig_err = (model_g - vg).abs().max((model_u - vu).abs());

    // Independent check 3: Hückel levels against numeric Jacobi of the ring adjacency matrix.
    let mut adj = vec![vec![0.0; 6]; 6];
    for (i, row) in adj.iter_mut().enumerate() {
        row[(i + 1) % 6] = -1.0;
    }
    for (i, row) in adj.iter_mut().enumerate() {
        row[(i + 5) % 6] = -1.0;
    }
    let numeric_levels = jacobi_eigen(&mut adj);
    let level_err = levels
        .iter()
        .zip(&numeric_levels)
        .map(|(analytic, numeric)| (analytic.value() - numeric).abs())
        .fold(0.0_f64, f64::max);

    let checks = vec![
        Check::relative(
            "H2+ 1s-1s overlap S (1)",
            MO_TERMS,
            (
                Evidence::Analytic,
                "prolate spheroidal quadrature of the 3D overlap integral of two hydrogenic 1s orbitals",
            ),
            overlap.value(),
            s_quad,
            1e-6,
        ),
        Check::absolute(
            "2x2 generalized eigenproblem residual (eV)",
            MO_TERMS,
            (
                Evidence::Convergence,
                "Cholesky transform plus Jacobi diagonalisation of L^-1 H L^-T",
            ),
            eig_err,
            0.0,
            1e-9,
        ),
        Check::absolute(
            "Huckel benzene level error (eV, beta=1 J)",
            MO_TERMS,
            (
                Evidence::Analytic,
                "cyclic Jacobi eigenvalues of the 6-ring adjacency matrix",
            ),
            level_err,
            0.0,
            1e-9,
        ),
    ];

    Ok(LabOutput {
        images: vec![orbital],
        series: vec![
            Series::new(
                "h2_plus_bonding",
                "separation (nm)",
                "total energy (eV)",
                bonding_curve,
            ),
            Series::new(
                "h2_plus_antibonding",
                "separation (nm)",
                "total energy (eV)",
                antibonding_curve,
            ),
            Series::new(
                "huckel_benzene_levels",
                "level index",
                "energy / beta (1)",
                huckel_points,
            ),
        ],
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 2. Covalent bond (Morse)
// ---------------------------------------------------------------------------

fn covalent_bond(p: &ParamSet) -> Result<LabOutput, LabError> {
    let depth_molar = param(p, "chem.bond.h2_well_depth")?;
    let equilibrium = param(p, "chem.bond.h2_equilibrium")?;
    let wavenumber = param(p, "chem.bond.h2_wavenumber")?;
    let scale = param(p, "chem.bond.energy_scale")?;
    let depth_per_bond = molar_to_molecular(depth_molar * scale);
    let h_u = 1.007_825_f64;
    let reduced_mass = 0.5 * h_u * ATOMIC_MASS_UNIT;
    let bond = MorseBond::from_spectroscopy(
        Energy::new(depth_per_bond),
        Length::new(equilibrium),
        InverseLength::new(wavenumber),
        Mass::new(reduced_mass),
    )
    .map_err(lab_err)?;
    let depth = bond.depth().value();

    // Potential curve relative to the equilibrium minimum (negative binding energy).
    let mut curve = Vec::new();
    for i in 0..=80 {
        let r = equilibrium * (0.55 + 0.9 * i as f64 / 80.0);
        let u = bond.potential(Length::new(r)).map_err(lab_err)?.value() - depth;
        curve.push((r * 1e9, molecular_to_kj_per_mol(u)));
    }

    // Diagnostic image: 2D radial potential around the pair separation.
    let (w, h) = (192_usize, 192_usize);
    let half = 2.2 * equilibrium;
    let mut field = Vec::with_capacity(w * h);
    let mut max_kj = 0.0_f64;
    for j in 0..h {
        let y = -half + 2.0 * half * (j as f64 + 0.5) / h as f64;
        for i in 0..w {
            let x = -half + 2.0 * half * (i as f64 + 0.5) / w as f64;
            let r = (x * x + y * y).sqrt().max(0.3 * equilibrium);
            let u = bond.potential(Length::new(r)).map_err(lab_err)?.value() - depth;
            let kj = molecular_to_kj_per_mol(u);
            max_kj = max_kj.max(kj);
            field.push(kj);
        }
    }
    let image = LabImage::false_color(
        "morse_potential_2d",
        format!(
            "Morse binding energy U - D_e (kJ mol^-1) on a 2D displacement plane, range {:.1}..{:.1}",
            molecular_to_kj_per_mol(-depth),
            max_kj
        ),
        w,
        h,
        &field,
        (molecular_to_kj_per_mol(-depth), max_kj),
    )?;

    // Check 1: numerical minimisation of the potential vs the input equilibrium distance.
    let r_min = golden_min(
        |r| {
            bond.potential(Length::new(r))
                .map(|u| u.value())
                .unwrap_or(f64::INFINITY)
        },
        0.6 * equilibrium,
        1.5 * equilibrium,
    );

    // Check 2/3: NVE radial dynamics with velocity Verlet.
    let omega = TAU * LIGHT_SPEED * wavenumber;
    let period = 1.0 / (LIGHT_SPEED * wavenumber);
    let dt = period / 2000.0;
    let amp = 0.001 * equilibrium;
    let mut r = equilibrium + amp;
    let mut v = 0.0_f64;
    let accel = |r: f64| -> f64 {
        bond.force(Length::new(r))
            .map(|f| f.value() / reduced_mass)
            .unwrap_or(0.0)
    };
    let energy = |r: f64, v: f64| -> f64 {
        0.5 * reduced_mass * v * v
            + bond
                .potential(Length::new(r))
                .map(|u| u.value())
                .unwrap_or(0.0)
    };
    let e0 = energy(r, v);
    let mut drift = 0.0_f64;
    let mut t = 0.0_f64;
    let mut prev = r;
    let mut crossings = Vec::new();
    let cycles = 20;
    let steps = 2000 * cycles;
    for _ in 0..steps {
        let a1 = accel(r);
        let r_new = r + v * dt + 0.5 * a1 * dt * dt;
        let a2 = accel(r_new);
        let v_new = v + 0.5 * (a1 + a2) * dt;
        if prev > equilibrium && r_new <= equilibrium && r_new != prev {
            let frac = (prev - equilibrium) / (prev - r_new);
            crossings.push(t + frac * dt);
        }
        t += dt;
        prev = r_new;
        r = r_new;
        v = v_new;
        drift = drift.max((energy(r, v) - e0).abs());
    }
    let mut period_sum = 0.0;
    let mut period_count = 0;
    for pair in crossings.windows(2) {
        period_sum += pair[1] - pair[0];
        period_count += 1;
    }
    if period_count == 0 {
        return Err(LabError("no oscillation crossing in Morse run".into()));
    }
    let measured_period = period_sum / period_count as f64;
    let _ = omega;

    let checks = vec![
        Check::relative(
            "equilibrium separation (m)",
            COVALENT_TERMS,
            (
                Evidence::Analytic,
                "golden-section minimum of U(r) against the input r_e",
            ),
            r_min,
            equilibrium,
            1e-4,
        ),
        Check::absolute(
            "NVE energy drift / D_e (1)",
            COVALENT_TERMS,
            (
                Evidence::Invariant,
                "total energy of the isolated Morse oscillator is conserved",
            ),
            drift / depth,
            0.0,
            1e-8,
        ),
        Check::relative(
            "small-amplitude oscillation period (s)",
            COVALENT_TERMS,
            (
                Evidence::Analytic,
                "T = 1/(c wavenumber) in the harmonic limit",
            ),
            measured_period,
            period,
            1e-4,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "morse_potential",
            "separation (nm)",
            "binding energy (kJ mol^-1)",
            curve,
        )],
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 3. Ionic lattice
// ---------------------------------------------------------------------------

fn ionic_lattice(p: &ParamSet) -> Result<LabOutput, LabError> {
    let r0 = param(p, "chem.ionic.nearest_neighbor")?;
    let n = param(p, "chem.ionic.born_exponent")?;
    let crystal = RockSalt::nacl(Length::new(r0), n).map_err(lab_err)?;

    let mut curve = Vec::new();
    for i in 0..=80 {
        let r = r0 * (0.75 + 0.65 * i as f64 / 80.0);
        let u = crystal.potential(Length::new(r)).map_err(lab_err)?;
        curve.push((r * 1e9, kj_mol(u.value())));
    }

    // Diagnostic image: electrostatic potential of a point-charge NaCl cube in a plane.
    let (w, h) = (192_usize, 192_usize);
    let ke = 1.0 / (4.0 * PI * VACUUM_PERMITTIVITY);
    let mut field = Vec::with_capacity(w * h);
    for j in 0..h {
        let z = -2.0 * r0 + 4.0 * r0 * (j as f64 + 0.5) / h as f64;
        for i in 0..w {
            let x = -2.0 * r0 + 4.0 * r0 * (i as f64 + 0.5) / w as f64;
            let y = 0.0;
            let mut phi = 0.0_f64;
            for a in -2_i32..=2 {
                for b in -2_i32..=2 {
                    for c in -2_i32..=2 {
                        let pos = [a as f64 * r0, b as f64 * r0, c as f64 * r0];
                        let dx = x - pos[0];
                        let dy = y - pos[1];
                        let dz = z - pos[2];
                        let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.35 * r0);
                        let sign = if (a + b + c).rem_euclid(2) == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        phi += sign * ke * ELEMENTARY_CHARGE / dist;
                    }
                }
            }
            field.push(phi);
        }
    }
    let image = LabImage::false_color(
        "nacl_potential",
        "NaCl point-charge electrostatic potential (V), plane y = 0 through the ions, range -14..+14 V",
        w,
        h,
        &field,
        (-14.0, 14.0),
    )?;

    // Check 1: Evjen Madelung sum against the literature value.
    let m_lit = 1.747_564_594_633_f64;
    // Check 2: lattice energy against the measured value quoted in card PH-11-001 L4.
    let u_model = kj_mol(crystal.lattice_energy().map_err(lab_err)?.value());
    let u_measured = -770.0;
    // Check 3: numerical minimum of U(r) at r0.
    let r_min = golden_min(
        |r| {
            crystal
                .potential(Length::new(r))
                .map(|u| u.value())
                .unwrap_or(f64::INFINITY)
        },
        0.8 * r0,
        1.4 * r0,
    );
    let m_evjen = madelung_nacl_evjen(24).map_err(lab_err)?;

    let checks = vec![
        Check::relative(
            "Madelung constant M (1)",
            IONIC_TERMS,
            (
                Evidence::Analytic,
                "Evjen cube sum (index 24) against the tabulated rock-salt Madelung constant 1.747564594633",
            ),
            m_evjen,
            m_lit,
            1e-5,
        ),
        Check::relative(
            "NaCl lattice energy (kJ mol^-1)",
            IONIC_TERMS,
            (
                Evidence::Measured,
                "Born-Lande value against measured NaCl lattice energy about -770 kJ mol^-1 (card PH-11-001 L4; unverified)",
            ),
            u_model,
            u_measured,
            0.05,
        ),
        Check::relative(
            "lattice potential minimum (m)",
            IONIC_TERMS,
            (
                Evidence::Convergence,
                "golden-section minimum of U(r) against r0",
            ),
            r_min,
            r0,
            1e-4,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "ionic_lattice_energy",
            "separation (nm)",
            "lattice energy (kJ mol^-1)",
            curve,
        )],
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 4. Metallic bond
// ---------------------------------------------------------------------------

fn metallic_bond(p: &ParamSet) -> Result<LabOutput, LabError> {
    let r0 = param(p, "chem.metal.nearest_neighbor")?;
    let scale = param(p, "chem.bond.energy_scale")?;
    let model = FccMetal::copper(Length::new(r0), Dimensionless::new(scale)).map_err(lab_err)?;

    let mut curve = Vec::new();
    for i in 0..=80 {
        let a = (3.25 + 0.95 * i as f64 / 80.0) * 1e-10;
        let e = model.energy_per_atom(Length::new(a)).map_err(lab_err)?;
        let coh = molecular_to_kj_per_mol(-e.value());
        curve.push((a * 1e9, coh));
    }

    // Diagnostic image: cohesive energy over lattice constant and the potential r0.
    let (w, h) = (128_usize, 128_usize);
    let mut field = Vec::with_capacity(w * h);
    for j in 0..h {
        let row_r0 = r0 * (0.9 + 0.2 * j as f64 / (h - 1) as f64);
        let row_model =
            FccMetal::copper(Length::new(row_r0), Dimensionless::new(scale)).map_err(lab_err)?;
        for i in 0..w {
            let a = (3.3 + 0.9 * i as f64 / (w - 1) as f64) * 1e-10;
            let val = match row_model.energy_per_atom(Length::new(a)) {
                Ok(e) => molecular_to_kj_per_mol(-e.value()),
                Err(_) => 0.0,
            };
            field.push(val);
        }
    }
    let image = LabImage::false_color(
        "copper_cohesive_map",
        format!(
            "Cu cohesive energy (kJ mol^-1) over lattice constant {:.2}..{:.2} nm and potential r0 {:.3}..{:.3} nm, range 0..450",
            3.3,
            4.2,
            r0 * 0.9 * 1e9,
            r0 * 1.1 * 1e9
        ),
        w,
        h,
        &field,
        (0.0, 450.0),
    )?;

    // Check 1/2: numerical minimisation of E(a) against measured Cu data.
    let a_min = golden_min(
        |a| {
            model
                .energy_per_atom(Length::new(a))
                .map(|e| e.value())
                .unwrap_or(f64::INFINITY)
        },
        3.3e-10,
        4.2e-10,
    );
    let e_min = model.energy_per_atom(Length::new(a_min)).map_err(lab_err)?;
    let cohesive = molecular_to_kj_per_mol(-e_min.value());
    let expected_cohesive = kj_mol(COPPER_COHESIVE_ENERGY);

    let checks = vec![
        Check::relative(
            "equilibrium fcc lattice constant (m)",
            METAL_TERMS,
            (
                Evidence::Measured,
                "golden-section minimum of the Cleri-Rosato Cu potential against 3.615 Å (Kittel; unverified)",
            ),
            a_min,
            COPPER_LATTICE_CONSTANT,
            0.005,
        ),
        Check::relative(
            "cohesive energy (kJ mol^-1)",
            METAL_TERMS,
            (
                Evidence::Measured,
                "Cleri-Rosato Cu cohesive energy against 338 kJ mol^-1 (Kittel / card; unverified)",
            ),
            cohesive,
            expected_cohesive,
            0.03,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "copper_cohesive_curve",
            "lattice constant (nm)",
            "cohesive energy (kJ mol^-1)",
            curve,
        )],
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 5. Van der Waals
// ---------------------------------------------------------------------------

fn vdw_pair(p: &ParamSet) -> Result<LabOutput, LabError> {
    let epsilon_base = param(p, "chem.vdw.epsilon")?;
    let sigma = param(p, "chem.vdw.sigma")?;
    let scale = param(p, "chem.vdw.epsilon_scale")?;
    let epsilon = epsilon_base * scale;
    let model = LennardJones::new(Energy::new(epsilon), Length::new(sigma)).map_err(lab_err)?;

    let mut potential_curve = Vec::new();
    let mut force_curve = Vec::new();
    for i in 0..=100 {
        let r = sigma * (0.9 + 1.6 * i as f64 / 100.0);
        let u = model.potential(Length::new(r)).map_err(lab_err)?;
        let f = model.force(Length::new(r)).map_err(lab_err)?;
        potential_curve.push((r * 1e9, molecular_to_kj_per_mol(u.value())));
        force_curve.push((r * 1e9, f.value() * 1e12));
    }

    // Diagnostic image: LJ potential on a 2D plane around one argon atom.
    let (w, h) = (192_usize, 192_usize);
    let half = 2.6 * sigma;
    let mut field = Vec::with_capacity(w * h);
    for j in 0..h {
        let y = -half + 2.0 * half * (j as f64 + 0.5) / h as f64;
        for i in 0..w {
            let x = -half + 2.0 * half * (i as f64 + 0.5) / w as f64;
            let r = (x * x + y * y).sqrt().max(0.3 * sigma);
            let u = model.potential(Length::new(r)).map_err(lab_err)?;
            field.push(molecular_to_kj_per_mol(u.value()));
        }
    }
    let epsilon_kj = molecular_to_kj_per_mol(epsilon);
    let image = LabImage::false_color(
        "lj_potential_2d",
        format!(
            "Ar Lennard-Jones potential (kJ mol^-1) around one atom, range {:.2}..+5.0",
            -epsilon_kj
        ),
        w,
        h,
        &field,
        (-epsilon_kj, 5.0),
    )?;

    // Check 1: minimum position against 2^(1/6) sigma.
    let r_min = golden_min(
        |r| {
            model
                .potential(Length::new(r))
                .map(|u| u.value())
                .unwrap_or(f64::INFINITY)
        },
        0.95 * sigma,
        1.4 * sigma,
    );
    let r_min_expected = sigma * 2.0_f64.powf(1.0 / 6.0);

    // Check 2: work integral of the force from r_min to 20 sigma equals -epsilon.
    let r_far = 20.0 * sigma;
    let work = simpson(
        |r| {
            model
                .force(Length::new(r))
                .map(|f| f.value())
                .unwrap_or(0.0)
        },
        r_min,
        r_far,
        20_000,
    );

    // Check 3: zero crossing by bisection against sigma (U(0.8 sigma) > 0, U(1.2 sigma) < 0).
    let mut lo = 0.8 * sigma;
    let mut hi = 1.2 * sigma;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let u = model.potential(Length::new(mid)).map_err(lab_err)?.value();
        if u > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let root = 0.5 * (lo + hi);

    let checks = vec![
        Check::relative(
            "minimum separation / sigma (1)",
            VDW_TERMS,
            (
                Evidence::Analytic,
                "golden-section minimum of U(r) against 2^(1/6) sigma",
            ),
            r_min / sigma,
            r_min_expected / sigma,
            1e-4,
        ),
        Check::relative(
            "force work integral / epsilon (1)",
            VDW_TERMS,
            (
                Evidence::Invariant,
                "work of the force from r_min to 20 sigma equals -epsilon",
            ),
            -work / epsilon,
            1.0,
            1e-5,
        ),
        Check::relative(
            "potential zero crossing / sigma (1)",
            VDW_TERMS,
            (
                Evidence::Analytic,
                "bisection root of U(r) = 0 against r = sigma",
            ),
            root / sigma,
            1.0,
            1e-8,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "lj_potential",
                "separation (nm)",
                "potential energy (kJ mol^-1)",
                potential_curve,
            ),
            Series::new("lj_force", "separation (nm)", "force (pN)", force_curve),
        ],
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 6. Hydrogen bond
// ---------------------------------------------------------------------------

fn hydrogen_bond(p: &ParamSet) -> Result<LabOutput, LabError> {
    let energy_molar = param(p, "chem.hbond.energy")?;
    let equilibrium = param(p, "chem.hbond.distance")?;
    let wavenumber = param(p, "chem.hbond.wavenumber")?;
    let scale = param(p, "chem.hbond.energy_scale")?;
    let depth_per_bond = molar_to_molecular(energy_molar * scale);
    let mu = 9.0075_f64 * ATOMIC_MASS_UNIT; // reduced mass of two water molecules
    let bond = HydrogenBond::from_spectroscopy(
        Energy::new(depth_per_bond),
        Length::new(equilibrium),
        InverseLength::new(wavenumber),
        Mass::new(mu),
    )
    .map_err(lab_err)?;
    let depth = bond.depth().value();

    let mut curve = Vec::new();
    for i in 0..=80 {
        let r = equilibrium * (0.78 + 0.9 * i as f64 / 80.0);
        let u = bond
            .potential(Length::new(r), Dimensionless::new(0.0))
            .map_err(lab_err)?
            .value();
        curve.push((r * 1e9, molecular_to_kj_per_mol(u)));
    }

    let (w, h) = (192_usize, 128_usize);
    let mut field = Vec::with_capacity(w * h);
    for j in 0..h {
        let angle_deg = -90.0 + 180.0 * j as f64 / (h - 1) as f64;
        let theta = angle_deg.to_radians();
        for i in 0..w {
            let r = equilibrium * (0.75 + 0.75 * i as f64 / (w - 1) as f64);
            let u = bond
                .potential(Length::new(r), Dimensionless::new(theta))
                .map_err(lab_err)?
                .value();
            field.push(molecular_to_kj_per_mol(u));
        }
    }
    let depth_kj = molecular_to_kj_per_mol(depth);
    let image = LabImage::false_color(
        "hydrogen_bond_map",
        format!(
            "Hydrogen-bond binding energy (kJ mol^-1) vs O...O distance 0.75..1.5 r_e and angle -90..+90 deg, range {:.1}..0",
            -depth_kj
        ),
        w,
        h,
        &field,
        (-depth_kj, 0.0),
    )?;

    // Check 1: NVE radial dynamics energy conservation (linear orientation).
    let omega = TAU * LIGHT_SPEED * wavenumber;
    let period = 1.0 / (LIGHT_SPEED * wavenumber);
    let dt = period / 2000.0;
    let amp = 0.001 * equilibrium;
    let accel = |r: f64| -> f64 {
        bond.radial_force(Length::new(r), Dimensionless::new(0.0))
            .map(|f| f.value() / mu)
            .unwrap_or(0.0)
    };
    let energy = |r: f64, v: f64| -> f64 {
        0.5 * mu * v * v
            + bond
                .potential(Length::new(r), Dimensionless::new(0.0))
                .map(|u| u.value())
                .unwrap_or(0.0)
    };
    let mut r = equilibrium + amp;
    let mut v = 0.0_f64;
    let e0 = energy(r, v);
    let mut drift = 0.0_f64;
    let mut t = 0.0_f64;
    let mut prev = r;
    let mut crossings = Vec::new();
    let steps = 2000 * 10;
    for _ in 0..steps {
        let a1 = accel(r);
        let r_new = r + v * dt + 0.5 * a1 * dt * dt;
        let a2 = accel(r_new);
        let v_new = v + 0.5 * (a1 + a2) * dt;
        if prev > equilibrium && r_new <= equilibrium && r_new != prev {
            let frac = (prev - equilibrium) / (prev - r_new);
            crossings.push(t + frac * dt);
        }
        t += dt;
        prev = r_new;
        r = r_new;
        v = v_new;
        drift = drift.max((energy(r, v) - e0).abs());
    }
    let mut period_sum = 0.0;
    let mut count = 0;
    for pair in crossings.windows(2) {
        period_sum += pair[1] - pair[0];
        count += 1;
    }
    if count == 0 {
        return Err(LabError(
            "no oscillation crossing in hydrogen-bond run".into(),
        ));
    }
    let measured_period = period_sum / count as f64;
    let _ = omega;

    // Check: 90-degree orientation has zero binding.
    let perpendicular = bond
        .potential(
            Length::new(equilibrium),
            Dimensionless::new(std::f64::consts::FRAC_PI_2),
        )
        .map_err(lab_err)?
        .value();

    let checks = vec![
        Check::absolute(
            "NVE energy drift / D_e (1)",
            HBOND_TERMS,
            (
                Evidence::Invariant,
                "total energy of the isolated hydrogen-bond oscillator is conserved",
            ),
            drift / depth,
            0.0,
            1e-8,
        ),
        Check::relative(
            "small-amplitude oscillation period (s)",
            HBOND_TERMS,
            (
                Evidence::Analytic,
                "T = 1/(c wavenumber) in the harmonic limit",
            ),
            measured_period,
            period,
            1e-4,
        ),
        Check::absolute(
            "potential at 90 deg orientation (J)",
            HBOND_TERMS,
            (Evidence::Analytic, "cos^2 theta vanishes at 90 degrees"),
            perpendicular,
            0.0,
            0.0,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "hydrogen_bond_potential",
            "O...O separation (nm)",
            "binding energy (kJ mol^-1)",
            curve,
        )],
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 7. Solvation
// ---------------------------------------------------------------------------

fn born_field_energy_j_per_mol(radius_m: f64, epsilon_r: f64) -> Result<f64, LabError> {
    if !(radius_m.is_finite() && radius_m > 0.0 && epsilon_r.is_finite() && epsilon_r >= 1.0) {
        return Err(LabError("bad Born inputs".into()));
    }
    // Energy in the field: integrate 1/2 eps0 epsr E^2 dV with r = a exp(u):
    // integrand = z^2 e^2 / (8 pi eps0 epsr a) * exp(-u).
    let prefactor = ELEMENTARY_CHARGE * ELEMENTARY_CHARGE
        / (8.0 * PI * VACUUM_PERMITTIVITY * epsilon_r * radius_m);
    let integral = simpson(|u| (-u).exp(), 0.0, 40.0, 2000);
    Ok(prefactor * integral * AVOGADRO)
}

fn solvation(p: &ParamSet) -> Result<LabOutput, LabError> {
    let eps_base = param(p, "chem.solvation.dielectric")?;
    let radius = param(p, "chem.solvation.ion_radius")?;
    let eps_scale = param(p, "chem.solvation.dielectric_scale")?;
    let eps = eps_base * eps_scale;
    let model = BornSolvation::new(
        Dimensionless::new(1.0),
        Length::new(radius),
        Dimensionless::new(eps),
    )
    .map_err(lab_err)?;
    let delta_g = model.solvation_energy().map_err(lab_err)?;

    let mut vs_radius = Vec::new();
    for i in 0..=80 {
        let a = (0.8 + 3.2 * i as f64 / 80.0) * 1e-10;
        let m = BornSolvation::new(
            Dimensionless::new(1.0),
            Length::new(a),
            Dimensionless::new(eps),
        )
        .map_err(lab_err)?;
        let g = m.solvation_energy().map_err(lab_err)?;
        vs_radius.push((a * 1e9, kj_mol(g.value())));
    }
    let mut vs_eps = Vec::new();
    for i in 0..=80 {
        let e = 10.0 + 110.0 * i as f64 / 80.0;
        let m = BornSolvation::new(
            Dimensionless::new(1.0),
            Length::new(radius),
            Dimensionless::new(e),
        )
        .map_err(lab_err)?;
        let g = m.solvation_energy().map_err(lab_err)?;
        vs_eps.push((e, kj_mol(g.value())));
    }

    // Diagnostic image: solvation energy over radius and relative permittivity.
    let (w, h) = (128_usize, 128_usize);
    let mut field = Vec::with_capacity(w * h);
    for j in 0..h {
        let e = 10.0 + 110.0 * j as f64 / (h - 1) as f64;
        for i in 0..w {
            let a = (0.8 + 3.2 * i as f64 / (w - 1) as f64) * 1e-10;
            let m = BornSolvation::new(
                Dimensionless::new(1.0),
                Length::new(a),
                Dimensionless::new(e),
            )
            .map_err(lab_err)?;
            field.push(kj_mol(m.solvation_energy().map_err(lab_err)?.value()));
        }
    }
    let image = LabImage::false_color(
        "born_solvation_map",
        "Born solvation energy of a monovalent ion (kJ mol^-1), radius 0.08..0.4 nm, relative permittivity 10..120, range -700..0",
        w,
        h,
        &field,
        (-700.0, 0.0),
    )?;

    // Check 1: field-energy integral difference (medium minus vacuum).
    let u_medium = born_field_energy_j_per_mol(radius, eps)?;
    let u_vacuum = born_field_energy_j_per_mol(radius, 1.0)?;
    let expected_from_field = u_medium - u_vacuum;

    // Check 2: epsilon -> infinity limit.
    let high_eps = BornSolvation::new(
        Dimensionless::new(1.0),
        Length::new(radius),
        Dimensionless::new(1.0e12),
    )
    .map_err(lab_err)?;
    let g_high = high_eps.solvation_energy().map_err(lab_err)?;
    let g_limit = -AVOGADRO * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE
        / (8.0 * PI * VACUUM_PERMITTIVITY * radius);

    // Check 3: measured Na+ hydration enthalpy.
    let measured = kj_mol(SODIUM_HYDRATION_ENTHALPY);
    let model_kj = kj_mol(delta_g.value());

    let checks = vec![
        Check::relative(
            "solvation energy from field integral (kJ mol^-1)",
            SOLVATION_TERMS,
            (
                Evidence::Analytic,
                "difference of numerical radial integrals of 1/2 eps0 epsr E^2 dV between medium and vacuum",
            ),
            kj_mol(delta_g.value()),
            kj_mol(expected_from_field),
            1e-6,
        ),
        Check::relative(
            "epsilon -> infinity limit (kJ mol^-1)",
            SOLVATION_TERMS,
            (
                Evidence::Analytic,
                "-N_A e^2/(8 pi eps0 a) at relative permittivity 1e12",
            ),
            g_high.value(),
            g_limit,
            1e-9,
        ),
        Check::relative(
            "Na+ solvation energy vs measured enthalpy (kJ mol^-1)",
            SOLVATION_TERMS,
            (
                Evidence::Measured,
                "measured Na+ hydration enthalpy -405 kJ mol^-1 (Marcus 1993; unverified)",
            ),
            model_kj,
            measured,
            0.20,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "born_vs_radius",
                "ion radius (nm)",
                "solvation energy (kJ mol^-1)",
                vs_radius,
            ),
            Series::new(
                "born_vs_permittivity",
                "relative permittivity (1)",
                "solvation energy (kJ mol^-1)",
                vs_eps,
            ),
        ],
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 8. Polymorphism
// ---------------------------------------------------------------------------

fn polymorphism(p: &ParamSet) -> Result<LabOutput, LabError> {
    let dh_base = param(p, "chem.polymorph.delta_h")?;
    let ds_base = param(p, "chem.polymorph.delta_s")?;
    let gamma_base = param(p, "chem.polymorph.gamma")?;
    let volume = param(p, "chem.polymorph.molecular_volume")?;
    let fe_scale = param(p, "chem.polymorph.free_energy_scale")?;
    let gamma_scale = param(p, "chem.polymorph.gamma_scale")?;
    let dn_calcite = param(p, "chem.polymorph.birefringence_calcite")?;
    let dn_aragonite = param(p, "chem.polymorph.birefringence_aragonite")?;
    let dh = MolarEnergy::new(dh_base * fe_scale);
    let ds = MolarEntropy::new(ds_base * fe_scale);
    let gamma = SurfaceTension::new(gamma_base * gamma_scale);
    let v = Volume::new(volume);
    let t_room = Temperature::new(298.15);

    let mut free_curve = Vec::new();
    for i in 0..=80 {
        let t = 250.0 + 200.0 * i as f64 / 80.0;
        let g = free_energy_difference(dh, ds, Temperature::new(t)).map_err(lab_err)?;
        free_curve.push((t, kj_mol(g.value())));
    }
    let mut rate_curve = Vec::new();
    for i in 0..=80 {
        let s = 1.05 + 2.95 * i as f64 / 80.0;
        let barrier =
            nucleation_barrier(gamma, v, t_room, Dimensionless::new(s)).map_err(lab_err)?;
        let log10_j = -barrier.value() / (BOLTZMANN * t_room.value() * std::f64::consts::LN_10);
        rate_curve.push((s, log10_j));
    }

    // Camera image: birefringent polymorphs between crossed polarisers.
    let (w, h) = (240_usize, 160_usize);
    let mut xyz = vec![[0.0_f64; 3]; w * h];
    let thickness_max = 30.0e-6;
    for i in 0..w {
        let fx = i as f64 / (w - 1) as f64;
        // Calcite rhombus on the left, aragonite needle on the right.
        let calcite_inside = (fx - 0.27).abs() < 0.22;
        let aragonite_inside = (fx - 0.75).abs() < 0.12;
        let d_calcite = thickness_max * (0.25 + 0.75 * (1.0 - ((fx - 0.27) / 0.22).abs()));
        let d_aragonite = thickness_max * (0.2 + 0.8 * (1.0 - ((fx - 0.75) / 0.12).abs()));
        let color_calcite = if calcite_inside {
            xyz_of(|nm| {
                crossed_polariser_transmission(
                    Dimensionless::new(dn_calcite),
                    Length::new(d_calcite),
                    Length::new(nm * 1e-9),
                )
                .unwrap_or(0.0)
            })
        } else {
            [0.0; 3]
        };
        let color_aragonite = if aragonite_inside {
            xyz_of(|nm| {
                crossed_polariser_transmission(
                    Dimensionless::new(dn_aragonite),
                    Length::new(d_aragonite),
                    Length::new(nm * 1e-9),
                )
                .unwrap_or(0.0)
            })
        } else {
            [0.0; 3]
        };
        for j in 0..h {
            let fy = j as f64 / (h - 1) as f64;
            let row = j * w + i;
            let in_calcite =
                calcite_inside && (fy - 0.5).abs() < 0.45 * (1.0 - ((fx - 0.27) / 0.22).abs());
            let in_aragonite = aragonite_inside && (fy - 0.5).abs() < 0.45;
            let pix = if in_calcite {
                color_calcite
            } else if in_aragonite {
                color_aragonite
            } else {
                [0.0; 3]
            };
            xyz[row] = pix;
        }
    }
    let white_y = xyz.iter().map(|c| c[1]).fold(0.0_f64, f64::max).max(1e-9);
    let image = LabImage::from_xyz(
        "polymorph_birefringence",
        "Crossed-polariser transmission colours: calcite rhomb (left) and aragonite needle (right), thickness up to 30 um, white = brightest Y",
        w,
        h,
        &xyz,
        white_y,
    )?;

    // Check 1: transition temperature vs numeric zero of free_energy_difference.
    let t_model = transition_temperature(dh, ds).map_err(lab_err)?;
    let mut lo = 10.0;
    let mut hi = 5000.0;
    let g_lo = free_energy_difference(dh, ds, Temperature::new(lo))
        .map_err(lab_err)?
        .value();
    let g_hi = free_energy_difference(dh, ds, Temperature::new(hi))
        .map_err(lab_err)?
        .value();
    let t_numeric = if g_lo * g_hi <= 0.0 {
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            let gm = free_energy_difference(dh, ds, Temperature::new(mid))
                .map_err(lab_err)?
                .value();
            if g_lo * gm <= 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    } else {
        return Err(LabError("no transition root in range".into()));
    };

    // Check 2/3: critical radius and barrier vs numerical maximum of Delta G(r).
    let s_ref = Dimensionless::new(1.5);
    let r_model = critical_radius(gamma, v, t_room, s_ref).map_err(lab_err)?;
    let r_numeric = golden_max(
        |r| {
            nucleus_free_energy(gamma, v, t_room, s_ref, Length::new(r))
                .map(|g| g.value())
                .unwrap_or(f64::NEG_INFINITY)
        },
        0.01 * r_model.value().max(1e-12),
        50.0 * r_model.value().max(1e-12),
    );
    let barrier_model = nucleation_barrier(gamma, v, t_room, s_ref).map_err(lab_err)?;
    let barrier_numeric = nucleus_free_energy(gamma, v, t_room, s_ref, Length::new(r_numeric))
        .map_err(lab_err)?
        .value();

    // Check 4: mass conservation of the growth integration.
    let c0 = MolarConcentration::new(100.0);
    let cs = MolarConcentration::new(50.0);
    let solution_volume = Volume::new(1.0e-6);
    let growth = grow_crystal(
        c0,
        cs,
        solution_volume,
        Length::new(0.0),
        v,
        1.0e-14,
        2000,
        Time::new(100.0),
    )
    .map_err(lab_err)?;
    let total0 = c0.value() * solution_volume.value();
    let mut balance_err = 0.0_f64;
    for state in &growth {
        let in_solution = state.concentration.value() * solution_volume.value();
        let in_crystal = crystal_moles(state.radius, v).map_err(lab_err)?;
        let rel = ((in_solution + in_crystal) - total0).abs() / total0;
        balance_err = balance_err.max(rel);
    }

    let checks = vec![
        Check::relative(
            "polymorph transition temperature (K)",
            POLYMORPH_TERMS,
            (
                Evidence::Analytic,
                "bisection root of Delta G(T) = Delta H - T Delta S",
            ),
            t_model.value(),
            t_numeric,
            1e-9,
        ),
        Check::relative(
            "critical nucleus radius (m)",
            POLYMORPH_TERMS,
            (
                Evidence::Convergence,
                "golden-section maximum of Delta G(r) = 4 pi r^2 gamma - (4/3) pi r^3 (k_B T ln S)/v",
            ),
            r_model.value(),
            r_numeric,
            1e-5,
        ),
        Check::relative(
            "nucleation barrier at the numeric maximum (J)",
            POLYMORPH_TERMS,
            (
                Evidence::Convergence,
                "Delta G(r_numeric) evaluated at the golden-section maximum",
            ),
            barrier_model.value(),
            barrier_numeric,
            1e-5,
        ),
        Check::absolute(
            "growth mass balance error (1)",
            POLYMORPH_TERMS,
            (
                Evidence::Invariant,
                "(c - c_sat) V_solution equals crystal moles at every step",
            ),
            balance_err,
            0.0,
            1e-12,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "polymorph_free_energy",
                "temperature (K)",
                "Delta G (kJ mol^-1)",
                free_curve,
            ),
            Series::new(
                "polymorph_nucleation",
                "supersaturation S (1)",
                "log10(J / J0) (1)",
                rate_curve,
            ),
        ],
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 9. Isotope effect
// ---------------------------------------------------------------------------

fn harmonic_partition_numeric(wavenumber_m: f64, temperature_k: f64) -> Result<f64, LabError> {
    if !(wavenumber_m.is_finite() && wavenumber_m > 0.0 && temperature_k > 0.0) {
        return Err(LabError("bad oscillator inputs".into()));
    }
    let u = PLANCK * LIGHT_SPEED * wavenumber_m / (BOLTZMANN * temperature_k);
    let mut sum = 0.0_f64;
    for n in 0..400 {
        sum += (-u * (n as f64 + 0.5)).exp();
    }
    Ok(sum)
}

fn isotope_effect(p: &ParamSet) -> Result<LabOutput, LabError> {
    let nu_h = param(p, "chem.isotope.wavenumber_h")?;
    let nu_d = param(p, "chem.isotope.wavenumber_d")?;
    let scale = param(p, "chem.isotope.zpe_scale")?;
    let t_ref = 298.15_f64;

    let mut simple_curve = Vec::new();
    let mut partition_curve = Vec::new();
    for i in 0..=72 {
        let t = 220.0 + 180.0 * i as f64 / 72.0;
        let temp = Temperature::new(t);
        let simple = kinetic_ratio_simple(
            InverseLength::new(nu_h),
            InverseLength::new(nu_d),
            temp,
            Dimensionless::new(scale),
        )
        .map_err(lab_err)?;
        let partition = kinetic_ratio_partition(
            InverseLength::new(nu_h),
            InverseLength::new(nu_d),
            temp,
            Dimensionless::new(scale),
        )
        .map_err(lab_err)?;
        simple_curve.push((t, simple.value()));
        partition_curve.push((t, partition.value()));
    }

    // Diagnostic image: C-H / C-D absorption sticks (top/bottom halves).
    let (w, h) = (256_usize, 128_usize);
    let mut field = Vec::with_capacity(w * h);
    let width_cm = 60.0; // Lorentzian HWHM in cm^-1
    let nu_h_cm = nu_h / 100.0;
    let nu_d_cm = nu_d / 100.0;
    for j in 0..h {
        let is_h = j < h / 2;
        let center = if is_h { nu_h_cm } else { nu_d_cm };
        for i in 0..w {
            let wavenumber_cm = 1800.0 + 1400.0 * (i as f64 + 0.5) / w as f64;
            let delta = wavenumber_cm - center;
            let value = 1.0 / (1.0 + (delta / width_cm).powi(2));
            field.push(value);
        }
    }
    let image = LabImage::false_color(
        "isotope_absorption",
        "Relative IR absorbance (1) of C-H (upper half) and C-D (lower half) stretches, 1800..3200 cm^-1, range 0..1",
        w,
        h,
        &field,
        (0.0, 1.0),
    )?;

    // Check 1: equal-wavenumber limit gives ratio 1.
    let equal = InverseLength::new(250_000.0);
    let eq_simple = kinetic_ratio_simple(
        equal,
        equal,
        Temperature::new(t_ref),
        Dimensionless::new(1.0),
    )
    .map_err(lab_err)?;
    let eq_partition = kinetic_ratio_partition(
        equal,
        equal,
        Temperature::new(t_ref),
        Dimensionless::new(1.0),
    )
    .map_err(lab_err)?;
    let equal_err = (eq_simple.value() - 1.0)
        .abs()
        .max((eq_partition.value() - 1.0).abs());

    // Check 2: partition ratio against a direct truncated sum of Boltzmann levels.
    let q_h = harmonic_partition_numeric(nu_h, t_ref)?;
    let q_d = harmonic_partition_numeric(nu_d, t_ref)?;
    let expected_partition = q_d / q_h;
    let model_partition = partition_curve_value(nu_h, nu_d, t_ref, scale)?;

    // Check 3: simple ratio against the measured C-H cleavage KIE range.
    let model_simple = simple_curve_value(nu_h, nu_d, t_ref, scale)?;

    // Check 4: T0 and T1 agree within 10 % (card L1).
    let checks = vec![
        Check::absolute(
            "equal-wavenumber ratio error (1)",
            ISOTOPE_TERMS,
            (
                Evidence::Invariant,
                "k_H/k_D = 1 when the two wavenumbers are equal",
            ),
            equal_err,
            0.0,
            0.0,
        ),
        Check::relative(
            "harmonic partition ratio at 298.15 K (1)",
            ISOTOPE_TERMS,
            (
                Evidence::Analytic,
                "truncated sum of Boltzmann factors of the harmonic oscillator (400 levels)",
            ),
            model_partition,
            expected_partition,
            1e-9,
        ),
        Check::absolute(
            "simple KIE at 298.15 K vs measured 6-7 (1)",
            ISOTOPE_TERMS,
            (
                Evidence::Measured,
                "measured C-H bond cleavage KIE about 6-7 at room temperature (literature; unverified)",
            ),
            model_simple,
            6.5,
            0.65,
        ),
        Check::relative(
            "T0 vs T1 ratio (1)",
            ISOTOPE_TERMS,
            (
                Evidence::Analytic,
                "simple zero-point expression within 10% of the harmonic partition ratio (card L1)",
            ),
            model_simple,
            model_partition,
            0.10,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "kie_simple",
                "temperature (K)",
                "k_H / k_D (1)",
                simple_curve,
            ),
            Series::new(
                "kie_partition",
                "temperature (K)",
                "k_H / k_D (1)",
                partition_curve,
            ),
        ],
        checks,
        ..LabOutput::default()
    })
}

fn simple_curve_value(
    nu_h: f64,
    nu_d: f64,
    temperature_k: f64,
    scale: f64,
) -> Result<f64, LabError> {
    Ok(kinetic_ratio_simple(
        InverseLength::new(nu_h),
        InverseLength::new(nu_d),
        Temperature::new(temperature_k),
        Dimensionless::new(scale),
    )
    .map_err(lab_err)?
    .value())
}

fn partition_curve_value(
    nu_h: f64,
    nu_d: f64,
    temperature_k: f64,
    scale: f64,
) -> Result<f64, LabError> {
    Ok(kinetic_ratio_partition(
        InverseLength::new(nu_h),
        InverseLength::new(nu_d),
        Temperature::new(temperature_k),
        Dimensionless::new(scale),
    )
    .map_err(lab_err)?
    .value())
}

// ---------------------------------------------------------------------------
// 10. Chirality
// ---------------------------------------------------------------------------

fn chirality(p: &ParamSet) -> Result<LabOutput, LabError> {
    let specific_base = param(p, "chem.chirality.specific_rotation")?;
    let rotation_scale = param(p, "chem.chirality.rotation_scale")?;
    let concentration = param(p, "chem.chirality.concentration")?;
    let path = param(p, "chem.chirality.path_length")?;
    let specific = SpecificRotation::new(specific_base * rotation_scale);

    let mut vs_path = Vec::new();
    for i in 0..=80 {
        let l = 2.0 * path * i as f64 / 80.0;
        let alpha = biot_rotation(specific, Length::new(l), Density::new(concentration))
            .map_err(lab_err)?;
        vs_path.push((l, alpha.value() * 180.0 / PI));
    }
    let mut dispersion = Vec::new();
    for i in 0..=80 {
        let nm = 400.0 + 300.0 * i as f64 / 80.0;
        let s = rotatory_dispersion(
            specific,
            Length::new(nm * 1e-9),
            Length::new(SODIUM_D_WAVELENGTH),
        )
        .map_err(lab_err)?;
        dispersion.push((nm, s.value()));
    }

    // Camera image: polariscope wedge between crossed polarisers.
    let (w, h) = (256_usize, 160_usize);
    let mut xyz = vec![[0.0_f64; 3]; w * h];
    for i in 0..w {
        let frac = i as f64 / (w - 1) as f64;
        let local_conc = concentration * (0.05 + 0.95 * frac);
        let color = xyz_of(|nm| {
            let s = rotatory_dispersion(
                specific,
                Length::new(nm * 1e-9),
                Length::new(SODIUM_D_WAVELENGTH),
            )
            .unwrap_or(SpecificRotation::new(0.0));
            let alpha = biot_rotation(s, Length::new(path), Density::new(local_conc))
                .unwrap_or(Dimensionless::new(0.0));
            alpha.value().sin().powi(2)
        });
        for j in 0..h {
            xyz[j * w + i] = color;
        }
    }
    let white_y = xyz.iter().map(|c| c[1]).fold(0.0_f64, f64::max).max(1e-9);
    let image = LabImage::from_xyz(
        "sucrose_polariscope",
        "Sucrose solution wedge between crossed polarisers (transmitted spectrum sin^2 alpha, Drude dispersion, 0.05..1.0 of the set concentration), white = brightest Y",
        w,
        h,
        &xyz,
        white_y,
    )?;

    // Check 1: path integral of d alpha / ds = [alpha] c by RK4.
    let alpha_model =
        biot_rotation(specific, Length::new(path), Density::new(concentration)).map_err(lab_err)?;
    let steps = 1000;
    let ds = path / steps as f64;
    let mut alpha_num = 0.0_f64;
    for _ in 0..steps {
        let f = specific.value() * concentration;
        let k1 = f;
        let k2 = f;
        let k3 = f;
        let k4 = f;
        alpha_num += ds / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }

    // Check 2: card numeric example (sucrose +66.5 at 1 dm and 0.1 g/mL gives +6.65 deg).
    let legacy = specific_rotation_from_legacy(66.5).map_err(lab_err)?;
    let example_alpha =
        biot_rotation(legacy, Length::new(0.1), Density::new(100.0)).map_err(lab_err)?;
    let example_deg = example_alpha.value() * 180.0 / PI;

    // Check 3: enantiomer antisymmetry and racemic zero.
    let alpha_d = rotation_of(
        specific,
        Length::new(path),
        Density::new(concentration),
        Handedness::Dextrorotatory,
    )
    .map_err(lab_err)?
    .value();
    let alpha_l = rotation_of(
        specific,
        Length::new(path),
        Density::new(concentration),
        Handedness::Levorotatory,
    )
    .map_err(lab_err)?
    .value();
    let alpha_rac = rotation_of(
        specific,
        Length::new(path),
        Density::new(concentration),
        Handedness::Racemic,
    )
    .map_err(lab_err)?
    .value();
    let symmetry_err = (alpha_d + alpha_l).abs().max(alpha_rac.abs());

    // Check 4: linearity in concentration and path length.
    let alpha_2c = biot_rotation(
        specific,
        Length::new(path),
        Density::new(2.0 * concentration),
    )
    .map_err(lab_err)?
    .value();
    let alpha_2l = biot_rotation(
        specific,
        Length::new(2.0 * path),
        Density::new(concentration),
    )
    .map_err(lab_err)?
    .value();
    let lin_err = ((alpha_2c - 2.0 * alpha_model.value()).abs()
        / (2.0 * alpha_model.value().abs()).max(1e-30))
    .max(
        (alpha_2l - 2.0 * alpha_model.value()).abs() / (2.0 * alpha_model.value().abs()).max(1e-30),
    );

    let checks = vec![
        Check::relative(
            "Biot rotation from path integral (rad)",
            CHIRAL_TERMS,
            (
                Evidence::Analytic,
                "numerical integration of d alpha/ds = [alpha] c along the path",
            ),
            alpha_model.value(),
            alpha_num,
            1e-9,
        ),
        Check::absolute(
            "sucrose numeric example (deg)",
            CHIRAL_TERMS,
            (
                Evidence::Analytic,
                "Biot alpha = [alpha] l c for [alpha]=+66.5, l=1 dm, c=0.1 g/mL",
            ),
            example_deg,
            6.65,
            1e-9,
        ),
        Check::absolute(
            "enantiomer / racemate rotation error (rad)",
            CHIRAL_TERMS,
            (
                Evidence::Invariant,
                "enantiomers have opposite rotations and a racemate has zero rotation",
            ),
            symmetry_err,
            0.0,
            0.0,
        ),
        Check::absolute(
            "linearity error in concentration and path (1)",
            CHIRAL_TERMS,
            (
                Evidence::Analytic,
                "alpha is linear in l and c (doubling either doubles alpha)",
            ),
            lin_err,
            0.0,
            1e-12,
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "rotation_vs_path",
                "path length (m)",
                "rotation angle (deg)",
                vs_path,
            ),
            Series::new(
                "rotatory_dispersion",
                "wavelength (nm)",
                "specific rotation (rad m^2 kg^-1)",
                dispersion,
            ),
        ],
        checks,
        ..LabOutput::default()
    })
}
