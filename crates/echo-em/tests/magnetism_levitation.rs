//! Tests for Earnshaw's theorem, diamagnetic levitation and the Rosensweig
//! instability (PH-07-021, PH-07-063, PH-07-071).

use echo_core::units::{Acceleration, Density, InverseLength, Length, Temperature, Volume};
use echo_em::magnetism::constants::MU_0_CARD;
use echo_em::magnetism::dipole::dipole_field_at;
use echo_em::magnetism::ferrofluid::{
    FerrofluidSurface, initial_susceptibility, langevin_magnetization,
};
use echo_em::magnetism::levitation::{
    axial_diamagnetic_net_force_per_volume, cylinder_levitation_height, diamagnetic_force,
    gradient_b_squared, laplacian_b_squared, levitation_required_b_db_dz,
};
use echo_em::magnetism::magnet::CylinderMagnet;
use echo_em::magnetism::{
    MagneticDipoleMoment, MagneticFieldStrength, MagneticFluxDensity, MagnetismError,
    Magnetization, SurfaceTension,
};
use echo_em::plasma::NumberDensity;
use echo_em::plasma::constants::MU_0;

fn dipole_field(
    m: [f64; 3],
) -> impl Fn([f64; 3]) -> Result<[MagneticFluxDensity; 3], MagnetismError> {
    move |p| {
        dipole_field_at(
            [
                MagneticDipoleMoment::new(m[0]),
                MagneticDipoleMoment::new(m[1]),
                MagneticDipoleMoment::new(m[2]),
            ],
            [Length::new(0.0); 3],
            [Length::new(p[0]), Length::new(p[1]), Length::new(p[2])],
        )
    }
}

/// Earnshaw: for a fixed dipole the energy U = -m . B is harmonic (nabla^2 U = 0)
/// away from the source, so its Hessian has zero trace and cannot be positive definite.
#[test]
fn earnshaw_fixed_dipole_energy_is_harmonic() {
    let m_field = [0.8, -0.5, 1.2];
    let m_probe = [0.3, 0.9, -0.4];
    let field = dipole_field(m_field);
    let u = |p: [f64; 3]| -> f64 {
        let b = field(p).expect("field");
        -(m_probe[0] * b[0].value() + m_probe[1] * b[1].value() + m_probe[2] * b[2].value())
    };
    let p = [0.45_f64, -0.35, 0.6];
    let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    let scale = u(p).abs() / (r * r);
    let lap = |h: f64| -> f64 {
        let mut sum = 0.0;
        for k in 0..3 {
            let mut pp = p;
            let mut pm = p;
            pp[k] += h;
            pm[k] -= h;
            sum += (u(pp) - 2.0 * u(p) + u(pm)) / (h * h);
        }
        sum
    };
    let l1 = lap(2.0e-2).abs();
    let l2 = lap(1.0e-2).abs();
    let l3 = lap(5.0e-3).abs();
    println!("Laplacian U h=2e-2 {l1}, 1e-2 {l2}, 5e-3 {l3}, scale {scale}");
    // Truncation is O(h^2); the extrapolated value is far below the energy scale.
    assert!(l2 < l1, "not converging: {l1} {l2} {l3}");
    assert!(l3 < l2, "not converging: {l1} {l2} {l3}");
    let extrap = (4.0 * l3 - l2) / 3.0;
    assert!(extrap < 1e-5 * scale, "extrapolated Laplacian {extrap}");
    // Trace zero means at least one Hessian eigenvalue is <= 0: no strict minimum.
    assert!(l3 / scale < 2e-3);
}

/// Diamagnetic body: U = -chi V B^2/(2 mu0) has positive Laplacian because
/// nabla^2(B^2) = 2 |grad B|^2 > 0; also the gradient of B^2 drives the force.
#[test]
fn diamagnetic_potential_has_positive_laplacian_equal_to_two_grad_b_squared() {
    let field = dipole_field([0.6, 0.4, -0.9]);
    let p = [0.35_f64, 0.4, -0.45];
    let lap1 = laplacian_b_squared(&field, p, 2.0e-2).expect("lap");
    let lap2 = laplacian_b_squared(&field, p, 1.0e-2).expect("lap");
    let lap3 = laplacian_b_squared(&field, p, 5.0e-3).expect("lap");
    assert!(lap1 > 0.0 && lap2 > 0.0 && lap3 > 0.0);
    let e1 = (lap1 - lap3).abs();
    let e2 = (lap2 - lap3).abs();
    assert!(e2 < e1);

    // Independent computation of 2 |grad B|^2 from finite differences of B components.
    let h = 1.0e-4;
    let mut grad_norm2 = 0.0;
    for i in 0..3 {
        let mut pp = p;
        let mut pm = p;
        pp[i] += h;
        pm[i] -= h;
        let bp = field(pp).expect("bp");
        let bm = field(pm).expect("bm");
        for j in 0..3 {
            let d = (bp[j].value() - bm[j].value()) / (2.0 * h);
            grad_norm2 += d * d;
        }
    }
    let expect = 2.0 * grad_norm2;
    assert!(
        (lap3 - expect).abs() / expect < 0.03,
        "lap {lap3} vs 2|grad B|^2 {expect}"
    );
    // Force points opposite to grad B^2 for chi < 0.
    let grad = gradient_b_squared(&field, p, 1.0e-4).expect("grad");
    let f = diamagnetic_force(-1.66e-4, Volume::new(1.0e-6), grad).expect("force");
    let dot = f[0].value() * grad[0].value()
        + f[1].value() * grad[1].value()
        + f[2].value() * grad[2].value();
    assert!(dot < 0.0, "diamagnet should be pushed down the gradient");
}

/// Bismuth levitation condition from the card: |B dB/dz| = mu0 rho g / |chi| ~ 726 T^2 m^-1;
/// a small cylinder magnet supports a stable vertical equilibrium, and a denser body
/// falls outside the levitation range.
#[test]
fn bismuth_levitation_condition_and_stable_equilibrium_range() {
    let chi = -1.66e-4;
    let rho = Density::new(9.78e3);
    let g = Acceleration::new(9.80665);
    let req = levitation_required_b_db_dz(chi, rho, g).expect("req");
    let expect = MU_0_CARD * rho.value() * g.value() / chi.abs();
    let req_rel = (req.value() - expect).abs() / expect;
    assert!(req_rel < 1e-6);
    assert!(
        (req.value() - 726.0).abs() / 726.0 < 2e-3,
        "{}",
        req.value()
    );
    println!(
        "bismuth: required |B dB/dz| = {:.4} T^2/m, rel={req_rel:e}",
        req.value()
    );

    let magnet = CylinderMagnet::new(
        Magnetization::new(1.2e6),
        Length::new(5.0e-4),
        Length::new(2.0e-3),
    )
    .expect("magnet");
    let height =
        cylinder_levitation_height(&magnet, chi, rho, g, Length::new(0.01)).expect("equilibrium");
    assert!(height.value() > magnet.length().value() * 0.5);
    assert!(height.value() < 0.003);
    println!("bismuth equilibrium height = {:.6} m", height.value());
    let f0 = axial_diamagnetic_net_force_per_volume(&magnet, chi, rho, g, height).expect("f");
    assert!(f0.abs() < 1e-6, "net force {f0}");
    let dz = 1.0e-6;
    let fp = axial_diamagnetic_net_force_per_volume(
        &magnet,
        chi,
        rho,
        g,
        Length::new(height.value() + dz),
    )
    .expect("f");
    let fm = axial_diamagnetic_net_force_per_volume(
        &magnet,
        chi,
        rho,
        g,
        Length::new(height.value() - dz),
    )
    .expect("f");
    assert!((fp - fm) / (2.0 * dz) < 0.0, "unstable equilibrium");

    // A much denser body needs a larger |B dB/dz| than the magnet provides.
    let heavy = Density::new(3.0e4);
    assert!(matches!(
        cylinder_levitation_height(&magnet, chi, heavy, g, Length::new(0.01)),
        Err(MagnetismError::NoEquilibrium)
    ));
    assert!(matches!(
        levitation_required_b_db_dz(0.0, rho, g),
        Err(MagnetismError::InvalidParameter(_))
    ));
}

/// Rosensweig: critical wavenumber sqrt(rho g / sigma), critical magnetization from
/// the neutral curve, and growth rate negative between the neutral roots above M_c.
#[test]
fn rosensweig_critical_point_and_growth_rate() {
    let rho = Density::new(1200.0);
    let g = Acceleration::new(9.8);
    let sigma = SurfaceTension::new(0.03);
    let r0 = 2.0;
    let ff = FerrofluidSurface::new(rho, g, sigma, r0).expect("params");
    let ell_c = ff.capillary_length().value();
    let ell_expect = (sigma.value() / (rho.value() * g.value())).sqrt();
    assert!((ell_c - ell_expect).abs() / ell_expect < 1e-12);
    assert!((ell_c - 1.60e-3).abs() / 1.60e-3 < 5e-3);
    let kc = ff.critical_wavenumber().value();
    assert!((kc * ell_c - 1.0).abs() < 1e-12);

    // Minimize M_required(k) = sqrt((1+1/r0)(sigma k^2 + rho g)/(mu0 k)) numerically.
    let m_req = |k: f64| -> f64 {
        ((1.0 + 1.0 / r0) * (sigma.value() * k * k + rho.value() * g.value()) / (MU_0 * k)).sqrt()
    };
    let mut best_k = 0.3 * kc;
    let mut best_m = m_req(best_k);
    for i in 1..2000 {
        let k = 0.3 * kc + (3.0 * kc) * i as f64 / 2000.0;
        let m = m_req(k);
        if m < best_m {
            best_m = m;
            best_k = k;
        }
    }
    let mc = ff.critical_magnetization().value();
    assert!(
        (best_k - kc).abs() / kc < 2e-3,
        "minimizer {best_k} vs kc {kc}"
    );
    assert!(
        (best_m - mc).abs() / mc < 1e-6,
        "min {best_m} vs formula {mc}"
    );
    println!(
        "Rosensweig ell_c={ell_c:.6e} m, k_c={kc:.4} 1/m, M_c={mc:.2} A/m, min_k_rel={:.3e}, min_M_rel={:.3e}, k_star={kstar_placeholder:.4}",
        (best_k - kc).abs() / kc,
        (best_m - mc).abs() / mc,
        kstar_placeholder = ff
            .most_unstable_wavenumber(Magnetization::new(1.1 * mc))
            .expect("k*")
            .value()
    );

    // Below critical: stable for all k.
    let m_below = Magnetization::new(0.97 * mc);
    for mult in [0.2, 0.7, 1.0, 2.5, 8.0] {
        let w2 = ff
            .growth_rate_squared(InverseLength::new(mult * kc), m_below)
            .expect("w2");
        assert!(w2.value() > 0.0, "unstable below Mc at k={mult} kc");
    }
    // At critical: zero at k_c and positive off k_c.
    let at_c = ff
        .growth_rate_squared(InverseLength::new(kc), Magnetization::new(mc))
        .expect("w2");
    assert!(
        at_c.value().abs() < 1e-8,
        "omega^2 at critical point {}",
        at_c.value()
    );
    let off_c = ff
        .growth_rate_squared(InverseLength::new(1.5 * kc), Magnetization::new(mc))
        .expect("w2");
    assert!(off_c.value() > 0.0);

    // Above critical: unstable band around k_c; analytic most-unstable k matches a
    // numerical search for the minimum of omega^2(k) = growth^2(k).
    let m_above = Magnetization::new(1.1 * mc);
    let k_star = ff.most_unstable_wavenumber(m_above).expect("k*").value();
    let mut scan_k = k_star;
    let mut min_w2 = f64::INFINITY;
    for i in 1..4000 {
        let k = 0.2 * kc + (3.0 * kc) * i as f64 / 4000.0;
        let w2 = ff
            .growth_rate_squared(InverseLength::new(k), m_above)
            .expect("w2")
            .value();
        if w2 < min_w2 {
            min_w2 = w2;
            scan_k = k;
        }
    }
    assert!(min_w2 < 0.0, "no unstable band above M_c");
    assert!(
        (scan_k - k_star).abs() / k_star < 2e-2,
        "scan k* {scan_k} vs analytic {k_star}"
    );
    assert!(k_star > kc);

    // Langevin magnetization and the low-field susceptibility are consistent.
    let n = NumberDensity::new(5.0e22);
    let moment = MagneticDipoleMoment::new(1.0e-18);
    let temp = Temperature::new(300.0);
    let m_particle = 5.0e4_f64;
    let sat = n.value() * moment.value();
    assert!((sat - m_particle).abs() / m_particle < 1e-12);
    let h = MagneticFieldStrength::new(2.0e2);
    let m = langevin_magnetization(Magnetization::new(m_particle), moment, h, temp).expect("M");
    assert!(m.value() <= m_particle && m.value() > 0.0);
    let chi0 = initial_susceptibility(n, moment, temp).expect("chi0");
    let small_field = MagneticFieldStrength::new(1.0e-2);
    let m_small = langevin_magnetization(Magnetization::new(m_particle), moment, small_field, temp)
        .expect("M small");
    let chi_numeric = m_small.value() / small_field.value();
    assert!(
        (chi_numeric - chi0).abs() / chi0 < 1e-4,
        "chi {chi_numeric} vs {chi0}"
    );
}
