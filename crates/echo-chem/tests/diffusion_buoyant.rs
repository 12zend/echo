//! Buoyancy-accelerated jet (Roper-type similarity transform): the constant-velocity limit against
//! the uniform jet, the fuel-flux identity of the similarity solution, the independence of the
//! tip height from the buoyancy, the Péclet refusal, and a finite-volume solution of the full
//! axisymmetric equation with radial velocity `v = −(r/2) du/dz`.
//!
//! Test values (not from a source): a = 5 mm, U0 = 0.2 m/s (finite-volume test) or 0.012 m/s
//! (Péclet refusal), D = 2e-5 m²/s, T_f/T_∞ = 1400/300 (g_eff ≈ 36 m s⁻²; unverified form).
//!
//! Terms: PH-12-004

use echo_chem::combustion::diffusion::Diffusivity;
use echo_chem::combustion::diffusion::buoyant::{BuoyantJet, PECLET_MIN};
use echo_chem::combustion::diffusion::hankel::SimilarityTable;
use echo_chem::combustion::diffusion::mixture::FuelJet;
use echo_core::units::{Dimensionless, Length, Temperature, Velocity};

const A: f64 = 0.005;
const D: f64 = 2.0e-5;
const Z_ST: f64 = 0.0551_87; // CH4/air, from the molar masses (see the mixture tests)

fn jet(u0: f64, t_flame: f64) -> BuoyantJet {
    BuoyantJet::new(
        Length::new(A),
        Velocity::new(u0),
        Diffusivity::new(D),
        Temperature::new(t_flame),
        Temperature::new(300.0),
    )
    .expect("valid jet")
}

/// With no buoyancy the jet is the uniform jet: the same mixture fraction at every point.
#[test]
fn constant_velocity_limit_reproduces_the_uniform_jet() {
    let u0 = 0.2;
    let b = jet(u0, 300.0); // g_eff = 0
    let uniform =
        FuelJet::new(Length::new(A), Velocity::new(u0), Diffusivity::new(D)).expect("valid");
    for &z in &[0.002, 0.006, 0.012] {
        for &r in &[0.0, 0.001, 0.003, 0.006] {
            let zb = b
                .mixture_fraction(Length::new(r), Length::new(z))
                .expect("valid")
                .value();
            let zu = echo_chem::combustion::diffusion::mixture::mixture_fraction(
                &uniform,
                Length::new(r),
                Length::new(z),
            )
            .expect("valid")
            .value();
            assert!((zb - zu).abs() < 1e-10, "z = {z}, r = {r}: {zb} vs {zu}");
        }
    }
    assert!(b.effective_gravity().value().abs() < 1e-12);
}

/// The similarity solution carries the fuel flux `∫ 2π r u Z dr = π a² U0` at every height, as
/// `2π R² u ∫ ξ Z dξ` with `∫ ξ Z dξ = 1/2` (the table quadrature must reproduce it).
#[test]
fn similarity_solution_conserves_the_fuel_flux() {
    let u0 = 0.2;
    let g = jet(u0, 1400.0);
    let table = SimilarityTable::new(6.0, 0.05, 0.03, 0.05).expect("valid");
    let flux_exact = std::f64::consts::PI * A * A * u0;
    for &z in &[0.01, 0.015, 0.02] {
        let row = g.row(&table, Length::new(z)).expect("valid");
        let xi = table.xi();
        // Simpson in ξ on the table grid (even number of intervals); ξ Z is negligible at ξ_max.
        let h = xi[1] - xi[0];
        let last = xi.len() - 1;
        let mut sum = 0.0;
        for k in 0..=last {
            let w = if k == 0 || k == last {
                1.0
            } else if k % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += w * xi[k] * row[k];
        }
        let sum = sum * h / 3.0;
        let r_z = g.radius(Length::new(z)).expect("valid").value();
        let u = g.velocity(Length::new(z)).expect("valid").value();
        let flux = 2.0 * std::f64::consts::PI * r_z * r_z * u * sum;
        assert!(
            (flux - flux_exact).abs() / flux_exact < 1e-4,
            "z = {z}: flux {flux} vs {flux_exact}"
        );
    }
}

/// The tip height is `τ_f U0 a²/D` with no dependence on the buoyancy, and the flame sheet
/// vanishes at the tip (refused above it).
#[test]
fn tip_height_does_not_depend_on_the_buoyancy() {
    let zst = Dimensionless::new(Z_ST);
    let u0 = 0.2;
    let uniform = jet(u0, 300.0).flame_height(zst).expect("valid").value();
    let buoyant = jet(u0, 1400.0).flame_height(zst).expect("valid").value();
    assert_eq!(uniform, buoyant);
    let tau_f = 1.0 / (4.0 * (1.0 / (1.0 - Z_ST)).ln());
    let closed = tau_f * u0 * A * A / D;
    assert!(
        (buoyant - closed).abs() / closed < 1e-12,
        "tip {buoyant} vs {closed}"
    );
    // With buoyancy the sheet is narrower at the same height (R(z) shrinks).
    let z = 0.005;
    let sheet_uniform = jet(u0, 300.0)
        .sheet_radius(Length::new(z), zst)
        .expect("valid")
        .value();
    let sheet_buoyant = jet(u0, 1400.0)
        .sheet_radius(Length::new(z), zst)
        .expect("valid")
        .value();
    assert!(
        sheet_buoyant < sheet_uniform,
        "{sheet_buoyant} vs {sheet_uniform}"
    );
    // Above the tip there is no sheet.
    assert!(
        jet(u0, 1400.0)
            .sheet_radius(Length::new(closed * 1.05), zst)
            .is_err()
    );
}

/// `Pe(0) = a U0 / D`, and the solution is refused where the local Péclet number is below
/// `PECLET_MIN`.
#[test]
fn peclet_number_and_refusal() {
    let u0 = 0.012;
    let b = jet(u0, 1400.0);
    let pe0 = b.peclet(Length::new(0.0)).expect("valid").value();
    assert!((pe0 - A * u0 / D).abs() < 1e-9, "Pe(0) = {pe0}");
    assert!(pe0 < PECLET_MIN);
    assert!(
        b.mixture_fraction(Length::new(0.0), Length::new(1e-4))
            .is_err()
    );
    // Far enough up, Pe is large and the solution is given.
    assert!(
        b.mixture_fraction(Length::new(0.0), Length::new(0.02))
            .is_ok()
    );
}

/// Snapshot of the finite-volume profile: the height `z` and `Z` on the cell centres.
type Snapshot = (f64, Vec<f64>);

/// Cell centres, snapshots, and the largest relative drift of the discrete fuel flux.
type FiniteVolumeResult = (Vec<f64>, Vec<Snapshot>, f64);

/// Finite-volume solution of `∂_z(uZ) + (1/r)∂_r(r v Z) = (D/r) ∂_r(r ∂_r Z)` with the plug-flow
/// radial velocity `v = −(r/2) du/dz`, explicit in `z` with upwind advection. Returns the cell
/// centres and the snapshots `(z, Z)`.
fn finite_volume(
    u0: f64,
    g: f64,
    dr: f64,
    r_max: f64,
    z_end: f64,
    targets: &[f64],
) -> FiniteVolumeResult {
    let nr = (r_max / dr).round() as usize;
    let face: Vec<f64> = (0..=nr).map(|i| i as f64 * dr).collect();
    let centre: Vec<f64> = (0..nr).map(|i| (i as f64 + 0.5) * dr).collect();
    let w: Vec<f64> = (0..nr)
        .map(|i| 0.5 * (face[i + 1] * face[i + 1] - face[i] * face[i]))
        .collect();
    let mut z_field: Vec<f64> = centre
        .iter()
        .map(|&r| if r < A { 1.0 } else { 0.0 })
        .collect();
    let mut uz: Vec<f64> = z_field.iter().map(|&c| u0 * c).collect();
    let u_of = |z: f64| (u0 * u0 + 2.0 * g * z).sqrt();
    let vmax = 0.5 * r_max * g / u0;
    let dz = (0.2 * dr / vmax).min(0.05 * u0 * dr * dr / D);
    let mut z = 0.0;
    let mut out = Vec::new();
    let mut next_target = 0;
    let flux0: f64 = (0..nr).map(|c| w[c] * uz[c]).sum();
    let mut max_flux_drift: f64 = 0.0;
    while z < z_end && next_target <= targets.len() {
        if next_target < targets.len() && z >= targets[next_target] {
            out.push((z, z_field.clone()));
            next_target += 1;
        }
        let u_mid = u_of(z + 0.5 * dz);
        let du = g / u_mid;
        let v: Vec<f64> = face.iter().map(|&r| -0.5 * r * du).collect();
        let mut gf = vec![0.0; nr + 1];
        let mut hf = vec![0.0; nr + 1];
        for i in 1..=nr {
            let r = face[i];
            // advective flux r v Z, upwind (v < 0 everywhere: the cell on the outer side)
            let up = if v[i] < 0.0 {
                if i < nr { z_field[i] } else { 0.0 }
            } else {
                z_field[i - 1]
            };
            gf[i] = r * v[i] * up;
            if i < nr {
                hf[i] = r * D * (z_field[i] - z_field[i - 1]) / dr;
            } else {
                hf[i] = r * D * (0.0 - z_field[nr - 1]) / dr;
            }
        }
        let z_next = z + dz;
        let u_new = u_of(z_next);
        for c in 0..nr {
            uz[c] += dz * (-(gf[c + 1] - gf[c]) + (hf[c + 1] - hf[c])) / w[c];
            z_field[c] = uz[c] / u_new;
        }
        let flux: f64 = (0..nr).map(|c| w[c] * uz[c]).sum();
        max_flux_drift = max_flux_drift.max(((flux - flux0) / flux0).abs());
        z = z_next;
    }
    (centre, out, max_flux_drift)
}

/// Sheet radius of the finite-volume profile: where `Z` crosses `Z_st` going outward.
fn fv_sheet_radius(centre: &[f64], z: &[f64], dr: f64) -> f64 {
    for i in 1..z.len() {
        if z[i] < Z_ST {
            let (r0, z0, z1) = (centre[i - 1], z[i - 1], z[i]);
            return r0 + (z0 - Z_ST) / (z0 - z1) * dr;
        }
    }
    f64::NAN
}

/// The finite-volume solution agrees with the similarity transform on the axis and at the sheet,
/// and the discrete fuel flux is conserved to round-off. The error falls when the grid is refined.
#[test]
fn finite_volume_agrees_with_the_similarity_transform() {
    let u0 = 0.2;
    let g = 9.806_65 * (1400.0 / 300.0 - 1.0);
    let b = jet(u0, 1400.0);
    let targets = [0.005, 0.010];
    let mut errors = Vec::new();
    for &n_cells in &[50.0, 100.0, 200.0] {
        let dr = A / n_cells;
        let (centre, snaps, drift) = finite_volume(u0, g, dr, 0.02, 0.0105, &targets);
        assert!(drift < 1e-9, "fuel flux drift {drift}");
        let mut e_axis: f64 = 0.0;
        let mut e_sheet: f64 = 0.0;
        for (z, zf) in &snaps {
            let analytic_axis = b
                .mixture_fraction(Length::new(0.5 * dr), Length::new(*z))
                .expect("valid")
                .value();
            e_axis = e_axis.max((zf[0] - analytic_axis).abs());
            let analytic_sheet = b
                .sheet_radius(Length::new(*z), Dimensionless::new(Z_ST))
                .expect("valid")
                .value();
            let numeric_sheet = fv_sheet_radius(&centre, zf, dr);
            e_sheet = e_sheet.max(((numeric_sheet - analytic_sheet) / analytic_sheet).abs());
        }
        errors.push((dr, e_axis, e_sheet));
    }
    for &(dr, ea, es) in &errors {
        eprintln!("FV dr = {dr:e}: axis error {ea:e}, sheet relative error {es:e}");
    }
    let (_, ea_c, es_c) = errors[0];
    let (_, ea_f, es_f) = errors[2];
    assert!(ea_f < ea_c, "axis error did not fall: {ea_c} -> {ea_f}");
    assert!(es_f < es_c, "sheet error did not fall: {es_c} -> {es_f}");
    assert!(es_f < 0.05, "finest sheet error {es_f}");
    assert!(ea_f < 0.02, "finest axis error {ea_f}");
}
