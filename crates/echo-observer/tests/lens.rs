//! Sequential lens tests (T-0027).
//!
//! Expected values come from closed-form lensmaker formulas, the Sellmeier
//! indices of N-BK7 at the F, d and C lines, and the Liouville invariant of
//! the canonical phase-space volume. They are not obtained by re-running the
//! implementation on the same expression.
//!
//! Terms: PH-08-041, PH-08-042, PH-08-047

use std::path::PathBuf;

use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_observer::lens::{Lens, Medium, Ray, Surface, TraceOutcome};
use echo_optmat::dispersion::Glass;

/// Wavelengths (metres): F line, d line, C line.
const LAMBDA_F: f64 = 486.1327e-9;
const LAMBDA_D: f64 = 587.5618e-9;
const LAMBDA_C: f64 = 656.2725e-9;

fn data_dir() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/optics"))
}

fn glass_dir() -> PathBuf {
    data_dir().join("glass")
}

fn load_bk7() -> Glass {
    Glass::load(&glass_dir().join("N-BK7.toml")).expect("N-BK7 glass file")
}

fn load_test_lens() -> Lens {
    Lens::load(
        &data_dir().join("lenses/test_biconvex_bk7.toml"),
        &glass_dir(),
    )
    .expect("test prescription")
}

/// Thick-lens focal length (lensmaker formula, with thickness `t`), measured
/// from the principal plane. Standard convention: R1 > 0, R2 < 0 for a biconvex lens.
fn thick_lens_focal_length(n: f64, r1: f64, r2: f64, t: f64) -> f64 {
    let power = (n - 1.0) * (1.0 / r1 - 1.0 / r2 + (n - 1.0) * t / (n * r1 * r2));
    1.0 / power
}

fn rel_err(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// Two-surface biconvex lens with zero thickness, built in memory.
fn thin_biconvex(glass: &Glass) -> Lens {
    let surfaces = vec![
        Surface {
            radius: Length::new(0.05),
            thickness: Length::new(0.0),
            medium_after: Medium::Glass(glass.clone()),
            semi_aperture: Length::new(0.0125),
        },
        Surface {
            radius: Length::new(-0.05),
            thickness: Length::new(0.0),
            medium_after: Medium::Air,
            semi_aperture: Length::new(0.0125),
        },
    ];
    Lens::from_parts("thin_biconvex", surfaces, 0).expect("valid lens")
}

#[test]
fn thin_lens_focal_length_matches_lensmaker() {
    let glass = load_bk7();
    let lens = thin_biconvex(&glass);
    let n = glass
        .refractive_index(Length::new(LAMBDA_D))
        .expect("d-line in range");
    // Thin lens: 1/f = (n - 1)(1/R1 - 1/R2).
    let f_expected = 1.0 / ((n - 1.0) * (1.0 / 0.05 - 1.0 / -0.05));
    let f = lens
        .paraxial(Length::new(LAMBDA_D))
        .expect("paraxial")
        .effective_focal_length
        .value();
    assert!(
        rel_err(f, f_expected) < 1.0e-9,
        "f = {f}, lensmaker = {f_expected}"
    );
}

#[test]
fn thick_lens_focal_and_back_focal_length_match_formulas() {
    let glass = load_bk7();
    let lens = load_test_lens();
    let n = glass
        .refractive_index(Length::new(LAMBDA_D))
        .expect("d-line in range");
    let (r1, r2, t) = (0.05, -0.05, 0.005);
    let f_expected = thick_lens_focal_length(n, r1, r2, t);
    // Back focal length from the principal plane: BFL = f (1 - (n - 1) t / (n R1)).
    let bfl_expected = f_expected * (1.0 - (n - 1.0) * t / (n * r1));

    let p = lens.paraxial(Length::new(LAMBDA_D)).expect("paraxial");
    let f = p.effective_focal_length.value();
    let bfl = p.back_focal_length.value();
    assert!(
        rel_err(f, f_expected) < 1.0e-9,
        "f = {f}, thick = {f_expected}"
    );
    assert!(
        rel_err(bfl, bfl_expected) < 1.0e-9,
        "bfl = {bfl}, thick = {bfl_expected}"
    );
}

#[test]
fn axial_chromatic_aberration_matches_thick_lens_with_nf_nc() {
    let glass = load_bk7();
    let lens = load_test_lens();
    let (r1, r2, t) = (0.05, -0.05, 0.005);

    let n_f = glass.refractive_index(Length::new(LAMBDA_F)).expect("F");
    let n_c = glass.refractive_index(Length::new(LAMBDA_C)).expect("C");
    let f_f_expected = thick_lens_focal_length(n_f, r1, r2, t);
    let f_c_expected = thick_lens_focal_length(n_c, r1, r2, t);
    let diff_expected = f_f_expected - f_c_expected;

    let f_f = lens
        .paraxial(Length::new(LAMBDA_F))
        .expect("paraxial F")
        .effective_focal_length
        .value();
    let f_c = lens
        .paraxial(Length::new(LAMBDA_C))
        .expect("paraxial C")
        .effective_focal_length
        .value();
    assert!(rel_err(f_f, f_f_expected) < 1.0e-9);
    assert!(rel_err(f_c, f_c_expected) < 1.0e-9);
    assert!(
        rel_err(f_f - f_c, diff_expected) < 1.0e-9,
        "f_F - f_C = {}, thick = {diff_expected}",
        f_f - f_c
    );
}

/// Axial crossing of a traced ray with the optical axis (x = 0 in the
/// meridional plane y = 0), reported as an absolute z in lens coordinates.
fn axial_crossing(ray: &Ray) -> f64 {
    let p = ray.origin.map(|l| l.value());
    let d = ray.direction;
    let s = -p[0] / d[0];
    p[2] + s * d[2]
}

#[test]
fn marginal_rays_focus_closer_than_paraxial() {
    let lens = load_test_lens();
    let lambda = Length::new(LAMBDA_D);
    let indices = lens.refractive_indices(lambda).expect("indices");
    let bfl = lens
        .paraxial(lambda)
        .expect("paraxial")
        .back_focal_length
        .value();
    let last_vertex_z: f64 = lens.surfaces()[..lens.surfaces().len() - 1]
        .iter()
        .map(|s| s.thickness.value())
        .sum();
    let z_paraxial = last_vertex_z + bfl;

    let mut previous = f64::INFINITY;
    let mut crossings = Vec::new();
    for &h in &[0.0001, 0.002, 0.005, 0.0115] {
        let ray = Ray {
            origin: [Length::new(h), Length::new(0.0), Length::new(-0.05)],
            direction: [0.0, 0.0, 1.0],
        };
        let out = match lens.trace(&ray, &indices) {
            TraceOutcome::Transmitted(r) => r,
            other => panic!("ray at h = {h} not transmitted: {other:?}"),
        };
        let z = axial_crossing(&out);
        // Focus moves toward the lens as the height grows.
        assert!(
            z < previous,
            "h = {h}: z = {z} not below previous {previous}"
        );
        previous = z;
        crossings.push((h, z));
    }
    // Near-axis rays reproduce the paraxial focus (spherical aberration is O(h^2)).
    let (h0, z0) = crossings[0];
    assert!(h0 < 1.0e-3);
    assert!(
        (z0 - z_paraxial).abs() < 1.0e-6,
        "near-axis focus {z0} vs paraxial {z_paraxial}"
    );
    // Marginal focus is in front of the paraxial focus (positive lens, undercorrected).
    assert!(previous < z_paraxial);
}

#[test]
fn ray_outside_semi_aperture_is_blocked() {
    let lens = load_test_lens();
    let indices = lens
        .refractive_indices(Length::new(LAMBDA_D))
        .expect("indices");
    let ray = Ray {
        origin: [Length::new(0.02), Length::new(0.0), Length::new(-0.05)],
        direction: [0.0, 0.0, 1.0],
    };
    assert_eq!(
        lens.trace(&ray, &indices),
        TraceOutcome::Blocked { surface: 0 }
    );
}

/// Reverses the lens: surfaces in reverse order, radii flipped, and each
/// thickness and medium moved to the matching interface. The reversed lens is
/// traced in its own frame, whose z axis is `z' = z_last - z`.
fn reversed(lens: &Lens) -> Lens {
    let s = lens.surfaces();
    let n = s.len();
    let surfaces: Vec<Surface> = (0..n)
        .map(|k| {
            let j = n - 1 - k;
            let before = if j == 0 {
                Medium::Air
            } else {
                s[j - 1].medium_after.clone()
            };
            let thickness = if k + 1 < n {
                s[j - 1].thickness
            } else {
                Length::new(0.0)
            };
            Surface {
                radius: Length::new(-s[j].radius.value()),
                thickness,
                medium_after: before,
                semi_aperture: s[j].semi_aperture,
            }
        })
        .collect();
    Lens::from_parts("reversed", surfaces, n - 1 - lens.aperture_stop()).expect("valid")
}

/// Canonical phase-space volume `dx dy dp dq` (n = 1), with `p = d_x`, `q = d_y`.
/// Its measure is `n^2 cos(theta) dA dOmega` per the étendue, so conservation
/// of this volume is étendue conservation.
#[test]
fn etendue_is_conserved_through_lens_monte_carlo() {
    const SAMPLES: u32 = 4_000_000;
    // Input set: disk of radius A in (x, y) times disk of radius S in (p, q).
    // Both are inside the clear aperture and the lens does not vignette them.
    let a = 0.002_f64;
    let s_max = 0.02_f64;
    let v_in = (std::f64::consts::PI * a * a) * (std::f64::consts::PI * s_max * s_max);

    let lens = load_test_lens();
    let lambda = Length::new(LAMBDA_D);
    let indices = lens.refractive_indices(lambda).expect("indices");
    let back = reversed(&lens);
    let back_indices = back.refractive_indices(lambda).expect("indices");
    let z_last: f64 = lens.surfaces()[..lens.surfaces().len() - 1]
        .iter()
        .map(|s| s.thickness.value())
        .sum();

    let z_in = -0.02_f64;
    let z_out = z_last + 0.03;
    let x_box = 0.006_f64;
    let p_box = 0.08_f64;

    let rng = Rng::new(0x27_0027, 0);
    let uni = |i: u32, k: u32| -> f64 { 2.0 * rng.uniform_f64(0, i, k) - 1.0 };

    // Sanity 1: every ray of the input set is transmitted, and its image lies
    // inside the output sampling box (otherwise the MC would undercount).
    let mut checked = 0_u32;
    let mut max_image = [0.0_f64; 4];
    let mut i = 0_u32;
    while checked < 20_000 {
        let x = a * uni(i, 0);
        let y = a * uni(i, 1);
        let p = s_max * uni(i, 2);
        let q = s_max * uni(i, 3);
        i += 1;
        if x * x + y * y > a * a || p * p + q * q > s_max * s_max {
            continue;
        }
        checked += 1;
        let dz = (1.0 - p * p - q * q).sqrt();
        let ray = Ray {
            origin: [Length::new(x), Length::new(y), Length::new(z_in)],
            direction: [p, q, dz],
        };
        match lens.trace(&ray, &indices) {
            TraceOutcome::Transmitted(out) => {
                // Propagate to the output plane for the box check.
                let o = out.origin.map(|l| l.value());
                let d = out.direction;
                let t = (z_out - o[2]) / d[2];
                let xo = o[0] + t * d[0];
                let yo = o[1] + t * d[1];
                max_image[0] = max_image[0].max(xo.abs());
                max_image[1] = max_image[1].max(yo.abs());
                max_image[2] = max_image[2].max(d[0].abs());
                max_image[3] = max_image[3].max(d[1].abs());
            }
            other => panic!("input ray not transmitted: {other:?}"),
        }
    }
    assert!(
        max_image[0] < x_box && max_image[1] < x_box,
        "{max_image:?}"
    );
    assert!(
        max_image[2] < p_box && max_image[3] < p_box,
        "{max_image:?}"
    );

    // Monte Carlo: sample the output box, reverse-trace each ray, and count the
    // rays that come back inside the input set.
    let v_box = (2.0 * x_box) * (2.0 * x_box) * (2.0 * p_box) * (2.0 * p_box);
    let mut hits = 0_u64;
    for i in 0..SAMPLES {
        let x = x_box * uni(i, 0);
        let y = x_box * uni(i, 1);
        let p = p_box * uni(i, 2);
        let q = p_box * uni(i, 3);
        if p * p + q * q >= 1.0 {
            continue;
        }
        let dz = (1.0 - p * p - q * q).sqrt();
        // Reverse ray in the reversed frame (z' = z_last - z): direction -d in
        // physical coordinates, which is (-p, -q, +dz) after the z flip.
        let ray = Ray {
            origin: [Length::new(x), Length::new(y), Length::new(z_last - z_out)],
            direction: [-p, -q, dz],
        };
        let out = match back.trace(&ray, &back_indices) {
            TraceOutcome::Transmitted(r) => r,
            _ => continue,
        };
        // Propagate to the input plane, z' = z_last - z_in.
        let o = out.origin.map(|l| l.value());
        let u = out.direction;
        let t = (z_last - z_in - o[2]) / u[2];
        let x_in = o[0] + t * u[0];
        let y_in = o[1] + t * u[1];
        // Forward input direction is -(reverse direction), with dz restored.
        let p_in = -u[0];
        let q_in = -u[1];
        if x_in * x_in + y_in * y_in <= a * a && p_in * p_in + q_in * q_in <= s_max * s_max {
            hits += 1;
        }
    }

    let f = hits as f64 / SAMPLES as f64;
    let v_out = v_box * f;
    let sigma = v_box * (f * (1.0 - f) / SAMPLES as f64).sqrt();
    assert!(
        (v_out - v_in).abs() < 5.0 * sigma,
        "output volume {v_out:e} vs input {v_in:e}, sigma {sigma:e}"
    );
}
