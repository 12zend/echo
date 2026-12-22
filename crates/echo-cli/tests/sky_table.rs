//! Tests of the physical sky table (T-0078).
//!
//! Reference values are independent of the table code: the sun's position from the closed
//! geometry of the east/west and north/south conventions, the scattering-plane normal for the
//! polarization angle (a single-scattering prediction, ADR-0005 frame), the Beer–Lambert law with
//! the Bodhaine (1999) column of `echo-optmat`, and the energy of the top-of-atmosphere beam.
//! The table is compared with direct `trace_sky` runs at directions that are not nodes.

use std::path::PathBuf;

use echo_cli::atmos::{
    self, AtmosphereModel, SkyGrid, SkyTable, SpectralAtmosphere, direct_radiance, parse_utc,
    sky_table,
};
use echo_cli::load_registry;
use echo_core::math::Vec3;
use echo_core::units::{Area, Length, Pressure};
use echo_cosmos::earth::EarthModel;
use echo_light::atmosphere::sun_transmittance;
use echo_light::integrator::{SunDisk, angular_radius};
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;
use echo_optmat::molecular::column::rayleigh_optical_depth;
use echo_params::{Overrides, ParamSet};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn params_with(overrides: &[(&str, f64)]) -> ParamSet {
    let reg = load_registry(&repo().join("params")).unwrap();
    let mut o = Overrides::new();
    for (id, v) in overrides {
        o.set(*id, *v);
    }
    reg.with_overrides(&o).unwrap()
}

/// Unit vector towards the sun at altitude `alt_deg` and world azimuth `phi_deg` (from +x to +z).
fn sun_at(alt_deg: f64, phi_deg: f64) -> Vec3<f64> {
    let (sh, ch) = alt_deg.to_radians().sin_cos();
    let (sp, cp) = phi_deg.to_radians().sin_cos();
    Vec3::new(ch * cp, sh, ch * sp)
}

fn sun_disk(params: &ParamSet, dir: Vec3<f64>) -> SunDisk {
    let constants = PlanckConstants::from_params(params).unwrap();
    let model = SunModel::from_params(params).unwrap();
    let r = params.get::<Length>("astro.sun.radius").unwrap();
    let au = params.get::<Length>("astro.au").unwrap();
    SunDisk::new(model, constants, dir, angular_radius(r, au))
}

struct Fixture {
    params: ParamSet,
    model: AtmosphereModel,
    spectral: Vec<SpectralAtmosphere>,
    en: Vec<f64>,
    direct_h: Vec<f64>,
    sun: Vec3<f64>,
}

/// Atmosphere and solar irradiance at the wavelengths `nm`, for the sun at `sun`.
fn fixture(overrides: &[(&str, f64)], nm: &[f64], sun: Vec3<f64>) -> Fixture {
    let params = params_with(overrides);
    let model = atmos::atmosphere_model(&params).unwrap();
    let spectral: Vec<SpectralAtmosphere> = nm
        .iter()
        .map(|&l| atmos::spectral_atmosphere(&model, l * 1e-9).unwrap())
        .collect();
    let disk = sun_disk(&params, sun);
    let en = atmos::solar_normal_irradiance(&disk, nm);
    let t = atmos::ground_transmittance(&spectral, model.radius_m, sun);
    let direct_h: Vec<f64> = en.iter().zip(&t).map(|(e, t)| e * t * sun.y).collect();
    Fixture {
        params,
        model,
        spectral,
        en,
        direct_h,
        sun,
    }
}

fn grid(paths: u64, albedo: f64) -> SkyGrid {
    SkyGrid {
        ground_albedo: albedo,
        paths,
        seed: 2026,
        azimuth_nodes: 24,
    }
}

fn table_of(f: &Fixture, grid: &SkyGrid) -> SkyTable {
    sky_table(
        &f.spectral,
        f.model.radius_m,
        f.sun,
        0.0,
        &f.en,
        &f.direct_h,
        grid,
    )
    .unwrap()
}

/// Sky direction from altitude and world azimuth.
fn dir_at(alt_deg: f64, phi_deg: f64) -> Vec3<f64> {
    sun_at(alt_deg, phi_deg)
}

// ---------------------------------------------------------------------------------------------
// Sun geometry and the coordinate conventions
// ---------------------------------------------------------------------------------------------

/// Morning sun in the east, evening sun in the west, at 40° N. With `north_azimuth_deg = 0`, +x
/// is north and +z is east (`docs` in `atmos.rs`). The check uses the time of local solar noon
/// from the longitude, so it is independent of the table's frames.
#[test]
fn morning_sun_is_east_and_evening_sun_is_west() {
    let earth = EarthModel::new().unwrap();
    // 2026-03-20 (equinox). Local solar time 08:00 at 0° E is 08:00 UTC, 16:00 is 16:00 UTC.
    let place = |utc: &str, north: f64| atmos::Place {
        latitude_deg: 40.0,
        longitude_east_deg: 0.0,
        height_m: 0.0,
        utc_seconds_j2000: parse_utc(utc).unwrap(),
        delta_t_s: 69.2,
        north_azimuth_deg: north,
    };
    let am = atmos::sun_geometry(&place("2026-03-20T08:00:00Z", 0.0), &earth).unwrap();
    // Closed form (spherical trig, equinox δ = 0, latitude 40°, hour angle −60°): the azimuth from
    // north is 110.4°, altitude 22.5°. The 08:00 UTC of the test is 0.1° away in hour angle
    // (equation of time −7.5 min on 20 March).
    let pm = atmos::sun_geometry(&place("2026-03-20T16:00:00Z", 0.0), &earth).unwrap();
    let deg = |r: f64| r.to_degrees();
    assert!(
        (deg(am.compass_azimuth_rad) - 110.4).abs() < 3.0,
        "morning compass azimuth {}",
        deg(am.compass_azimuth_rad)
    );
    assert!(
        (deg(pm.compass_azimuth_rad) - 249.6).abs() < 3.0,
        "evening compass azimuth {}",
        deg(pm.compass_azimuth_rad)
    );
    // north = 0: +x is north and +z is east. The morning sun is east of north, so z > 0; the
    // evening sun is west, so z < 0. Both are south of the east–west line (x < 0).
    assert!(
        am.direction.z > 0.0 && am.direction.x < 0.0,
        "morning {:?}",
        am.direction
    );
    assert!(
        pm.direction.z < 0.0 && pm.direction.x < 0.0,
        "evening {:?}",
        pm.direction
    );
    // north = 180: north is −x, so +x is south. The noon sun is in the south, x > 0.
    let noon = atmos::sun_geometry(&place("2026-03-20T12:00:00Z", 180.0), &earth).unwrap();
    assert!(
        noon.direction.x > 0.0,
        "noon sun is south of the site with north = 180: {:?}",
        noon.direction
    );
    // The morning sun with north = 180 is in the north-east-ish side: z < 0 (east is −z there).
    let am180 = atmos::sun_geometry(&place("2026-03-20T08:00:00Z", 180.0), &earth).unwrap();
    assert!(
        am180.direction.z < 0.0 && am180.direction.x > 0.0,
        "morning with north = 180: {:?}",
        am180.direction
    );
}

// ---------------------------------------------------------------------------------------------
// Table against direct runs
// ---------------------------------------------------------------------------------------------

/// Off-grid directions near the zenith, near the horizon, and at several azimuths from the Sun.
/// The bilinear table value must agree with a direct `trace_sky` run within 5 standard errors of
/// the two: the direct run's own error and the table's error, the latter propagated from the
/// node standard errors with the interpolation weights (`SkyTable::interpolated_std_error`).
/// The interpolation bias itself is not separated from the noise in this test; the measured ratio
/// `|table − direct| / σ` is reported.
#[test]
fn table_interpolation_matches_direct_trace_off_grid() {
    let nm = [550.0];
    let sun = sun_at(30.0, 0.0);
    let f = fixture(&[], &nm, sun);
    let g = grid(20_000, 0.2);
    let table = table_of(&f, &g);
    let cases: [(f64, f64); 11] = [
        (85.0, 40.0),
        (0.5, 20.0),
        (1.5, -60.0),
        (3.0, 100.0),
        (12.0, 150.0),
        (25.0, -20.0),
        (-3.0, 60.0),
        (45.0, 170.0),
        (-45.0, 30.0),
        (-15.0, -120.0),
        (-90.0, 0.0),
    ];
    let mut worst_ratio: f64 = 0.0;
    for (alt, phi) in cases {
        let d = dir_at(alt, phi);
        let interp = atmos::radiance_at(&table, 550e-9, d);
        let direct_grid = SkyGrid {
            paths: 200_000,
            ..g
        };
        let (direct, se) = direct_radiance(
            &f.spectral[0],
            f.model.radius_m,
            f.sun,
            0.0,
            f.en[0],
            d,
            &direct_grid,
            77,
        );
        // All three components: the table's node errors are propagated with the same weights.
        for k in 0..3 {
            let sigma_t = table.interpolated_std_error(550e-9, d, k);
            let sigma = (se[k] * se[k] + sigma_t * sigma_t).sqrt();
            let ratio = (interp[k] - direct[k]).abs() / sigma.max(1e-300);
            worst_ratio = worst_ratio.max(ratio);
            assert!(
                ratio <= 5.0,
                "alt {alt} phi {phi} component {k}: table {} direct {} σ {sigma:.2e} (ratio {ratio:.2})",
                interp[k],
                direct[k]
            );
        }
        eprintln!(
            "alt {alt} phi {phi}: table I {:.4e} direct I {:.4e} | Q {:.3e} {:.3e} | U {:.3e} {:.3e}",
            interp[0], direct[0], interp[1], direct[1], interp[2], direct[2]
        );
    }
    eprintln!(
        "table vs direct (550 nm, 8 off-grid directions): worst |table − direct| / σ = {worst_ratio:.2}"
    );
}

/// The Stokes components are mirror symmetric about the plane through the zenith and the Sun:
/// `I(ψ) = I(−ψ)`, `Q(ψ) = Q(−ψ)`, `U(ψ) = −U(−ψ)`. This is the convention of the table's
/// azimuth symmetry. Checked with direct runs at ±ψ.
#[test]
fn mirror_symmetry_flips_only_u() {
    let nm = [550.0];
    let sun = sun_at(30.0, 0.0);
    let f = fixture(&[], &nm, sun);
    let g = grid(100_000, 0.2);
    for (alt, psi) in [(20.0, 40.0), (5.0, 110.0), (60.0, 25.0)] {
        // Sun at world azimuth 0; the mirror of world azimuth ψ about it is −ψ.
        let plus = dir_at(alt, psi);
        let minus = dir_at(alt, -psi);
        let (p, sp) = direct_radiance(
            &f.spectral[0],
            f.model.radius_m,
            f.sun,
            0.0,
            f.en[0],
            plus,
            &g,
            5,
        );
        let (m, sm) = direct_radiance(
            &f.spectral[0],
            f.model.radius_m,
            f.sun,
            0.0,
            f.en[0],
            minus,
            &g,
            6,
        );
        let tol = |a: f64, b: f64| 5.0 * (a * a + b * b).sqrt();
        assert!(
            (p[0] - m[0]).abs() <= tol(sp[0], sm[0]),
            "I at ({alt},{psi}): {} vs {}",
            p[0],
            m[0]
        );
        assert!(
            (p[1] - m[1]).abs() <= tol(sp[1], sm[1]),
            "Q at ({alt},{psi}): {} vs {}",
            p[1],
            m[1]
        );
        assert!(
            (p[2] + m[2]).abs() <= tol(sp[2], sm[2]),
            "U at ({alt},{psi}): {} vs {}",
            p[2],
            m[2]
        );
        assert!(
            p[2].abs() > 5.0 * sp[2],
            "U must be nonzero for the test to see the sign at ({alt},{psi})"
        );
    }
}

/// Polarization direction. Single scattering from the sun gives `E ⊥ scattering plane`, where
/// the scattering plane contains the sun and the view direction. With `e1` the meridian and
/// `e2 = p × e1` (ADR-0005), the predicted `2α` of `(Q, U) = DoP (cos 2α, sin 2α)` has
/// `α = ∠(n_s, e1)`, `n_s = s × d`. The multiple-scattering field keeps this direction to about
/// the depolarization, so the test uses a 10° tolerance on `2α`. The sign of `U` is checked too,
/// on both sides of the sun.
#[test]
fn polarization_direction_is_perpendicular_to_the_scattering_plane() {
    let nm = [550.0];
    let sun = sun_at(30.0, 0.0);
    let f = fixture(&[], &nm, sun);
    let g = grid(100_000, 0.0);
    let up = Vec3::new(0.0, 1.0, 0.0);
    for (alt, phi) in [
        (10.0, 60.0),
        (10.0, -60.0),
        (40.0, 100.0),
        (40.0, -100.0),
        (20.0, 150.0),
    ] {
        let d = dir_at(alt, phi);
        let (st, se) = direct_radiance(
            &f.spectral[0],
            f.model.radius_m,
            f.sun,
            0.0,
            f.en[0],
            d,
            &g,
            9,
        );
        let dop = (st[1] * st[1] + st[2] * st[2]).sqrt() / st[0];
        let meridian = (up - d * up.dot(d)).normalized();
        let e2 = (-d).cross(meridian);
        let n_s = f.sun.cross(d).normalized();
        let alpha = n_s.dot(e2).atan2(n_s.dot(meridian));
        let predicted = alpha * 2.0;
        let measured = st[2].atan2(st[1]);
        let mut diff = (measured - predicted).rem_euclid(std::f64::consts::TAU);
        if diff > std::f64::consts::PI {
            diff -= std::f64::consts::TAU;
        }
        let deg = diff.abs().to_degrees();
        eprintln!(
            "alt {alt} phi {phi}: DoP {dop:.3}, 2α measured {:.1}°, predicted {:.1}°",
            measured.to_degrees(),
            predicted.to_degrees()
        );
        assert!(
            deg <= 10.0,
            "polarization angle at ({alt},{phi}): measured {:.2}° predicted {:.2}° (DoP {dop:.3}, se {:?})",
            measured.to_degrees(),
            predicted.to_degrees(),
            se
        );
    }
}

/// Degree of polarization of the sky 90° from the sun (at the horizon of the sun's vertical plane
/// transverse direction). Expected 0.7–0.95 (the Rayleigh single-scatter value is 1 at 90°,
/// reduced by multiple scattering). Reported for two ground albedos.
#[test]
fn degree_of_polarization_ninety_degrees_from_the_sun() {
    let nm = [550.0];
    let sun = sun_at(30.0, 0.0);
    let f = fixture(&[], &nm, sun);
    // d ⊥ s: altitude 0, azimuth 90° (the sun is at altitude 30°, azimuth 0).
    // Elevation 20°: d·s = 0 gives cos ψ = −tan(30°) tan(20°) for the azimuth from the sun.
    let e = 20f64.to_radians();
    let psi = (-30f64.to_radians().tan() * e.tan()).acos();
    let d = dir_at(20.0, psi.to_degrees());
    assert!(d.dot(sun).abs() < 1e-12, "the view is 90° from the sun");
    for albedo in [0.0, 0.2] {
        let g = grid(200_000, albedo);
        let (st, se) = direct_radiance(
            &f.spectral[0],
            f.model.radius_m,
            f.sun,
            0.0,
            f.en[0],
            d,
            &g,
            11,
        );
        let dop = (st[1] * st[1] + st[2] * st[2]).sqrt() / st[0];
        eprintln!(
            "DoP 90° from the sun, albedo {albedo}: {dop:.3} (I {:.3e}, rel SE {:.2e})",
            st[0],
            se[0] / st[0]
        );
        assert!((0.7..=0.95).contains(&dop), "DoP {dop} at albedo {albedo}");
        let _ = d;
    }
}

// ---------------------------------------------------------------------------------------------
// Direct sunlight and energy
// ---------------------------------------------------------------------------------------------

/// The direct transmittance from the ground to the Sun equals `exp(−τ / μ)`, with the vertical
/// Rayleigh optical depth from the Bodhaine column (`echo-optmat`, independent of the profile).
/// Ozone is switched off, so only the molecular scattering is compared.
#[test]
fn direct_transmittance_matches_beer_lambert_with_the_bodhaine_column() {
    let lambda_nm = 550.0;
    let altitude_deg = 30.0;
    let sun = sun_at(altitude_deg, 0.0);
    let f = fixture(&[("env.atmos.ozone.column.scale", 0.0)], &[lambda_nm], sun);
    let s = &f.spectral[0];
    let t_num = sun_transmittance(
        &s.atmosphere,
        [
            Length::new(0.0),
            Length::new(f.model.radius_m),
            Length::new(0.0),
        ],
        [sun.x, sun.y, sun.z],
    );
    // Independent: σ_R from the same refractive index and King factor, τ from the Bodhaine column.
    let lambda = Length::new(lambda_nm * 1e-9);
    let t_ref = echo_core::units::Temperature::new(atmos::REFERENCE_TEMPERATURE_K);
    let p_ref = Pressure::new(atmos::REFERENCE_PRESSURE_PA);
    let n = echo_optmat::air::refractive_index(lambda, t_ref, p_ref, 0.0, 430.0);
    let co2 = 430e-6;
    let king = echo_optmat::molecular::depolarization::king_factor_air(lambda, co2);
    let sigma = echo_optmat::molecular::rayleigh::cross_section(
        lambda,
        n,
        echo_optmat::molecular::number_density(p_ref, t_ref),
        king,
    );
    let tau = rayleigh_optical_depth(sigma, p_ref, Length::new(0.0), 40f64.to_radians(), co2);
    let t_ind = (-tau / altitude_deg.to_radians().sin()).exp();
    let rel = (t_num / t_ind - 1.0).abs();
    eprintln!(
        "direct T at 550 nm, sun 30°: table {t_num:.6}, Bodhaine {t_ind:.6}, relative {rel:.2e}"
    );
    assert!(rel < 0.01, "relative difference {rel}");
}

/// Energy: at each wavelength, the direct and the scattered horizontal irradiance at the ground
/// together do not exceed the top-of-atmosphere horizontal irradiance `E_n sin h`. The scattered
/// part is integrated by quadrature over the table (upper hemisphere only).
#[test]
fn ground_irradiance_does_not_exceed_the_top_of_atmosphere() {
    let nm = [450.0, 550.0, 650.0];
    let altitude_deg = 30.0;
    let sun = sun_at(altitude_deg, 0.0);
    let f = fixture(&[], &nm, sun);
    let g = grid(10_000, 0.2);
    let table = table_of(&f, &g);
    let up = Vec3::new(0.0, 1.0, 0.0);
    let (n_e, n_a) = (40usize, 64usize);
    for (k, &l) in nm.iter().enumerate() {
        let mut e_sky = 0.0;
        let de = std::f64::consts::FRAC_PI_2 / n_e as f64;
        let da = std::f64::consts::TAU / n_a as f64;
        for i in 0..n_e {
            let el = (i as f64 + 0.5) * de;
            for j in 0..n_a {
                let az = (j as f64 + 0.5) * da;
                let d = Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos());
                let lum = atmos::radiance_at(&table, l * 1e-9, d)[0];
                e_sky += lum * el.sin() * el.cos() * de * da;
            }
        }
        let t = sun_transmittance(
            &f.spectral[k].atmosphere,
            [
                Length::new(0.0),
                Length::new(f.model.radius_m),
                Length::new(0.0),
            ],
            [sun.x, sun.y, sun.z],
        );
        let e_dir = f.en[k] * t * sun.dot(up);

        let toa = f.en[k] * sun.dot(up);
        eprintln!("{l} nm: direct {e_dir:.4e}, sky {e_sky:.4e}, TOA horizontal {toa:.4e}");
        assert!(
            e_dir + e_sky <= toa,
            "{l} nm: direct + sky {} > TOA {toa}",
            e_dir + e_sky
        );
        assert!(e_sky > 0.0 && e_dir > 0.0);
    }
}

// ---------------------------------------------------------------------------------------------
// Determinism and parameters
// ---------------------------------------------------------------------------------------------

/// The table is identical for one thread and for the default pool.
#[test]
fn table_does_not_depend_on_the_number_of_threads() {
    let nm = [450.0, 650.0];
    let f = fixture(&[], &nm, sun_at(20.0, 30.0));
    let g = grid(3_000, 0.1);
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let a = one.install(|| table_of(&f, &g));
    let b = table_of(&f, &g);
    for l in [450e-9, 650e-9] {
        for alt in [-30.0, 0.0, 10.0, 80.0] {
            let d = dir_at(alt, 45.0);
            assert_eq!(atmos::radiance_at(&a, l, d), atmos::radiance_at(&b, l, d));
        }
    }
    assert_eq!(a.max_relative_std_error, b.max_relative_std_error);
}

/// Counterfactual overrides act on the physics: doubling the surface pressure doubles the
/// vertical Rayleigh optical depth (to within the profile's interpolation), and removing ozone
/// removes its absorption at 600 nm.
#[test]
fn counterfactual_surface_pressure_and_ozone_act_through_the_overrides() {
    let nm = [600.0];
    let sun = sun_at(90.0 - 1e-6, 0.0);
    let base = fixture(&[], &nm, sun);
    let double = fixture(&[("env.atmos.surface_pressure", 2.0 * 101_325.0)], &nm, sun);
    let no_o3 = fixture(&[("env.atmos.ozone.column.scale", 0.0)], &nm, sun);
    let at = |f: &Fixture| {
        -sun_transmittance(
            &f.spectral[0].atmosphere,
            [
                Length::new(0.0),
                Length::new(f.model.radius_m),
                Length::new(0.0),
            ],
            [sun.x, sun.y, sun.z],
        )
        .ln()
    };
    let tau_base = at(&base);
    let tau_double = at(&double);
    let tau_no_o3 = at(&no_o3);
    eprintln!(
        "vertical τ at 600 nm: base {tau_base:.5}, 2×P {tau_double:.5}, no ozone {tau_no_o3:.5}"
    );
    assert!(
        tau_double > 1.5 * tau_base,
        "doubling the pressure must raise the optical depth"
    );
    assert!(
        tau_no_o3 < tau_base,
        "removing ozone must lower the optical depth at 600 nm"
    );
    assert!(tau_base - tau_no_o3 > 0.0);
    let _ = Area::new(0.0);
    let _ = base.params.get::<Pressure>("env.atmos.surface_pressure");
}

// ---------------------------------------------------------------------------------------------
// Long checks (run with --ignored; they take minutes at the scene's path counts)
// ---------------------------------------------------------------------------------------------

/// Twilight: with the Sun at about 0° altitude, the zenith is bluer with ozone than without it.
/// Ozone absorbs in the orange (Chappuis band, 500–700 nm), so its removal makes the twilight
/// zenith redder. The chromaticity change is reported.
#[test]
#[ignore]
fn ozone_off_makes_the_twilight_zenith_redder() {
    let nm = atmos::sky_wavelengths_nm();
    let sun = sun_at(0.5, 0.0);
    let g = grid(4_000, 0.2);
    let mut xy = Vec::new();
    let variants: [&[(&str, f64)]; 2] = [&[], &[("env.atmos.ozone.column.scale", 0.0)]];
    for ov in variants {
        let f = fixture(ov, &nm, sun);
        let table = table_of(&f, &g);
        let mut xyz = [0.0; 3];
        let cmf = echo_core::spectral::cie::cie1931_2deg();
        for &l in nm.iter() {
            let c = cmf.eval(Length::new(l * 1e-9));
            let v = atmos::radiance_at(&table, l * 1e-9, Vec3::new(0.0, 1.0, 0.0))[0];
            for i in 0..3 {
                xyz[i] += c[i] * v;
            }
        }
        let s = xyz[0] + xyz[1] + xyz[2];
        xy.push((xyz[0] / s, xyz[1] / s));
    }
    eprintln!(
        "zenith chromaticity at 0.5° altitude: with ozone {:?}, without {:?}",
        xy[0], xy[1]
    );
    assert!(
        xy[1].0 > xy[0].0,
        "the ozone-free zenith must have the larger x (redder)"
    );
}

/// Convergence of the table with the number of paths: the median relative standard error of `I`
/// falls as `1/√N`.
#[test]
#[ignore]
fn standard_error_falls_as_inverse_root_of_paths() {
    let nm = [550.0];
    let f = fixture(&[], &nm, sun_at(30.0, 0.0));
    let t1 = table_of(&f, &grid(2_000, 0.2));
    let t2 = table_of(&f, &grid(32_000, 0.2));
    let ratio = t1.median_relative_std_error / t2.median_relative_std_error;
    eprintln!(
        "median relative SE: 2000 paths {:.3e}, 32000 paths {:.3e}, ratio {ratio:.2} (expect 4)",
        t1.median_relative_std_error, t2.median_relative_std_error
    );
    assert!((ratio / 4.0 - 1.0).abs() < 0.25);
}

/// The effect of the CO₂ default (429 µmol/mol, `env.atmos.co2_mole_fraction`) against the
/// standard atmosphere's 330 µmol/mol on the vertical optical depth of the Rayleigh scattering.
/// The parameter's note states the order of this effect; the test records the measured value.
#[test]
fn co2_default_against_the_standard_composition_changes_the_optical_depth_little() {
    let sun = sun_at(90.0 - 1e-6, 0.0);
    let now = fixture(&[("env.atmos.ozone.column.scale", 0.0)], &[550.0], sun);
    let standard = fixture(
        &[
            ("env.atmos.ozone.column.scale", 0.0),
            ("env.atmos.co2_mole_fraction", 330e-6),
        ],
        &[550.0],
        sun,
    );
    let tau = |f: &Fixture| {
        -sun_transmittance(
            &f.spectral[0].atmosphere,
            [
                Length::new(0.0),
                Length::new(f.model.radius_m),
                Length::new(0.0),
            ],
            [sun.x, sun.y, sun.z],
        )
        .ln()
    };
    let (a, b) = (tau(&now), tau(&standard));
    let rel = (a / b - 1.0).abs();
    eprintln!(
        "vertical Rayleigh τ at 550 nm: CO2 429 ppm {a:.6}, 330 ppm {b:.6}, relative change {rel:.2e}"
    );
    assert!(rel < 2e-3, "relative change {rel}");
}

/// Magnitude of the sky: the single-scattering radiance at the zenith, against a one-dimensional
/// quadrature of the same atmosphere's coefficients. The quadrature is
/// `I₁ = ∫ σ_s(h) P₁₁(Θ)/(4π) exp(−τ_v(h)) exp(−τ_s(h)/μ₀) dh` (plane-parallel sun path,
/// `P₁₁ = (3/4)(1 + cos²Θ)` with the mean `1` over the sphere, and `Θ` the scattering angle).
/// `trace_sky` with `max_scatterings = 1` (the integrator's single-scattering option) is compared
/// at 550 nm with a sun at zenith 60°. The difference of the spherical sun path from the planar one
/// is a fraction of a percent at this angle.
#[test]
fn single_scattering_zenith_radiance_matches_the_quadrature() {
    use echo_light::atmosphere::{Observer, SkySettings, SunBeam, trace_sky};
    let sun = sun_at(30.0, 0.0);
    let f = fixture(&[], &[550.0], sun);
    let atm = &f.spectral[0].atmosphere;
    let top = atm.top_altitude();
    let n = 6000usize;
    let dh = top / n as f64;
    let hs: Vec<f64> = (0..=n).map(|i| i as f64 * dh).collect();
    let sig_t: Vec<f64> = hs.iter().map(|&h| atm.extinction(h)).collect();
    // τ_v(h) = ∫₀ʰ σ_t, and the sun-side tail ∫ₕ^top σ_t (trapezoid).
    let mut tau_v = vec![0.0; n + 1];
    for i in 1..=n {
        tau_v[i] = tau_v[i - 1] + 0.5 * (sig_t[i] + sig_t[i - 1]) * dh;
    }
    let total = tau_v[n];
    let mu0 = sun.y;
    // Scattering angle between the incoming propagation −s and the outgoing one p = (0, −1, 0).
    let cos_theta = -sun.dot(Vec3::new(0.0, -1.0, 0.0));
    let p11 = 0.75 * (1.0 + cos_theta * cos_theta);
    let mut analytic = 0.0;
    for i in 0..n {
        let h = 0.5 * (hs[i] + hs[i + 1]);
        let sig_s = atm.scattering(h);
        let tau_v_mid = 0.5 * (tau_v[i] + tau_v[i + 1]);
        let tail = (total - tau_v[i] + total - tau_v[i + 1]) * 0.5;
        analytic += sig_s * p11 / (4.0 * std::f64::consts::PI)
            * (-tau_v_mid).exp()
            * (-tail / mu0).exp()
            * dh;
    }
    let observer = Observer {
        position: [
            Length::new(0.0),
            Length::new(f.model.radius_m),
            Length::new(0.0),
        ],
        propagation: [0.0, -1.0, 0.0],
    };
    let beam = SunBeam {
        propagation: [-sun.x, -sun.y, -sun.z],
        flux: echo_core::units::Radiance::new(1.0),
    };
    let settings = SkySettings {
        ground_albedo: 0.0,
        king: 1.0,
        polarized: true,
        paths: 200_000,
        seed: 5,
        max_scatterings: Some(1),
    };
    let est = trace_sky(atm, &beam, &observer, &settings);
    let rel = (est.stokes[0] / analytic - 1.0).abs();
    let rel_se = est.std_error[0] / analytic;
    eprintln!(
        "single scattering at the zenith, 550 nm, sun zenith 60°: trace {:.6e} ± {:.1e}, quadrature {analytic:.6e}, relative {rel:.3e}",
        est.stokes[0], est.std_error[0]
    );
    assert!(
        rel <= 5.0 * rel_se + 0.02,
        "trace {} vs quadrature {analytic}",
        est.stokes[0]
    );
}
