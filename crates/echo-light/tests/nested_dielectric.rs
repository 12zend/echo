//! Dielectric interfaces between two media (T-0061, PH-08-008, PH-08-009).
//!
//! A dielectric surface has an inside medium (`glass`, on the side opposite to the normal) and
//! an outside medium (`exterior`, on the side the normal points to; `None` is vacuum, n = 1).
//! `Hit::normal` is always outward from the primitive, so a ray that arrives from the inside
//! sees the index ratio inverted. Every test below covers both sides.
//!
//! Baseline (`exterior = None`): the path tracers must produce bit-identical output to the
//! version before the interface model was extended. The checksums in this file were pinned on
//! that version (T-0061 acceptance: output with `exterior = None` is unchanged).
//!
//! Terms: PH-08-008, PH-08-009

use std::path::Path;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledWavelengths, Spectrum};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Plane, Ray, Shape, Sphere};
use echo_light::integrator::light::{
    CameraConnector, LightConfig, Sensor, render_light, trace_light_sample,
};
use echo_light::integrator::polarized::trace_path_polarized;
use echo_light::integrator::{
    Camera, Material, PathConfig, Primitive, Scene, SpectralSurface, SunDisk, render, trace_path,
};
use echo_light::volume::MediumSpec;
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn params() -> &'static echo_params::ParamSet {
    static PARAMS: std::sync::OnceLock<echo_params::ParamSet> = std::sync::OnceLock::new();
    PARAMS.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params");
        echo_params::Registry::load_dir(dir)
            .expect("load params")
            .with_overrides(&echo_params::Overrides::new())
            .expect("default param set")
    })
}

fn constants() -> PlanckConstants {
    PlanckConstants::from_params(params()).expect("planck constants")
}

fn sun_model() -> SunModel {
    SunModel::from_params(params()).expect("sun model")
}

fn spectrum(points: &[(f64, f64)]) -> Spectrum {
    let pts: Vec<(Length, f64)> = points
        .iter()
        .map(|&(nm, val)| (Length::new(nm * 1e-9), val))
        .collect();
    Spectrum::new(&pts).unwrap()
}

/// Dispersive N-BK7 from the data file.
fn nbk7() -> Glass {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/optics/glass/N-BK7.toml");
    Glass::load(&path).expect("N-BK7 data file")
}

/// Scene of the baseline: a smooth N-BK7 sphere in air over a Lambertian floor, lit by a Sun.
/// No interface uses an exterior medium.
fn baseline_scene() -> Scene {
    let sun_dir = v(0.3, 1.0, 0.2).normalized();
    let sun = SunDisk::new(sun_model(), constants(), sun_dir, 0.02);
    let mut scene = Scene::new(SpectralRadiance::new(0.3));
    let surface = SpectralSurface::dielectric(nbk7(), 0.0).expect("range");
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 1.0, 0.0), 1.0)),
        Material::surface(surface),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(spectrum(&[(360.0, 0.3), (600.0, 0.6), (830.0, 0.5)])),
    ));
    scene.set_sun(sun);
    scene
}

fn fnv(acc: u64, bits: u64) -> u64 {
    (acc ^ bits).wrapping_mul(0x0000_0100_0000_01B3)
}

fn rays() -> [Ray; 3] {
    [
        Ray::new(v(0.1, 3.0, -4.0), v(0.0, -0.6, 1.0)),
        Ray::new(v(0.0, 0.5, -4.0), v(0.02, 0.0, 1.0)),
        Ray::new(v(-2.0, 2.0, -3.0), v(0.5, -0.5, 1.0)),
    ]
}

fn scalar_checksum(scene: &Scene) -> u64 {
    let config = PathConfig::default();
    let rng = Rng::new(0x5EED_0061, 1);
    let mut acc = 0xcbf2_9ce4_8422_2325_u64;
    for (r, ray) in rays().iter().enumerate() {
        for s in 0..400_u32 {
            let u = (f64::from(s) + 0.5) / 400.0;
            let waves = SampledWavelengths::<4>::sample_hero(u);
            let l = trace_path(scene, *ray, &waves, &rng, r as u32, s, &config);
            for li in l {
                acc = fnv(acc, li.value().to_bits());
            }
        }
    }
    acc
}

fn polarized_checksum(scene: &Scene) -> u64 {
    let config = PathConfig::default();
    let rng = Rng::new(0x5EED_0061, 1);
    let mut acc = 0xcbf2_9ce4_8422_2325_u64;
    for (r, ray) in rays().iter().enumerate() {
        for s in 0..200_u32 {
            let u = (f64::from(s) + 0.5) / 200.0;
            let waves = SampledWavelengths::<4>::sample_hero(u);
            let st = trace_path_polarized(
                scene,
                *ray,
                &waves,
                &rng,
                r as u32,
                s,
                &config,
                v(1.0, 0.0, 0.0),
            );
            for si in st {
                for c in si.s {
                    acc = fnv(acc, c.to_bits());
                }
            }
        }
    }
    acc
}

/// Pinhole connector for the light tracer, written from the pinhole model directly.
struct Pinhole {
    eye: Vec3<f64>,
    forward: Vec3<f64>,
    right: Vec3<f64>,
    up: Vec3<f64>,
    focal_px: f64,
    width: f64,
    height: f64,
}

impl Pinhole {
    fn new(eye: Vec3<f64>, target: Vec3<f64>, focal_px: f64, (w, h): (usize, usize)) -> Self {
        let forward = (target - eye).normalized();
        let right = forward.cross(v(0.0, 1.0, 0.0)).normalized();
        let up = right.cross(forward);
        Self {
            eye,
            forward,
            right,
            up,
            focal_px,
            width: w as f64,
            height: h as f64,
        }
    }
}

impl CameraConnector for Pinhole {
    fn eye(&self, _u: [f64; 2]) -> Vec3<f64> {
        self.eye
    }

    fn sensor(&self, eye: Vec3<f64>, point: Vec3<f64>) -> Option<Sensor> {
        let d = point - eye;
        let z = d.dot(self.forward);
        if z <= 0.0 {
            return None;
        }
        let x = d.dot(self.right) / z * self.focal_px + 0.5 * self.width;
        let y = -d.dot(self.up) / z * self.focal_px + 0.5 * self.height;
        // dx dy / dω = f² / cos³θ for a pinhole of focal length f (pixels).
        let cos = z / d.norm_sq().sqrt();
        Some(Sensor {
            x,
            y,
            inv_jacobian: self.focal_px * self.focal_px / (cos * cos * cos),
        })
    }
}

fn light_checksum(scene: &Scene) -> u64 {
    let connector = Pinhole::new(v(0.0, 2.0, -5.0), v(0.0, 1.0, 0.0), 80.0, (64, 64));
    let config = LightConfig {
        center: v(0.0, 1.0, 0.0),
        radius: 3.0,
        max_depth: 8,
    };
    let mut acc = 0xcbf2_9ce4_8422_2325_u64;
    for index in 0..4000_u32 {
        if let Some(s) = trace_light_sample(scene, &connector, &config, 0x5EED_0061, index) {
            acc = fnv(acc, s.sensor.x.to_bits());
            acc = fnv(acc, s.sensor.y.to_bits());
            for d in s.deposit {
                acc = fnv(acc, d.to_bits());
            }
        }
    }
    acc
}

/// Pinned checksums of the baseline (see the module documentation). The polarized and light
/// values were re-pinned at T-0070, when the ray offset changed for all scenes.
const BASELINE_SCALAR: u64 = 0x2b5e_b8bc_4d52_6231;
const BASELINE_POLARIZED: u64 = 0x950c_9c71_853c_6923;
// Re-pinned at T-0061 when the power factor of the light tracer was corrected to multiply by
// (η_t/η_i)² (ADR-0004 §1). The old division and the new product agree on every path with an
// even number of crossings, so the change is rounding-level only, not a physical change.
const BASELINE_LIGHT: u64 = 0x7dbb_1e2a_e2cd_9273;

#[test]
fn exterior_none_output_is_bit_identical_to_baseline() {
    let scene = baseline_scene();
    let s = scalar_checksum(&scene);
    let p = polarized_checksum(&scene);
    let l = light_checksum(&scene);
    eprintln!("baseline scalar = {s:#018x}");
    eprintln!("baseline polarized = {p:#018x}");
    eprintln!("baseline light = {l:#018x}");
    assert_eq!(s, BASELINE_SCALAR);
    assert_eq!(p, BASELINE_POLARIZED);
    assert_eq!(l, BASELINE_LIGHT);
}

// ---------------------------------------------------------------------------------------------
// Interfaces between two media. The references below are closed forms (Snell's law, the
// Fresnel formulas of Born & Wolf §1.5, the incoherent slab formula) that do not call the code
// under test. Indices come from the `Glass` data, not from `SpectralSurface`.
// ---------------------------------------------------------------------------------------------

const SIGMA_LIMIT: f64 = 5.0;
/// Thickness of the glass plate, in metres.
const D_GLASS: f64 = 1.0e-3;
/// Thickness of the water layer, in metres.
const D_WATER: f64 = 2.0e-3;
/// Wavelengths of the dispersion checks, in nanometres.
const LAMBDAS_NM: [f64; 3] = [400.0, 550.0, 700.0];

fn lambda(nm: f64) -> Length {
    Length::new(nm * 1e-9)
}

/// Refractive index of a glass at `nm` (data file, independent of the surface code).
fn index_at(glass: &Glass, nm: f64) -> f64 {
    glass.refractive_index(lambda(nm)).expect("range")
}

/// Test-only Sellmeier material with the index of water near 550 nm and mild dispersion. It is
/// not water data: the measured water values come with T-0067 and replace this in the scenes.
fn water_like() -> Glass {
    let text = "name = \"test water-like (not water data)\"\n[sellmeier]\nB = [0.6, 0.15, 0.0]\nC_um2 = [0.005, 0.02, 0.0]\nvalid_range_um = [0.3, 2.0]\n";
    Glass::from_toml_str(text).expect("test material")
}

/// Constant-index material `n` (no dispersion).
fn constant_index(n: f64) -> Glass {
    let b1 = n * n - 1.0;
    let text = format!(
        "name = \"const\"\n[sellmeier]\nB = [{b1}, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n"
    );
    Glass::from_toml_str(&text).expect("constant glass")
}

/// Fresnel reflectance of an unpolarized beam, average of s and p (Born & Wolf §1.5), from
/// `n1` (incident side) to `n2` at incidence cosine `cos_i`. Total reflection gives 1.
fn fresnel_unpolarized(n1: f64, n2: f64, cos_i: f64) -> f64 {
    let sin_t2 = (n1 / n2) * (n1 / n2) * (1.0 - cos_i * cos_i);
    if sin_t2 >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin_t2).sqrt();
    let rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t);
    let rp = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t);
    0.5 * (rs * rs + rp * rp)
}

/// Planar stack: plane 1 at y = 0 (air above, glass below), plane 2 at y = −D_GLASS (glass
/// above, water below), plane 3 at y = −D_GLASS − D_WATER (water above, vacuum below). The
/// normals of planes 1 and 2 point up, the normal of plane 3 points down, so every interface
/// is seen from its normal side on one pass and from its inside on the other.
fn plate_scene(glass: &Glass, water: &Glass) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::surface(SpectralSurface::dielectric(glass.clone(), 0.0).expect("range")),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, -D_GLASS, 0.0), v(0.0, 1.0, 0.0))),
        Material::surface(
            SpectralSurface::dielectric_between(water.clone(), Some(glass.clone()), 0.0)
                .expect("range"),
        ),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(
            v(0.0, -D_GLASS - D_WATER, 0.0),
            v(0.0, -1.0, 0.0),
        )),
        Material::surface(SpectralSurface::dielectric(water.clone(), 0.0).expect("range")),
    ));
    scene
}

/// One interface event of a walk in the planar scenes (travel direction in the xy-plane).
struct Step {
    /// Hit point, metres.
    point: Vec3<f64>,
    /// Cosine of the angle between the arriving ray and the surface normal (positive).
    cos_in: f64,
    /// Whether the lobe that was taken transmits.
    transmitted: bool,
    /// Ray leaving the event.
    next: Ray,
}

/// Takes one interface event of a ray in a planar scene. `u2` selects the lobe: the smooth
/// dielectric reflects when `u2 < R` and transmits otherwise (`Bsdf::sample`).
fn step(scene: &Scene, lambda: Length, ray: &Ray, u2: f64) -> Option<Step> {
    let (hit, primitive) = scene.intersect(ray)?;
    let front = hit.front_face;
    let arrival = if front { hit.normal } else { -hit.normal };
    // The planes have normals along y, so x is a tangent of all of them.
    let ex = v(1.0, 0.0, 0.0);
    assert!(arrival.dot(ex).abs() < 1e-12);
    let wo = -ray.dir;
    let wo_local = v(wo.dot(ex), 0.0, wo.dot(arrival));
    let sample = primitive
        .material
        .surface
        .bsdf_at(lambda, front)
        .sample(wo_local, [0.5, 0.5, u2])?;
    let wi = ex * sample.wi.x + arrival * sample.wi.z;
    Some(Step {
        point: hit.point,
        cos_in: wo_local.z.abs(),
        transmitted: sample.wi.z < 0.0,
        // The walk starts exactly at the hit point and excludes the same surface by `t_min`.
        // (`offset_ray_origin` would shift the origin by 1.5e-5 m and bias the lateral checks.)
        next: Ray {
            origin: hit.point,
            dir: wi,
            t_min: 1e-12,
            t_max: f64::INFINITY,
        },
    })
}

/// Follows a ray through up to three interfaces, always taking the transmitted lobe.
fn forced_transmission_chain(scene: &Scene, lambda: Length, start: Ray) -> Vec<Step> {
    let mut steps = Vec::new();
    let mut ray = start;
    for _ in 0..3 {
        let Some(s) = step(scene, lambda, &ray, 1.0 - 1e-12) else {
            break;
        };
        assert!(s.transmitted, "forced transmission took the reflected lobe");
        ray = s.next;
        steps.push(s);
    }
    steps
}

fn assert_close_abs(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol, "{what}: {a} vs {b}, |diff| > {tol}");
}

/// Snell's law in a closed form, `sin θ_t = n_i sin θ_i / n_t`, returns `sin θ_t`.
fn snell_sin(n_i: f64, n_t: f64, sin_i: f64) -> f64 {
    n_i * sin_i / n_t
}

/// The same-medium interface of the same dispersive glass on both sides does not bend any
/// wavelength: the transmitted direction equals the incident one.
#[test]
fn same_index_on_both_sides_does_not_bend_even_when_dispersive() {
    let glass = nbk7();
    let surface = SpectralSurface::dielectric_between(glass.clone(), Some(glass), 0.0).unwrap();
    let travel = v(0.6, -0.8, 0.0);
    for nm in LAMBDAS_NM {
        for front in [true, false] {
            // Arriving from the normal side (going down) or from the inside (going up).
            let arrival_n = if front {
                v(0.0, 1.0, 0.0)
            } else {
                v(0.0, -1.0, 0.0)
            };
            let travel = if front { travel } else { v(0.6, 0.8, 0.0) };
            let wo = -travel;
            let wo_local = v(wo.dot(v(1.0, 0.0, 0.0)), 0.0, wo.dot(arrival_n));
            let s = surface
                .bsdf_at(lambda(nm), front)
                .sample(wo_local, [0.5, 0.5, 1.0 - 1e-12])
                .expect("sample");
            assert!(s.is_delta && s.wi.z < 0.0, "transmitted lobe expected");
            let wi = v(1.0, 0.0, 0.0) * s.wi.x + arrival_n * s.wi.z;
            assert_close_abs((wi - travel).norm_sq().sqrt(), 0.0, 1e-12, "direction");
            assert_close_abs(
                s.value,
                1.0,
                1e-12,
                "throughput of an index-matched interface",
            );
        }
    }
}

/// Three layers, forward: air → glass → water, with dispersive glass and water. The transmitted
/// angles follow Snell's law across the chain, and the lateral position of each interface is the
/// one of the closed form `x_k = Σ thickness · tan θ`, per wavelength.
#[test]
fn three_layer_chain_from_outside_matches_snell_and_lateral_shift() {
    let glass = nbk7();
    let water = water_like();
    let scene = plate_scene(&glass, &water);
    for &nm in &LAMBDAS_NM {
        let (ng, nw) = (index_at(&glass, nm), index_at(&water, nm));
        for theta in [0.35_f64, 0.9, 1.2] {
            let (sa, ca) = (theta.sin(), theta.cos());
            // Start 1 m above plane 1, travelling down.
            let start = Ray::new(v(0.0, 1.0, 0.0), v(sa, -ca, 0.0));
            let steps = forced_transmission_chain(&scene, lambda(nm), start);
            assert_eq!(steps.len(), 3, "three interface events");

            // Closed form, from Snell's law applied to each layer in turn.
            let sg = snell_sin(1.0, ng, sa);
            let sw_direct = snell_sin(1.0, nw, sa);
            let sw_chain = snell_sin(ng, nw, sg);
            assert_close_abs(sw_chain, sw_direct, 1e-12, "chain vs direct Snell");
            let x1 = 1.0 * sa / ca;
            let x2 = x1 + D_GLASS * sg / (1.0 - sg * sg).sqrt();
            let x3 = x2 + D_WATER * sw_direct / (1.0 - sw_direct * sw_direct).sqrt();
            assert_close_abs(steps[0].point.x, x1, 1e-12, "plane 1 lateral position");
            assert_close_abs(steps[1].point.x, x2, 1e-12, "plane 2 lateral position");
            assert_close_abs(steps[2].point.x, x3, 1e-12, "plane 3 lateral position");
            assert_close_abs(
                steps[1].cos_in,
                (1.0 - sg * sg).sqrt(),
                1e-12,
                "angle in glass",
            );
            assert_close_abs(
                steps[2].cos_in,
                (1.0 - sw_direct * sw_direct).sqrt(),
                1e-12,
                "angle in water",
            );
            // Leaving into vacuum, the exit angle is the incidence angle again.
            let exit = steps[2].next.dir;
            assert_close_abs(exit.x.abs(), sa, 1e-12, "exit angle");
        }
    }
}

/// Three layers, reverse: vacuum → water → glass → air, every interface entered from inside
/// (water-side and glass-side arrivals). The lateral positions and the Snell chain are the
/// same closed form as the forward case, with the order of the layers reversed.
#[test]
fn three_layer_chain_from_inside_matches_snell_and_lateral_shift() {
    let glass = nbk7();
    let water = water_like();
    let scene = plate_scene(&glass, &water);
    for &nm in &LAMBDAS_NM {
        let (ng, nw) = (index_at(&glass, nm), index_at(&water, nm));
        for theta in [0.35_f64, 0.9] {
            let (sa, ca) = (theta.sin(), theta.cos());
            // Start 1 m below plane 3, travelling up in vacuum.
            let start_y = -D_GLASS - D_WATER - 1.0;
            let start = Ray::new(v(0.0, start_y, 0.0), v(sa, ca, 0.0));
            let steps = forced_transmission_chain(&scene, lambda(nm), start);
            assert_eq!(steps.len(), 3, "three interface events");

            let sw = snell_sin(1.0, nw, sa);
            let sg = snell_sin(nw, ng, sw);
            let sair = snell_sin(ng, 1.0, sg);
            assert_close_abs(sair, sa, 1e-12, "round trip of Snell's law");
            // Lateral positions: plane 3 at distance 1 m, then water, then glass.
            let x3 = 1.0 * sa / ca;
            let x2 = x3 + D_WATER * sw / (1.0 - sw * sw).sqrt();
            let x1 = x2 + D_GLASS * sg / (1.0 - sg * sg).sqrt();
            assert_close_abs(steps[0].point.x, x3, 1e-12, "plane 3 lateral position");
            assert_close_abs(steps[1].point.x, x2, 1e-12, "plane 2 lateral position");
            assert_close_abs(steps[2].point.x, x1, 1e-12, "plane 1 lateral position");
            assert_close_abs(
                steps[1].cos_in,
                (1.0 - sw * sw).sqrt(),
                1e-12,
                "angle in water",
            );
            assert_close_abs(
                steps[2].cos_in,
                (1.0 - sg * sg).sqrt(),
                1e-12,
                "angle in glass",
            );
            assert_close_abs(steps[2].next.dir.x.abs(), sa, 1e-12, "exit angle into air");
        }
    }
}

/// Total transmission from air into water through the glass plate, with multiple reflections:
/// `T = T₁ T₂ / (1 − R₁' R₂)`, where `R₁'` is the reflectance of plane 1 seen from the glass and
/// `R₂` that of plane 2 seen from the glass. The walk takes the reflected or transmitted lobe by
/// the surface's own selection, and counts the walks that cross plane 2 downwards.
#[test]
fn plate_transmittance_matches_closed_form_with_multiple_reflections() {
    let glass = nbk7();
    let water = water_like();
    let scene = plate_scene(&glass, &water);
    let rng = Rng::new(0x0061_0007, 3);
    const N: u32 = 400_000;
    for &nm in &[450.0, 650.0] {
        let (ng, nw) = (index_at(&glass, nm), index_at(&water, nm));
        for theta in [0.35_f64, 1.05] {
            let (sa, ca) = (theta.sin(), theta.cos());
            let sg = snell_sin(1.0, ng, sa);
            let cg = (1.0 - sg * sg).sqrt();
            let r1 = fresnel_unpolarized(1.0, ng, ca);
            let r1_back = fresnel_unpolarized(ng, 1.0, cg);
            let r2 = fresnel_unpolarized(ng, nw, cg);
            let closed = (1.0 - r1) * (1.0 - r2) / (1.0 - r1_back * r2);

            let start = Ray::new(v(0.0, 1.0, 0.0), v(sa, -ca, 0.0));
            let mut hits = 0u32;
            for index in 0..N {
                let mut ray = start;
                let mut success = false;
                for event in 0..64_u32 {
                    let u = rng.uniform_f64(index, 1, event);
                    let Some(s) = step(&scene, lambda(nm), &ray, u) else {
                        break;
                    };
                    if s.point.y < -0.5 * D_GLASS {
                        // Plane 2: transmission is the success, reflection stays in the glass.
                        success = s.transmitted;
                        if success {
                            break;
                        }
                    } else if s.next.dir.y > 0.0 {
                        // Plane 1: any ray that leaves upwards has escaped to the air.
                        break;
                    }
                    ray = s.next;
                }
                if success {
                    hits += 1;
                }
            }
            let mean = f64::from(hits) / f64::from(N);
            let sigma = (closed * (1.0 - closed) / f64::from(N)).sqrt();
            eprintln!(
                "λ {nm} nm, θ {theta:.2}: walk {mean:.6}, closed form {closed:.6}, |diff|/σ = {:.2}",
                (mean - closed).abs() / sigma
            );
            assert!(
                (mean - closed).abs() <= SIGMA_LIMIT * sigma,
                "λ {nm}, θ {theta}: walk {mean} vs closed form {closed} exceeds {SIGMA_LIMIT} σ"
            );
        }
    }
}

/// Fresnel reflectances `(R_s, R_p)` from `n1` to `n2` at incidence cosine `cos_i` (Born & Wolf
/// §1.5). Total reflection gives `(1, 1)`.
fn fresnel_sp(n1: f64, n2: f64, cos_i: f64) -> (f64, f64) {
    let sin_t2 = (n1 / n2) * (n1 / n2) * (1.0 - cos_i * cos_i);
    if sin_t2 >= 1.0 {
        return (1.0, 1.0);
    }
    let cos_t = (1.0 - sin_t2).sqrt();
    let rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t);
    let rp = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t);
    (rs * rs, rp * rp)
}

/// Single-interface scene for the Brewster checks. The interface is the plane y = 0 between the
/// glass (below) and the water (above). The camera ray reflects into one half-space and transmits
/// into the other. The half-space that the reflection enters carries an emitter of radiance 1,
/// the other one a black absorber, so only the reflected light reaches the camera.
fn brewster_scene(glass: &Glass, water: &Glass, camera_in_water: bool) -> Scene {
    let black = || Material::lambertian(spectrum(&[(360.0, 0.0), (830.0, 0.0)]));
    let emitter = || black().with_emission(SpectralRadiance::new(1.0));
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::surface(
            SpectralSurface::dielectric_between(glass.clone(), Some(water.clone()), 0.0)
                .expect("range"),
        ),
    ));
    // Water side (above) and glass side (below), with the emitter on the side of the reflection.
    let (above, below) = if camera_in_water {
        (emitter(), black())
    } else {
        (black(), emitter())
    };
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 1.0, 0.0), v(0.0, -1.0, 0.0))),
        above,
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, -1.0, 0.0), v(0.0, 1.0, 0.0))),
        below,
    ));
    scene
}

/// Degree of polarization of the reflected light from the interface seen from outside (water,
/// camera ray going down) and from inside (glass, camera ray going up), at the Brewster angle and
/// at two angles on either side. Constant indices, so that the Brewster angle is the same for
/// every sampled wavelength. The closed form is `|R_s − R_p| / (R_s + R_p)`, which is 1 exactly
/// at the Brewster angle (both sides).
///
/// Terms: PH-08-033, PH-08-008
#[test]
fn brewster_reflection_from_inside_and_outside_is_fully_polarized() {
    let glass = constant_index(1.5);
    let water = constant_index(1.333);
    let config = PathConfig::default();
    let rng = Rng::new(0x0061_00B5, 2);
    for camera_in_water in [true, false] {
        let (n_cam, n_other): (f64, f64) = if camera_in_water {
            (1.333, 1.5)
        } else {
            (1.5, 1.333)
        };
        let scene = brewster_scene(&glass, &water, camera_in_water);
        // Brewster: tan θ = n_other / n_cam (the camera side is the incident side).
        let theta_b = (n_other / n_cam).atan();
        for theta in [theta_b, theta_b - 0.2, theta_b + 0.2] {
            let (sa, ca) = (theta.sin(), theta.cos());
            let ray = if camera_in_water {
                Ray::new(v(0.0, 0.5, 0.0), v(sa, -ca, 0.0))
            } else {
                Ray::new(v(0.0, -0.5, 0.0), v(sa, ca, 0.0))
            };
            let (rs, rp) = fresnel_sp(n_cam, n_other, ca);
            let expected = (rs - rp).abs() / (rs + rp);

            let mut total = [0.0_f64; 4];
            for s in 0..4000_u32 {
                let u = (f64::from(s) + 0.5) / 4000.0;
                let waves = SampledWavelengths::<4>::sample_hero(u);
                let out = trace_path_polarized(
                    &scene,
                    ray,
                    &waves,
                    &rng,
                    0,
                    s,
                    &config,
                    v(1.0, 0.0, 0.0),
                );
                for st in out {
                    for (t, c) in total.iter_mut().zip(st.s) {
                        *t += c;
                    }
                }
            }
            let dop =
                (total[1] * total[1] + total[2] * total[2] + total[3] * total[3]).sqrt() / total[0];
            eprintln!(
                "camera in {}: θ {theta:.4}, DOP {dop:.12}, closed form {expected:.12}",
                if camera_in_water { "water" } else { "glass" }
            );
            assert!(total[0] > 0.0, "no reflected light reached the camera");
            assert_close_abs(dop, expected, 1e-9, "degree of polarization");
        }
    }
}

/// Glass shell in air: outer glass sphere (radius 1, air outside) and inner water sphere
/// (radius 0.8) inside it. The inner surface has the water inside and the glass outside, so its
/// normal points into the glass. Both spheres are lossless.
fn shell_scene(glass: Glass, water: Glass) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::surface(SpectralSurface::dielectric(glass.clone(), 0.0).expect("range")),
    ));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 0.8)),
        Material::surface(
            SpectralSurface::dielectric_between(water, Some(glass), 0.0).expect("range"),
        ),
    ));
    scene
}

/// White furnace of the glass shell with water inside: a lossless interface system under a
/// uniform environment must return the environment radiance (1) for every sample, every
/// wavelength. Checked with the constant indices (no dispersion) and with the dispersive glass
/// and water (the hero-only dispersive rule).
///
/// Terms: PH-08-008, PH-08-009, PH-08-038
#[test]
fn glass_shell_with_water_inside_is_a_white_furnace() {
    let cases: [(&str, Glass, Glass); 2] = [
        ("constant", constant_index(1.5), constant_index(1.333)),
        ("dispersive", nbk7(), water_like()),
    ];
    let config = PathConfig {
        max_depth: 4096,
        ..PathConfig::default()
    };
    const N: u32 = 40_000;
    for (name, glass, water) in cases {
        let scene = shell_scene(glass, water);
        let rng = Rng::new(0x0061_0F00, 4);
        // Channel average of each path. The hero rotation makes the individual channels biased
        // by design (index 0 is always the hero), so only the average over channels is tested.
        // With dispersion a path carries only its hero, weighted by N, so its average is 1
        // exactly: the tolerance is then the rounding error alone.
        let mut values = Vec::with_capacity(N as usize);
        for i in 0..N {
            // A random ray from z = −5 towards the disk of radius 0.9 in the plane z = 0.
            let r = 0.9 * rng.uniform_f64(i, 1, 0).sqrt();
            let phi = 2.0 * std::f64::consts::PI * rng.uniform_f64(i, 1, 1);
            let target = v(r * phi.cos(), r * phi.sin(), 0.0);
            let origin = v(0.0, 0.0, -5.0);
            let ray = Ray::new(origin, target - origin);
            let u = rng.uniform_f64(i, 1, 2);
            let waves = SampledWavelengths::<4>::sample_hero(u);
            let l = trace_path(&scene, ray, &waves, &rng, i, 0, &config);
            values.push(l.iter().map(|x| x.value()).sum::<f64>() / 4.0);
        }
        let (mean, err) = mean_and_error(&values);
        eprintln!(
            "{name}: furnace mean {mean:.9} ± {err:.1e} (|mean − 1|/σ = {:.2})",
            (mean - 1.0).abs() / err
        );
        assert!(
            (mean - 1.0).abs() <= SIGMA_LIMIT * err + 1e-12,
            "{name}: furnace mean {mean} differs from 1 by more than {SIGMA_LIMIT} σ"
        );
    }
}

/// Pinhole with the conventions of `Camera::look_at` and `Camera::primary_ray`, written as the
/// inverse mapping, for the light tracer.
struct PinholeCam {
    eye: Vec3<f64>,
    forward: Vec3<f64>,
    right: Vec3<f64>,
    up: Vec3<f64>,
    tan_half: f64,
    aspect: f64,
    width: f64,
    height: f64,
}

impl PinholeCam {
    fn new(eye: Vec3<f64>, target: Vec3<f64>, vfov: f64, (w, h): (usize, usize)) -> Self {
        let forward = (target - eye).normalized();
        let right = forward.cross(v(0.0, 1.0, 0.0)).normalized();
        let up = right.cross(forward);
        Self {
            eye,
            forward,
            right,
            up,
            tan_half: (0.5 * vfov).tan(),
            aspect: w as f64 / h as f64,
            width: w as f64,
            height: h as f64,
        }
    }
}

impl CameraConnector for PinholeCam {
    fn eye(&self, _u: [f64; 2]) -> Vec3<f64> {
        self.eye
    }

    fn sensor(&self, eye: Vec3<f64>, point: Vec3<f64>) -> Option<Sensor> {
        let w = point - eye;
        let depth = w.dot(self.forward);
        if depth <= 0.0 {
            return None;
        }
        let q = w * (1.0 / depth) - self.forward;
        let s = q.dot(self.right);
        let t = q.dot(self.up);
        let x = (s / (self.tan_half * self.aspect) + 1.0) * self.width / 2.0;
        let y = (1.0 - t / self.tan_half) * self.height / 2.0;
        let norm_sq = 1.0 + s * s + t * t;
        let plane_area =
            4.0 * self.tan_half * self.tan_half * self.aspect / (self.width * self.height);
        Some(Sensor {
            x,
            y,
            inv_jacobian: norm_sq.powf(1.5) / plane_area,
        })
    }
}

fn mean_and_error(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn pixel_mean(p: &[SpectralRadiance; 4]) -> f64 {
    p.iter().map(|l| l.value()).sum::<f64>() / 4.0
}

/// Mean over the pixels of block (`bx`, `by`) of a `grid x grid` split of a `w x h` image.
fn block_mean(img: &[f64], (w, h): (usize, usize), grid: usize, bx: usize, by: usize) -> f64 {
    let (x0, x1) = (bx * w / grid, (bx + 1) * w / grid);
    let (y0, y1) = (by * h / grid, (by + 1) * h / grid);
    let mut sum = 0.0;
    let mut count = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            sum += img[y * w + x];
            count += 1.0;
        }
    }
    sum / count
}

/// The caustic split (ADR-0004) under a glass shell with water inside, lit from one side by a
/// wide Sun. Light crosses both the outer and the inner interface before it reaches the floor,
/// so the light tracer must cross the exterior medium of the inner surface correctly (its
/// `η²` removal and its side choice). The unidirectional tracer and the split must agree block by
/// block within 5σ, and the light tracer must carry a visible share of some block.
///
/// Terms: PH-08-051, PH-08-087, PH-08-008
#[test]
fn shell_caustic_split_matches_unidirectional_by_region() {
    const GRID: usize = 4;
    const SEEDS: u64 = 6;
    let alpha = 0.2;
    let size = (24, 24);
    let spp = 512;
    let mut scene = shell_scene(constant_index(1.5), constant_index(1.333));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, -1.2, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(spectrum(&[(360.0, 0.5), (830.0, 0.5)])),
    ));
    let sun_dir = v(1.0, 1.5, 0.3).normalized();
    scene.set_sun(SunDisk::new(sun_model(), constants(), sun_dir, alpha));

    let eye = v(3.0, 1.0, 6.0);
    let target = v(0.0, -0.3, 0.0);
    let camera = Camera::look_at(eye, target, v(0.0, 1.0, 0.0), 0.7);
    let connector = PinholeCam::new(eye, target, 0.7, size);
    let light_config = LightConfig {
        center: v(0.0, 0.0, 0.0),
        radius: 2.0,
        max_depth: 64,
    };
    let uni_cfg = PathConfig::default();
    let split_cfg = PathConfig {
        light_split: true,
        ..PathConfig::default()
    };

    let blocks = GRID * GRID;
    let mut uni = vec![Vec::new(); blocks];
    let mut split = vec![Vec::new(); blocks];
    let mut light_only = vec![Vec::new(); blocks];
    for seed in 0..SEEDS {
        let u = render(&scene, &camera, size, spp, 300 + seed, 4, &uni_cfg);
        let p = render(&scene, &camera, size, spp, 300 + seed, 4, &split_cfg);
        let l = render_light(
            &scene,
            &connector,
            size,
            spp * size.0 as u32 * size.1 as u32,
            400 + seed,
            &light_config,
        );
        let u_img: Vec<f64> = u.iter().map(pixel_mean).collect();
        let s_img: Vec<f64> = p
            .iter()
            .zip(&l)
            .map(|(a, b)| pixel_mean(a) + pixel_mean(b))
            .collect();
        let l_img: Vec<f64> = l.iter().map(pixel_mean).collect();
        for b in 0..blocks {
            let (bx, by) = (b % GRID, b / GRID);
            uni[b].push(block_mean(&u_img, size, GRID, bx, by));
            split[b].push(block_mean(&s_img, size, GRID, bx, by));
            light_only[b].push(block_mean(&l_img, size, GRID, bx, by));
        }
    }

    let mut max_share = 0.0_f64;
    for b in 0..blocks {
        let (mu, eu) = mean_and_error(&uni[b]);
        let (ms, es) = mean_and_error(&split[b]);
        let (ml, _) = mean_and_error(&light_only[b]);
        let sigma = (eu * eu + es * es).sqrt();
        max_share = max_share.max(ml / mu);
        eprintln!(
            "block {b:2}: unidirectional {mu:.5e} ± {eu:.1e}, split {ms:.5e} ± {es:.1e}, \
             |diff|/σ = {:.2}, light share {:.4}",
            (mu - ms).abs() / sigma,
            ml / mu
        );
        assert!(
            (mu - ms).abs() <= SIGMA_LIMIT * sigma,
            "block {b}: |{mu} - {ms}| exceeds {SIGMA_LIMIT} σ = {}",
            SIGMA_LIMIT * sigma
        );
    }
    eprintln!("largest light-tracer share of a block: {max_share:.4}");
    assert!(
        max_share > 0.005,
        "light tracer share {max_share} is too small for the test to be sensitive"
    );
}

/// Caustic split compared with the unidirectional tracer, block by block, within 5σ (the same
/// procedure as `shell_caustic_split_matches_unidirectional_by_region`), for a given scene,
/// camera and light configuration. Returns the largest light-tracer share of a block.
#[allow(clippy::too_many_arguments)]
fn assert_split_by_region(
    label: &str,
    scene: &Scene,
    eye: Vec3<f64>,
    target: Vec3<f64>,
    size: (usize, usize),
    spp: u32,
    seeds: u64,
    light_config: &LightConfig,
) -> f64 {
    const GRID: usize = 4;
    let camera = Camera::look_at(eye, target, v(0.0, 1.0, 0.0), 0.7);
    let connector = PinholeCam::new(eye, target, 0.7, size);
    let uni_cfg = PathConfig::default();
    let split_cfg = PathConfig {
        light_split: true,
        ..PathConfig::default()
    };
    let blocks = GRID * GRID;
    let mut uni = vec![Vec::new(); blocks];
    let mut split = vec![Vec::new(); blocks];
    let mut light_only = vec![Vec::new(); blocks];
    for seed in 0..seeds {
        let u = render(scene, &camera, size, spp, 500 + seed, 4, &uni_cfg);
        let p = render(scene, &camera, size, spp, 500 + seed, 4, &split_cfg);
        let l = render_light(
            scene,
            &connector,
            size,
            spp * size.0 as u32 * size.1 as u32,
            600 + seed,
            light_config,
        );
        let u_img: Vec<f64> = u.iter().map(pixel_mean).collect();
        let s_img: Vec<f64> = p
            .iter()
            .zip(&l)
            .map(|(a, b)| pixel_mean(a) + pixel_mean(b))
            .collect();
        let l_img: Vec<f64> = l.iter().map(pixel_mean).collect();
        for b in 0..blocks {
            let (bx, by) = (b % GRID, b / GRID);
            uni[b].push(block_mean(&u_img, size, GRID, bx, by));
            split[b].push(block_mean(&s_img, size, GRID, bx, by));
            light_only[b].push(block_mean(&l_img, size, GRID, bx, by));
        }
    }
    let mut max_share = 0.0_f64;
    for b in 0..blocks {
        let (mu, eu) = mean_and_error(&uni[b]);
        let (ms, es) = mean_and_error(&split[b]);
        let (ml, _) = mean_and_error(&light_only[b]);
        let sigma = (eu * eu + es * es).sqrt();
        max_share = max_share.max(ml / mu);
        eprintln!(
            "{label} block {b:2}: unidirectional {mu:.5e} ± {eu:.1e}, split {ms:.5e} ± {es:.1e}, \
             |diff|/σ = {:.2}, light share {:.4}",
            (mu - ms).abs() / sigma,
            ml / mu
        );
        assert!(
            (mu - ms).abs() <= SIGMA_LIMIT * sigma,
            "{label} block {b}: |{mu} - {ms}| exceeds {SIGMA_LIMIT} σ = {}",
            SIGMA_LIMIT * sigma
        );
    }
    max_share
}

/// The light tracer with an odd number of interface crossings. The sun enters the glass through
/// a single plane (one transmission, from air into glass), then lights a diffuse floor inside the
/// glass, which the camera (also inside the glass) sees directly. The path `L S D E` has one
/// transmission, so the power factor of the light tracer does not cancel in pairs: its
/// `η²` handling must be right for a single crossing. The unidirectional tracer (BSDF sampling
/// through the plane) is the reference.
///
/// Terms: PH-08-051, PH-08-008, PH-08-087
#[test]
fn single_crossing_light_path_matches_unidirectional_by_region() {
    assert_single_crossing(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::surface(SpectralSurface::dielectric(constant_index(1.5), 0.0).expect("range")),
    ));
}

/// An absorbing glass shell around a clear water core, lit by a wide Sun over a diffuse floor. The
/// light leaves the core through its exterior side and must be absorbed again in the shell.
///
/// The eye is in the air: the path tracer starts camera rays in the ambient medium, so a camera
/// inside an absorbing body is not supported yet.
#[test]
fn absorbing_shell_split_matches_unidirectional_by_region() {
    let (glass, water) = (constant_index(1.5), constant_index(1.333));
    let absorber = MediumSpec::new(
        spectrum(&[(360.0, 0.8), (830.0, 0.8)]),
        spectrum(&[(360.0, 0.0), (830.0, 0.0)]),
        0.0,
    )
    .expect("medium");
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::surface(SpectralSurface::dielectric(glass.clone(), 0.0).expect("range"))
            .with_interior(absorber.clone()),
    ));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 0.7)),
        Material::surface(
            SpectralSurface::dielectric_between(water, Some(glass), 0.0).expect("range"),
        )
        .with_exterior(absorber),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, -1.2, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(spectrum(&[(360.0, 0.5), (830.0, 0.5)])),
    ));
    scene.set_sun(SunDisk::new(
        sun_model(),
        constants(),
        v(3.0_f64.sqrt(), 1.0, 0.0).normalized(),
        0.2,
    ));
    let light_config = LightConfig {
        center: v(0.0, 0.0, 0.0),
        radius: 1.0,
        max_depth: 64,
    };
    // The camera looks at the caustic beside the sphere.
    let max_share = assert_split_by_region(
        "absorbing shell",
        &scene,
        v(-2.2, 4.0, 3.0),
        v(-2.2, -1.2, 0.0),
        (24, 24),
        512,
        6,
        &light_config,
    );
    assert!(
        max_share > 0.05,
        "light tracer share {max_share} is too small"
    );
}

/// A caustic that falls on rough metal: both halves of the split must use the same (multiple
/// scattering) model of the metal.
#[test]
fn caustic_on_rough_metal_split_matches_unidirectional_by_region() {
    let flat = |x: f64| spectrum(&[(360.0, x), (830.0, x)]);
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::surface(SpectralSurface::dielectric(constant_index(1.5), 0.0).expect("range")),
    ));
    // Index 0 + 3i reflects everything, so what single scattering loses is not absorption.
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, -1.2, 0.0), v(0.0, 1.0, 0.0))),
        Material::surface(SpectralSurface::conductor(flat(0.0), flat(3.0), 0.8)),
    ));
    scene.set_sun(SunDisk::new(
        sun_model(),
        constants(),
        v(3.0_f64.sqrt(), 1.0, 0.0).normalized(),
        0.2,
    ));
    let light_config = LightConfig {
        center: v(0.0, 0.0, 0.0),
        radius: 1.0,
        max_depth: 64,
    };
    let max_share = assert_split_by_region(
        "rough metal",
        &scene,
        v(-2.2, 4.0, 3.0),
        v(-2.2, -1.2, 0.0),
        (24, 24),
        2048,
        8,
        &light_config,
    );
    assert!(
        max_share > 0.05,
        "light tracer share {max_share} is too small"
    );
}

/// Air, a dispersive glass plate and absorbing water over an emitting floor, seen obliquely.
/// Closed form: `L = T1 T2 / (1 - R1 R2) · exp(-σ d / cos θ_w) / n_w²` (radiance 1 leaves the floor
/// in water; the light reflected down is absorbed by the black floor).
#[test]
fn air_glass_absorbing_water_matches_fresnel_and_beer_lambert() {
    let (glass, water) = (nbk7(), water_like());
    let (sigma, depth) = (0.7, 1.0);
    let absorber = MediumSpec::new(
        spectrum(&[(360.0, sigma), (830.0, sigma)]),
        spectrum(&[(360.0, 0.0), (830.0, 0.0)]),
        0.0,
    )
    .expect("medium");
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::surface(SpectralSurface::dielectric(glass.clone(), 0.0).expect("range")),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, -0.1, 0.0), v(0.0, -1.0, 0.0))),
        Material::surface(
            SpectralSurface::dielectric_between(glass.clone(), Some(water.clone()), 0.0)
                .expect("range"),
        )
        .with_exterior(absorber),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, -0.1 - depth, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(spectrum(&[(360.0, 0.0), (830.0, 0.0)]))
            .with_emission(SpectralRadiance::new(1.0)),
    ));
    let config = PathConfig {
        rr_start_depth: u32::MAX,
        ..PathConfig::default()
    };
    let rng = Rng::new(0x0064_0501, 9);
    for u in [0.2, 0.6] {
        let waves = SampledWavelengths::<1>::sample_hero(u);
        let nm = waves.nm()[0];
        let (ng, nw) = (index_at(&glass, nm), index_at(&water, nm));
        for theta in [0.5_f64, 1.2] {
            let cos_g = (1.0 - (theta.sin() / ng).powi(2)).sqrt();
            let cos_w = (1.0 - (theta.sin() / nw).powi(2)).sqrt();
            let r1 = fresnel_unpolarized(1.0, ng, theta.cos());
            let r2 = fresnel_unpolarized(ng, nw, cos_g);
            let expected = (1.0 - r1) * (1.0 - r2) / (1.0 - r1 * r2)
                * (-sigma * depth / cos_w).exp()
                / (nw * nw);
            let ray = Ray::new(v(0.0, 1.0, 0.0), v(theta.sin(), -theta.cos(), 0.0));
            let count = 100_000_u32;
            let (mut sum, mut sum_sq) = (0.0, 0.0);
            for k in 0..count {
                let l = trace_path(&scene, ray, &waves, &rng, 0, k, &config)[0].value();
                sum += l;
                sum_sq += l * l;
            }
            let m = f64::from(count);
            let mean = sum / m;
            let se = ((sum_sq / m - mean * mean).max(0.0) / m).sqrt();
            eprintln!("{nm:.0} nm, {theta} rad: {mean:.6} ± {se:.1e}, closed form {expected:.6}");
            assert!((mean - expected).abs() < 5.0 * se + 1e-12);
        }
    }
}

fn assert_single_crossing(interface: Primitive) {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(interface);
    // A finite diffuse ball inside the glass, so that the light tracer's bounding sphere covers
    // every lit point (an infinite floor would be lit far outside the emitting disk).
    let ball_center = v(0.0, -2.0, 0.0);
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(ball_center, 1.0)),
        Material::lambertian(spectrum(&[(360.0, 0.5), (830.0, 0.5)])),
    ));
    scene.set_sun(SunDisk::new(
        sun_model(),
        constants(),
        v(0.5, 1.0, 0.2).normalized(),
        0.2,
    ));
    // The emitting disk must cover the sun rays before the refraction at the plane as well as
    // the ball: a ray that bends at the plane lands on the ball from a plane point up to ~2 m
    // away, so the bounding sphere is taken around the plane patch that matters.
    let light_config = LightConfig {
        center: v(0.0, -1.0, 0.0),
        radius: 4.0,
        max_depth: 64,
    };
    let max_share = assert_split_by_region(
        "single crossing",
        &scene,
        v(0.0, -0.5, 3.5),
        ball_center,
        (24, 24),
        512,
        6,
        &light_config,
    );
    eprintln!("single crossing: largest light-tracer share of a block: {max_share:.4}");
    assert!(
        max_share > 0.005,
        "light tracer share {max_share} is too small for the test to be sensitive"
    );
}

/// A dispersive interface whose two media have the same index does not disperse: the path tracer
/// carries all four wavelengths through it (no hero-only rule). Under a uniform environment of
/// radiance 1 and a lossless interface, every channel of every path is then exactly 1. If the
/// dispersion rule were applied, only the hero channel would survive (with weight N).
///
/// Terms: PH-08-008, PH-08-038
#[test]
fn same_index_pair_carries_all_wavelengths_without_dispersion() {
    let glass = nbk7();
    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.0, 0.0), 1.0)),
        Material::surface(
            SpectralSurface::dielectric_between(glass.clone(), Some(glass), 0.0).expect("range"),
        ),
    ));
    let config = PathConfig::default();
    let rng = Rng::new(0x0061_5A3E, 5);
    for i in 0..2000_u32 {
        let r = 0.9 * rng.uniform_f64(i, 1, 0).sqrt();
        let phi = 2.0 * std::f64::consts::PI * rng.uniform_f64(i, 1, 1);
        let target = v(r * phi.cos(), r * phi.sin(), 0.0);
        let origin = v(0.0, 0.0, -5.0);
        let ray = Ray::new(origin, target - origin);
        let waves = SampledWavelengths::<4>::sample_hero(rng.uniform_f64(i, 1, 2));
        let l = trace_path(&scene, ray, &waves, &rng, i, 0, &config);
        for (c, x) in l.iter().enumerate() {
            assert_close_abs(x.value(), 1.0, 1e-12, &format!("sample {i}, channel {c}"));
        }
    }
}
