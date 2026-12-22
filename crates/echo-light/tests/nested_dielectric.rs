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
    CameraConnector, LightConfig, Sensor, trace_light_sample,
};
use echo_light::integrator::polarized::trace_path_polarized;
use echo_light::integrator::{
    Material, PathConfig, Primitive, Scene, SpectralSurface, SunDisk, trace_path,
};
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

/// Pinned checksums of the baseline (see the module documentation).
const BASELINE_SCALAR: u64 = 0x2b5e_b8bc_4d52_6231;
const BASELINE_POLARIZED: u64 = 0x9150_c210_2350_51a5;
const BASELINE_LIGHT: u64 = 0xf34b_7109_17ab_b7ca;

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
            let arrival_n = if front { v(0.0, 1.0, 0.0) } else { v(0.0, -1.0, 0.0) };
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
            assert_close_abs(s.value, 1.0, 1e-12, "throughput of an index-matched interface");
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
            assert_close_abs(steps[1].cos_in, (1.0 - sg * sg).sqrt(), 1e-12, "angle in glass");
            assert_close_abs(steps[2].cos_in, (1.0 - sw_direct * sw_direct).sqrt(), 1e-12, "angle in water");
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
            assert_close_abs(steps[1].cos_in, (1.0 - sw * sw).sqrt(), 1e-12, "angle in water");
            assert_close_abs(steps[2].cos_in, (1.0 - sg * sg).sqrt(), 1e-12, "angle in glass");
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
