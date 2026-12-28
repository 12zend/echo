use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::spectral::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, Spectrum};
use echo_core::units::SpectralRadiance;
use echo_optmat::dispersion::Glass;

use super::super::{Primitive, SunDisk, trace_path};
use super::surface::{
    Backing, Coat, Film, FilmLayer, Fluorescent, Grating, Grooves, Sheet, respond_of,
};
use super::*;
use crate::geometry::{Mesh, Plane, Shape, Sphere, TriangleMesh};
use crate::integrator::SpectralSurface;
use crate::volume::heterogeneous::Lattice;

const N: usize = 4;

fn params() -> &'static echo_params::ParamSet {
    static P: std::sync::OnceLock<echo_params::ParamSet> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params");
        echo_params::Registry::load_dir(dir)
            .unwrap()
            .with_overrides(&echo_params::Overrides::new())
            .unwrap()
    })
}

fn planck() -> PlanckConstants {
    PlanckConstants::from_params(params()).unwrap()
}

fn water() -> Glass {
    Glass::from_function("water", [0.3, 1.0], |_| 1.33)
}

fn flat(v: f64) -> Spectrum {
    let at = |nm: f64| (Length::new(nm * 1e-9), v);
    Spectrum::new(&[at(LAMBDA_MIN_NM), at(LAMBDA_MAX_NM)]).unwrap()
}

fn linear(a: f64, b: f64) -> Spectrum {
    let at = |nm: f64, v: f64| (Length::new(nm * 1e-9), v);
    Spectrum::new(&[at(LAMBDA_MIN_NM, a), at(LAMBDA_MAX_NM, b)]).unwrap()
}

fn sky(v: f64) -> Scene {
    Scene::new(SpectralRadiance::new(v))
}

fn ray(o: [f64; 3], to: [f64; 3]) -> Ray {
    let v = |a: [f64; 3]| Vec3::new(a[0], a[1], a[2]);
    Ray::new(v(o), v(to) - v(o))
}

/// Mean over all channels and paths, with its standard error.
fn mean(scene: &Scene, r: Ray, n: u32) -> (f64, f64) {
    let rng = Rng::new(7, 1);
    let config = PathConfig::default();
    let (mut a, mut b) = (0.0, 0.0);
    for s in 0..n {
        let w = SampledWavelengths::<N>::sample_hero(rng.uniform_f64(0, s, 2));
        let l = trace_path(scene, r, &w, &rng, 0, s, &config);
        let v = l.iter().map(|x| x.value()).sum::<f64>() / N as f64;
        a += v;
        b += v * v;
    }
    let m = a / f64::from(n);
    (
        m,
        ((b / f64::from(n) - m * m) / f64::from(n)).max(0.0).sqrt(),
    )
}

#[track_caller]
fn agree(a: (f64, f64), b: (f64, f64)) {
    let s = (a.1 * a.1 + b.1 * b.1).sqrt();
    let e = (a.0 - b.0).abs();
    assert!(
        e < 4.0 * s + 1e-9 * a.0.abs(),
        "{a:?} and {b:?} differ by {:.1} sigma",
        e / s
    );
    assert!(s < 0.03 * a.0.abs().max(1e-300), "noisy: {a:?} {b:?}");
}

fn ground(albedo: f64) -> Primitive {
    Primitive::new(
        Shape::Plane(Plane::new(Vec3::zero(), Vec3::new(0.0, 0.0, 1.0))),
        Material::lambertian(flat(albedo)),
    )
}

fn sphere(c: [f64; 3], r: f64, m: Material) -> Primitive {
    Primitive::new(
        Shape::Sphere(Sphere::new(Vec3::new(c[0], c[1], c[2]), r)),
        m,
    )
}

fn ext(e: Extended) -> Material {
    Material::surface(SpectralSurface::Extended(Arc::new(e)))
}

fn vacuum_box(m: MediumSpec) -> Primitive {
    // Water against water: no refraction, only the medium inside.
    let glass = water();
    let s = SpectralSurface::dielectric_between(glass.clone(), Some(glass), 0.0).unwrap();
    let c = |x: f64, y: f64, z: f64| Vec3::new(x, y, z);
    let v = vec![
        c(-1.0, -1.0, -1.0),
        c(1.0, -1.0, -1.0),
        c(1.0, 1.0, -1.0),
        c(-1.0, 1.0, -1.0),
        c(-1.0, -1.0, 1.0),
        c(1.0, -1.0, 1.0),
        c(1.0, 1.0, 1.0),
        c(-1.0, 1.0, 1.0),
    ];
    let t = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [1, 2, 6],
        [1, 6, 5],
        [0, 4, 7],
        [0, 7, 3],
    ];
    let mesh = crate::geometry::Mesh::new(TriangleMesh::new(v, t).unwrap());
    Primitive::new(mesh, Material::surface(s).with_interior(m))
}

fn sun() -> SunDisk {
    SunDisk::new(
        echo_optmat::emission::sun::SunModel::from_params(params()).unwrap(),
        planck(),
        Vec3::new(0.4, 0.3, 0.8),
        0.02,
    )
}

#[test]
fn ordinary_scenes_keep_their_expectation() {
    let mut a = sky(3e12);
    a.set_sun(sun());
    a.push(ground(0.6));
    let metal = SpectralSurface::conductor(flat(0.3), flat(3.0), 0.3);
    a.push(sphere([0.9, 0.3, 0.5], 0.5, Material::surface(metal)));
    let fog = MediumSpec::new(linear(0.1, 0.3), linear(0.8, 0.4), 0.5).unwrap();
    let glass = water();
    let s = SpectralSurface::dielectric_between(glass.clone(), Some(glass), 0.0).unwrap();
    a.push(sphere(
        [-0.6, 0.4, 0.8],
        0.7,
        Material::surface(s).with_interior(fog),
    ));
    let mut b = a.clone();
    b.use_extended();
    for to in [[0.2, 0.0, 0.0], [-0.5, 0.3, 0.8], [0.9, 0.3, 0.6]] {
        let r = ray([0.0, -4.0, 1.5], to);
        agree(mean(&a, r, 40_000), mean(&b, r, 40_000));
    }
}

/// The colours of a path that part at a glass ball are walked one by one: the mean of each stays that of
/// the plain path tracer, which follows only one.
#[test]
fn walking_every_colour_keeps_each_mean() {
    let glass = Glass::from_function("steep", [0.3, 1.0], |l| 1.9 - 0.6e6 * l.value());
    let mut scene = sky(0.3);
    scene.set_sun(sun());
    scene.push(ground(0.5));
    scene.push(sphere(
        [0.0, 0.0, 1.0],
        0.5,
        Material::surface(SpectralSurface::dielectric_between(glass, None, 0.0).unwrap()),
    ));
    let config = PathConfig::default();
    let r = ray([0.2, -4.0, 1.2], [0.2, 0.0, 1.1]);
    let bands = |scene: &Scene| {
        let rng = Rng::new(11, 1);
        let n = 60_000;
        let mut sums = [(0.0, 0.0); 3];
        for s in 0..n {
            let w = SampledWavelengths::<N>::sample_hero(rng.uniform_f64(0, s, 2));
            let l = trace_path(scene, r, &w, &rng, 0, s, &config);
            let mut one = [0.0; 3];
            for (v, l) in l.iter().zip(w.nm()) {
                one[(((l - LAMBDA_MIN_NM) / (LAMBDA_MAX_NM - LAMBDA_MIN_NM) * 3.0) as usize)
                    .min(2)] += v.value();
            }
            for (a, v) in sums.iter_mut().zip(one) {
                a.0 += v;
                a.1 += v * v;
            }
        }
        let n = f64::from(n);
        sums.map(|(a, b)| (a / n, ((b / n - (a / n).powi(2)) / n).sqrt()))
    };
    let plain = bands(&scene);
    scene.use_extended();
    for (a, b) in plain.into_iter().zip(bands(&scene)) {
        agree(a, b);
        // Less noise, though not for nothing: these paths cost four times as much.
        assert!(b.1 < 0.7 * a.1, "{a:?} {b:?}");
    }
}

#[test]
fn lamps_found_by_sampling_and_by_chance_agree() {
    let lamp = |r: f64| Material::lambertian(flat(0.2)).with_emission(SpectralRadiance::new(r));
    let mut a = sky(0.0);
    a.push(ground(0.7));
    a.push(sphere([0.8, 0.0, 1.0], 0.4, lamp(5.0)));
    let v = |x: f64, y: f64, z: f64| Vec3::new(x, y, z);
    let t = TriangleMesh::new(
        vec![v(-1.5, -0.5, 1.2), v(-0.4, -0.5, 0.9), v(-1.0, 0.8, 1.0)],
        vec![[0, 1, 2]],
    )
    .unwrap();
    a.push(Primitive::new(crate::geometry::Mesh::new(t), lamp(3.0)));
    let mut b = a.clone();
    b.use_extended();
    let r = ray([0.0, -4.0, 1.5], [0.1, 0.0, 0.0]);
    let (x, y) = (mean(&a, r, 200_000), mean(&b, r, 20_000));
    agree(x, y);
    assert!(y.1 < 2.0 * x.1);
}

#[test]
fn a_constant_volume_is_a_homogeneous_medium() {
    let (sa, ss) = (linear(0.2, 0.05), linear(0.3, 1.2));
    let mut a = sky(1.0);
    a.push(ground(0.5));
    a.push(vacuum_box(
        MediumSpec::new(sa.clone(), ss.clone(), 0.0).unwrap(),
    ));
    a.set_sun(sun());
    let mut b = sky(1.0);
    b.push(ground(0.5));
    b.set_sun(sun());
    let phase = Phase::HenyeyGreenstein(crate::volume::HenyeyGreenstein::new(0.0).unwrap());
    let v = Volume::lattice(lattice(|_| 1.0), sa, ss, phase).unwrap();
    b.add_volume(v);
    let r = ray([0.0, -4.0, 1.5], [0.1, 0.0, 0.3]);
    agree(mean(&a, r, 60_000), mean(&b, r, 60_000));
}

fn lattice(f: impl Fn(Vec3<f64>) -> f64) -> Lattice {
    let n = 17;
    let h = 2.0 / 16.0;
    let mut v = Vec::new();
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let at = Vec3::new(i as f64, j as f64, k as f64) * h - Vec3::new(1.0, 1.0, 1.0);
                v.push(f(at));
            }
        }
    }
    Lattice::new(Vec3::new(-1.0, -1.0, -1.0), Length::new(h), [n; 3], v).unwrap()
}

#[test]
fn volumes_absorb_by_beer_and_scatter_without_loss() {
    let ramp = || lattice(|p| 1.0 + p.x);
    let mut a = sky(1.0);
    a.add_volume(Volume::lattice(ramp(), flat(0.7), flat(0.0), Phase::Rayleigh).unwrap());
    // ∫(1 + x) dx over the box is 2.
    let got = mean(&a, ray([-4.0, 0.1, 0.2], [4.0, 0.1, 0.2]), 20_000);
    agree(got, ((-1.4_f64).exp(), 0.0));

    let mut b = sky(1.0);
    b.add_volume(Volume::lattice(ramp(), flat(0.0), linear(1.0, 4.0), Phase::Rayleigh).unwrap());
    agree(
        mean(&b, ray([-4.0, 0.1, 0.2], [4.0, 0.1, 0.2]), 20_000),
        (1.0, 0.0),
    );
}

#[test]
fn gas_glows_as_much_as_its_field_says() {
    let ball = || lattice(|p| (1.0 - 2.0 * p.norm()).max(0.0));
    let j = 3.0;
    let glow = |clear: f64| {
        Volume::lattice(ball(), flat(clear), flat(0.0), Phase::Rayleigh)
            .unwrap()
            .with_emission(VolumeEmission::Field(Arc::new(ball()), flat(j)))
            .placed(&ToLocal {
                linear: echo_core::math::Mat3::from_rows([
                    [0.0, 2.0, 0.0],
                    [-2.0, 0.0, 0.0],
                    [0.0, 0.0, 2.0],
                ]),
                translation: Vec3::new(0.0, 0.0, -2.0),
            })
    };
    // World: centre at height 1, radius 1/4. Through the centre ∫ = 2 · R/2.
    let mut a = sky(0.0);
    a.add_volume(glow(0.0));
    let direct = mean(&a, ray([0.0, -4.0, 1.0], [0.0, 0.0, 1.0]), 20_000);
    let line = 0.25 * j;
    assert!((direct.0 / line - 1.0).abs() < 0.02, "{direct:?} vs {line}");
    // The ground below sees a point source: E = (∫ j dV) / h², L = ρ E / π.
    a.push(ground(0.5));
    let got = mean(&a, ray([0.0, -4.0, 1.5], [0.0, 0.0, 0.0]), 40_000);
    let volume = 4.0 * PI * (0.25_f64.powi(3)) / 12.0;
    let want = 0.5 / PI * j * volume;
    assert!((got.0 / want - 1.0).abs() < 0.03, "{got:?} vs {want}");
    assert!(got.1 < 0.01 * got.0);
}

#[test]
fn thick_hot_gas_is_a_black_body() {
    let c = planck();
    let v = Volume::lattice(lattice(|_| 1.0), flat(60.0), flat(0.0), Phase::Rayleigh)
        .unwrap()
        .with_emission(VolumeEmission::Thermal(Arc::new(lattice(|_| 1800.0)), c));
    let mut a = sky(0.0);
    a.add_volume(v);
    let mut b = sky(0.0);
    b.push(
        sphere([0.0; 3], 1.0, Material::lambertian(flat(0.0)))
            .with_heat(ScalarField::Uniform(1800.0)),
    );
    let r = ray([0.0, -4.0, 0.0], [0.0, 0.0, 0.0]);
    agree(mean(&a, r, 40_000), mean(&b, r, 40_000));
}

impl Primitive {
    fn with_heat(mut self, temperature: ScalarField) -> Self {
        self.material = self.material.with_thermal(Thermal {
            temperature,
            to_local: ToLocal::identity(),
            constants: planck(),
        });
        self
    }
}

fn soap(nm: f64) -> FilmLayer {
    FilmLayer {
        n: flat(1.33),
        k: flat(0.0),
        thickness: ScalarField::Uniform(nm * 1e-9),
    }
}

fn bubble() -> Extended {
    Extended::Film(Film {
        layers: vec![soap(420.0)],
        backing: Backing::Clear {
            outside: None,
            inside: None,
        },
        alpha: 0.0,
        to_local: ToLocal::identity(),
    })
}

#[test]
fn nothing_is_lost_in_a_bubble_a_varnish_or_a_filmed_glass() {
    let coat = Coat::new(flat(1.0), water(), vec![], 0.0).unwrap();
    let rough = Coat::new(flat(1.0), water(), vec![], 0.05).unwrap();
    let glass = Film {
        layers: vec![soap(300.0)],
        backing: Backing::Clear {
            outside: None,
            inside: Some(water()),
        },
        alpha: 0.0,
        to_local: ToLocal::identity(),
    };
    for (e, slack) in [
        (bubble(), 2e-3),
        (Extended::Film(glass), 2e-3),
        (Extended::Coat(coat), 4e-3),
        (Extended::Coat(rough), 2e-2),
    ] {
        let mut a = sky(1.0);
        a.push(sphere([0.0; 3], 1.0, ext(e)));
        for x in [0.0, 0.6, 0.9] {
            let got = mean(&a, ray([x, -4.0, 0.0], [x, 0.0, 0.0]), 20_000);
            assert!((got.0 - 1.0).abs() < slack + 4.0 * got.1, "x {x}: {got:?}");
        }
    }
}

#[test]
fn a_bubble_lets_the_sun_through() {
    let light = |p: Option<Primitive>| {
        let mut a = sky(0.0);
        a.set_sun(sun());
        a.push(ground(0.5));
        a.use_extended();
        if let Some(p) = p {
            a.push(p);
        }
        mean(&a, ray([0.0, -9.0, 1.5], [0.0, 0.0, 0.0]), 40_000)
    };
    let bare = light(None);
    let d = Vec3::new(0.4, 0.3, 0.8).normalized();
    let film = Shape::Plane(Plane::new(d * 3.0, d));
    let under = light(Some(Primitive::new(film, ext(bubble()))));
    // A film at normal incidence reflects at most 8 %.
    let ratio = under.0 / bare.0;
    assert!((0.9..1.0).contains(&ratio), "{bare:?} {under:?}");
}

#[test]
fn amplitudes_of_a_bare_stack_are_those_of_fresnel() {
    use crate::polarization::vertex::interface_shape;
    use echo_optmat::fresnel::ComplexIor;
    let l = Length::new(550e-9);
    let same = |a: &Mueller, b: &Mueller| {
        for r in 0..4 {
            for c in 0..4 {
                assert!((a.m[r][c] - b.m[r][c]).abs() < 1e-9, "{a:?}\n{b:?}");
            }
        }
    };
    for cos in [0.9, 0.55, 0.2] {
        for (n, k) in [(1.5, 0.0), (0.3, 3.2)] {
            let (r, t) = respond_of(n, k, cos, l);
            let far = ComplexIor::new(n, k);
            same(
                &jones(r),
                &interface_shape(ComplexIor::real(1.0), far, cos, false),
            );
            if k == 0.0 {
                same(
                    &jones(t),
                    &interface_shape(ComplexIor::real(1.0), far, cos, true),
                );
            }
        }
    }
}

fn sheet(z: f64, kind: SheetKind) -> Primitive {
    Primitive::new(
        Shape::Plane(Plane::new(Vec3::new(0.0, 0.0, z), Vec3::new(0.0, 0.0, 1.0))),
        ext(Extended::Sheet(Sheet {
            kind,
            to_local: ToLocal::identity(),
        })),
    )
}

#[test]
fn polarizers_extinguish_and_a_retarder_opens_them() {
    let axis = |deg: f64| {
        let (s, c) = deg.to_radians().sin_cos();
        Vec3::new(c, s, 0.0)
    };
    let see = |parts: Vec<Primitive>| {
        let mut a = sky(1.0);
        parts.into_iter().for_each(|p| a.push(p));
        mean(&a, ray([0.0, 0.1, 5.0], [0.0, 0.1, 0.0]), 4_000).0
    };
    let p = |z: f64, deg: f64| sheet(z, SheetKind::Polarizer(axis(deg)));
    assert!((see(vec![p(1.0, 20.0)]) - 0.5).abs() < 1e-12);
    assert!(see(vec![p(1.0, 20.0), p(0.0, 110.0)]).abs() < 1e-12);
    assert!((see(vec![p(1.0, 20.0), p(0.0, 80.0)]) - 0.5 * 0.25).abs() < 1e-12);
    // Malus with a half-wave foil at 45°: sin²(πΔ/λ) averaged over the band.
    let foil = sheet(
        0.5,
        SheetKind::Retarder(ScalarField::Uniform(550e-9), axis(65.0)),
    );
    let got = see(vec![p(1.0, 20.0), foil, p(0.0, 110.0)]);
    let m = 1000;
    let want = (0..m)
        .map(|i| {
            let nm =
                LAMBDA_MIN_NM + (LAMBDA_MAX_NM - LAMBDA_MIN_NM) * (f64::from(i) + 0.5) / 1000.0;
            0.5 * (PI * 550.0 / nm).sin().powi(2)
        })
        .sum::<f64>()
        / f64::from(m);
    assert!((got - want).abs() < 0.01, "{got} vs {want}");
    // Shadow rays see the polarizers as well.
    let lit = |parts: Vec<Primitive>| {
        let mut a = sky(0.0);
        a.set_sun(sun());
        a.push(ground(0.5));
        parts.into_iter().for_each(|p| a.push(p));
        a.use_extended();
        mean(&a, ray([0.0, -1.0, 0.5], [0.0, 0.0, 0.0]), 4_000).0
    };
    let bare = lit(vec![]);
    assert!(lit(vec![p(1.0, 0.0), p(2.0, 90.0)]) < 0.02 * bare);
    assert!((lit(vec![p(1.0, 0.0), p(2.0, 0.0)]) / bare - 0.5).abs() < 0.02);
}

#[test]
fn a_dye_gives_back_one_photon_for_each_it_takes() {
    // Photon balance in a uniform field of equal power per wavelength: every photon that the
    // surface absorbs comes back redder. The number of photons is ∫ L λ dλ.
    let mark = |nm: f64, v: f64| (Length::new(nm * 1e-9), v);
    let absorb = Spectrum::new(&[
        mark(379.0, 0.0),
        mark(380.0, 0.9),
        mark(480.0, 0.9),
        mark(481.0, 0.0),
    ])
    .unwrap();
    let emit = Spectrum::new(&[mark(520.0, 0.0), mark(560.0, 2.0), mark(640.0, 0.0)]).unwrap();
    let dye = Fluorescent::new(flat(0.1), absorb.clone(), emit, 1.0).unwrap();
    let mut a = sky(1.0);
    a.push(sphere([0.0; 3], 1.0, ext(Extended::Fluorescent(dye))));
    let rng = Rng::new(3, 1);
    let n = 200_000;
    let mut photons = 0.0;
    for s in 0..n {
        let w = SampledWavelengths::<N>::sample_hero(rng.uniform_f64(0, s, 2));
        let r = ray([0.2, -4.0, 0.0], [0.2, 0.0, 0.0]);
        let l = trace_path(&a, r, &w, &rng, 0, s, &PathConfig::default());
        for (l, w) in l.iter().zip(w.nm()) {
            photons += (l.value() - 0.1) * w / (N as f64 * f64::from(n));
        }
    }
    let band = LAMBDA_MAX_NM - LAMBDA_MIN_NM;
    let taken = (0..47_000)
        .map(|i| LAMBDA_MIN_NM + 0.01 * (f64::from(i) + 0.5))
        .map(|nm| absorb.eval(Length::new(nm * 1e-9)) * nm * 0.01)
        .sum::<f64>()
        / band;
    assert!((photons / taken - 1.0).abs() < 0.02, "{photons} vs {taken}");
}

#[test]
fn a_grating_sends_each_colour_its_own_way() {
    let g = Grating {
        pitch: 1.6e-6,
        depth: 150e-9,
        duty: 0.5,
        grooves: Grooves::Straight(Vec3::new(1.0, 0.0, 0.0)),
        n: flat(0.0),
        k: flat(6.0),
        to_local: ToLocal::identity(),
    };
    let mut a = sky(1.0);
    a.push(Primitive::new(
        Shape::Plane(Plane::new(Vec3::zero(), Vec3::new(0.0, 0.0, 1.0))),
        ext(Extended::Grating(g)),
    ));
    // Sum of the efficiencies of the orders that exist: at most one, and most of it.
    let got = mean(&a, ray([0.0, 0.0, 5.0], [0.3, 0.0, 0.0]), 20_000);
    assert!(got.0 < 1.0 + 4.0 * got.1 && got.0 > 0.8, "{got:?}");
}

#[test]
fn lamps_shine_through_a_plain_sheet() {
    let lamp = Material::lambertian(flat(0.2)).with_emission(SpectralRadiance::new(5.0));
    let mut a = sky(0.1);
    a.push(ground(0.7));
    let v = |x: f64, y: f64, z: f64| Vec3::new(x, y, z);
    let t = TriangleMesh::new(
        vec![v(-1.5, -1.5, 3.0), v(1.5, -1.5, 3.0), v(0.0, 1.8, 3.0)],
        vec![[0, 2, 1]],
    )
    .unwrap();
    a.push(Primitive::new(crate::geometry::Mesh::new(t), lamp));
    let mut b = a.clone();
    a.use_extended();
    let foil = ext(Extended::Sheet(Sheet {
        kind: SheetKind::Retarder(ScalarField::Uniform(0.0), Vec3::new(1.0, 0.0, 0.0)),
        to_local: ToLocal::identity(),
    }));
    b.push(sphere([0.0, 0.0, 0.5], 0.5, foil));
    let r = ray([0.0, -4.0, 1.5], [0.1, 0.0, 0.0]);
    agree(mean(&a, r, 20_000), mean(&b, r, 20_000));
}

/// Body of water over the ground, whose surface at `y = 0.5` has the shape `h(x)`.
fn pool(h: impl Fn(f64) -> f64) -> Primitive {
    let (n, half) = (400u32, 20.0);
    let mut v = Vec::new();
    for i in 0..=n {
        let x = half * (2.0 * f64::from(i) / f64::from(n) - 1.0);
        for (y, z) in [
            (-0.1, -half),
            (-0.1, half),
            (0.5 + h(x), half),
            (0.5 + h(x), -half),
        ] {
            v.push(Vec3::new(x, y, z));
        }
    }
    let mut t = vec![[0, 1, 2], [0, 2, 3]];
    for i in 0..n {
        for k in 0..4 {
            let (a, b) = (4 * i + k, 4 * i + (k + 1) % 4);
            t.push([a, a + 4, b]);
            t.push([b, a + 4, b + 4]);
        }
    }
    let e = 4 * n;
    t.extend([[e, e + 2, e + 1], [e, e + 3, e + 2]]);
    let mut mesh = TriangleMesh::new(v, t).unwrap();
    // Outside is up on the surface.
    let up = mesh.triangles.iter().any(|t| {
        let [a, b, c] = t.map(|i| mesh.vertices[i as usize]);
        a.y > 0.3 && b.y > 0.3 && c.y > 0.3 && (b - a).cross(c - a).y > 0.0
    });
    if !up {
        mesh.triangles.iter_mut().for_each(|t| t.swap(1, 2));
    }
    Primitive::new(
        Mesh::new(mesh),
        Material::surface(SpectralSurface::dielectric(water(), 0.0).unwrap()),
    )
}

/// Under water the ground gets the sunlight that the surface lets in: `T` of what it gets when dry.
/// Waves move the light about, and keep its amount.
#[test]
fn the_sun_shines_into_water() {
    let albedo = 0.02;
    let light = |wave: Option<f64>| {
        let mut s = sky(0.0);
        s.set_sun(sun());
        s.push(Primitive::new(
            Shape::Plane(Plane::new(Vec3::zero(), Vec3::new(0.0, 1.0, 0.0))),
            Material::lambertian(flat(albedo)),
        ));
        if let Some(a) = wave {
            s.push(pool(|x| a * (2.0 * PI * x / 2.0).sin()));
        }
        s.use_extended();
        // Over one length of the wave.
        let k = if wave.is_some_and(|a| a > 0.0) {
            40u32
        } else {
            1
        };
        (0..k)
            .map(|i| {
                let x = 2.0 * (f64::from(i) + 0.5) / f64::from(k) - 1.0;
                mean(&s, ray([x, 0.2, 0.01], [x + 0.05, 0.0, 0.0]), 40_000 / k).0
            })
            .sum::<f64>()
            / f64::from(k)
    };
    let c = sun().direction().y;
    let i = (1.0 - (1.0 - c * c) / (1.33 * 1.33)).sqrt();
    let (rs, rp) = (
        (c - 1.33 * i) / (c + 1.33 * i),
        (1.33 * c - i) / (1.33 * c + i),
    );
    let t = 1.0 - 0.5 * (rs * rs + rp * rp);
    let dry = light(None);
    let level = light(Some(0.0)) / dry;
    // Light that goes up from the ground is thrown back by the surface: up to 1 % more here.
    assert!((0.99 * t..1.02 * t).contains(&level), "{level} {t}");
    let waves = light(Some(0.03)) / dry;
    assert!((waves / level - 1.0).abs() < 0.05, "{waves} {level}");
}

/// Bumpy, glossy material of the reflectance `rho`, a leaf when light goes `through`.
fn real(rho: f64, index: f64, through: f64, height: f64) -> Extended {
    use super::grain::{Grain, Pattern, Term};
    let term = |weight: f64, size: f64| Term {
        pattern: Pattern::Fractal {
            octaves: 4,
            hurst: 0.8,
        },
        size: [size; 3],
        weight,
        seed: 1,
    };
    let mut m = surface::Real::new(vec![flat(rho)], Grain::even(0.0), index).unwrap();
    m.alpha = Grain {
        base: 0.3,
        terms: vec![term(0.1, 0.3)],
        range: (0.1, 0.6),
        formula: None,
    };
    m.through = through;
    if height > 0.0 {
        m.relief = Some(Grain {
            base: 0.0,
            terms: vec![term(height, 0.2)],
            range: (-1.0, 1.0),
            formula: None,
        });
    }
    Extended::Real(m)
}

/// In an evenly bright surrounding a body that absorbs nothing looks like the surroundings: matte, under
/// a clear face, and as a leaf. A rough face and the slopes of the relief lose a few per cent.
#[test]
fn a_real_material_keeps_the_light() {
    let shine = |m: Extended| {
        let mut s = sky(1.0);
        s.push(sphere([0.0; 3], 1.0, ext(m)));
        mean(&s, ray([0.0, 0.0, 5.0], [0.3, 0.2, 0.0]), 40_000).0
    };
    let dull = shine(real(0.999, 1.0, 0.0, 0.0));
    assert!((dull - 1.0).abs() < 0.01, "{dull}");
    let glossy = shine(real(0.999, 1.5, 0.0, 0.0));
    assert!((0.93..1.01).contains(&glossy), "{glossy}");
    let leaf = shine(real(0.999, 1.5, 0.5, 0.0));
    assert!((0.9..1.01).contains(&leaf), "{leaf}");
    let bumpy = shine(real(0.999, 1.5, 0.0, 0.01));
    assert!((0.88..1.01).contains(&bumpy), "{bumpy}");
}

/// Cloth of threads that absorb nothing keeps the light as well: sheer, and with loose fibres, which scatter
/// once and so lose a little.
#[test]
fn cloth_keeps_the_light() {
    let shine = |weave: surface::Weave, through: f64| {
        let Extended::Real(mut m) = real(0.999, 1.0, through, 0.0) else {
            unreachable!()
        };
        m.weave = weave;
        let mut s = sky(1.0);
        s.push(sphere([0.0; 3], 1.0, ext(Extended::Real(m))));
        let look = |x: f64| mean(&s, ray([0.0, 0.0, 5.0], [x, 0.2, 0.0]), 40_000).0;
        (look(0.3), look(0.93))
    };
    let sheer = surface::Weave {
        open: 0.3,
        ahead: 0.6,
        spread: 0.25,
        fuzz: 0.0,
    };
    let (a, b) = shine(sheer, 0.6);
    assert!(
        (0.93..1.01).contains(&a) && (0.80..1.01).contains(&b),
        "{a} {b}"
    );
    let furry = surface::Weave {
        fuzz: 0.15,
        ..surface::Weave::default()
    };
    let (a, b) = shine(furry, 0.0);
    assert!(
        (0.90..1.01).contains(&a) && (0.75..1.01).contains(&b),
        "{a} {b}"
    );
}

/// A floor behind a curtain: the samples that aim at the opening do not change the mean, only the noise.
#[test]
fn aiming_at_the_window_keeps_the_mean() {
    let look = |aim: bool| {
        let mut s = sky(1.0);
        let wall = |a: Vec3<f64>, u: Vec3<f64>, v: Vec3<f64>| {
            let t = TriangleMesh::new(vec![a, a + u, a + u + v, a + v], vec![[0, 1, 2], [0, 2, 3]]);
            Mesh::new(t.unwrap())
        };
        let v = Vec3::new;
        let grey = || real(0.6, 1.0, 0.0, 0.0);
        // A closed box with a window of 1 m² in the wall at x = 0, which a curtain covers.
        for (a, u, w) in [
            (v(0.0, 0.0, 0.0), v(3.0, 0.0, 0.0), v(0.0, 0.0, 3.0)),
            (v(0.0, 3.0, 0.0), v(3.0, 0.0, 0.0), v(0.0, 0.0, 3.0)),
            (v(3.0, 0.0, 0.0), v(0.0, 3.0, 0.0), v(0.0, 0.0, 3.0)),
            (v(0.0, 0.0, 0.0), v(3.0, 0.0, 0.0), v(0.0, 3.0, 0.0)),
            (v(0.0, 0.0, 3.0), v(3.0, 0.0, 0.0), v(0.0, 3.0, 0.0)),
            (v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0), v(0.0, 0.0, 3.0)),
            (v(0.0, 2.0, 0.0), v(0.0, 1.0, 0.0), v(0.0, 0.0, 3.0)),
            (v(0.0, 1.0, 0.0), v(0.0, 1.0, 0.0), v(0.0, 0.0, 1.0)),
            (v(0.0, 1.0, 2.0), v(0.0, 1.0, 0.0), v(0.0, 0.0, 1.0)),
        ] {
            s.push(Primitive::new(wall(a, u, w), ext(grey())));
        }
        let Extended::Real(mut m) = real(0.9, 1.0, 0.6, 0.0) else {
            unreachable!()
        };
        m.weave.open = 0.2;
        s.push(Primitive::new(
            wall(v(0.05, 0.9, 0.9), v(0.0, 1.2, 0.0), v(0.0, 0.0, 1.2)),
            ext(Extended::Real(m)),
        ));
        if aim {
            s.add_portal(crate::integrator::Portal::new(
                v(0.0, 1.0, 1.0),
                v(0.0, 1.0, 0.0),
                v(0.0, 0.0, 1.0),
            ));
        }
        mean(&s, ray([2.0, 1.5, 1.5], [1.2, 0.0, 1.4]), 60_000).0
    };
    let (blind, aimed) = (look(false), look(true));
    assert!((aimed / blind - 1.0).abs() < 0.04, "{blind} {aimed}");
}

/// The Sun goes straight through the gaps of a net, less at a slant, and the light behind is the open share.
#[test]
fn the_sun_shines_through_a_net() {
    let behind = |open: f64, slant: f64| {
        let Extended::Real(mut m) = real(0.0, 1.0, 0.0, 0.0) else {
            unreachable!()
        };
        m.weave.open = open;
        let mut s = sky(1.0);
        s.push(Primitive::new(
            Shape::Plane(Plane::new(Vec3::zero(), Vec3::new(0.0, 0.0, 1.0))),
            ext(Extended::Real(m)),
        ));
        mean(&s, ray([0.0, 0.0, 1.0], [slant, 0.0, 0.0]), 60_000).0
    };
    assert!((behind(0.4, 0.0) - 0.4).abs() < 0.01);
    // Threads cover 1 − √0.4 of each direction; at 45° they look √1.5 times as wide.
    let slant = (1.0 - (1.0 - 0.4f64.sqrt()) * 1.5f64.sqrt()).powi(2);
    assert!((behind(0.4, 1.0) - slant).abs() < 0.01);
}

/// A rough bright ground under an even sky stays bright towards the horizon.
#[test]
fn rough_ground_is_not_black_at_grazing_angles() {
    let Extended::Real(mut m) = real(0.5, 1.4, 0.0, 0.0) else {
        unreachable!()
    };
    m.alpha = grain::Grain::even(0.75);
    let mut s = sky(1.0);
    s.push(Primitive::new(
        Shape::Plane(Plane::new(Vec3::zero(), Vec3::new(0.0, 1.0, 0.0))),
        ext(Extended::Real(m)),
    ));
    let look = |far: f64| mean(&s, ray([0.0, 1.0, 0.0], [far, 0.0, 0.0]), 20_000).0;
    let (steep, low) = (look(0.1), look(30.0));
    assert!(low > 0.9 * steep && low < 1.2 * steep, "{steep} {low}");
}

/// Far things take the colour of the air, near ones keep theirs, and in between the contrast falls to
/// 2 % at the visibility.
#[test]
fn haze_hides_far_things() {
    let look = |d: f64, visibility: f64| {
        let mut s = sky(1e12);
        s.push(sphere(
            [0.0, 2.0, -d - 1.0],
            1.0,
            Material::lambertian(flat(0.0)),
        ));
        if visibility > 0.0 {
            let h = Haze::new(&s, visibility, 0.0).unwrap();
            s.set_haze(h);
        }
        mean(&s, ray([0.0, 2.0, 0.0], [0.0, 2.0, -d]), 64).0
    };
    assert!(look(1.0, 2e4) < 1e-3 * look(1e6, 2e4));
    let far = look(4e5, 2e4);
    let left = |x: f64| 1.0 - look(x, 2e4) / far;
    // Averaged over the colours, which reach differently far.
    let at = left(2e4);
    assert!((0.012..0.04).contains(&at), "{at}");
    assert!((left(1e4) - at.sqrt()).abs() < 0.03);
}
