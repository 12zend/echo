//! Glass on the table: a prism that spreads a slit of light into its colours, and a lens on a flat
//! whose thin air gap shows Newton's rings.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::units::Length;
use echo_light::integrator::extended::surface::{Backing, Film, FilmLayer};
use echo_light::integrator::extended::{Extended, ScalarField, ToLocal};
use echo_light::integrator::{Material, Primitive};
use echo_optmat::dispersion::Glass;
use echo_optmat::wave_optics::newton::gap_thickness;

use super::kit::white;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{matte, special};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, library, stuff};

/// Dense flint N-SF11, SCHOTT data sheet (Sellmeier coefficients as listed by SCHOTT and
/// refractiveindex.info; n_d = 1.78472, ν_d = 25.68). SCHOTT tabulates 0.37–2.5 µm; 0.36–0.37 µm
/// is extrapolated.
const SF11: &str = r#"
name = "N-SF11"
[sellmeier]
B = [1.73759695, 0.313747346, 1.89878101]
C_um2 = [0.013188707, 0.0623068142, 155.23629]
valid_range_um = [0.3, 2.5]
"#;

pub(super) fn flint() -> Result<Glass, String> {
    Glass::from_toml_str(SF11).map_err(|e| e.to_string())
}

fn index(g: &Glass, nm: f64) -> f64 {
    g.refractive_index(Length::new(nm * 1e-9))
        .unwrap_or(f64::NAN)
}

/// Clear body of a glass.
fn body(g: Glass) -> Material {
    Material::surface(echo_light::integrator::SpectralSurface::Dielectric {
        glass: g,
        alpha: 0.0,
        exterior: None,
        scattering: echo_light::integrator::Scattering::Single,
    })
}

/// Angle of incidence (rad) at the minimum deviation of a prism of the apex angle `apex` and the
/// index `n`, and the deviation there: `n sin(A/2) = sin((A + δ)/2)`.
///
/// Terms: PH-08-008, PH-08-038
pub(super) fn minimum_deviation(n: f64, apex: f64) -> (f64, f64) {
    let i = (n * (0.5 * apex).sin()).asin();
    (i, 2.0 * i - apex)
}

/// Unit vector in the plane `y = 0` at the angle `a` from `+x` towards `+z`.
fn heading(a: f64) -> V {
    v(a.cos(), 0.0, a.sin())
}

/// Equilateral prism of the side `s` and the height `h`, standing on the table: apex towards `−z`,
/// base along `x` at `+z`. Light that crosses it parallel to the base goes along `+x` inside.
fn prism_body(s: f64, h: f64) -> Surf {
    let r = s / 3f64.sqrt();
    let corners = [
        v(0.0, 0.0, -r),
        v(0.5 * s, 0.0, 0.5 * r),
        v(-0.5 * s, 0.0, 0.5 * r),
    ];
    // Edges ground with a chamfer of 0.3 mm, as on real prisms.
    let cut = 0.0003;
    let mut ring = Vec::new();
    for k in 0..3 {
        let (p, a, b) = (corners[k], corners[(k + 2) % 3], corners[(k + 1) % 3]);
        ring.push(p + (a - p).normalized() * cut);
        ring.push(p + (b - p).normalized() * cut);
    }
    let mut s = Surf::default();
    let n = ring.len() as u32;
    for (y, _) in [(0.0, 0), (h, 1)] {
        for p in &ring {
            s.v.push(v(p.x, y, p.z));
        }
    }
    // Bottom faces down, top up; the ring runs clockwise seen from above.
    for k in 1..n - 1 {
        s.push(0, k + 1, k);
        s.push(n, n + k, n + k + 1);
    }
    for k in 0..n {
        let j = (k + 1) % n;
        s.push(k, j, n + j);
        s.push(k, n + j, n + k);
    }
    // All faces turn the same way; turn them outwards.
    let volume: f64 =
        s.t.iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| s.v[i as usize]);
                a.dot(b.cross(c))
            })
            .sum();
    if volume < 0.0 {
        s.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    s
}

fn prism(cx: &Cx) -> Result<Parts, String> {
    let s = cx.get("side") * 1e-2;
    let h = 1.25 * s;
    let g = flint()?;
    let apex = PI / 3.0;
    let (i, _) = minimum_deviation(index(&g, 589.3), apex);
    // The slit stands where yellow light reaches the camera at the least deviation.
    let toward = heading(PI / 6.0 - i);
    let d = cx.get("distance");
    let slit = toward * -d;
    let mut p: Vec<Primitive> = Vec::new();
    // The prism stands on a small round table, as on a spectroscope.
    let lift = 0.04;
    let mut glass = prism_body(s, h);
    glass.map(|q| q + v(0.0, lift, 0.0));
    p.push(glass.with(body(g))?);
    let stand = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.03, 0.0),
            (0.03, 0.006),
            (0.008, 0.006),
            (0.008, lift - 0.004),
            (0.032, lift - 0.004),
            (0.032, lift - 1e-5),
            (0.0, lift - 1e-5),
        ],
        64,
    );
    p.push(stand.with(crate::surfaces::metal("Al", 0.25)?)?);
    // Oak table in a darkened room.
    let top = Surf::block(v(-0.6, -0.03, -0.4), v(0.5, 0.0, 0.45), 0.003);
    p.push(top.with(stuff::oak(0.5, 3)?)?);
    // Light box: a black box whose front is a black card with a slit, a lamp behind.
    let (w, high) = (cx.get("slit") * 1e-3, 0.1);
    let face = toward; // the slit looks along `toward`
    let across = v(-face.z, 0.0, face.x);
    let at = |a: f64, y: f64, b: f64| slit + across * a + v(0.0, y, 0.0) + face * b;
    let quad = |c0: V, c1: V, c2: V, c3: V| {
        let mut q = Surf {
            v: vec![c0, c1, c2, c3],
            t: Vec::new(),
        };
        q.push(0, 1, 2);
        q.push(0, 2, 3);
        q
    };
    let (half, y0, y1) = (0.06, 0.0, 0.13);
    let (sy0, sy1) = (0.016, 0.016 + high);
    // Card in front, in four pieces around the slit, facing the prism.
    let mut card = Surf::default();
    for (a0, a1, b0, b1) in [
        (-half, -0.5 * w, y0, y1),
        (0.5 * w, half, y0, y1),
        (-0.5 * w, 0.5 * w, y0, sy0),
        (-0.5 * w, 0.5 * w, sy1, y1),
    ] {
        card.add(quad(
            at(a0, b0, 0.0),
            at(a1, b0, 0.0),
            at(a1, b1, 0.0),
            at(a0, b1, 0.0),
        ));
    }
    p.push(card.with(matte([0.025; 3]))?);
    // Box behind the card.
    let mut boxed = Surf::block(v(-half, y0, -0.12), v(half, y1, -1e-3), 0.002);
    boxed.map(|q| at(q.x, q.y, q.z));
    p.push(boxed.with(matte([0.03; 3]))?);
    // Opal glass behind the slit, lit from inside.
    p.push(
        quad(
            at(-0.5 * w - 1e-3, sy0 - 1e-3, -6e-4),
            at(0.5 * w + 1e-3, sy0 - 1e-3, -6e-4),
            at(0.5 * w + 1e-3, sy1 + 1e-3, -6e-4),
            at(-0.5 * w - 1e-3, sy1 + 1e-3, -6e-4),
        )
        .with(Material::lambertian(flat(0.8)).with_emission_spectrum(white(cx.get("lamp"))))?,
    );
    Ok(p.into())
}

/// Air film of the thickness `d(r)` between a lens of the radius of curvature `radius` and a flat,
/// as nodes every `step` from the axis.
///
/// Terms: PH-08-105
pub(super) fn gap(radius: f64, step: f64, n: usize) -> Vec<f64> {
    (0..=n)
        .map(|k| {
            gap_thickness(Length::new(radius), Length::new(step * k as f64))
                .map_or(1e-3, |d| d.value())
        })
        .collect()
}

fn newton(cx: &Cx) -> Result<Parts, String> {
    let radius = cx.get("radius");
    let (rl, tl) = (0.5 * cx.get("lens") * 1e-2, 0.004);
    let (rp, tp) = (0.03, 0.006);
    // The index of N-BK7 at the d line, the same at every wavelength: over the band it changes the
    // 4 % reflections of the faces by a few hundredths of them, and a glass without dispersion
    // keeps every wavelength of a path (less colour noise).
    let nd = index(&library::clear("N-BK7")?, 587.56);
    let glass = Glass::from_function("N-BK7 (n_d)", [0.3, 2.5], move |_| nd);
    // Gap of the air under the lens, for the film on its lower face.
    let step = rl / 400.0;
    let film = Film {
        layers: vec![FilmLayer {
            n: flat(1.0),
            k: flat(0.0),
            thickness: ScalarField::Radial {
                center: v(0.0, tp, 0.0),
                axis: v(0.0, 1.0, 0.0),
                step,
                values: Arc::from(gap(radius, step, 401)),
            },
        }],
        backing: Backing::Clear {
            outside: Some(glass.clone()),
            inside: Some(glass.clone()),
        },
        alpha: 0.0,
        to_local: ToLocal::identity(),
    };
    // Flat: round, its top open where the lens lies, so the light passes the gap only once.
    let flat_plate = Surf::lathe(&[(0.0, 0.0), (rp, 0.0), (rp, tp), (rl, tp)], 128);
    // Lens: the lower face is the film; the sag of the curve, r²/2R, is below 0.1 mm and left out.
    let lens = Surf::lathe(&[(rl, tp), (rl, tp + tl), (0.0, tp + tl)], 128);
    let under = Surf::lathe(&[(0.0, tp), (rl, tp)], 128);
    let cloth = Surf::heights((0.08, 0.08), (2, 2), |_, _| -1e-4);
    // Lamp of opal glass straight above, whose image the gap shows.
    let lamp = Surf::grid(1, 1, false, |a, b| {
        v(0.4 * (b - 0.5), 0.45, 0.4 * (a - 0.5))
    });
    Ok(vec![
        cloth.with(matte([0.015; 3]))?,
        lamp.with(Material::lambertian(flat(0.8)).with_emission_spectrum(white(cx.get("lamp"))))?,
        flat_plate.with(body(glass.clone()))?,
        lens.with(body(glass))?,
        under.with(special(Extended::Film(film)))?,
    ]
    .into())
}

/// Index of PMMA at 589 nm, from the one-term Sellmeier fit of Sultanova et al., Acta Physica
/// Polonica A 116, 585 (2009): `n² − 1 = 1.1819 λ² / (λ² − 0.011313 µm²)`.
pub(super) fn pmma() -> f64 {
    let l2 = 0.5893f64.powi(2);
    (1.0 + 1.1819 * l2 / (l2 - 0.011_313)).sqrt()
}

/// Whether a ray that runs parallel to the axis of a rod of the radius `r`, at `offset` from the
/// axis towards the outside of a bend of the radius `bend` (to the axis), stays inside by total
/// reflection: it meets the outer face at `sin θ = (bend + offset) / (bend + r)`.
///
/// Terms: PH-08-009, PH-08-118
#[cfg(test)]
fn guided(n: f64, r: f64, bend: f64, offset: f64) -> bool {
    (bend + offset) / (bend + r) >= 1.0 / n
}

/// Path of the rod: a straight run along `+x` from the lamp, a half turn upwards of the radius
/// `bend`, and a straight run back along `−x`.
fn rod_path(bend: f64, run: f64, y: f64) -> Vec<V> {
    let mut path = Vec::new();
    for i in 0..=20 {
        path.push(v(-run + run * f64::from(i) / 20.0, y, 0.0));
    }
    for i in 1..=60 {
        let a = PI * f64::from(i) / 60.0;
        path.push(v(bend * a.sin(), y + bend * (1.0 - a.cos()), 0.0));
    }
    for i in 1..=20 {
        path.push(v(-0.6 * run * f64::from(i) / 20.0, y + 2.0 * bend, 0.0));
    }
    path
}

fn fibre(cx: &Cx) -> Result<Parts, String> {
    let r = 0.5 * cx.get("diameter") * 1e-3;
    let bend = cx.get("bend") * 1e-2;
    let (run, y) = (0.1, 0.03);
    let path = rod_path(bend, run, y);
    // Smooth side without ends, and flat polished ends.
    let tube = Surf::tube(&path, 48, |_| r);
    let side = Surf {
        v: tube.v.clone(),
        t: tube
            .t
            .iter()
            .copied()
            .filter(|t| {
                let ring = |i: u32| i as usize / 48;
                let rings = [ring(t[0]), ring(t[1]), ring(t[2])];
                rings.iter().min() != rings.iter().max()
            })
            .collect(),
    };
    let caps = Surf {
        v: tube.v,
        t: tube
            .t
            .into_iter()
            .filter(|t| {
                let ring = |i: u32| i as usize / 48;
                ring(t[0]) == ring(t[1]) && ring(t[1]) == ring(t[2])
            })
            .collect(),
    };
    let n = pmma();
    let acrylic = Glass::from_function("PMMA (589 nm)", [0.3, 2.5], move |_| n);
    let start = path[0];
    // LED behind the first end, in a black holder.
    let led = Surf::grid(24, 1, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        start - v(2e-4, 0.0, 0.0) + v(0.0, s, c) * (r * (1.0 - b))
    });
    let holder = Surf::block(
        start + v(-0.03, -0.012, -0.012),
        start + v(0.008, 0.012, 0.012),
        0.002,
    );
    let mut p = vec![
        side.round(body(acrylic.clone()))?,
        caps.with(body(acrylic))?,
        led.with(Material::lambertian(flat(0.5)).with_emission_spectrum(white(cx.get("lamp"))))?,
        holder.with(matte([0.02; 3]))?,
    ];
    // The holder stands on a foot; the rod is held by the holder alone.
    p.push(
        Surf::block(
            v(start.x - 0.025, 0.0, -0.01),
            v(start.x + 0.003, start.y - 0.012, 0.01),
            0.002,
        )
        .with(matte([0.03; 3]))?,
    );
    let top = Surf::block(v(-0.5, -0.03, -0.35), v(0.4, 0.0, 0.3), 0.003);
    p.push(top.with(stuff::walnut(0.4, 6)?)?);
    Ok(p.into())
}

pub(super) const PRISM: Phenomenon = Phenomenon {
    id: "prism",
    label: "プリズムで色に分かれる細い光",
    group: Group::Light,
    terms: &["PH-08-038", "PH-08-008"],
    about: "重フリントガラス N-SF11（SCHOTT のセルマイヤー係数）の正三角柱を通して、光の箱の細い\
            スリットを見る。屈折率が波長で違うので、スリットの像は虹の帯に広がる。箱は黄色の光が\
            最小偏角で目に届く向きに置く。スリットの奥は D65 の白い光（輝度は入力）",
    inputs: &[
        input("side", "プリズムの辺", "cm", 4.0, 2.0, 8.0),
        input("slit", "スリットの幅", "mm", 1.0, 0.2, 10.0),
        input("distance", "光の箱までの距離", "m", 0.35, 0.15, 1.0),
        input("lamp", "スリットの輝度", "cd/m²", 3000.0, 100.0, 20_000.0),
    ],
    duration: None,
    view: View::new([0.416, 0.068, 0.277], [0.0, 0.06, 0.0], 13.0, Light::Studio),
    build: prism,
};

pub(super) const FIBRE: Phenomenon = Phenomenon {
    id: "optical_fibre",
    label: "曲げたアクリル棒の中を進む光",
    group: Group::Light,
    terms: &["PH-08-118", "PH-08-009"],
    about: "白い LED の光が直径 8 mm のアクリル（PMMA）棒に入り、曲がりでも全反射で外に漏れずに\
            先の端まで届いて光る。光ファイバーと同じ仕組み。曲げ半径が r(n+1)/(n−1) より小さいと\
            軸に平行な光の一部が漏れる。屈折率は 589 nm の値で一定（分散は扱わない）。\
            棒の傷や汚れによる散乱は入れていない",
    inputs: &[
        input("diameter", "棒の直径", "mm", 8.0, 2.0, 20.0),
        input("bend", "曲げ半径", "cm", 4.0, 1.0, 10.0),
        input("lamp", "LED の輝度", "cd/m²", 50_000.0, 1000.0, 1e6),
    ],
    duration: None,
    view: View::new([-0.32, 0.13, 0.26], [-0.02, 0.06, 0.0], 30.0, Light::Studio),
    build: fibre,
};

pub(super) const NEWTON: Phenomenon = Phenomenon {
    id: "newton_rings",
    label: "ニュートンリング",
    group: Group::Light,
    terms: &["PH-08-105", "PH-08-030", "PH-08-031"],
    about: "曲率半径の大きい平凸レンズ（N-BK7）を平らなガラスに載せる。あいだの空気の厚さ \
            R − √(R² − r²) の膜で、上と下の面で返る光の位相がずれて干渉し、中心が暗い色の輪になる。\
            膜の干渉は波長ごとに計算する。レンズのふくらみ（0.1 mm 以下）は形に入れていない",
    inputs: &[
        input("radius", "レンズの曲率半径", "m", 10.0, 0.5, 50.0),
        input("lens", "レンズの直径", "cm", 4.0, 1.0, 5.0),
        input("lamp", "真上の照明の輝度", "cd/m²", 3000.0, 100.0, 20_000.0),
    ],
    duration: None,
    view: View::new([0.0, 0.16, 0.035], [0.0, 0.01, 0.0], 12.0, Light::Studio),
    build: newton,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flint_has_its_catalogue_index_and_dispersion() {
        let g = flint().unwrap();
        let (nd, nf, nc) = (index(&g, 587.56), index(&g, 486.13), index(&g, 656.27));
        assert!((nd - 1.78472).abs() < 2e-5, "{nd}");
        let abbe = (nd - 1.0) / (nf - nc);
        assert!((abbe - 25.68).abs() < 0.05, "{abbe}");
    }

    /// A ray traced through the faces with Snell's law leaves at the deviation of the formula, and
    /// blue is bent more than red.
    #[test]
    fn the_prism_bends_blue_more_than_red() {
        let g = flint().unwrap();
        let refract = |d: V, n: V, eta: f64| {
            // `n` against `d`.
            let c = -d.dot(n);
            let k = 1.0 - eta * eta * (1.0 - c * c);
            d * eta + n * (eta * c - k.sqrt())
        };
        let body = prism_body(0.04, 0.04);
        let faces: Vec<(V, V)> = body
            .t
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| body.v[i as usize]);
                (a, (b - a).cross(c - a).normalized())
            })
            .filter(|(_, n)| n.y.abs() < 1e-9)
            .collect();
        let (i, dev) = minimum_deviation(index(&g, 589.3), PI / 3.0);
        let d_in = heading(PI / 6.0 - i);
        let mut out = Vec::new();
        for nm in [450.0, 589.3, 650.0] {
            let n = index(&g, nm);
            // Left face: outward normal at 210° from `+x`.
            let left = heading(PI + PI / 6.0);
            let right = heading(-PI / 6.0);
            assert!(faces.iter().any(|f| (f.1 - left).norm() < 1e-9));
            assert!(faces.iter().any(|f| (f.1 - right).norm() < 1e-9));
            let inside = refract(d_in, left, 1.0 / n);
            let leave = refract(inside, right * -1.0, n);
            out.push(leave.z.atan2(leave.x) - d_in.z.atan2(d_in.x));
        }
        assert!((out[1] - dev).abs() < 1e-9, "{} {dev}", out[1]);
        assert!(out[0] > out[1] && out[1] > out[2]);
        // Spread of about 5° from blue to red for this flint.
        let spread = (out[0] - out[2]).to_degrees();
        assert!((3.0..7.0).contains(&spread), "{spread}");
    }

    /// The film's dark rings, where `2 d = m λ`, lie at `√(m λ R)`.
    #[test]
    fn dark_rings_follow_the_square_root_of_their_number() {
        let (radius, step) = (10.0, 1e-5);
        let d = gap(radius, step, 1000);
        let lambda = 589e-9;
        for m in 1..=4 {
            // First node where the two-way path passes m wavelengths.
            let k = d
                .iter()
                .position(|&x| 2.0 * x >= f64::from(m) * lambda)
                .unwrap();
            let r = k as f64 * step;
            let expect = (f64::from(m) * lambda * radius).sqrt();
            assert!((r - expect).abs() <= step, "{m}: {r} {expect}");
        }
    }

    /// A bend lets every ray along the axis through when `bend/r ≥ (n+1)/(n−1)`; a trace across the
    /// half turn with reflections at the two faces agrees with the rule for each offset.
    #[test]
    fn rays_stay_in_the_rod_when_the_bend_is_wide_enough() {
        let n = pmma();
        assert!((n - 1.4906).abs() < 5e-4, "{n}");
        let r = 0.004;
        let trace = |bend: f64, offset: f64| {
            // Bend about the origin, from the polar angle 0 to π; the ray starts on the x axis.
            let (mut p, mut d) = (V::new(bend + offset, 0.0, 0.0), V::new(0.0, 1.0, 0.0));
            for _ in 0..10_000 {
                // Next meeting with a circle of the radius `rho`.
                let hit = |rho: f64| {
                    let b = p.dot(d);
                    let c = p.dot(p) - rho * rho;
                    let disc = b * b - c;
                    if disc < 0.0 {
                        return None;
                    }
                    [-b - disc.sqrt(), -b + disc.sqrt()]
                        .into_iter()
                        .filter(|t| *t > 1e-12)
                        .reduce(f64::min)
                };
                let t = [hit(bend + r), hit(bend - r)]
                    .into_iter()
                    .flatten()
                    .reduce(f64::min)
                    .unwrap();
                p = p + d * t;
                if p.y.atan2(p.x) < 0.0 {
                    return true;
                }
                let normal = p.normalized();
                let cos = d.dot(normal).abs();
                if (1.0 - cos * cos).sqrt() < 1.0 / n {
                    return false;
                }
                d = d - normal * (2.0 * d.dot(normal));
            }
            true
        };
        for bend in [0.012, 0.016, 0.02, 0.04] {
            // Rays inside the rod, off its faces.
            for k in 1..40 {
                let offset = -r + 2.0 * r * f64::from(k) / 40.0;
                // Tiny offsets from the edge decide nothing about the rule.
                let edge = (bend + offset) / (bend + r) - 1.0 / n;
                if edge.abs() < 1e-6 {
                    continue;
                }
                assert_eq!(
                    trace(bend, offset),
                    guided(n, r, bend, offset),
                    "{bend} {offset}"
                );
            }
            let all = (1..40).all(|k| guided(n, r, bend, -r + 2.0 * r * f64::from(k) / 40.0));
            let worst = (bend - r + 2.0 * r / 40.0) / (bend + r) >= 1.0 / n;
            assert_eq!(all, worst, "{bend}");
            assert_eq!(
                guided(n, r, bend, -r),
                bend / r >= (n + 1.0) / (n - 1.0),
                "{bend}"
            );
        }
    }
}
