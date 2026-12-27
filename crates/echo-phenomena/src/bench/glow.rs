//! Light that is left after the lamp goes out, and the shadow of a lamp of some size.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::spectral::{Spectrum, cie1931_2deg};
use echo_core::units::Length;
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::{Material, Primitive};

use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, rgb, stuff};

/// Spectral radiance (W m⁻² sr⁻¹ m⁻¹) of the shape `shape` scaled to the luminance `nits`.
fn with_luminance(shape: impl Fn(f64) -> f64, nits: f64) -> Spectrum {
    let y: f64 = (360..=830)
        .map(|nm| {
            let l = Length::new(f64::from(nm) * 1e-9);
            683.0 * shape(f64::from(nm)) * cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum();
    rgb::sampled(|l| nits * shape(l.value() * 1e9) / y)
}

/// Afterglow of strontium aluminate (SrAl₂O₄:Eu²⁺,Dy³⁺): a green band at 520 nm of about 80 nm
/// width (Matsuzawa et al., J. Electrochem. Soc. 143, 2670 (1996)).
const PEAK: f64 = 520.0;
const WIDTH: f64 = 80.0;

/// Luminance (cd/m²) `t` s after the light went out: the hyperbolic decay `L ∝ (t + t₀)^(−n)` of
/// persistent phosphors, through `at_10` (cd/m²) at ten minutes.
///
/// Terms: PH-08-062
pub(super) fn afterglow(t: f64, at_10: f64, n: f64) -> f64 {
    let t0 = 30.0;
    at_10 * ((600.0 + t0) / (t.max(0.0) + t0)).powf(n)
}

/// Flat star of five points of the outer radius `r`, turned by `a`, `thick` deep below `y`.
fn star(c: V, r: f64, a: f64, thick: f64) -> Surf {
    let rim: Vec<V> = (0..10)
        .map(|k| {
            let q = if k % 2 == 0 { r } else { 0.42 * r };
            let (s, co) = (a + PI * f64::from(k) / 5.0).sin_cos();
            c + v(q * co, 0.0, q * s)
        })
        .collect();
    let mut s = Surf::default();
    s.v.push(c - v(0.0, thick, 0.0));
    for p in &rim {
        s.v.push(*p - v(0.0, thick, 0.0));
    }
    for p in &rim {
        s.v.push(*p);
    }
    // Face down, then the sides.
    for k in 0..10u32 {
        let j = (k + 1) % 10;
        s.push(0, 1 + j, 1 + k);
        s.push(1 + k, 1 + j, 11 + j);
        s.push(1 + k, 11 + j, 11 + k);
    }
    s
}

fn stars(cx: &Cx) -> Result<Parts, String> {
    let nits = afterglow(cx.time, cx.get("glow") * 1e-3, cx.get("decay"));
    let rng = Rng::new(cx.count("seed") as u64, 0x57A2);
    let ceiling = 2.4;
    let mut glowing = Surf::default();
    // Stars stuck to the ceiling: where, how large and how turned is random.
    let count = cx.count("stars");
    for i in 0..count as u32 {
        let u = |k| rng.uniform_f64(i, k, 0);
        let c = v(2.6 * (u(0) - 0.5), ceiling - 1e-4, 2.0 * (u(1) - 0.5) - 0.6);
        let r = 0.015 + 0.035 * u(2) * u(2);
        glowing.add(star(c, r, 2.0 * PI * u(3), 0.002));
    }
    // A crescent moon.
    let moon: Vec<V> = (0..=40)
        .flat_map(|k| {
            let a = -0.5 * PI + PI * f64::from(k) / 40.0;
            let (s, co) = a.sin_cos();
            [
                v(0.08 * co, 0.0, 0.08 * s),
                v(0.03 * co + 0.035, 0.0, 0.07 * s),
            ]
        })
        .collect();
    let mut m = Surf {
        v: moon
            .iter()
            .map(|p| *p + v(0.55, ceiling - 0.0021, -0.9))
            .collect(),
        t: Vec::new(),
    };
    for k in 0..40u32 {
        let (a, b, c, d) = (2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 3);
        m.push(a, c, b);
        m.push(b, c, d);
    }
    glowing.add(m);
    let green = with_luminance(
        |nm| (-0.5 * ((nm - PEAK) / (WIDTH / 2.355)).powi(2)).exp(),
        nits,
    );
    // Pale yellow-green plastic with the phosphor in it.
    let glow = crate::surfaces::matte([0.62, 0.68, 0.45]).with_emission_spectrum(green);
    // Room: ceiling of plaster, walls, a lamp shade that is off, a curtain with a gap.
    let mut room = Surf::cuboid(v(-1.8, ceiling, -2.2), v(1.8, ceiling + 0.1, 1.8));
    room.add(Surf::cuboid(v(-1.8, 0.0, -2.3), v(1.8, ceiling, -2.2)));
    room.add(Surf::cuboid(v(1.8, 0.0, -2.3), v(1.9, ceiling, 1.8)));
    room.add(Surf::cuboid(v(-1.9, 0.0, -2.3), v(-1.8, ceiling, 1.8)));
    let shade = Surf::lathe(
        &[
            (0.0, ceiling - 0.02),
            (0.05, ceiling - 0.02),
            (0.05, ceiling - 0.35),
            (0.2, ceiling - 0.55),
            (0.19, ceiling - 0.55),
            (0.045, ceiling - 0.36),
        ],
        64,
    );
    let mut shade = shade;
    shade.map(|p| p + v(0.0, 0.0, -0.5));
    Ok(vec![
        glowing.with(glow)?,
        room.with(stuff::plaster([0.85, 0.84, 0.8], 5)?)?,
        shade.round(matte([0.7, 0.68, 0.62]))?,
    ]
    .into())
}

/// Planck's law in relative units at `nm`, for the temperature `kelvin`.
fn planck(nm: f64, kelvin: f64) -> f64 {
    // c₂ = hc/k = 1.438777 × 10⁻² m K (CODATA 2018).
    let l = nm * 1e-9;
    1.0 / (l.powi(5) * ((1.438_777e-2 / (l * kelvin)).exp() - 1.0))
}

/// Shadow on the table of a point `p` (y = 0): the share of the lamp of the radius `big` at `lamp`
/// that the ball of the radius `r` at `ball` hides, by `n × n` points on the lamp's disc as seen
/// from `p`.
///
/// Terms: PH-08-087
#[cfg(test)]
fn hidden(p: V, lamp: V, big: f64, ball: V, r: f64, n: usize) -> f64 {
    let axis = (lamp - p).normalized();
    let side = crate::shapes::perpendicular(axis);
    let up = axis.cross(side);
    let (mut inside, mut hid) = (0usize, 0usize);
    for i in 0..n {
        for j in 0..n {
            let (a, b) = (
                2.0 * (i as f64 + 0.5) / n as f64 - 1.0,
                2.0 * (j as f64 + 0.5) / n as f64 - 1.0,
            );
            if a * a + b * b > 1.0 {
                continue;
            }
            inside += 1;
            let q = lamp + side * (a * big) + up * (b * big);
            let d = q - p;
            let len = d.norm();
            let d = d * (1.0 / len);
            // Distance of the ball's centre from the line.
            let t = (ball - p).dot(d).clamp(0.0, len);
            if (p + d * t - ball).norm() < r {
                hid += 1;
            }
        }
    }
    hid as f64 / inside as f64
}

fn penumbra(cx: &Cx) -> Result<Parts, String> {
    let big = 0.5 * cx.get("lamp") * 1e-2;
    let lamp = v(0.0, cx.get("height"), 0.0);
    let r = 0.5 * cx.get("ball") * 1e-2;
    let ball = v(-cx.get("offset"), r, 0.05);
    // Luminance of the globe from its flux: Φ = π L · 4π R².
    let nits = cx.get("flux") / (PI * 4.0 * PI * big * big);
    let kelvin = 2700.0;
    let warm = with_luminance(|nm| planck(nm, kelvin), nits);
    let globe = Primitive::new(
        Shape::Sphere(Sphere::new(lamp, big)),
        Material::lambertian(flat(0.8)).with_emission_spectrum(warm),
    );
    let mut p = vec![globe];
    // Cord and the cap of the lamp.
    let cord = super::kit::rod(lamp + v(0.0, big, 0.0), lamp + v(0.0, 1.5, 0.0), 0.003);
    p.push(cord.round(matte([0.9; 3]))?);
    let cap = Surf::lathe(
        &[
            (0.0, big * 0.8),
            (0.018, big * 0.8),
            (0.018, big * 0.8 + 0.035),
            (0.0, big * 0.8 + 0.035),
        ],
        48,
    );
    let mut cap = cap;
    cap.map(|q| q + lamp);
    p.push(cap.round(metal("Cu", 0.2)?)?);
    // Wooden ball on an oak table, a wall behind.
    p.push(Primitive::new(
        Shape::Sphere(Sphere::new(ball, r)),
        stuff::pine(0.3, 8)?,
    ));
    let top = Surf::block(v(-0.7, -0.03, -0.45), v(0.7, 0.0, 0.5), 0.003);
    p.push(top.with(stuff::oak(0.35, 4)?)?);
    let wall = Surf::cuboid(v(-1.5, -0.8, -0.6), v(1.5, 1.6, -0.5));
    p.push(wall.with(stuff::plaster([0.8, 0.79, 0.75], 9)?)?);
    Ok(p.into())
}

pub(super) const STARS: Phenomenon = Phenomenon {
    id: "glow_stars",
    label: "天井で光る蓄光の星",
    group: Group::Light,
    terms: &["PH-08-062"],
    about: "明かりを消した寝室の天井で、蓄光（アルミン酸ストロンチウム）の星が緑に光り、時間とともに\
            暗くなる。光は 520 nm の帯で、明るさは (t + t₀)^−n の双曲線型の減衰。10 分後の明るさと n は\
            玩具の星の見積もり（unverified）。time は消灯からの秒。星の位置・大きさ・向きは乱数",
    inputs: &[
        input("glow", "10 分後の輝度", "mcd/m²", 30.0, 1.0, 500.0),
        input("decay", "減衰の指数 n", "1", 1.1, 0.7, 1.5),
        input("stars", "星の数", "1", 28.0, 1.0, 80.0),
        input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(3600.0),
    view: View::new([0.2, 1.3, 1.0], [0.0, 2.4, -0.7], 62.0, Light::Dark),
    build: stars,
};

pub(super) const PENUMBRA: Phenomenon = Phenomenon {
    id: "penumbra",
    label: "大きな電球の影（本影と半影）",
    group: Group::Light,
    terms: &["PH-08-087"],
    about: "乳白の丸い電球が机の上の木の球を照らす。電球に大きさがあるので、影は真っ暗な本影と、\
            電球の一部だけが隠れる半影に分かれる。半影の幅はおよそ 電球の直径 × 球から机まで ÷ 電球から球まで。\
            電球の光は 2700 K の黒体の色で、明るさは全光束から決める（40 W 形で 400 lm 程度、unverified）",
    inputs: &[
        input("lamp", "電球の直径", "cm", 9.5, 1.0, 20.0),
        input("flux", "全光束", "lm", 400.0, 20.0, 3000.0),
        input("height", "電球の高さ", "m", 0.28, 0.15, 1.2),
        input("offset", "電球から球までの横の距離", "m", 0.25, 0.0, 0.4),
        input("ball", "球の直径", "cm", 6.0, 1.0, 15.0),
    ],
    duration: None,
    view: View::new([-0.05, 0.35, 0.45], [-0.33, 0.02, -0.02], 40.0, Light::Dark),
    build: penumbra,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_glow_fades_by_the_power_law() {
        let (l10, n) = (0.03, 1.1);
        assert!((afterglow(600.0, l10, n) - l10).abs() < 1e-12);
        // An hour later it is darker by about 6^n.
        let ratio = afterglow(600.0, l10, n) / afterglow(3600.0, l10, n);
        assert!((ratio / 6f64.powf(n) - 1.0).abs() < 0.05, "{ratio}");
        // The green band has the luminance asked for.
        let s = with_luminance(|nm| (-0.5 * ((nm - PEAK) / 34.0).powi(2)).exp(), 0.5);
        let y: f64 = (360..=830)
            .map(|nm| {
                let l = Length::new(f64::from(nm) * 1e-9);
                683.0 * s.eval(l) * cie1931_2deg().eval(l)[1] * 1e-9
            })
            .sum();
        assert!((y / 0.5 - 1.0).abs() < 0.01, "{y}");
    }

    /// The edges of the shadow on the line under the lamp and the ball lie where the lines that
    /// touch both the lamp and the ball meet the table: outside of both for the full shadow, between
    /// them for the outer edge of the half shadow.
    #[test]
    fn the_half_shadow_ends_on_the_lines_that_touch_lamp_and_ball() {
        let (big, r) = (0.0475, 0.03);
        let lamp = v(0.0, 0.45, 0.0);
        let ball = v(-0.18, r, 0.0);
        let edge = |level: f64| {
            let mut x = -0.18;
            while hidden(v(x, 0.0, 0.0), lamp, big, ball, r, 120) > level {
                x -= 1e-4;
            }
            x
        };
        // Lines with the normal at `phi`: n·L − d = s₁R, n·B − d = s₂r; where they meet y = 0.
        let meet = |s1: f64, s2: f64| {
            let delta = lamp - ball;
            let psi = delta.y.atan2(delta.x);
            let c = (s1 * big - s2 * r) / delta.norm();
            [psi + c.acos(), psi - c.acos()]
                .map(|phi| {
                    let (sn, cs) = phi.sin_cos();
                    let d = cs * ball.x + sn * ball.y - s2 * r;
                    d / cs
                })
                .into_iter()
                .filter(|x| *x < ball.x)
                .fold(f64::INFINITY, f64::min)
        };
        let umbra = [meet(1.0, 1.0), meet(-1.0, -1.0)]
            .into_iter()
            .filter(|x| x.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        let outer = [meet(1.0, -1.0), meet(-1.0, 1.0)]
            .into_iter()
            .filter(|x| x.is_finite())
            .fold(f64::INFINITY, f64::min);
        let (inner, last) = (edge(0.999), edge(0.001));
        assert!((inner - umbra).abs() < 1.5e-3, "{inner} {umbra}");
        assert!((last - outer).abs() < 1.5e-3, "{last} {outer}");
        // About a centimetre of half shadow.
        assert!((0.005..0.03).contains(&(umbra - outer)), "{umbra} {outer}");
    }
}
