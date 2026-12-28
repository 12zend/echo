//! Light seen in vessels where nuclei split or join: only what a camera sees, given as inputs.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::units::Length;
use echo_light::integrator::extended::VolumeEmission;
use echo_optmat::nonlinear::cherenkov;
use echo_optmat::ocean::water_body::WaterBody;
use echo_optmat::transparent::WaterOptics;

use super::kit::{Ink, lines, panel, pictured, rod, text};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, noise, v};
use crate::surfaces::{clear, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb};

/// Light of the pool relative to that at steady power, `t` seconds after the reactor was switched off at 0. What is left
/// is the glow of the radioactive matter: the share `rest` after one second, falling as `t^−0.2` (the usual rule of
/// thumb for the decay, unverified). How the reactor stops is not calculated: it fades within a second.
///
/// Terms: PH-02-027
fn afterglow(rest: f64, t: f64) -> f64 {
    if t <= 0.0 {
        1.0
    } else {
        let old = rest * (1.0 + t).powf(-0.2);
        old + (1.0 - rest) * (-t / 0.25).exp()
    }
}

fn reactor_pool(cx: &Cx) -> Result<Parts, String> {
    let n = cx.si("optmat.nonlinear.cherenkov_refractive_index")?;
    let alpha = cx.si("const.alpha")?;
    let hc = cx.si("const.h")? * cx.si("const.c")?;
    let bright = afterglow(1e-2 * cx.get("rest"), cx.time - 2.0);
    // Fast electrons per m³ and second between the rods, each with a path of 3 mm above the threshold: an input.
    let rate = 10f64.powf(cx.get("electrons")) * bright;
    let light = rgb::sampled(|l| {
        let one = cherenkov::frank_tamm_density(0.95, n, alpha, l).unwrap_or(0.0);
        rate * 3.0e-3 * one * hc / l.value() / (4.0 * PI)
    });
    // Absorption (Pope and Fry 1997) and scattering of pure water; the table covers 400 to 700 nm and is held at its ends.
    let at: Vec<Length> = (0..=60)
        .map(|i| Length::new((400.0 + 5.0 * f64::from(i)) * 1e-9))
        .collect();
    let table = WaterOptics::load()
        .and_then(|w| w.absorption_spectrum(&at))
        .map_err(text)?;
    let within = |l: Length| Length::new(l.value().clamp(400e-9, 700e-9));
    let swallowed = rgb::sampled(|l| table.eval(within(l)));
    let scattered =
        rgb::sampled(|l| WaterBody::pure_water(within(l), 20.0).map_or(f64::NAN, |w| w.b()));
    let (r, deep) = (1.15, 5.0);
    let (low, high) = (-4.6, -3.9);
    let half = 0.24;
    let field = tabulate(
        v(-0.6, low - 0.35, -0.6),
        v(0.6, high + 0.35, 0.6),
        61,
        |p| {
            // Outside the bundle the light falls off with a length of 7 cm (gamma rays that reach the water).
            let out = |x: f64, h: f64| (x.abs() - h).max(0.0);
            let d = v(
                out(p.x, half),
                out(p.y - 0.5 * (low + high), 0.5 * (high - low)),
                out(p.z, half),
            )
            .norm();
            (-d / 0.07).exp()
        },
    )?;
    let field = Arc::new(field);
    let glow = cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
        .with_emission(VolumeEmission::Field(field, light));
    let body = tabulate(v(-r, -deep, -r), v(r, 0.0, r), 9, |_| 1.0)?;
    let water = cloud(body, swallowed, scattered, phases::hg(0.0)?)?;
    // Lined wall, floor, kerb and the surface of the water with small waves.
    let round = |r: f64, y0: f64, y1: f64, inwards: bool| {
        Surf::grid(180, 24, true, move |u, w| {
            let (s, c) = (2.0 * PI * u).sin_cos();
            let y = if inwards {
                y1 + (y0 - y1) * w
            } else {
                y0 + (y1 - y0) * w
            };
            v(r * c, y, -r * s)
        })
    };
    let ring = |a: f64, b: f64, y: f64| {
        Surf::grid(180, 1, true, move |u, w| {
            let (s, c) = (2.0 * PI * u).sin_cos();
            let q = b + (a - b) * w;
            v(q * c, y, -q * s)
        })
    };
    let mut lining = round(r, -deep, 0.10, true);
    lining.add(ring(0.0, r, -deep));
    let mut kerb = ring(r, r + 0.22, 0.10);
    kerb.add(round(r + 0.22, -0.02, 0.10, false));
    let floor = ring(r + 0.22, 9.0, -0.02);
    let ripple = Surf::grid(256, 90, true, |u, w| {
        let q = r * (1.0 - w);
        let (s, c) = (2.0 * PI * u).sin_cos();
        let (x, z) = (q * c, -q * s);
        v(x, 6e-4 * noise(3, v(x * 5.0, 0.3 * cx.time, z * 5.0), 3), z)
    });
    // Bundle of rods with end fittings between two plates, and what hangs in the pool.
    let mut rods = Surf::default();
    let mut caps = Surf::default();
    for i in 0..9i32 {
        for k in 0..9i32 {
            let (x, z) = (0.052 * f64::from(i - 4), 0.052 * f64::from(k - 4));
            rods.add(Surf::tube(
                &[v(x, low, z), v(x, high - 0.05, z)],
                24,
                |_| 0.0185,
            ));
            caps.add(Surf::tube(
                &[
                    v(x, high - 0.05, z),
                    v(x, high - 0.01, z),
                    v(x, high + 0.02, z),
                    v(x, high + 0.045, z),
                ],
                16,
                |j| [0.0185, 0.012, 0.008, 0.005][j],
            ));
        }
    }
    let mut steel = Surf::default();
    let e = 0.29;
    for y in [low - 0.03, high - 0.10] {
        for (a, b, c, d) in [
            (-e, e, -e, -e + 0.03),
            (-e, e, e - 0.03, e),
            (-e, -e + 0.03, -e, e),
            (e - 0.03, e, -e, e),
        ] {
            steel.add(Surf::block(v(a, y, c), v(b, y + 0.03, d), 0.002));
        }
    }
    for (x, z) in [(-e, -e), (e, -e), (-e, e), (e, e)] {
        steel.add(rod(v(x, -deep, z), v(x, high - 0.08, z), 0.016));
    }
    let mut guides = Surf::default();
    for (x, z, q) in [
        (0.13, 0.026, 0.017),
        (-0.13, 0.078, 0.017),
        (0.026, -0.13, 0.017),
        (-0.42, -0.30, 0.04),
    ] {
        guides.add(rod(v(x, high, z), v(x, 0.55, z), q));
    }
    // Bridge across the pool that carries them.
    let mut bridge = Surf::block(v(-1.6, 0.55, -0.42), v(1.6, 0.60, -0.36), 0.004);
    bridge.add(Surf::block(v(-1.6, 0.55, 0.12), v(1.6, 0.60, 0.18), 0.004));
    for x in [-1.5, 1.44] {
        for z in [-0.42, 0.12] {
            bridge.add(Surf::block(
                v(x, -0.02, z),
                v(x + 0.06, 0.55, z + 0.06),
                0.004,
            ));
        }
    }
    let nits = cx.get("room");
    Ok(Parts {
        primitives: vec![
            lining.round(metal("Al", 0.45)?)?,
            kerb.with(metal("Al", 0.3)?)?,
            floor.with(crate::stuff::concrete(751)?)?,
            ripple.round(clear("water")?)?,
            rods.round(metal("Cr", 0.25)?)?,
            caps.round(metal("Al", 0.3)?)?,
            steel.with(metal("Al", 0.3)?)?,
            guides.round(metal("Al", 0.25)?)?,
            bridge.with(matte([0.50, 0.36, 0.05]))?,
            panel(v(2.5, 5.0, 3.5), v(0.0, 0.0, 0.0), 1.0, 12.0 * nits)?,
        ],
        volumes: vec![water, glow],
        ..Parts::default()
    })
}

/// Half width of the vessel at the height `y` (m) for the half axes `a`, `b`.
const MAJOR: f64 = 1.65;
const MINOR: f64 = 0.62;
const TALL: f64 = 1.02;

/// Place in the cross-section: angle `t` on the surface of the relative size `s`, a D with its straight side inwards.
fn section(s: f64, t: f64) -> (f64, f64) {
    // Usual shape with the elongation TALL / MINOR and the triangularity 0.35.
    let r = MAJOR + s * MINOR * (t + 0.35 * s * t.sin()).cos();
    (r, s * TALL * t.sin())
}

/// Relative size of the surface through a point of the cross-section.
fn size_at(r: f64, y: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 1.6);
    for _ in 0..24 {
        let s = 0.5 * (lo + hi);
        let up = (y / (s * TALL)).clamp(-1.0, 1.0);
        // Both points of that surface at this height.
        let t = up.asin();
        let inside = (y.abs() <= s * TALL) && {
            let out = section(s, t).0;
            let within = section(s, PI - t).0;
            (within..=out).contains(&r)
        };
        if inside {
            hi = s;
        } else {
            lo = s;
        }
    }
    0.5 * (lo + hi)
}

/// Course of the shot: it lights up in a tenth of a second, burns evenly and goes out in the last tenth.
fn shot(t: f64, long: f64) -> f64 {
    ((t / 0.1).min((long - t) / 0.1)).clamp(0.0, 1.0)
}

fn fusion_vessel(cx: &Cx) -> Result<Parts, String> {
    let long = cx.get("long");
    let watts = 1e3 * cx.get("light") * shot(cx.time, long);
    let seed = 5;
    // Light comes from the edge alone, where cold gas meets the hot: further in, no electrons are left on the nuclei.
    let edge = 0.86;
    let hi = v(MAJOR + MINOR, TALL, MAJOR + MINOR);
    let field = tabulate(hi * -1.0, hi, 181, |p| {
        let r = p.x.hypot(p.z);
        let s = size_at(r, p.y);
        // Threads that follow the field lines round the ring, three times round for one time about.
        let turn = p.z.atan2(p.x);
        let about = p.y.atan2(r - MAJOR);
        let q = about - turn / 3.0;
        let threads = 1.0 + 0.5 * noise(seed, v(7.0 * q.cos(), 7.0 * q.sin(), 30.0 * cx.time), 3);
        // More gas comes back from the plates at the bottom.
        let floor = 1.0 + 7.0 * (-((p.y + 0.90 * TALL) / 0.14).powi(2)).exp();
        let inner =
            1.0 + 0.8 * f64::from(u8::from(r < MAJOR)) * (1.0 - (p.y / TALL).powi(2)).max(0.0);
        (-0.5 * ((s - edge) / 0.045).powi(2)).exp() * threads.max(0.1) * floor * inner
    })?;
    let step = (2.0 * hi.x / 180.0).powi(3);
    let whole = field.nodes().map(|(_, x)| x).sum::<f64>() * step;
    // Lines of hydrogen and deuterium: 656, 486, 434 and 410 nm. Then carbon from the tiles (465 and 514 nm) and helium (588 nm). Ratios are representative (unverified).
    let light = lines(
        watts / whole / (4.0 * PI),
        &[
            (656.3, 1.0),
            (486.1, 0.20),
            (434.0, 0.07),
            (410.2, 0.03),
            (464.7, 0.12),
            (514.0, 0.08),
            (587.6, 0.06),
        ],
    );
    let field = Arc::new(field);
    let glow = cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
        .with_emission(VolumeEmission::Field(field, light));
    // Wall of tiles of graphite, 12 cm wide, seen from inside.
    let (na, nb) = (360usize, 160usize);
    let wall = Surf::grid(na, nb, true, |u, w| {
        let (r, y) = section(1.07, 2.0 * PI * w);
        let (s, c) = (2.0 * PI * u).sin_cos();
        v(r * c, y, r * s)
    });
    let mut wall = wall;
    // Turn it towards the inside of the ring.
    let t = wall.t[0].map(|i| wall.v[i as usize]);
    let m = (t[0] + t[1] + t[2]) * (1.0 / 3.0);
    let core = v(m.x, 0.0, m.z).normalized() * MAJOR;
    if (t[1] - t[0]).cross(t[2] - t[0]).dot(core - m) < 0.0 {
        wall.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    let picture = pictured(
        wall,
        |i, _| [(i % na) as f64 / na as f64, (i / na) as f64 / nb as f64],
        (8192, 2048),
        Ink::Print,
        |u, w| {
            let (a, b) = (u * 96.0, w * 44.0);
            let cell = v(a.floor() * 1.7, b.floor() * 2.3, 0.0);
            let (x, y) = (a.fract(), b.fract());
            let gap = x.min(1.0 - x).min(y.min(1.0 - y));
            // Dark gap, and a bolt hole in the middle.
            let hole = (x - 0.5).hypot((y - 0.5) * 1.0) < 0.07;
            let grey = 0.13
                * (1.0 + 0.35 * noise(21, cell, 1) + 0.25 * noise(22, v(a * 1.3, b * 1.3, 0.0), 4));
            let k = if gap < 0.022 || hole { 0.015 } else { grey };
            [k, 0.97 * k, 0.94 * k]
        },
    )?;
    // Ports on the outer wall and a row of antenna bars.
    let mut dark = Surf::default();
    let mut frames = Surf::default();
    for k in 0..8 {
        let a = 2.0 * PI * (f64::from(k) + 0.4) / 8.0;
        let out = v(a.cos(), 0.0, a.sin());
        let r = section(1.07, 0.0).0;
        let foot = out * (r + 0.02);
        dark.add(super::kit::turned(
            foot,
            out * -1.0,
            &[(0.15, 0.05), (0.0, 0.05)],
            72,
        ));
        frames.add(super::kit::turned(
            foot,
            out * -1.0,
            &[(0.19, 0.0), (0.19, 0.062), (0.15, 0.066), (0.15, 0.0)],
            72,
        ));
    }
    Ok(Parts {
        primitives: vec![
            picture,
            dark.with(matte([0.004; 3]))?,
            frames.with(metal("Fe", 0.3)?)?,
        ],
        volumes: vec![glow],
        ..Parts::default()
    })
}

pub(crate) const REACTOR_POOL: Phenomenon = Phenomenon {
    id: "reactor_pool",
    label: "止めたあとも残る炉の青い光",
    group: Group::Light,
    terms: &["PH-02-027", "PH-08-066"],
    about: "研究用の炉を水のプールの上から見る。核分裂とその生成物から出る速い電子が、水の中の光より速く走って青い光を出す（チェレンコフ光）。2 秒で止めると光は急に弱まるが、生成物の崩壊が続くので、弱い光がゆっくり消えずに残る。見た目だけの場面で、電子の数と残る割合（1 秒後に 6 %、時間の −0.2 乗で減る。どちらも代表値で照合していない）は入力で与え、炉の働きや燃料は計算しない。光の色はフランク・タムの式、水の吸収は測定値。棒や台の形は一般的な見た目をまねたもの",
    inputs: &[
        input(
            "electrons",
            "速い電子の数（10 のべき）",
            "1/(m³ s)",
            17.5,
            12.0,
            21.0,
        ),
        input("rest", "止めて 1 秒後に残る割合", "%", 6.0, 0.0, 100.0),
        input("room", "部屋の明るさ", "cd/m²", 0.4, 0.0, 200.0),
    ],
    duration: Some(12.0),
    view: View::new([0.20, 2.40, 1.10], [0.0, -1.0, 0.08], 46.0, Light::Void),
    build: reactor_pool,
};

pub(crate) const FUSION_VESSEL: Phenomenon = Phenomenon {
    id: "fusion_vessel",
    label: "核融合の実験装置の中の光",
    group: Group::Electric,
    terms: &["PH-02-028"],
    about: "磁場で浮かせた 1 億度の水素の気体を入れる、輪の形の容器の中。中心の熱い所は原子核と電子がばらばらで、目に見える光をほとんど出さず透明に見える。桃色に光るのは、冷たい水素が触れる縁と、下の受け板のまわりだけ。核融合そのもの（中性子とヘリウム）は目に見えない。見た目だけの場面で、光の量・縁の厚さ・筋の模様・点灯の時間は入力か決めた値（照合していない）で与え、反応や閉じ込めは計算しない。色は水素の線と、壁の炭素・ヘリウムの弱い線（強さの比は代表値）、筋は磁力線の向きに沿う乱数",
    inputs: &[
        input("light", "見える光の量", "kW", 5.0, 0.0, 1000.0),
        input("long", "光っている時間", "s", 5.0, 0.3, 100.0),
    ],
    duration: Some(5.0),
    view: View::new([2.10, 0.12, 0.85], [-0.30, -0.10, -1.90], 70.0, Light::Void),
    build: fusion_vessel,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// A tenth of the time later the slow light has fallen by 10^0.2 = 1.585.
    #[test]
    fn the_glow_stays() {
        let (a, b) = (afterglow(0.06, 99.0), afterglow(0.06, 999.0));
        assert!((a / b - 1.584_9).abs() < 1e-3);
        assert!((afterglow(0.06, 1e-9) - 1.0).abs() < 1e-6);
        assert!(afterglow(0.06, 3.0) < 0.06);
    }

    /// The size of the surface through a point of a surface is that surface.
    #[test]
    fn surfaces_lie_in_each_other() {
        for s in [0.3, 0.7, 0.95] {
            for i in 0..12 {
                let (r, y) = section(s, 0.1 + 2.0 * PI * f64::from(i) / 12.0);
                assert!(
                    (size_at(r, y) - s).abs() < 1e-3,
                    "{s} {i} {}",
                    size_at(r, y)
                );
            }
        }
        assert_eq!(shot(0.0, 5.0), 0.0);
        assert!(shot(2.0, 5.0) == 1.0);
    }
}
