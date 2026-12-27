//! Plasma globe.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::spectral::Spectrum;
use echo_em::discharges::spectra::{Line, NEON_GLOW, line_spectrum};
use echo_light::integrator::extended::VolumeEmission;

use super::{Grid, thin_glass};
use crate::fields::cloud;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, perpendicular, v};
use crate::surfaces::metal;
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb};

/// Lines of xenon, wavelengths in nm (NIST) with relative power (unverified): blue ones, and the infrared
/// ones that hardly count for the eye.
const XENON: &[Line] = &[
    (450.10, 0.35),
    (462.43, 0.70),
    (466.0, 0.0),
    (467.12, 1.00),
    (473.42, 0.40),
    (480.70, 0.30),
    (491.65, 0.20),
    (529.22, 0.15),
    (823.16, 1.00),
];

/// Rise (m) of the middle of a thread of gas that is `warm` kelvin hotter than the rest: the lift balances
/// the drag, `C ρ u² r = Δρ g π r²`, until the current heats new gas below after the time `renew` (s).
fn bow(radius: f64, warm: f64, renew: f64, gravity: f64) -> f64 {
    // Relative density deficit ΔT/T; drag coefficient of a cylinder near 5 at Reynolds numbers of a few
    // (unverified).
    let speed = (PI * radius * gravity * warm / (300.0 + warm) / 5.0).sqrt();
    speed * renew
}

/// Share of xenon in the light of a mixture with the share `x` of xenon in neon, for electrons at `volts` eV.
/// Electrons of a Maxwell distribution reach a level at the energy `E` at a rate that goes as `exp(−E/kT)`:
/// about 10.9 eV for the blue lines of xenon (7p) and 18.7 eV for the red ones of neon (3p). Equal
/// cross-sections are assumed.
///
/// Terms: PH-21-014
fn xenon_share(x: f64, volts: f64) -> f64 {
    let (a, b) = (x * (-10.9 / volts).exp(), (1.0 - x) * (-18.7 / volts).exp());
    a / (a + b)
}

fn plasma_globe(cx: &Cx) -> Result<Parts, String> {
    let r = 0.5e-2 * cx.get("size");
    let ball = 0.2 * r;
    let foot = 0.075;
    let middle = v(0.0, foot + 0.96 * r, 0.0);
    let seed = cx.count("seed") as u64;
    let count = cx.count("threads");
    let inner = r - 0.0015;
    let core = 1.1e-3;
    let gravity = cx.si("env.planet.surface_gravity")?;
    let lift = bow(core, cx.get("warm"), 0.12, gravity);
    let cell = r / 95.0;
    let new = || Grid::new(middle - v(r, r, r), middle + v(r, r, r), cell);
    let (mut pink, mut blue) = (new(), new());
    let t = cx.time;
    for k in 0..count {
        // Threads push each other apart: even places on the ball (a golden spiral), which wander.
        let y = 1.0 - 2.0 * (k as f64 + 0.5) / count as f64;
        let a = PI * (3.0 - 5f64.sqrt()) * k as f64;
        let q = (1.0 - y * y).sqrt();
        let own = 31.0 * k as f64;
        let wander = |s: u64, x: f64| noise(seed + s, v(own + x, 0.35 * t, 0.0), 2);
        let turn = v(wander(1, 0.0), wander(2, 0.0), wander(3, 0.0)) * 0.8;
        let d = (v(q * a.cos(), 0.96 * y + 0.05, q * a.sin()) + turn).normalized();
        let side = perpendicular(d);
        let other = d.cross(side);
        let level = (1.0 - d.y * d.y).sqrt();
        let watts = cx.get("power") / count as f64 * cx.get("yield") * 1e-2;
        // Near the glass the current runs out into several feet.
        let steps = 260;
        let along = |x: f64| -> V {
            let far = ball + (inner - ball) * x;
            // Held at both ends, bowed upwards by the hot gas, with random bends.
            let hold = (PI * x).sin();
            let bend = |s: u64, f: f64| noise(seed + s, v(own + f * x, 1.3 * t, 7.0), 3);
            middle
                + d * far
                + v(0.0, lift * level * hold, 0.0)
                + (side * bend(4, 2.2) + other * bend(5, 2.2)) * (0.13 * r * hold)
        };
        let ds = 1.0 / f64::from(steps);
        let split = 0.80;
        for i in 0..steps {
            let x = (f64::from(i) + 0.5) * ds;
            if x > split {
                break;
            }
            // The thread narrows away from the ball and carries the same current everywhere.
            let wide = core * (1.0 + 0.9 * (1.0 - x).powi(6));
            blue.blob(along(x), watts * ds, wide.max(0.95 * cell));
        }
        let feet = 3 + (k % 3);
        for j in 0..feet {
            let b =
                2.0 * PI * (j as f64 + noise(seed + 9, v(own, j as f64, 0.4 * t), 1)) / feet as f64;
            let spread = 0.10 * r * (1.0 + 0.5 * noise(seed + 10, v(own, j as f64, 0.5 * t), 1));
            let aim = (side * b.cos() + other * b.sin()) * spread;
            let from = along(split);
            let n = 60;
            for i in 0..n {
                let s = (f64::from(i) + 0.5) / f64::from(n);
                let x = split + (1.0 - split) * s;
                let mut p = along(x) + aim * s.powf(1.4);
                let out = (p - middle).norm();
                if out > inner {
                    p = middle + (p - middle) * (inner / out);
                }
                if i == 0 {
                    p = from;
                }
                let part = watts * (1.0 - split) / f64::from(n) / feet as f64;
                pink.blob(p, part * 1.6, (1.2 * core).max(0.95 * cell));
            }
            // Glow where it meets the glass.
            let p = middle + (along(1.0) + aim - middle).normalized() * inner;
            pink.blob(p, watts * 0.05 / feet as f64, 2.6e-3);
        }
    }
    let spectrum = |xenon: f64| -> Spectrum {
        let sum = |lines: &[Line], from: i32, to: i32| {
            (from..to)
                .map(|nm| line_spectrum(lines, 2.0, f64::from(nm)))
                .sum::<f64>()
                * 1e-9
        };
        let (a, b) = (sum(XENON, 380, 780), sum(NEON_GLOW, 380, 780));
        rgb::sampled(|l| {
            let nm = l.value() * 1e9;
            (xenon * line_spectrum(XENON, 2.0, nm) / a
                + (1.0 - xenon) * line_spectrum(NEON_GLOW, 2.0, nm) / b)
                / (4.0 * PI)
        })
    };
    let glow = |g: Grid, light: Spectrum| {
        let field = Arc::new(g.lattice()?);
        Ok::<_, String>(
            cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
                .with_emission(VolumeEmission::Field(field, light)),
        )
    };
    let x = cx.get("xenon") * 1e-2;
    let share = |key: &str| xenon_share(x, cx.get(key));
    let around = |p: &[(f64, f64)], n: usize| Surf::lathe(p, n);
    let low = -1.30f64;
    let shell: Vec<(f64, f64)> = (0..=96)
        .map(|i| {
            let a = low + (0.5 * PI - low) * f64::from(i) / 96.0;
            ((r * a.cos()).max(0.0), middle.y + r * a.sin())
        })
        .collect();
    let sphere: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let a = PI * (f64::from(i) / 40.0 - 0.5);
            ((ball * a.cos()).max(0.0), middle.y + ball * a.sin())
        })
        .collect();
    let post = around(
        &[
            (0.0, foot),
            (0.012, foot),
            (0.006, foot + 0.03),
            (0.0055, middle.y - 0.97 * ball),
        ],
        48,
    );
    let base = around(
        &[
            (0.0, 0.0),
            (0.074, 0.0),
            (0.076, 0.002),
            (0.076, 0.018),
            (0.070, 0.030),
            (0.055, foot - 0.006),
            (0.052, foot + 0.004),
            (0.049, foot + 0.005),
            (0.046, foot),
            (0.0, foot),
        ],
        128,
    );
    Ok(Parts {
        primitives: vec![
            around(&shell, 160).round(thin_glass()?)?,
            around(&sphere, 96).round(metal("Cr", 0.25)?)?,
            post.round(crate::stuff::glaze([0.6; 3], 0.1, 51)?)?,
            base.with(crate::stuff::glaze([0.02; 3], 0.15, 52)?)?,
            super::lamp(v(-1.0, 1.2, 1.1), middle, 0.2, cx.get("lamp"))?,
        ],
        volumes: vec![
            glow(blue, spectrum(share("electrons")))?,
            glow(pink, spectrum(share("ends")))?,
        ],
        ..Parts::default()
    })
}

pub(in super::super) const PLASMA_GLOBE: Phenomenon = Phenomenon {
    id: "plasma_globe",
    label: "プラズマボール",
    group: Group::Electric,
    terms: &["PH-21-014", "PH-08-094"],
    about: "電子だけが熱く、気体はほとんど温まらない低温のプラズマ。電子の温度でネオンとキセノンの線の光る割合が変わり、筋は青紫、電場の強いガラス際は桃色になる。温まった気体の浮力で筋は少し持ち上がる。筋の曲がりと枝分かれの形、動きは乱数で、太さ・電子の温度・線の強さの比は照合していない値",
    inputs: &[
        input("size", "球の直径", "cm", 20.0, 8.0, 40.0),
        input("threads", "放電の筋の数", "1", 16.0, 1.0, 40.0),
        input("power", "電力", "W", 5.0, 0.5, 30.0),
        input("yield", "可視光になる割合", "%", 2.0, 0.1, 20.0),
        input("xenon", "ネオンに混ぜたキセノン", "%", 1.0, 0.0, 100.0),
        input("electrons", "筋の中の電子の温度", "eV", 1.5, 0.5, 6.0),
        input("ends", "ガラス際の電子の温度", "eV", 2.5, 0.5, 6.0),
        input("warm", "筋の気体の温まり", "K", 150.0, 0.0, 1000.0),
        input("lamp", "部屋の灯りの明るさ", "W/(m² sr)", 1.0, 0.0, 1000.0),
        input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(8.0),
    view: View::new([0.0, 0.24, 0.62], [0.0, 0.142, 0.0], 29.0, Light::Dark),
    build: plasma_globe,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// At kT = 1 eV the two levels, 7.8 eV apart, differ by the factor 2441 (e^7.8); hotter electrons move
    /// the colour towards neon.
    #[test]
    fn hotter_electrons_make_it_redder() {
        let s = xenon_share(0.01, 1.0);
        assert!((s / (1.0 - s) - 2440.6 / 99.0).abs() < 0.01, "{s}");
        assert!(xenon_share(0.01, 2.5) < 0.5 * xenon_share(0.01, 1.5));
    }

    /// A blob keeps its light on the lattice.
    #[test]
    fn blobs_keep_their_amount() {
        let mut g = Grid::new(v(0.0, 0.0, 0.0), v(0.02, 0.02, 0.02), 1e-3);
        g.blob(v(0.0103, 0.0098, 0.0101), 2.5, 1.2e-3);
        let sum = g.values.iter().sum::<f64>() * 1e-9;
        assert!((sum / 2.5 - 1.0).abs() < 0.02, "{sum}");
    }
}
