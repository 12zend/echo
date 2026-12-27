//! Waves of electrons on phosphor screens.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Energy;
use echo_micro::radiation::beta::electron_rest_energy;
use echo_micro::radiation::{ELEMENTARY_CHARGE, PLANCK, SPEED_OF_LIGHT};

use super::{forward, glowing, lamp, thin_glass};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{band, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb};

/// Wavelength (m) of electrons that have passed `volts`: `λ = h c / √(E (E + 2 m c²))`.
///
/// Terms: PH-02-013
fn wavelength(volts: f64) -> f64 {
    let e = Energy::new(volts * ELEMENTARY_CHARGE).value();
    PLANCK * SPEED_OF_LIGHT.value() / (e * (e + 2.0 * electron_rest_energy())).sqrt()
}

/// Length of the side of the cell of graphite, m (hexagonal, 0.2461 nm).
const GRAPHITE: f64 = 2.461e-10;

/// Rings of graphite flakes that lie flat in every direction: spacing of the rows (m) and relative power.
/// The two atoms of a cell add up to |F|² = 4 or 1; the scattering of one carbon atom is that of Doyle &
/// Turner 1968 (four Gaussians, constants from memory: unverified).
///
/// Terms: PH-22-001
fn rings() -> Vec<(f64, f64)> {
    let atom = |s: f64| -> f64 {
        [
            (0.7307, 36.9951),
            (1.1951, 11.2966),
            (0.4563, 2.8139),
            (0.1247, 0.3456),
        ]
        .iter()
        .map(|(a, b): &(f64, f64)| a * (-b * s * s).exp())
        .sum()
    };
    let mut out: Vec<(f64, f64)> = Vec::new();
    for h in -4i32..=4 {
        for k in -4i32..=4 {
            let m = h * h + h * k + k * k;
            if m == 0 || m > 9 {
                continue;
            }
            let d = GRAPHITE * (0.75 / f64::from(m)).sqrt();
            // Atoms at (0, 0) and (1/3, 2/3).
            let phase = 2.0 * PI * f64::from(h + 2 * k) / 3.0;
            let f = (1.0 + phase.cos()).powi(2) + phase.sin().powi(2);
            let power = f * atom(1e-10 / (2.0 * d)).powi(2);
            match out.iter_mut().find(|r| (r.0 / d - 1.0).abs() < 1e-9) {
                Some(r) => r.1 += power,
                None => out.push((d, power)),
            }
        }
    }
    out
}

fn electron_diffraction(cx: &Cx) -> Result<Parts, String> {
    let volts = cx.get("voltage") * 1e3;
    let wave = wavelength(volts);
    // Bulb with the phosphor on the inside of its front; the foil is `far` behind the screen.
    let (bulb, far) = (0.0665, 0.135);
    let middle = v(0.0, 0.135, 0.0);
    let wide = 0.052;
    let turn = |rho: f64| {
        let depth = bulb - (bulb * bulb - rho * rho).max(0.0).sqrt();
        (rho / (far - depth)).atan()
    };
    let list = rings();
    let all: f64 = list.iter().map(|r| r.1).sum();
    let flake = cx.get("grain") * 1e-9;
    // Width of the direct beam and, from the size of the flakes, of the rings (Scherrer), as angles.
    let beam = 6e-4 / far;
    let light = |a: f64| {
        let bell = |x: f64, s: f64| (-0.5 * (x / s).powi(2)).exp() / ((2.0 * PI).sqrt() * s);
        // Shares of the current (unverified): straight on, scattered with a loss of about 25 eV (plasmons),
        // `1 / (θ² + θ0²)` with θ0 = E/2U up to √(E/U) (Egerton), and into the rings.
        let mut sum = 0.60 * (-0.5 * (a / beam).powi(2)).exp() / (2.0 * PI * beam * beam);
        let (t0, t1) = (12.5 / volts, (25.0 / volts).sqrt());
        let tail = (-(a / t1).powi(4)).exp() / (a * a + t0 * t0);
        sum += 0.25 * tail / (2.0 * PI * (t1 / t0).ln());
        for (d, power) in &list {
            let s = 2.0 * (0.5 * wave / d).asin();
            let w = beam.hypot(0.4 * wave / flake);
            sum += 0.15 * power / all * bell(a - s, w) / (2.0 * PI * s);
        }
        sum
    };
    let n = 700;
    let values: Vec<f32> = (0..n * n)
        .map(|i| {
            let p = |k: usize| (2.0 * (k as f64 + 0.5) / n as f64 - 1.0) * wide;
            let rho = p(i % n).hypot(p(i / n));
            light(turn(rho)) as f32
        })
        .collect();
    // Power of the beam per solid angle seen from the foil, a tenth of it light, evenly to all sides of the
    // screen. Green phosphor, ZnS:Cu (peak near 530 nm; yield and band unverified).
    let power = cx.get("beam") * 1e-6 * volts * 0.1 / (far * far) / PI;
    let glow = band(530.0, 32.0);
    let area = 32e-9 * (2.0 * PI).sqrt();
    let edge = (wide / bulb).asin();
    let mut cap = Surf::grid(96, 24, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let a = edge * (1.0 - w);
        let r = bulb - 6e-4;
        v(r * a.sin() * c, r * a.sin() * s, r * a.cos())
    });
    cap.map(|p| p + middle);
    let screen = glowing(
        cap,
        n,
        &values,
        |p: V| {
            let q = p - middle;
            [0.5 + 0.5 * q.x / wide, 0.5 - 0.5 * q.y / wide]
        },
        rgb::sampled(|l| power / area * glow.eval(l)),
        rgb::reflectance([0.55, 0.60, 0.50]),
    )?;
    // Glass: ball with a long neck to the back, where the gun is.
    let neck = 0.018;
    let low = -(neck / bulb).acos();
    let mut profile = vec![(neck, -0.19)];
    profile.extend((0..=64).map(|i| {
        let a = low + (0.5 * PI - low) * f64::from(i) / 64.0;
        ((bulb * a.cos()).max(0.0), bulb * a.sin())
    }));
    let place = |s: Surf| {
        let mut s = forward(s);
        s.map(|p| p + middle);
        s
    };
    let glass = place(Surf::lathe(&profile, 128));
    let gun = place(Surf::lathe(
        &[
            (0.0, -0.185),
            (0.013, -0.185),
            (0.013, -0.075),
            (0.011, -0.070),
            (0.0, -0.070),
        ],
        48,
    ));
    // Dark graphite paint on the inside of the bulb behind the screen, as in real tubes.
    let mut coat = Surf::grid(96, 24, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let a = edge + 0.02 + (0.66 * PI - edge) * (1.0 - w);
        let r = bulb - 8e-4;
        v(r * a.sin() * c, r * a.sin() * s, r * a.cos())
    });
    coat.map(|p| p + middle);
    let socket = place(Surf::lathe(
        &[
            (0.0, -0.225),
            (0.022, -0.225),
            (0.024, -0.223),
            (0.024, -0.165),
            (0.018, -0.16),
        ],
        64,
    ));
    // Stand: two forks of plastic on a foot.
    let mut stand = Surf::block(v(-0.06, 0.0, -0.21), v(0.06, 0.018, 0.045), 0.003);
    stand.add(Surf::block(
        v(-0.012, 0.018, -0.205),
        v(0.012, 0.115, -0.18),
        0.002,
    ));
    stand.add(Surf::lathe(
        &[
            (0.0, 0.018),
            (0.020, 0.018),
            (0.020, 0.06),
            (0.030, 0.0755),
            (0.0, 0.070),
        ],
        48,
    ));
    let plastic = |c, s| crate::stuff::glaze(c, 0.2, s);
    Ok(vec![
        screen,
        glass.round(thin_glass()?)?,
        gun.with(metal("Fe", 0.2)?)?,
        coat.with(plastic([0.025; 3], 61)?)?,
        socket.with(plastic([0.03; 3], 62)?)?,
        stand.with(plastic([0.32, 0.33, 0.34], 63)?)?,
        lamp(v(-0.9, 1.0, 0.9), middle, 0.2, cx.get("lamp"))?,
    ]
    .into())
}

/// Chance of an electron at the distance `x` from the middle of a screen `far` behind two slits of the
/// width `slit`, `apart` from middle to middle, relative to the middle. The waves through both slits add
/// before they are squared.
///
/// Terms: PH-02-014, PH-02-013
fn two_slits(x: f64, wave: f64, far: f64, apart: f64, slit: f64) -> f64 {
    let s = x / (far * wave);
    let b = PI * s * slit;
    let one = if b.abs() < 1e-9 { 1.0 } else { b.sin() / b };
    (one * (PI * s * apart).cos()).powi(2)
}

fn double_slit(cx: &Cx) -> Result<Parts, String> {
    let wave = wavelength(cx.get("voltage"));
    let (far, zoom) = (0.24, cx.get("zoom"));
    let (apart, slit) = (cx.get("apart") * 1e-9, cx.get("slit") * 1e-9);
    let r = 0.02;
    let middle = v(0.0, 0.13, 0.0);
    let rng = Rng::new(cx.count("seed") as u64, 0x2517);
    let n = 900usize;
    let mut values = vec![0f32; n * n];
    let count = (cx.get("rate") * cx.time).min(400_000.0) as u32;
    let dot = 9e-5 / (2.0 * r) * n as f64;
    // One electron after another: its place is drawn from the chance, not from the ones before it.
    for i in 0..count {
        let mut place = None;
        for k in 0..400 {
            let u = |j| rng.uniform_f64(i, k, j);
            let x = r * (2.0 * u(0) - 1.0);
            if u(1) < two_slits(x / zoom, wave, far, apart, slit) {
                let y = 0.35 * r * (-2.0 * (1.0 - u(2)).ln()).sqrt() * (2.0 * PI * u(3)).cos();
                place = Some((x, y, 0.5 + u(4)));
                break;
            }
        }
        let Some((x, y, bright)) = place else {
            continue;
        };
        if x.hypot(y) > r {
            continue;
        }
        let at = [0.5 + 0.5 * x / r, 0.5 - 0.5 * y / r].map(|a| a * n as f64 - 0.5);
        let reach = (3.0 * dot).ceil() as i64;
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                let (px, py) = (at[0].round() as i64 + dx, at[1].round() as i64 + dy);
                if px < 0 || py < 0 || px >= n as i64 || py >= n as i64 {
                    continue;
                }
                let d = (px as f64 - at[0]).hypot(py as f64 - at[1]) / dot;
                values[py as usize * n + px as usize] += (bright * (-0.5 * d * d).exp()) as f32;
            }
        }
    }
    // Each flash of the amplified electron sends about 1e8 photons (unverified) from a spot of the width
    // `dot`; the picture is the mean of the open shutter.
    let spot = 2.0 * PI * 9e-5f64.powi(2);
    let photon = 6.626_07e-34 * 2.997_9e8 / 530e-9;
    let mean = 1e8 * photon / spot / PI / cx.time.max(1.0);
    let glow = band(530.0, 32.0);
    let area = 32e-9 * (2.0 * PI).sqrt();
    let mut disc = Surf::grid(96, 1, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        v(r * (1.0 - w) * c, r * (1.0 - w) * s, 0.0)
    });
    disc.map(|p| p + middle);
    let screen = glowing(
        disc,
        n,
        &values,
        |p: V| {
            let q = p - middle;
            [0.5 + 0.5 * q.x / r, 0.5 - 0.5 * q.y / r]
        },
        rgb::sampled(|l| mean / area * glow.eval(l)),
        rgb::reflectance([0.40, 0.44, 0.36]),
    )?;
    let place = |s: Surf| {
        let mut s = forward(s);
        s.map(|p| p + middle);
        s
    };
    // Steel flange with a window, bolts, and the vacuum pipe behind.
    let flange = place(Surf::lathe(
        &[
            (r + 1e-4, -0.001),
            (r + 1e-3, 0.006),
            (r + 0.002, 0.0065),
            (r + 0.003, 0.014),
            (0.0345, 0.014),
            (0.035, 0.0135),
            (0.035, 0.001),
            (0.0345, 5e-4),
            (0.0345, -5e-4),
            (0.035, -0.001),
            (0.035, -0.012),
            (0.0345, -0.0125),
            (0.0255, -0.0125),
            (0.0255, -0.16),
            (0.0, -0.16),
        ],
        160,
    ));
    let mut bolts = Surf::default();
    for k in 0..6 {
        let a = PI * (f64::from(k) + 0.5) / 3.0;
        let mut head = Surf::lathe(
            &[
                (0.0, 0.0145),
                (0.0012, 0.0145),
                (0.0033, 0.014),
                (0.0033, 0.0175),
                (0.003, 0.0182),
                (0.0, 0.0182),
            ],
            6,
        );
        head.map(|p| p + v(0.0295 * a.cos(), 0.0, 0.0295 * a.sin()));
        bolts.add(place(head));
    }
    let window = place(Surf::lathe(&[(r + 0.002, 0.0068), (0.0, 0.0068)], 96));
    let mut stand = Surf::block(v(-0.03, 0.0, -0.13), v(0.03, 0.012, -0.03), 0.002);
    stand.add(Surf::block(
        v(-0.012, 0.012, -0.09),
        v(0.012, 0.106, -0.065),
        0.002,
    ));
    Ok(vec![
        screen,
        flange.with(metal("Fe", 0.12)?)?,
        bolts.with(metal("Fe", 0.08)?)?,
        window.with(thin_glass()?)?,
        stand.with(metal("Al", 0.2)?)?,
        lamp(v(-0.6, 0.7, 0.6), middle, 0.12, cx.get("lamp") * 1e-6)?,
    ]
    .into())
}

pub(in super::super) const ELECTRON_DIFFRACTION: Phenomenon = Phenomenon {
    id: "electron_diffraction",
    label: "電子の回折の輪",
    group: Group::Electric,
    terms: &["PH-02-012", "PH-02-013", "PH-22-001"],
    about: "黒鉛の薄い膜を通った電子が波として重なり、球の前の蛍光面に輪を作る。輪の大きさは電子の波長と炭素の並びの間隔、明るさの比は二つの原子の波の重なりで決まる。まっすぐ通る電子と広く散る電子の割合、蛍光体の色は照合していない値",
    inputs: &[
        input("voltage", "加速電圧", "kV", 4.5, 2.0, 8.0),
        input("beam", "電子線の電流", "µA", 5.0, 0.1, 100.0),
        input("grain", "黒鉛の粒の大きさ", "nm", 15.0, 3.0, 200.0),
        input("lamp", "部屋の灯りの明るさ", "W/(m² sr)", 1.2, 0.0, 1000.0),
    ],
    duration: None,
    view: View::new([0.075, 0.175, 0.36], [0.0, 0.125, 0.02], 27.0, Light::Dark),
    build: electron_diffraction,
};

pub(in super::super) const DOUBLE_SLIT: Phenomenon = Phenomenon {
    id: "double_slit",
    label: "一粒ずつの電子が作る縞",
    group: Group::Electric,
    terms: &["PH-02-013", "PH-02-014", "PH-20-005"],
    about: "二つの細いすき間を通った電子が、真空の管の窓の蛍光面に一粒ずつ点を打つ。点の場所は両方のすき間を通った波の重なりから引いた乱数で、数がたまると縞になる。シャッターを開けたままのカメラに写る眺め。すき間の寸法は Bach ほか 2013（New J. Phys. 15, 033018）の実験の値（未照合）。電子レンズの倍率、点の大きさと明るさ、縦の広がりは決めた値",
    inputs: &[
        input("voltage", "加速電圧", "V", 600.0, 100.0, 5000.0),
        input("apart", "すき間の間隔", "nm", 272.0, 100.0, 1000.0),
        input("slit", "すき間の幅", "nm", 62.0, 20.0, 200.0),
        input("zoom", "電子レンズの倍率", "1", 70.0, 10.0, 300.0),
        input("rate", "電子の数", "1/s", 40.0, 0.1, 1000.0),
        input("lamp", "部屋の灯りの明るさ", "µW/(m² sr)", 60.0, 0.0, 1e9),
        input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(600.0),
    view: View::new([0.035, 0.15, 0.17], [0.0, 0.129, 0.0], 28.0, Light::Dark),
    build: double_slit,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Teaching tubes: `λ = 1.2264 nm / √U` without relativity; the two inner spacings of graphite are 0.213
    /// and 0.123 nm.
    #[test]
    fn graphite_gives_the_two_known_rings() {
        let l = wavelength(4500.0);
        assert!(
            (l / (1.2264e-9 / 4500f64.sqrt()) - 1.0).abs() < 0.003,
            "{l}"
        );
        let mut r = rings();
        r.sort_by(|a, b| b.0.total_cmp(&a.0));
        assert!((r[0].0 - 0.213e-9).abs() < 1e-12 && (r[1].0 - 0.123e-9).abs() < 1e-12);
        // The third and fourth are much weaker.
        assert!(r[1].1 > 2.0 * r[2].1, "{r:?}");
    }

    /// Fringes are `λ L / d` apart: 50 pm × 240 mm / 272 nm = 44 µm, and dark half-way between.
    #[test]
    fn fringes_have_the_known_distance() {
        let (l, far, d, a) = (wavelength(600.0), 0.24, 272e-9, 62e-9);
        let at = |x: f64| two_slits(x, l, far, d, a);
        let peak = (300..600)
            .map(|i| f64::from(i) * 1e-7)
            .max_by(|x, y| at(*x).total_cmp(&at(*y)))
            .unwrap();
        // The envelope pulls the maximum a little inwards.
        assert!((peak - 44.2e-6).abs() < 1.5e-6, "{peak}");
        assert!(at(22.09e-6) < 1e-3);
    }
}
