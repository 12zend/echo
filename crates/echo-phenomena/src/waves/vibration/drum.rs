//! Sand on the skin of a drum that hums in one of its modes.
//!
//! Terms: PH-17-036, PH-17-011

use std::f64::consts::PI;

use echo_acoustics::propagation::gallery::bessel_j;
use echo_core::rng::Rng;
use echo_light::geometry::HerdCopy;
use rayon::prelude::*;

use super::{table, text};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, noise, v};
use crate::surfaces::metal;
use crate::{Cx, Group, Parts, Phenomenon, input, stuff};

/// The `n`-th zero of `J_m` above 0. The table of `echo-acoustics` ends before the modes with several
/// diameters.
fn zero(m: u32, n: u32) -> Result<f64, String> {
    let j = |x: f64| bessel_j(m as usize, x).map_err(text);
    let step = 0.1;
    let (mut x, mut found) = (step, 0);
    while x < 40.0 {
        if j(x)? * j(x + step)? <= 0.0 {
            found += 1;
            if found == n {
                let (mut lo, mut hi) = (x, x + step);
                let sign = j(lo)?;
                for _ in 0..50 {
                    let mid = 0.5 * (lo + hi);
                    if j(mid)? * sign > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return Ok(0.5 * (lo + hi));
            }
        }
        x += step;
    }
    Err("この振動の番号は計算の範囲の外".into())
}

/// Mode of a round skin held at its rim: `J_m(j_mn r/a) cos(mφ)`, over its largest value.
///
/// Terms: PH-17-036
struct Mode {
    m: u32,
    /// `J_m` on a table over the share of the radius.
    radial: Vec<f64>,
}

impl Mode {
    fn new(m: u32, n: u32) -> Result<Self, String> {
        let zero = zero(m, n)?;
        let mut radial = (0..=1000)
            .map(|i| bessel_j(m as usize, zero * f64::from(i) / 1000.0).map_err(text))
            .collect::<Result<Vec<_>, _>>()?;
        let most = radial.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        radial.iter_mut().for_each(|x| *x /= most);
        Ok(Self { m, radial })
    }

    /// Height at the share `r` of the radius and the angle `turn`.
    fn at(&self, r: f64, turn: f64) -> f64 {
        let q = r.clamp(0.0, 1.0) * 1000.0;
        let i = (q as usize).min(999);
        let f = q - i as f64;
        (self.radial[i] * (1.0 - f) + self.radial[i + 1] * f) * (f64::from(self.m) * turn).cos()
    }
}

fn drum_head(cx: &Cx) -> Result<Parts, String> {
    let mode = Mode::new(cx.count("spokes") as u32, cx.count("rings").max(1) as u32)?;
    // Snare drum of 14 inches without its lower rim showing.
    let a = 0.5 * 0.0254 * cx.get("inches");
    let high = 0.14;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xD804);
    // Grains hop where the skin throws them faster than gravity brings them back, and end up where it
    // hardly moves; the skin is the more restless the longer it hums.
    let settled = 1.0 - (-cx.time / 0.8).exp();
    let calm = 0.07 / cx.get("drive").max(0.05);
    let grains: Vec<HerdCopy> = (0..cx.count("grains") as u32)
        .into_par_iter()
        .filter_map(|i| {
            let place = |hop: u32| {
                let u = |k| rng.uniform_f64(i, hop, k);
                (0.985 * u(0).sqrt(), 2.0 * PI * u(1))
            };
            // Each grain finds its rest at a time of its own.
            let gone = rng.uniform_f64(i, 5000, 0) < settled;
            let (r, turn) = if gone {
                (1..500u32).find_map(|hop| {
                    let (r, turn) = place(hop);
                    let w = mode.at(r, turn).abs() / calm;
                    (rng.uniform_f64(i, hop, 2) < (-w * w).exp()).then_some((r, turn))
                })?
            } else {
                place(0)
            };
            let u = |k| rng.uniform_f64(i, 6000, k);
            let size = (0.16 + 0.16 * u(0)) * 1e-3;
            Some(HerdCopy {
                mesh: i % 4,
                rotation: upright(v(u(1) - 0.5, u(2), u(3) - 0.5), 6.0 * u(4)),
                scale: size,
                position: v(
                    a * r * turn.cos(),
                    high + size * (0.8 + 1.8 * u(5) * u(6)),
                    a * r * turn.sin(),
                ),
            })
        })
        .collect();
    let stones = (0..4u64)
        .map(|q| {
            let profile = [(0.0, -1.0), (0.8, -0.6), (1.0, 0.1), (0.7, 0.7), (0.0, 1.0)];
            let mut s = Surf::lathe(&profile, 7);
            s.map(|p| p * (1.0 + 0.3 * noise(700 + q, p * 1.5, 2)));
            shared(s, true)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let skin = Surf::lathe(&[(a + 0.004, high - 0.004), (a, high), (0.0, high)], 192);
    let shell = Surf::lathe(
        &[(a - 0.004, 0.012), (a - 0.001, 0.012), (a - 0.001, high)],
        192,
    );
    // Flanged hoops, tension rods and their lugs.
    let hoop = |y: f64, up: f64| {
        let ring: Vec<(f64, f64)> = [
            (a + 0.0045, -0.006),
            (a + 0.0130, -0.006),
            (a + 0.0130, -0.004),
            (a + 0.0070, -0.004),
            (a + 0.0070, 0.007),
            (a + 0.0095, 0.009),
            (a + 0.0080, 0.0105),
            (a + 0.0045, 0.008),
            (a + 0.0045, -0.006),
        ]
        .iter()
        .map(|p| (p.0, y + up * p.1))
        .collect();
        ring
    };
    let mut chrome = Surf::lathe(&hoop(high, 1.0), 192);
    let mut lower = hoop(0.012, -1.0);
    lower.reverse();
    chrome.add(Surf::lathe(&lower, 192));
    for i in 0..10 {
        let turn = 2.0 * PI * (f64::from(i) + 0.5) / 10.0;
        let (s, c) = turn.sin_cos();
        let at = |r: f64, y: f64| v(r * c, y, r * s);
        let r = a + 0.0105;
        chrome.add(Surf::tube(&[at(r, 0.02), at(r, high + 0.001)], 16, |_| {
            0.0024
        }));
        chrome.add(Surf::tube(
            &[at(r, high - 0.003), at(r, high + 0.004)],
            24,
            |_| 0.0048,
        ));
        chrome.add(Surf::tube(
            &[
                at(r - 0.002, 0.045),
                at(r - 0.002, 0.052),
                at(r - 0.002, 0.088),
                at(r - 0.002, 0.095),
            ],
            20,
            |k| if k == 0 || k == 3 { 0.005 } else { 0.0075 },
        ));
    }
    let mut primitives = table(4)?;
    primitives.extend([
        // Coated polyester: white and matte.
        skin.round(stuff::glaze([0.76, 0.75, 0.71], 0.45, 531)?)?,
        shell.round(stuff::glaze([0.33, 0.03, 0.025], 0.08, 532)?)?,
        chrome.with(metal("Cr", 0.08)?)?,
        herd(stones, grains, stuff::glaze([0.05, 0.045, 0.04], 0.4, 533)?),
    ]);
    Ok(primitives.into())
}

pub(in crate::waves) const DRUM_HEAD: Phenomenon = Phenomenon {
    id: "drum_head",
    label: "太鼓の膜の砂模様",
    group: Group::Matter,
    terms: &["PH-17-036", "PH-17-011"],
    about: "縁を張った丸い膜の振動の形をベッセル関数で計算する。スピーカーで一つの形に共鳴させると、\
            黒い砂は大きく動く所から跳ねて去り、動かない節の線（直径と同心円）に残る。\
            粒の置き場所は乱数で、残る割合は振れ幅から決める。膜の振れは 0.1 mm ほどなので形には入れず、\
            膜にかかる空気の重さも入れていない",
    inputs: &[
        input("spokes", "節の直径の数", "1", 3.0, 0.0, 5.0),
        input("rings", "節の円の数（縁を含む）", "1", 2.0, 1.0, 4.0),
        input("inches", "膜の直径", "インチ", 14.0, 6.0, 24.0),
        input("drive", "音の強さ（倍率）", "1", 1.0, 0.1, 5.0),
        input("grains", "砂の粒の数", "1", 90000.0, 0.0, 300000.0),
        input("seed", "種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(4.0),
    view: View::new([0.10, 0.62, 0.42], [0.0, 0.115, 0.0], 36.0, Light::Studio),
    build: drum_head,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Zeros of Bessel's functions from tables: the mode with 3 diameters and 2 circles has
    /// j₃₂ = 9.7610, and its inner circle lies at j₃₁/j₃₂ = 6.3802/9.7610 of the radius.
    #[test]
    fn still_lines_lie_at_the_zeros() {
        let mode = Mode::new(3, 2).unwrap();
        for (m, n) in [(0, 1), (0, 3), (1, 2), (2, 1)] {
            let known = echo_acoustics::instruments::membrane::bessel_zero(m, n).unwrap();
            assert!((zero(m, n).unwrap() - known).abs() < 1e-9, "{m} {n}");
        }
        assert!((zero(3, 2).unwrap() - 9.7610).abs() < 1e-3);
        let r = (300..900)
            .find(|&i| mode.radial[i] * mode.radial[i + 1] <= 0.0)
            .unwrap() as f64
            / 1000.0;
        assert!((r - 6.3802 / 9.7610).abs() < 2e-3, "{r}");
        assert!(mode.at(0.4, PI / 6.0).abs() < 1e-9 && mode.at(1.0, 0.0).abs() < 1e-6);
    }
}
