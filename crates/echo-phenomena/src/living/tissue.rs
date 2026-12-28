//! Light in skin and blood: absorption of haemoglobin, walks of photons under the skin, colours of spectra.
//!
//! Terms: PH-15-010, PH-14-033

use std::f64::consts::{LN_10, PI};

use echo_core::rng::Rng;
use rayon::prelude::*;

/// Molar extinction (1/(M cm)) of haemoglobin with and without oxygen every 20 nm from 400 nm (S. Prahl,
/// "Tabulated Molar Extinction Coefficient for Hemoglobin in Water", omlc.org, checked 2026-12-27).
const HB: [[f64; 2]; 16] = [
    [266_232.0, 223_296.0],
    [480_360.0, 407_560.0],
    [102_580.0, 413_280.0],
    [44_480.0, 23_388.8],
    [26_629.2, 14_550.0],
    [20_932.8, 20_862.0],
    [24_202.4, 31_589.6],
    [53_236.0, 46_592.0],
    [32_613.2, 53_788.0],
    [50_104.0, 37_020.0],
    [3_200.0, 14_677.2],
    [942.0, 6_509.6],
    [442.0, 4_345.2],
    [319.6, 3_226.56],
    [277.6, 2_407.92],
    [290.0, 1_794.28],
];

/// Absorption (1/mm) of a solution with `grams` of haemoglobin per litre at the saturation `s`.
///
/// Terms: PH-14-033
pub(super) fn haemoglobin(nm: f64, grams: f64, s: f64) -> f64 {
    let q = ((nm - 400.0) / 20.0).clamp(0.0, 14.999);
    let (i, f) = (q as usize, q.fract());
    // Extinctions span decades: straight lines between their logarithms.
    let e = |k: usize| (HB[i][k].ln() * (1.0 - f) + HB[i + 1][k].ln() * f).exp();
    0.1 * LN_10 * (e(0) * s + e(1) * (1.0 - s)) * grams / 64_500.0
}

/// Haemoglobin in whole blood, g/l.
pub(super) const WHOLE: f64 = 150.0;

/// Absorption (1/mm) of skin without blood and melanin, and that of melanosomes (S. Jacques, "Skin Optics",
/// omlc.org 1998, checked 2026-12-27).
fn plain(nm: f64) -> f64 {
    0.1 * (0.244 + 85.3 * (-(nm - 154.0) / 66.2).exp())
}

fn melanosome(nm: f64) -> f64 {
    0.1 * 6.6e11 * nm.powf(-3.33)
}

/// Reduced scattering (1/mm) of the dermis (the same source).
pub(super) fn turbid(nm: f64) -> f64 {
    0.1 * (2.0e5 * nm.powf(-1.5) + 2.0e12 * nm.powi(-4))
}

/// Linear sRGB (white is 1) of a surface with the reflectance `r(nm)`, with Gaussian fits of the colour
/// matching functions (Wyman, Sloan & Shirley 2013, JCGT 2, 1).
pub(super) fn colour(r: impl Fn(f64) -> f64) -> [f64; 3] {
    let (mut c, mut white) = ([0.0; 3], [0.0; 3]);
    for i in 0..61 {
        let l = 400.0 + 5.0 * f64::from(i);
        let g = |m: f64, a: f64, b: f64| {
            let t = (l - m) * if l < m { a } else { b };
            (-0.5 * t * t).exp()
        };
        let x = 0.362 * g(442.0, 0.0624, 0.0374) + 1.056 * g(599.8, 0.0264, 0.0323)
            - 0.065 * g(501.1, 0.0490, 0.0382);
        let y = 0.821 * g(568.8, 0.0213, 0.0247) + 0.286 * g(530.9, 0.0613, 0.0322);
        let z = 1.217 * g(437.0, 0.0845, 0.0278) + 0.681 * g(459.0, 0.0385, 0.0725);
        let m = [
            3.2406 * x - 1.5372 * y - 0.4986 * z,
            -0.9689 * x + 1.8758 * y + 0.0415 * z,
            0.0557 * x - 0.2040 * y + 1.0570 * z,
        ];
        let r = r(l);
        (0..3).for_each(|k| {
            c[k] += r * m[k];
            white[k] += m[k];
        });
    }
    std::array::from_fn(|k| c[k] / white[k])
}

/// Diffuse reflectance of a thick layer with the absorption `a` and the reduced scattering `s` behind a face
/// with the index 1.4 (Flock, Patterson, Wilson & Wyman 1989, IEEE Trans. Biomed. Eng. 36, 1162; form recalled,
/// unverified; the walk below agrees).
pub(super) fn thick(a: f64, s: f64) -> f64 {
    let n: f64 = 1.4;
    let back = -1.440 / (n * n) + 0.710 / n + 0.668 + 0.0636 * n;
    let k = (1.0 + back) / (1.0 - back);
    let w = s / (s + a);
    let q = (3.0 * (1.0 - w)).sqrt();
    w / (1.0 + 2.0 * k * (1.0 - w) + (1.0 + 2.0 * k / 3.0) * q)
}

/// Colour of a thick layer of blood with `grams` of haemoglobin per litre at the saturation `s`. Its reduced
/// scattering is taken as 1.5 /mm (order of magnitude, unverified).
pub(super) fn blood_colour(grams: f64, s: f64) -> [f64; 3] {
    colour(|nm| thick(haemoglobin(nm, grams, s), 1.5))
}

/// Part of light that a smooth face to air with the index `n` throws back at the cosine `c` inside.
fn mirror(n: f64, c: f64) -> f64 {
    let s2 = n * n * (1.0 - c * c);
    if s2 >= 1.0 {
        return 1.0;
    }
    let t = (1.0 - s2).sqrt();
    let (p, q) = ((n * c - t) / (n * c + t), (c - n * t) / (c + n * t));
    0.5 * (p * p + q * q)
}

/// Way of one photon through the skin: its corners (mm; x across the vein, z down), its whole length, the
/// length in the upper `EPIDERMIS`, and the share that leaves in the end.
struct Walk {
    corners: Vec<[f32; 2]>,
    /// Length for each mm in the plane of `corners`.
    slope: Vec<f32>,
    long: f64,
    upper: f64,
}

/// Thickness of the layer with the melanin, mm.
const EPIDERMIS: f64 = 0.06;
/// Photons are given up after this way (mm).
const LONGEST: f64 = 120.0;

/// Photons that go straight down at x = 0 into a half space of the scattering `s` (1/mm, the same in all
/// directions) and the index `n`, and come out again. By reciprocity they tell how bright the place is under
/// even light. Returns those that came out, and the number sent.
fn walks(s: f64, n: f64, count: u32, seed: u64) -> Vec<Walk> {
    (0..count)
        .into_par_iter()
        .filter_map(|i| {
            let rng = Rng::new(seed, 0x9407);
            let mut k = 0u32;
            let mut roll = || {
                k += 1;
                rng.uniform_f64(i, k / 4, k % 4)
            };
            let (mut p, mut d) = ([0.0f64, 0.0], [0.0f64, 1.0]);
            let mut w = Walk {
                corners: vec![[0.0, 0.0]],
                slope: Vec::new(),
                long: 0.0,
                upper: 0.0,
            };
            loop {
                let mut t = -(1.0 - roll()).ln() / s;
                let out = p[1] + d[1] * t <= 0.0;
                if out {
                    t = p[1] / -d[1];
                }
                let q = [p[0] + d[0] * t, if out { 0.0 } else { p[1] + d[1] * t }];
                // Part of the way in the upper layer.
                let (a, b) = (p[1].min(q[1]), p[1].max(q[1]));
                w.upper += if b <= EPIDERMIS {
                    t
                } else {
                    t * (EPIDERMIS - a).max(0.0) / (b - a)
                };
                w.long += t;
                w.corners.push([q[0] as f32, q[1] as f32]);
                w.slope.push((1.0 / d[0].hypot(d[1]).max(1e-6)) as f32);
                p = q;
                if w.long > LONGEST {
                    return None;
                }
                if out {
                    if roll() >= mirror(n, -d[1]) {
                        return Some(w);
                    }
                    d[1] = -d[1];
                } else {
                    let c = 2.0 * roll() - 1.0;
                    let across = (1.0 - c * c).sqrt() * (2.0 * PI * roll()).cos();
                    d = [across, c];
                }
            }
        })
        .collect()
}

/// Length (mm) of the walk inside of a tube of the radius `r` along y with its axis at (x, z).
fn inside(w: &Walk, x: f64, z: f64, r: f64) -> f64 {
    let (x, z, r2) = (x as f32, z as f32, (r * r) as f32);
    let top = z - r as f32;
    let mut sum = 0.0f32;
    for (c, k) in w.corners.windows(2).zip(&w.slope) {
        let (a, b) = (c[0], c[1]);
        if a[1] < top && b[1] < top {
            continue;
        }
        let (d, f) = ([b[0] - a[0], b[1] - a[1]], [a[0] - x, a[1] - z]);
        let dd = d[0] * d[0] + d[1] * d[1];
        if dd < 1e-12 {
            continue;
        }
        let half = f[0] * d[0] + f[1] * d[1];
        let q = half * half - dd * (f[0] * f[0] + f[1] * f[1] - r2);
        if q <= 0.0 {
            continue;
        }
        let q = q.sqrt();
        let (t0, t1) = (((-half - q) / dd).max(0.0), ((-half + q) / dd).min(1.0));
        if t1 > t0 {
            sum += (t1 - t0) * dd.sqrt() * k;
        }
    }
    f64::from(sum)
}

/// Skin over veins, seen in the light that wanders under it. The idea is that of Kienle et al. 1996, Appl. Opt.
/// 35, 1151; the tissue is one even layer below the epidermis, and blood is taken to scatter like it.
///
/// Terms: PH-15-010
pub(super) struct UnderSkin {
    /// Wavelength (nm) and walks for the scattering there.
    sets: Vec<(f64, Vec<Walk>)>,
    melanin: f64,
    /// Share of the dermis that is blood, and the saturations in it and in the vein.
    share: f64,
    fresh: f64,
    spent: f64,
}

impl UnderSkin {
    pub(super) fn new(melanin: f64, spent: f64, count: u32) -> Self {
        let sets = [440.0, 500.0, 560.0, 620.0, 680.0]
            .into_iter()
            .map(|nm| (nm, walks(turbid(nm), 1.4, count, 0x5C1)))
            .collect();
        Self {
            sets,
            // Fair skin has 1.3 % of melanosomes in the epidermis, and 0.2 % of blood in the dermis (Jacques).
            melanin: 0.013 * melanin,
            share: 0.002,
            fresh: 0.7,
            spent,
        }
    }

    /// Absorption (1/mm) of the dermis, what the epidermis has more, and what the vein has more.
    fn absorb(&self, nm: f64) -> [f64; 3] {
        let dermis = plain(nm) + self.share * haemoglobin(nm, WHOLE, self.fresh);
        [
            dermis,
            self.melanin * melanosome(nm),
            haemoglobin(nm, WHOLE, self.spent) - dermis,
        ]
    }

    /// Reflectance at the distance `x` from a vein of the radius `r` whose top lies at the depth `deep` (mm),
    /// over that of the skin far from it, at the wavelengths `nm`.
    pub(super) fn ratios(&self, x: f64, deep: f64, r: f64, nm: &[f64]) -> Vec<f64> {
        let z = deep + r;
        // Means over both sides.
        let ways: Vec<Vec<[f64; 2]>> = self
            .sets
            .iter()
            .map(|(_, set)| {
                set.iter()
                    .map(|w| [inside(w, x, z, r), inside(w, -x, z, r)])
                    .collect()
            })
            .collect();
        let at = |k: usize, nm: f64| {
            let [dermis, upper, vein] = self.absorb(nm);
            let (mut a, mut b) = (0.0, 0.0);
            for (w, m) in self.sets[k].1.iter().zip(&ways[k]) {
                let e = (-dermis * w.long - upper * w.upper).exp();
                b += e;
                a += e * 0.5 * ((-vein * m[0]).exp() + (-vein * m[1]).exp());
            }
            a / b
        };
        nm.iter()
            .map(|&nm| {
                let q = ((nm - 440.0) / 60.0).clamp(0.0, 3.999);
                let (i, f) = (q as usize, q.fract());
                at(i, nm) * (1.0 - f) + at(i + 1, nm) * f
            })
            .collect()
    }

    /// The same as factors for red, green and blue on the colour of a skin with the reflectance `skin(nm)`.
    pub(super) fn tint(&self, x: f64, deep: f64, r: f64, skin: impl Fn(f64) -> f64) -> [f64; 3] {
        let nm: Vec<f64> = (0..=15).map(|i| 400.0 + 20.0 * f64::from(i)).collect();
        let ratio = self.ratios(x, deep, r, &nm);
        let with = colour(|l| {
            let q = ((l - 400.0) / 20.0).clamp(0.0, 14.999);
            let i = q as usize;
            skin(l) * (ratio[i] + (ratio[i + 1] - ratio[i]) * q.fract())
        });
        let plain = colour(&skin);
        std::array::from_fn(|k| with[k] / plain[k])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reflectance of the half space for light from straight above, from walks.
    fn walked(s: f64, a: f64, n: f64) -> f64 {
        let count = 40_000;
        let sum: f64 = walks(s, n, count, 3)
            .iter()
            .map(|w| (-a * w.long).exp())
            .sum();
        sum / f64::from(count)
    }

    #[test]
    fn walks_agree_with_the_exact_half_space() {
        // Chandrasekhar 1960: 1 − √(1 − ω) H(1) for even scattering; H solves its integral equation.
        for w in [0.5, 0.9, 0.97] {
            let n = 200;
            let mu: Vec<f64> = (0..n)
                .map(|i| (f64::from(i) + 0.5) / f64::from(n))
                .collect();
            let root = (1.0f64 - w).sqrt();
            let next = |h: &[f64], m: f64| {
                let sum: f64 = mu.iter().zip(h).map(|(q, h)| q * h / (m + q)).sum();
                1.0 / (root + 0.5 * w * sum / f64::from(n))
            };
            let mut h = vec![1.0; mu.len()];
            for _ in 0..200 {
                h = mu.iter().map(|&m| next(&h, m)).collect();
            }
            let exact = 1.0 - root * next(&h, 1.0);
            let found = walked(1.0, 1.0 / w - 1.0, 1.0) * 1.0;
            // The walk scatters with `s` and absorbs on the way: albedo s / (s + a).
            assert!((found - exact).abs() < 0.012, "{w} {found} {exact}");
        }
    }

    #[test]
    fn walks_agree_with_diffusion_in_skin() {
        for (a, s) in [(0.02, 2.0), (0.1, 2.5), (0.3, 4.0)] {
            // The face throws back 2.8 % before the light gets in; both leave that out.
            let (x, y) = (walked(s, a, 1.4), thick(a, s));
            assert!((x / y - 1.0).abs() < 0.12, "{x} {y}");
        }
    }

    #[test]
    fn veins_take_more_red_than_blue() {
        let u = UnderSkin::new(1.0, 0.65, 3000);
        let nm = [450.0, 650.0];
        // 3 mm wide, 1 mm deep: the light of 450 nm hardly gets there (Kienle et al. 1996).
        let near = u.ratios(0.0, 1.0, 1.5, &nm);
        assert!(near[1] < near[0] && near[1] < 0.9, "{near:?}");
        // Far down or far aside it does not show.
        for (x, deep) in [(0.0, 12.0), (15.0, 1.0)] {
            assert!(u.ratios(x, deep, 1.0, &nm).iter().all(|r| *r > 0.97));
        }
        // Red falls most, blue least: the skin turns towards grey and blue.
        let skin = echo_body::skin_optics::optics::SkinState::resting();
        let far = colour(|nm| skin.reflectance(nm));
        let t = UnderSkin::new(1.0, 0.65, 3000).tint(0.0, 1.0, 1.5, |nm| skin.reflectance(nm));
        println!("tint {t:?} skin {far:?}");
        assert!(t[0] < t[1] && t[1] < t[2], "{t:?}");
        // A very wide pool right under the face looks like thick blood.
        let pool = u.ratios(0.0, 0.0, 400.0, &[620.0])[0];
        let [skin, _, _] = u.absorb(620.0);
        let s = turbid(620.0);
        let want = thick(haemoglobin(620.0, WHOLE, 0.65), s) / thick(skin, s);
        assert!((pool / want - 1.0).abs() < 0.25, "{pool} {want}");
    }
}
