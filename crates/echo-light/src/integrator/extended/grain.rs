//! Fields that vary irregularly over a surface: grain of wood, pores of concrete, stones in asphalt,
//! blocks and joints, dust.
//!
//! Natural and worked surfaces are rough at all lengths, with a height spectrum that is a power law
//! (Persson et al. 2005, *J. Phys.: Condens. Matter* 17, R1: Hurst exponents of 0.7 to 0.9 for most of
//! them). [`Pattern::Fractal`] is a sum of octaves with that law. The others are the regular structures
//! of materials. A field is a sum of patterns and a function of the place in the frame of the object, so
//! that it goes through the solid and has no seams.
//!
//! Terms: PH-08-007, PH-19-016

use echo_core::math::Vec3;

/// Irregular pattern of unit size: roughly −1 to 1, or 0 to 1 where noted.
///
/// Terms: PH-19-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pattern {
    /// Noise whose octaves fall as `2^(−H)` (Hurst exponent), from the unit length down.
    Fractal {
        /// Number of octaves.
        octaves: u8,
        /// Hurst exponent.
        hurst: f64,
    },
    /// Growth rings about the `x` axis, one per unit of radius: 0 in the early wood of spring, rising to
    /// 1 at the end of the year. The stem bends and grows unevenly by `wander`.
    Rings {
        /// Unevenness in units of a ring.
        wander: f64,
    },
    /// Rounded grains of about the unit size, packed: 1 in the middle of a grain and 0 between them.
    Grains,
    /// One value for each such grain, 0 to 1.
    GrainTone,
    /// Cracks between plates of about the unit size: 1 on the crack, 0 beyond `width`.
    Cracks {
        /// Width in units of a plate.
        width: f64,
    },
    /// Blocks in the plane `x`, `y` with the sides 1 and `ratio`, every second row moved by half:
    /// 1 in the joint of the width `joint`, 0 on the block.
    Joints {
        /// Height of a block in units of its length.
        ratio: f64,
        /// Width of the joint in units of the length.
        joint: f64,
    },
    /// One value for each such block, 0 to 1.
    BlockTone {
        /// Height of a block in units of its length.
        ratio: f64,
    },
    /// Threads of a plain weave in the plane `x`, `y`, two threads per unit: height 0 to 1.
    Weave,
}

/// Pattern with its size and strength.
///
/// Terms: PH-19-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Term {
    /// Pattern.
    pub pattern: Pattern,
    /// Unit length along each axis of the object, m.
    pub size: [f64; 3],
    /// Factor on the pattern.
    pub weight: f64,
    /// Seed.
    pub seed: u32,
}

/// Sum of patterns, limited to a range.
///
/// Terms: PH-19-016
#[derive(Debug, Clone, PartialEq)]
pub struct Grain {
    /// Value without any pattern.
    pub base: f64,
    /// Patterns.
    pub terms: Vec<Term>,
    /// Smallest and largest value.
    pub range: (f64, f64),
}

impl Grain {
    /// The same value everywhere.
    pub fn even(v: f64) -> Self {
        Self {
            base: v,
            terms: Vec::new(),
            range: (v, v),
        }
    }

    /// Value at a point of the object. `tag` tells copies of an object apart.
    ///
    /// Terms: PH-19-016
    pub fn at(&self, p: Vec3<f64>, tag: u32) -> f64 {
        self.up_to(p, tag, u8::MAX)
    }

    /// The same with at most `most` octaves of each fractal.
    pub(crate) fn up_to(&self, p: Vec3<f64>, tag: u32, most: u8) -> f64 {
        let mut v = self.base;
        for t in &self.terms {
            let s = t.seed ^ tag.wrapping_mul(0x9E37_79B1);
            let q = Vec3::new(p.x / t.size[0], p.y / t.size[1], p.z / t.size[2]);
            let pattern = match t.pattern {
                Pattern::Fractal { octaves, hurst } => Pattern::Fractal {
                    octaves: octaves.min(most),
                    hurst,
                },
                other => other,
            };
            v += t.weight * pattern.at(q, s);
        }
        v.clamp(self.range.0, self.range.1)
    }

    /// Slope at a point: central differences over `e` metres.
    ///
    /// Terms: PH-08-084
    pub fn slope(&self, p: Vec3<f64>, tag: u32, e: f64) -> Vec3<f64> {
        let d = |a: Vec3<f64>| (self.at(p + a * e, tag) - self.at(p - a * e, tag)) / (2.0 * e);
        Vec3::new(
            d(Vec3::new(1.0, 0.0, 0.0)),
            d(Vec3::new(0.0, 1.0, 0.0)),
            d(Vec3::new(0.0, 0.0, 1.0)),
        )
    }

    /// Finest length of the patterns, m.
    pub fn finest(&self) -> f64 {
        self.terms
            .iter()
            .map(|t| {
                let s = t.size.iter().copied().fold(f64::INFINITY, f64::min);
                match t.pattern {
                    Pattern::Fractal { octaves, .. } => {
                        s * 0.5f64.powi(i32::from(octaves).saturating_sub(1))
                    }
                    Pattern::Rings { .. } | Pattern::Weave => 0.15 * s,
                    Pattern::Cracks { width } => s * width.min(0.3),
                    Pattern::Joints { joint, .. } => s * joint.min(0.3),
                    _ => 0.3 * s,
                }
            })
            .fold(f64::INFINITY, f64::min)
    }
}

/// Mixes the coordinates of a cell into 32 bits.
fn hash(i: i64, j: i64, k: i64, seed: u32) -> u32 {
    let mut h = seed ^ 0x9E37_79B9;
    for x in [i, j, k] {
        h = (h ^ (x as u32)).wrapping_mul(0xCC9E_2D51);
        h ^= h >> 15;
        h = h.wrapping_mul(0x1B87_3593);
        h ^= h >> 13;
    }
    h
}

/// Largest whole number at or below `x`. Quicker than `floor` where that is a call.
fn whole(x: f64) -> i64 {
    let i = x as i64;
    i - i64::from((i as f64) > x)
}

fn unit(h: u32) -> f64 {
    f64::from(h) / f64::from(u32::MAX)
}

/// Gradient noise (Perlin 2002) of the unit size, about −1 to 1.
fn noise(p: Vec3<f64>, seed: u32) -> f64 {
    let (i, j, k) = (whole(p.x), whole(p.y), whole(p.z));
    let (x, y, z) = (p.x - i as f64, p.y - j as f64, p.z - k as f64);
    let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (u, v, w) = (fade(x), fade(y), fade(z));
    let corner = |a: i64, b: i64, c: i64| {
        let (x, y, z) = (x - a as f64, y - b as f64, z - c as f64);
        match hash(i + a, j + b, k + c, seed) >> 28 {
            0 | 12 => x + y,
            1 | 14 => y - x,
            2 => x - y,
            3 => -x - y,
            4 => x + z,
            5 => z - x,
            6 => x - z,
            7 => -x - z,
            8 => y + z,
            9 | 13 => z - y,
            10 => y - z,
            _ => -y - z,
        }
    };
    let mix = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let plane = |c: i64| {
        mix(
            mix(corner(0, 0, c), corner(1, 0, c), u),
            mix(corner(0, 1, c), corner(1, 1, c), u),
            v,
        )
    };
    mix(plane(0), plane(1), w)
}

/// Distances to the nearest and the second nearest of the points strewn one to a cell, and the bits of the
/// cell of the nearest.
fn cells(p: Vec3<f64>, seed: u32) -> (f64, f64, u32) {
    let at = [whole(p.x), whole(p.y), whole(p.z)];
    let [i, j, k] = at;
    let f = [p.x - i as f64, p.y - j as f64, p.z - k as f64];
    // Squared distance along an axis to the cell `c` steps away.
    let gap = |axis: usize, c: i64| match c {
        0 => 0.0,
        -1 => f[axis] * f[axis],
        _ => (1.0 - f[axis]) * (1.0 - f[axis]),
    };
    // Squares of the two distances.
    let (mut a, mut b, mut id) = (f64::INFINITY, f64::INFINITY, 0);
    // The cell itself first: its point rules out most of the others.
    for c in [0, -1, 1] {
        for d in [0, -1, 1] {
            let side = gap(0, c) + gap(1, d);
            if side >= b {
                continue;
            }
            for e in [0, -1, 1] {
                if side + gap(2, e) >= b {
                    continue;
                }
                let h = hash(i + c, j + d, k + e, seed);
                let r = |n: u32| unit(h.wrapping_mul(n) ^ (h >> 7));
                let q = Vec3::new(
                    (i + c) as f64 + r(0x8DA6_B343),
                    (j + d) as f64 + r(0xD816_3841),
                    (k + e) as f64 + r(0xCB1A_B31F),
                ) - p;
                let l = q.dot(q);
                if l < a {
                    (b, a, id) = (a, l, h);
                } else if l < b {
                    b = l;
                }
            }
        }
    }
    (a.sqrt(), b.sqrt(), id)
}

/// Row and column of the block at a point, and the distance to its edge.
fn block(p: Vec3<f64>, ratio: f64) -> (i64, i64, f64) {
    let row = (p.y / ratio).floor();
    let x = p.x + if (row as i64) & 1 == 0 { 0.0 } else { 0.5 };
    let col = x.floor();
    let (u, w) = (x - col, p.y - row * ratio);
    (row as i64, col as i64, u.min(1.0 - u).min(w).min(ratio - w))
}

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Pattern {
    fn at(&self, p: Vec3<f64>, seed: u32) -> f64 {
        match *self {
            Self::Fractal { octaves, hurst } => {
                let fall = 2f64.powf(-hurst);
                let (mut sum, mut weight, mut q) = (0.0, 1.0, p);
                for o in 0..u32::from(octaves) {
                    sum += weight * noise(q, seed.wrapping_add(o.wrapping_mul(0x1_0001)));
                    weight *= fall;
                    // Turned a little each time, so that the cells do not line up.
                    q = Vec3::new(
                        1.6 * q.x + 1.2 * q.y,
                        -1.2 * q.x + 1.6 * q.y,
                        2.0 * q.z + 0.37,
                    );
                }
                sum
            }
            Self::Rings { wander } => {
                // Boards are cut beside the middle of the stem, each at another place.
                let off = |n: i64| unit(hash(n, 0, 0, seed ^ 0x55));
                let p = Vec3::new(
                    p.x + 40.0 * off(1),
                    p.y - 14.0 - 34.0 * off(2),
                    p.z + 36.0 * (off(3) - 0.5),
                );
                let slow = noise(Vec3::new(0.02 * p.x, 0.12 * p.y, 0.12 * p.z), seed)
                    + 0.4 * noise(Vec3::new(0.06 * p.x, 0.5 * p.y, 0.5 * p.z), seed ^ 5);
                let r = p.y.hypot(p.z) + wander * slow;
                // Years differ in their growth.
                let year = r.floor();
                let f = r - year;
                let late = 0.55 + 0.25 * unit(hash(year as i64, 0, 0, seed));
                smooth(0.0, late, f)
                    * (1.0 - smooth(0.93, 1.0, f))
                    * (0.7 + 0.3 * unit(hash(year as i64, 1, 0, seed)))
            }
            Self::Grains => {
                let (a, b, _) = cells(p, seed);
                smooth(0.0, 0.35, b - a)
            }
            Self::GrainTone => unit(cells(p, seed).2.wrapping_mul(0x85EB_CA6B)),
            Self::Cracks { width } => {
                let (a, b, _) = cells(p, seed);
                1.0 - smooth(0.0, width, b - a)
            }
            Self::Joints { ratio, joint } => {
                1.0 - smooth(0.35 * joint, 0.5 * joint, block(p, ratio).2)
            }
            Self::BlockTone { ratio } => {
                let (r, c, _) = block(p, ratio);
                unit(hash(r, c, 7, seed))
            }
            Self::Weave => {
                let (i, j) = ((2.0 * p.x).floor() as i64, (2.0 * p.y).floor() as i64);
                let (u, w) = (2.0 * p.x - i as f64 - 0.5, 2.0 * p.y - j as f64 - 0.5);
                // Over and under in turn; the upper thread is round.
                let (across, along) = if (i + j) & 1 == 0 { (u, w) } else { (w, u) };
                ((1.0 - 3.2 * across * across).max(0.0)).sqrt() * (1.0 - 1.4 * along * along)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(pattern: Pattern) -> Grain {
        Grain {
            base: 0.0,
            terms: vec![Term {
                pattern,
                size: [0.1; 3],
                weight: 1.0,
                seed: 4,
            }],
            range: (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    /// Heights differ over a distance `d` as `d^H`.
    #[test]
    fn fractals_have_their_exponent() {
        let g = at(Pattern::Fractal {
            octaves: 10,
            hurst: 0.8,
        });
        let rms = |d: f64| {
            let n = 6000;
            let s: f64 = (0..n)
                .map(|i| {
                    let p = Vec3::new(0.037 * f64::from(i), 0.011 * f64::from(i % 97), 0.02);
                    (g.at(p + Vec3::new(d, 0.0, 0.0), 0) - g.at(p, 0)).powi(2)
                })
                .sum();
            (s / f64::from(n)).sqrt()
        };
        let h = (rms(0.008) / rms(0.001)).log2() / 3.0;
        assert!((h - 0.8).abs() < 0.08, "{h}");
    }

    #[test]
    fn patterns_stay_in_their_range() {
        for p in [
            Pattern::Rings { wander: 1.0 },
            Pattern::Grains,
            Pattern::GrainTone,
            Pattern::Cracks { width: 0.1 },
            Pattern::Joints {
                ratio: 0.3,
                joint: 0.05,
            },
            Pattern::BlockTone { ratio: 0.3 },
        ] {
            let g = at(p);
            for i in 0..5000 {
                let x = f64::from(i);
                let v = g.at(
                    Vec3::new(0.013 * x, 0.007 * x - 9.0, 0.003 * x),
                    i as u32 % 3,
                );
                assert!((0.0..=1.0).contains(&v), "{p:?} {v}");
            }
        }
    }
}
