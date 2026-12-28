//! Smooth and cellular noise over space. A place and a seed always give the same value.
//!
//! Terms: PH-19-016

use crate::math::Vec3;

/// Mixes the coordinates of a cell into 32 bits.
#[inline]
pub fn hash(i: i64, j: i64, k: i64, seed: u32) -> u32 {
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
#[inline]
fn whole(x: f64) -> i64 {
    let i = x as i64;
    i - i64::from((i as f64) > x)
}

/// The bits as a number from 0 to 1.
#[inline]
pub fn unit(h: u32) -> f64 {
    f64::from(h) / f64::from(u32::MAX)
}

/// Gradient noise (Perlin 2002, "Improving Noise") of the unit size, about −1 to 1.
///
/// Terms: PH-19-016
#[inline]
pub fn gradient(p: Vec3<f64>, seed: u32) -> f64 {
    let (i, j, k) = (whole(p.x), whole(p.y), whole(p.z));
    let (x, y, z) = (p.x - i as f64, p.y - j as f64, p.z - k as f64);
    let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (u, v, w) = (fade(x), fade(y), fade(z));
    let corner = |a: i64, b: i64, c: i64| {
        let (x, y, z) = (x - a as f64, y - b as f64, z - c as f64);
        match hash(
            i.wrapping_add(a),
            j.wrapping_add(b),
            k.wrapping_add(c),
            seed,
        ) >> 28
        {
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

/// Distances to the nearest and the second nearest of the points strewn one to a cell of the unit size, and
/// the bits of the cell of the nearest.
///
/// Terms: PH-19-016
#[inline]
pub fn cells(p: Vec3<f64>, seed: u32) -> (f64, f64, u32) {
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
                let (i, j, k) = (i.wrapping_add(c), j.wrapping_add(d), k.wrapping_add(e));
                let h = hash(i, j, k, seed);
                let r = |n: u32| unit(h.wrapping_mul(n) ^ (h >> 7));
                let q = Vec3::new(
                    i as f64 + r(0x8DA6_B343),
                    j as f64 + r(0xD816_3841),
                    k as f64 + r(0xCB1A_B31F),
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
