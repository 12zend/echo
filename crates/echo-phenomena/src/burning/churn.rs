//! Turbulence without a flow solver: smooth random fields whose strength falls with the size of the
//! eddies as in the inertial range, `u(ℓ) ∝ ℓ^(1/3)`. The shapes are random; only their spectrum, and the
//! speed with which the callers carry them along, follow from physics.
//!
//! Terms: PH-05-032

use echo_core::rng::Rng;

use crate::shapes::{V, v};

const SIDE: usize = 32;

/// Table of random numbers in −1..1 between which the field runs smoothly. It repeats after 32 cells; the
/// octaves are shifted against each other so that no repeat shows.
pub(super) struct Churn {
    table: Vec<f64>,
}

impl Churn {
    pub(super) fn new(seed: u64) -> Self {
        let rng = Rng::new(seed, 0xC4_0291);
        let table = (0..SIDE * SIDE * SIDE)
            .map(|i| 2.0 * rng.uniform_f64(i as u32, 0, 0) - 1.0)
            .collect();
        Self { table }
    }

    fn one(&self, p: V) -> f64 {
        let split = |x: f64| {
            let f = x.floor();
            let t = x - f;
            (
                (f as i64).rem_euclid(SIDE as i64) as usize,
                t * t * t * (t * (6.0 * t - 15.0) + 10.0),
            )
        };
        let ((i, a), (j, b), (k, c)) = (split(p.x), split(p.y), split(p.z));
        let (i1, j1, k1) = ((i + 1) % SIDE, (j + 1) % SIDE, (k + 1) % SIDE);
        let at = |i: usize, j: usize, k: usize| self.table[(k * SIDE + j) * SIDE + i];
        let mix = |x: f64, y: f64, t: f64| x + (y - x) * t;
        mix(
            mix(
                mix(at(i, j, k), at(i1, j, k), a),
                mix(at(i, j1, k), at(i1, j1, k), a),
                b,
            ),
            mix(
                mix(at(i, j, k1), at(i1, j, k1), a),
                mix(at(i, j1, k1), at(i1, j1, k1), a),
                b,
            ),
            c,
        )
    }

    /// Sum of `octaves` fields, each half the size of the one before and weaker by `2^(−1/3)`; the
    /// variance is that of one field.
    pub(super) fn at(&self, p: V, octaves: u32) -> f64 {
        let (mut sum, mut all, mut w, mut q) = (0.0, 0.0f64, 1.0, p);
        for _ in 0..octaves {
            sum += w * self.one(q);
            all += w * w;
            w *= 0.793_700_526;
            // Turned as well, so that the lattice does not show.
            q = v(
                1.6 * q.x + 1.2 * q.z + 11.3,
                2.0 * q.y + 7.7,
                -1.2 * q.x + 1.6 * q.z + 5.1,
            );
        }
        sum / all.sqrt()
    }

    /// Three independent fields at once.
    pub(super) fn push(&self, p: V, octaves: u32) -> V {
        v(
            self.at(p, octaves),
            self.at(v(p.y + 13.7, p.z + 3.1, p.x + 21.9), octaves),
            self.at(v(p.z + 5.3, p.x + 17.2, p.y + 9.4), octaves),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Structure function of the inertial range: `⟨(u(x + r) − u(x))²⟩ ∝ r^(2/3)` (Kolmogorov 1941).
    #[test]
    fn eddies_follow_two_thirds() {
        let c = Churn::new(3);
        let mean = |r: f64| {
            (0..20_000)
                .map(|i| {
                    let p = v(
                        f64::from(i) * 0.737,
                        f64::from(i) * 0.319,
                        f64::from(i) * 0.533,
                    );
                    (c.at(p + v(r, 0.0, 0.0), 8) - c.at(p, 8)).powi(2)
                })
                .sum::<f64>()
        };
        let slope = (mean(0.32) / mean(0.02)).ln() / 16f64.ln();
        assert!((slope - 2.0 / 3.0).abs() < 0.12, "{slope}");
    }
}
