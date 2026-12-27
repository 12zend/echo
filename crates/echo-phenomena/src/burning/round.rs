//! Flame over a small pool that changes with time, computed in the distance from its axis and the height.
//!
//! Low-Mach flow of a gas whose density follows from the mixture of fuel and air: the gas swells where it
//! burns, the light gas is pushed up, and the sheet between hot gas and cold air rolls up into rings that
//! squeeze the flame. Nothing is given for that; rhythm and shape come out of the equations
//! `ρ Du/Dt = −∇p + μ∇²u + (ρ − ρ∞) g`, `ρ DZ/Dt = ∇·(ρD ∇Z)` and `∇·u = −(1/ρ) Dρ/Dt`.
//!
//! Terms: PH-12-004, PH-12-008

use std::f64::consts::PI;

use rayon::prelude::*;

use super::flame::{GRAIN, NOTHING, SOOT_DENSITY, heat, soot_burning};

/// Diffusion of heat and fuel in air of 300 K, m²/s, its growth with the temperature `T^1.7`, and the
/// Prandtl number.
const SPREAD: f64 = 2.2e-5;
const GROWTH: f64 = 1.7;
const PRANDTL: f64 = 0.7;
/// Density of the air of the place, kg/m³.
pub(super) const AIR: f64 = 1.17;

/// Kind of fuel.
#[derive(Clone, Copy)]
pub(super) struct Fuel {
    /// Mixture fraction of the sheet.
    pub(super) sheet: f64,
    /// Temperature of the vapour as it leaves the fuel, and of the sheet, K.
    pub(super) kelvin: (f64, f64),
    /// Volume share of soot that grows in 20 ms in the best mixture, counted at 300 K.
    pub(super) soot: f64,
}

/// Pool and the box around its flame.
#[derive(Clone, Copy)]
pub(super) struct Region {
    /// Radius and height, m.
    pub(super) size: (f64, f64),
    /// Cells along the radius.
    pub(super) cells: usize,
    /// Radius of the pool, m, and the vapour that leaves it, kg/(m² s).
    pub(super) pool: (f64, f64),
}

/// State of the gas.
pub(super) struct Round {
    h: f64,
    nr: usize,
    ny: usize,
    /// Speed outwards on the outer faces and upwards on the upper faces of the cells, m/s.
    out: Vec<f64>,
    up: Vec<f64>,
    /// Mixture, and soot as the volume share that it would have at 300 K.
    mixture: Vec<f64>,
    soot: Vec<f64>,
    /// Pressure over the density of the air, now and a step ago, m²/s².
    press: [Vec<f64>; 2],
    fuel: Fuel,
    pool: (f64, f64),
    /// Waves of the height, for the pressure.
    waves: Vec<f64>,
}

/// Slope that keeps a profile free of new peaks (van Leer).
fn limited(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else {
        2.0 * a * b / (a + b)
    }
}

/// Gain by the flow `s` in cells per step from the values at two places before, before, at, after, two after.
fn slope(s: f64, q: [f64; 5]) -> f64 {
    let w = 0.5 * (1.0 - s.abs());
    let (a, b, c, d) = (q[1] - q[0], q[2] - q[1], q[3] - q[2], q[4] - q[3]);
    if s > 0.0 {
        s * (b + w * (limited(b, c) - limited(a, b)))
    } else {
        s * (c - w * (limited(c, d) - limited(b, c)))
    }
}

/// Values of a field beyond the edges of the box.
#[derive(Clone, Copy)]
struct Seen<'a> {
    q: &'a [f64],
    nr: usize,
    ny: usize,
    /// Sign of the mirror image across the axis; the images of the outer faces lie one cell further.
    mirror: f64,
    shift: isize,
    /// Value below the floor: that above it times this.
    floor: f64,
    /// The air at the side has the value 0; otherwise it is that of the last cell.
    clean: bool,
}

impl Seen<'_> {
    #[inline]
    fn at(&self, i: isize, j: isize) -> f64 {
        let mut k = 1.0;
        let mut i = i;
        if i < 0 {
            i = -i - 1 - self.shift;
            if i < 0 {
                return 0.0;
            }
            k = self.mirror;
        }
        if i >= self.nr as isize {
            if self.clean {
                return 0.0;
            }
            i = self.nr as isize - 1;
        }
        if j < 0 {
            k *= self.floor;
        }
        k * self.q[j.clamp(0, self.ny as isize - 1) as usize * self.nr + i as usize]
    }

    #[inline]
    fn around(&self, i: isize, j: isize) -> ([f64; 5], [f64; 5]) {
        (
            std::array::from_fn(|k| self.at(i + k as isize - 2, j)),
            std::array::from_fn(|k| self.at(i, j + k as isize - 2)),
        )
    }
}

impl Round {
    pub(super) fn new(b: &Region, fuel: Fuel) -> Self {
        let h = b.size.0 / b.cells as f64;
        let (nr, ny) = (b.cells, (b.size.1 / h).round() as usize);
        let n = nr * ny;
        let norm = (2.0 / ny as f64).sqrt();
        let waves = (0..ny * ny)
            .map(|i| {
                let (j, k) = ((i % ny) as f64, (i / ny) as f64);
                norm * ((j + 0.5) * (k + 0.5) * PI / ny as f64).cos()
            })
            .collect();
        let none = vec![0.0; n];
        Self {
            h,
            nr,
            ny,
            out: none.clone(),
            up: none.clone(),
            mixture: none.clone(),
            soot: none.clone(),
            press: [none.clone(), none],
            fuel,
            pool: b.pool,
            waves,
        }
    }

    /// Temperature against that of the air.
    fn hot(&self, z: f64) -> f64 {
        heat(z, self.fuel.sheet, self.fuel.kelvin.0, self.fuel.kelvin.1) / 300.0
    }

    /// Kilograms of fuel that are in the gas.
    #[cfg(test)]
    fn held(&self) -> f64 {
        (0..self.nr * self.ny)
            .map(|i| {
                let v = PI * self.h.powi(3) * (2 * (i % self.nr) + 1) as f64;
                AIR / self.hot(self.mixture[i]) * v * self.mixture[i]
            })
            .sum()
    }

    /// Runs for `duration`, s.
    pub(super) fn run(&mut self, duration: f64) {
        let mut t = 0.0;
        while t < duration {
            let fast = self
                .up
                .iter()
                .zip(&self.out)
                .map(|(a, b)| a.abs() + b.abs())
                .fold(0.1, f64::max);
            let widest = SPREAD * (self.fuel.kelvin.1 / 300.0).powf(GROWTH);
            let dt = (0.45 * self.h / fast)
                .min(0.2 * self.h * self.h / widest)
                .min(duration - t);
            self.step(dt);
            t += dt;
        }
    }

    fn step(&mut self, dt: f64) {
        let (nr, ny, h) = (self.nr, self.ny, self.h);
        let c = dt / h;
        let Fuel {
            sheet: zs,
            soot: most,
            ..
        } = self.fuel;
        let seen = |q, mirror, shift, floor, clean| Seen {
            q,
            nr,
            ny,
            mirror,
            shift,
            floor,
            clean,
        };
        let mix = seen(&self.mixture, 1.0, 0, 1.0, true);
        let soot = seen(&self.soot, 1.0, 0, 1.0, true);
        let out = seen(&self.out, -1.0, 1, -1.0, false);
        let up = seen(&self.up, 1.0, 0, 0.0, false);
        let feed = self.pool.1 / (AIR * h);
        let wet = self.pool.0 / h;
        // Mixture, soot and the swelling of the gas.
        let cells: Vec<[f64; 3]> = (0..nr * ny)
            .into_par_iter()
            .with_min_len(nr * 8)
            .map(|k| {
                let (i, j) = ((k % nr) as isize, (k / nr) as isize);
                let mid = i as f64 + 0.5;
                let (side, along) = mix.around(i, j);
                let z = side[2];
                let u = 0.5 * (out.at(i, j) + if i == 0 { 0.0 } else { out.at(i - 1, j) });
                let w = 0.5 * (up.at(i, j) + if j == 0 { 0.0 } else { up.at(i, j - 1) });
                // Diffusion with ρD between the cells.
                let a = self.hot(z);
                let rd = |other: f64| {
                    SPREAD * (0.5 * (a + self.hot(other))).powf(GROWTH - 1.0) * (other - z)
                        / (h * h)
                };
                let mut gain = (rd(side[3]) * (i + 1) as f64 + rd(side[1]) * i as f64) / mid
                    + rd(along[1])
                    + if j + 1 < ny as isize {
                        rd(along[3])
                    } else {
                        0.0
                    };
                let share = if j == 0 {
                    (wet - i as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                gain += feed * share * (1.0 - z);
                gain *= a;
                // Volume of the vapour that comes in, and of the gas that warms.
                let swell = if z <= zs {
                    (self.fuel.kelvin.1 / 300.0 - 1.0) / zs
                } else {
                    (self.fuel.kelvin.0 - self.fuel.kelvin.1) / 300.0 / (1.0 - zs)
                };
                let grow = gain * swell / a + feed * share * a;
                let new = z - slope(u * c, side) - slope(w * c, along) + dt * gain;
                let new = new.clamp(0.0, 0.98);
                let (side, along) = soot.around(i, j);
                let mut s = side[2] - slope(u * c, side) - slope(w * c, along);
                let x = new / zs - 1.0;
                if x > 0.0 {
                    // Grows in rich gas, best at twice the mixture of the sheet.
                    s += dt / 0.02 * most * 4.0 * x / (1.0 + x).powi(2);
                } else {
                    let rate = 6.0 * soot_burning(300.0 * a, 0.2095 * -x) / (SOOT_DENSITY * GRAIN);
                    s *= (-rate * dt).exp();
                }
                [new, s.max(0.0), grow]
            })
            .collect();
        // Speed: carried by itself, viscosity and lift, and the part of the pressure that the light gas
        // feels more than the constant part that `press` solves for (Dodd & Ferrante 2014).
        let stiff = self.fuel.kelvin.1 / 300.0;
        let ahead: Vec<f64> = self.press[0]
            .iter()
            .zip(&self.press[1])
            .map(|(a, b)| 2.0 * a - b)
            .collect();
        let hot: Vec<f64> = cells.iter().map(|c| self.hot(c[0])).collect();
        let nu = SPREAD * PRANDTL;
        let speeds: Vec<[f64; 2]> = (0..nr * ny)
            .into_par_iter()
            .with_min_len(nr * 8)
            .map(|k| {
                let (i, j) = ((k % nr) as isize, (k / nr) as isize);
                let get = |q: &[f64], i: isize, j: isize, no: f64| {
                    if i < nr as isize && j < ny as isize {
                        q[j as usize * nr + i as usize]
                    } else {
                        no
                    }
                };
                // Outwards, on the face at r = (i + 1) h.
                let rf = (i + 1) as f64;
                let (side, along) = out.around(i, j);
                let u = side[2];
                let w =
                    0.25 * (up.at(i, j) + up.at(i + 1, j) + up.at(i, j - 1) + up.at(i + 1, j - 1));
                let a = 0.5 * (hot[k] + get(&hot, i + 1, j, 1.0));
                let bend = side[1] + side[3] + along[1] + along[3] - 4.0 * u
                    + (side[3] - side[1]) / (2.0 * rf)
                    - u / (rf * rf);
                let push = (a - stiff) * (get(&ahead, i + 1, j, -ahead[k]) - ahead[k]) / h;
                let new = u - slope(u * c, side) - slope(w * c, along)
                    + dt * (nu * a.powf(GROWTH) * bend / (h * h) - push);
                // Upwards, on the face at y = (j + 1) h.
                let rm = i as f64 + 0.5;
                let (side, along) = up.around(i, j);
                let u = side[2];
                let near = |i: isize, j: isize| if i < 0 { 0.0 } else { out.at(i, j) };
                let w = 0.25 * (near(i, j) + near(i - 1, j) + near(i, j + 1) + near(i - 1, j + 1));
                let a = 0.5 * (hot[k] + get(&hot, i, j + 1, hot[k]));
                let bend = side[1] + side[3] + along[1] + along[3] - 4.0 * u
                    + (side[3] - side[1]) / (2.0 * rm);
                let push = (a - stiff) * (get(&ahead, i, j + 1, -ahead[k]) - ahead[k]) / h;
                let rise = u - slope(w * c, side) - slope(u * c, along)
                    + dt * (nu * a.powf(GROWTH) * bend / (h * h) - push + 9.81 * (a - 1.0));
                [new, rise]
            })
            .collect();
        for (k, c) in cells.iter().enumerate() {
            (self.mixture[k], self.soot[k]) = (c[0], c[1]);
            [self.out[k], self.up[k]] = speeds[k];
        }
        self.level(dt * stiff, &cells);
    }

    /// Makes the divergence that of the swelling gas. The pressure is that of the room at the side and above.
    fn level(&mut self, dt: f64, cells: &[[f64; 3]]) {
        let (nr, ny, h) = (self.nr, self.ny, self.h);
        let source: Vec<f64> = (0..nr * ny)
            .map(|k| {
                let (i, j) = (k % nr, k / nr);
                let mid = i as f64 + 0.5;
                let left = if i == 0 {
                    0.0
                } else {
                    self.out[k - 1] * i as f64
                };
                let low = if j == 0 { 0.0 } else { self.up[k - nr] };
                let spread = (self.out[k] * (i + 1) as f64 - left) / mid + self.up[k] - low;
                (spread / h - cells[k][2]) / dt
            })
            .collect();
        let waves = &self.waves;
        let mut modes = vec![0.0; nr * ny];
        modes
            .par_chunks_mut(nr)
            .enumerate()
            .with_min_len(8)
            .for_each(|(m, row)| {
                for j in 0..ny {
                    let w = waves[m * ny + j];
                    row.iter_mut()
                        .zip(&source[j * nr..])
                        .for_each(|(r, s)| *r += w * s);
                }
                let stiff = 2.0 - 2.0 * ((m as f64 + 0.5) * PI / ny as f64).cos();
                let mut c = vec![0.0; nr];
                let (mut pc, mut pd) = (0.0, 0.0);
                for i in 0..nr {
                    let mid = i as f64 + 0.5;
                    let (a, b) = (i as f64 / mid, (i + 1) as f64 / mid);
                    // At the outer face the pressure is zero half a cell away.
                    let side = if i + 1 == nr { 2.0 * b } else { b };
                    let w = -(a + side + stiff) - a * pc;
                    pc = b / w;
                    pd = (row[i] * h * h - a * pd) / w;
                    (c[i], row[i]) = (pc, pd);
                }
                for i in (0..nr - 1).rev() {
                    row[i] -= c[i] * row[i + 1];
                }
            });
        let mut p = vec![0.0; nr * ny];
        p.par_chunks_mut(nr)
            .enumerate()
            .with_min_len(8)
            .for_each(|(j, row)| {
                for m in 0..ny {
                    let w = waves[m * ny + j];
                    row.iter_mut()
                        .zip(&modes[m * nr..])
                        .for_each(|(r, s)| *r += w * s);
                }
            });
        for k in 0..nr * ny {
            let right = if k % nr + 1 < nr { p[k + 1] } else { -p[k] };
            let high = if k + nr < nr * ny { p[k + nr] } else { -p[k] };
            self.out[k] -= dt * (right - p[k]) / h;
            self.up[k] -= dt * (high - p[k]) / h;
        }
        self.press.swap(0, 1);
        self.press[0] = p;
    }

    /// Soot, temperature and blue light at the distance `r` from the axis and the height `y`. The light is 1
    /// where the sheet is as steep as `1/steep` metres for the mixture of the sheet.
    pub(super) fn at(&self, r: f64, y: f64, steep: f64) -> [f64; 3] {
        let (a, b) = (r / self.h - 0.5, y / self.h - 0.5);
        if a >= (self.nr - 2) as f64 || b >= (self.ny - 2) as f64 || y < 0.0 {
            return NOTHING;
        }
        let (a, b) = (a.max(0.0), b.max(0.0));
        let (i, j) = (a as usize, b as usize);
        let (a, b) = (a - i as f64, b - j as f64);
        let k = j * self.nr + i;
        let mix = |q: &[f64]| {
            (1.0 - b) * ((1.0 - a) * q[k] + a * q[k + 1])
                + b * ((1.0 - a) * q[k + self.nr] + a * q[k + self.nr + 1])
        };
        let zs = self.fuel.sheet;
        let z = mix(&self.mixture);
        let q = &self.mixture;
        let side = (q[k + 1] - q[k] + q[k + self.nr + 1] - q[k + self.nr]) * 0.5 / self.h;
        let along = (q[k + self.nr] - q[k] + q[k + self.nr + 1] - q[k + 1]) * 0.5 / self.h;
        let g = ((-0.5 * ((z / zs - 1.0) / 0.25).powi(2)).exp() - 0.01).max(0.0);
        let thin = (side * side + along * along) * (steep / zs).powi(2);
        [
            mix(&self.soot) / self.hot(z),
            300.0 * self.hot(z),
            g * thin.min(1.0),
        ]
    }

    /// Height up to which the axis is richer than the sheet, m.
    #[cfg(test)]
    pub(super) fn tall(&self) -> f64 {
        let rich = |j: &usize| self.mixture[j * self.nr] > self.fuel.sheet;
        (0..self.ny).take_while(rich).count() as f64 * self.h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FUEL: Fuel = Fuel {
        sheet: 0.062,
        kelvin: (450.0, 1850.0),
        soot: 1e-6,
    };

    /// The gas flows apart exactly where it swells, and the vapour that the pool gives off is in the box
    /// while none has left it.
    #[test]
    fn keeps_volume_and_fuel() {
        let pool = (0.0125, 0.014);
        let b = Region {
            size: (0.05, 0.15),
            cells: 40,
            pool,
        };
        let mut f = Round::new(&b, FUEL);
        f.run(0.06);
        let given = PI * pool.0 * pool.0 * pool.1 * 0.06;
        assert!(
            (f.held() / given - 1.0).abs() < 0.12,
            "{} {given}",
            f.held()
        );
        // Far from the flame nothing swells.
        let fast = f.up.iter().copied().fold(0.0, f64::max);
        for j in 1..f.ny {
            for i in 30..f.nr {
                let k = j * f.nr + i;
                let mid = i as f64 + 0.5;
                let gain = (f.out[k] * (i + 1) as f64 - f.out[k - 1] * i as f64) / mid + f.up[k]
                    - f.up[k - f.nr];
                assert!(gain.abs() < 1e-6 * fast, "{gain} {fast}");
            }
        }
    }

    /// No gas is faster than in free rise with the lift of the hottest gas, `√(2 g (T/T∞ − 1) y)`, and it
    /// comes near to it.
    #[test]
    fn rises_as_light_gas_does() {
        let b = Region {
            size: (0.05, 0.15),
            cells: 30,
            pool: (0.0125, 0.014),
        };
        let mut f = Round::new(&b, FUEL);
        f.run(0.3);
        for y in [0.04, 0.08] {
            let free = (2.0f64 * 9.81 * (1850.0 / 300.0 - 1.0) * y).sqrt();
            let u = f.up[(y / f.h) as usize * f.nr];
            assert!(u < free && u > 0.35 * free, "{u} {free}");
        }
    }
}
