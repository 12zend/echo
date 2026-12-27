//! Flame of rising gas that changes with time, computed in the distance from its axis and the height.
//!
//! The gas moves as an incompressible fluid with the lift of its heat, like the gas of the campfire
//! (`gas.rs`), but round about the axis, so that a second of a small flame takes a moment to compute.
//! An uneven supply grows into bulges that run up the flame. Rings that grow without any push, as in wide
//! flames, are not found: the lift is that of small differences of density.
//!
//! Terms: PH-12-004, PH-12-008, PH-05-029

use std::f64::consts::PI;

use super::flame::{GRAIN, NOTHING, SOOT_DENSITY, heat, soot_burning};

/// Kind of fuel gas.
#[derive(Clone, Copy)]
pub(super) struct Fuel {
    /// Mixture fraction of the sheet.
    pub(super) sheet: f64,
    /// Heat of a kilogram, J.
    pub(super) heat: f64,
    /// Temperature of the gas as it leaves the fuel, and of the sheet, K.
    pub(super) kelvin: (f64, f64),
    /// Volume share of soot that grows in 20 ms in the best mixture.
    pub(super) soot: f64,
}

/// Box around the flame and the diffusion in it.
#[derive(Clone, Copy)]
pub(super) struct Region {
    /// Radius and height, m.
    pub(super) size: (f64, f64),
    /// Cells along the radius.
    pub(super) cells: usize,
    /// Viscosity and diffusion of the hot gas, m²/s.
    pub(super) spread: f64,
}

/// State of the gas.
pub(super) struct Round {
    h: f64,
    nr: usize,
    ny: usize,
    /// Speed outwards on the outer faces and upwards on the upper faces of the cells, m/s.
    out: Vec<f64>,
    up: Vec<f64>,
    /// Mixture and volume share of soot.
    mixture: Vec<f64>,
    soot: Vec<f64>,
    fuel: Fuel,
    spread: f64,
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
        Self {
            h,
            nr,
            ny,
            out: vec![0.0; n],
            up: vec![0.0; n],
            mixture: vec![0.0; n],
            soot: vec![0.0; n],
            fuel,
            spread: b.spread,
            waves,
        }
    }

    /// Kilograms of fuel that are in the gas, counted with the density of air.
    #[cfg(test)]
    fn held(&self) -> f64 {
        (0..self.nr * self.ny)
            .map(|i| 1.17 * self.volume(i % self.nr) * self.mixture[i])
            .sum()
    }

    fn volume(&self, i: usize) -> f64 {
        PI * self.h.powi(3) * (2 * i + 1) as f64
    }

    /// Carries and spreads a quantity of the cells.
    fn carry(&self, q: &[f64], dt: f64, spread: f64) -> Vec<f64> {
        let (nr, ny, h) = (self.nr, self.ny, self.h);
        let at = |i: isize, j: isize| -> f64 {
            // Air comes in from the side and leaves above; nothing passes the axis and the ground.
            if i >= nr as isize {
                0.0
            } else {
                q[j.clamp(0, ny as isize - 1) as usize * nr + i.max(-i - 1) as usize]
            }
        };
        let face = |u: f64, a: f64, b: f64, c: f64, d: f64| -> f64 {
            // Values before, at, after and beyond the face.
            let w = 0.5 * (1.0 - u.abs() * dt / h);
            if u > 0.0 {
                u * (b + w * limited(b - a, c - b))
            } else {
                u * (c - w * limited(d - c, c - b))
            }
        };
        let mut new = q.to_vec();
        for j in 0..ny {
            for i in 0..nr {
                let (x, y) = (i as isize, j as isize);
                let k = j * nr + i;
                let (r0, r1) = (i as f64, (i + 1) as f64);
                let mid = r0 + 0.5;
                // Outer face.
                let f = face(
                    self.out[k],
                    at(x - 1, y),
                    at(x, y),
                    at(x + 1, y),
                    at(x + 2, y),
                ) - spread * (at(x + 1, y) - at(x, y)) / h;
                new[k] -= dt / h * f * r1 / mid;
                if i + 1 < nr {
                    new[k + 1] += dt / h * f * r1 / (mid + 1.0);
                }
                // Upper face.
                let f = face(
                    self.up[k],
                    at(x, y - 1),
                    at(x, y),
                    at(x, y + 1),
                    at(x, y + 2),
                ) - if j + 1 < ny {
                    spread * (at(x, y + 1) - at(x, y)) / h
                } else {
                    0.0
                };
                new[k] -= dt / h * f;
                if j + 1 < ny {
                    new[k + nr] += dt / h * f;
                }
            }
        }
        new
    }

    /// Runs for `duration`. `supply(r, y, t)` is the fuel gas, in shares of the air of the place per second.
    pub(super) fn run(&mut self, duration: f64, supply: impl Fn(f64, f64, f64) -> f64) {
        let (nr, ny, h) = (self.nr, self.ny, self.h);
        let Fuel {
            sheet: zs,
            kelvin: (cold, peak),
            soot: most,
            ..
        } = self.fuel;
        let mut t = 0.0;
        while t < duration {
            let fast = self
                .up
                .iter()
                .zip(&self.out)
                .map(|(a, b)| a.abs() + b.abs())
                .fold(0.1, f64::max);
            let dt = (0.4 * h / fast)
                .min(0.12 * h * h / self.spread)
                .min(2e-3)
                .min(duration - t);
            // Fuel and soot.
            self.mixture = self.carry(&self.mixture, dt, self.spread);
            self.soot = self.carry(&self.soot, dt, 0.0);
            for k in 0..nr * ny {
                let (r, y) = ((k % nr) as f64 * h + 0.5 * h, (k / nr) as f64 * h + 0.5 * h);
                let z = (self.mixture[k] + dt * supply(r, y, t)).clamp(0.0, 0.95);
                self.mixture[k] = z;
                let x = z / zs - 1.0;
                if x > 0.0 {
                    self.soot[k] += dt / 0.02 * most * (4.0 * x * (1.0 - x)).max(0.0);
                } else {
                    let rate = 3.0 * 2.0 * soot_burning(heat(z, zs, cold, peak), 0.2095 * -x)
                        / (SOOT_DENSITY * GRAIN);
                    self.soot[k] *= (-rate * dt).exp();
                }
            }
            // Speed: carried by itself (first order), viscosity and lift.
            let (u, v) = (self.out.clone(), self.up.clone());
            let get = |q: &[f64], i: isize, j: isize, odd: bool| -> f64 {
                if j < 0 {
                    return if odd {
                        0.0
                    } else {
                        q[i.clamp(0, nr as isize - 1) as usize]
                    };
                }
                q[j.min(ny as isize - 1) as usize * nr + i.clamp(0, nr as isize - 1) as usize]
            };
            // Gain by the flow `s` from the values at two places before, before, at, after and two after.
            let slope = |s: f64, q: [f64; 5]| {
                let w = 0.5 * (1.0 - s.abs() * dt / h);
                let (a, b, c, d) = (q[1] - q[0], q[2] - q[1], q[3] - q[2], q[4] - q[3]);
                if s > 0.0 {
                    s / h * (b + w * (limited(b, c) - limited(a, b)))
                } else {
                    s / h * (c - w * (limited(c, d) - limited(b, c)))
                }
            };
            for j in 0..ny {
                for i in 0..nr {
                    let k = j * nr + i;
                    let (x, y) = (i as isize, j as isize);
                    // Outwards, on the face at r = (i + 1) h.
                    let rf = (i + 1) as f64 * h;
                    let c = u[k];
                    let left = if i == 0 { 0.0 } else { u[k - 1] };
                    let right = get(&u, x + 1, y, false);
                    let far = match i {
                        0 => -u[k + 1],
                        1 => 0.0,
                        _ => u[k - 2],
                    };
                    let (low, high) = (get(&u, x, y - 1, false), get(&u, x, y + 1, false));
                    let w = 0.25
                        * (get(&v, x, y, true)
                            + get(&v, x + 1, y, true)
                            + get(&v, x, y - 1, true)
                            + get(&v, x + 1, y - 1, true));
                    let bend = (left + right + low + high - 4.0 * c) / (h * h)
                        + (right - left) / (2.0 * h * rf)
                        - c / (rf * rf);
                    self.out[k] = c + dt
                        * (self.spread * bend
                            - slope(c, [far, left, c, right, get(&u, x + 2, y, false)])
                            - slope(
                                w,
                                [
                                    get(&u, x, y - 2, false),
                                    low,
                                    c,
                                    high,
                                    get(&u, x, y + 2, false),
                                ],
                            ));
                    // Upwards, on the face at y = (j + 1) h.
                    let rm = (i as f64 + 0.5) * h;
                    let c = v[k];
                    let left = if i == 0 { c } else { v[k - 1] };
                    let right = get(&v, x + 1, y, true);
                    let far = match i {
                        0 => v[k + 1],
                        1 => v[k - 1],
                        _ => v[k - 2],
                    };
                    let (low, high) = (get(&v, x, y - 1, true), get(&v, x, y + 1, true));
                    let side = |i: isize, j: isize| if i < 0 { 0.0 } else { get(&u, i, j, false) };
                    let w =
                        0.25 * (side(x, y) + side(x - 1, y) + side(x, y + 1) + side(x - 1, y + 1));
                    let bend = (left + right + low + high - 4.0 * c) / (h * h)
                        + (right - left) / (2.0 * h * rm);
                    let next = if j + 1 < ny {
                        self.mixture[k + nr]
                    } else {
                        self.mixture[k]
                    };
                    let warm = heat(0.5 * (self.mixture[k] + next), zs, cold, peak);
                    self.up[k] = c + dt
                        * (self.spread * bend + 9.81 * (warm / 300.0 - 1.0)
                            - slope(w, [far, left, c, right, get(&v, x + 2, y, true)])
                            - slope(
                                c,
                                [
                                    get(&v, x, y - 2, true),
                                    low,
                                    c,
                                    high,
                                    get(&v, x, y + 2, true),
                                ],
                            ));
                }
            }
            self.press(dt);
            t += dt;
        }
    }

    /// Takes away the divergence. The pressure is that of the room at the side and at the top.
    fn press(&mut self, dt: f64) {
        let (nr, ny, h) = (self.nr, self.ny, self.h);
        let mut source = vec![0.0; nr * ny];
        for j in 0..ny {
            for i in 0..nr {
                let k = j * nr + i;
                let mid = i as f64 + 0.5;
                let left = if i == 0 {
                    0.0
                } else {
                    self.out[k - 1] * i as f64
                };
                let low = if j == 0 { 0.0 } else { self.up[k - nr] };
                source[k] =
                    ((self.out[k] * (i + 1) as f64 - left) / mid + self.up[k] - low) / h / dt;
            }
        }
        let mut p = vec![0.0; nr * ny];
        let (mut row, mut c, mut d) = (vec![0.0; nr], vec![0.0; nr], vec![0.0; nr]);
        for m in 0..ny {
            row.fill(0.0);
            for j in 0..ny {
                let w = self.waves[m * ny + j];
                for i in 0..nr {
                    row[i] += w * source[j * nr + i];
                }
            }
            let stiff = 2.0 - 2.0 * ((m as f64 + 0.5) * PI / ny as f64).cos();
            for i in 0..nr {
                let mid = i as f64 + 0.5;
                let (a, b) = (i as f64 / mid, (i + 1) as f64 / mid);
                // At the outer face the pressure is zero half a cell away.
                let side = if i + 1 == nr { 2.0 * b } else { b };
                let (pc, pd) = if i == 0 {
                    (0.0, 0.0)
                } else {
                    (c[i - 1], d[i - 1])
                };
                let w = -(a + side + stiff) - a * pc;
                c[i] = b / w;
                d[i] = (row[i] * h * h - a * pd) / w;
            }
            for i in (0..nr).rev() {
                row[i] = d[i] - if i + 1 < nr { c[i] * row[i + 1] } else { 0.0 };
            }
            for j in 0..ny {
                let w = self.waves[m * ny + j];
                for i in 0..nr {
                    p[j * nr + i] += w * row[i];
                }
            }
        }
        for j in 0..ny {
            for i in 0..nr {
                let k = j * nr + i;
                let right = if i + 1 < nr { p[k + 1] } else { -p[k] };
                let high = if j + 1 < ny { p[k + nr] } else { -p[k] };
                self.out[k] -= dt * (right - p[k]) / h;
                self.up[k] -= dt * (high - p[k]) / h;
            }
        }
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
            mix(&self.soot),
            heat(z, zs, self.fuel.kelvin.0, self.fuel.kelvin.1),
            g * thin.min(1.0),
        ]
    }
}

/// Fuel supply in shares per second that gives `watts` when it is spread over `volume` (m³).
pub(super) fn supply(watts: f64, fuel: &Fuel, volume: f64) -> f64 {
    watts / fuel.heat / 1.17 / volume
}

#[cfg(test)]
mod tests {
    use super::*;

    const GAS: Fuel = Fuel {
        sheet: 0.14,
        heat: 15e6,
        kelvin: (700.0, 1700.0),
        soot: 1e-6,
    };

    /// The flow has no sources, and all the fuel that is supplied stays in the box while none reaches its
    /// edge.
    #[test]
    fn keeps_volume_and_fuel() {
        let b = Region {
            size: (0.03, 0.09),
            cells: 24,
            spread: 1e-4,
        };
        let mut f = Round::new(&b, GAS);
        let volume = PI * 0.005f64.powi(2) * 0.005;
        let rate = supply(80.0, &GAS, volume);
        f.run(
            0.05,
            |r, y, _| if r < 0.005 && y < 0.005 { rate } else { 0.0 },
        );
        assert!(
            (f.held() / (80.0 / 15e6 * 0.05) - 1.0).abs() < 0.02,
            "{}",
            f.held()
        );
        let fast = f.up.iter().copied().fold(0.0, f64::max);
        for j in 1..f.ny {
            for i in 1..f.nr {
                let k = j * f.nr + i;
                let mid = i as f64 + 0.5;
                let gain = (f.out[k] * (i + 1) as f64 - f.out[k - 1] * i as f64) / mid + f.up[k]
                    - f.up[k - f.nr];
                assert!(gain.abs() < 1e-9 * fast, "{gain}");
            }
        }
    }

    /// In a steady flame the same fuel passes every height, and no gas is faster than in free rise with the
    /// lift of the hottest gas.
    #[test]
    fn steady_flame_passes_its_fuel_on() {
        let b = Region {
            size: (0.03, 0.09),
            cells: 24,
            spread: 1e-4,
        };
        let mut f = Round::new(&b, GAS);
        let a = 0.005;
        let rate = supply(80.0, &GAS, PI * a * a * a);
        f.run(0.6, |r, y, _| if r < a && y < a { rate } else { 0.0 });
        for y in [0.02, 0.04, 0.07] {
            let j = (y / f.h) as usize;
            let passed: f64 = (0..f.nr)
                .map(|i| {
                    let k = j * f.nr + i;
                    let mean = 0.5 * (f.mixture[k] + f.mixture[k + f.nr]);
                    1.17 * f.volume(i) / f.h * f.up[k] * mean
                })
                .sum();
            assert!((passed / (80.0 / 15e6) - 1.0).abs() < 0.04, "{passed}");
            let free = (2.0 * 9.81 * (1700.0 / 300.0 - 1.0) * y).sqrt();
            let fast = f.up[j * f.nr];
            assert!(fast < free && fast > 0.4 * free, "{fast} {free}");
        }
    }
}
