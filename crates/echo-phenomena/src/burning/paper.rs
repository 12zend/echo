//! Sheet of paper that smoulders from one edge.
//!
//! Terms: PH-12-012, PH-12-024, PH-12-025

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

use echo_atmos::air::{Place, Source};
use echo_chem::fire_dynamics::{arrhenius_rate, ash_mass};
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, Quantity, SpectralRadiance};
use echo_light::integrator::Material;
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_optmat::emission::planck::spectral_radiance;
use rayon::prelude::*;

use super::flame::{black, blow, evening, text};
use crate::air::{PALE, Setup, smoke};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::glaze;
use crate::{Cx, Parts, flat, rgb};

/// Weight of the paper, kg/m².
const PAPER: f64 = 0.08;
/// How well heat runs ahead in the sheet and in the air on its two faces, m²/s: `(k h + 2 k_a δ)/(ρ c h)`
/// with 1 mm of air that takes part (estimate, unverified).
const AHEAD: f64 = 1.0e-6;
/// Time in which the glowing char burns away, s (unverified).
const AFTER: f64 = 4.0;

/// Temperature `s` seconds after the front has passed (negative: before) for a front of the speed `speed`.
fn warmth(s: f64, speed: f64, peak: f64) -> f64 {
    if s < 0.0 {
        293.0 + (peak - 293.0) * (speed * speed / AHEAD * s).exp()
    } else {
        // The heat of the char keeps it hot until it is used up.
        293.0 + (peak - 293.0) * (-(s / AFTER).powf(1.5)).exp()
    }
}

/// Share of a kind of fibre (frequency, energy) that has turned to char and gas, `s` seconds after the front has passed: a table
/// from `-first` on with the step `ds`.
fn pyrolysis(
    (often, energy): (f64, f64),
    speed: f64,
    peak: f64,
    first: f64,
    ds: f64,
    n: usize,
) -> Result<Vec<f64>, String> {
    let mut left = 1.0f64;
    (0..n)
        .map(|i| {
            let t = warmth(-first + ds * i as f64, speed, peak);
            let k = arrhenius_rate(often, Quantity::new(energy), Quantity::new(t)).map_err(text)?;
            left *= (-k.value() * ds).exp();
            Ok(1.0 - left)
        })
        .collect()
}

/// Times at which a front that starts on the left edge reaches the nodes of a grid: the shortest way with
/// the local speed (Dijkstra with the 16 nearest directions).
fn arrivals(
    (nx, nz): (usize, usize),
    h: f64,
    start: impl Fn(usize) -> f64,
    speed: impl Fn(usize, usize) -> f64 + Sync,
) -> Vec<f64> {
    let slow: Vec<f64> = (0..nx * nz)
        .into_par_iter()
        .map(|i| 1.0 / speed(i % nx, i / nx))
        .collect();
    let mut t = vec![f64::INFINITY; nx * nz];
    let mut queue = BinaryHeap::new();
    let key = |t: f64| (t * 1e6) as u64;
    for j in 0..nz {
        t[j * nx] = start(j);
        queue.push(Reverse((key(t[j * nx]), j * nx)));
    }
    let mut near = Vec::new();
    for (a, b) in [(1i64, 0i64), (1, 1), (2, 1), (1, 2)] {
        for (a, b) in [(a, b), (-b, a), (-a, -b), (b, -a)] {
            near.push((a, b, h * ((a * a + b * b) as f64).sqrt()));
        }
    }
    while let Some(Reverse((k, i))) = queue.pop() {
        if k > key(t[i]) {
            continue;
        }
        let (x, z) = ((i % nx) as i64, (i / nx) as i64);
        for &(a, b, d) in &near {
            let (p, q) = (x + a, z + b);
            if p < 0 || q < 0 || p >= nx as i64 || q >= nz as i64 {
                continue;
            }
            let j = q as usize * nx + p as usize;
            let new = t[i] + 0.5 * (slow[i] + slow[j]) * d;
            if new < t[j] {
                t[j] = new;
                queue.push(Reverse((key(new), j)));
            }
        }
    }
    t
}

/// Fibres that turn to char: frequency (1/s) and energy (J/mol). The easy part (hemicellulose; Miller &
/// Bellan 1997, unverified) goes before the cellulose (Antal & Várhegyi 1995, unverified), so a tan band
/// runs ahead of the char.
const EASY: (f64, f64) = (2.1e16, 186.7e3);
const FIRM: (f64, f64) = (7e13, 198e3);

/// Temperatures whose light is mixed for the glow, K.
const LIGHTS: [f64; 3] = [800.0, 980.0, 1200.0];

/// Shares of the light of the black bodies [`LIGHTS`] that together equal the spectrum `own` (of the
/// wavelength in nm) at 600 and 680 nm.
fn mixed(light: &[Spectrum; 3], own: impl Fn(f64) -> f64) -> [f64; 3] {
    let at = |k: usize, nm: f64| light[k].eval(Length::new(nm * 1e-9));
    let (a, b) = (own(600.0), own(680.0));
    let mut out = [0.0; 3];
    for k in 0..2 {
        let (p, q, r, s) = (
            at(k, 600.0),
            at(k + 1, 600.0),
            at(k, 680.0),
            at(k + 1, 680.0),
        );
        let det = p * s - q * r;
        let (x, y) = ((a * s - q * b) / det, (p * b - a * r) / det);
        if x >= 0.0 && y >= 0.0 {
            (out[k], out[k + 1]) = (x, y);
            return out;
        }
    }
    // Cooler or hotter than all of them.
    let k = if b < at(0, 680.0) { 0 } else { 2 };
    out[k] = b / at(k, 680.0);
    out
}

/// Image over the sheet for its triangles, whose points lie in rows of `nx`.
fn image(
    triangles: &[[u32; 3]],
    (nx, nz): (usize, usize),
    texels: Vec<[f32; 4]>,
    size: (usize, usize),
    basis: [Spectrum; 3],
) -> Result<SpectralMap, String> {
    let uvs = triangles
        .iter()
        .map(|t| {
            t.map(|i| {
                let (x, z) = (i as usize % nx, i as usize / nx);
                [x as f32 / (nx - 1) as f32, z as f32 / (nz - 1) as f32]
            })
        })
        .collect();
    Ok(SpectralMap {
        placement: Placement {
            image: Arc::new(Image::new(size.0, size.1, texels).ok_or("像の大きさ")?),
            uvs: Arc::new(uvs),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        },
        basis: Arc::new(basis),
    })
}

/// Half sides of the sheet and the step of its grid, m.
const HALF: (f64, f64) = (0.075, 0.05);
const STEP: f64 = 2.5e-4;
/// Texels per step.
const FINE: usize = 2;

/// History of every place of the sheet. Places are in steps of the grid from the corner at the left.
struct Course {
    nx: usize,
    nz: usize,
    seed: u64,
    time: f64,
    speed: f64,
    peak: f64,
    arrive: Vec<f64>,
}

impl Course {
    /// Seconds since the front passed.
    fn since(&self, x: f64, z: f64) -> f64 {
        let x = x.clamp(0.0, (self.nx - 1) as f64 - 1e-6);
        let z = z.clamp(0.0, (self.nz - 1) as f64 - 1e-6);
        let (i, j) = (x as usize, z as usize);
        let (u, w) = (x - i as f64, z - j as f64);
        let q = |i: usize, j: usize| self.arrive[j * self.nx + i];
        self.time
            - (1.0 - w) * ((1.0 - u) * q(i, j) + u * q(i + 1, j))
            - w * ((1.0 - u) * q(i, j + 1) + u * q(i + 1, j + 1))
    }

    /// Temperature. Air reaches the char unevenly: brighter and darker spots along the front.
    fn heat(&self, x: f64, z: f64) -> f64 {
        let p = v(x * STEP * 800.0, 0.7 * self.time, z * STEP * 800.0);
        let q = noise(self.seed + 4, p, 3);
        293.0 + (warmth(self.since(x, z), self.speed, self.peak) - 293.0) * (1.0 + 0.08 * q)
    }

    /// How firmly the ash still holds: it falls off in flakes the longer ago the front passed. Below zero
    /// there is a hole; thin cracks run through what is left.
    fn hold(&self, x: f64, z: f64) -> f64 {
        let s = self.since(x, z);
        if s < 5.0 {
            return 1.0;
        }
        let p = v(x * STEP, 0.0, z * STEP);
        let age = ((s - 5.0) / 55.0).clamp(0.0, 1.0);
        let flake = noise(self.seed + 9, p * 95.0, 4) + 0.62 - 1.25 * age.powf(0.7);
        let crack = 1.6 * noise(self.seed + 10, p * 150.0, 3).abs() - 0.10 * (3.0 * age).min(1.0);
        flake.min(crack)
    }

    /// Point of the sheet. It lies a little wavy; behind the front it shrinks, wrinkles and curls up at its
    /// new edges (shape by noise). `char` is the share that has turned to char.
    fn place(&self, i: usize, j: usize, char: f64) -> V {
        let (a, b) = HALF;
        let (x, z) = (i as f64 * STEP - a, j as f64 * STEP - b);
        let n = |f: f64, k: u64, o: u32| noise(self.seed + k, v(x * f, 0.0, z * f), o);
        let old = (self.since(i as f64, j as f64) / 14.0).clamp(0.0, 1.0);
        let edge = (-self.hold(i as f64, j as f64).max(0.0) / 0.16).exp();
        let lift = 0.0016 * (1.0 + n(25.0, 5, 3))
            + 0.0012 * char * (1.0 + n(170.0, 6, 3))
            + old
                * (0.0022 * (1.0 + n(110.0, 7, 3))
                    + 0.0010 * n(420.0, 11, 2).abs()
                    + 0.0026 * edge);
        // Free corners of a sheet that was rolled up.
        let bow = 0.010 * ((x.max(0.0) / a).powi(2) * (z / b).powi(2));
        v(x, 0.0004 + lift + bow, z)
    }
}

pub(super) fn build(cx: &Cx) -> Result<Parts, String> {
    let speed = cx.get("speed") * 1e-3;
    let peak = cx.get("temperature") + 273.15;
    let ash = cx.get("ash") / 100.0;
    let seed = cx.count("seed") as u64;
    let h = STEP;
    let (nx, nz) = (
        (2.0 * HALF.0 / h).round() as usize + 1,
        (2.0 * HALF.1 / h).round() as usize + 1,
    );
    let arrive = arrivals(
        (nx, nz),
        h,
        |j| 18.0 * (1.0 + noise(seed, v(j as f64 * h * 60.0, 0.0, 0.0), 2)),
        |i, j| {
            let p = v(i as f64 * h, 0.0, j as f64 * h);
            speed * (1.0 + 0.62 * noise(seed + 1, p * 210.0, 5)).max(0.3)
        },
    );
    let course = Course {
        nx,
        nz,
        seed,
        time: cx.time + 45.0,
        speed,
        peak,
        arrive,
    };
    let (first, ds) = (10.0 * AHEAD / (speed * speed), 0.02);
    let count = ((first + 20.0) / ds) as usize;
    let firm = pyrolysis(FIRM, speed, peak, first, ds, count)?;
    let easy = pyrolysis(EASY, speed, peak, first, ds, count)?;
    let gone = |table: &[f64], s: f64| {
        let k = (s + first) / ds;
        if k < 0.0 {
            0.0
        } else {
            table[(k as usize).min(count - 1)]
        }
    };
    let points: Vec<V> = (0..nx * nz)
        .into_par_iter()
        .map(|k| {
            let (i, j) = (k % nx, k / nx);
            course.place(i, j, gone(&firm, course.since(i as f64, j as f64)))
        })
        .collect();
    // Triangles that are left, and whether they glow: only those give light.
    let faces: Vec<Option<bool>> = (0..nx * nz)
        .into_par_iter()
        .map(|k| {
            let (i, j) = (k % nx, k / nx);
            let (x, z) = (i as f64 + 0.5, j as f64 + 0.5);
            let there = i + 1 < nx && j + 1 < nz && course.hold(x, z) >= 0.0;
            there.then(|| course.heat(x, z) > 680.0)
        })
        .collect();
    let mut sheets = [Vec::new(), Vec::new()];
    for (k, f) in faces.iter().enumerate() {
        if let Some(hot) = f {
            let (q, n) = (k as u32, nx as u32);
            sheets[usize::from(*hot)].push([q, q + n, q + n + 1]);
            sheets[usize::from(*hot)].push([q, q + n + 1, q + 1]);
        }
    }
    let front: Vec<V> = (0..nx * nz)
        .filter(|k| (k % nx + k / nx) % 40 == 0)
        .filter(|k| course.since((k % nx) as f64, (k / nx) as f64).abs() < 0.5 * h / speed)
        .map(|k| points[k])
        .collect();
    // Colour of every spot of the paper: white fibres, tan, brown, black; the mineral that is left is grey.
    let size = (FINE * (nx - 1), FINE * (nz - 1));
    let spot = |k: usize| {
        let f = 1.0 / FINE as f64;
        (
            ((k % size.0) as f64 + 0.5) * f,
            ((k / size.0) as f64 + 0.5) * f,
        )
    };
    let left = ash_mass(Quantity::new(PAPER), ash).map_err(text)?.value() / PAPER;
    let white = 0.62 * left / (left + 0.20);
    let colours: Vec<[f32; 4]> = (0..size.0 * size.1)
        .into_par_iter()
        .map(|k| {
            let (x, z) = spot(k);
            let p = v(x * h, 0.0, z * h);
            let n = |f: f64, k: u64, o: u32| noise(seed + k, p * f, o);
            let s = course.since(x, z);
            // Fibres and clouds of the sheet let it brown unevenly.
            let near = s + 1.6 * n(500.0, 12, 3);
            let (e, f) = (gone(&easy, near), gone(&firm, near));
            // Ruled writing paper: blue lines every 7 mm.
            let line = ((p.z / 0.007 + 0.35).fract() - 0.5).abs() * 0.007 < 1.5e-4;
            let plain = if line {
                [0.42, 0.55, 0.72]
            } else {
                [0.80, 0.77, 0.69]
            };
            // Light goes through ever more char in the fibres: the reflectance falls as a power.
            let deep = 0.42 * e + 1.75 * f;
            // Char that lies cool or thick stays dark: along wrinkles and in spots.
            let dark = 0.55 * n(420.0, 8, 4).abs() + 0.35 * n(120.0, 14, 3).max(0.0);
            // Share of the char that has burnt.
            let burnt = 1.0 - (-(s.max(0.0) / AFTER).powf(1.5)).exp();
            let grey = white * (burnt - 1.9 * dark).clamp(0.0, 1.0);
            let cloud = 1.0 + 0.035 * n(900.0, 13, 3);
            let c = |k: usize| {
                let paper = plain[k] * cloud * (-[1.5, 2.6, 4.2][k] * deep).exp();
                (paper + 0.011 * f + [1.0, 0.98, 0.94][k] * grey) as f32
            };
            [c(0), c(1), c(2), 1.0]
        })
        .collect();
    let mut primitives = Vec::new();
    for (glows, t) in [false, true].into_iter().zip(sheets) {
        if t.is_empty() {
            continue;
        }
        let tint = std::array::from_fn(|k| rgb::sampled(|l| rgb::basis_at(l)[k]));
        let mut material = Material::lambertian(flat(1.0)).with_reflectance_map(image(
            &t,
            (nx, nz),
            colours.clone(),
            size,
            tint,
        )?);
        if glows {
            let planck = cx.planck()?;
            let lights = [
                black(cx, LIGHTS[0])?,
                black(cx, LIGHTS[1])?,
                black(cx, LIGHTS[2])?,
            ];
            let texels = (0..size.0 * size.1)
                .into_par_iter()
                .map(|k| {
                    let (x, z) = spot(k);
                    let kelvin = course.heat(x, z);
                    if kelvin < 650.0 {
                        return [0.0, 0.0, 0.0, 1.0];
                    }
                    let own = |nm: f64| {
                        spectral_radiance(&planck, Length::new(nm * 1e-9), Quantity::new(kelvin))
                            .value()
                    };
                    // Char gives off about 0.9 of the light of a black body.
                    let m = mixed(&lights, own).map(|x| (0.9 * x) as f32);
                    [m[0], m[1], m[2], 1.0]
                })
                .collect();
            material = material
                .with_emission(SpectralRadiance::new(1.0))
                .with_emission_map(image(&t, (nx, nz), texels, size, lights)?);
        }
        let s = Surf {
            v: points.clone(),
            t,
        };
        primitives.push(s.round(material)?);
    }
    // Dark slate below, and the light of the room.
    primitives.push(
        Surf::block(v(-0.13, -0.012, -0.09), v(0.13, 0.0, 0.09), 0.0015).with(glaze(
            [0.045, 0.047, 0.05],
            0.5,
            84,
        )?)?,
    );
    primitives.push(evening(cx, 90.0)?);
    // The paper turns to gas and smoke at the front: about a sixth of its mass becomes pale smoke, and most
    // of the heat stays in the char (order of magnitude, unverified).
    let rate = PAPER * speed * 2.0 * HALF.1;
    let n = front.len().clamp(1, 5);
    let sources = (0..n)
        .filter_map(|k| front.get(k * front.len() / n))
        .map(|p| Source {
            place: Place::Column {
                foot: [p.x, 0.006, p.z],
                radius: 0.005,
                height: 0.008,
            },
            heat: 0.35 * rate * 15e6 / n as f64,
            vapour: 0.4 * rate / n as f64,
            smoke: smoke(0.17 * rate, PALE).map(|s| s / n as f64),
        })
        .collect();
    let setup = Setup {
        lo: [-0.11, 0.0, -0.09],
        hi: [0.11, 0.26, 0.09],
        cells: 44,
        time: 1.2,
        start: (seed, 0.05),
        haze: false,
        ..Setup::default()
    };
    blow(cx, &setup, sources, Vec::new(), primitives.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With an even speed the front is a straight line that moves at that speed.
    #[test]
    fn front_keeps_its_speed() {
        let t = arrivals((101, 41), 1e-3, |_| 0.0, |_, _| 3e-4);
        assert!((t[20 * 101 + 90] / (0.09 / 3e-4) - 1.0).abs() < 1e-9);
        // From one lit corner it is round to 3 %.
        let t = arrivals(
            (101, 101),
            1e-3,
            |j| if j == 0 { 0.0 } else { 1e9 },
            |_, _| 1.0,
        );
        for a in [0.2f64, 0.6, 1.0, 1.4] {
            let (x, z) = ((90.0 * a.cos()) as usize, (90.0 * a.sin()) as usize);
            let d = ((x * x + z * z) as f64).sqrt() * 1e-3;
            assert!((t[z * 101 + x] / d - 1.0).abs() < 0.03, "{a}");
        }
    }

    /// Ahead of the front the heat of a moving source falls as `exp(−v x/α)`: at 0.3 mm/s to 1/e in
    /// 3.3 mm. Cellulose chars near 300 to 400 °C, so the brown rim is a few millimetres wide.
    #[test]
    fn paper_browns_ahead_of_the_glow() {
        let (speed, peak) = (3e-4, 950.0);
        let x = AHEAD / speed;
        let fall = (warmth(-x / speed, speed, peak) - 293.0) / (peak - 293.0);
        assert!((fall - (-1.0f64).exp()).abs() < 1e-9 && (x - 3.33e-3).abs() < 1e-5);
        let g = pyrolysis(FIRM, speed, peak, 60.0, 0.02, 4000).unwrap();
        let half = g.iter().position(|&x| x > 0.6).unwrap() as f64 * 0.02 - 60.0;
        let t = warmth(half, speed, peak);
        // Kissinger: E β/(R T²) = A exp(−E/(R T)) where the change is fastest, near 60 %.
        let (e, a) = (198e3 / 8.314, 7e13);
        let steep = speed * speed / AHEAD * (t - 293.0);
        let k = (450..1100)
            .map(f64::from)
            .find(|t| a * (-e / t).exp() > e * steep / (t * t))
            .unwrap();
        assert!((t / k - 1.0).abs() < 0.03, "{t} {k}");
        assert!((0.5e-3..5e-3).contains(&(-half * speed)), "{half}");
    }

    /// The mixture of the black bodies looks like the one between them: within 3 % from 560 to 720 nm.
    #[test]
    fn mixed_light_is_that_of_the_temperature() {
        let radiance = |t: f64, nm: f64| {
            let m = nm * 1e-9;
            m.powi(-5) / ((0.014_388 / (m * t)).exp() - 1.0)
        };
        let light = LIGHTS.map(|t| rgb::sampled(|l| radiance(t, l.value() * 1e9)));
        for t in [850.0, 950.0, 1100.0] {
            let m = mixed(&light, |nm| radiance(t, nm));
            for nm in [560.0, 640.0, 720.0] {
                let sum: f64 = (0..3).map(|k| m[k] * radiance(LIGHTS[k], nm)).sum();
                assert!((sum / radiance(t, nm) - 1.0).abs() < 0.03, "{t} {nm} {sum}");
            }
        }
    }
}
