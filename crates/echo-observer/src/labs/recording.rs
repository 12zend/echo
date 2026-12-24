//! Labs of T-0412: traces that the recording leaves in a picture.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::color::{planck, xyz_of};
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, integrate, invariant, luminance, measured,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput};
use echo_params::ParamSet;

/// A white-balanced daylight picture from the reflectance of a grey scene per pixel.
fn grey(
    name: &str,
    caption: &str,
    (w, h): (usize, usize),
    r: &[f64],
) -> Result<LabImage, LabError> {
    let sun = xyz_of(|nm| planck(nm, 5772.0));
    let xyz: Vec<[f64; 3]> = r.iter().map(|v| sun.map(|c| c * v)).collect();
    LabImage::from_xyz_balanced(name, caption, w, h, &xyz, sun)
}

/// Reflectance seen at (x, y) of a dark three-bladed propeller before a bright sky.
fn propeller(x: f64, y: f64, turn: f64) -> f64 {
    let (u, v) = (x - 0.5, y - 0.5);
    let r = f64::hypot(u, v);
    let a = (v.atan2(u) - turn).rem_euclid(2.0 * PI / 3.0);
    let a = a.min(2.0 * PI / 3.0 - a);
    if r < 0.05 || (r < 0.45 && r * a.sin() < 0.035 && a < 1.0) {
        0.08
    } else {
        0.8
    }
}

fn shutter(p: &ParamSet) -> Result<LabOutput, LabError> {
    const B: &[&str] = &["PH-28-002"];
    const R: &[&str] = &["PH-28-003"];
    let exposure = p.si_value("observer.recording.exposure")?;
    let spin = p.si_value("observer.recording.spin")?;
    let row = p.si_value("observer.recording.row_time")?;
    let size = 256_usize;
    let rows = size as f64;
    // Each row opens `row` later than the one above it and stays open for the exposure.
    let shot = |spin: f64, exposure: f64, row: f64, n: u32| -> Vec<f64> {
        at_pixels(size, size, |x, y| {
            let open = (1.0 - y) * rows * row;
            (0..n)
                .map(|i| {
                    let t = open + exposure * (f64::from(i) + 0.5) / f64::from(n);
                    propeller(x, y, 2.0 * PI * spin * t)
                })
                .sum::<f64>()
                / f64::from(n)
        })
    };
    let blurred = shot(spin, exposure, 0.0, 48);
    let rolled = shot(spin, 1e-5, row, 1);
    let frozen = shot(spin, 1e-5, 0.0, 1);
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    // An edge moving across a line of pixels at 3000 pixels per second.
    let speed = 3000.0;
    let pixel = |i: f64, t: f64| (i + 1.0 - speed * t).clamp(0.0, 1.0);
    let edge = |i: f64| integrate(0.0, exposure, 4000, |t| pixel(i, t)) / exposure;
    let travel = speed * exposure;
    let ramp = |i: f64| ((i + 0.5) / travel).min(1.0);
    let middle = (0.5 * travel).floor();
    // A vertical pole moving sideways: its centre in the first and in the last row.
    let pole = |k: f64| {
        let t = k * 1e-4;
        let (mut m, mut s) = (0.0, 0.0);
        for i in 0..400 {
            let w = (3.0 - (f64::from(i) - 20.0 - 900.0 * t).abs()).clamp(0.0, 1.0);
            m += w * f64::from(i);
            s += w;
        }
        m / s
    };
    Ok(LabOutput {
        images: vec![
            grey(
                "motion_blur",
                "回るプロペラ。全画面を同時に露光した写真",
                (size, size),
                &blurred,
            )?,
            grey(
                "rolling_shutter",
                "同じプロペラ。ごく短い露光で、上の行から順に読み出した写真",
                (size, size),
                &rolled,
            )?,
        ],
        series: vec![curve(
            "blurred_edge",
            "pixel",
            "brightness (1)",
            (0.0, (1.2 * travel).max(4.0), 60),
            |i| edge(i.floor()),
        )],
        checks: vec![
            analytic(
                "brightness in the middle of the smeared edge (1)",
                B,
                "linear ramp of the length speed times exposure",
                edge(middle),
                ramp(middle),
                2e-3,
            ),
            converged(
                "mean brightness, blurred minus frozen (1)",
                B,
                "turning about the centre only moves the light",
                mean(&blurred) - mean(&frozen),
                0.0,
                2e-3,
            ),
            analytic(
                "slant of a moving pole (pixels per row)",
                R,
                "speed on the sensor times the row time",
                (pole(255.0) - pole(0.0)) / 255.0,
                900.0 * 1e-4,
                1e-6,
            ),
            invariant(
                "difference of the rolling and the global picture of a still propeller (1)",
                R,
                "without motion the order of reading does not matter",
                shot(0.0, 1e-5, 1e-4, 1)
                    .iter()
                    .zip(&shot(0.0, 1e-5, 0.0, 1))
                    .map(|(a, b)| (a - b).abs())
                    .sum::<f64>(),
                0.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Charge above the full well (1) runs along the column to the nearest rows with room.
fn overflow(column: &mut [f64]) -> f64 {
    let mut lost = 0.0;
    for i in 0..column.len() {
        let mut extra = column[i] - 1.0;
        if extra <= 0.0 {
            continue;
        }
        column[i] = 1.0;
        for d in 1..column.len() {
            // Both sides share the charge as far as they have room.
            let sides = [i.checked_sub(d), Some(i + d)].map(|k| k.filter(|k| *k < column.len()));
            let open: Vec<usize> = sides
                .into_iter()
                .flatten()
                .filter(|k| column[*k] < 1.0)
                .collect();
            let share = extra / open.len().max(1) as f64;
            for k in open {
                let take = (1.0 - column[k]).min(share);
                column[k] += take;
                extra -= take;
            }
            if extra < 1e-12 {
                break;
            }
        }
        lost += extra.max(0.0);
    }
    lost
}

fn ccd(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-28-005"];
    let lamp = p.si_value("observer.recording.lamp_charge")?;
    let transfer = p.si_value("observer.recording.transfer_time")?;
    let (w, h, exposure) = (192_usize, 192_usize, 0.01);
    // A night street: dim walls and windows, two lamps.
    let scene = |x: usize, y: usize| {
        let lamp_at =
            |cx: usize, cy: usize| f64::hypot(x as f64 - cx as f64, y as f64 - cy as f64) < 1.6;
        if lamp_at(60, 60) {
            lamp
        } else if lamp_at(140, 90) {
            0.3 * lamp
        } else if y > 110 && (x / 12) % 3 == 1 && (y / 12) % 3 == 1 {
            0.4
        } else if y > 100 {
            0.05
        } else {
            0.01
        }
    };
    let (mut before, mut after, mut lost) = (0.0, 0.0, 0.0);
    let mut picture = vec![0.0; w * h];
    for x in 0..w {
        // Smear: while the rows are shifted under the lens, every row passes all the light.
        let sum: f64 = (0..h).map(|y| scene(x, y)).sum();
        let smear = sum * transfer / exposure;
        let mut column: Vec<f64> = (0..h).map(|y| scene(x, y) + smear).collect();
        before += column.iter().sum::<f64>();
        lost += overflow(&mut column);
        after += column.iter().sum::<f64>();
        for (y, v) in column.into_iter().enumerate() {
            picture[y * w + x] = v;
        }
    }
    let streak = |q: f64| {
        let mut c = vec![0.0; 401];
        c[200] = q;
        let _ = overflow(&mut c);
        c.iter().filter(|v| **v > 0.5).count() as f64
    };
    let mut dim = vec![0.7; 50];
    let none = overflow(&mut dim) + dim.iter().map(|v| (v - 0.7).abs()).sum::<f64>();
    // A small lamp that does not overflow: only the transfer lights the rest of the column.
    let small = |y: usize| if y == 60 { 0.5 } else { 0.0 };
    let smeared = (0..h).map(small).sum::<f64>() * 2e-6 / exposure;
    let rows = (0..h)
        .map(|shift| {
            // The packet of row 0 rests under row `shift` for one transfer step.
            small(shift) * 2e-6 / exposure
        })
        .sum::<f64>();
    Ok(LabOutput {
        images: vec![grey(
            "night_street",
            "CCD で撮った夜の街灯。あふれた電荷と転送中の光が縦の筋になる",
            (w, h),
            &picture,
        )?],
        series: vec![curve(
            "streak_length",
            "charge of the lamp over the full well",
            "length of the streak (pixels)",
            (0.0, lamp, 40),
            streak,
        )],
        checks: vec![
            invariant(
                "charge change by the overflow (relative)",
                T,
                "charge is only moved, or drained at the ends",
                (after + lost) / before - 1.0,
                0.0,
                1e-12,
            ),
            invariant(
                "charge moved below the full well (1)",
                T,
                "nothing overflows",
                none,
                0.0,
                0.0,
            ),
            analytic(
                "length of the streak of 101 full wells (pixels)",
                T,
                "every pixel holds one full well",
                streak(101.0),
                101.0,
                1e-9,
            ),
            invariant(
                "smear of a small lamp, step by step minus the column sum (1)",
                T,
                "the packet passes every row once",
                rows - smeared,
                0.0,
                1e-12,
            ),
        ],
        warnings: vec!["CMOS センサーではこの縦の筋は起きにくい".into()],
        ..LabOutput::default()
    })
}

/// Ray inside or outside the lens with the share of its light that is left.
struct Beam {
    p: [f64; 3],
    d: [f64; 3],
    energy: f64,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Unpolarised Fresnel reflectance.
fn fresnel(ci: f64, ct: f64, n1: f64, n2: f64) -> f64 {
    let s = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct);
    let p = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci);
    0.5 * (s * s + p * p)
}

impl Beam {
    /// Goes to the sphere (vertex `v`, signed radius `r`) and is reflected or refracted there.
    fn step(self, v: f64, r: f64, (n1, n2): (f64, f64), reflect: bool, coat: f64) -> Option<Self> {
        let c = [0.0, 0.0, v + r];
        let oc = core::array::from_fn(|i| self.p[i] - c[i]);
        let b = dot(self.d, oc);
        let disc = b * b - dot(oc, oc) + r * r;
        if disc < 0.0 {
            return None;
        }
        // Of the two meetings take the one near the vertex.
        let hit = |t: f64| -> [f64; 3] { core::array::from_fn(|i| self.p[i] + t * self.d[i]) };
        let (a, z) = (hit(-b - disc.sqrt()), hit(-b + disc.sqrt()));
        let q = if (a[2] - v).abs() < (z[2] - v).abs() {
            a
        } else {
            z
        };
        let mut n: [f64; 3] = core::array::from_fn(|i| (q[i] - c[i]) / r.abs());
        if dot(n, self.d) > 0.0 {
            n = n.map(|k| -k);
        }
        let ci = -dot(n, self.d);
        let eta = n1 / n2;
        let k = 1.0 - eta * eta * (1.0 - ci * ci);
        if k < 0.0 {
            return None;
        }
        let ct = k.sqrt();
        let share = coat * fresnel(ci, ct, n1, n2);
        let (d, energy): ([f64; 3], f64) = if reflect {
            (core::array::from_fn(|i| self.d[i] + 2.0 * ci * n[i]), share)
        } else {
            (
                core::array::from_fn(|i| eta * self.d[i] + (eta * ci - ct) * n[i]),
                1.0 - share,
            )
        };
        Some(Self {
            p: q,
            d,
            energy: self.energy * energy,
        })
    }
}

/// Light through a biconvex lens of 0.1 m focal length, with or without two inner reflections.
/// Returns the ray behind the lens.
fn through([x, y]: [f64; 2], [ax, ay]: [f64; 2], t: f64, ghost: bool, coat: f64) -> Option<Beam> {
    const N: f64 = 1.5;
    let r = 0.1;
    let along = (1.0 - ax * ax - ay.sin().powi(2)).sqrt();
    let start = Beam {
        p: [x - 0.02 * ax / along, y - 0.02 * ay.sin() / along, -0.02],
        d: [ax, ay.sin(), along],
        energy: 1.0,
    };
    let inside = start.step(0.0, r, (1.0, N), false, coat)?;
    let inside = if ghost {
        inside
            .step(t, -r, (N, 1.0), true, coat)?
            .step(0.0, r, (N, 1.0), true, coat)?
    } else {
        inside
    };
    inside.step(t, -r, (N, 1.0), false, coat)
}

fn ghost(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-28-006"];
    let a = p.si_value("observer.recording.pupil_radius")?;
    let coat = p.si_value("observer.recording.coating")?;
    let (size, half, film) = (192_usize, 0.018, 0.0983);
    let angle = 0.09;
    // Illuminance on the film: sun 1e5 lx through the pupil, sky of 5000 cd/m^2 as a picture.
    let mut lux = vec![5000.0 * PI * (a / 0.1).powi(2); size * size];
    let n = 400_000_u32;
    let rng = Rng::new(28_006, 0);
    let cell = (2.0 * half / size as f64).powi(2);
    let each = 1e5 * PI * a * a / f64::from(n);
    let mut arrived = 0.0;
    for i in 0..n {
        let r = a * rng.uniform_f64(i, 0, 0).sqrt();
        let f = 2.0 * PI * rng.uniform_f64(i, 0, 1);
        // The sun is a disc of 0.00465 rad.
        let (tr, tf) = (
            0.00465 * rng.uniform_f64(i, 0, 2).sqrt(),
            2.0 * PI * rng.uniform_f64(i, 0, 3),
        );
        let sun = [tr * tf.cos(), angle + tr * tf.sin()];
        for second in [false, true] {
            let Some(b) = through([r * f.cos(), r * f.sin()], sun, 0.004, second, coat) else {
                continue;
            };
            if second {
                arrived += b.energy / f64::from(n);
            }
            let s = (film - b.p[2]) / b.d[2];
            let bin = |v: f64| {
                let k = (v / half + 1.0) * 0.5 * size as f64;
                (k >= 0.0 && k < size as f64).then_some(k as usize)
            };
            if let (Some(x), Some(y)) = (bin(b.p[0] + s * b.d[0]), bin(b.p[1] + s * b.d[1])) {
                lux[(size - 1 - y) * size + x] += each * b.energy / cell;
            }
        }
    }
    let sky = 5000.0 * PI * (a / 0.1).powi(2);
    let shown: Vec<f64> = lux.iter().map(|v| 0.35 * v / sky).collect();
    // Paraxial focus of the ghost, extrapolated to a thin lens by its distance behind the lens.
    let focus = |second: bool| -> Result<f64, LabError> {
        let b = through([0.0, 1e-5], [0.0; 2], 1e-6, second, 1.0)
            .ok_or_else(|| LabError("ray lost".into()))?;
        Ok(-b.p[1] * b.d[2] / b.d[1])
    };
    let r0 = fresnel(1.0, 1.0, 1.0, 1.5);
    Ok(LabOutput {
        images: vec![grey(
            "sun_ghost",
            "空と太陽を写した像。小さな白い円が太陽、大きな丸い明るみがレンズ内で2回反射した光",
            (size, size),
            &shown,
        )?],
        series: vec![
            curve(
                "ghost_light",
                "field angle (rad)",
                "share of the light in the ghost (1)",
                (0.0, 0.5, 40),
                |t| through([0.0; 2], [0.0, t], 0.004, true, coat).map_or(0.0, |b| b.energy),
            ),
            curve(
                "ghost_radius",
                "distance of the film (m)",
                "radius of the ghost (m)",
                (0.0, 0.12, 30),
                |z| {
                    through([0.0, a], [0.0; 2], 0.004, true, coat)
                        .map_or(0.0, |b| (b.p[1] + (z - b.p[2]) * b.d[1] / b.d[2]).abs())
                },
            ),
        ],
        checks: vec![
            converged(
                "focal length over ghost focus (1)",
                T,
                "thin lens: (3 n - 1) / (n - 1) = 7 for n = 1.5",
                focus(false)? / focus(true)?,
                7.0,
                2e-3,
            ),
            measured(
                "reflectance of glass in air at right angles (%)",
                T,
                "4 % for n = 1.5",
                100.0 * r0,
                4.0,
                1e-9,
            ),
            converged(
                "share of the light in the ghost over the coating squared (1)",
                T,
                "reflectance squared times two transmissions",
                arrived / (coat * r0).powi(2) / (1.0 - coat * r0).powi(2),
                1.0,
                0.01,
            ),
        ],
        warnings: vec!["空の明るさ 5000 cd/m^2 と太陽 10 万 lx は代表的な値".into()],
        ..LabOutput::default()
    })
}

/// One coefficient basis value of the 8-point DCT.
fn basis(k: usize, i: usize) -> f64 {
    let c = if k == 0 { (0.125_f64).sqrt() } else { 0.5 };
    c * (PI * (2.0 * i as f64 + 1.0) * k as f64 / 16.0).cos()
}

fn dct(b: &[f64; 64], back: bool) -> [f64; 64] {
    let m = |k: usize, i: usize| if back { basis(i, k) } else { basis(k, i) };
    let mut half = [0.0; 64];
    let mut out = [0.0; 64];
    for r in 0..8 {
        for k in 0..8 {
            half[r * 8 + k] = (0..8).map(|i| m(k, i) * b[r * 8 + i]).sum();
        }
    }
    for k in 0..8 {
        for c in 0..8 {
            out[k * 8 + c] = (0..8).map(|i| m(k, i) * half[i * 8 + c]).sum();
        }
    }
    out
}

/// Luminance steps of the JPEG standard (ITU-T T.81, table K.1).
const STEPS: [f64; 64] = [
    16., 11., 10., 16., 24., 40., 51., 61., 12., 12., 14., 19., 26., 58., 60., 55., 14., 13., 16.,
    24., 40., 57., 69., 56., 14., 17., 22., 29., 51., 87., 80., 62., 18., 22., 37., 56., 68., 109.,
    103., 77., 24., 35., 55., 64., 81., 104., 113., 92., 49., 64., 78., 87., 103., 121., 120.,
    101., 72., 92., 95., 98., 112., 100., 103., 99.,
];

fn compression(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-28-011"];
    let quality = p.si_value("observer.recording.quality")?;
    let size = 192_usize;
    // Dark twigs before a bright sky with a soft gradient, 0-255.
    let picture: Vec<f64> = at_pixels(size, size, |x, y| {
        let twig = (1..6).any(|k| {
            let k = f64::from(k);
            (x - 0.15 * k - 0.05 * (9.0 * y + k).sin()).abs() < 0.004 * k
        });
        if twig { 40.0 } else { 150.0 + 80.0 * y }
    });
    let run = |quality: f64| -> (Vec<f64>, f64) {
        let q = if quality < 50.0 {
            50.0 / quality
        } else {
            2.0 - 0.02 * quality
        };
        let (mut out, mut kept) = (vec![0.0; size * size], 0_u32);
        for by in (0..size).step_by(8) {
            for bx in (0..size).step_by(8) {
                let b: [f64; 64] =
                    core::array::from_fn(|i| picture[(by + i / 8) * size + bx + i % 8] - 128.0);
                let f = dct(&b, false);
                let g: [f64; 64] = core::array::from_fn(|i| {
                    let s = (STEPS[i] * q).round().max(1.0);
                    (f[i] / s).round() * s
                });
                kept += g.iter().filter(|v| **v != 0.0).count() as u32;
                for (i, v) in dct(&g, true).into_iter().enumerate() {
                    out[(by + i / 8) * size + bx + i % 8] = (v + 128.0).clamp(0.0, 255.0);
                }
            }
        }
        (out, f64::from(kept) / (size * size) as f64)
    };
    let (coarse, _) = run(quality);
    let error = |q: f64| {
        let s: f64 = run(q)
            .0
            .iter()
            .zip(&picture)
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        (s / (size * size) as f64).sqrt()
    };
    let linear = |v: f64| ((v / 255.0 + 0.055) / 1.055).powf(2.4);
    let shown: Vec<f64> = coarse.iter().map(|v| linear(*v)).collect();
    // Orthogonality, rounding noise, colour round trip.
    let rng = Rng::new(28_011, 0);
    let noise: [f64; 64] =
        core::array::from_fn(|i| 255.0 * rng.uniform_f64(i as u32, 0, 0) - 128.0);
    let there = dct(&noise, false);
    let back = dct(&there, true);
    let worst = noise
        .iter()
        .zip(&back)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let power = |b: &[f64; 64]| b.iter().map(|v| v * v).sum::<f64>();
    let step = 16.0;
    let rounding = (0..100_000)
        .map(|i| {
            let v = 1000.0 * rng.uniform_f64(i, 1, 0);
            (v - (v / step).round() * step).powi(2)
        })
        .sum::<f64>()
        / 1e5;
    let rgb = [200.0, 30.0, 90.0];
    let y = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
    let (cb, cr) = ((rgb[2] - y) / 1.772, (rgb[0] - y) / 1.402);
    let green = y - 0.344_136_286_201 * cb - 0.714_136_286_201 * cr;
    Ok(LabOutput {
        images: vec![grey(
            "twigs_compressed",
            "空を背にした細い枝を 8×8 の区画ごとに圧縮した写真。輪郭のまわりの波と区画の段差が出る",
            (size, size),
            &shown,
        )?],
        series: vec![
            curve(
                "error",
                "quality",
                "error (steps of 255)",
                (0.5 * quality, quality, 10),
                error,
            ),
            curve(
                "kept_numbers",
                "quality",
                "numbers kept per pixel (1)",
                (0.5 * quality, quality, 10),
                |q| run(q).1,
            ),
        ],
        checks: vec![
            invariant(
                "largest error after transform and back (steps)",
                T,
                "orthogonal transform",
                worst,
                0.0,
                1e-10,
            ),
            invariant(
                "energy after over before the transform (1)",
                T,
                "Parseval",
                power(&there) / power(&noise),
                1.0,
                1e-12,
            ),
            converged(
                "variance of the rounding error (steps^2)",
                T,
                "step^2 / 12",
                rounding,
                step * step / 12.0,
                0.3,
            ),
            converged(
                "green after the way through luma and chroma (steps)",
                T,
                "the colour transform can be undone (ITU-R BT.601)",
                green,
                rgb[1],
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn flicker(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-28-012"];
    let f = p.si_value("observer.recording.pwm_frequency")?;
    let exposure = p.si_value("observer.recording.screen_exposure")?;
    // Backlight on for 60 % of every period. Light collected from t for the exposure.
    let duty = 0.6;
    let on = |t: f64| {
        // Integral of the square wave from 0 to t.
        let c = (t * f).floor();
        (c * duty + (t * f - c).min(duty)) / f
    };
    let seen = |t: f64, exposure: f64| (on(t + exposure) - on(t)) / exposure;
    let row = 6e-5;
    let (w, h) = (192_usize, 192_usize);
    let shown: Vec<f64> = at_pixels(w, h, |x, y| {
        let light = seen((1.0 - y) * h as f64 * row, exposure);
        let screen = (0.08..0.92).contains(&x) && (0.12..0.88).contains(&y);
        let text = ((y * 24.0) as usize) % 3 == 1 && ((x * 31.0) as usize) % 5 != 0;
        match (screen, text) {
            (false, _) => 0.02,
            (true, true) => 0.15 * light,
            (true, false) => 1.2 * light,
        }
    });
    let picture = grey(
        "filmed_screen",
        "明滅する画面を、上の行から順に読み出すカメラで撮った写真",
        (w, h),
        &shown,
    )?;
    let peak = picture
        .pixels
        .iter()
        .map(|c| luminance(*c))
        .fold(0.0, f64::max);
    // First harmonic of the collected light against that of the wave itself.
    let part = |g: &dyn Fn(f64) -> f64| {
        let c = integrate(0.0, 1.0 / f, 20_000, |t| g(t) * (2.0 * PI * f * t).cos());
        let s = integrate(0.0, 1.0 / f, 20_000, |t| g(t) * (2.0 * PI * f * t).sin());
        2.0 * f * f64::hypot(c, s)
    };
    let whole = part(&|t| f64::from(u8::from((t * f).fract() < duty)));
    let band = |e: f64| {
        let v: Vec<f64> = (0..400)
            .map(|i| seen(f64::from(i) / 400.0 / f, e))
            .collect();
        v.iter().copied().fold(0.0, f64::max) - v.iter().copied().fold(1.0, f64::min)
    };
    let u = PI * f * exposure;
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "band_contrast",
                "exposure (s)",
                "brightest minus darkest row (1)",
                (0.1 * exposure, 4.0 * exposure, 60),
                band,
            ),
            curve(
                "rows",
                "time (s)",
                "collected light (1)",
                (0.0, 0.0115, 100),
                |t| seen(t, exposure),
            ),
        ],
        checks: vec![
            converged(
                "first harmonic left by the exposure (1)",
                T,
                "sin(pi f T) / (pi f T)",
                part(&|t| seen(t, exposure)) / whole,
                (u.sin() / u).abs(),
                1e-3,
            ),
            invariant(
                "bands when the exposure is three whole periods (1)",
                T,
                "every row collects the same light",
                band(3.0 / f),
                0.0,
                1e-9,
            ),
            invariant(
                "brightest pixel over the largest light of a row (1)",
                T,
                "read back from the picture",
                peak / (1.2
                    * (0..h)
                        .filter(|r| (24..168).contains(r))
                        .map(|r| seen((r as f64 + 0.5) * row, exposure))
                        .fold(0.0, f64::max)),
                1.0,
                0.02,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "observer.shutter",
            title: "モーションブラーとローリングシャッター",
            terms: &["PH-28-002", "PH-28-003"],
            params: &[
                "observer.recording.exposure",
                "observer.recording.spin",
                "observer.recording.row_time",
            ],
            run: shutter,
        },
        Lab {
            id: "observer.blooming",
            title: "ブルーミングとスミア",
            terms: &["PH-28-005"],
            params: &[
                "observer.recording.lamp_charge",
                "observer.recording.transfer_time",
            ],
            run: ccd,
        },
        Lab {
            id: "observer.lens_ghost",
            title: "レンズフレアとゴースト",
            terms: &["PH-28-006"],
            params: &[
                "observer.recording.pupil_radius",
                "observer.recording.coating",
            ],
            run: ghost,
        },
        Lab {
            id: "observer.compression",
            title: "圧縮アーティファクト",
            terms: &["PH-28-011"],
            params: &["observer.recording.quality"],
            run: compression,
        },
        Lab {
            id: "observer.screen_flicker",
            title: "ディスプレイのフリッカー",
            terms: &["PH-28-012"],
            params: &[
                "observer.recording.pwm_frequency",
                "observer.recording.screen_exposure",
            ],
            run: flicker,
        },
    ]
}
