//! Labs of T-0431: rays and waves at surfaces, absorption, and light scattered by small and
//! large particles, on the models `fresnel`, `mie`, `molecular`, `transparent` and `bsdf`.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Quantity as Q;
use echo_lab::color::{planck, xyz_of};
use echo_lab::quick::{
    at_pixels, converged, curve, fail, integrate, invariant, log_slope, measured, root,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput};
use echo_params::ParamSet;

use crate::fresnel::{self, ComplexIor};
use crate::transparent::WaterOptics;
use crate::{mie, molecular};

const WATER: f64 = 1.333;

fn sun(nm: f64) -> f64 {
    planck(nm, 5772.0)
}

/// Mean reflectance of a smooth surface between the indices `a` and `b` at the angle `t`.
fn mirror(a: f64, b: f64, t: f64) -> f64 {
    fresnel::energy(ComplexIor::real(a), ComplexIor::real(b), t).reflectance()
}

fn surface(p: &ParamSet) -> Result<LabOutput, LabError> {
    const G: &[&str] = &["PH-08-002"];
    const L: &[&str] = &["PH-08-001"];
    const R: &[&str] = &["PH-08-008"];
    const T: &[&str] = &["PH-08-009"];
    let view = p.si_value("optmat.existing_s08_a.view_angle")?;
    // Fermat: of all paths from air into water light takes the quickest.
    let time = |x: f64| f64::hypot(x, 1.0) + WATER * f64::hypot(1.5 - x, 1.0);
    let best = {
        let (mut lo, mut hi) = (0.0, 1.5);
        for _ in 0..200 {
            let (a, b) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
            if time(a) < time(b) {
                hi = b;
            } else {
                lo = a;
            }
        }
        0.5 * (lo + hi)
    };
    let (sin1, sin2) = (
        best / f64::hypot(best, 1.0),
        (1.5 - best) / f64::hypot(1.5 - best, 1.0),
    );
    // Pulse on a grid: Maxwell's equations in one dimension, glass of index 1.5 from the middle.
    let (speed, echo) = {
        let n = 6000;
        let index = |i: usize| if i < 3000 { 1.0 } else { 1.5_f64 };
        let (mut e, mut h) = (vec![0.0_f64; n + 1], vec![0.0_f64; n]);
        let c = 0.5;
        let shape = |x: f64| (-((x - 1800.0) / 60.0).powi(2)).exp();
        for i in 0..n {
            e[i] = shape(i as f64);
            h[i] = -shape(i as f64 + 0.5 - 0.5 * c);
        }
        let mut mark = 0.0;
        for s in 0..5200 {
            for i in 0..n {
                h[i] += c * (e[i + 1] - e[i]);
            }
            for i in 1..n {
                e[i] += c / index(i).powi(2) * (h[i] - h[i - 1]);
            }
            if s == 3600 || s == 4600 {
                let top = (3050..n)
                    .max_by(|a, b| e[*a].abs().total_cmp(&e[*b].abs()))
                    .unwrap_or(0);
                mark = top as f64 - mark;
            }
        }
        let back = e[..2900].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        (mark / 500.0, back)
    };
    let critical = fresnel::critical_angle(WATER, 1.0).unwrap_or(f64::NAN);
    // Stick in a tank: camera looks down onto the surface under `view`.
    let (w, h) = (192, 192);
    let sky = |nm: f64| 0.35 * sun(nm) * (500.0 / nm).powi(4).min(2.0);
    let tone = [
        xyz_of(|nm| 0.9 * sun(nm)),
        xyz_of(|nm| 0.25 * sun(nm)),
        xyz_of(|nm| 0.55 * sun(nm)),
        xyz_of(sky),
    ];
    // The stick leans in the picture plane: x = 0.35 z, y = 0, thickness 0.05.
    let near = |o: [f64; 3], d: [f64; 3], lo: f64, hi: f64| -> bool {
        // Closest approach of the ray and the line of the stick.
        let s = {
            let n = (0.35_f64 * 0.35 + 1.0).sqrt();
            [0.35 / n, 0.0, 1.0 / n]
        };
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let (ds, os, od) = (dot(d, s), dot(o, s), dot(o, d));
        let den = 1.0 - ds * ds;
        let t = (ds * os - od) / den;
        let u = (os - ds * od) / den;
        let gap: f64 = (0..3).map(|i| (o[i] + t * d[i] - u * s[i]).powi(2)).sum();
        let z = u * s[2];
        t > 0.0 && gap < 0.05_f64.powi(2) && z > lo && z < hi
    };
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        let (a, b) = (2.4 * (x - 0.5), 2.4 * (y - 0.5));
        let (s, c) = view.sin_cos();
        // View direction down and forward; picture axes: right = x, up = (0, c, s).
        let d = [0.0, s, -c];
        let o = [a, b * c - 4.0 * d[1], b * s - 4.0 * d[2]];
        if near(o, d, 0.0, 1.2) {
            return tone[0];
        }
        let t = -o[2] / d[2];
        let hit = [o[0], o[1] + t * d[1], 0.0];
        let shine = mirror(1.0, WATER, view);
        let sin_w = s / WATER;
        let deep = [0.0, sin_w, -(1.0 - sin_w * sin_w).sqrt()];
        let below = if near(hit, deep, -1.0, 0.0) {
            tone[0]
        } else {
            let f = 1.0 / -deep[2];
            let q = [hit[0], hit[1] + f * deep[1]];
            let tile = ((q[0] * 4.0).floor() + (q[1] * 4.0).floor()).rem_euclid(2.0) as usize;
            tone[1 + tile]
        };
        core::array::from_fn(|i| shine * tone[3][i] + (1.0 - shine) * below[i])
    });
    let picture = LabImage::from_xyz_balanced(
        "stick_in_water",
        "水にさした棒と水槽の底のタイル（深さは棒の長さと同じ）。水面で折れて見え、底は浅く見える",
        w,
        h,
        &xyz,
        xyz_of(sun),
    )?;
    let seen = |t: f64| ((t.sin() / WATER).asin()).tan() / t.tan();
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "apparent_depth",
                "angle from straight down (rad)",
                "apparent depth over the true one (1)",
                (0.01, view, 40),
                seen,
            ),
            curve(
                "reflection_from_below",
                "angle in the water (rad)",
                "reflected share (1)",
                (0.0, 1.5, 100),
                |t| mirror(WATER, 1.0, t),
            ),
        ],
        checks: vec![
            converged(
                "ratio of the sines on the quickest path (1)",
                G,
                "Snell's law from Fermat's principle",
                sin1 / sin2,
                WATER,
                1e-6,
            ),
            converged(
                "speed of a pulse in glass of index 1.5 (cells per step)",
                L,
                "c / n, with c = 1 cell per time unit",
                speed,
                1.0 / 1.5,
                3e-3,
            ),
            converged(
                "echo of the pulse at the glass (1)",
                R,
                "Fresnel amplitude (n - 1) / (n + 1) = 0.2: refraction and reflection share the light",
                echo,
                mirror(1.0, 1.5, 0.0).sqrt(),
                2e-3,
            ),
            measured(
                "depth at which a coin 1 m down seems to lie, seen from above (m)",
                R,
                "3/4 (textbook)",
                seen(1e-4),
                0.75,
                1e-3,
            ),
            measured(
                "angle in the water beyond which nothing gets out (degrees)",
                T,
                "48.6",
                critical.to_degrees(),
                48.6,
                0.05,
            ),
            invariant(
                "reflected share beyond that angle (1)",
                T,
                "total reflection",
                mirror(WATER, 1.0, critical + 0.01),
                1.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn reflection(p: &ParamSet) -> Result<LabOutput, LabError> {
    const R: &[&str] = &["PH-08-005"];
    const S: &[&str] = &["PH-08-006"];
    const D: &[&str] = &["PH-08-007"];
    const T: &[&str] = &["PH-08-011"];
    const A: &[&str] = &["PH-08-010"];
    let index = p.si_value("optmat.existing_s08_a.glass_index")?;
    let depth = p.si_value("optmat.existing_s08_a.water_depth")?;
    // Matt ball and polished ball under a blue sky with a sun, on a grey ground.
    let light = {
        let v = [-0.5, 0.6, 0.62_f64];
        let n = v.iter().map(|c| c * c).sum::<f64>().sqrt();
        v.map(|c| c / n)
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let sky = xyz_of(|nm| 0.18 * sun(nm) * (520.0 / nm).powi(4));
    let ground = xyz_of(|nm| 0.2 * sun(nm));
    let white = xyz_of(sun);
    let around = |d: [f64; 3]| -> [f64; 3] {
        if dot(d, light) > 0.9995 {
            white.map(|c| 400.0 * c)
        } else if d[1] > 0.0 {
            let f = 1.0 + 0.8 * (1.0 - d[1]);
            sky.map(|c| c * f)
        } else {
            ground
        }
    };
    let ball = |x: f64, y: f64, polished: bool| -> [f64; 3] {
        let r2 = x * x + y * y;
        if r2 > 1.0 {
            return around([0.35 * x, 0.35 * y + 0.05, -0.93]);
        }
        let n = [x, y, (1.0 - r2).sqrt()];
        if polished {
            // View along -z; mirror image of the surroundings over a dark body.
            let r = [
                2.0 * n[2] * n[0],
                2.0 * n[2] * n[1],
                2.0 * n[2] * n[2] - 1.0,
            ];
            let f = mirror(1.0, index, n[2].min(1.0).acos());
            around(r).map(|c| f * c)
        } else {
            let direct = dot(n, light).max(0.0);
            let up = 0.5 * (1.0 + n[1]);
            core::array::from_fn(|i| {
                0.7 * (0.8 * direct * white[i] + up * 1.4 * sky[i] + (1.0 - up) * ground[i])
            })
        }
    };
    let (w, h) = (256, 128);
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        let polished = x > 0.5;
        let u = if polished {
            4.0 * x - 3.0
        } else {
            4.0 * x - 1.0
        };
        ball(1.15 * u, 1.15 * (2.0 * y - 1.0), polished)
    });
    let balls = LabImage::from_xyz_balanced(
        "matt_and_polished",
        "つや消しの球（左）と磨いた黒い球（右）。右には太陽と空と地面が映る",
        w,
        h,
        &xyz,
        white,
    )?;
    // Light through water: colour against the depth.
    let water = WaterOptics::load().map_err(fail)?;
    let absorb = |nm: f64| {
        water
            .optical_constants_at(Q::new(nm * 1e-9), Q::new(293.15), Q::new(998.2))
            .map_or(f64::NAN, |c| c.absorption.value())
    };
    let table: Vec<f64> = (0..=94)
        .map(|i| absorb(360.0 + 5.0 * f64::from(i)))
        .collect();
    let a = |nm: f64| {
        let k = ((nm - 360.0) / 5.0).clamp(0.0, 93.999);
        let i = k as usize;
        table[i] + (k - i as f64) * (table[i + 1] - table[i])
    };
    let columns: Vec<[f64; 3]> = (0..192)
        .map(|i| {
            let z = depth * (f64::from(i) + 0.5) / 192.0;
            xyz_of(|nm| sun(nm) * (-a(nm) * z).exp())
        })
        .collect();
    let deep = LabImage::from_xyz_balanced(
        "sunlight_through_water",
        "純粋な水の中を通った太陽の光の色。左の端が水面、右の端が設定した深さ",
        192,
        128,
        &at_pixels(192, 128, |x, _| columns[((x * 192.0) as usize).min(191)]),
        white,
    )?;
    // Two faces of a pane, all echoes added.
    let pane = |t: f64, n: f64| {
        let r = mirror(1.0, n, t);
        (1..200).fold((1.0 - r).powi(2), |s, k| {
            s + (1.0 - r).powi(2) * r.powi(2 * k)
        })
    };
    // Random light rays leaving a matt surface.
    let rng = Rng::new(8_007, 0);
    let matt = crate::bsdf::Bsdf::Lambert { albedo: 0.8 };
    let out = echo_core::math::Vec3::new(0.3, 0.1, (1.0_f64 - 0.1).sqrt());
    let mut kept = 0.0;
    for i in 0..20_000 {
        let u = [rng.uniform_f64(i, 0, 0), rng.uniform_f64(i, 0, 1), 0.5];
        if let Some(s) = matt.sample(out, u) {
            kept += s.value / 20_000.0;
        }
    }
    Ok(LabOutput {
        images: vec![balls, deep],
        series: vec![
            curve(
                "mirror_reflectance",
                "angle (rad)",
                "reflected share (1)",
                (0.0, 1.55, 60),
                |t| mirror(1.0, index, t),
            ),
            curve(
                "through_a_pane",
                "angle (rad)",
                "share that passes (1)",
                (0.0, 1.55, 60),
                |t| pane(t, index),
            ),
            curve(
                "water_absorption",
                "wavelength (nm)",
                "absorption (1/m)",
                (380.0, 740.0, 72),
                a,
            ),
        ],
        checks: vec![
            measured(
                "light reflected by one face of glass at right angles (%)",
                R,
                "4 % for n = 1.5",
                100.0 * mirror(1.0, 1.5, 0.0),
                4.0,
                1e-9,
            ),
            measured(
                "share that passes a window pane (%)",
                T,
                "about 92 % with all echoes",
                100.0 * pane(0.0, 1.5),
                92.3,
                0.1,
            ),
            invariant(
                "reflectance of a mirror surface at grazing light (1)",
                S,
                "every smooth surface becomes a mirror",
                mirror(1.0, 1.5, 0.5 * PI - 1e-6),
                1.0,
                1e-4,
            ),
            converged(
                "light sent back by a matt surface of albedo 0.8 (1)",
                D,
                "sampled directions add up to the albedo",
                kept,
                0.8,
                1e-9,
            ),
            measured(
                "absorption of pure water at 600 nm (1/m)",
                A,
                "0.2224 (Pope and Fry 1997)",
                absorb(600.0),
                0.2224,
                0.012,
            ),
            invariant(
                "blue over red light left after twenty metres, above ten (1)",
                A,
                "water takes the red first",
                ((a(650.0) - a(450.0)) * 20.0).exp().min(10.0),
                10.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn particles(p: &ParamSet) -> Result<LabOutput, LabError> {
    const R: &[&str] = &["PH-08-013"];
    const M: &[&str] = &["PH-08-014"];
    const E: &[&str] = &["PH-08-027"];
    const S: &[&str] = &["PH-08-024"];
    let radius = p.si_value("optmat.existing_s08_a.droplet_radius")?;
    let fat = ComplexIor::real(1.46);
    let q = |r: f64, nm: f64| -> f64 {
        let x = mie::size_parameter(Q::new(r), Q::new(nm * 1e-9), WATER);
        mie::relative_index(fat, WATER)
            .and_then(|m| mie::efficiencies(x, m))
            .map_or(f64::NAN, |e| e.q_ext)
    };
    // Tank with a few drops of milk, sunlight enters on the left; the light that comes out
    // sideways is what is scattered at that place.
    let table: Vec<f64> = (0..=94)
        .map(|i| q(radius, 360.0 + 5.0 * f64::from(i)))
        .collect();
    let at = |nm: f64| {
        let k = ((nm - 360.0) / 5.0).clamp(0.0, 93.999);
        let i = k as usize;
        table[i] + (k - i as f64) * (table[i + 1] - table[i])
    };
    let middle = at(550.0);
    let columns: Vec<[f64; 3]> = (0..192)
        .map(|i| {
            let d = 3.0 * (f64::from(i) + 0.5) / 192.0;
            xyz_of(|nm| sun(nm) * at(nm) / middle * (-d * at(nm) / middle).exp())
        })
        .collect();
    let tank = LabImage::from_xyz_balanced(
        "milky_water",
        "牛乳を少し入れた水に左から太陽の光を入れ、横から見た色。右の端は光学的厚さ 3（550 nm）",
        192,
        128,
        &at_pixels(192, 128, |x, _| columns[((x * 192.0) as usize).min(191)]),
        xyz_of(sun),
    )?;
    let (first, last) = (tank.pixels[1], tank.pixels[190]);
    let hue = |c: [f32; 3]| f64::from(c[2]) / f64::from(c[0]);
    let air = |nm: f64| {
        let k = molecular::depolarization::king_factor_air(Q::new(nm * 1e-9), 400e-6);
        let density = molecular::number_density(Q::new(101_325.0), Q::new(288.15));
        let n = crate::air::refractive_index(
            Q::new(nm * 1e-9),
            Q::new(288.15),
            Q::new(101_325.0),
            0.0,
            400.0,
        );
        molecular::rayleigh::cross_section(Q::new(nm * 1e-9), n, density, k)
    };
    let column = |nm: f64| {
        molecular::column::rayleigh_optical_depth(
            air(nm),
            Q::new(101_325.0),
            Q::new(0.0),
            PI / 4.0,
            400e-6,
        )
    };
    let small = |x: f64| -> Result<f64, LabError> {
        let m = mie::relative_index(ComplexIor::real(1.5), 1.0).map_err(fail)?;
        Ok(mie::efficiencies(x, m).map_err(fail)?.q_sca)
    };
    // Dipole limit: 8/3 x^4 ((m^2 - 1) / (m^2 + 2))^2.
    let dipole = |x: f64| 8.0 / 3.0 * x.powi(4) * (1.25_f64 / 4.25).powi(2);
    let large = {
        let sum: f64 = (0..40)
            .map(|i| small(800.0 + f64::from(i) * 0.37))
            .collect::<Result<Vec<_>, _>>()?
            .iter()
            .sum();
        sum / 40.0
    };
    Ok(LabOutput {
        images: vec![tank],
        series: vec![
            curve(
                "extinction_of_the_drops",
                "wavelength (nm)",
                "extinction efficiency (1)",
                (380.0, 740.0, 36),
                at,
            ),
            curve(
                "mie",
                "size over wavelength, 2 pi r / l",
                "scattering efficiency (1)",
                (0.1, 30.0, 200),
                |x| small(x).unwrap_or(f64::NAN),
            ),
        ],
        checks: vec![
            converged(
                "scattering of a very small ball over the dipole formula (1)",
                R,
                "Rayleigh limit of Mie's series",
                small(0.02)? / dipole(0.02),
                1.0,
                1e-3,
            ),
            converged(
                "power of the wavelength in the scattering of air (1)",
                R,
                "-4, a little more because the index falls with the wavelength",
                log_slope(&[(400.0, air(400.0).value()), (700.0, air(700.0).value())]),
                -4.08,
                0.03,
            ),
            converged(
                "extinction of a very large ball (1)",
                M,
                "2: the shadow counts twice (van de Hulst 1957)",
                large,
                2.0,
                0.04,
            ),
            measured(
                "optical depth of clean air at 550 nm (1)",
                S,
                "0.0973 at sea level (Bodhaine et al. 1999)",
                column(550.0),
                0.0973,
                1e-3,
            ),
            measured(
                "sky light at 450 nm over 650 nm per photon of the sun (1)",
                S,
                "about 4.4 for thin air: the reason the sky is blue",
                column(450.0) / column(650.0),
                4.45,
                0.1,
            ),
            invariant(
                "the lit end of the milky tank is bluer than the far end (1)",
                E,
                "extinction takes the blue out of the beam: read back from the picture",
                f64::from(u8::from(hue(first) > hue(last))),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Exponential integral E1 for x > 0.
fn e1(x: f64) -> f64 {
    // E1(x) = exp(-x) int_0^1 1 / (x - ln u) du
    (-x).exp()
        * integrate(0.0, 1.0, 400, |u| {
            let v = u * u;
            2.0 * u / (x - v.max(1e-300).ln())
        })
}

fn fog(p: &ParamSet) -> Result<LabOutput, LabError> {
    const X: &[&str] = &["PH-08-021"];
    const V: &[&str] = &["PH-08-022"];
    const B: &[&str] = &["PH-08-026"];
    let beta = p.si_value("optmat.existing_s08_a.fog_extinction")?;
    // Layer of optical depth 1 that scatters evenly and absorbs nothing, light from above.
    let rng = Rng::new(8_021, 0);
    let n = 200_000_u32;
    let (mut through, mut once) = (0.0, 0.0);
    for i in 0..n {
        let (mut z, mut mu) = (0.0, 1.0);
        for k in 0..1000 {
            z -= mu * rng.uniform_f64(i, k, 0).max(1e-300).ln();
            if z >= 1.0 || z < 0.0 {
                if z >= 1.0 {
                    through += 1.0;
                    if k <= 1 {
                        once += 1.0;
                    }
                }
                break;
            }
            mu = 2.0 * rng.uniform_f64(i, k, 1) - 1.0;
        }
    }
    let (through, once) = (through / f64::from(n), once / f64::from(n));
    // The same from the integral equation of the scattered light.
    let exact = {
        let m = 80;
        let h = 1.0 / m as f64;
        let x = |i: usize| (i as f64 + 0.5) * h;
        // Mean of E1 over one cell around a distance; the own cell in closed form.
        let near = 2.0 * integrate(0.0, 0.5 * h, 200, e1) / h;
        let kernel: Vec<f64> = (0..m)
            .map(|k| if k == 0 { near } else { e1(k as f64 * h) })
            .collect();
        let first: Vec<f64> = (0..m).map(|i| (-x(i)).exp()).collect();
        let mut s = first.clone();
        for _ in 0..200 {
            s = (0..m)
                .map(|i| {
                    first[i] + 0.5 * h * (0..m).map(|j| kernel[i.abs_diff(j)] * s[j]).sum::<f64>()
                })
                .collect();
        }
        // Escape downwards: E2 of the way left.
        let e2 = |t: f64| (-t).exp() - t * e1(t.max(1e-12));
        (-1.0_f64).exp() + 0.5 * h * (0..m).map(|i| s[i] * e2(1.0 - x(i))).sum::<f64>()
    };
    // Lamp in the fog, 20 m away: light scattered into the eye along each line of sight.
    let glow = |angle: f64, beta: f64| {
        let far = 20.0;
        integrate(0.0, 60.0, 600, |s| {
            let r2 = far * far + s * s - 2.0 * far * s * angle.cos();
            beta / (4.0 * PI) * (-beta * (s + r2.sqrt())).exp() / r2
        })
    };
    let rings: Vec<f64> = (0..=200)
        .map(|i| glow(0.004 + 0.35 * f64::from(i) / 200.0, beta))
        .collect();
    let lamp = xyz_of(|nm| planck(nm, 3000.0));
    let (w, h) = (192, 192);
    // Exposure: the glow 2 degrees from the lamp in the standard fog is at half of white.
    let half = glow(0.035, 0.05);
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        let a = 0.5 * f64::hypot(x - 0.5, y - 0.5);
        let direct = if a < 0.006 {
            50.0 * half * (-20.0 * beta).exp() / 0.37
        } else {
            0.0
        };
        let k = ((a - 0.004).max(0.0) / 0.35 * 200.0).min(199.0) as usize;
        lamp.map(|c| c / lamp[1] * (rings[k] + direct) * 0.5 / half)
    });
    Ok(LabOutput {
        images: vec![LabImage::from_xyz(
            "lamp_in_fog",
            "20 m 先の電球と、霧で散乱した光の輪（1 回だけの散乱）",
            w,
            h,
            &xyz,
            1.0,
        )?],
        series: vec![
            curve(
                "glow",
                "angle from the lamp (rad)",
                "brightness (1/m^2)",
                (0.01, 0.35, 60),
                |a| glow(a, beta),
            ),
            curve(
                "visibility",
                "extinction (1/m)",
                "range of sight, 2 % contrast (m)",
                (0.5 * beta, 2.0 * beta, 20),
                |b| 50.0_f64.ln() / b,
            ),
        ],
        checks: vec![
            converged(
                "light through a layer of optical depth 1 (1)",
                X,
                "random walks against the integral equation of the scattered light",
                through,
                exact,
                4e-3,
            ),
            invariant(
                "light through after at most one scattering is less than all of it by (1)",
                X,
                "the rest was scattered several times",
                f64::from(u8::from(through - once > 0.05)),
                1.0,
                0.0,
            ),
            converged(
                "glow in very thin fog over the closed form (1)",
                V,
                "beta / (4 pi) (pi - a + atan) / (D sin a) for a long line of sight",
                glow(0.3, 1e-9)
                    / (1e-9 / (4.0 * PI)
                        * ((60.0 / 20.0 / 0.3_f64.sin() - 0.3_f64.cos() / 0.3_f64.sin()).atan()
                            + (0.3_f64.cos() / 0.3_f64.sin()).atan())
                        / (20.0 * 0.3_f64.sin())),
                1.0,
                2e-3,
            ),
            measured(
                "range of sight in fog of 0.05 per metre (m)",
                B,
                "78 m: 3.912 over the extinction (Koschmieder 1924)",
                root(1.0, 1e4, |x| (-0.05 * x).exp() - 0.02)?,
                78.2,
                0.1,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "optmat.refraction",
            title: "光の伝搬、幾何光学、屈折、全反射",
            terms: &["PH-08-001", "PH-08-002", "PH-08-008", "PH-08-009"],
            params: &["optmat.existing_s08_a.view_angle"],
            run: surface,
        },
        Lab {
            id: "optmat.reflection",
            title: "反射、鏡面反射、拡散反射、吸収、透過",
            terms: &[
                "PH-08-005",
                "PH-08-006",
                "PH-08-007",
                "PH-08-010",
                "PH-08-011",
            ],
            params: &[
                "optmat.existing_s08_a.glass_index",
                "optmat.existing_s08_a.water_depth",
            ],
            run: reflection,
        },
        Lab {
            id: "optmat.small_particles",
            title: "レイリー散乱、ミー散乱、青空、消散",
            terms: &["PH-08-013", "PH-08-014", "PH-08-024", "PH-08-027"],
            params: &["optmat.existing_s08_a.droplet_radius"],
            run: particles,
        },
        Lab {
            id: "optmat.fog",
            title: "多重散乱、体積散乱、霧の中の光",
            terms: &["PH-08-021", "PH-08-022", "PH-08-026"],
            params: &["optmat.existing_s08_a.fog_extinction"],
            run: fog,
        },
    ]
}
