//! Photographic plates and films on a light box: what X-rays, atoms and scattered light leave behind.

use std::f64::consts::{LN_10, PI};

use echo_core::units::{Energy, Length, Temperature};
use echo_light::integrator::Primitive;
use echo_micro::quantum::ELECTRON_G_FACTOR;
use echo_micro::radiation::MEV_IN_J;
use echo_micro::radiation::bremsstrahlung::kramers_number_spectrum;
use echo_optmat::scattering::inelastic::{raman_intensity_ratio, raman_wavelength};

use super::kit::{film, laboratory, one_hit, panel, plastic, text};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{clear, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input};

/// Energies (keV) of the attenuation tables.
const KEV: [f64; 10] = [10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 150.0];
/// Mass attenuation coefficients, cm²/g: NIST XAAMDI (Hubbell & Seltzer), tables of the elements, checked
/// 2026-12-27.
const CARBON: [f64; 10] = [
    2.373, 0.8071, 0.4420, 0.2562, 0.2076, 0.1871, 0.1753, 0.1610, 0.1514, 0.1347,
];
const OXYGEN: [f64; 10] = [
    5.952, 1.836, 0.8651, 0.3779, 0.2585, 0.2132, 0.1907, 0.1678, 0.1551, 0.1361,
];
const ALUMINIUM: [f64; 10] = [
    26.23, 7.955, 3.441, 1.128, 0.5685, 0.3681, 0.2778, 0.2018, 0.1704, 0.1378,
];
const CALCIUM: [f64; 10] = [
    93.41, 29.79, 13.06, 4.080, 1.830, 1.019, 0.6578, 0.3656, 0.2571, 0.1674,
];
/// Densities, kg/m³: aragonite and aluminium.
const ARAGONITE: f64 = 2930.0;
const ALU: f64 = 2700.0;

/// Mass attenuation (m²/kg) at `kev`, straight between the points of the table on logarithmic scales.
fn attenuation(table: &[f64; 10], kev: f64) -> f64 {
    let i = KEV.iter().rposition(|&e| e <= kev).unwrap_or(0).min(8);
    let t = (kev / KEV[i]).ln() / (KEV[i + 1] / KEV[i]).ln();
    0.1 * table[i] * (table[i + 1] / table[i]).powf(t)
}

/// Aragonite, CaCO₃: shares by mass 40.04, 12.00 and 47.96 %.
fn aragonite(kev: f64) -> f64 {
    0.4004 * attenuation(&CALCIUM, kev)
        + 0.1200 * attenuation(&CARBON, kev)
        + 0.4796 * attenuation(&OXYGEN, kev)
}

/// Share of the energy of the rays of a tube at `kv` that gets through `mass` (kg/m²) of a body with the
/// attenuation `mu`. The braking radiation has Kramers's spectrum and has passed `filter` (kg/m²) of aluminium;
/// rays below 10 keV do not leave the tube.
///
/// Terms: PH-02-050, PH-07-030
fn transmitted(kv: f64, filter: f64, mass: f64, mu: impl Fn(f64) -> f64) -> f64 {
    let (n, lo) = (240, 10.0);
    let e0 = Energy::new(kv * 1e-3 * MEV_IN_J);
    let (mut all, mut left) = (0.0, 0.0);
    for i in 0..n {
        let kev = lo + (kv - lo) * (f64::from(i) + 0.5) / f64::from(n);
        let w = kev
            * kramers_number_spectrum(e0, Energy::new(kev * 1e-3 * MEV_IN_J))
            * (-filter * attenuation(&ALUMINIUM, kev)).exp();
        all += w;
        left += w * (-mass * mu(kev)).exp();
    }
    left / all
}

/// Way of the rays from the point `source` through a closed body, on the film `y = 0`, `|x| ≤ a`, `|z| ≤ b`: metres
/// at each of `nx × nz` places. Every face adds its distance, faces towards the source with a minus sign.
fn shadow(s: &Surf, source: V, (a, b): (f64, f64), (nx, nz): (usize, usize)) -> Vec<f64> {
    let mut out = vec![0.0; nx * nz];
    // Places on the film in pixels, and the height.
    let cast = |p: V| {
        let k = source.y / (source.y - p.y);
        let q = source + (p - source) * k;
        [
            // A hair beside the middle of the pixel: no ray runs through a corner of a face.
            (0.5 + 0.5 * q.x / a) * nx as f64 - 0.5 + 1.234_567e-4,
            (0.5 + 0.5 * q.z / b) * nz as f64 - 0.5 + 0.765_432e-4,
            1.0 / k,
        ]
    };
    for t in &s.t {
        let [p, q, r] = t.map(|i| cast(s.v[i as usize]));
        let area = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
        if area == 0.0 {
            continue;
        }
        let span = |k: usize, n: usize| {
            let lo = p[k].min(q[k]).min(r[k]).ceil().max(0.0) as usize;
            let hi = p[k].max(q[k]).max(r[k]).floor();
            (
                lo,
                if hi < 0.0 {
                    0
                } else {
                    (hi as usize + 1).min(n)
                },
            )
        };
        let ((x0, x1), (z0, z1)) = (span(0, nx), span(1, nz));
        for z in z0..z1 {
            for x in x0..x1 {
                let (px, pz) = (x as f64, z as f64);
                let wq = ((px - p[0]) * (r[1] - p[1]) - (pz - p[1]) * (r[0] - p[0])) / area;
                let wr = ((q[0] - p[0]) * (pz - p[1]) - (q[1] - p[1]) * (px - p[0])) / area;
                let wp = 1.0 - wq - wr;
                if wp > 0.0 && wq > 0.0 && wr > 0.0 {
                    let film = v(
                        a * (2.0 * (px + 0.5) / nx as f64 - 1.0),
                        0.0,
                        b * (2.0 * (pz + 0.5) / nz as f64 - 1.0),
                    );
                    // The reciprocal of the depth is linear on the picture of a flat face.
                    let depth = 1.0 / (wp / p[2] + wq / q[2] + wr / r[2]);
                    out[z * nx + x] += depth * (film - source).norm() * area.signum();
                }
            }
        }
    }
    out
}

/// Shell of a nautilus lying on its side: a tube that widens by the factor `grow` with every turn (Raup 1966),
/// with chamber walls. The outer edge of the opening is `big` from the axis.
fn nautilus(big: f64, grow: f64) -> Surf {
    let rate = grow.ln() / (2.0 * PI);
    let turns = 2.0 * PI * 2.9;
    // Section of the tube at the angle `a` before the opening: `q` from 0 (axis) to 1 (wall), around by `b`.
    let at = |a: f64, q: f64, b: f64, thin: f64| {
        let r = big * (-rate * a).exp();
        let inner = r / grow;
        let (mid, half) = (0.5 * (r + inner), 0.5 * (r - inner) - thin * r);
        // The shell is about half as thick as it is wide (unverified).
        let wide = 0.40 * r - thin * r;
        let (s, c) = b.sin_cos();
        let d = mid + half * q * c;
        v(d * a.cos(), wide * q * s, d * a.sin())
    };
    let mut s = Surf::default();
    // Wall 1.1 mm thick at the opening of a shell of 90 mm, thinner in proportion inside (unverified).
    let thin = 0.012;
    let (na, nb) = (900, 72);
    let wall = |thin: f64, out: bool| {
        Surf::grid(na, nb, false, |u, w| {
            let b = 2.0 * PI * if out { 1.0 - w } else { w };
            at(turns * u, 1.0, b, thin)
        })
    };
    s.add(wall(0.0, true));
    s.add(wall(thin, false));
    // Rim of the opening between the two walls, and the closed end.
    for (a, flip) in [(0.0, false), (turns, true)] {
        s.add(Surf::grid(1, nb, false, |u, w| {
            let u = if flip { 1.0 - u } else { u };
            at(a, 1.0, 2.0 * PI * w, thin * (1.0 - u))
        }));
    }
    // The animal lives in the last third of a turn; behind it a wall every 20°, hollow towards the opening.
    let mut a = 2.1;
    while a < turns - 0.3 {
        let r = big * (-rate * a).exp();
        let dish = |b: f64, q: f64| a + 0.34 * (1.0 - q * q) + 0.05 * (2.0 * b).cos() * q * q;
        let thick = 0.007 * r;
        for side in [0.0, 1.0] {
            s.add(Surf::grid(48, 14, false, |u, w| {
                let b = 2.0 * PI * if side > 0.0 { u } else { 1.0 - u };
                let q = 1.0 - w;
                let p = at(dish(b, q), q, b, thin);
                let along = v(-p.z, 0.0, p.x).normalized();
                p + along * (thick * side)
            }));
        }
        a += 20f64.to_radians();
    }
    s
}

/// Frame of a light box standing on the bench, tilted back, and the place of its window: corner and edges.
pub(super) fn light_box(w: f64, h: f64, tilt: f64) -> Result<(Vec<Primitive>, V, V, V), String> {
    let (s, c) = tilt.to_radians().sin_cos();
    let (ex, ey, ez) = (v(1.0, 0.0, 0.0), v(0.0, c, -s), v(0.0, s, c));
    let foot = v(0.0, 0.012, 0.0);
    let place = |p: V| foot + ex * p.x + ey * p.y + ez * p.z;
    let e = 0.022;
    let mut frame = Surf::default();
    for (x0, x1, y0, y1) in [
        (-0.5 * w - e, 0.5 * w + e, 0.0, e),
        (-0.5 * w - e, 0.5 * w + e, e + h, 2.0 * e + h),
        (-0.5 * w - e, -0.5 * w, e, e + h),
        (0.5 * w, 0.5 * w + e, e, e + h),
    ] {
        frame.add(Surf::block(v(x0, y0, -0.05), v(x1, y1, 0.008), 0.0015));
    }
    frame.add(Surf::block(
        v(-0.5 * w, e, -0.05),
        v(0.5 * w, e + h, -0.012),
        0.001,
    ));
    frame.map(place);
    let corner = place(v(-0.5 * w, e, 0.0));
    Ok((
        vec![frame.with(plastic([0.62, 0.63, 0.62], 521)?)?],
        corner,
        ex * w,
        ey * h,
    ))
}

fn xray_film(cx: &Cx) -> Result<Parts, String> {
    let kv = cx.get("voltage");
    let filter = 1e-3 * cx.get("filter") * ALU;
    let (w, h) = (0.24, 0.18);
    let (nx, nz) = (1600, 1200);
    let source = v(0.0, cx.get("distance"), 0.0);
    let half = (0.5 * w, 0.5 * h);
    let big = 0.5 * 1e-3 * cx.get("shell") / 0.78;
    let mut shell = nautilus(big, 3.2);
    let low = shell.v.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
    // The middle of the spiral outline lies left of its axis.
    shell.map(|p| v(p.x - 0.018, p.y - low + 0.001, p.z + 0.008));
    let shell = shadow(&shell, source, half, (nx, nz));
    // Stair of aluminium, 2 mm a step, that radiographers lay beside the thing.
    let mut stair = Surf::default();
    for i in 0..6 {
        let z = 0.066 - 0.022 * f64::from(i);
        stair.add(Surf::cuboid(
            v(0.092, 0.0, z - 0.022),
            v(0.110, 2e-3 * f64::from(i + 1), z),
        ));
    }
    let stair = shadow(&stair, source, half, (nx, nz));
    // Exposure behind each amount of matter, as tables: 0 to 10 cm of way.
    let (n, step) = (1200usize, 1e-4);
    let table = |density: f64, mu: &dyn Fn(f64) -> f64| -> Vec<f64> {
        (0..=n)
            .map(|i| transmitted(kv, filter, i as f64 * step * density, mu))
            .collect()
    };
    let lime = table(ARAGONITE, &aragonite);
    let alu = table(ALU, &|k| attenuation(&ALUMINIUM, k));
    let read = |t: &[f64], way: f64| {
        let x = (way / step).clamp(0.0, n as f64 - 1e-6);
        let i = x as usize;
        t[i] + (t[i + 1] - t[i]) * (x - i as f64)
    };
    // The exposure is chosen so that the bare film gets the density asked for.
    let (most, bare) = (3.8, cx.get("density").min(3.7));
    let dose = -(1.0 - bare / most).ln();
    let (mut parts, corner, eu, ev) = light_box(w, h, 14.0)?;
    let blackening = |u: f64, w: f64| {
        let i = ((u * nx as f64) as usize).min(nx - 1);
        let k = (((1.0 - w) * nz as f64) as usize).min(nz - 1);
        let k = k * nx + i;
        // 0.18: colour and veil of the base.
        0.18 + one_hit(most, dose * read(&lime, shell[k]) * read(&alu, stair[k]))
    };
    parts.push(film(
        corner,
        (eu, ev),
        (nx, nz),
        (cx.get("box"), [0.72, 0.86, 0.98]),
        blackening,
    )?);
    parts.extend(laboratory(0.5, 120.0)?);
    Ok(parts.into())
}

/// Constant of the deflection, m: `μ g L² / 4 k T`. An atom with the energy `E` lands `s k T / E` from the middle.
fn kick(cx: &Cx) -> Result<f64, String> {
    let magneton = cx.si("const.e")? * cx.si("const.hbar")? / (2.0 * cx.si("const.m_e")?);
    let moment = 0.5 * ELECTRON_G_FACTOR * magneton;
    let long = 1e-2 * cx.get("magnet");
    Ok(moment * cx.get("gradient") * long * long
        / (4.0 * cx.si("const.k_B")? * cx.get("temperature")))
}

/// Atoms per metre at the distance `z` on one side: the energies of a beam from an oven go as
/// `E exp(−E/kT)`, and `z = s kT/E`. Half of the atoms go to each side.
///
/// Terms: PH-02-019
fn landed(z: f64, s: f64) -> f64 {
    let x = s / z.abs().max(1e-12);
    0.5 * x * x / z.abs().max(1e-12) * (-x).exp()
}

/// Gradient of the strength of the field across the gap, relative to that in the middle. Near a pole with an edge
/// of 90° the field goes with the distance to the edge as `r^(−1/3)` (potential in a wedge); the beam runs at the
/// distance `edge` from it. The other pole is left out.
fn gradient(y: f64, edge: f64) -> f64 {
    let strength = |y: f64, z: f64| y.hypot(z).powf(-1.0 / 3.0);
    let slope = |y: f64| {
        let d = 1e-4 * edge;
        (strength(y, edge - d) - strength(y, edge + d)) / (2.0 * d)
    };
    slope(y) / slope(0.0)
}

fn stern_gerlach(cx: &Cx) -> Result<Parts, String> {
    let s = kick(cx)?;
    let (tall, slit) = (0.8e-3, 1e-3 * cx.get("slit"));
    let a = 1e-3 * cx.get("edge");
    // Density along z at each y, smeared by the width of the slit; table of 200 × 1200.
    let (ny, nz, reach) = (200usize, 1200usize, 0.6e-3);
    let dz = 2.0 * reach / nz as f64;
    let mut stain = vec![0.0; ny * nz];
    for j in 0..ny {
        let y = tall * ((j as f64 + 0.5) / ny as f64 - 0.5);
        let sj = s * gradient(y, a);
        let raw: Vec<f64> = (0..nz)
            .map(|i| landed((i as f64 + 0.5) * dz - reach, sj))
            .collect();
        for (i, out) in stain[j * nz..(j + 1) * nz].iter_mut().enumerate() {
            let m = (0.5 * slit / dz) as usize;
            let (from, to) = (i.saturating_sub(m), (i + m + 1).min(nz));
            *out = raw[from..to].iter().sum::<f64>() / (2 * m + 1) as f64;
        }
    }
    let line = 1.0 / slit;
    let read = |y: f64, z: f64| {
        if y.abs() >= 0.5 * tall || z.abs() >= reach {
            return 0.0;
        }
        let j = ((y / tall + 0.5) * ny as f64) as usize;
        let i = (((z + reach) / dz) as usize).min(nz - 1);
        stain[j.min(ny - 1) * nz + i]
    };
    // Silver blackens in proportion to its amount. The run is so long that the undivided beam gives the density
    // asked for.
    let k = cx.get("density") / line;
    let (hx, hz) = (2.6e-3, 2.0e-3);
    let blackening = |x: f64, z: f64| {
        let edge = |d: f64| 1.0 / (1.0 + (d / 6e-6).exp());
        let bare = line * edge((x + 1.0e-3).abs() - 0.5 * slit) * edge(z.abs() - 0.5 * tall);
        let split = read(z, x - 0.9e-3);
        // Uneven glass and a haze of stray silver: noise.
        let haze = 0.02 + 0.012 * noise(5, v(x, z, 0.0) * 4000.0, 4);
        haze + k * (bare + split)
    };
    let thick = 1.0e-3;
    let picture = film(
        v(-hx, 0.0, hz),
        (v(2.0 * hx, 0.0, 0.0), v(0.0, 0.0, -2.0 * hz)),
        (2000, 1540),
        (cx.get("box"), [0.93, 0.91, 0.84]),
        |u, w| blackening(hx * (2.0 * u - 1.0), hz * (1.0 - 2.0 * w)),
    )?;
    // Hair of 0.08 mm on the glass, for the size.
    let hair: Vec<V> = (0..=60)
        .map(|i| {
            let t = f64::from(i) / 60.0;
            v(
                -2.7e-3 + 5.4e-3 * t,
                thick + 5e-5,
                1.05e-3 + 0.35e-3 * (2.6 * t).sin(),
            )
        })
        .collect();
    let opal = Surf::grid(1, 1, false, |a, b| {
        v(0.02 * (2.0 * a - 1.0), -2e-5, 0.02 * (1.0 - 2.0 * b))
    });
    Ok(vec![
        picture,
        opal.with(matte([0.7; 3]).with_emission_spectrum(super::kit::white(0.85 * cx.get("box"))))?,
        Surf::block(v(-hx, 2e-5, -hz), v(hx, thick, hz), 6e-5).with(clear("N-BK7")?)?,
        Surf::tube(&hair, 24, |_| 4e-5).round(matte([0.035, 0.018, 0.01]))?,
        panel(v(-0.03, 0.05, -0.02), v(0.0, 0.0, 0.0), 0.012, 900.0)?,
    ]
    .into())
}

/// Lines of carbon tetrachloride: shift (1/cm) and strength (relative, unverified). The shifts are those of the
/// textbooks (218, 314, 459, 762, 790; unverified).
const TETRACHLORIDE: [(f64, f64); 5] = [
    (218.0, 0.75),
    (314.0, 0.85),
    (459.0, 1.0),
    (762.0, 0.2),
    (790.0, 0.2),
];
/// Mercury lamp around the blue line, nm (NIST) and strength (relative, unverified).
const MERCURY: [(f64, f64); 3] = [(435.833, 1.0), (434.749, 0.10), (433.922, 0.06)];

/// Light on the plate at `nm`: each line of the lamp comes back unchanged and, much weaker, shifted by the
/// vibrations of the molecules. `sharp` is the width of the picture of the slit.
///
/// Terms: PH-08-015, PH-08-018
fn raman_spectrum(cx: &Cx, sharp: f64) -> Result<Vec<(f64, f64)>, String> {
    let kelvin = Temperature::new(273.15 + cx.get("celsius"));
    let weak = 10f64.powf(cx.get("weak"));
    let planck = cx.planck()?;
    let mut out = Vec::new();
    for (nm, w) in MERCURY {
        out.push((nm, w));
        let from = Length::new(nm * 1e-9);
        for (shift, strength) in TETRACHLORIDE {
            let shift = shift * 100.0;
            let at = |stokes| {
                raman_wavelength(from, shift, stokes)
                    .map(|l| l.value() * 1e9)
                    .map_err(text)
            };
            let ratio = raman_intensity_ratio(from, shift, kelvin, &planck).map_err(text)?;
            out.push((at(true)?, w * strength * weak));
            out.push((at(false)?, w * strength * weak * ratio));
        }
    }
    debug_assert!(sharp > 0.0);
    Ok(out)
}

fn raman_plate(cx: &Cx) -> Result<Parts, String> {
    let (w, h) = (0.12, 0.045);
    // The plate covers 413 to 459 nm: 0.39 nm to a millimetre.
    let (from, to) = (413.0, 459.0);
    let sharp = cx.get("slit");
    let scattered = raman_spectrum(cx, sharp)?;
    let light = |list: &[(f64, f64)], nm: f64| -> f64 {
        list.iter()
            .map(|(at, w)| {
                let d = (nm - at) / sharp;
                // Light astray in the instrument: wings of the picture of a slit.
                w * ((-0.5 * d * d).exp() + 3e-5 / (1.0 + (0.1 * d).powi(2)))
            })
            .sum()
    };
    let n = 4000usize;
    let lamp: Vec<(f64, f64)> = MERCURY.to_vec();
    let at = |i: usize| from + (to - from) * (i as f64 + 0.5) / n as f64;
    let strips: [Vec<f64>; 2] =
        [&lamp, &scattered].map(|l| (0..n).map(|i| light(l, at(i))).collect());
    let long = 10f64.powf(cx.get("exposure"));
    let (mut parts, corner, eu, ev) = light_box(w, h, 20.0)?;
    let blackening = |u: f64, y: f64| {
        let i = ((u * n as f64) as usize).min(n - 1);
        // The lamp alone, a short time, above; the light from the liquid, a long time, below.
        let (inside, x) = if y > 0.56 {
            ((y - 0.72).abs() < 0.10, 3.0 * strips[0][i])
        } else {
            ((y - 0.36).abs() < 0.17, long * strips[1][i])
        };
        let x = if inside { x } else { 0.0 };
        // Straight part and shoulder of the curve of Hurter and Driffield, contrast 1.6.
        let d = 1.6 * (1.0 + x).ln() / LN_10;
        // Grains of the emulsion: noise.
        let grain = noise(9, v(u * 2600.0, y * 1000.0, 0.0), 1);
        0.10 + 0.02 * grain + 3.0 * (1.0 - (-d / 3.0).exp()) * (1.0 + 0.10 * grain)
    };
    parts.push(film(
        corner,
        (eu, ev),
        (n, 1500),
        (cx.get("box"), [0.95, 0.92, 0.84]),
        blackening,
    )?);
    // Two steel springs hold the plate.
    let up = ev.normalized();
    let out = eu.normalized().cross(up);
    for s in [0.06, 0.94] {
        let p = corner + eu * s + ev + out * 0.0015;
        parts.push(
            Surf::tube(
                &[p + up * 0.012 + out * 0.006, p - up * 0.004, p - up * 0.007],
                16,
                |_| 0.0012,
            )
            .round(metal("Fe", 0.15)?)?,
        );
    }
    parts.extend(laboratory(0.45, 120.0)?);
    Ok(parts.into())
}

pub(crate) const XRAY: Phenomenon = Phenomenon {
    id: "xray_film",
    label: "オウムガイの X 線写真",
    group: Group::Electric,
    terms: &["PH-02-050", "PH-07-030"],
    about: "電子を金属に当てて止めると出る X 線（クラマースの式の連続スペクトル）が、貝殻とアルミの階段（2 mm ずつ）を通って弱まり、フィルムを黒くする。通る長さは形から光線ごとに求め、弱まり方は NIST の表の炭酸カルシウムとアルミの値。殻は一回りごとに 3.2 倍になる管で、壁と仕切りの厚さ・間隔は代表的な値（照合していない）。フィルムの黒さは粒に 1 回当たれば現像される式。陽極が自分の弱い X 線を吸うこと、特性 X 線、散乱線は入れていないので、50 kV の半価層は規格の線質（1.78 mm）より約 14 % 小さい",
    inputs: &[
        input("voltage", "管電圧", "kV", 50.0, 20.0, 150.0),
        input("filter", "管のアルミの板", "mm", 1.0, 0.0, 10.0),
        input("distance", "線源からフィルムまで", "m", 1.0, 0.3, 3.0),
        input("shell", "殻の直径", "mm", 145.0, 40.0, 160.0),
        input("density", "何もない所の黒さ", "1", 2.8, 0.5, 3.6),
        input("box", "光る箱の輝度", "cd/m²", 2500.0, 100.0, 6000.0),
    ],
    duration: None,
    view: View::new([0.03, 0.17, 0.46], [0.0, 0.108, -0.02], 30.0, Light::Void),
    build: xray_film,
};

pub(crate) const STERN_GERLACH: Phenomenon = Phenomenon {
    id: "stern_gerlach",
    label: "二つに分かれた銀の原子線",
    group: Group::Electric,
    terms: &["PH-02-019"],
    about: "炉から出た銀の原子線を、強さにむらのある磁石のすき間に通してガラス板に当てた跡（シュテルンとゲルラッハ、1922 年）。左は磁石なしの 1 本の線、右は磁石あり。電子のスピンは磁場の向きに 2 通りしかないので、線は二つに割れ、間には銀がほとんど来ない。離れ方は磁気モーメント・磁場の傾き・炉の温度から計算し、速さの広がりで外へぼける。端ですぼまるのは、刃先から離れるほど磁場の傾きが弱まるから（直角の角のまわりの場。向かいの極と、刃先に近い側ほど強く曲がる左右の差は入れていない。刃先までの距離は決めた値）。硫化して黒くした銀の濃さは決めた値。左右を 1 枚に並べた。手前の太い線は大きさを比べる髪の毛（0.08 mm）",
    inputs: &[
        input("gradient", "磁場の傾き", "T/m", 1500.0, 0.0, 5000.0),
        input("magnet", "磁石の長さ", "cm", 3.5, 1.0, 10.0),
        input("temperature", "炉の温度", "K", 1320.0, 1000.0, 2000.0),
        input("slit", "すき間の幅", "mm", 0.04, 0.01, 0.2),
        input("edge", "磁石の刃先からの距離", "mm", 0.35, 0.1, 3.0),
        input("density", "分かれない線の黒さ", "1", 6.0, 0.1, 20.0),
        input("box", "下の光る板の輝度", "cd/m²", 1500.0, 100.0, 6000.0),
    ],
    duration: None,
    view: View::new([0.0, 0.0185, 0.0105], [0.0, 0.0, 0.0], 12.0, Light::Void),
    build: stern_gerlach,
};

pub(crate) const RAMAN: Phenomenon = Phenomenon {
    id: "raman_plate",
    label: "ラマン線の写真乾板",
    group: Group::Light,
    terms: &["PH-08-015", "PH-08-018"],
    about: "水銀灯の青い線（435.8 nm）を四塩化炭素に当て、横へ出た光を分光器で分けた乾板（黒いほど光が当たった所）。上は灯だけ、下は液からの光を長く写したもの。元の線の両側に、分子の振動の分だけ波長のずれた弱い線が並ぶ。長い波長の側（右）が濃く、短い側は振動している分子の割合だけ薄い。ずれと濃さの比は計算、線どうしの強さと、元の線に対する弱さは代表値（照合していない）。乾板の粒は乱数",
    inputs: &[
        input("celsius", "液の温度", "°C", 20.0, -20.0, 75.0),
        input(
            "weak",
            "元の線に対する強さ（10 のべき）",
            "1",
            -3.0,
            -6.0,
            -1.0,
        ),
        input("exposure", "写した時間（10 のべき）", "1", 3.4, 0.0, 6.0),
        input("slit", "線の幅", "nm", 0.09, 0.02, 1.0),
        input("box", "光る箱の輝度", "cd/m²", 1500.0, 100.0, 6000.0),
    ],
    duration: None,
    view: View::new([0.012, 0.085, 0.19], [0.0, 0.041, 0.0], 30.0, Light::Void),
    build: raman_plate,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library;

    fn with(p: &Phenomenon, given: &[(&str, f64)]) -> Cx<'static> {
        let given: Vec<(String, f64)> = given.iter().map(|(k, x)| ((*k).into(), *x)).collect();
        Cx::new(library::params(), p.inputs, &given, 0.0).unwrap()
    }

    /// Way through a ball and a block, against geometry.
    #[test]
    fn shadows_have_the_length_of_the_way() {
        let r = 0.02;
        let mut ball = Surf::lathe(
            &(0..=200)
                .map(|i| {
                    let a = PI * (f64::from(i) / 200.0 - 0.5);
                    ((r * a.cos()).max(0.0), r * a.sin())
                })
                .collect::<Vec<_>>(),
            256,
        );
        ball.map(|p| p + v(0.0, 0.03, 0.0));
        let source = v(0.0, 1.0, 0.0);
        let n = 101;
        let s = shadow(&ball, source, (0.05, 0.05), (n, n));
        assert!(
            (s[50 * n + 50] / (2.0 * r) - 1.0).abs() < 0.002,
            "{}",
            s[50 * n + 50]
        );
        // A ray that passes the middle at the distance d crosses 2√(r² − d²).
        let x = 0.05 * (2.0 * 65.5 / n as f64 - 1.0);
        let d = 0.97 * x / x.hypot(1.0);
        let way = 2.0 * (r * r - d * d).sqrt();
        assert!(
            (s[50 * n + 65] / way - 1.0).abs() < 0.005,
            "{} {way}",
            s[50 * n + 65]
        );
        assert!(s.iter().all(|&w| w > -1e-9 && w < 0.0402));
        let block = Surf::cuboid(v(-0.02, 0.0, -0.02), v(0.02, 0.01, 0.02));
        let s = shadow(&block, source, (0.05, 0.05), (n, n));
        assert!((s[50 * n + 50] - 0.01).abs() < 1e-9);
    }

    /// Radiation quality RQR 3 of IEC 61267: 50 kV, half-value layer 1.78 mm of aluminium for the energy given to
    /// air (1.8 mm in the copy that was checked), behind about 2.5 mm of aluminium in all (unverified). Kramers's
    /// spectrum leaves out that the anode swallows its own soft rays, so the model must come out softer, not harder.
    #[test]
    fn matter_weakens_the_rays() {
        /// Energy absorption of air, cm²/g (NIST XAAMDI, checked 2026-12-27).
        const AIR: [f64; 10] = [
            4.742, 1.334, 0.5389, 0.1537, 0.06833, 0.04098, 0.03041, 0.02407, 0.02325, 0.02496,
        ];
        let filter = 2.5e-3 * ALU;
        // Energy taken up by a thin sheet of air behind the aluminium.
        let kerma = |mm: f64| {
            let way = mm * 1e-3 * ALU;
            let thin = 1e-4;
            let t = |air: f64| {
                transmitted(50.0, filter, 1.0, |k| {
                    way * attenuation(&ALUMINIUM, k) + air * attenuation(&AIR, k)
                })
            };
            (t(0.0) - t(thin)) / thin
        };
        let half = (100..400)
            .map(|i| 0.01 * f64::from(i))
            .find(|&mm| kerma(mm) < 0.5 * kerma(0.0))
            .unwrap();
        assert!((0.8..1.0).contains(&(half / 1.78)), "{half}");
        // Aragonite takes more than aluminium of the same weight: calcium.
        assert!(aragonite(40.0) > 1.3 * attenuation(&ALUMINIUM, 40.0));
    }

    /// In 1922 the two lines lay 0.2 mm apart; the density of atoms is highest at a third of the constant, and all
    /// atoms land somewhere.
    #[test]
    fn silver_splits_by_a_fifth_of_a_millimetre() {
        let s = kick(&with(&STERN_GERLACH, &[])).unwrap();
        let dz = 1e-7;
        let list: Vec<f64> = (0..400_000)
            .map(|i| landed((f64::from(i) + 0.5) * dz, s))
            .collect();
        let top = (0..list.len())
            .max_by(|&a, &b| list[a].total_cmp(&list[b]))
            .unwrap();
        let apart = 2.0 * (top as f64 + 0.5) * dz;
        assert!((0.10e-3..0.25e-3).contains(&apart), "{apart}");
        let all = 2.0 * list.iter().sum::<f64>() * dz;
        assert!((all - 1.0).abs() < 0.01, "{all}");
        // z r^(−7/3) at 45° beside the edge: 2^(−7/6).
        assert!((gradient(1e-3, 1e-3) - 0.4454).abs() < 1e-3);
    }

    /// Shifted lines of the blue mercury line in CCl₄: 459 1/cm to the red is 444.7 nm. The ratio of the sides is
    /// Boltzmann's factor times the fourth power of the frequencies.
    #[test]
    fn lines_shift_by_the_vibration() {
        let list = raman_spectrum(&with(&RAMAN, &[]), 0.1).unwrap();
        let near = |nm: f64| {
            list.iter()
                .min_by(|a, b| (a.0 - nm).abs().total_cmp(&(b.0 - nm).abs()))
                .unwrap()
        };
        let (red, blue) = (near(444.73), near(427.28));
        assert!((red.0 - 444.73).abs() < 0.02 && (blue.0 - 427.28).abs() < 0.02);
        let (nu, d) = (1e7f64 / 435.833, 459.0f64);
        let ratio = ((nu + d) / (nu - d)).powi(4) * (-1.438_777 * d / 293.15).exp();
        assert!((blue.1 / red.1 / ratio - 1.0).abs() < 1e-3);
    }
}
