//! Glass and crystals that break: a window hit by a ball, a tumbler that cannot take the heat, and
//! calcite that splits along its planes.

use std::f64::consts::PI;

use echo_continuum::fracture_modes::FractureEnergy;
use echo_continuum::fracture_modes::fragmentation::preferred_cleavage_plane;
use echo_continuum::fracture_modes::thermal::{constrained_thermal_stress, quench_1d};
use echo_continuum::inelastic::fracture::{StressIntensity, critical_stress};
use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Length, Pressure, Temperature, Time};
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::extended::grain::Grain;
use echo_light::integrator::{Material, Primitive};
use echo_optmat::dispersion::Glass;

use super::{clip, medium, plate, shrink, text};
use crate::home::{Hanging, curtain};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{Kit, fractal, grain};
use crate::surfaces::{bare, clear, layer};
use crate::{Cx, Parts, Placement, rgb, stuff};

/// Young's modulus, Poisson's ratio and density of soda-lime glass (common handbook values).
const E: f64 = 70.0e9;
const NU: f64 = 0.23;
const RHO: f64 = 2500.0;
/// Fracture toughness of soda-lime glass, Pa √m (0.7 to 0.8 MPa √m in handbooks).
const K_IC: f64 = 0.75e6;

/// Bending stiffness of a plate, N m.
pub(super) fn stiffness(thick: f64) -> f64 {
    E * thick.powi(3) / (12.0 * (1.0 - NU * NU))
}

/// Strength (Pa) of glass whose worst scratch has the half length `flaw` (m): the stress at the tip of the
/// scratch reaches the toughness.
pub(super) fn strength(flaw: f64) -> Result<f64, String> {
    let k = StressIntensity::new(K_IC).map_err(text)?;
    Ok(critical_stress(k, Length::new(flaw)).value())
}

/// Largest bending stress (Pa) that a ball of the mass `m` and the speed `u` makes in a wide plate. The
/// plate takes up the push like a damper of the strength `8 √(D ρ h)` (Zener 1941); the ball is a spring.
pub(super) fn impact_stress(m: f64, u: f64, thick: f64) -> f64 {
    let d = stiffness(thick);
    let plate = 8.0 * (d * RHO * thick).sqrt();
    // Stiffness of a hard leather ball (order of magnitude, unverified).
    let ball = (1.0e6 * m).sqrt();
    let force = u / (1.0 / plate + 1.0 / ball);
    // Load on a disc of the radius `a` in a plate that is bent out to `far` after a millisecond
    // (Timoshenko & Woinowsky-Krieger, *Theory of Plates and Shells*).
    let a: f64 = 0.015;
    let far = 2.0 * (d / (RHO * thick)).powf(0.25) * 1.0e-3f64.sqrt();
    3.0 * force / (2.0 * PI * thick * thick) * ((1.0 + NU) * (far / a).ln() + 1.0)
}

/// Pieces of a pane `lo..hi` that was hit at the origin: outlines, and the ring that each belongs to.
/// Cracks run out from the blow; the wedges between them bend and snap across.
pub(super) fn star(
    lo: [f64; 2],
    hi: [f64; 2],
    cracks: usize,
    first: f64,
    seed: u64,
) -> Vec<(Vec<[f64; 2]>, usize)> {
    let rng = Rng::new(seed, 0x61A5);
    let u = |i: u32, k: u32| rng.uniform_f64(i, 1, k);
    let n = cracks.max(3);
    let far = [lo[0], lo[1], hi[0], hi[1]]
        .iter()
        .fold(0.0f64, |m, x| m.max(x.abs()))
        * 1.6;
    // Crack number `i` in half steps: the odd ones begin farther out, where a wedge has become wide.
    let start: Vec<f64> = (0..n)
        .map(|i| (i as f64 + 0.62 * (u(i as u32, 0) - 0.5)) * 2.0 * PI / n as f64)
        .collect();
    let whole = |i: usize| start[i % n] + 2.0 * PI * (i / n) as f64;
    let wander = |i: usize, r: f64| {
        let q = v(i as f64 * 7.3, r / 0.11, 0.0);
        (0.11 * noise(seed + 5, q, 3) * (r / 0.05).min(1.0)) / (1.0 + 2.0 * r)
    };
    let main = |i: usize, r: f64| whole(i) + wander(i % n, r);
    let fork: Vec<f64> = (0..n).map(|i| 0.13 + 0.16 * u(i as u32, 3)).collect();
    let half = |i: usize, r: f64| {
        let (a, b) = (main(i, r), main(i + 1, r));
        // A fork leaves one of its neighbours at a small angle and turns to the middle.
        let q = ((r - fork[i % n]) / 0.12).clamp(0.0, 1.0);
        let side = if u(i as u32 % n as u32, 4) < 0.5 {
            0.0
        } else {
            1.0
        };
        let share = side + (0.5 - side) * q.powf(0.6);
        a + (b - a) * share + wander(i % n + 100, r) * 0.4 * q
    };
    let mut out = Vec::new();
    for (i, &s) in fork.iter().enumerate() {
        let wedge = main(i + 1, 0.2) - main(i, 0.2);
        let forks = wedge * 0.3 > 0.09;
        // Cracks across: each wedge breaks at its own distances.
        let mut rings = vec![0.0];
        let mut r = first * (0.75 + 0.9 * u(i as u32, 10));
        let mut k = 0;
        while r < far {
            rings.push(r);
            k += 1;
            r *= 1.55 + 0.9 * u(i as u32, 10 + k);
            if k >= 3 {
                break;
            }
        }
        rings.push(far);
        for (ring, w) in rings.windows(2).enumerate() {
            type Side<'a> = Box<dyn Fn(f64) -> f64 + 'a>;
            let mut cells: Vec<(f64, f64, Side, Side)> = Vec::new();
            let (a, b) = (w[0], w[1]);
            if forks && b > s {
                if a < s {
                    // The fork splits the outer part of this piece from its neighbour's side.
                    cells.push((a, s, Box::new(|r| main(i, r)), Box::new(|r| main(i + 1, r))));
                }
                let a = a.max(s);
                cells.push((a, b, Box::new(|r| main(i, r)), Box::new(|r| half(i, r))));
                cells.push((a, b, Box::new(|r| half(i, r)), Box::new(|r| main(i + 1, r))));
            } else {
                cells.push((a, b, Box::new(|r| main(i, r)), Box::new(|r| main(i + 1, r))));
            }
            for (a, b, left, right) in cells {
                let steps = (((b.min(0.9) - a) / 0.007).ceil() as usize).clamp(2, 90);
                let at = |q: usize| a + (b - a) * (q as f64 / steps as f64).powf(1.3);
                let xy = |r: f64, t: f64| [r * t.cos(), r * t.sin()];
                let mut p: Vec<[f64; 2]> = Vec::new();
                let across = |r: f64, out: &mut Vec<[f64; 2]>| {
                    let (s, e) = (xy(r, left(r)), xy(r, right(r)));
                    let long = (e[0] - s[0]).hypot(e[1] - s[1]);
                    let m = 10;
                    for q in 1..m {
                        let t = f64::from(q) / f64::from(m);
                        let bow = 0.05
                            * long
                            * noise(seed + 9, v(r * 40.0, i as f64, 3.0 * t), 2)
                            * (PI * t).sin();
                        let c = [s[0] + (e[0] - s[0]) * t, s[1] + (e[1] - s[1]) * t];
                        let d = c[0].hypot(c[1]).max(1e-9);
                        out.push([c[0] * (1.0 + bow / d), c[1] * (1.0 + bow / d)]);
                    }
                };
                for q in 0..=steps {
                    p.push(xy(at(q), left(at(q))));
                }
                // Outer end from left to right, then back along the right side.
                across(b, &mut p);
                for q in (0..=steps).rev() {
                    p.push(xy(at(q), right(at(q))));
                }
                if a > 0.0 {
                    let mut inner = Vec::new();
                    across(a, &mut inner);
                    p.extend(inner.into_iter().rev());
                }
                let p = clip(&p, lo, hi);
                let p = shrink(&p, 1.0e-4);
                if p.len() >= 3 {
                    out.push((p, ring));
                }
            }
        }
    }
    out
}

/// Broken edge of a pane: the ridges and steps that a fast crack leaves scatter the light.
fn hackle() -> Result<Material, String> {
    Kit {
        tones: vec![
            rgb::reflectance([0.34, 0.42, 0.38]),
            rgb::reflectance([0.72, 0.78, 0.75]),
        ],
        tone: grain(0.5, (0.0, 1.0), vec![fractal([0.004; 3], 5, 0.9, 507)]),
        index: 1.52,
        alpha: Grain::even(0.3),
        relief: None,
        through: 0.5,
        lying: false,
    }
    .made()
}

/// Mean of the corners.
fn centre(p: &[[f64; 2]]) -> [f64; 2] {
    let n = p.len() as f64;
    p.iter()
        .fold([0.0; 2], |m, q| [m[0] + q[0] / n, m[1] + q[1] / n])
}

pub(super) fn broken_window(cx: &Cx) -> Result<Parts, String> {
    let speed = cx.get("speed");
    let mass = 1e-3 * cx.get("mass");
    let thick = 1e-3 * cx.get("thickness");
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xB4EA);
    let limit = strength(1e-6 * cx.get("flaw"))? * cx.si("continuum.fracture.toughness.scale")?;
    let broken = impact_stress(mass, speed, thick) > limit;
    // The number of cracks grows with the root of the speed (Vandenberghe, Vermorel & Villermaux 2013,
    // *PRL* 110, 174302); the factor is chosen after photographs (unverified).
    let cracks = (3.3 * speed.sqrt()).round() as usize;
    let ball = 0.0365;
    // Casement of two panes in a brick wall. The ball came from outside.
    let (wide, high) = (0.52, 0.86);
    let at = v(0.30, 1.40, 0.0);
    let hit = [-0.04, 0.05];
    let lo = [-0.5 * wide - hit[0], -0.5 * high - hit[1]];
    let hi = [0.5 * wide - hit[0], 0.5 * high - hit[1]];
    let move_to = |p: V| p + at + v(hit[0], hit[1], 0.0);
    let mut panes = Surf::default();
    // The faces of a flat pane send light on in its old direction: one surface with the reflections and the
    // way of a layer of glass stands for both. The rims follow the faces in the list of triangles.
    let mut rims = Surf::default();
    let mut add = |mut s: Surf, corners: usize| {
        let rim = s.t.split_off(s.t.len() - 2 * corners);
        rims.add(Surf {
            v: s.v.clone(),
            t: rim,
        });
        s.t.retain(|t| (t[0] as usize) < corners);
        panes.add(s);
    };
    if broken {
        for (i, (p, ring)) in star(lo, hi, cracks, 1.25 * ball, seed)
            .into_iter()
            .enumerate()
        {
            let u = |k| rng.uniform_f64(i as u32, 2, k);
            let c = centre(&p);
            // The ball takes the inner pieces along. Of the next ones those fall that lose their hold.
            let gone = {
                let way = c[1].atan2(c[0]);
                let loose = noise(seed + 3, v(1.6 * way.cos(), 1.6 * way.sin(), 0.0), 2);
                ring == 0 || ring == 1 && loose > 0.0 || ring == 2 && loose > 0.45 && u(0) < 0.4
            };
            let mut s = plate(&p, thick);
            let tilt = [0.034 * (u(1) - 0.5), 0.034 * (u(2) - 0.5)];
            let c = v(c[0], c[1], 0.0);
            if !gone {
                s.map(|q| {
                    let d = q - c;
                    move_to(c + v(d.x, d.y, d.z + d.x * tilt[0] + d.y * tilt[1]))
                });
                add(s, p.len());
            } else if ring > 0 && u(3) < 0.6 {
                // On the sill outside.
                let (sin, cos) = (2.0 * PI * u(4)).sin_cos();
                let size = p
                    .iter()
                    .fold(0.0f64, |m, q| m.max((q[0] - c.x).hypot(q[1] - c.y)));
                if size < 0.055 {
                    let to = v(
                        at.x - 0.17 + 0.34 * u(5),
                        at.y - 0.5 * high - 0.049 + 0.5 * thick + 0.004 * u(6),
                        0.085 + 0.03 * u(7),
                    );
                    s.map(|q| {
                        let d = q - c;
                        let (a, b) = (d.x * cos - d.y * sin, d.x * sin + d.y * cos);
                        to + v(a, d.z - 0.05 * b, b * 0.8)
                    });
                    add(s, p.len());
                }
            }
        }
    } else {
        let mut whole = plate(&[lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]], thick);
        whole.map(move_to);
        add(whole, 4);
    }
    // The other casement.
    let (x, y) = (0.5 * wide, 0.5 * high);
    let mut whole = plate(&[[-x, -y], [x, -y], [x, y], [-x, y]], thick);
    whole.map(|p| p + v(-at.x, at.y, 0.0));
    add(whole, 4);
    // Wall with the opening, frame and room.
    let bar = |a: V, b: V| Surf::block(a, b, 0.003);
    let (w, h) = (0.62, 0.5);
    let (y0, y1) = (at.y - h, at.y + h);
    let (back, front) = (-0.12, 0.13);
    let mut wall = Surf::default();
    for (a, b) in [
        (v(-3.0, 0.0, back), v(-w, 3.4, front)),
        (v(w, 0.0, back), v(3.0, 3.4, front)),
        (v(-w, 0.0, back), v(w, y0 - 0.05, front)),
        (v(-w, y1, back), v(w, 3.4, front)),
    ] {
        wall.add(Surf::cuboid(a, b));
    }
    let sill = bar(
        v(-w - 0.05, y0 - 0.05, -0.05),
        v(w + 0.05, y0, front + 0.04),
    );
    let mut frame = Surf::default();
    let (d0, d1) = (-0.03, 0.028);
    let f = 0.5 * high;
    for (a, b) in [
        (v(-w, y0, d0), v(w, at.y - f + 0.008, d1)),
        (v(-w, at.y + f - 0.008, d0), v(w, y1, d1)),
        (v(-w, y0, d0), v(-at.x - 0.5 * wide + 0.008, y1, d1)),
        (v(at.x + 0.5 * wide - 0.008, y0, d0), v(w, y1, d1)),
        (
            v(-at.x + 0.5 * wide - 0.008, y0, d0),
            v(at.x - 0.5 * wide + 0.008, y1, d1),
        ),
    ] {
        frame.add(bar(a, b));
    }
    let mut room = Surf::default();
    for (a, b) in [
        (v(-3.0, -0.1, -3.4), v(3.0, 0.0, back)),
        (v(-3.0, 2.7, -3.4), v(3.0, 2.8, back)),
        (v(-3.0, 0.0, -3.5), v(3.0, 2.7, -3.4)),
        (v(-3.1, 0.0, -3.4), v(-3.0, 2.7, back)),
        (v(3.0, 0.0, -3.4), v(3.1, 2.7, back)),
    ] {
        room.add(Surf::cuboid(a, b));
    }
    let mut cloth = Surf::default();
    for (a, b, k) in [(-0.95, -0.30, 11), (0.42, 0.98, 12)] {
        cloth.add(curtain(
            &Hanging {
                top: (a, b),
                hem: (a, b),
                y: (2.25, 0.5),
                fullness: 1.8,
                pleat: 0.12,
                z: back - 0.1,
            },
            k,
        ));
    }
    Ok(vec![
        panes.with(bare(vec![layer(|_| 1.52, ScalarField::Uniform(thick))]))?,
        rims.with(hackle()?)?,
        wall.with(stuff::bricks(501)?)?,
        sill.with(stuff::concrete(502)?)?,
        frame.with(stuff::glaze([0.72, 0.71, 0.67], 0.25, 503)?)?,
        room.with(stuff::plaster([0.6, 0.57, 0.5], 504)?)?,
        cloth.round(stuff::sheer([0.9, 0.89, 0.85], 0.2, 505)?)?,
    ]
    .into())
}

/// Largest tension (Pa) in the face of a plate of the thickness `thick` that is `gap` kelvins warmer than
/// the water that reaches it, over time: pairs of time (s) and stress. A free plate feels the difference of
/// its face from its own mean.
pub(super) fn shock(cx: &Cx, thick: f64, hot: f64, cold: f64) -> Result<Vec<(f64, f64)>, String> {
    // Conductivity 1.0 W/(m K), diffusivity and expansion of soda-lime glass (handbook values).
    let (k, alpha) = (
        1.0,
        9.0e-6 * cx.si("continuum.fracture_modes.thermal_expansion_scale")?,
    );
    let film = cx.si("continuum.fracture_modes.thermal_heat_transfer")?;
    let cells = 40;
    // Half of the first cell lies between its middle and the face: both resistances in a row.
    let half = 0.5 * thick / (cells as f64 * k);
    let film = film / (1.0 + film * half);
    let q = quench_1d(
        cells,
        Length::new(thick),
        cx.si("continuum.fracture_modes.thermal_diffusivity")?,
        k,
        film,
        Temperature::new(273.15 + hot),
        Temperature::new(273.15 + cold),
        Time::new(3.0),
        8000,
        120,
    )
    .map_err(text)?;
    q.sample_times
        .iter()
        .zip(&q.snapshots)
        .map(|(t, cells)| {
            let mean = cells.iter().map(|c| c.value()).sum::<f64>() / cells.len() as f64;
            // The face is colder than the middle of the first cell by the flux times the resistance between.
            let first = cells[0].value();
            let flux = film * (first - 273.15 - cold);
            let gap = mean - first + flux * half;
            let s = constrained_thermal_stress(
                Pressure::new(E),
                Dimensionless::new(NU),
                alpha,
                Temperature::new(gap),
            )
            .map_err(text)?;
            Ok((t.value(), s.value().abs()))
        })
        .collect()
}

/// Stress (Pa) at which the bottom of the tumbler breaks, the largest that it feels, and the time (s) at which it
/// breaks.
pub(crate) struct Shock {
    pub(crate) limit: f64,
    pub(crate) most: f64,
    pub(crate) when: Option<f64>,
}

/// Cracks that the stress `most` opens where `limit` is enough for one.
pub(crate) fn cracks(most: f64, limit: f64) -> usize {
    ((most / limit).powi(2).round() as usize).clamp(1, 7)
}

pub(crate) fn shocked(cx: &Cx) -> Result<Shock, String> {
    let limit = strength(1e-6 * cx.get("flaw"))? * cx.si("continuum.fracture.toughness.scale")?;
    let course = shock(cx, 1e-3 * cx.get("base"), cx.get("hot"), cx.get("cold"))?;
    let most = course.iter().fold(0.0f64, |m, p| m.max(p.1));
    let when = course.iter().find(|p| p.1 > limit).map(|p| p.0);
    Ok(Shock { limit, most, when })
}

pub(super) fn thermal_shock(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let base = 1e-3 * cx.get("base");
    let (r, wall, high) = (0.034, 0.0026, 0.098);
    let Shock { limit, most, when } = shocked(cx)?;
    let glass = Surf::lathe(
        &[
            (0.0, 0.0008),
            (r - 0.004, 0.0008),
            (r - 0.002, 0.0),
            (r + wall - 0.002, 0.0),
            (r + wall - 0.0004, 0.0007),
            (r + wall, 0.003),
            (r + wall, high - 0.0012),
            (r + 0.8 * wall, high - 0.0002),
            (r + 0.5 * wall, high),
            (r + 0.2 * wall, high - 0.0002),
            (r, high - 0.0012),
            (r, base + 0.005),
            (r - 0.0015, base + 0.0015),
            (r - 0.005, base),
            (0.0, base),
        ],
        160,
    );
    let gap = 3e-5;
    let fill = 0.066;
    let water = Surf::lathe(
        &[
            (0.0, base + gap),
            (r - 0.005, base + gap),
            (r - 0.0015 - gap, base + 0.0015 + gap),
            (r - gap, base + 0.005 + gap),
            (r - gap, fill + 0.0024),
            (r - 0.0006, fill + 0.0012),
            (r - 0.002, fill + 0.0004),
            (r - 0.005, fill),
            (0.0, fill),
        ],
        160,
    );
    let mut parts = vec![
        glass.with(medium(pane(), None))?,
        water.with(clear("water")?)?,
    ];
    if when.is_some_and(|t| cx.time >= t) {
        // The stored energy goes with the square of the stress; each crack takes the share that one needs.
        let count = cracks(most, limit);
        let mut cracks = Surf::default();
        let mid = r + 0.5 * wall;
        for i in 0..count {
            let rng = Rng::new(seed, 0x7E44 + i as u32);
            let u = |k| rng.uniform_f64(0, 0, k);
            let begin = 2.0 * PI * (i as f64 + 0.5 * u(0)) / count as f64 + 4.2;
            let top = if i == 0 { 1.0 } else { 0.35 + 0.65 * u(1) };
            // Up the wall: straight at first, then the crack swings as it leaves the cooled part.
            let swing = (0.35 + 0.8 * u(2)) * if u(3) < 0.5 { -1.0 } else { 1.0 };
            let path = |q: f64| {
                let y = 0.0012 + (high - 0.0024) * top * q;
                let wave = 0.05 * noise(seed + 40 + i as u64, v(3.5 * q, 0.0, 0.0), 3);
                (begin + swing * (q * q * (1.6 - 0.9 * q)) + wave, y)
            };
            cracks.add(slit(
                220,
                |q, w| {
                    let (a, y) = path(q);
                    // The plane of the crack leans in the wall.
                    let lean = 0.055 * (0.5 + noise(seed + 70 + i as u64, v(4.0 * q, 0.0, 5.0), 2));
                    let a = a + lean * w;
                    let d = mid + 0.5 * (wall - 6e-5) * w;
                    (v(d * a.cos(), y, -d * a.sin()), v(-a.sin(), 0.0, -a.cos()))
                },
                |q| opening(seed + i as u64, q),
            ));
            // Across the bottom to the middle.
            let bend = 0.5 * (u(4) - 0.5);
            cracks.add(slit(
                90,
                |q, w| {
                    let d = (r - 0.0055) * (1.0 - q) + 1e-4;
                    let a = begin + bend * q;
                    let y = 0.0009 + (base - 0.0011) * (0.5 + 0.5 * w);
                    let a = a + 0.03 * w;
                    (v(d * a.cos(), y, -d * a.sin()), v(-a.sin(), 0.0, -a.cos()))
                },
                |q| opening(seed + 30 + i as u64, q),
            ));
        }
        if count > 1 {
            // The cold bottom shrinks away from the wall: a crack runs around the foot.
            let rng = Rng::new(seed, 0x7E99);
            let begin = 2.0 * PI * rng.uniform_f64(0, 0, 0);
            let share = (0.3 * count as f64).min(0.92);
            cracks.add(slit(
                260,
                |q, w| {
                    let a = begin + 2.0 * PI * share * q;
                    let y = base + 0.006 + 0.004 * noise(seed + 95, v(5.0 * q, 0.0, 0.0), 3)
                        - 0.0007 * w;
                    let d = mid + 0.5 * (wall - 6e-5) * w;
                    (v(d * a.cos(), y, -d * a.sin()), v(0.0, 1.0, 0.0))
                },
                |q| opening(seed + 60, q),
            ));
        }
        parts.push(cracks.with(medium(air(), Some(pane())))?);
        // Water that has come through stands on the table.
        let (n, rings) = (120, 14);
        let rim = |a: f64| {
            let (s, c) = a.sin_cos();
            0.046
                + 0.018 * noise(seed + 90, v(1.2 * c, 1.2 * s, 0.0), 3)
                + 0.02 * (0.5 + 0.5 * (a - 1.9).cos()).powi(3)
        };
        let deep = 0.0021;
        let mut puddle = Surf::grid(n, rings, true, |u, w| {
            let a = 2.0 * PI * u;
            let q = 1.0 - w;
            let d = rim(a);
            // Level in the middle with a rounded rim as high as the water stands on wood.
            let edge = ((1.0 - q) * d / 0.004).min(1.0);
            let y = 1e-4 + deep * (1.0 - (1.0 - edge).powi(2)).sqrt();
            v(q * d * a.cos(), y, -q * d * a.sin())
        });
        puddle.add(Surf::grid(n, 1, true, |u, w| {
            let a = 2.0 * PI * u;
            let d = rim(a) * w;
            v(d * a.cos(), 1e-4, -d * a.sin())
        }));
        // The foot of the glass stands in the water; the solid ring of the foot is cut out.
        let foot = r + wall + 2e-4;
        let mut outside = Surf::default();
        for t in &puddle.t {
            let p = t.map(|i| puddle.v[i as usize]);
            if p.iter().all(|q| q.x.hypot(q.z) > foot) {
                let s = outside.v.len() as u32;
                outside.v.extend(p);
                outside.push(s, s + 1, s + 2);
            }
        }
        parts.push(outside.with(clear("water")?)?);
    }
    on_a_table(parts)
}

/// Puts things that stand on `y = 0` on a thick oak board that lies on the ground.
pub(super) fn on_a_table(mut parts: Vec<Primitive>) -> Result<Parts, String> {
    let board = Surf::block(v(-0.75, -BOARD, -0.55), v(0.75, 0.0, 0.45), 0.003);
    parts.push(board.with(stuff::oak(0.35, 506)?)?);
    Parts::from(parts).placed(&Placement {
        position: v(0.0, BOARD, 0.0),
        ..Placement::default()
    })
}

/// Thickness of the board, m.
const BOARD: f64 = 0.03;

/// Soda-lime glass, with the index of green light for all colours: thin walls show no spectrum.
pub(super) fn pane() -> Glass {
    Glass::from_function("pane", [0.3, 0.9], |_| 1.52)
}

/// Air.
fn air() -> Glass {
    Glass::from_function("air", [0.3, 0.9], |_| 1.000_27)
}

/// Opening of a crack along its way, m: it stands open in places and touches in others.
fn opening(seed: u64, q: f64) -> f64 {
    3.0e-5 * (1.0 + 0.9 * noise(seed + 200, v(9.0 * q, 0.0, 0.0), 3))
}

/// Closed thin gap. `f(q, w)` is the middle of the gap along the way `q` in `[0, 1]` and across it, `w` in
/// `[−1, 1]`, with the direction in which it opens by `open(q)`.
pub(super) fn slit(n: usize, f: impl Fn(f64, f64) -> (V, V), open: impl Fn(f64) -> f64) -> Surf {
    let m = 12;
    // Around the gap once: there on one side, back on the other.
    let mut s = Surf::grid(2 * m, n, true, |u, q| {
        let a = 2.0 * PI * u;
        let (p, d) = f(q, a.cos());
        let ends = (q * (1.0 - q) * 40.0).min(1.0);
        p + d * (0.5 * open(q) * a.sin().signum() * a.sin().abs().sqrt() * ends.max(1e-3))
    });
    // Outwards is away from the middle.
    let k = m * (n / 2) * 2 + m / 2;
    let q = (n / 2) as f64 / n as f64;
    if let Some(t) = s.t.iter().find(|t| t.contains(&(k as u32))) {
        let [a, b, c] = t.map(|i| s.v[i as usize]);
        if (b - a).cross(c - a).dot(f(q, 0.0).1) < 0.0 {
            s.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
    }
    s
}

/// Edges of the cleavage rhombohedron of calcite: unit vectors with the same angle between any two. The
/// angle between two of its faces is 74°55′ (Dana's *Textbook of Mineralogy*).
pub(super) fn rhomb() -> [V; 3] {
    // For three edges with the cosine c between any two, the faces meet at cos δ = c / (1 + c).
    let d = (180.0f64 - (74.0 + 55.0 / 60.0)).to_radians().cos();
    let c = d / (1.0 - d);
    let a = v(1.0, 0.0, 0.0);
    let s = (1.0 - c * c).sqrt();
    let b = v(c, 0.0, -s);
    let x = c;
    let z = -(c - c * c) / s;
    let y = (1.0 - x * x - z * z).sqrt();
    [a, b, v(x, y, z)]
}

pub(super) fn cleaved_calcite(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xCA1C);
    // Of the planes at hand the cheapest one opens. Energies: {104} cleavage 0.35 J/m² (Gilman 1960), the
    // others stand higher (order of magnitude, unverified).
    let scale = cx.si("continuum.fracture_modes.cleavage_surface_energy_scale")?;
    let e = |x: f64| FractureEnergy::new(x * scale).map_err(text);
    let planes = [e(0.35)?, e(0.7)?, e(1.0)?];
    let best = preferred_cleavage_plane(&planes).map_err(text)?;
    let edges = if best == 0 {
        rhomb()
    } else {
        [v(1.0, 0.0, 0.0), v(0.0, 0.0, -1.0), v(0.0, 1.0, 0.0)]
    };
    // Ordinary ray (Ghosh 1999, *Opt. Commun.* 163, 95).
    let calcite = Glass::from_function("calcite", [0.3, 0.9], |l: Length| {
        let q = (l.value() * 1e6).powi(2);
        (1.733_587_49 + 0.964_643_45 * q / (q - 0.019_432_520_3) + 1.828_314_54 * q / (q - 120.0))
            .sqrt()
    });
    let place = |p: V, turn: f64, to: V| {
        let (s, c) = turn.sin_cos();
        to + v(p.x * c + p.z * s, p.y, -p.x * s + p.z * c)
    };
    let mut solid = Surf::default();
    let mut gaps = Surf::default();
    let size = 1e-2 * cx.get("size");
    let mut taken: Vec<(V, f64)> = Vec::new();
    for i in 0..cx.count("pieces") as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        // Splinters are many and small.
        let long = if i == 0 {
            size
        } else {
            size * (0.62 / f64::from(i).powf(0.62)) * (0.75 + 0.5 * u(0))
        };
        let side = [
            long,
            long * (0.62 + 0.38 * u(1)),
            long * (0.45 + 0.4 * u(2)),
        ];
        let turn = if i == 0 { 0.5 } else { 2.0 * PI * u(3) };
        let half = 0.62 * (side[0] + side[1]);
        let mut to = v(0.0, 2e-5, 0.0);
        if i > 0 {
            for k in 0..200 {
                let w = |c| rng.uniform_f64(i, 10 + k, c);
                let q = (0.8 + 2.2 * w(0)) * size;
                let a = 2.0 * PI * w(1);
                to = v(q * a.cos(), 2e-5, 0.75 * q * a.sin());
                if taken
                    .iter()
                    .all(|(c, r)| (*c - to).norm() > 0.72 * (r + half))
                {
                    break;
                }
            }
        }
        taken.push((to, half));
        // Outline in the plane of two edges, with the steps that the split left on its flank.
        let steps = 2 + (3.0 * u(4)) as usize;
        let mut outline = vec![[0.0, 0.0], [side[0], 0.0]];
        let (mut x, mut y) = (side[0], side[1] * (0.45 + 0.3 * u(5)));
        for k in 0..steps {
            outline.push([x, y]);
            if k + 1 == steps {
                break;
            }
            x -= side[0] * (0.04 + 0.16 * u(20 + k as u32));
            outline.push([x, y]);
            y += (side[1] - y) * (0.25 + 0.5 * u(30 + k as u32));
        }
        outline.push([x, side[1]]);
        outline.push([0.0, side[1]]);
        let mut b = plate(&outline, 1.0);
        let middle = (edges[0] * side[0] + edges[1] * side[1]) * 0.5;
        let into = |p: V| {
            let q = edges[0] * p.x + edges[1] * p.y + edges[2] * ((p.z + 0.5) * side[2]);
            place(q - v(middle.x, 0.0, middle.z), turn, to)
        };
        b.map(into);
        // The map may mirror.
        let m = echo_light::geometry::TriangleMesh::new(b.v.clone(), b.t.clone()).map_err(text)?;
        if m.signed_volume() < 0.0 {
            b.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
        solid.add(b);
        // Splits that have not run through, on the same planes: they shine like a mirror.
        for k in 0..if i < 4 { 4 } else { 1 } {
            let w = |c| rng.uniform_f64(i, 300 + k, c);
            let axis = (3.0 * w(0)) as usize;
            let at = 0.12 + 0.7 * w(1);
            let reach = 0.25 + 0.45 * w(2);
            let from = 0.02 + 0.2 * w(3);
            let normal = edges[(axis + 1) % 3]
                .cross(edges[(axis + 2) % 3])
                .normalized();
            let (s, c) = turn.sin_cos();
            let normal = v(
                normal.x * c + normal.z * s,
                normal.y,
                -normal.x * s + normal.z * c,
            );
            gaps.add(slit(
                40,
                |q, t| {
                    let mut p = [0.0; 3];
                    p[axis] = at * 0.8;
                    // Ragged front of the split.
                    let front = reach
                        * (1.0 + 0.35 * noise(seed + 7, v(5.0 * q, f64::from(k), f64::from(i)), 3));
                    p[(axis + 1) % 3] = 0.015 + (0.5 + 0.5 * t) * front * 0.9;
                    p[(axis + 2) % 3] = from + q * (0.93 - from) * 0.55;
                    let local = v(p[0] * side[0] * 0.9, p[1] * side[1] * 0.6, p[2] - 0.5);
                    (into(local), normal)
                },
                |_| 4.0e-6 * long / 0.01,
            ));
        }
    }
    on_a_table(vec![
        solid.with(medium(calcite.clone(), None))?,
        gaps.with(medium(air(), Some(calcite)))?,
    ])
}
