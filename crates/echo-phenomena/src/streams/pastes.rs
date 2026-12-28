//! Things that settle or hold their shape: tea leaves, ketchup, toothpaste, thinning liquids, mud in a jar.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Length, Quantity, Time};
use echo_fluid::dispersed::schiller_naumann_terminal_velocity;
use echo_fluid::rheology::ThixotropyModel;
use echo_light::geometry::HerdCopy;

use super::kit::{Jar, WATER, about_y, face, filled_tube, side_light, slab, soft_box};
use super::tools::{light_pad, text, tint};
use crate::fields::{cloud, stretched, tabulate};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::coat;
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

const WATER_NU: f64 = 1.004e-6;

/// Mean speed towards the axis, over `Ω r`, of water below the height `z` (in units of the layer `√(ν/Ω)`) at the
/// floor of a cup in which the water turns: the layer of Ekman, `−e^(−ζ) sin ζ`.
///
/// Terms: PH-05-071
fn inward(z: f64) -> f64 {
    0.5 * (1.0 - (-z).exp() * (z.sin() + z.cos())) / z
}

/// Turning rate of the tea and the angle it has turned, `time` after the spoon has gone: the layer at the floor
/// slows all of it within `H / √(ν Ω)`.
fn slowing(omega: f64, deep: f64, time: f64) -> (f64, f64) {
    let last = deep / (WATER_NU * omega).sqrt();
    // d Ω / dt = −Ω^(3/2) √ν / H.
    let k = 1.0 + 0.5 * time / last;
    (omega / (k * k), omega * 2.0 * last * (1.0 - 1.0 / k))
}

fn tea(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let omega = 2.0 * PI * cx.get("stirred");
    let (deep, floor, base) = (0.048, 0.030, 0.011);
    let rim = 0.043;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x7EA1);
    let (now, turned) = slowing(omega, deep, cx.time);
    // Radius of the inside of the cup at the height `y` above its floor.
    let wide = |y: f64| floor + (rim - floor) * (y / 0.060).clamp(0.0, 1.0).powf(0.55);
    let cup_height = 0.064;
    let mut profile = vec![
        (0.0, 0.004),
        (0.022, 0.004),
        (0.023, 0.0),
        (0.026, 0.0),
        (0.027, 0.006),
    ];
    for i in 0..=24 {
        let y = cup_height * f64::from(i) / 24.0;
        profile.push((wide(y) + 0.0032, base - 0.003 + y));
    }
    profile.push((wide(cup_height) + 0.0022, base + cup_height - 0.0012));
    for i in (0..=24).rev() {
        profile.push((
            wide(cup_height * f64::from(i) / 24.0),
            base + cup_height * f64::from(i) / 24.0 - 0.002 * f64::from(u8::from(i == 24)),
        ));
    }
    profile.push((0.0, base));
    let mut cup = Surf::lathe(&profile, 160);
    let handle: Vec<V> = (0..=40)
        .map(|i| {
            let a = PI * (f64::from(i) / 40.0) - 0.5 * PI;
            v(
                wide(0.035) + 0.0015 + 0.021 * a.cos(),
                base + 0.034 + 0.017 * a.sin(),
                0.0,
            )
        })
        .collect();
    let mut loop_ = Surf::tube(&handle, 20, |i| {
        0.0034 + 0.0008 * ((i as f64 - 20.0) / 20.0).powi(2)
    });
    let to = about_y(-0.6);
    loop_.map(|p| to.mul_vec(p));
    cup.add(loop_);
    let saucer = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.032, 0.0),
            (0.036, 0.002),
            (0.074, 0.011),
            (0.0745, 0.0125),
            (0.072, 0.0128),
            (0.036, 0.0045),
            (0.028, 0.0040),
            (0.0, 0.0040),
        ],
        160,
    );
    let mut cup_up = cup;
    cup_up.map(|p| p + v(0.0, 0.0042, 0.0));
    let lift = 0.0042;
    // Turning tea stands higher at the wall.
    let top = wide(deep);
    let surface = |r: f64| base + lift + deep + now * now / (2.0 * g) * (r * r - 0.5 * top * top);
    let mut liquid = vec![(0.0, base + lift + 1e-5)];
    for i in 0..=24 {
        let y = (surface(top) - base - lift) * f64::from(i) / 24.0;
        liquid.push((wide(y) - 1e-5, base + lift + y + 1e-5));
    }
    for i in (0..24).rev() {
        let r = top * f64::from(i) / 24.0;
        liquid.push((r, surface(r)));
    }
    let brew = tint([0.80, 0.76, 0.36], 0.048);
    // Leaves roll in along the floor until they touch the heap in the middle.
    let count = cx.count("leaves") as u32;
    let size = 2.6e-3;
    let layer = (WATER_NU / omega).sqrt();
    let pull = inward(0.5 * size / layer);
    let shrink = (-pull * turned).exp();
    let heap = size * 0.42 * f64::from(count).sqrt() * 0.62;
    let kinds: Vec<_> = (0..8u32)
        .map(|k| {
            let u = |n| rng.uniform_f64(k, 9, n);
            let n = 14;
            let (roll, bend) = (2.0 + 2.5 * u(0), 1.4 * (u(1) - 0.5));
            let front = Surf::grid(n, 6, false, |a, b| {
                let t = 2.0 * a - 1.0;
                let w = 0.34 * (1.0 - t.abs().powf(2.2)).max(0.03);
                let c = roll * (b - 0.5);
                v(
                    t,
                    0.25 * bend * t * t
                        + w / roll * 2.0 * (1.0 - c.cos())
                        + 0.05 * noise(seed + u64::from(k), v(t * 3.0, b * 2.0, 0.0), 2),
                    w / roll * 2.0 * c.sin(),
                )
            });
            shared(front, true)
        })
        .collect::<Result<_, _>>()?;
    let leaves: Vec<HerdCopy> = (0..count)
        .map(|i| {
            let u = |n| rng.uniform_f64(i, 1, n);
            let start = 0.95 * floor * ((f64::from(i) + 0.5) / f64::from(count)).sqrt();
            let packed =
                heap * ((f64::from(i) + 0.5) / f64::from(count)).sqrt() * (0.75 + 0.5 * u(0));
            // Heavier leaves lag behind.
            let r = (start * shrink.powf(0.35 + 0.8 * u(1))).max(packed);
            let on_heap = (1.0 - r / heap).max(0.0);
            let angle = 2.0 * PI * u(2) + 0.45 * turned * (r / floor).min(1.0);
            let (s, c) = angle.sin_cos();
            let y = base + lift + 0.0006 + 0.0042 * on_heap * u(3) + 0.0006 * u(4);
            HerdCopy {
                mesh: (u(5) * 8.0) as u32 % 8,
                rotation: upright(
                    v(0.5 * (u(6) - 0.5), 1.0, 0.5 * (u(7) - 0.5)),
                    -angle + 1.2 * (u(8) - 0.5) + 0.5 * PI,
                ),
                scale: 0.5 * size * (0.55 + 0.9 * u(9)),
                position: v(r * c, y, -r * s),
            }
        })
        .collect();
    let ware = || stuff::glaze([0.80, 0.79, 0.755], 0.04, 5301);
    Ok(vec![
        // Over the cup, out of the picture and of its mirror.
        soft_box([-0.25, 0.60, 0.0], [0.25, 0.61, 0.45])?,
        cup_up.round(ware()?)?,
        saucer.round(ware()?)?,
        Surf::lathe(&liquid, 160).with(face(WATER, None, brew)?)?,
        herd(
            kinds,
            leaves,
            stuff::leaf(
                &[
                    [0.018, 0.011, 0.006],
                    [0.045, 0.026, 0.012],
                    [0.085, 0.05, 0.022],
                ],
                5302,
            )?,
        ),
    ]
    .into())
}

/// Radius (m) and middle height of a round heap of a paste that has stopped flowing: at each place its slope just
/// holds the yield stress, `ρ g h h′ = −τ`.
///
/// Terms: PH-05-076
fn heap(volume: f64, yield_stress: f64, rho_g: f64) -> (f64, f64) {
    // V = 2π √(2τ/ρg) (4/15) R^(5/2).
    let k = (2.0 * yield_stress / rho_g).sqrt();
    let r = (volume * 15.0 / (8.0 * PI * k)).powf(0.4);
    (r, k * r.sqrt())
}

fn ketchup(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x6E7C);
    let model = ThixotropyModel::new(
        Quantity::new(cx.si("fluid.existing_s05_c.recovery_rate")?),
        cx.si("fluid.existing_s05_c.breakdown_coefficient")?,
        Quantity::new(cx.si("fluid.existing_s05_c.structured_viscosity")?),
        Quantity::new(cx.si("fluid.existing_s05_c.broken_viscosity")?),
    )
    .map_err(text)?;
    // Shaken hard the network breaks; at rest it grows again.
    let broken = model
        .steady_structure(Quantity::new(cx.get("shaking")))
        .map_err(text)?;
    let rested = model
        .structure_after(Quantity::new(0.0), broken, Time::new(cx.get("rest")))
        .map_err(text)?;
    let full = cx.get("yield");
    let volume = 1e-6 * cx.get("amount");
    let rho_g = 1140.0 * g;
    let rise = 0.0075;
    let mut pastes = Surf::default();
    for (k, (x, z, lambda)) in [
        (-0.045, 0.012, broken.value()),
        (0.050, 0.004, rested.value()),
    ]
    .into_iter()
    .enumerate()
    {
        let (r, high) = heap(volume, full * lambda, rho_g);
        let r = r.min(0.062);
        let n = 90;
        let mut s = Surf::grid(160, n, true, |a, b| {
            let q = b;
            let angle = 2.0 * PI * a;
            let (sin, cos) = angle.sin_cos();
            // The edge is uneven; the foot rounds under within a millimetre.
            let edge = 1.0 + 0.045 * noise(seed + k as u64, v(1.6 * cos, 1.6 * sin, 0.0), 3);
            let at = r * q * edge;
            // The last squirt leaves folds, and the paste keeps those smaller than its yield stress can hold.
            let fold = full * lambda / rho_g * 0.35;
            let coil = fold
                * (2.0 * PI * (3.2 * q) - angle).cos()
                * (1.0 - q).min(0.6)
                * (q * 5.0).min(1.0);
            let h = high * (1.0 - q).max(0.0).sqrt() + coil;
            v(x + at * cos, rise + h.max(0.0), z - at * sin)
        });
        // The peak where the bottle was drawn away.
        let tip = (full * lambda / rho_g * 2.2).min(0.008);
        s.map(|p| {
            let d = (p.x - x).hypot(p.z - z) / (0.12 * r);
            p + v(0.3 * tip * (-d * d).exp(), tip * (-d * 1.4).exp(), 0.0)
        });
        // Grid with `wrap` runs from the middle outwards: turn it over so that its front is up.
        let up = s.t.iter().find_map(|t| {
            let [a, b, c] = t.map(|i| s.v[i as usize]);
            let n = (b - a).cross(c - a);
            (n.norm() > 1e-12).then_some(n.y > 0.0)
        });
        if up == Some(false) {
            s.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
        pastes.add(s);
    }
    let plate = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.080, 0.0),
            (0.084, 0.003),
            (0.128, 0.0165),
            (0.129, 0.018),
            (0.127, 0.0188),
            (0.090, 0.0085),
            (0.080, 0.0066),
            (0.0, 0.0066),
        ],
        200,
    );
    // Chips, cut from potatoes 8 mm wide.
    let kinds = (0..6u32)
        .map(|k| {
            let u = |n| rng.uniform_f64(k, 7, n);
            let (half, w) = (0.026 + 0.012 * u(0), 0.0040 + 0.0006 * u(1));
            let bend = 0.10 * (u(2) - 0.5);
            let mut s = Surf::grid(40, 30, true, |a, b| {
                let t = 2.0 * b - 1.0;
                let (sin, cos) = (2.0 * PI * a).sin_cos();
                // Square with round edges; the ends are cut.
                let m = (cos.powi(6) + sin.powi(6)).powf(-1.0 / 6.0);
                let e = ((1.0 - t.abs()) / 0.05).min(1.0).powf(0.4);
                let q = w
                    * m
                    * e
                    * (1.0 + 0.10 * noise(seed + 60 + u64::from(k), v(cos, 6.0 * t, sin), 3));
                v(half * t, q * sin + bend * half * t * t, q * cos)
            });
            s.t.iter_mut().for_each(|t| t.swap(1, 2));
            shared(s, true)
        })
        .collect::<Result<_, _>>()?;
    let chips: Vec<HerdCopy> = (0..34u32)
        .map(|i| {
            let u = |n| rng.uniform_f64(i, 8, n);
            let level = f64::from(i / 9);
            let turn = 0.5 * (u(0) - 0.5) + if i / 9 % 2 == 0 { 0.25 } else { -0.5 };
            HerdCopy {
                mesh: (u(1) * 6.0) as u32 % 6,
                rotation: upright(v(0.12 * (u(2) - 0.5), 1.0, 0.16 * (u(3) - 0.5)), turn),
                scale: 1.0,
                position: v(
                    0.085 * (u(4) - 0.5),
                    0.0115 + 0.0072 * level,
                    -0.062 + 0.0072 * (f64::from(i % 9) - 4.0) * (1.0 - 0.13 * level) - 0.004,
                ),
            }
        })
        .collect();
    let red = rgb::sampled(|l| 0.018 + 0.42 / (1.0 + (-(l.value() * 1e9 - 604.0) / 11.0).exp()));
    let crust = stuff::Kit {
        tones: [[0.34, 0.17, 0.045], [0.60, 0.38, 0.12], [0.72, 0.52, 0.22]]
            .iter()
            .map(|&c| rgb::reflectance(c))
            .collect(),
        tone: stuff::grain(
            0.55,
            (0.0, 1.0),
            vec![stuff::fractal([0.02; 3], 5, 0.5, 5311)],
        ),
        index: 1.45,
        alpha: echo_light::integrator::extended::grain::Grain::even(0.35),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![stuff::fractal([0.003; 3], 4, 1.4e-4, 5312)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()?;
    Ok(vec![
        plate.round(stuff::glaze([0.80, 0.795, 0.77], 0.04, 5313)?)?,
        pastes.round(coat(red, "water", Vec::new(), 0.02)?)?,
        herd(kinds, chips, crust),
    ]
    .into())
}

/// Outline of a strand of paste of the diameter `d` on a flat bed, from its foot on one side to the other: round
/// while its yield stress holds the weight above it, spread out when it does not.
///
/// Terms: PH-05-076
fn strand(d: f64, yield_stress: f64, rho_g: f64, n: usize) -> Vec<(f64, f64)> {
    // A paste that has flowed: ρ g h² / 2 = τ (w − |x|), with the area of the strand, (4/3) w h₀.
    let area = 0.25 * PI * d * d;
    let k = (2.0 * yield_stress / rho_g).sqrt();
    let w = (0.75 * area / k).powf(2.0 / 3.0);
    let high = k * w.sqrt();
    (0..=n)
        .map(|i| {
            let t = 2.0 * i as f64 / n as f64 - 1.0;
            if high >= d {
                let a = PI * t * 0.92;
                (0.5 * d * a.sin(), 0.5 * d * (0.97 + a.cos()))
            } else {
                (w * t, high * (1.0 - t.abs()).sqrt())
            }
        })
        .collect()
}

fn toothpaste(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x7007);
    let d = 1e-3 * cx.get("nozzle");
    let outline = strand(d, cx.get("yield"), 1300.0 * g, 96);
    let top = 0.0215;
    let long = 0.012;
    // Handle and head of the brush.
    let body = Surf::grid(48, 160, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let x = -0.018 + 0.185 * b;
        let end = ((b / 0.02).min((1.0 - b) / 0.03)).min(1.0).powf(0.45);
        let q = ((x - 0.018) / 0.030).clamp(0.0, 1.0);
        let neck = 1.0 - q * q * (3.0 - 2.0 * q);
        let grip = ((x - 0.055) / 0.045).clamp(0.0, 1.0);
        let grip = grip * grip * (3.0 - 2.0 * grip);
        let wide = (0.0032 + 0.0030 * neck + 0.0032 * grip) * end;
        let thick = (0.0026 + 0.0024 * grip) * end;
        let y = 0.0075 - 0.0010 * (PI * q).sin() + 0.0005 * grip;
        v(
            x,
            y + thick * s.signum() * s.abs().powf(0.8),
            wide * c.signum() * c.abs().powf(0.8),
        )
    });
    let hair = shared(
        Surf::lathe(
            &[
                (0.0, 0.0),
                (1.0, 0.0),
                (1.0, 60.0),
                (0.7, 61.0),
                (0.0, 61.3),
            ],
            8,
        ),
        true,
    )?;
    let mut hairs = Vec::new();
    for i in -5..=5i32 {
        for j in -1..=1i32 {
            for k in 0..34u32 {
                let u = |n| rng.uniform_f64(k, (i + 9) as u32 * 8 + (j + 1) as u32, n);
                let (s, c) = (2.0 * PI * u(0)).sin_cos();
                let r = 0.00085 * u(1).sqrt();
                hairs.push(HerdCopy {
                    mesh: 0,
                    rotation: upright(
                        v(
                            0.05 * (u(2) - 0.5) + 0.03 * c,
                            1.0,
                            0.05 * (u(3) - 0.5) + 0.03 * s,
                        ),
                        0.0,
                    ),
                    scale: 0.17e-3 * (0.98 + 0.05 * u(4)),
                    position: v(
                        0.0026 * f64::from(i) + r * c,
                        0.0094,
                        0.0030 * f64::from(j) + r * s,
                    ),
                });
            }
        }
    }
    // Paste squeezed on in one go: the nozzle leaves ridges, the end is torn off and hangs over.
    let rows = 170;
    let cols = outline.len() - 1;
    let skin = |a: f64, b: f64| {
        let i = (a * cols as f64).round() as usize;
        let (z, y) = outline[i];
        let q = b * 1.16;
        let x = -long + 2.0 * long * b.min(1.0);
        // Both ends round off; the last bit is drawn out into a curl.
        let (head, tail) = ((b / 0.10).min(1.0), ((1.0 - b) / 0.22).min(1.0));
        let e = head.powf(0.45) * tail.powf(0.75);
        let ridge = 1.0
            + 0.030 * (a * 2.0 * PI * 9.0 + 1.5 * q).cos()
            + 0.035 * noise(seed, v(x * 260.0, z * 160.0, 0.0), 2);
        let lift = 0.45 * d * (1.0 - tail).powi(2);
        let wave = 0.10 * d * (x * 520.0 + 1.0).sin();
        v(
            x + 0.25 * d * (1.0 - tail).powi(2),
            top + y * e * ridge + lift + 0.05 * d * (x * 610.0).sin().abs(),
            z * e * ridge + wave,
        )
    };
    let mut paste = Surf::grid(cols, rows, false, skin);
    // Front outwards: the middle of the outline looks up.
    let crest = (rows / 2 * (cols + 1) + cols / 2) as u32;
    if let Some(t) = paste.t.iter().find(|t| t.contains(&crest)) {
        let [a, b, c] = t.map(|i| paste.v[i as usize]);
        if (b - a).cross(c - a).y < 0.0 {
            paste.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
    }
    let split = crate::ground::sorted(&paste, 3, |[a, _, _]| {
        // Coloured stripes run along: each part of the outline keeps its colour.
        let i = paste
            .v
            .iter()
            .position(|p| (*p - a).norm() == 0.0)
            .map_or(0, |i| i % (cols + 1));
        let q = i as f64 / cols as f64 * 6.0 + 0.5;
        let part = q.fract();
        if part < 0.28 { 1 + (q as usize) % 2 } else { 0 }
    });
    let mut parts = vec![
        body.round(stuff::glaze([0.05, 0.30, 0.50], 0.08, 5321)?)?,
        herd(
            vec![hair],
            hairs,
            stuff::glaze([0.78, 0.80, 0.80], 0.15, 5322)?,
        ),
    ];
    for (s, c) in
        split
            .into_iter()
            .zip([[0.80, 0.81, 0.80], [0.05, 0.38, 0.52], [0.62, 0.06, 0.07]])
    {
        if !s.t.is_empty() {
            parts.push(s.round(coat(rgb::reflectance(c), "water", Vec::new(), 0.015)?)?);
        }
    }
    // The tube beside it.
    let (r, len) = (0.017, 0.105);
    let tube = Surf::grid(64, 80, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        // Round at the neck, pressed flat at the folded end.
        let f = (b - 0.05).max(0.0) / 0.95;
        let thick = r * (1.0 - f.powf(1.4)).max(0.03);
        let wide = r * (1.0 + 0.52 * f);
        let dent = 1.0 - 0.18 * (-((b - 0.45) / 0.16).powi(2)).exp() * (s.max(0.0));
        v(
            len * b,
            0.017 * (1.0 - 0.75 * f) + thick * s * dent,
            wide * c,
        )
    });
    let turn = about_y(-0.38);
    let at = v(-0.052, 0.0, -0.062);
    let mut tube = tube;
    tube.map(|p| turn.mul_vec(p) + at);
    parts.push(tube.round(stuff::glaze([0.76, 0.77, 0.78], 0.12, 5323)?)?);
    let mut cap = Surf::tube(
        &[
            v(-0.024, 0.017, 0.0),
            v(-0.022, 0.017, 0.0),
            v(-0.002, 0.017, 0.0),
            v(0.0005, 0.017, 0.0),
        ],
        48,
        |i| [0.0100, 0.0108, 0.0125, 0.0165][i],
    );
    cap.map(|p| turn.mul_vec(p) + at);
    parts.push(cap.round(stuff::glaze([0.05, 0.30, 0.50], 0.15, 5324)?)?);
    Ok(parts.into())
}

/// Speed over its mean at the share `q` of the radius of a pipe, for a power law with the exponent `n`.
///
/// Terms: PH-05-073
fn blunt(n: f64, q: f64) -> f64 {
    (3.0 * n + 1.0) / (n + 1.0) * (1.0 - q.powf((n + 1.0) / n))
}

fn thinning(cx: &Cx) -> Result<Parts, String> {
    let r = 0.011;
    let long = 0.34;
    let mean = 1e-3 * cx.get("speed");
    let exponent = cx.get("exponent");
    let mut parts = Vec::new();
    let mut volumes = Vec::new();
    let mut ends = Surf::default();
    let start = -0.5 * long + 0.018;
    for (y, n) in [(0.108, 1.0), (0.055, exponent)] {
        let (a, b) = (v(-0.5 * long, y, 0.0), v(0.5 * long, y, 0.0));
        parts.extend(filled_tube(a, b, r, 0.0018, WATER)?);
        for x in [a.x, b.x] {
            ends.add(Surf::tube(
                &[v(x - 0.012, y, 0.0), v(x + 0.012, y, 0.0)],
                56,
                |_| r + 0.006,
            ));
        }
        let run = mean * cx.time;
        let field = |p: V| {
            let q = (p.y - y).hypot(p.z) / r;
            if q > 1.0 {
                return 0.0;
            }
            // Bands of dyed liquid that were straight across when they set out.
            [0.0, 0.5, 1.0]
                .iter()
                .map(|w| {
                    let front = start + 0.012 + run * w * blunt(n, q);
                    let back = front - 0.010;
                    ((front - p.x) / 9e-4 + 0.5).clamp(0.0, 1.0)
                        * ((p.x - back) / 9e-4 + 0.5).clamp(0.0, 1.0)
                })
                .fold(0.0, f64::max)
        };
        volumes.push(stretched(
            (v(a.x, y - r, -r), v(b.x, y + r, r)),
            [620, 55, 55],
            field,
            rgb::sampled(tint([0.70, 0.05, 0.10], 0.008)),
            flat(0.0),
            phases::hg(0.0)?,
        )?);
    }
    for x in [-0.5 * long, 0.5 * long] {
        ends.add(slab(
            [x - 0.010, 0.0, -0.020],
            [x + 0.010, 0.13, -0.012],
            0.001,
        ));
        ends.add(slab(
            [x - 0.016, 0.0, -0.030],
            [x + 0.016, 0.010, 0.030],
            0.002,
        ));
    }
    parts.push(ends.with(stuff::glaze([0.04, 0.04, 0.044], 0.3, 5331)?)?);
    parts.push(light_pad(v(-0.21, 0.0, -0.085), v(0.21, 0.19, -0.078))?);
    Ok(Parts {
        primitives: parts,
        volumes,
        ..Parts::default()
    })
}

/// Kinds of grain of a garden soil: diameter (m) and share of the volume of solids. A loam (textbook: 40 % sand,
/// 40 % silt, 20 % clay), cut into classes.
const LOAM: [(f64, f64); 9] = [
    (7e-4, 0.12),
    (3e-4, 0.15),
    (1e-4, 0.13),
    (4e-5, 0.14),
    (1.6e-5, 0.14),
    (6e-6, 0.12),
    (2.5e-6, 0.08),
    (1e-6, 0.07),
    (4e-7, 0.05),
];

/// What is left in the water of each class, as a share, at the height `y` of a jar filled to `tall`, `time` after
/// it was shaken.
///
/// Terms: PH-05-083, PH-05-084
fn afloat(speeds: &[f64], tall: f64, time: f64, y: f64) -> Vec<f64> {
    speeds
        .iter()
        .map(|v| {
            let edge = tall - v * time;
            ((edge - y) / (0.02 * tall) + 0.5).clamp(0.0, 1.0)
        })
        .collect()
}

fn mud(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let grain = cx.si("fluid.existing_s05_c.particle_density")?;
    let water = cx.si("fluid.existing_s05_c.water_density")?;
    let mu = cx.si("fluid.existing_s05_c.water_viscosity")?;
    let seed = cx.count("seed") as u64;
    let speeds: Vec<f64> = LOAM
        .iter()
        .map(|&(d, _)| {
            schiller_naumann_terminal_velocity(
                Density::new(grain),
                Density::new(water),
                Acceleration::new(g),
                Length::new(d),
                Quantity::new(mu),
            )
            .map(|v| v.value())
            .map_err(text)
        })
        .collect::<Result<_, _>>()?;
    let solids = 0.01 * cx.get("soil");
    let (inner, wall, base, level) = (0.036, 0.0025, 0.005, 0.125);
    let tall = level - base;
    let mut parts = Vec::new();
    parts.push(side_light()?);
    let mut volumes = Vec::new();
    for (k, time) in [10.0 + cx.time, 86_400.0, 864_000.0]
        .into_iter()
        .enumerate()
    {
        let x = 0.092 * (k as f64 - 1.0);
        let jar = Jar {
            inner,
            wall,
            base,
            tall: 0.150,
            level,
            n: WATER,
        };
        parts.extend(jar.standing(v(x, 0.0, 0.0), |_| 0.0)?);
        // Layers on the floor, coarse first; grains pack to 60 %.
        let mut y = base;
        let mut layers = Vec::new();
        for (i, &(d, share)) in LOAM.iter().enumerate() {
            let down = (speeds[i] * time / tall).min(1.0);
            let thick = solids * share * down * tall / 0.6;
            layers.push((d, y, y + thick));
            y += thick;
        }
        let top = y;
        let class = |y: f64| {
            layers
                .iter()
                .position(|l| y < l.2)
                .unwrap_or(LOAM.len() - 1)
        };
        // Grains of a class are mixed over the borders by a little.
        let mut bed = Surf::grid(160, 120, true, |a, b| {
            let (s, c) = (2.0 * PI * a).sin_cos();
            let r = inner - 2e-4;
            v(r * c, base + 2e-4 + (top - base - 2e-4) * b, -r * s)
        });
        let lid = Surf::grid(160, 24, true, |a, b| {
            let (s, c) = (2.0 * PI * a).sin_cos();
            let r = (inner - 2e-4) * (1.0 - b);
            v(
                r * c,
                top + 4e-4
                    * noise(seed + k as u64, v(r * c, 0.0, r * s) * 160.0, 3)
                    * b.min(0.2)
                    * 5.0,
                -r * s,
            )
        });
        bed.add(lid);
        let kinds = crate::ground::sorted(&bed, 4, |[a, b, c]| {
            let m = (a + b + c) * (1.0 / 3.0);
            let i = class(m.y + 5e-4 * noise(seed + 9, m * 500.0, 3));
            [0, 1, 1, 2, 2, 2, 3, 3, 3][i]
        });
        let paints = [
            wet_grains(
                &[[0.13, 0.10, 0.07], [0.30, 0.24, 0.17], [0.46, 0.39, 0.29]],
                9e-4,
                5341,
            )?,
            wet_grains(
                &[[0.15, 0.11, 0.07], [0.25, 0.19, 0.125], [0.34, 0.27, 0.19]],
                3e-4,
                5343,
            )?,
            wet_grains(&[[0.105, 0.072, 0.043], [0.135, 0.095, 0.058]], 1e-4, 5345)?,
            wet_grains(&[[0.18, 0.115, 0.065], [0.21, 0.14, 0.082]], 6e-5, 5347)?,
        ];
        for (mut s, m) in kinds.into_iter().zip(paints) {
            if !s.t.is_empty() {
                s.map(|p| p + v(x, 0.0, 0.0));
                parts.push(s.round(m)?);
            }
        }
        // Grains in the water take away twice their cross-section; the coarse ones hide the least.
        let dim = |y: f64| -> f64 {
            afloat(&speeds, tall, time, y - base)
                .iter()
                .zip(&LOAM)
                .map(|(c, (d, share))| 1.5 * 2.0 * solids * share * c / d * extinction(*d) / 2.0)
                .sum()
        };
        let table: Vec<f64> = (0..=200)
            .map(|i| dim(base + tall * f64::from(i) / 200.0))
            .collect();
        let r2 = (inner - 3e-4).powi(2);
        let field = tabulate(
            v(x - inner, top + 2e-4, -inner),
            v(x + inner, level - 0.0024, inner),
            110,
            |p| {
                let q = v(p.x - x, p.y, p.z);
                if q.x * q.x + q.z * q.z > r2 {
                    return 0.0;
                }
                // Eddies left from the shaking die within a minute or so.
                let stir = (-time / 40.0).exp();
                let up = p.y + 0.02 * stir * noise(seed + 20, q * 60.0, 4);
                let i = ((up - base) / tall * 200.0).clamp(0.0, 200.0);
                table[i as usize] * (1.0 + 0.5 * stir * noise(seed + 21, q * 90.0, 4))
            },
        )?;
        volumes.push(cloud(
            field,
            // Loam swallows blue light: the share kept at one meeting, representative values for iron-bearing
            // clay.
            rgb::sampled(|l| 1.0 - kept(l.value() * 1e9)),
            rgb::sampled(|l| kept(l.value() * 1e9) * (1.0 - 0.86)),
            phases::hg(0.0)?,
        )?);
    }
    Ok(Parts {
        primitives: parts,
        volumes,
        ..Parts::default()
    })
}

/// Extinction efficiency of a grain of the diameter `d` with the index 1.17 against water in green light: van de
/// Hulst (1957), anomalous diffraction.
fn extinction(d: f64) -> f64 {
    let p = 2.0 * PI * d * WATER / 0.55e-6 * 0.17;
    2.0 - 4.0 / p * p.sin() + 4.0 / (p * p) * (1.0 - p.cos())
}

fn kept(nm: f64) -> f64 {
    0.955 + 0.042 * ((nm - 400.0) / 230.0).clamp(0.0, 1.0)
}

fn wet_grains(
    tones: &[[f64; 3]],
    size: f64,
    seed: u32,
) -> Result<echo_light::integrator::Material, String> {
    use echo_light::integrator::extended::grain::{Grain, Pattern};
    stuff::Kit {
        tones: tones.iter().map(|&c| rgb::reflectance(c)).collect(),
        tone: stuff::grain(
            0.5,
            (0.0, 1.0),
            vec![
                stuff::term(Pattern::GrainTone, size, 0.9, seed),
                stuff::fractal([0.02; 3], 4, 0.25, seed + 1),
            ],
        ),
        index: 1.0,
        alpha: Grain::even(0.6),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![stuff::term(Pattern::Grains, size, 0.35 * size, seed)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

const SEED: crate::Input = input("seed", "配置の種", "1", 1.0, 0.0, 999.0);

pub(super) const TEA: Phenomenon = Phenomenon {
    id: "tea_leaves",
    label: "茶わんの底の真ん中に集まる茶葉",
    group: Group::Water,
    terms: &["PH-05-071"],
    about: "かき回した茶の中では、底の近くだけ水が遅く、中心へ向かう弱い流れができる。茶葉は外へ飛ばされず、この流れに運ばれて真ん中に集まる。底の流れと回転が弱まる速さはエクマン層の式で、水面のへこみも回る速さから求める。茶葉どうしのぶつかりは解かず、山の形は詰まり方の代表値、葉の位置と形は乱数",
    inputs: &[
        input("stirred", "かき回した速さ", "回/s", 1.6, 0.2, 3.0),
        input("leaves", "茶葉の数", "枚", 260.0, 10.0, 900.0),
        SEED,
    ],
    duration: Some(6.0),
    view: View::new(
        [0.03, 0.245, 0.165],
        [0.004, 0.030, 0.006],
        34.0,
        Light::Studio,
    ),
    build: tea,
};

pub(super) const KETCHUP: Phenomenon = Phenomenon {
    id: "ketchup_heaps",
    label: "振った直後と置いた後のケチャップ",
    group: Group::Matter,
    terms: &["PH-05-075", "PH-05-076"],
    about: "同じ量のケチャップ。左は振った直後に出したもので、つながりが壊れていて平たく広がる。右はしばらく置いて固まりが戻ってから出したもので、高く盛り上がる。戻り方は構造の割合の式、山の形は流れ出す力の境目（降伏応力）と重さの釣り合いから求める。降伏応力が構造の割合に比例するとした。表面のひだと縁のむらは決めた形と乱数",
    inputs: &[
        input(
            "yield",
            "固まっているときの降伏応力",
            "Pa",
            32.0,
            5.0,
            100.0,
        ),
        input("shaking", "振る強さ（ずりの速さ）", "1/s", 1.0, 0.1, 20.0),
        input("rest", "置いた時間", "s", 60.0, 0.0, 600.0),
        input("amount", "量", "mL", 14.0, 2.0, 30.0),
        SEED,
    ],
    duration: None,
    view: View::new(
        [0.02, 0.15, 0.27],
        [0.002, 0.008, -0.012],
        35.0,
        Light::Studio,
    ),
    build: ketchup,
};

pub(super) const TOOTHPASTE: Phenomenon = Phenomenon {
    id: "toothpaste",
    label: "形を保つ歯みがき",
    group: Group::Matter,
    terms: &["PH-05-076"],
    about: "歯みがきは、流れ出す力の境目（降伏応力）が自分の重さより強いので、出したままの丸い形で歯ブラシに乗る。降伏応力を小さくすると、重さと釣り合う平たい形まで広がる。ひねった先と筋、色の帯は決めた形。毛に食い込む分は入れない",
    inputs: &[
        input("yield", "降伏応力", "Pa", 200.0, 1.0, 500.0),
        input("nozzle", "口の直径", "mm", 8.0, 4.0, 12.0),
        SEED,
    ],
    duration: None,
    view: View::new(
        [0.045, 0.082, 0.115],
        [0.004, 0.018, -0.006],
        32.0,
        Light::Studio,
    ),
    build: toothpaste,
};

pub(super) const THINNING: Phenomenon = Phenomenon {
    id: "shear_thinning_front",
    label: "水あめと増粘剤の液の流れ方",
    group: Group::Water,
    terms: &["PH-05-073"],
    about: "同じ流量の二本の管。まっすぐに入れた赤い帯は、上の水あめのような液では細長い放物線に伸びる。下の、速くこするほどさらさらになる液（キサンタンガムなど）では、壁の近くだけがずれて、真ん中は栓のようにそのまま進む。速さの分布はべき乗則の式。染料の広がりは入れない",
    inputs: &[
        input("speed", "平均の速さ", "mm/s", 14.0, 1.0, 50.0),
        input("exponent", "下の液のべき指数", "1", 0.2, 0.1, 1.0),
    ],
    duration: Some(16.0),
    view: View::new([0.02, 0.11, 0.46], [0.0, 0.082, 0.0], 25.0, Light::Studio),
    build: thinning,
};

pub(super) const MUD: Phenomenon = Phenomenon {
    id: "settling_jars",
    label: "びんの中で沈む土",
    group: Group::Water,
    terms: &["PH-05-083", "PH-05-084"],
    about: "土と水を入れて振ったびん。左から、振った直後、1 日後、10 日後。大きい砂はすぐ沈み、細かい粒ほど遅く沈むので、底には粗い順に層ができ、粘土は何日も水を濁らせる。沈む速さは粒ごとの抵抗の式、濁りは粒の断面積から求める。粒の大きさの割合は壌土の代表値、粒の色と、振った後に残る水の渦の強さ（40 秒で弱まる）は代表値。粒どうしのじゃまと、くっついて固まることは入れない",
    inputs: &[input("soil", "土の量（体積）", "%", 20.0, 0.1, 30.0), SEED],
    duration: Some(60.0),
    view: View::new([0.03, 0.135, 0.52], [0.0, 0.073, 0.0], 25.0, Light::Studio),
    build: mud,
};

#[cfg(test)]
mod tests {
    use echo_fluid::rheology::{Consistency, PowerLaw, pipe_flow_power_law};

    use super::*;

    /// The layer at the floor takes in `½ Ω r δ`, which is what stops the tea in `H / √(ν Ω)` (Greenspan 1968).
    #[test]
    fn the_floor_draws_in_the_flow_that_slows_the_tea() {
        // Over the whole layer the mean times the height is one half.
        assert!((inward(30.0) * 30.0 - 0.5).abs() < 1e-9);
        // Largest speed e^(−π/4)/√2 at ζ = π/4.
        let e = 1e-4;
        let z = 0.25 * PI;
        let u = ((z + e) * inward(z + e) - (z - e) * inward(z - e)) / (2.0 * e);
        assert!((u - (-z).exp() / 2f64.sqrt()).abs() < 1e-6, "{u}");
        let (omega, deep) = (10.0, 0.048);
        let last = deep / (WATER_NU * omega).sqrt();
        let (now, _) = slowing(omega, deep, 0.01 * last);
        assert!((now / omega - 0.99).abs() < 1e-3);
        // The angle is the sum of the rates.
        let n = 2000;
        let sum: f64 = (0..n)
            .map(|i| slowing(omega, deep, 6.0 * (f64::from(i) + 0.5) / f64::from(n)).0)
            .sum();
        let (_, turned) = slowing(omega, deep, 6.0);
        assert!((sum * 6.0 / f64::from(n) / turned - 1.0).abs() < 1e-5);
    }

    /// The heap holds its volume, and its foot bears the yield stress.
    #[test]
    fn heaps_hold_their_volume() {
        let (volume, stress, rho_g) = (1.4e-5, 20.0, 1140.0 * 9.80665);
        let (r, high) = heap(volume, stress, rho_g);
        let h = |x: f64| high * (1.0 - x / r).sqrt();
        let n = 20_000;
        let d = r / f64::from(n);
        let sum: f64 = (0..n)
            .map(|i| (f64::from(i) + 0.5) * d)
            .map(|x| 2.0 * PI * x * h(x) * d)
            .sum();
        assert!((sum / volume - 1.0).abs() < 1e-3);
        let x = 0.6 * r;
        let slope = (h(x - 1e-7) - h(x + 1e-7)) / 2e-7;
        assert!((rho_g * h(x) * slope / stress - 1.0).abs() < 1e-4);
    }

    /// A soft paste spreads to the same area; a stiff one stays as high as its nozzle.
    #[test]
    fn stiff_paste_stays_round() {
        let d = 0.008;
        let rho_g = 1300.0 * 9.80665;
        let top = |s: &[(f64, f64)]| s.iter().map(|p| p.1).fold(0.0, f64::max);
        assert!((top(&strand(d, 200.0, rho_g, 96)) / d - 0.985).abs() < 0.01);
        let soft = strand(d, 5.0, rho_g, 4000);
        assert!(top(&soft) < 0.6 * d);
        let area: f64 = soft
            .windows(2)
            .map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0))
            .sum();
        assert!((area / (0.25 * PI * d * d) - 1.0).abs() < 1e-3);
    }

    /// The outline of the front carries the flow that the crate finds for a power law.
    #[test]
    fn the_front_carries_the_flow() {
        for n in [0.2, 0.5, 1.0] {
            let m = 20_000;
            let sum: f64 = (0..m)
                .map(|i| (f64::from(i) + 0.5) / f64::from(m))
                .map(|q| 2.0 * q * blunt(n, q) / f64::from(m))
                .sum();
            assert!((sum - 1.0).abs() < 1e-4, "{n}: {sum}");
        }
        // The middle: u = n/(n+1) (G/2K)^(1/n) R^((n+1)/n).
        let (n, k, g, r) = (0.5, 1.0, 1200.0, 0.011f64);
        let law = PowerLaw {
            consistency: Consistency::new(k),
            exponent: n,
        };
        let q = pipe_flow_power_law(&law, Quantity::new(g), Length::new(r))
            .unwrap()
            .value();
        let middle = n / (n + 1.0) * (g / (2.0 * k)).powf(1.0 / n) * r.powf((n + 1.0) / n);
        assert!((blunt(n, 0.0) * q / (PI * r * r) / middle - 1.0).abs() < 1e-9);
    }

    /// Stokes: 6 µm grains sink 3.2 cm in half an hour.
    #[test]
    fn fine_grains_stay_afloat() {
        let v = 1650.0 * 9.80665 * (6e-6f64).powi(2) / (18.0 * 1.002e-3);
        let left = afloat(&[v, 100.0 * v], 0.12, 1800.0, 0.05);
        assert_eq!(left, vec![1.0, 0.0]);
        let left = afloat(&[v], 0.12, 1800.0, 0.12 - 1.1 * v * 1800.0 - 0.002);
        assert_eq!(left[0], 1.0);
        // Large grains take away twice their cross-section.
        assert!((extinction(1e-3) - 2.0).abs() < 0.01);
    }
}
