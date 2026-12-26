//! Lightning, aurora, gas discharges and magnets.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_atmos::air::{Obstacle, Place, Source};
use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Energy, Length, Quantity};
use echo_em::aurora::AtmosphereProfile;
use echo_em::aurora::atmosphere::UpperAtmosphere;
use echo_em::aurora::deposition::{ENERGY_PER_ION_PAIR_EV, KEV_IN_J, MaxwellianBeam, RangeLaw};
use echo_em::aurora::emission::HC;
use echo_em::aurora::lines::{
    O1D_ENERGY_FRACTION, O1S_ENERGY_FRACTION, n2_plus_428_rate, oi_557, oi_630,
};
use echo_em::discharges::spectra::{ARGON_GLOW, NEON_GLOW, line_spectrum};
use echo_em::magnetism::dipole::{Dipole, DipoleEnsemble};
use echo_em::magnetism::ferrofluid::FerrofluidSurface;
use echo_light::integrator::extended::{ToLocal, VolumeEmission};
use echo_optmat::emission::planck::spectral_radiance;

use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{band, coat, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Path between two points whose pieces turn by about 16° at every length (Hill 1968, *J. Geophys.
/// Res.* 73, 1897; unverified): the middle is moved aside again and again.
fn crooked(a: V, b: V, rng: &Rng, key: u32, depth: u32) -> Vec<V> {
    let mut path = vec![a, b];
    for level in 0..depth {
        let mut next = vec![path[0]];
        for (i, w) in path.windows(2).enumerate() {
            let d = w[1] - w[0];
            let u = |k| 2.0 * rng.uniform_f64(key, (level << 16) + i as u32, k) - 1.0;
            let side = v(u(0), u(1), u(2));
            let l = d.dot(d).max(1e-30);
            let aside = side - d * (side.dot(d) / l);
            next.push((w[0] + w[1]) * 0.5 + aside * (0.13 * l.sqrt()));
            next.push(w[1]);
        }
        path = next;
    }
    path
}

/// Channels that grow from the cloud to the ground. The next piece is added to the tree with a probability
/// that goes with the power `eta` of the electric potential there (Niemeyer, Pietronero & Wiesmann 1984),
/// which is that of the charges on the tree itself (Kim et al. 2007, *IEEE TVCG* 13, 390) and of the cloud.
/// Free of a grid, unlike `echo_atmos::thunderstorm::discharge`. Returns the places, in units of a piece,
/// and the piece that each hangs on.
///
/// Terms: PH-07-048, PH-09-025
fn grow(high: f64, eta: f64, pull: f64, rng: &Rng) -> (Vec<V>, Vec<usize>) {
    let mut sites = vec![v(0.0, high, 0.0)];
    let mut parents = vec![0];
    // Places next to the tree: where, on which site, potential of the tree.
    let mut open: Vec<(V, usize, f64)> = Vec::new();
    let charge = |a: V, b: V| 1.0 - 0.5 / (a - b).norm().max(0.5);
    for n in 0..6000u32 {
        let last = sites.len() - 1;
        let tip = sites[last];
        open.iter_mut().for_each(|c| c.2 += charge(c.0, tip));
        for k in 0..7 {
            let u = |j| rng.uniform_f64(n, k, j);
            let (y, a) = (2.0 * u(0) - 1.0, 2.0 * PI * u(1));
            let q = (1.0 - y * y).sqrt();
            let p = tip + v(q * a.cos(), y, q * a.sin());
            if p.y > high + 2.0 || sites[..last].iter().any(|s| (*s - p).norm() < 0.9) {
                continue;
            }
            open.push((p, last, sites.iter().map(|s| charge(p, *s)).sum()));
        }
        let level = |c: &(V, usize, f64)| c.2 / sites.len() as f64 + pull * (high - c.0.y) / high;
        let (lo, hi) = open
            .iter()
            .map(level)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
                (a.min(x), b.max(x))
            });
        let chance: Vec<f64> = open
            .iter()
            .map(|c| ((level(c) - lo) / (hi - lo).max(1e-12)).powf(eta))
            .collect();
        let mut pick = rng.uniform_f64(n, 99, 0) * chance.iter().sum::<f64>();
        let k = chance
            .iter()
            .position(|c| {
                pick -= c;
                pick <= 0.0
            })
            .unwrap_or(open.len() - 1);
        let (p, from, _) = open.swap_remove(k);
        open.retain(|c| (c.0 - p).norm() > 0.6);
        sites.push(p);
        parents.push(from);
        if p.y < 1.0 {
            break;
        }
    }
    (sites, parents)
}

fn lightning(cx: &Cx) -> Result<Parts, String> {
    let high = cx.get("height") * 1e3;
    // Pieces of 50 m: the leader moves on in steps of that length.
    let step = 50.0;
    let rng = Rng::new(cx.count("seed") as u64, 0x1167);
    let (sites, parents) = grow(high / step, cx.get("eta"), 1.5, &rng);
    // The channel that reached the ground makes the return stroke.
    let mut main = vec![false; sites.len()];
    let mut at = sites.len() - 1;
    let bottom = sites[at];
    while !main[at] {
        main[at] = true;
        at = parents[at];
    }
    let place = |k: usize| sites[k] * step;
    let (mut strong, mut weak) = (Surf::default(), Surf::default());
    let wide = cx.get("glow");
    // An upward leader bridges the last piece.
    let foot = crooked(
        bottom * step,
        v(bottom.x * step, 0.0, bottom.z * step),
        &rng,
        9999,
        3,
    );
    strong.add(Surf::tube(&foot, 6, |_| 0.5 * wide));
    // Light goes with the current, and that with the number of pieces that a piece feeds.
    let mut fed = vec![1usize; sites.len()];
    for k in (1..sites.len()).rev() {
        fed[parents[k]] += fed[k];
    }
    for k in 1..sites.len() {
        if !main[k] && fed[k] < 4 {
            continue;
        }
        let path = crooked(place(parents[k]), place(k), &rng, 10_000 + k as u32, 3);
        if main[k] {
            strong.add(Surf::tube(&path, 6, |_| 0.5 * wide));
        } else {
            weak.add(Surf::tube(&path, 5, |_| 0.25 * wide));
        }
    }
    // The channel is a few centimetres thick. It is drawn wider and dimmer by the same factor, so that the
    // light per metre stays the same.
    let planck = cx.planck()?;
    let kelvin = Quantity::new(cx.get("temperature"));
    let real = 0.02;
    let light = |share: f64, width: f64| {
        rgb::sampled(|l| share * real / width * spectral_radiance(&planck, l, kelvin).value())
    };
    let dark = matte([0.0; 3]);
    // Branches carry the current of the leader only: about a twentieth of the light (unverified).
    Ok(vec![
        strong.with(dark.clone().with_emission_spectrum(light(1.0, wide)))?,
        weak.with(dark.with_emission_spectrum(light(0.05, 0.5 * wide)))?,
    ]
    .into())
}

fn aurora(cx: &Cx) -> Result<Parts, String> {
    let table = UpperAtmosphere::standard_1976();
    let (bottom, top, step) = (90e3, 400e3, 2.5e3);
    let profile = AtmosphereProfile::from_fn(&|h| table.sample(h), bottom, 500e3, 500.0);
    let law = RangeLaw::barrett_hays();
    let beam = MaxwellianBeam::from_energy_flux(
        Energy::new(cx.get("energy") * KEV_IN_J),
        cx.get("flux") * 1e-3,
        0.2,
    );
    let rows = ((top - bottom) / step) as usize + 1;
    let (green, red) = (oi_557(O1S_ENERGY_FRACTION), oi_630(O1D_ENERGY_FRACTION));
    // Photons per m³ and second at each height.
    let rates: Vec<[f64; 3]> = (0..rows)
        .map(|j| {
            let h = bottom + j as f64 * step;
            let q = beam.cell_power(&law, &profile, h, h + step, 48);
            let air = table.sample(Length::new(h + 0.5 * step));
            [
                green.volume_emission_rate(q, &air),
                red.volume_emission_rate(q, &air),
                n2_plus_428_rate(q, &air, ENERGY_PER_ION_PAIR_EV),
            ]
        })
        .collect();
    let seed = cx.count("seed") as u64;
    let half = 0.5e3 * cx.get("length");
    let folds = cx.get("folds");
    let t = cx.time;
    let deep = 60e3;
    let thick = cx.get("thickness") * 1e3;
    // Curtain along x: a sheet of falling electrons with folds that drift, and rays along the field.
    let middle = |x: f64| {
        let s = x / half;
        deep * (0.45 * (2.0 * PI * (0.7 * s + 0.01 * t)).sin()
            + 0.35 * folds * noise(seed, v(3.0 * s + 0.02 * t, 0.3 * folds, 0.0), 3))
    };
    let volume = |k: usize, nm: f64| {
        let peak = rates.iter().map(|r| r[k]).fold(0.0, f64::max).max(1e-300);
        let field = tabulate(v(-half, bottom, -deep), v(half, top, deep), 181, |p| {
            let d = (p.z - middle(p.x)) / thick;
            let j = (p.y - bottom) / step;
            let i = (j as usize).min(rows - 2);
            let r = rates[i][k] + (rates[i + 1][k] - rates[i][k]) * (j - i as f64).clamp(0.0, 1.0);
            let ray = (1.0 + 0.9 * noise(seed + 1, v(40.0 * p.x / half + 0.3 * t, 0.0, 0.0), 2))
                .max(0.05);
            r / peak * ray * (-0.5 * d * d).exp()
        })?;
        // One photon carries hc/λ; the light goes evenly to all sides.
        let power = peak * HC / (nm * 1e-9) / (4.0 * PI);
        let line = band(nm, 2.0);
        let area = 2.0e-9 * (2.0 * PI).sqrt();
        let field = Arc::new(field);
        Ok::<_, String>(
            cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?.with_emission(
                VolumeEmission::Field(field, rgb::sampled(|l| power / area * line.eval(l))),
            ),
        )
    };
    Ok(Parts {
        volumes: vec![volume(0, 557.7)?, volume(1, 630.0)?, volume(2, 427.8)?],
        ..Parts::default()
    })
}

fn gas_tube(cx: &Cx) -> Result<Parts, String> {
    let (long, r) = (cx.get("length"), 0.5e-3 * cx.get("tube"));
    let lines = if cx.count("gas") <= 1 {
        NEON_GLOW
    } else {
        ARGON_GLOW
    };
    // Electrons are lost at the wall: the glow follows `J0(2.405 r/R)` (Schottky).
    let core = 0.93 * r;
    let field = tabulate(v(-1.0, -1.0, -1.0), v(1.0, 1.0, 1.0), 41, |p| {
        let q = p.y.hypot(p.z);
        if q >= 1.0 {
            0.0
        } else {
            echo_optmat::wave_optics::bessel::j0(2.405 * q)
        }
    })?;
    // Of the power about `yield` leaves as light, evenly to all sides; the mean of J0 over the circle is
    // 0.432.
    let power = cx.get("power") * cx.get("yield") * 1e-2 / (0.432 * PI * core * core) / (4.0 * PI);
    let total: f64 = (360..=830)
        .map(|nm| line_spectrum(lines, 1.0, f64::from(nm)))
        .sum::<f64>()
        * 1e-9;
    let light = rgb::sampled(|l| power / total * line_spectrum(lines, 1.0, l.value() * 1e9));
    let y = 0.06;
    let field = Arc::new(field);
    let map = ToLocal {
        linear: echo_core::math::Mat3::from_rows([
            [2.0 / long, 0.0, 0.0],
            [0.0, 1.0 / core, 0.0],
            [0.0, 0.0, 1.0 / core],
        ]),
        translation: v(0.0, -y / core, 0.0),
    };
    let gas = cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
        .with_emission(VolumeEmission::Field(field, light))
        .placed(&map);
    // The thin glass is one surface that reflects like its two faces.
    let glass = crate::library::clear("N-BK7")?;
    let wall = crate::surfaces::layer(
        move |l| glass.refractive_index(l).unwrap_or(f64::NAN),
        echo_light::integrator::extended::ScalarField::Uniform(1e-3),
    );
    let path: Vec<V> = (0..=40)
        .map(|i| v(long * (f64::from(i) / 40.0 - 0.5), y, 0.0))
        .collect();
    let tube = Surf::tube(&path, 48, |_| r);
    let mut caps = Surf::default();
    let mut feet = Surf::default();
    for s in [-1.0, 1.0] {
        let x = s * 0.5 * long;
        caps.add(Surf::tube(
            &[v(x - 0.012, y, 0.0), v(x + 0.012, y, 0.0)],
            32,
            |_| 1.15 * r,
        ));
        feet.add(Surf::cuboid(
            v(x - 0.008, 0.0, -0.012),
            v(x + 0.008, y - 1.1 * r, 0.012),
        ));
    }
    let heat = cx.get("power") * long;
    let body = Obstacle::Can([-0.5 * long, y, 0.0], [long, 0.0, 0.0], r);
    Ok(Parts {
        primitives: vec![
            tube.with(crate::surfaces::bare(vec![wall]))?,
            caps.with(metal("Al", 0.2)?)?,
            feet.with(matte([0.1; 3]))?,
        ],
        volumes: vec![gas],
        sources: vec![Source {
            place: Place::Around(body),
            heat: 0.7 * heat,
            vapour: 0.0,
            smoke: [0.0; 2],
        }],
        obstacles: vec![body],
        ..Parts::default()
    })
}

fn ferrofluid(cx: &Cx) -> Result<Parts, String> {
    let surface = FerrofluidSurface::new(
        cx.param("em.existing_s07_c.ferro_density")?,
        Acceleration::new(cx.si("env.planet.surface_gravity")?),
        cx.param("em.existing_s07_c.ferro_surface_tension")?,
        cx.si("em.existing_s07_c.ferro_r0")?,
    )
    .map_err(text)?;
    let critical = surface.critical_magnetization().value();
    let push = cx.get("magnetization");
    let k = if push > 1.0 {
        surface
            .most_unstable_wavenumber(Quantity::new(push * critical))
            .map_err(text)?
            .value()
    } else {
        0.0
    };
    let (r, deep) = (0.045, 0.006);
    let wave = if k > 0.0 { 2.0 * PI / k } else { 1.0 };
    let pitch = wave * 2.0 / 3f64.sqrt();
    // Height of the spikes above the threshold: they appear at once with a finite height, about a third of
    // their distance, and grow with the field (Cowley & Rosensweig 1967; the numbers are unverified).
    let tall = if push > 1.0 {
        pitch * (0.3 + 0.9 * (push - 1.0)).min(1.3)
    } else {
        0.0
    };
    // Places of the spikes: a hexagonal net.
    let mut tips = Vec::new();
    let m = (r / pitch) as i32 + 2;
    for a in -m..=m {
        for b in -m..=m {
            let p = v(
                pitch * (f64::from(a) + 0.5 * f64::from(b)),
                0.0,
                pitch * 0.75f64.sqrt() * f64::from(b),
            );
            let q = p.norm();
            // The field of the magnet below falls off towards the rim, and with it the spikes.
            let f = 1.0 - (q / (0.88 * r)).powi(4);
            if f > 0.05 {
                tips.push((p, f.sqrt()));
            }
        }
    }
    let n = 420;
    let s = Surf::grid(360, n, true, |u, w| {
        let (sin, cos) = (2.0 * PI * u).sin_cos();
        let q = r * (1.0 - w);
        let (x, z) = (q * cos, -q * sin);
        let mut y = deep;
        for (p, f) in &tips {
            let d = (x - p.x).hypot(z - p.z) / (0.5 * pitch);
            if d < 1.0 {
                // Slender cone with a rounded tip that runs out smoothly.
                let cone = 1.0 - (d * d + 0.004).sqrt();
                y += tall * f * cone.max(0.0).powf(1.6);
            }
        }
        v(x, y, z)
    });
    let dish = Surf::lathe(
        &[
            (0.0, 0.0),
            (r + 0.003, 0.0),
            (r + 0.003, deep + 0.004),
            (r, deep + 0.004),
            (r, 0.002),
            (0.0, 0.002),
        ],
        128,
    );
    // Magnetite in oil: nearly black, index of oil.
    let oil = coat(flat(0.012), "fused_silica", Vec::new(), 0.02)?;
    Ok(vec![
        s.with(oil)?,
        dish.with(crate::stuff::glaze([0.72, 0.72, 0.73], 0.08, 64)?)?,
    ]
    .into())
}

fn iron_filings(cx: &Cx) -> Result<Parts, String> {
    let (long, wide, thick) = (0.08, 0.02, 0.01);
    // Bar magnet as rows of small magnets, magnetised along x. Remanence of an alnico or ferrite bar.
    let m = cx.get("remanence") / (4e-7 * PI);
    let mut bar = DipoleEnsemble::new();
    let (nx, nz) = (32, 6);
    let moment = m * long * wide * thick / f64::from(nx * nz);
    let q = Length::new;
    for i in 0..nx {
        for k in 0..nz {
            bar.push(Dipole {
                position: [
                    q(long * ((f64::from(i) + 0.5) / f64::from(nx) - 0.5)),
                    q(0.0),
                    q(wide * ((f64::from(k) + 0.5) / f64::from(nz) - 0.5)),
                ],
                moment: [
                    Quantity::new(moment),
                    Quantity::new(0.0),
                    Quantity::new(0.0),
                ],
            });
        }
    }
    let field = |x: f64, z: f64| -> Result<V, String> {
        // The paper lies on the magnet.
        let b = bar
            .field([q(x), q(0.5 * thick + 0.001), q(z)])
            .map_err(text)?;
        Ok(v(b[0].value(), b[1].value(), b[2].value()))
    };
    let (hx, hz) = (0.1, 0.07);
    let rng = Rng::new(cx.count("seed") as u64, 0xFE);
    let paper = thick + 0.0005;
    let mut dust = Surf::default();
    let count = cx.count("count");
    // Filings turn along the field and hang on to each other, head to tail: short chains.
    let grain = 0.0009;
    let chain = 6;
    for i in 0..(count / chain) as u32 {
        let u = |k| 2.0 * rng.uniform_f64(i, 0, k) - 1.0;
        let mut p = [hx * u(0), hz * u(1)];
        for j in 0..chain as u32 {
            let b = field(p[0], p[1])?;
            let flat = b.x.hypot(b.z);
            // The field must beat the friction on the paper; weaker ones leave the grain as it fell.
            let grip = b.norm() / (b.norm() + 0.0015);
            let w = |k| 2.0 * rng.uniform_f64(i, j + 1, k) - 1.0;
            let lay = v(b.x / flat, 0.0, b.z / flat) * grip + v(w(0), 0.0, w(1)) * (1.0 - grip);
            // Over the poles they stand up.
            let up = (b.y.abs() / b.norm()).powi(2) * grip;
            let d = (lay.normalized() * (1.0 - up).max(0.05).sqrt() + v(0.0, up.sqrt(), 0.0))
                .normalized();
            let size = grain * (0.7 + 0.3 * w(2).abs());
            let c = v(p[0], paper + 0.00012, p[1]);
            dust.add(Surf::tube(&[c, c + d * size], 5, |_| 0.00011));
            p = [p[0] + d.x * grain, p[1] + d.z * grain];
            if p[0].abs() > hx || p[1].abs() > hz {
                break;
            }
        }
    }
    let sheet = Surf::cuboid(v(-hx, thick, -hz), v(hx, paper, hz));
    let half = |a: f64, b: f64| Surf::cuboid(v(a, 0.0, -0.5 * wide), v(b, thick, 0.5 * wide));
    Ok(vec![
        dust.with(metal("Fe", 0.3)?)?,
        sheet.with(matte([0.82, 0.81, 0.78]))?,
        half(-0.5 * long, 0.0).with(crate::stuff::glaze([0.05, 0.1, 0.5], 0.15, 65)?)?,
        half(0.0, 0.5 * long).with(crate::stuff::glaze([0.6, 0.04, 0.03], 0.15, 66)?)?,
    ]
    .into())
}

fn levitation(cx: &Cx) -> Result<Parts, String> {
    let (r, h) = (0.5e-3 * cx.get("magnet"), 0.4e-3 * cx.get("magnet"));
    let volume = PI * r * r * h;
    let moment = cx.get("remanence") / (4e-7 * PI) * volume;
    let weight = 7500.0 * volume * cx.si("env.planet.surface_gravity")?;
    // A superconductor keeps the field out like a mirror: the magnet stands on its own image, two upright
    // dipoles at twice the height, `F = 3 μ0 m² / (2π (2z)⁴)`.
    let z = 0.5 * (3.0 * 4e-7 * PI * moment * moment / (2.0 * PI * weight)).powf(0.25);
    let (disc_r, disc_h, bath) = (0.02, 0.008, 0.012);
    let base = 0.006;
    let floor = base + disc_h;
    let middle = floor + z.max(0.5 * h);
    let turn = cx.get("tilt").to_radians();
    let mut magnet = Surf::lathe(
        &[
            (0.0, -0.5 * h),
            (r - 4e-4, -0.5 * h),
            (r, -0.5 * h + 4e-4),
            (r, 0.5 * h - 4e-4),
            (r - 4e-4, 0.5 * h),
            (0.0, 0.5 * h),
        ],
        96,
    );
    let (s, c) = turn.sin_cos();
    magnet.map(|p| v(p.x * c - p.y * s, p.x * s + p.y * c + middle, p.z));
    let lathe = |p: &[(f64, f64)]| Surf::lathe(p, 96);
    let tray = lathe(&[
        (0.0, 0.0),
        (0.034, 0.0),
        (0.036, bath + 0.004),
        (0.034, bath + 0.004),
        (0.032, base),
        (0.0, base),
    ]);
    let ceramic = lathe(&[(0.0, base), (disc_r, base), (disc_r, floor), (0.0, floor)]);
    let sources = vec![Source {
        // Boiling nitrogen at 77 K: heat goes into it and the air above gets cold and foggy.
        place: Place::Column {
            foot: [0.0, bath + 0.004, 0.0],
            radius: 0.032,
            height: 0.004,
        },
        heat: crate::air::exchange(-196.0, 20.0, 0.032) * PI * 0.032 * 0.032 * -216.0,
        vapour: 0.0,
        smoke: [0.0; 2],
    }];
    Ok(Parts {
        primitives: vec![
            magnet.with(metal("Cr", 0.06)?)?,
            tray.with(matte([0.8, 0.8, 0.82]))?,
            ceramic.with(matte([0.03; 3]))?,
        ],
        sources,
        obstacles: vec![Obstacle::Can([0.0; 3], [0.0, floor, 0.0], 0.034)],
        ..Parts::default()
    })
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "lightning",
        label: "雷",
        group: Group::Electric,
        terms: &["PH-09-025", "PH-09-026", "PH-07-048"],
        about: "電場の強い先ほど伸びやすいという規則で枝を育て、地面に届いた道を強く光らせる",
        inputs: &[
            input("height", "雲の底の高さ", "km", 2.0, 0.5, 6.0),
            input("eta", "枝の少なさ", "1", 7.0, 1.0, 12.0),
            input("temperature", "放電路の温度", "K", 28000.0, 6000.0, 36000.0),
            input(
                "glow",
                "描く太さ（明るさの合計は変えない）",
                "m",
                9.0,
                0.05,
                40.0,
            ),
            SEED,
        ],
        duration: None,
        view: View::new([0.0, 30.0, 4600.0], [0.0, 1000.0, 0.0], 32.0, Light::Dark),
        build: lightning,
    },
    Phenomenon {
        id: "aurora",
        label: "オーロラ",
        group: Group::Electric,
        terms: &["PH-18-028", "PH-21-015", "PH-08-094"],
        about: "降ってくる電子が大気に落とすエネルギーから、緑・赤・青紫の線の明るさを高さごとに求める。幕のひだの形は乱数",
        inputs: &[
            input("energy", "電子のエネルギー", "keV", 4.0, 0.5, 20.0),
            input("flux", "エネルギーの流れ", "mW/m²", 10.0, 0.1, 100.0),
            input("length", "幕の長さ", "km", 500.0, 50.0, 1000.0),
            input("folds", "ひだ", "1", 1.0, 0.0, 3.0),
            input("thickness", "幕の厚さ", "km", 4.0, 2.0, 20.0),
            SEED,
        ],
        duration: Some(60.0),
        view: View::new(
            [0.0, 2.0, 230000.0],
            [0.0, 165000.0, 0.0],
            62.0,
            Light::Dark,
        ),
        build: aurora,
    },
    Phenomenon {
        id: "gas_tube",
        label: "ネオン管",
        group: Group::Electric,
        terms: &["PH-07-052", "PH-08-094", "PH-08-065"],
        about: "気体ごとに決まった線スペクトルで光る。気体は 1 ネオン 2 アルゴン",
        inputs: &[
            input("gas", "気体の番号", "1", 1.0, 1.0, 2.0),
            input("power", "電力", "W/m", 15.0, 0.5, 60.0),
            input("yield", "可視光になる割合", "%", 4.0, 0.1, 30.0),
            input("tube", "管の太さ", "mm", 12.0, 4.0, 40.0),
            input("length", "管の長さ", "m", 0.4, 0.05, 2.0),
        ],
        duration: None,
        view: View::new([0.12, 0.16, 0.6], [0.0, 0.045, 0.0], 34.0, Light::Dark),
        build: gas_tube,
    },
    Phenomenon {
        id: "ferrofluid",
        label: "磁性流体のとげ",
        group: Group::Electric,
        terms: &["PH-07-071"],
        about: "磁場がある強さを超えると表面が六角に並ぶとげになる。間隔は重力と表面張力で決まる。とげの高さは近似",
        inputs: &[input(
            "magnetization",
            "磁化（しきい値に対する比）",
            "1",
            1.12,
            0.0,
            3.0,
        )],
        duration: None,
        view: View::new([0.0, 0.065, 0.12], [0.0, 0.008, 0.0], 36.0, Light::Studio),
        build: ferrofluid,
    },
    Phenomenon {
        id: "iron_filings",
        label: "棒磁石と砂鉄",
        group: Group::Electric,
        terms: &["PH-07-012", "PH-07-017", "PH-07-018"],
        about: "紙の上の鉄の粒が磁場の向きにそろい、つながって筋になる",
        inputs: &[
            input(
                "remanence",
                "磁石の強さ（残留磁束密度）",
                "T",
                0.4,
                0.0,
                1.4,
            ),
            input("count", "粒の数", "1", 26000.0, 100.0, 60000.0),
            SEED,
        ],
        duration: None,
        view: View::new([0.0, 0.22, 0.09], [0.0, 0.01, 0.004], 38.0, Light::Studio),
        build: iron_filings,
    },
    Phenomenon {
        id: "levitation",
        label: "超伝導体の上に浮く磁石",
        group: Group::Electric,
        terms: &["PH-07-061", "PH-07-063", "PH-06-030"],
        about: "超伝導体は磁場を押し出すので、磁石は自分の鏡像に押されて浮く。液体窒素で冷えた空気は [air] に伝わる",
        inputs: &[
            input("magnet", "磁石の直径", "mm", 10.0, 2.0, 30.0),
            input(
                "remanence",
                "磁石の強さ（残留磁束密度）",
                "T",
                1.2,
                0.1,
                1.4,
            ),
            input("tilt", "傾き", "°", 6.0, 0.0, 30.0),
        ],
        duration: None,
        view: View::new([0.02, 0.055, 0.15], [0.0, 0.018, 0.0], 32.0, Light::Studio),
        build: levitation,
    },
];
