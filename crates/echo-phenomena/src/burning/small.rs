//! Small flames: a match, a candle that is blown out and lit again through its smoke, plastic that drips, a
//! singing flame, a kitchen burner short of air.

use std::f64::consts::PI;

use echo_chem::fire_dynamics::{drop_volume, tate_drop_mass, thick_solid_ignition_time};
use echo_chem::flame_phenomena::{co_equilibrium_mole_fraction, rayleigh_growth_rate};
use echo_core::rng::Rng;
use echo_core::units::{Density, Length, Quantity, Temperature, Time, Velocity};
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::extended::grain::Pattern;
use echo_light::integrator::{Material, Primitive};

use super::flames::{
    Smoke, Tongue, Wisp, blank, chaos, daylight, desk, embers, lamp, lit, mix, panel, pictured,
    shift, smooth, text,
};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::stuff::{self, fractal, term};
use crate::surfaces::{bare, glow, layer, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, library};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

/// Light of the blue zone in the middle of the sheet of a small diffusion flame, W m⁻³ sr⁻¹ (order of
/// magnitude, unverified).
const BLUE: f64 = 60.0;

/// Glass wall seen as one surface.
pub(super) fn wall(thick: f64) -> Result<Material, String> {
    let g = library::clear("N-BK7")?;
    Ok(bare(vec![layer(
        move |l| g.refractive_index(l).unwrap_or(f64::NAN),
        ScalarField::Uniform(thick),
    )]))
}

fn moved(mut s: Surf, by: V) -> Surf {
    s.map(|p| p + by);
    s
}

// ---------------------------------------------------------------- match

/// Heat that a glowing coil sends to the head of the match, W/m²: `F ε σ T⁴`.
fn from_coil(sigma: f64, kelvin: f64) -> f64 {
    0.5 * 0.85 * sigma * kelvin.powi(4)
}

/// Seconds until the head lights: a thick solid under a constant heat flux.
///
/// Terms: PH-12-030
pub(super) fn delay(sigma: f64, coil: f64) -> Result<f64, String> {
    // Conductivity, density and heat of the head, and the temperature at which it lights: typical, unverified.
    let t = thick_solid_ignition_time(
        Quantity::new(0.30),
        Density::new(1700.0),
        Quantity::new(1000.0),
        Temperature::new(455.0),
        Temperature::new(293.0),
        Quantity::new(from_coil(sigma, coil)),
    )
    .map_err(text)?;
    Ok(t.value())
}

fn match_strike(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let coil = cx.get("coil");
    let wait = delay(cx.si("const.sigma_SB")?, coil)?;
    let since = cx.time - wait;
    let (foot, high, side) = (0.016, 0.060, 0.0011);
    // Once the head has gone off, the wood gives gas and the flame walks down.
    let burnt = (0.0013 * (since - 0.45)).clamp(0.0, 0.035);
    let top = foot + high;
    // Charred wood bends over.
    let line = |y: f64| {
        let over = (y - (top - burnt)).max(0.0);
        v(-9.0 * over * over, y, 2.0 * over * over)
    };
    let (n, m) = (24usize, 220usize);
    let done = |y: f64| smooth(0.0, 0.004, y - (top - burnt));
    let mut stick = Surf::grid(n, m, false, |u, w| {
        let a = 2.0 * PI * u;
        let y = foot - 0.008 + (high + 0.008) * w;
        let (s, co) = a.sin_cos();
        // Square section with rounded edges, thinner where it has charred.
        let k = side / (co.powi(8) + s.powi(8)).powf(0.125);
        let char = done(y);
        let r = k
            * (1.0 - 0.30 * char)
            * (1.0 + 0.22 * char * c.sum(v(co * 2.0, y * 1500.0, s * 2.0) + o, 3, 1.0));
        line(y) + v(r * co, 0.0, -r * s)
    });
    let uv: Vec<[f64; 2]> = (0..stick.v.len())
        .map(|i| {
            [
                (i % (n + 1)) as f64 / n as f64,
                (i / (n + 1)) as f64 / m as f64,
            ]
        })
        .collect();
    stick.t.retain(|t| t[0] != t[1]);
    let hot = flat_up(cx, foot, top + 0.004, |y| {
        // Char glows where the flame has just left it.
        let d = y - (top - burnt);
        if burnt > 0.0 && d > 0.0 {
            620.0 + 420.0 * (-(d / 0.012)).exp()
        } else {
            300.0
        }
    })?;
    let wood = pictured(
        stick,
        &uv,
        [64, 900],
        |u, w| {
            let y = foot - 0.008 + (high + 0.008) * w;
            let fibre = c.sum(v(u * 26.0, y * 90.0, 4.0) + o, 4, 1.0);
            let fresh = mix([0.66, 0.50, 0.31], [0.50, 0.34, 0.18], 0.5 + 0.8 * fibre);
            let brown = mix(
                fresh,
                [0.10, 0.045, 0.018],
                smooth(-0.0045, -0.0005, y - (top - burnt)) * f64::from(u8::from(burnt > 0.0)),
            );
            mix(
                brown,
                [0.018, 0.017, 0.017],
                done(y) * f64::from(u8::from(burnt > 0.0)),
            )
        },
        blank(0.6, vec![fractal([0.0008; 3], 3, 2e-5, 881)], 0.0)?.with_thermal(hot.clone()),
    )?;
    let head_at = line(top - 0.0004);
    let ball = echo_light::geometry::icosphere(1.0, 5).map_err(text)?;
    let mut head = Surf {
        v: ball.vertices,
        t: ball.triangles,
    };
    let swollen = 1.0 + 0.16 * smooth(0.0, 0.3, since);
    head.map(|p| {
        let rough = 1.0
            + 0.05 * c.sum(p * 5.0 + o, 3, 1.0)
            + 0.22 * smooth(0.0, 0.3, since) * c.sum(p * 2.6 + o, 3, 1.0);
        head_at + v(p.x * 0.00175, p.y * 0.0031, p.z * 0.00175) * (rough * swollen)
    });
    let skin = if since < 0.0 {
        stuff::glaze([0.30, 0.045, 0.030], 0.45, 882)?
    } else {
        let t = 300.0 + 1250.0 * (-since / 0.5).exp() + 420.0 * smooth(0.0, 0.5, since);
        matte([0.020, 0.018, 0.018]).with_thermal(glow(cx, ScalarField::Uniform(t))?)
    };
    let mut primitives = vec![wood, head.round(skin)?];
    // Cork that holds the match.
    let cork = [
        (0.0, 0.0),
        (0.0105, 0.0),
        (0.0112, 0.0008),
        (0.0122, 0.0205),
        (0.0116, 0.0213),
        (0.0, 0.0213),
    ];
    let grains = stuff::Kit {
        tones: [[0.10, 0.05, 0.025], [0.46, 0.30, 0.16], [0.60, 0.42, 0.24]]
            .iter()
            .map(|&c| crate::rgb::reflectance(c))
            .collect(),
        tone: stuff::grain(
            0.55,
            (0.0, 1.0),
            vec![
                fractal([0.0016; 3], 3, 0.35, 883),
                term(Pattern::Cracks { width: 0.10 }, 0.003, -0.35, 884),
            ],
        ),
        index: 1.45,
        alpha: stuff::grain(0.6, (0.3, 0.9), vec![]),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.0016; 3], 3, 1.2e-4, 883)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()?;
    primitives.push(Surf::lathe(&cork, 96).round(grains)?);
    // Glowing coil beside the head, on two posts in a ceramic foot; it is switched off once the match burns.
    let far = 0.0075;
    let axis = v(far, top - 0.0005, 0.0);
    let turns = 7.0;
    let wire: Vec<V> = (0..=420)
        .map(|i| {
            let s = f64::from(i) / 420.0;
            let (sin, cos) = (2.0 * PI * turns * s).sin_cos();
            axis + v(0.0032 * cos, 0.013 * (s - 0.5), 0.0032 * sin)
        })
        .collect();
    let kelvin = if since < 0.3 {
        coil
    } else {
        (coil - 300.0) * (-(since - 0.3) / 1.6).exp() + 300.0
    };
    primitives.push(
        Surf::tube(&wire, 8, |_| 0.0004).round(
            matte([0.12, 0.115, 0.11]).with_thermal(glow(cx, ScalarField::Uniform(kelvin))?),
        )?,
    );
    let mut posts = Surf::default();
    for z in [-1.0, 1.0] {
        let end = axis + v(0.0032, 0.0065 * z, 0.0);
        let low = v(0.030, 0.010, 0.007 * z);
        posts.add(Surf::tube(
            &[
                low,
                v(0.030, end.y - 0.004, 0.007 * z),
                v(0.026, end.y, 0.006 * z),
                end,
            ],
            12,
            |_| 0.0009,
        ));
    }
    primitives.push(posts.round(metal("Cu", 0.22)?)?);
    let base = [
        (0.0, 0.0),
        (0.0185, 0.0),
        (0.019, 0.0006),
        (0.019, 0.0095),
        (0.0180, 0.0105),
        (0.0, 0.0105),
    ];
    primitives.push(
        moved(Surf::lathe(&base, 96), v(0.030, 0.0, 0.0)).round(stuff::glaze(
            [0.72, 0.70, 0.65],
            0.25,
            885,
        )?)?,
    );
    primitives.extend(desk(cx, cx.get("lamp"), 0.16, [0.16, 0.17, 0.19])?);
    let mut volumes = Vec::new();
    let box_ = (
        v(-0.024, foot + 0.010, -0.022),
        v(0.022, top + 0.050, 0.022),
    );
    if since > 0.0 {
        // The head goes off in a ragged ball of flame; then the wood burns quietly.
        let flash = smooth(0.0, 0.06, since) * smooth(0.75, 0.25, since);
        let calm = smooth(0.25, 0.9, since);
        let flame = Tongue {
            r: 0.0052,
            tall: 0.036,
            ppm: cx.get("soot"),
            hot: cx.get("temperature"),
        };
        let root = line(top - burnt) - v(0.0, 0.0055, 0.0);
        let quiver = |y: f64| 0.0016 * c.at(v(3.0, y * 60.0 - 5.0 * cx.time, 0.0) + o) * (y / 0.03);
        volumes.extend(lit(cx, box_, 190, BLUE, |p| {
            let mut out = (0.0, 300.0, 0.0);
            if calm > 0.0 {
                let y = p.y - root.y;
                // The flame follows the bent char, then stands upright.
                let mid = line(p.y.min(top)).x;
                let q = v(p.x - mid * 0.8 - quiver(y), y / calm.max(0.05), p.z);
                out = flame.at(q);
                out.0 *= calm;
            }
            if flash > 0.0 {
                let q = p - head_at - v(0.0, 0.004 + 0.012 * since, 0.0);
                let r = 0.0125 * (0.35 + 0.65 * flash);
                let n = c.sum(v(q.x, q.y - 0.5 * since, q.z) * 210.0 + o, 4, 0.8);
                let rich = 1.0 - v(q.x, 0.72 * q.y, q.z).norm() / r + 0.65 * n;
                let share = 5e-6 * flash * smooth(0.0, 0.25, rich);
                if share > out.0 {
                    out = (share, 2150.0 - 450.0 * smooth(0.5, 0.0, rich), out.2);
                }
            }
            out
        })?);
        let puff = Wisp {
            speed: 0.42,
            rolls: 0.022,
            calm: 0.045,
            rate: 0.004,
            since: (since, (since - 0.7).max(0.0)),
            time: cx.time,
            seed,
        };
        if since < 1.4 {
            volumes.push(puff.drift(
                Smoke::Pale,
                (v(-0.05, top, -0.05), v(0.05, top + 0.12, 0.05)),
                130,
                200_000,
                |u, w| {
                    let a = 2.0 * PI * u;
                    head_at + v(0.007 * w * a.cos(), 0.010 * w, 0.007 * w * a.sin())
                },
            )?);
        }
        if since < 0.6 {
            let rng = Rng::new(seed, 0x3A7);
            let bits = (0..26u32).map(|i| {
                let u = |k| rng.uniform_f64(i, 0, k);
                let a = 2.0 * PI * u(0);
                let way = v(a.cos(), 1.2 * u(1) - 0.2, a.sin());
                let at = head_at + way * (0.006 + 0.9 * since * (0.02 + 0.07 * u(2)));
                (
                    at,
                    way * (0.0008 + 0.0025 * u(3)),
                    5e-5,
                    1300.0 + 300.0 * u(4),
                )
            });
            primitives.extend(embers(cx, bits)?);
        }
    } else if since > -0.55 * wait {
        // The hot head gives off vapour before it lights.
        let puff = Wisp {
            speed: 0.16,
            rolls: 0.016,
            calm: 0.03,
            rate: 0.0003 * (1.0 + since / (0.55 * wait)),
            since: (since + 0.55 * wait, 0.0),
            time: cx.time,
            seed,
        };
        volumes.push(puff.drift(
            Smoke::Pale,
            (v(-0.03, top - 0.002, -0.03), v(0.03, top + 0.06, 0.03)),
            110,
            120_000,
            |u, w| head_at + v(0.0016 * (u - 0.2), 0.002, 0.003 * (w - 0.5)),
        )?);
    }
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

/// Temperature that depends on the height only.
fn flat_up(
    cx: &Cx,
    lo: f64,
    hi: f64,
    kelvin: impl Fn(f64) -> f64,
) -> Result<echo_light::integrator::extended::Thermal, String> {
    const N: usize = 200;
    let step = (hi - lo) / N as f64;
    glow(
        cx,
        ScalarField::Axial {
            origin: v(0.0, lo, 0.0),
            axis: v(0.0, 1.0, 0.0),
            step,
            values: (0..=N).map(|i| kelvin(lo + step * i as f64)).collect(),
        },
    )
}

pub(super) const MATCH_STRIKE: Phenomenon = Phenomenon {
    id: "match_strike",
    label: "マッチの着火",
    group: Group::Fire,
    terms: &["PH-12-001", "PH-12-030", "PH-12-011"],
    about: "赤熱したコイルの放射で頭が温まり、遅れて火がつく。遅れは、厚い固体が一定の熱を受けて着火温度に達するまでの時間（軸木の頭の物性は代表値、unverified）。頭が一気に燃えたあと、軸木から出るガスの炎になり、火は軸を下りながら炭を残す。炎の外形は写真に合わせた形、火の玉と煙の乱れは乱数",
    inputs: &[
        input("coil", "コイルの温度", "K", 1190.0, 1000.0, 1500.0),
        input("temperature", "炎の温度", "K", 1880.0, 1400.0, 2200.0),
        input("soot", "すすの量", "ppm", 2.2, 0.0, 10.0),
        input("lamp", "明かりの輝度", "cd/m²", 24000.0, 0.0, 100000.0),
        SEED,
    ],
    duration: Some(12.0),
    view: View::new([0.012, 0.092, 0.20], [0.006, 0.062, 0.0], 32.0, Light::Void),
    build: match_strike,
};

// ---------------------------------------------------------------- candle

/// Speed (m/s) at which the flame runs down the trail of wax vapour (order of magnitude, unverified).
const TRAIL: f64 = 0.9;

fn candle_out(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let candle = crate::find("candle").ok_or("candle")?;
    let mut primitives = candle.build(cx.params, &[], 0.0)?.primitives;
    let tip = v(0.0006, 0.072, 0.0);
    let again = cx.get("again");
    // The ember on the wick cools as its char burns off.
    let t = cx.time;
    let ember = 1050.0 * (-t / 14.0).exp() + 60.0;
    let coal = moved(
        Surf::tube(
            &[
                v(-0.0002, -0.0016, 0.0),
                v(0.0, -0.0006, 0.0),
                v(0.0003, 0.0003, 0.0),
            ],
            12,
            |i| [0.00083, 0.00088, 0.0005][i],
        ),
        tip,
    );
    // A second flame is held into the smoke; when it touches the trail the flame runs down to the wick.
    let taper = 0.066;
    let caught = t - again;
    let run = (caught * TRAIL).max(0.0);
    let lit_again = caught > 0.0 && run > taper;
    if !lit_again {
        primitives.push(coal.round(
            matte([0.02; 3]).with_thermal(glow(cx, ScalarField::Uniform(ember.max(300.0)))?),
        )?);
    }
    let mut volumes = Vec::new();
    let out = if lit_again {
        caught - taper / TRAIL
    } else {
        0.0
    };
    // White smoke is wax vapour that has condensed. It stops when the wick burns again.
    let wisp = Wisp {
        speed: cx.get("rise"),
        rolls: 0.026,
        calm: 0.115,
        rate: cx.get("smoke") * 1e-3 * (-t / 9.0).exp(),
        since: (t.max(0.05), out),
        time: t,
        seed,
    };
    volumes.push(wisp.drift(
        Smoke::Pale,
        (v(-0.055, tip.y - 0.002, -0.055), v(0.055, 0.31, 0.055)),
        270,
        900_000,
        |u, w| {
            let a = 2.0 * PI * u;
            let r = 0.0010 * (0.75 + 0.25 * w);
            tip + v(r * a.cos(), 0.0, r * a.sin())
        },
    )?);
    let small = Tongue {
        r: 0.0036,
        tall: 0.024,
        ppm: 2.2,
        hot: 1880.0,
    };
    if caught > -0.6 {
        // Burning taper that comes in from the side.
        let come = smooth(-0.6, 0.0, caught) * smooth(1.6, 0.9, caught);
        let end = tip + v(0.004 + 0.06 * (1.0 - come), taper, 0.0);
        let stick = Surf::tube(
            &[end, end + v(0.05, 0.016, 0.02), end + v(0.13, 0.03, 0.05)],
            14,
            |i| 0.0016 * (1.0 - 0.45 * f64::from(u8::from(i == 0))),
        );
        primitives.push(stick.round(stuff::glaze([0.70, 0.62, 0.42], 0.35, 891)?)?);
        volumes.extend(lit(
            cx,
            (
                end + v(-0.012, -0.008, -0.012),
                end + v(0.012, 0.030, 0.012),
            ),
            120,
            BLUE,
            |p| small.at(p - end + v(0.0, 0.005, 0.0)),
        )?);
    }
    if caught > 0.0 && !lit_again {
        // Blue flash on its way down the trail.
        let y = tip.y + taper - run;
        volumes.extend(lit(
            cx,
            (
                v(-0.010, tip.y, -0.010),
                v(0.010, tip.y + taper + 0.004, 0.010),
            ),
            170,
            3.0 * BLUE,
            |p| {
                let tail = smooth(0.030, 0.0, p.y - y) * smooth(-0.004, 0.0, p.y - y);
                let r = p.x.hypot(p.z) / (0.0022 + 0.08 * (p.y - y).max(0.0));
                let g = tail * (-r * r).exp();
                (0.8e-6 * g * smooth(0.0, 0.012, p.y - y), 1800.0, g)
            },
        )?);
    }
    if lit_again {
        let grown = smooth(0.0, 0.8, out);
        let flame = Tongue {
            r: 0.0046,
            tall: 0.012 + 0.024 * grown,
            ppm: 2.0,
            hot: 1900.0,
        };
        let root = v(0.0, 0.0655, 0.0);
        volumes.extend(lit(
            cx,
            (v(-0.009, root.y, -0.009), v(0.009, root.y + 0.040, 0.009)),
            160,
            BLUE,
            |p| {
                let q = p - root;
                let sway = 0.0012 * c.at(v(1.0, 25.0 * q.y - 4.0 * t, 0.0) + o) * q.y / 0.03;
                flame.at(q - v(sway, 0.0, 0.0))
            },
        )?);
    }
    primitives.extend(backlit(cx, cx.get("lamp"))?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

/// Dark wall and table with a lamp behind the thing at the right, out of the picture: smoke shows best in
/// light that comes towards the camera.
fn backlit(cx: &Cx, nits: f64) -> Result<Vec<Primitive>, String> {
    let mut list = desk(cx, 0.10 * nits, 0.30, [0.050, 0.056, 0.066])?;
    list.push(panel(
        v(0.90, 0.40, -0.45),
        v(0.0, 0.14, 0.0),
        0.17,
        lamp(cx, nits, 5200.0)?,
    )?);
    Ok(list)
}

pub(super) const CANDLE_OUT: Phenomenon = Phenomenon {
    id: "candle_out",
    label: "消えたろうそくの煙と再着火",
    group: Group::Fire,
    terms: &["PH-12-015", "PH-12-016", "PH-12-033", "PH-05-054"],
    about: "炎を吹き消すと、熱い芯から出たろうの蒸気が白い煙になって昇る。煙の粒を空気の流れに乗せて運ぶので、すじが薄い膜になって巻く。別の火を煙に近づけると、火が煙を伝って下り、芯に戻る。空気の渦の並びと炎の外形は決まった形ではなく、渦は乱数、炎は写真に合わせた形",
    inputs: &[
        input("rise", "煙の昇る速さ", "m/s", 0.24, 0.05, 1.0),
        input("smoke", "煙の量", "mg/s", 0.10, 0.0, 5.0),
        input("again", "火を近づける時刻", "s", 6.0, 0.5, 60.0),
        input("lamp", "明かりの輝度", "cd/m²", 45000.0, 0.0, 400000.0),
        SEED,
    ],
    duration: Some(9.0),
    view: View::new([0.0, 0.155, 0.44], [0.0, 0.142, 0.0], 32.0, Light::Void),
    build: candle_out,
};

// ---------------------------------------------------------------- drips

fn burning_drip(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let g = cx.si("env.planet.surface_gravity")?;
    let neck = 0.5 * cx.get("neck") * 1e-3;
    // Molten polyethylene: tension 0.028 N/m, 760 kg/m³ (unverified).
    let mass = tate_drop_mass(Length::new(neck), 0.028, g).map_err(text)?;
    let volume = drop_volume(mass, Density::new(760.0))
        .map_err(text)?
        .value();
    let r = (3.0 * volume / (4.0 * PI)).cbrt();
    // Burning melts this much, kg/s.
    let every = mass.value() / (cx.get("melt") * 1e-6);
    let phase = (cx.time / every + 0.95).fract();
    let high = 0.155;
    let (floor, wide) = (0.006, 0.009);
    // Strip of plastic held by a clamp at the left; its burning end has sagged and rounded.
    let end = 0.012;
    let line = |s: f64| {
        let x = -0.085 + (0.085 + end) * s;
        let sag = smooth(-0.03, end, x);
        v(x, high - 0.022 * sag * sag, 0.0)
    };
    let mut strip = Surf::grid(48, 200, false, |u, w| {
        let a = 2.0 * PI * u;
        let (s, co) = a.sin_cos();
        let q = smooth(0.62, 1.0, w);
        // Flat strip that melts into a round end.
        let (b, h) = (wide + (0.0042 - wide) * q, 0.0016 + 0.0026 * q);
        let close = (1.0 - smooth(0.965, 1.0, w).powi(3)).max(0.02).sqrt();
        let flat = 1.0 / (co.powi(4) + s.powi(4)).powf(0.25);
        let k = 1.0 + (flat - 1.0) * (1.0 - q);
        let lump = 1.0 + 0.10 * q * c.sum(v(w * 40.0, co, s) + o, 2, 1.0);
        line(w) + v(0.0, h * s * k, -b * co * k) * (close * lump)
    });
    let uv: Vec<[f64; 2]> = (0..strip.v.len())
        .map(|i| [(i % 49) as f64 / 48.0, (i / 49) as f64 / 200.0])
        .collect();
    strip.t.retain(|t| t[0] != t[1]);
    let melt = blank(0.10, vec![], 0.0)?;
    let mut primitives = vec![pictured(
        strip,
        &uv,
        [96, 800],
        |u, w| {
            let n = c.sum(v(u * 9.0, w * 26.0, 2.0) + o, 4, 1.0);
            let clean = [0.60, 0.61, 0.60];
            let clear = mix(clean, [0.22, 0.19, 0.15], smooth(0.62, 0.86, w + 0.05 * n));
            mix(
                clear,
                [0.022, 0.020, 0.019],
                smooth(0.78, 0.96, w + 0.09 * n),
            )
        },
        melt.clone(),
    )?];
    let mouth = line(1.0) + v(-0.004, -0.0035, 0.0);
    let dark = stuff::glaze([0.045, 0.040, 0.036], 0.08, 901)?;
    let ball = |at: V, r: f64, stretch: f64| {
        moved(
            Surf::lathe(
                &(0..=28)
                    .map(|i| {
                        let (s, co) = (PI * (f64::from(i) / 28.0 - 0.5)).sin_cos();
                        // A little tail above.
                        let tail = if s > 0.0 {
                            1.0 - 0.45 * s * s * (stretch - 1.0).min(1.0)
                        } else {
                            1.0
                        };
                        (
                            if i % 28 == 0 {
                                0.0
                            } else {
                                co * r * tail / stretch.sqrt()
                            },
                            s * r * stretch,
                        )
                    })
                    .collect::<Vec<_>>(),
                48,
            ),
            at,
        )
    };
    // The drop swells and hangs lower until it lets go.
    let hang = r * phase.cbrt();
    let at = mouth - v(0.0, 0.9 * hang + 0.002 * phase, 0.0);
    primitives.push(ball(at, hang.max(2e-4), 1.0 + 0.35 * phase).round(dark.clone())?);
    let thread = Surf::tube(&[mouth + v(0.0, 0.002, 0.0), at], 16, |i| {
        if i == 0 { neck } else { 0.8 * hang.min(neck) }
    });
    primitives.push(thread.round(dark.clone())?);
    // Drops on their way: they left at the end of the last periods.
    let reach = high - 0.026 - floor;
    let fall = (2.0 * reach / g).sqrt();
    let mut falling = Vec::new();
    for k in 0..6 {
        let age = (phase + f64::from(k)) * every;
        if age < fall {
            falling.push((mouth - v(0.0, r + 0.5 * g * age * age, 0.0), g * age));
        }
    }
    for (p, _) in &falling {
        primitives.push(ball(*p, r, 1.12).round(dark.clone())?);
    }
    // Pool that goes on burning in a dish of sand.
    let pool = Surf::heights((0.021, 0.018), (150, 130), |x, z| {
        let p = v(x + 0.001, 0.0, z);
        let q = (p.x / 0.0145).hypot(p.z / 0.0125) + 0.22 * c.sum(p * 140.0 + o, 3, 1.0);
        floor + 0.0026 * (1.0 - q * q).max(-0.6)
    });
    primitives.push(moved(pool, v(mouth.x, 0.0, 0.0)).round(dark)?);
    let dish = [
        (0.0, 0.0),
        (0.046, 0.0),
        (0.052, 0.003),
        (0.0545, 0.0135),
        (0.0535, 0.0142),
        (0.0522, 0.0135),
        (0.050, 0.0045),
    ];
    primitives
        .push(moved(Surf::lathe(&dish, 160), v(mouth.x, 0.0, 0.0)).round(metal("Fe", 0.28)?)?);
    let sand = Surf::heights((0.055, 0.055), (260, 260), |x, z| {
        if x.hypot(z) > 0.0515 {
            -0.001
        } else {
            floor - 0.0002 + 0.0008 * c.sum(v(x * 70.0, 0.4, z * 70.0) + o, 4, 1.0)
        }
    });
    primitives.push(moved(sand, v(mouth.x, 0.0, 0.0)).round(stuff::sand("sand_del2_dry", 902)?)?);
    // Stand with a clamp.
    let mut iron = Surf::tube(&[v(-0.115, 0.004, 0.0), v(-0.115, 0.215, 0.0)], 24, |_| {
        0.0045
    });
    iron.add(Surf::block(
        v(-0.155, 0.0, -0.05),
        v(-0.075, 0.008, 0.05),
        0.0012,
    ));
    iron.add(Surf::block(
        v(-0.127, high - 0.011, -0.012),
        v(-0.103, high + 0.011, 0.012),
        0.0015,
    ));
    iron.add(Surf::block(
        v(-0.103, high + 0.0015, -0.010),
        v(-0.066, high + 0.0052, 0.010),
        0.001,
    ));
    iron.add(Surf::block(
        v(-0.103, high - 0.0052, -0.010),
        v(-0.066, high - 0.0015, 0.010),
        0.001,
    ));
    primitives.push(iron.with(metal("Fe", 0.32)?)?);
    primitives.extend(desk(cx, cx.get("lamp"), 0.26, [0.20, 0.21, 0.23])?);
    // Flames: on the strip, around each drop, on the pool.
    let ppm = cx.get("soot");
    let main = Tongue {
        r: 0.0088,
        tall: 0.062,
        ppm,
        hot: 1750.0,
    };
    let root = line(0.93) - v(0.0, 0.010, 0.0);
    let sway = |y: f64, k: f64| {
        0.006 * c.at(v(k, 16.0 * y - 6.5 * cx.time, 0.0) + o) * (y / 0.05).max(0.0)
    };
    let mut volumes = lit(
        cx,
        (
            v(-0.034, high - 0.045, -0.018),
            v(0.034, high + 0.060, 0.018),
        ),
        190,
        BLUE,
        |p| {
            let q = p - root;
            let q = v(q.x - sway(q.y, 1.0), q.y, q.z - sway(q.y, 9.0));
            // The flame reaches along the strip.
            let q = v(if q.x < 0.0 { 0.62 * q.x } else { 1.1 * q.x }, q.y, q.z);
            main.at(q)
        },
    )?;
    let low = Tongue {
        r: 0.0125,
        tall: 0.042,
        ppm,
        hot: 1720.0,
    };
    volumes.extend(lit(
        cx,
        (
            v(mouth.x - 0.022, floor, -0.022),
            v(mouth.x + 0.022, floor + 0.050, 0.022),
        ),
        130,
        BLUE,
        |p| {
            let q = p - v(mouth.x, floor - 0.002, 0.0);
            low.at(v(q.x - sway(q.y, 4.0), q.y, q.z - sway(q.y, 14.0)))
        },
    )?);
    for (at, speed) in falling {
        // A falling drop drags its flame behind it.
        let tail = Tongue {
            r: 1.55 * r,
            tall: 5.0 * r + 0.010 * speed.min(2.0),
            ppm: 0.7 * ppm,
            hot: 1700.0,
        };
        volumes.extend(lit(
            cx,
            (
                at - v(2.0 * r, 2.0 * r, 2.0 * r),
                at + v(2.0 * r, tail.tall, 2.0 * r),
            ),
            90,
            2.0 * BLUE,
            |p| tail.at(p - at + v(0.0, 1.5 * r, 0.0)),
        )?);
    }
    let fume = Wisp {
        speed: 0.75,
        rolls: 0.030,
        calm: 0.035,
        rate: 0.0011,
        since: (30.0, 0.0),
        time: cx.time,
        seed,
    };
    volumes.push(fume.drift(
        Smoke::Black,
        (v(-0.07, high + 0.028, -0.06), v(0.07, high + 0.16, 0.06)),
        130,
        240_000,
        |u, w| {
            let a = 2.0 * PI * u;
            root + v(0.004 * w * a.cos(), 0.050, 0.004 * w * a.sin())
        },
    )?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const BURNING_DRIP: Phenomenon = Phenomenon {
    id: "burning_drip",
    label: "燃えながら溶けて垂れる樹脂",
    group: Group::Fire,
    terms: &["PH-12-036", "PH-12-004"],
    about: "滴の重さはテイトの式（重さ＝首の周りの表面張力）で、滴の間隔は溶ける速さで決まる。落ちる滴は炎を引きながら落ち、下で燃え続ける。樹脂の物性は代表値（unverified）。炎の外形は写真に合わせた形、ゆらぎは乱数",
    inputs: &[
        input("neck", "滴の首の太さ", "mm", 4.6, 1.0, 10.0),
        input("melt", "溶ける速さ", "mg/s", 260.0, 5.0, 2000.0),
        input("soot", "すすの量", "ppm", 2.6, 0.0, 10.0),
        input("lamp", "明かりの輝度", "cd/m²", 40000.0, 0.0, 100000.0),
        SEED,
    ],
    duration: Some(1.5),
    view: View::new([0.03, 0.135, 0.42], [-0.018, 0.100, 0.0], 32.0, Light::Void),
    build: burning_drip,
};

// ---------------------------------------------------------------- singing flame

/// Growth (1/s) of the lowest note of a tube open at both ends with a flame at the height `at`, whose heat
/// follows the gas after `lag` s; `most` is the growth for the best place and lag.
///
/// Terms: PH-12-027
pub(super) fn swell(long: f64, sound: f64, at: f64, lag: f64, most: f64) -> Result<f64, String> {
    let density = 1.2;
    let rate = rayleigh_growth_rate(
        1,
        Velocity::new(sound),
        Length::new(long),
        Length::new(at),
        Time::new(lag),
        2.0 * density * sound * most,
        density,
    )
    .map_err(text)?;
    // The crate has a tube closed at both ends. Open ends swap the places of pressure and speed, which
    // turns the sign of `sin 2kx`.
    Ok(-rate)
}

fn singing_flame(cx: &Cx) -> Result<Parts, String> {
    let (long, bore) = (cx.get("tube"), 0.0165);
    let foot = 0.10;
    // The flame stands at a quarter of the tube, where sound at the lowest note both moves the gas and
    // squeezes it.
    let at = 0.25 * long;
    let sound = 343.0 * (1.0 + cx.get("warm") / 293.0).sqrt();
    let note = sound / (2.0 * long);
    let growth = swell(long, sound, at, cx.get("lag") * 1e-3, cx.get("coupling"))?;
    // The tone swells from a breath and stops growing when the flame is nearly pinched off.
    let swing = if growth > 0.0 {
        let s = 0.02 * (growth * cx.time).min(30.0).exp();
        0.8 * s / (0.8 + s)
    } else {
        0.0
    };
    let wave = (2.0 * PI * note * cx.time).sin();
    let mouth = foot + at;
    let mut primitives = Vec::new();
    let tube = |r: f64, y0: f64, y1: f64, flip: bool| {
        let mut p = vec![(r, y0), (r, y1)];
        if flip {
            p.reverse();
        }
        Surf::lathe(&p, 128)
    };
    primitives.push(tube(bore, foot, foot + long, false).round(wall(0.0016)?)?);
    // Fire-polished rims catch the light.
    for y in [foot, foot + long] {
        let ring: Vec<V> = (0..=96)
            .map(|i| {
                let (s, co) = (2.0 * PI * f64::from(i) / 96.0).sin_cos();
                v(bore * co, y, bore * s)
            })
            .collect();
        primitives.push(
            Surf::tube(&ring, 10, |_| 0.0011).round(crate::surfaces::matte([0.62, 0.70, 0.68]))?,
        );
    }
    // Brass jet from below.
    let jet = [
        (0.0045, 0.012),
        (0.0045, foot + 0.02),
        (0.0030, foot + 0.03),
        (0.0030, mouth - 0.012),
        (0.0012, mouth),
        (0.0006, mouth),
        (0.0006, mouth - 0.01),
    ];
    primitives.push(Surf::lathe(&jet, 48).round(metal("Cu", 0.16)?)?);
    let mut stand = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.045, 0.0),
            (0.0455, 0.0012),
            (0.044, 0.011),
            (0.008, 0.016),
            (0.0, 0.016),
        ],
        96,
    );
    stand.add(Surf::tube(
        &[v(-0.075, 0.008, 0.0), v(-0.075, foot + long * 0.92, 0.0)],
        24,
        |_| 0.005,
    ));
    stand.add(Surf::block(
        v(-0.115, 0.0, -0.05),
        v(-0.030, 0.010, 0.05),
        0.002,
    ));
    primitives.push(stand.round(metal("Fe", 0.30)?)?);
    let mut clamps = Surf::default();
    for y in [foot + 0.07, foot + 0.72 * long] {
        let ring: Vec<V> = (0..=72)
            .map(|i| {
                let a = 2.0 * PI * f64::from(i) / 72.0;
                v((bore + 0.0018) * a.cos(), y, (bore + 0.0018) * a.sin())
            })
            .collect();
        clamps.add(Surf::tube(&ring, 10, |_| 0.0018));
        clamps.add(Surf::tube(
            &[v(-0.075, y, 0.0), v(-bore - 0.002, y, 0.0)],
            14,
            |_| 0.0032,
        ));
        clamps.add(Surf::block(
            v(-0.084, y - 0.009, -0.009),
            v(-0.066, y + 0.009, 0.009),
            0.0015,
        ));
    }
    primitives.push(clamps.with(metal("Fe", 0.35)?)?);
    primitives.extend(desk(cx, cx.get("lamp"), 0.42, [0.10, 0.11, 0.13])?);
    // Every squeeze pinches the flame and the bulge travels up it.
    let flame = Tongue {
        r: 0.0056 * (1.0 + 0.18 * swing * wave),
        tall: 0.052 * (1.0 + 0.55 * swing * wave),
        ppm: cx.get("soot"),
        hot: 1850.0,
    };
    let volumes = lit(
        cx,
        (
            v(-0.0125, mouth - 0.002, -0.0125),
            v(0.0125, mouth + 0.092, 0.0125),
        ),
        230,
        2.0 * BLUE,
        |p| {
            let q = p - v(0.0, mouth - 0.001, 0.0);
            // Bulges ride up with the gas at 2.5 m/s.
            let ride = 1.0
                + 0.50
                    * swing
                    * smooth(0.0, 0.03, q.y)
                    * (2.0 * PI * note * (cx.time - q.y / 2.5) + 0.6).sin();
            flame.at(v(q.x / ride, q.y, q.z / ride))
        },
    )?;
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const SINGING_FLAME: Phenomenon = Phenomenon {
    id: "singing_flame",
    label: "管の中で歌う炎",
    group: Group::Fire,
    terms: &["PH-12-027"],
    about: "両端の開いたガラス管の中の炎は、管の長さで決まる音と結びついて鳴る。音の高さは音速÷（管の長さの 2 倍）。レイリーの条件で音が育つかを求め、育てば炎は 1 秒に数百回伸び縮みして、くびれが上へ流れる。時間を数千倍に引き延ばして見る。伸び縮みの上限と炎の外形は決まった形",
    inputs: &[
        input("tube", "管の長さ", "m", 0.42, 0.2, 1.2),
        input("warm", "管の空気の暖まり", "K", 60.0, 0.0, 400.0),
        input("lag", "熱の出方の遅れ", "ms", 0.6, 0.01, 20.0),
        input("coupling", "音の育つ速さの上限", "1/s", 80.0, 0.0, 500.0),
        input("soot", "すすの量", "ppm", 1.1, 0.0, 10.0),
        input("lamp", "明かりの輝度", "cd/m²", 4000.0, 0.0, 100000.0),
    ],
    duration: Some(0.08),
    view: View::new([0.14, 0.36, 0.95], [-0.012, 0.275, 0.0], 35.0, Light::Void),
    build: singing_flame,
};

// ---------------------------------------------------------------- stove

/// Soot of a flame whose gas was mixed with the share `air` of the air that it needs, over that of a flame
/// without: none above about 45 % (the yellow tips of a burner vanish there; unverified).
///
/// Terms: PH-12-028, PH-12-008
pub(super) fn yellow(air: f64) -> f64 {
    smooth(0.48, 0.10, air)
}

fn gas_stove_yellow(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (c, o) = (chaos(), shift(seed));
    let rng = Rng::new(seed, 0x57);
    const PORTS: u32 = 30;
    let ring = 0.044;
    let y0 = 0.036;
    let supply = cx.get("air");
    // Dirt sits in some ports: every port draws its own share of air.
    let share = |i: u32| {
        let a = 2.0 * PI * f64::from(i) / f64::from(PORTS);
        (supply
            + 0.22 * c.at(v(1.5 * a.cos(), 1.5 * a.sin(), 0.3) + o)
            + 0.05 * (rng.uniform_f64(i, 0, 0) - 0.5))
            .clamp(0.0, 0.95)
    };
    let shares: Vec<f64> = (0..PORTS).map(share).collect();
    let mut primitives = Vec::new();
    // Burner head and its cap.
    let mut head = Surf::grid(720, 4, true, |u, w| {
        let a = 2.0 * PI * u;
        let port = (a * f64::from(PORTS) / (2.0 * PI)).rem_euclid(1.0);
        let slot = f64::from(u8::from((port - 0.5).abs() > 0.33));
        let r = ring - 0.0028 * slot;
        v(r * a.cos(), y0 - 0.007 + 0.010 * w, -r * a.sin())
    });
    head.add(Surf::lathe(
        &[
            (0.052, 0.012),
            (0.052, 0.022),
            (0.0445, y0 - 0.007),
            (0.0, y0 - 0.007),
        ],
        144,
    ));
    primitives.push(head.round(metal("Al", 0.35)?)?);
    let cap = [
        (0.0, y0 + 0.003),
        (0.0455, y0 + 0.003),
        (0.0468, y0 + 0.0045),
        (0.0455, y0 + 0.0075),
        (0.036, y0 + 0.0105),
        (0.0, y0 + 0.0115),
    ];
    primitives.push(Surf::lathe(&cap, 144).round(stuff::glaze(
        [0.020, 0.020, 0.022],
        0.20,
        911,
    )?)?);
    // Enamelled hob with a shallow well.
    let hob = Surf::heights((0.40, 0.34), (500, 420), |x, z| {
        let r = x.hypot(z);
        0.012 - 0.008 * smooth(0.105, 0.085, r)
            + 0.0025 * smooth(0.118, 0.112, r) * smooth(0.100, 0.106, r)
    });
    primitives.push(hob.round(stuff::glaze([0.56, 0.56, 0.54], 0.07, 912)?)?);
    // Cast-iron grate.
    let bars = 0.062;
    let mut grate = Surf::default();
    for k in 0..4 {
        let a = PI * (0.25 + 0.5 * f64::from(k));
        let (s, co) = a.sin_cos();
        let at = |r: f64, y: f64| v(r * co, y, r * s);
        grate.add(Surf::tube(
            &[
                at(0.026, bars),
                at(0.060, bars),
                at(0.112, bars),
                at(0.120, bars - 0.006),
                at(0.122, 0.010),
            ],
            12,
            |_| 0.0040,
        ));
    }
    let hoop: Vec<V> = (0..=120)
        .map(|i| {
            let (s, co) = (2.0 * PI * f64::from(i) / 120.0).sin_cos();
            v(0.121 * co, 0.020, 0.121 * s)
        })
        .collect();
    grate.add(Surf::tube(&hoop, 12, |_| 0.0042));
    primitives.push(grate.round(stuff::glaze([0.028, 0.027, 0.027], 0.45, 913)?)?);
    // Steel pan; the soot of the yellow flames has settled on it.
    let deposit = shares.iter().map(|&a| yellow(a)).sum::<f64>() / f64::from(PORTS);
    let base = bars + 0.004;
    let (pr, ph) = (0.092, 0.085);
    let outline = [
        (0.0, base),
        (pr - 0.008, base),
        (pr - 0.0025, base + 0.0022),
        (pr, base + 0.008),
        (pr, base + ph),
        (pr + 0.003, base + ph + 0.001),
        (pr + 0.003, base + ph + 0.0025),
        (pr - 0.001, base + ph + 0.0025),
        (pr - 0.001, base + 0.006),
        (0.0, base + 0.004),
    ];
    primitives.push(Surf::lathe(&outline, 200).round(metal("Cr", 0.13)?)?);
    let film = {
        let mut s = Surf::lathe(
            &(0..=180)
                .map(|i| {
                    let q = f64::from(i) / 180.0;
                    if q < 0.5 {
                        (2.0 * q * (pr - 0.006) + 0.004, base - 0.0002)
                    } else {
                        (pr + 0.0002, base + 0.008 + (q - 0.5) * 2.0 * 0.045)
                    }
                })
                .collect::<Vec<_>>(),
            900,
        );
        let t = std::mem::take(&mut s.t);
        s.t = t
            .into_iter()
            .filter(|t| {
                let p = s.v[t[0] as usize];
                let h = (p.y - base) / 0.050;
                let n = c.sum(v(p.x * 60.0, p.y * 45.0, p.z * 60.0) + o, 4, 1.0)
                    + 0.35 * c.sum(p * 900.0, 2, 1.0);
                deposit * 1.5 - h * 1.1 + 0.55 * n > 0.12
            })
            .collect();
        s
    };
    if !film.t.is_empty() {
        primitives.push(film.round(matte([0.022, 0.021, 0.020]))?);
    }
    // Two handles.
    let mut ears = Surf::default();
    for k in [-1.0, 1.0] {
        ears.add(Surf::tube(
            &(0..=24)
                .map(|i| {
                    let a = PI * (f64::from(i) / 24.0 - 0.5);
                    v(k * (pr + 0.026 * a.cos()), base + 0.068, 0.030 * a.sin())
                })
                .collect::<Vec<_>>(),
            14,
            |_| 0.0034,
        ));
    }
    primitives.push(ears.round(metal("Cr", 0.16)?)?);
    // Tiled wall and a window at the left.
    let mut tiles = Surf::default();
    for i in -6i32..6 {
        for j in 0..6 {
            let u = |k| rng.uniform_f64((i + 50) as u32, 40 + j as u32, k);
            let (a, b) = (0.008 * (u(0) - 0.5), 0.008 * (u(1) - 0.5));
            let mut t = Surf::block(v(0.0010, 0.0010, -0.008), v(0.099, 0.099, 0.0), 0.0014);
            t.map(|p| {
                v(
                    p.x + 0.1 * f64::from(i),
                    p.y + 0.1 * f64::from(j),
                    p.z + a * p.x + b * p.y - 0.30,
                )
            });
            tiles.add(t);
        }
    }
    primitives.push(tiles.with(stuff::glaze([0.60, 0.61, 0.58], 0.09, 914)?)?);
    primitives.push(
        Surf::cuboid(v(-1.0, -0.1, -0.34), v(1.0, 0.9, -0.304))
            .with(stuff::plaster([0.36, 0.35, 0.33], 915)?)?,
    );
    let day = |k: f64| daylight(k * cx.get("lamp"), [0.92, 0.97, 1.0]);
    primitives.push(panel(
        v(-0.95, 0.70, 0.45),
        v(0.0, 0.05, 0.0),
        0.36,
        day(1.0),
    )?);
    primitives.push(panel(v(0.6, 1.3, 1.2), v(0.0, 0.0, 0.0), 0.5, day(0.25))?);
    // Flames.
    let ppm = cx.get("soot");
    let co = shares
        .iter()
        .map(|&a| co_equilibrium_mole_fraction(1.0 / a.max(0.05)).unwrap_or(1.0))
        .sum::<f64>()
        / f64::from(PORTS);
    let reach = 0.080;
    let volumes = lit(
        cx,
        (
            v(-reach, y0 - 0.004, -reach),
            v(reach, base - 0.0003, reach),
        ),
        330,
        // Air in the gas makes the blue cones; CO burns in the mantle around them.
        260.0,
        |p| {
            let a = p.z.atan2(p.x).rem_euclid(2.0 * PI) * f64::from(PORTS) / (2.0 * PI);
            let mut out = (0.0f64, 300.0f64, 0.0f64);
            for d in [0, 1] {
                let i = (a.floor() as u32 + d) % PORTS;
                let (s, cos) = (2.0 * PI * f64::from(i) / f64::from(PORTS)).sin_cos();
                let air = shares[i as usize];
                let lazy = yellow(air);
                // Along the port and across it.
                let q = v(
                    p.x * cos + p.z * s - ring,
                    p.y - y0 + 0.0015,
                    p.z * cos - p.x * s,
                );
                let flick = c.at(v(f64::from(i) * 5.0, 9.0 * cx.time - 40.0 * q.y, 2.0) + o);
                // The gas leaves outwards and turns up; starved flames are long, soft and unsteady.
                let along = q.y.max(0.0);
                let path = 0.0065 * (1.0 - (-along / 0.006).exp())
                    + 0.20 * along
                    + 0.004 * lazy * flick * (along / 0.02);
                let w = v(q.x - path, q.y, q.z - 0.003 * lazy * flick * along / 0.02);
                let tall = 0.017 + (0.012 + 0.007 * flick) * lazy;
                let t = Tongue {
                    r: 0.0034 + 0.0012 * lazy,
                    tall,
                    ppm: ppm * lazy,
                    hot: 1800.0,
                }
                .at(w);
                // Inner cone of a premixed flame: a bright thin shell.
                let h = q.y / (0.0085 * (1.0 - 0.5 * lazy));
                let edge = 1.0 - w.x.hypot(w.z) / (0.0021 * (1.0 - h).max(1e-3));
                let cone = if (0.0..1.0).contains(&h) {
                    (-(edge / 0.30).powi(2)).exp() * (1.0 - 0.85 * lazy)
                } else {
                    0.0
                };
                let mantle = 0.05
                    * (0.4 + co)
                    * smooth(-0.3, 0.6, 1.0 - w.x.hypot(w.z) / 0.0038)
                    * smooth(1.0, 0.5, q.y / tall)
                    * f64::from(u8::from(q.y > 0.0));
                if t.0 > out.0 {
                    (out.0, out.1) = (t.0, t.1);
                }
                out.2 = out.2.max(cone + mantle + 0.10 * t.2);
            }
            out
        },
    )?;
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const GAS_STOVE_YELLOW: Phenomenon = Phenomenon {
    id: "gas_stove_yellow",
    label: "空気の足りないコンロの黄色い炎",
    group: Group::Fire,
    terms: &["PH-12-028", "PH-12-008", "PH-12-003"],
    about: "ガスに前もって混ぜる空気が足りないと、青い円錐が崩れて黄色い炎になり、鍋にすすがつき、一酸化炭素が出る。一酸化炭素の割合は濃い炎の酸素の収支から求め、まわりの青白い炎の明るさに使う。黄色くなる境目は代表値（unverified）。穴ごとの空気のむら、ゆらぎ、すすの付き方は乱数、炎の外形は写真に合わせた形",
    inputs: &[
        input(
            "air",
            "先に混ぜる空気（必要な量に対する割合）",
            "1",
            0.30,
            0.0,
            0.9,
        ),
        input("soot", "すすの量", "ppm", 2.2, 0.0, 10.0),
        input("lamp", "窓の輝度", "cd/m²", 3500.0, 0.0, 20000.0),
        SEED,
    ],
    duration: Some(2.0),
    view: View::new([0.05, 0.135, 0.40], [0.0, 0.066, 0.0], 32.0, Light::Void),
    build: gas_stove_yellow,
};
