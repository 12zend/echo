//! Solids that fall out, take up water or lose it, sink or float, and are eaten away.

use std::f64::consts::PI;

use echo_chem::separations::{etch_flux, etch_velocity};
use echo_chem::solutions::{deliquescence_fraction, efflorescence_analytic, salting_out_state};
use echo_core::rng::Rng;
use echo_core::units::{Length, Quantity, Time};
use echo_everyday::ageing::oxide::log_law_thickness;
use echo_light::geometry::{ConvexSolid, HalfSpace, irregular_cube};
use echo_light::integrator::extended::grain::{Grain, Pattern};
use echo_light::integrator::extended::surface::{Backing, Extended, Film, FilmLayer};
use echo_light::integrator::extended::{ScalarField, ToLocal};

use super::kit::{
    BACKDROP, Bench, CLOUDY, Fill, SEED, Sheet, TOP, Vessel, ball, bands, bench, bottles, bubbles,
    dyed, face, halves, image, index, join, many, medium, moved, put, smooth, text, water,
};
use crate::gallery::View;
use crate::places::upright;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, Kit, fractal, grain, term};
use crate::surfaces::{metal, special};
use crate::{Cx, Group, Parts, Phenomenon, input, library, rgb};

type Copy = (V, f64, V, f64);

/// Lump with an uneven face, about the unit size.
fn lump(seed: u64, rough: f64, n: usize) -> Surf {
    let mut s = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), n);
    s.map(|p| p * (1.0 + rough * noise(seed, p * 1.7, 4)));
    s
}

/// White powder or wet curd.
fn chalky(
    colour: [f64; 3],
    alpha: f64,
    size: f64,
    high: f64,
    seed: u32,
) -> Result<echo_light::integrator::Material, String> {
    Kit {
        tones: vec![
            rgb::reflectance(colour.map(|c| 0.9 * c)),
            rgb::reflectance(colour),
        ],
        tone: grain(0.6, (0.0, 1.0), vec![fractal([0.004; 3], 4, 0.4, seed)]),
        index: 1.33,
        alpha: Grain::even(alpha),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![
                term(Pattern::Grains, size, high, seed + 1),
                fractal([5.0 * size; 3], 3, 2.0 * high, seed + 2),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

// ---------------------------------------------------------------- salting out

/// Soap (mol/m³) that stays dissolved and that falls out when `salt` mol/m³ is added. Solubility in warm water
/// and the constant for a soap of 18 carbons are representative values (unverified).
///
/// Terms: PH-11-042
pub(super) fn soap(total: f64, salt: f64) -> Result<(f64, f64), String> {
    let s = salting_out_state(
        Quantity::new(total),
        Quantity::new(400.0),
        1.0e-3,
        Quantity::new(salt),
    )
    .map_err(text)?;
    Ok((s.dissolved.value(), s.precipitated.value()))
}

fn soap_salting(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0x50A);
    let total = cx.get("soap");
    let mut out = Parts::default();
    let volume = 110e-6;
    for (i, salt) in [0.0, cx.get("salt") * 1e3].into_iter().enumerate() {
        let beaker = Vessel::beaker(0.034, 0.090);
        let level = beaker.level(volume);
        let (dissolved, fallen) = soap(total, salt)?;
        // Dissolved soap lies in small balls of molecules and fibres that scatter a little; lye is yellowish.
        let haze = 0.16 * dissolved;
        let lye = medium(
            move |l| 9.0 * (-(l - 400.0) / 60.0).exp(),
            move |l| haze * (550.0 / l).powi(2),
            0.0,
        )?;
        let mut one = Parts::from(beaker.filled(&[Fill {
            medium: Some(lye),
            ..water(level)
        }])?);
        one.primitives.push(beaker.scale(0.022, 0.066, 11, 0.3)?);
        // Curd: 306 g/mol, 60 % soap, packed to 70 %.
        let curd = fallen * volume * 0.306 / 0.60 / 1000.0;
        if curd > 1e-7 {
            let r = beaker.radius(level);
            let deep = curd / 0.70 / (PI * r * r);
            let mean = 0.0029;
            let count = (curd / (4.0 / 3.0 * PI * mean * mean * mean * 1.25)) as u32;
            let mut lists: Vec<Vec<Copy>> = vec![Vec::new(); 4];
            for k in 0..count {
                let u = |q| rng.uniform_f64(k, 1, q);
                let size = mean * (0.55 + 0.9 * u(0));
                let q = (r - 0.9 * size) * u(1).sqrt();
                let a = 2.0 * PI * u(2);
                // Afloat: a tenth above the water.
                let y = level + 0.0012 - (deep - 0.0012) * u(3)
                    + 0.0012 * noise(9, v(q * a.cos() * 80.0, 0.0, q * a.sin() * 80.0), 2);
                lists[(k % 4) as usize].push((
                    v(q * a.cos(), y, q * a.sin()),
                    size,
                    v(u(4) - 0.5, u(5) - 0.5, u(6) - 0.5),
                    6.0 * u(7),
                ));
            }
            // A closed skin of small crumbs between the lumps.
            for k in 0..900u32 {
                let u = |q| rng.uniform_f64(k, 2, q);
                let q = (r - 0.0016) * u(1).sqrt();
                let a = 2.0 * PI * u(2);
                lists[(k % 4) as usize].push((
                    v(q * a.cos(), level - 0.0004 - 0.002 * u(3), q * a.sin()),
                    0.0011 + 0.0010 * u(0),
                    v(u(4) - 0.5, u(5) - 0.5, u(6) - 0.5),
                    6.0 * u(7),
                ));
            }
            for (k, l) in lists.into_iter().enumerate() {
                one.primitives.push(many(
                    lump(30 + k as u64, 0.42, 18),
                    true,
                    l,
                    chalky([0.84, 0.81, 0.70], 0.32, 0.0005, 6e-5, 921)?,
                )?);
            }
        }
        join(
            &mut out,
            moved(one, v(-0.045 + 0.090 * i as f64, 0.0, -0.01), 0.0)?,
        );
    }
    // Dish of salt with a spatula.
    let dish = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.012, 0.0),
            (0.026, 0.009),
            (0.0268, 0.0098),
            (0.0255, 0.0100),
            (0.012, 0.0018),
            (0.0, 0.0018),
        ],
        90,
    );
    out.primitives.push(
        put(dish, 0.0, 0.0, v(0.005, 0.0, 0.062)).round(stuff::glaze(
            [0.75, 0.74, 0.72],
            0.06,
            922,
        )?)?,
    );
    let mut grains = Vec::new();
    for k in 0..6000u32 {
        let u = |q| rng.uniform_f64(k, 3, q);
        let (q, a) = (0.019 * u(0).sqrt(), 2.0 * PI * u(1));
        let bed = 0.0018 + 0.0072 * (q / 0.026).powi(2);
        let heap = (0.0115 - 0.55 * q).max(bed);
        grains.push((
            v(
                0.005 + q * a.cos(),
                heap - 0.0004 * u(2),
                0.062 + q * a.sin(),
            ),
            0.00034,
            v(u(3) - 0.5, u(4) - 0.3, u(5) - 0.5),
            6.0 * u(6),
        ));
    }
    let cube = Surf::block(v(-1.0, -1.0, -1.0) * 0.5, v(1.0, 1.0, 1.0) * 0.5, 0.05);
    out.primitives.push(many(
        cube,
        false,
        grains,
        stuff::glaze([0.86, 0.86, 0.86], 0.15, 923)?,
    )?);
    join(
        &mut out,
        bottles(&[(-0.16, 0.16, true), (0.15, 0.15, true)])?,
    );
    bench(cx, out, Bench::Black)
}

pub(super) const SOAP_SALTING: Phenomenon = Phenomenon {
    id: "soap_salting",
    label: "せっけんの塩析",
    group: Group::Matter,
    terms: &["PH-11-042"],
    about: "左は温かいせっけんの液、右は同じ液に食塩を加えたもの。塩が多いと、せっけんは水に溶けていられなくなり、白いかたまりになって浮く。溶け残る量はセチェノフの式から求め、かたまりの体積をそれに合わせる。溶けやすさと塩析の定数は代表値（未照合）。かたまりの形と並びは乱数",
    inputs: &[
        input("soap", "せっけん", "mol/m³", 260.0, 0.0, 400.0),
        input("salt", "右に加えた食塩", "mol/L", 3.0, 0.0, 5.0),
        SEED,
        BACKDROP,
    ],
    duration: None,
    view: View::new(
        [0.02, 0.17 + TOP, 0.32],
        [0.0, 0.034 + TOP, 0.008],
        33.0,
        CLOUDY,
    ),
    build: soap_salting,
};

// ---------------------------------------------------------------- water from the air

/// Density of water vapour at saturation at 20 °C, kg/m³.
const VAPOUR: f64 = 0.0173;

/// Water (kg) that a patch of salt with the radius `r` takes from still air: diffusion to a disc, `4 D r Δc`.
///
/// Terms: PH-11-043
pub(super) fn taken(humid: f64, dry: f64, r: f64, seconds: f64) -> Result<f64, String> {
    let wet = deliquescence_fraction(humid, dry).map_err(text)?;
    Ok(wet * 4.0 * 2.5e-5 * r * VAPOUR * (humid - dry) / 100.0 * seconds)
}

/// Humidity over a saturated solution of calcium chloride, % (unverified), and salt per water in it at 20 °C.
const DRY: f64 = 32.0;
const SATURATED: f64 = 0.745;

fn watch_glass(at: V) -> Result<Vec<echo_light::integrator::Primitive>, String> {
    let bow = |r: f64| 0.0070 * (r / 0.035).powi(2);
    let mut p: Vec<(f64, f64)> = (0..=20)
        .map(|i| 0.035 * f64::from(i) / 20.0)
        .map(|r| (r, bow(r)))
        .collect();
    p.extend(
        (0..=20)
            .rev()
            .map(|i| 0.035 * f64::from(i) / 20.0)
            .map(|r| (r, bow(r) + 0.0016)),
    );
    Ok(vec![
        put(Surf::lathe(&p, 120), 0.0, 0.0, at).round(face(index("N-BK7")?, 1.0))?,
    ])
}

/// Long crystal of washing soda with sloping ends.
fn soda(seed: u64) -> Result<ConvexSolid, String> {
    let rng = Rng::new(seed, 0x50D);
    let u = |k| 0.85 + 0.3 * rng.uniform_f64(0, 0, k);
    let h = |x: f64, y: f64, z: f64, d: f64| HalfSpace::new(v(x, y, z), d);
    ConvexSolid::from_half_spaces(&[
        h(1.0, 0.0, 0.0, 0.42 * u(0)),
        h(-1.0, 0.0, 0.0, 0.42 * u(1)),
        h(0.0, 1.0, 0.0, 0.34 * u(2)),
        h(0.0, -1.0, 0.0, 0.34 * u(3)),
        h(1.0, 1.0, 0.0, 0.50 * u(4)),
        h(-1.0, 1.0, 0.0, 0.50 * u(5)),
        h(1.0, -1.0, 0.0, 0.50 * u(6)),
        h(-1.0, -1.0, 0.0, 0.50 * u(7)),
        h(0.0, 0.75, 0.66, 0.80 * u(8)),
        h(0.0, -0.75, 0.66, 0.80 * u(9)),
        h(0.0, 0.75, -0.66, 0.80 * u(10)),
        h(0.0, -0.75, -0.66, 0.80 * u(11)),
        h(0.0, 0.0, 1.0, 1.05),
        h(0.0, 0.0, -1.0, 1.05),
    ])
    .map_err(text)
}

fn deliquescence(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0xDE1);
    let mut out = Parts::default();
    let bow = |x: f64, z: f64| 0.0070 * (x * x + z * z) / (0.035 * 0.035) + 0.0016;
    for (row, seconds) in [(0u32, cx.time), (1, 0.0)] {
        let z = if row == 0 { 0.030 } else { -0.050 };
        // Drops of calcium chloride.
        let at = v(-0.042, 0.0, z);
        join(&mut out, watch_glass(at)?);
        let (count, r0) = (26, 0.0017);
        let salt = f64::from(count) * 4.0 / 3.0 * PI * r0 * r0 * r0 * 2150.0;
        let moist = taken(cx.get("humid"), DRY, 0.016, seconds)?;
        let gone = (SATURATED * moist).min(salt);
        let left = (1.0 - gone / salt).cbrt();
        let pool = (moist + gone) / 1400.0;
        let mut list: Vec<Copy> = Vec::new();
        let mut spots: Vec<(f64, f64)> = Vec::new();
        for i in 0..count {
            for t in 0..60u32 {
                let u = |k| rng.uniform_f64(i, t, k);
                let (q, a) = (0.0105 * u(0).sqrt(), 2.0 * PI * u(1));
                let c = (q * a.cos(), q * a.sin());
                if spots
                    .iter()
                    .all(|s| (s.0 - c.0).hypot(s.1 - c.1) > 1.9 * r0)
                {
                    spots.push(c);
                    if left > 0.02 {
                        list.push((
                            at + v(c.0, bow(c.0, c.1) + 0.93 * r0 * left, c.1),
                            r0 * left,
                            v(u(2) - 0.5, 1.0, u(3) - 0.5),
                            6.0 * u(4),
                        ));
                    }
                    break;
                }
            }
        }
        if !list.is_empty() {
            out.primitives.push(many(
                lump(5, 0.10, 16),
                true,
                list,
                chalky(
                    [0.86, 0.86, 0.85],
                    if moist > 0.0 { 0.12 } else { 0.5 },
                    0.0004,
                    3e-5,
                    931,
                )?,
            )?);
        }
        if pool > 1e-9 {
            // The hollow of the glass takes the first of it; the rim meets the glass at 20°.
            let k = 0.0070 / (0.035 * 0.035);
            let edge = 20f64.to_radians().tan();
            // Volume between the glass and a parabola that ends at `a` with that slope: π a³ tan θ / 4.
            let a = (4.0 * pool / (PI * edge)).cbrt();
            let wave = |x: f64, z: f64| {
                1.0 + 0.07
                    * noise(
                        41,
                        v(x.atan2(z).sin() * 2.0, x.atan2(z).cos() * 2.0, 0.0),
                        2,
                    )
            };
            let lid = Surf::grid(120, 40, true, |p, q| {
                let (s, c) = (2.0 * PI * p).sin_cos();
                let b = a * wave(c, -s);
                let r = b * (1.0 - q * q);
                let y = k * r * r + 0.0016 + 0.5 * edge * b * (1.0 - (r / b).powi(2)) + 1e-6;
                at + v(r * c, y, -r * s)
            });
            let mut floor = lid.clone();
            floor.map(|p| at + v(p.x - at.x, bow(p.x - at.x, p.z - at.z) + 1e-6, p.z - at.z));
            floor.t.iter_mut().for_each(|t| t.swap(1, 2));
            out.primitives.push(lid.round(face(1.44, 1.0))?);
            out.primitives
                .push(floor.round(face(1.44, index("N-BK7")?))?);
        }
        // Crystals of washing soda.
        let at = v(0.042, 0.0, z);
        join(&mut out, watch_glass(at)?);
        let water = efflorescence_analytic(
            1.0,
            cx.get("speed") / 86_400.0,
            cx.get("humid"),
            87.0,
            Time::new(seconds),
        )
        .map_err(text)?;
        let mut heap = [Vec::new(), Vec::new(), Vec::new()];
        for i in 0..11u32 {
            let u = |k| rng.uniform_f64(i, 200, k);
            // Each crystal turns to powder from its flaws: some early, some late.
            let own = (1.0 - water) * (0.6 + 0.8 * u(5));
            let kind = if own < 0.03 {
                0
            } else if own < 0.30 {
                1
            } else {
                2
            };
            let (q, a) = (0.0190 * (f64::from(i) / 11.0).sqrt(), 2.4 * f64::from(i));
            let size = 0.0062 + 0.0030 * u(0);
            let c = v(q * a.cos(), 0.0, q * a.sin());
            let top = if i < 3 { 0.004 } else { 0.0 };
            heap[kind].push((
                i,
                at + c + v(0.0, bow(c.x, c.z) + 0.38 * size + top, 0.0),
                size,
                6.3 * u(1),
            ));
        }
        for (kind, list) in heap.into_iter().enumerate() {
            for (i, p, size, spin) in list {
                let m = soda(60 + u64::from(i))?.mesh();
                let mut s = Surf {
                    v: m.vertices,
                    t: m.triangles,
                };
                let turn = upright(v(0.12 * (f64::from(i % 3) - 1.0), 1.0, 0.10), spin);
                s.map(|x| turn.mul_vec(x * size) + p);
                out.primitives.push(if kind == 2 {
                    s.with(chalky([0.90, 0.90, 0.89], 0.7, 0.0005, 1.1e-4, 933)?)?
                } else {
                    let mist = [8.0, 420.0][kind];
                    s.with(face(1.42, 1.0).with_interior(medium(|_| 0.0, move |_| mist, 0.0)?))?
                });
            }
        }
        // Powder that has fallen off.
        let dust = ((1.0 - water) * 2600.0) as u32;
        if dust > 0 {
            let list = (0..dust).map(|i| {
                let u = |k| rng.uniform_f64(i, 300, k);
                let (q, a) = (0.024 * u(0).powf(0.7), 2.0 * PI * u(1));
                let c = v(q * a.cos(), 0.0, q * a.sin());
                (
                    at + c + v(0.0, bow(c.x, c.z) + 0.0001, 0.0),
                    0.00012 + 0.0003 * u(2) * u(2),
                    v(u(3) - 0.5, 1.0, u(4) - 0.5),
                    0.0,
                )
            });
            out.primitives.push(many(
                lump(7, 0.5, 6),
                false,
                list,
                chalky([0.90, 0.90, 0.89], 0.7, 0.0003, 3e-5, 934)?,
            )?);
        }
    }
    bench(cx, out, Bench::Black)
}

pub(super) const DELIQUESCENCE: Phenomenon = Phenomenon {
    id: "deliquescence",
    label: "潮解と風解",
    group: Group::Matter,
    terms: &["PH-11-043", "PH-11-044"],
    about: "奥の二皿は置いたばかり、手前は時間がたったもの。塩化カルシウムの粒（左）は空気の水を吸って自分の溶けた液になる。吸う量は、静かな空気の中を水蒸気が拡散する速さから求める。炭酸ナトリウムの透明な結晶（右）は逆に水を失い、白い粉になる。粉になる速さは代表値で、結晶の並びと形は乱数。二つの塩の境の湿度は未照合",
    inputs: &[
        input("humid", "湿度", "%", 65.0, 5.0, 95.0),
        input(
            "speed",
            "乾いた空気で水が抜ける速さ",
            "1/日",
            2.0,
            0.0,
            20.0,
        ),
        SEED,
        BACKDROP,
    ],
    duration: Some(172_800.0),
    view: View::new(
        [0.0, 0.185 + TOP, 0.205],
        [0.0, 0.002 + TOP, -0.006],
        37.0,
        CLOUDY,
    ),
    build: deliquescence,
};

// ---------------------------------------------------------------- heavy ice

/// Density (kg/m³) of ice whose hydrogen is deuterium: the crystal keeps its volume to a part in a thousand and
/// the molecule weighs 20.028 instead of 18.015.
///
/// Terms: PH-11-058
pub(super) fn heavy(share: f64) -> f64 {
    916.7 * (1.0 + share * (20.028 / 18.015 - 1.0))
}

fn heavy_ice(cx: &Cx) -> Result<Parts, String> {
    let mut out = Parts::default();
    for (i, share) in [0.0, cx.get("deuterium") / 100.0].into_iter().enumerate() {
        let level = 0.078;
        let mut glass = Vessel::new(
            &[
                (0.0, 0.007, 0.0),
                (0.031, 0.007, 0.005),
                (0.034, 0.107, 0.003),
                (0.0345, 0.110, 0.0),
            ],
            0.0022,
        );
        let cube = irregular_cube(0.027, 72 + i as u64, 0.05, 0.10).map_err(text)?;
        let part = heavy(share) / 998.2;
        let mut sunk = None;
        if part < 1.0 {
            let y = cube.height_for_submerged_fraction(part).map_err(text)?;
            glass.ice = vec![cube.translated(v(0.002, level - y, 0.002)).map_err(text)?];
        } else {
            let low = cube
                .vertices()
                .iter()
                .map(|p| p.y)
                .fold(f64::INFINITY, f64::min);
            sunk = Some(
                cube.translated(v(-0.002, 0.0073 - low, 0.002))
                    .map_err(text)?,
            );
        }
        let mut one = Parts::from(glass.filled(&[water(level)])?);
        if let Some(s) = sunk {
            let m = s.mesh();
            let cloudy = medium(|_| 0.0, |_| 45.0, 0.0)?;
            one.primitives.extend(halves(
                &Surf {
                    v: m.vertices,
                    t: m.triangles,
                },
                (index("ice")?, Some(&cloudy)),
                level,
                false,
            )?);
        }
        join(
            &mut out,
            moved(one, v(-0.050 + 0.100 * i as f64, 0.0, 0.0), 0.35)?,
        );
    }
    bench(cx, out, Bench::Black)
}

pub(super) const HEAVY_ICE: Phenomenon = Phenomenon {
    id: "heavy_ice",
    label: "重水の氷は沈む",
    group: Group::Water,
    terms: &["PH-11-058"],
    about: "左は普通の氷、右は重水素でできた氷を、普通の水に入れたもの。結晶の大きさはほとんど同じで分子が 11 % 重いので、重水の氷は水より重くなって沈む。左の氷が水面から出る割合も重さの釣り合いから求める。氷の白さは仮の値",
    inputs: &[
        input("deuterium", "右の氷の重水素", "%", 100.0, 0.0, 100.0),
        BACKDROP,
    ],
    duration: None,
    view: View::new(
        [0.02, 0.155 + TOP, 0.30],
        [0.0, 0.053 + TOP, 0.0],
        31.0,
        CLOUDY,
    ),
    build: heavy_ice,
};

// ---------------------------------------------------------------- left and right

/// Crystal of a tartrate: a prism with four small faces that belong to one hand only. `hand` is 1 or −1.
///
/// Terms: PH-11-060
pub(super) fn handed(hand: f64, seed: u64) -> Result<ConvexSolid, String> {
    let rng = Rng::new(seed, 0x4A2D);
    let u = |k| 1.0 + 0.10 * (rng.uniform_f64(0, 0, k) - 0.5);
    let mut list = Vec::new();
    let mut k = 0;
    let mut add = |x: f64, y: f64, z: f64, d: f64| {
        list.push(HalfSpace::new(v(hand * x, y, z), d * u(k)));
        k += 1;
    };
    for a in [-1.0, 1.0] {
        add(a, 0.0, 0.0, 0.52);
        add(0.0, a, 0.0, 0.40);
        add(0.0, 0.0, a, 0.80);
        for b in [-1.0, 1.0] {
            add(a, 1.15 * b, 0.0, 0.545);
            add(a, 0.0, 0.62 * b, 0.86);
            // One of the two tetrahedra of corner faces.
            add(a, 1.15 * b, 0.62 * a * b, 0.70);
        }
    }
    ConvexSolid::from_half_spaces(&list).map_err(text)
}

fn chiral_crystals(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0x4A2E);
    let mut out = Parts::default();
    for hand in [-1.0, 1.0] {
        let mut placed: Vec<(V, f64)> = Vec::new();
        let count = 9;
        for i in 0..count {
            // The largest pair lie as mirror images; the small ones where they fell.
            let size = if i == 0 {
                0.024
            } else {
                0.0070 + 0.0055 * rng.uniform_f64(i, 0, 0)
            };
            let mut spin = 0.45;
            let mut at = v(0.030, 0.0, 0.004);
            if i > 0 {
                for t in 0..80u32 {
                    let u = |k| rng.uniform_f64(i, 1 + t, k);
                    at = v(0.012 + 0.072 * u(0), 0.0, -0.045 + 0.095 * u(1));
                    spin = 6.3 * u(2);
                    if placed
                        .iter()
                        .all(|(p, s)| (*p - at).norm() > 0.80 * (s + size))
                    {
                        break;
                    }
                }
            }
            placed.push((at, size));
            let m = handed(hand, 90 + u64::from(i))?.mesh();
            let mut s = Surf {
                v: m.vertices,
                t: m.triangles,
            };
            let (sin, cos) = (hand * spin).sin_cos();
            s.map(|p| {
                let p = p * size;
                v(p.x * cos + p.z * sin, p.y, p.z * cos - p.x * sin)
            });
            let low = s.v.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
            s.map(|p| p + v(hand * at.x, 0.0021 - low, at.z));
            out.primitives
                .push(s.with(face(1.495, 1.0).with_interior(medium(|_| 0.0, |_| 3.0, 0.0)?))?);
        }
    }
    // Two black tiles, one for each hand.
    let mut tile = Surf::block(v(-0.094, 0.0, -0.062), v(-0.0015, 0.002, 0.062), 0.0006);
    tile.add(Surf::block(
        v(0.0015, 0.0, -0.062),
        v(0.094, 0.002, 0.062),
        0.0006,
    ));
    out.primitives
        .push(tile.with(stuff::glaze([0.018, 0.018, 0.02], 0.22, 941)?)?);
    // Tweezers of the one who sorted them.
    let mut steel = Surf::default();
    for s in [-1.0, 1.0] {
        let path: Vec<V> = (0..=24)
            .map(|i| {
                let t = f64::from(i) / 24.0;
                v(
                    -0.110 + 0.130 * t,
                    0.0036,
                    0.077 + s * (0.0060 * (PI * t.powf(0.8)).sin() + 0.0018 * t),
                )
            })
            .collect();
        steel.add(Surf::tube(&path, 12, |i| {
            0.0008 + 0.0011 * (1.0 - (f64::from(i as u32) / 24.0)).sqrt()
        }));
    }
    out.primitives.push(steel.round(metal("Cr", 0.15)?)?);
    bench(cx, out, Bench::White)
}

pub(super) const CHIRAL_CRYSTALS: Phenomenon = Phenomenon {
    id: "chiral_crystals",
    label: "左と右の結晶",
    group: Group::Matter,
    terms: &["PH-11-060"],
    about: "左右の手のように、鏡に映した形どうしで重ならない結晶。パスツールがピンセットで分けた酒石酸塩にならい、片方の手にだけある角の小さな面で見分ける。中央の大きな一組は鏡像の向きに置いた。面の並びは対称から決まり、面までの距離と小さい結晶の向きは決めた値と乱数",
    inputs: &[SEED, BACKDROP],
    duration: None,
    view: View::new(
        [0.0, 0.150 + TOP, 0.165],
        [0.0, 0.004 + TOP, 0.012],
        38.0,
        CLOUDY,
    ),
    build: chiral_crystals,
};

// ---------------------------------------------------------------- etching

/// Copper (m) that `seconds` take away where the liquid reaches it evenly. Concentration of the etchant and the
/// two speeds are representative of a tray that clears 35 µm in some ten minutes (unverified).
///
/// Terms: PH-11-049
pub(super) fn eaten(seconds: f64) -> Result<f64, String> {
    let flux = etch_flux(Quantity::new(1400.0), 1.0e-4, 6.2e-6).map_err(text)?;
    Ok(etch_velocity(flux, 8960.0 / 0.063_546).map_err(text)? * seconds)
}

const FOIL: f64 = 35e-6;
/// Half sides of the board, m.
const BOARD: (f64, f64) = (0.040, 0.029);

/// Distance (m) into the resist at a place of the board; negative beyond its edge.
fn resist(x: f64, z: f64) -> f64 {
    const MM: f64 = 1e-3;
    const LINES: [(&[(f64, f64)], f64); 9] = [
        (
            &[(-34.0, 20.0), (-18.0, 20.0), (-10.0, 12.0), (8.0, 12.0)],
            0.55,
        ),
        (
            &[(-34.0, 14.0), (-20.0, 14.0), (-12.0, 6.0), (8.0, 6.0)],
            0.55,
        ),
        (
            &[(-34.0, 8.0), (-22.0, 8.0), (-14.0, 0.0), (8.0, 0.0)],
            0.55,
        ),
        (
            &[(-34.0, 2.0), (-24.0, 2.0), (-16.0, -6.0), (8.0, -6.0)],
            0.55,
        ),
        (
            &[
                (18.0, 12.0),
                (26.0, 12.0),
                (32.0, 18.0),
                (32.0, 24.0),
                (-4.0, 24.0),
            ],
            0.9,
        ),
        (&[(18.0, 6.0), (30.0, 6.0), (34.0, 2.0), (34.0, -20.0)], 0.7),
        (
            &[(18.0, 0.0), (26.0, 0.0), (28.0, -2.0), (28.0, -20.0)],
            0.7,
        ),
        (
            &[(18.0, -6.0), (20.0, -6.0), (22.0, -8.0), (22.0, -20.0)],
            0.7,
        ),
        (
            &[
                (-34.0, -14.0),
                (-30.0, -21.0),
                (12.0, -21.0),
                (12.0, -14.0),
                (-4.0, -14.0),
            ],
            1.6,
        ),
    ];
    let p = (x / MM, z / MM);
    let mut best = f64::NEG_INFINITY;
    for (line, half) in LINES {
        for w in line.windows(2) {
            let d = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            let t = (((p.0 - w[0].0) * d.0 + (p.1 - w[0].1) * d.1) / (d.0 * d.0 + d.1 * d.1))
                .clamp(0.0, 1.0);
            best = best.max(half - (p.0 - w[0].0 - t * d.0).hypot(p.1 - w[0].1 - t * d.1));
        }
        for q in [line[0], line[line.len() - 1]] {
            best = best.max(1.7 - (p.0 - q.0).hypot(p.1 - q.1));
        }
    }
    best * MM
}

fn copper_etching(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let mut out = Parts::default();
    let gone = eaten(cx.time)?;
    let resin = |s: u32| {
        Kit {
            tones: vec![
                rgb::reflectance([0.30, 0.34, 0.14]),
                rgb::reflectance([0.42, 0.45, 0.22]),
            ],
            tone: grain(
                0.5,
                (0.0, 1.0),
                vec![
                    term(Pattern::Weave, 0.0011, 0.5, s),
                    fractal([0.02; 3], 3, 0.2, s + 1),
                ],
            ),
            index: 1.5,
            alpha: Grain::even(0.18),
            relief: None,
            through: 0.0,
            lying: true,
        }
        .made()
    };
    for (kind, turn, at) in [
        (0, 0.06, v(-0.048, 0.0046, 0.0)),
        (1, -0.22, v(0.066, 0.0002, 0.012)),
    ] {
        // First number: the resist; second: the copper that is left there over the foil, halved.
        let picture = image([1200, 880], |a, b| {
            let (x, z) = (BOARD.0 * (2.0 * a - 1.0), BOARD.1 * (1.0 - 2.0 * b));
            let d = resist(x, z);
            let left = if kind == 1 {
                if d > FOIL { 1.0 } else { 0.0 }
            } else {
                // Fresh liquid reaches the rim of the board and thin lines sooner.
                let rim = (BOARD.0 - x.abs()).min(BOARD.1 - z.abs());
                let uneven = 1.0
                    + 0.16 * (-rim / 0.005).exp()
                    + 0.13 * noise(seed, v(x * 70.0, 0.0, z * 70.0), 4);
                let side = gone * uneven - FOIL;
                if d >= 0.0 {
                    if side > 0.0 && d < side { 0.0 } else { 1.0 }
                } else {
                    1.0 - gone * uneven / FOIL
                }
            };
            [
                if d > 0.0 && kind == 0 { 1.0 } else { 0.0 },
                0.5 * left.clamp(0.0, 1.0),
                0.0,
                1.0,
            ]
        })?;
        let lay = |lift: f64| {
            let (s, c) = f64::sin_cos(turn);
            Sheet::new([24, 18], move |a, b| {
                let (x, z) = (BOARD.0 * (2.0 * a - 1.0), BOARD.1 * (1.0 - 2.0 * b));
                at + v(x * c + z * s, 0.0016 + lift, z * c - x * s)
            })
        };
        let board = Surf::block(
            v(-BOARD.0, 0.0, -BOARD.1),
            v(BOARD.0, 0.0016, BOARD.1),
            0.0002,
        );
        out.primitives
            .push(put(board, turn, 0.0, at).with(resin(951)?)?);
        out.primitives.push(lay(4e-5).cut(
            &picture,
            metal("Cu", if kind == 0 { 0.42 } else { 0.24 })?,
            1,
            (0.004, 2.0),
        )?);
        if kind == 0 {
            out.primitives.push(lay(8e-5).cut(
                &picture,
                stuff::glaze([0.020, 0.018, 0.030], 0.3, 953)?,
                0,
                (0.5, 2.0),
            )?);
        }
    }
    // Tray of white plastic with the liquid, which turns blue-green with the copper it has taken up.
    let (a, b, t, h) = (0.056, 0.045, 0.0028, 0.024);
    let c = v(-0.048, 0.0, 0.0);
    let mut tray = Surf::block(v(-a - t, 0.0, -b - t), v(a + t, 0.0044, b + t), 0.001);
    for s in [-1.0, 1.0] {
        tray.add(Surf::block(
            v(s * (a + 0.5 * t) - 0.5 * t, 0.0, -b - t),
            v(s * (a + 0.5 * t) + 0.5 * t, h, b + t),
            0.0012,
        ));
        tray.add(Surf::block(
            v(-a - t, 0.0, s * (b + 0.5 * t) - 0.5 * t),
            v(a + t, h, s * (b + 0.5 * t) + 0.5 * t),
            0.0012,
        ));
    }
    out.primitives
        .push(put(tray, 0.0, 0.0, c).with(stuff::glaze([0.72, 0.72, 0.70], 0.25, 954)?)?);
    let deep = 0.0125;
    let bare = 4.0 * BOARD.0 * BOARD.1 * 0.8;
    // Taken up: metal over the volume of the liquid.
    let taken = gone.min(FOIL) * bare * 8960.0 / 0.063_546 / (4.0 * a * b * (deep - 0.0044)) * 1e-3;
    let dissolved = taken;
    let lid = Surf::grid(60, 48, false, |p, q| {
        let (x, z) = (a * (2.0 * p - 1.0), b * (1.0 - 2.0 * q));
        c + v(
            x,
            deep + 5e-5 * noise(seed + 3, v(x * 45.0, 0.3 * cx.time, z * 45.0), 2),
            z,
        )
    });
    // Copper with chloride: green-blue (strengths unverified).
    let green = bands(&[(22.0, 820.0, 98.0), (90.0, 370.0, 30.0)], dissolved);
    out.primitives
        .push(lid.round(face(1.36, 1.0).with_interior(medium(green, |_| 0.0, 0.0)?))?);
    // Cloth under the finished board.
    let cloth = Surf::heights((0.056, 0.050), (90, 80), |x, z| {
        0.0001
            + 0.0007
                * noise(77, v(x * 40.0, 0.0, z * 40.0), 3).max(-0.1)
                * smooth(0.036, 0.05, x.abs().max(1.15 * z.abs()))
    });
    out.primitives.push(
        put(cloth, -0.05, 0.0, v(0.070, 0.0, 0.010)).round(stuff::linen(
            [0.50, 0.55, 0.62],
            0.0009,
            955,
        )?)?,
    );
    bench(cx, out, Bench::White)
}

pub(super) const COPPER_ETCHING: Phenomenon = Phenomenon {
    id: "copper_etching",
    label: "銅のエッチング（基板）",
    group: Group::Matter,
    terms: &["PH-11-049"],
    about: "銅を貼った板に黒い塗料で線を描き、銅を溶かす液に浸した。塗っていない所だけが溶けて、下の樹脂が現れる。右は塗料を落とした出来上がり。溶ける速さは、液の中を運ばれる速さと表面の反応の速さの直列で求め、縁の下へ回り込む分も同じ深さとする。場所のむらは乱数。速さと液の色の強さは代表値（未照合）",
    inputs: &[SEED, BACKDROP],
    duration: Some(900.0),
    view: View::new(
        [0.0, 0.215 + TOP, 0.165],
        [0.006, 0.002 + TOP, 0.002],
        38.0,
        CLOUDY,
    ),
    build: copper_etching,
};

// ---------------------------------------------------------------- passive film

/// Thickness (m) of the oxide on aluminium after `seconds` in air: logarithmic law that reaches 3 nm in a day
/// (constants representative, unverified).
///
/// Terms: PH-11-050
pub(super) fn oxide(seconds: f64) -> Result<f64, String> {
    Ok(
        log_law_thickness(Length::new(2.2e-10), Quantity::new(0.1), Time::new(seconds))
            .map_err(text)?
            .value(),
    )
}

fn aluminium_film(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0xA1);
    let mut out = Parts::default();
    let start = 0.08;
    for (i, chloride) in [false, true].into_iter().enumerate() {
        let beaker = Vessel::beaker(0.030, 0.080);
        let level = 0.056;
        // Where chloride breaks the film the metal gives its electrons to the copper; the rate of the loss is a
        // representative value.
        let share = if chloride {
            1.0 - (-cx.time / cx.get("spent")).exp()
        } else {
            0.0
        };
        let left = start * (1.0 - share);
        let hue = if chloride {
            (40.0, 830.0, 105.0)
        } else {
            (12.0, 810.0, 95.0)
        };
        let green = if chloride {
            (70.0, 372.0, 26.0)
        } else {
            (0.0, 372.0, 26.0)
        };
        let mut one = Parts::from(beaker.filled(&[dyed(level, bands(&[hue, green], left))?])?);
        one.primitives.push(beaker.scale(0.018, 0.054, 11, 0.9)?);
        // Strip that leans on the rim.
        let lean = -0.21;
        let foot = v(0.0, 0.0024, 0.013);
        let film = oxide(cx.get("age") * 86_400.0)?;
        let ((n, k), glass) = (library::metal("Al")?, rgb::sampled(|_| 1.65));
        let skin = special(Extended::Film(Film {
            layers: vec![FilmLayer {
                n: glass,
                k: crate::flat(0.0),
                thickness: ScalarField::Uniform(film),
            }],
            backing: Backing::Metal { n, k },
            alpha: 0.07,
            to_local: ToLocal::identity(),
        }));
        let strip = put(
            Surf::block(v(-0.0105, 0.0, -0.0005), v(0.0105, 0.108, 0.0005), 0.0002),
            0.0,
            lean,
            foot,
        );
        one.primitives.push(strip.with(skin)?);
        let up = (level - foot.y) / lean.cos();
        if share > 0.0 {
            // Sponge of copper: mass from the loss of the liquid, spread over the wet part as grains.
            let volume = start * share * beaker.holds(level) * 1e3 * 0.0635 / 8960.0 / 0.08;
            let grain = 0.00042;
            let count = ((volume / (4.0 / 3.0 * PI * grain * grain * grain)) as u32).min(40000);
            let mut lists: Vec<Vec<Copy>> = vec![Vec::new(); 3];
            let mut gas = Vec::new();
            for j in 0..count {
                let u = |q| rng.uniform_f64(j, 1, q);
                let size = grain * (0.6 + 0.9 * u(0));
                let fallen = u(1) < 0.22;
                let p = if fallen {
                    let (q, a) = (0.026 * u(2).sqrt(), 2.0 * PI * u(3));
                    v(
                        q * a.cos(),
                        0.0022 + size * (0.6 + 0.8 * u(4)),
                        0.4 * 0.0 + q * a.sin(),
                    )
                } else {
                    let side = if u(5) < 0.6 { 1.0 } else { -1.0 };
                    let thick = 0.0032 * share.sqrt();
                    let x = 0.0118 * (2.0 * u(2) - 1.0);
                    let y = (up - 0.001) * u(3);
                    let clump = 0.55 + 0.45 * noise(8, v(x * 260.0, y * 260.0, side), 3);
                    let q = v(x, y, side * (0.0005 + thick * u(4) * clump));
                    let (s, c) = f64::sin_cos(lean);
                    foot + v(q.x, q.y * c - q.z * s, q.y * s + q.z * c)
                };
                lists[(j % 3) as usize].push((
                    p,
                    size,
                    v(u(6) - 0.5, u(7) - 0.5, u(8) - 0.5),
                    6.0 * u(9),
                ));
                if j % 70 == 0 && !fallen {
                    let free = v(
                        p.x + 0.004 * (u(10) - 0.5),
                        p.y + (level - p.y) * u(11).powi(2) * 0.96,
                        p.z + 0.0035 + 0.003 * u(12),
                    );
                    if free.x.hypot(free.z) < 0.028 && free.y < level - 0.0012 {
                        gas.push((free, 0.0003 + 0.0004 * u(13)));
                    }
                }
            }
            for (k, l) in lists.into_iter().enumerate() {
                one.primitives.push(many(
                    lump(50 + k as u64, 0.55, 9),
                    true,
                    l,
                    chalky([0.36, 0.105, 0.050], 0.55, 0.0003, 5e-5, 961)?,
                )?);
            }
            one.primitives.extend(bubbles(&gas)?);
        }
        join(
            &mut out,
            moved(one, v(-0.045 + 0.090 * i as f64, 0.0, 0.0), 0.55)?,
        );
    }
    join(
        &mut out,
        bottles(&[(-0.13, 0.16, true), (0.02, 0.14, false), (0.16, 0.15, true)])?,
    );
    bench(cx, out, Bench::White)
}

pub(super) const ALUMINIUM_FILM: Phenomenon = Phenomenon {
    id: "aluminium_film",
    label: "アルミの不動態の膜",
    group: Group::Matter,
    terms: &["PH-11-050"],
    about: "銅の青い液に立てたアルミの板。左は数ナノメートルの酸化膜が守るので光ったまま。右は塩化物が膜を破り、アルミが溶けて赤い銅がつき、泡が出て液の色が薄くなる。膜の厚さは対数則、銅の量は液から減った分。膜の定数と反応の速さは代表値（未照合）。銅の粒の形と付く場所は乱数",
    inputs: &[
        input("age", "板が空気に触れていた時間", "日", 30.0, 0.01, 3650.0),
        input(
            "spent",
            "右の液の銅が 1/e に減る時間",
            "s",
            220.0,
            10.0,
            86_400.0,
        ),
        SEED,
        BACKDROP,
    ],
    duration: Some(600.0),
    view: View::new(
        [0.02, 0.135 + TOP, 0.31],
        [0.0, 0.050 + TOP, 0.0],
        31.0,
        CLOUDY,
    ),
    build: aluminium_film,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, share: f64) {
        assert!((a - b).abs() <= share * b.abs(), "{a} is not {b}");
    }

    /// Terms: PH-11-042
    #[test]
    fn salt_drives_the_soap_out() {
        let (d, p) = soap(260.0, 0.0).unwrap();
        assert!(d == 260.0 && p == 0.0);
        // Three moles of salt a litre: a thousandth of 400 stays.
        let (d, p) = soap(260.0, 3000.0).unwrap();
        near(d, 0.4, 1e-9);
        near(d + p, 260.0, 1e-12);
    }

    /// Terms: PH-11-043, PH-11-044
    #[test]
    fn water_comes_and_goes() {
        assert_eq!(taken(20.0, DRY, 0.016, 1e5).unwrap(), 0.0);
        // By hand: 4 · 2.5e-5 · 0.016 · 0.0173 · 0.33 = 9.13e-9 kg/s.
        near(taken(65.0, DRY, 0.016, 1.0).unwrap(), 9.13e-9, 2e-3);
    }

    /// Density of ice of heavy water at the melting point: 1017 to 1018 kg/m³ (tables, unverified).
    ///
    /// Terms: PH-11-058
    #[test]
    fn heavy_ice_sinks() {
        near(heavy(1.0), 1017.5, 2e-3);
        assert!(heavy(0.0) < 998.2 && heavy(1.0) > 998.2);
    }

    /// Terms: PH-11-060
    #[test]
    fn hands_are_mirror_images_and_do_not_match() {
        let (l, r) = (handed(-1.0, 3).unwrap(), handed(1.0, 3).unwrap());
        near(l.volume(), r.volume(), 1e-9);
        let same = |a: &ConvexSolid, f: &dyn Fn(V) -> V| {
            a.vertices()
                .iter()
                .all(|p| r.vertices().iter().any(|q| (f(*p) - *q).norm() < 1e-9))
        };
        assert!(same(&l, &|p| v(-p.x, p.y, p.z)));
        // None of the turns of the prism brings one onto the other.
        for f in [
            |p: V| p,
            |p: V| v(p.x, -p.y, -p.z),
            |p: V| v(-p.x, p.y, -p.z),
            |p: V| v(-p.x, -p.y, p.z),
        ] {
            assert!(!same(&l, &f));
        }
    }

    /// Terms: PH-11-049
    #[test]
    fn foil_clears_in_ten_minutes() {
        // Series of two speeds by hand: 1400 / (1e4 + 1.6129e5) / 1.41e5 m/s.
        near(eaten(1.0).unwrap(), 5.797e-8, 2e-3);
        assert!(resist(-0.034, 0.020) > 0.0015 && resist(0.0, 0.018) < 0.0);
    }

    /// Terms: PH-11-050
    #[test]
    fn film_is_a_few_nanometres() {
        // 0.22 nm · ln(8.64e5) = 3.007 nm.
        near(oxide(86_400.0).unwrap(), 3.007e-9, 2e-3);
        assert!(oxide(3.15e8).unwrap() < 6e-9);
    }
}
