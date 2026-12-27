//! Things that grow with heat: the gap at the joint of two rails.

use echo_core::rng::Rng;
use echo_core::units::Temperature;
use echo_thermo::equilibrium::expansion::steel;

use crate::shapes::{Surf, noise, v};
use crate::surfaces::metal;
use echo_light::integrator::Material;
use echo_light::integrator::extended::grain::Grain;

use crate::stuff::{Kit, fractal, grain};
use crate::{Cx, Parts, rgb, stuff};

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// Gap (m) at the joint of rails of the length `long` (m) that were laid with the gap `laid_gap`
/// at `laid` °C, at the rail temperature `now` °C. The strain of steel comes from its
/// quasi-harmonic model; a closed gap stays closed and the rail is compressed instead.
pub(super) fn rail_gap(long: f64, laid: f64, laid_gap: f64, now: f64) -> Result<f64, String> {
    let s = steel();
    let k = |c: f64| Temperature::new(c + 273.15);
    let strain = s.linear_strain(k(laid), k(now)).map_err(text)?.value();
    Ok((laid_gap - long * strain).max(0.0))
}

/// Old rust of a track, darkened by brake dust and oil, in blotches (colours unverified).
fn old_rust(seed: u32) -> Result<Material, String> {
    Kit {
        tones: [
            [0.05, 0.035, 0.027],
            [0.10, 0.055, 0.032],
            [0.16, 0.085, 0.045],
        ]
        .iter()
        .map(|&c| rgb::reflectance(c))
        .collect(),
        tone: grain(
            0.4,
            (0.0, 1.0),
            vec![
                fractal([0.08; 3], 5, 0.35, seed),
                fractal([0.006; 3], 3, 0.2, seed + 1),
            ],
        ),
        index: 1.5,
        alpha: Grain::even(0.65),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.004; 3], 3, 1e-4, seed + 2)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

pub(super) fn rail_joint(cx: &Cx) -> Result<Parts, String> {
    let gap = rail_gap(
        cx.get("length"),
        cx.get("laid"),
        cx.get("gap") * 1e-3,
        cx.get("rail"),
    )?;
    let gauge = 1.067;
    let far = 9.0;
    // Flat-bottom rail of 50 kg/m: 153 mm high, head 65 mm, web 15 mm, foot 127 mm (JIS E 1101,
    // rounded).
    let (sleeper_top, plate) = (0.10, 0.012);
    let foot = sleeper_top + plate;
    let (mut rusty, mut bright, mut plates, mut bolts) = (
        Surf::default(),
        Surf::default(),
        Surf::default(),
        Surf::default(),
    );
    for side in [-0.5, 0.5] {
        let z = side * (gauge + 0.065);
        for (a, b) in [(-far, -0.5 * gap), (0.5 * gap, far)] {
            let piece = |y0: f64, y1: f64, half: f64| {
                Surf::block(v(a, foot + y0, z - half), v(b, foot + y1, z + half), 0.002)
            };
            rusty.add(piece(0.0, 0.012, 0.0635));
            rusty.add(piece(0.010, 0.026, 0.035));
            rusty.add(piece(0.02, 0.112, 0.0075));
            rusty.add(piece(0.106, 0.118, 0.022));
            rusty.add(piece(0.114, 0.150, 0.0325));
            // Running band polished by the wheels, a hair proud of the head.
            bright.add(Surf::block(
                v(a + 0.001, foot + 0.1495, z - 0.025),
                v(b - 0.001, foot + 0.1535, z + 0.025),
                0.0015,
            ));
        }
        // Joint bars on both sides of the web, with four bolts through them.
        for w in [-1.0, 1.0] {
            let face = z + w * 0.0075;
            plates.add(Surf::block(
                v(-0.30, foot + 0.035, face.min(face + w * 0.02)),
                v(0.30, foot + 0.105, face.max(face + w * 0.02)),
                0.004,
            ));
            for x in [-0.22, -0.08, 0.08, 0.22] {
                let out = face + w * 0.02;
                let mut nut = Surf::lathe(
                    &[
                        (0.0, 0.0),
                        (0.017, 0.0),
                        (0.017, 0.022),
                        (0.0115, 0.024),
                        (0.0115, 0.034),
                        (0.0, 0.036),
                    ],
                    6,
                );
                nut.map(|p| v(x + p.x, foot + 0.07 + p.z, out + w * p.y));
                bolts.add(nut);
            }
        }
    }
    // Sleepers of creosoted wood, two of them close under the joint.
    let mut wood = Surf::default();
    let mut steel_plates = Surf::default();
    let rng = Rng::new(7, 0x0606);
    let mut xs: Vec<f64> = vec![-0.25, 0.25];
    for k in 1..15 {
        xs.push(0.25 + 0.6 * f64::from(k));
        xs.push(-0.25 - 0.6 * f64::from(k));
    }
    for (i, x) in xs.into_iter().filter(|x| x.abs() < far).enumerate() {
        let u = |k| rng.uniform_f64(i as u32, 0, k) - 0.5;
        let x = x + 0.02 * u(0);
        let mut s = Surf::block(
            v(x - 0.1, -0.03, -1.05),
            v(x + 0.1, sleeper_top, 1.05),
            0.012,
        );
        s.map(|p| v(p.x, p.y + 0.004 * noise(i as u64, p * 3.0, 2), p.z));
        wood.add(s);
        for side in [-0.5, 0.5] {
            let z = side * (gauge + 0.065);
            steel_plates.add(Surf::block(
                v(x - 0.08, sleeper_top - 0.002, z - 0.1),
                v(x + 0.08, foot, z + 0.1),
                0.002,
            ));
        }
    }
    let rust = old_rust(62)?;
    let nuts = old_rust(63)?;
    Ok(vec![
        rusty.with(rust.clone())?,
        plates.with(rust.clone())?,
        steel_plates.with(rust)?,
        bolts.with(nuts)?,
        bright.round(metal("Fe", 0.12)?)?,
        wood.round(stuff::wood(
            [0.11, 0.085, 0.06],
            [0.05, 0.04, 0.03],
            0.0,
            61,
        )?)?,
    ]
    .into())
}
