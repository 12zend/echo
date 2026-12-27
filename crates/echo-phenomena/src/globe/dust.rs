//! Dust of a desert that the wind carries out over the sea.
//!
//! Terms: PH-09-051

use echo_atmos::storms::{dust_flux, friction_velocity, threshold_friction_velocity};
use echo_core::rng::Rng;
use echo_core::units::{Density, Dimensionless, Length, Velocity};

use super::ocean::country;
use super::orbit::{Column, Globe, fair, mix, ramp, rough, tint, tone, water};
use super::{SEED, text};
use crate::gallery::{Light, View};
use crate::shapes::v;
use crate::{Cx, Group, Parts, Phenomenon, input, library, rgb};

/// Sand that the wind `wind` (m/s at 10 m) moves, kg/(m s).
///
/// Terms: PH-09-051
fn moved(cx: &Cx, wind: f64) -> Result<f64, String> {
    let air = Density::new(1.2);
    let g = cx.param("env.planet.surface_gravity")?;
    let speed = friction_velocity(
        Velocity::new(wind),
        Length::new(10.0),
        cx.param("atmos.storms.dust_roughness")?,
        Dimensionless::new(0.4),
    )
    .map_err(text)?;
    let least = threshold_friction_velocity(
        cx.param("atmos.storms.dust_threshold_coefficient")?,
        Density::new(2650.0),
        g,
        cx.param("atmos.storms.dust_grain_diameter")?,
        air,
    )
    .map_err(text)?;
    dust_flux(
        speed,
        least,
        air,
        g,
        cx.param("atmos.storms.dust_emission_coefficient")?,
    )
    .map_err(text)
}

fn dust_plume(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let rng = Rng::new(seed, 0xD057);
    let wind = cx.get("wind");
    // Depth 2.4 in the middle of the plumes at 12 m/s (a strong outbreak; unverified).
    let much = moved(cx, wind)? / moved(cx, 12.0)?;
    let coast = |x: f64, z: f64| -> f64 {
        // Distance off the coast to the south-west, km.
        let w = 55.0 * rough(seed + 30, v(x / 260.0, 0.0, z / 260.0), 3, 0.5)
            + 8.0 * rough(seed + 31, v(x / 28.0, 0.0, z / 28.0), 6, 0.55);
        0.80 * z - 0.60 * x - 30.0 + w
    };
    // The wind blows from the north-east, off the land.
    let (dx, dz) = (-0.70, 0.714);
    let sources: Vec<[f64; 5]> = (0..46)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            [
                // Along the wind and across it, km.
                -330.0 + 340.0 * u(0),
                -420.0 + 840.0 * u(1),
                5.0 + 16.0 * u(2) * u(2),
                0.35 + 0.9 * u(3),
                150.0 + 420.0 * u(4),
            ]
        })
        .collect();
    let gone = wind * cx.time / 1e3;
    let load = |x: f64, z: f64| -> f64 {
        let (a, b) = (x * dx + z * dz, z * dx - x * dz);
        // The wind bends along its way and carries its eddies along.
        let b = b
            + 34.0 * rough(seed + 1, v((a - gone) / 330.0, 0.0, b / 330.0), 3, 0.5)
            + 6.0 * rough(seed + 2, v((a - gone) / 60.0, 0.0, b / 45.0), 5, 0.6);
        let billow = rough(seed + 3, v((a - gone) / 42.0, 0.0, b / 15.0), 6, 0.66);
        let mut sum = 0.0;
        for [a0, b0, w, k, long] in &sources {
            let d = a - a0;
            if d > 0.0 {
                let wide = w + 0.055 * d;
                let q = (b - b0) / wide;
                if q.abs() < 3.0 {
                    sum += k
                        * ramp(0.0, 25.0, d)
                        * (w / wide).sqrt()
                        * (-q * q).exp()
                        * (-d / long).exp();
                }
            }
        }
        // A thin veil hangs around the plumes.
        let veil = 0.16
            * ramp(-300.0, 60.0, a)
            * (1.0 + 0.8 * rough(seed + 4, v(x / 210.0, 0.0, z / 210.0), 4, 0.5));
        let edge = 1.0 - ramp(380.0, 440.0, x.abs()).max(ramp(300.0, 345.0, z.abs()));
        (sum * (1.0 + 0.9 * billow).max(0.05) + veil.max(0.0)) * edge
    };
    let half = [445e3, 350e3];
    let lo = half.map(|a| -a);
    let sand = tone(&library::surface("sand_del2_dry")?);
    let soil = tone(&library::surface("soil_playa_mud_2001")?);
    let rock = tone(&library::surface("rock_basalt_fresh")?);
    let height = |x: f64, z: f64| 0.55 * country(seed + 40, x, z, -coast(x, z));
    let ground = |x: f64, z: f64| -> [f64; 3] {
        let h = height(x, z);
        let n = rough(seed + 41, v(x / 90.0, 0.0, z / 90.0), 6, 0.6);
        // Fields of dunes lie along the wind.
        let (a, b) = (x * dx + z * dz, z * dx - x * dz);
        let dune = rough(seed + 42, v(a / 45.0, 0.0, b / 4.5), 4, 0.6);
        let c = mix(
            soil,
            sand.map(|c| c * (0.95 + 0.18 * dune)),
            ramp(-0.4, 0.3, n),
        );
        let stone = ramp(180.0, 620.0, h + 260.0 * n);
        mix(c, mix(rock, soil, 0.45), 0.85 * stone)
    };
    let primitives = vec![
        globe.sea(8.0, water(0.15, 0.0))?,
        globe.patch(
            (lo, half),
            (8e3, 1500),
            |_, _| 40.0,
            Some(8.0),
            |e, s| {
                let d = coast(e / 1e3, s / 1e3).max(0.0);
                let c = tint(0.15 + 1.6 * (-d / 25.0).exp(), 0.05 * (-d / 5.0).exp());
                [c[0], c[1], c[2], 1.0]
            },
        )?,
        globe.patch(
            (lo, half),
            (1400.0, 1500),
            |e, s| {
                let (x, z) = (e / 1e3, s / 1e3);
                if coast(x, z) < 1.0 {
                    45.0 + height(x, z)
                } else {
                    0.0
                }
            },
            None,
            |e, s| {
                let (x, z) = (e / 1e3, s / 1e3);
                let c = ground(x, z);
                [c[0], c[1], c[2], f64::from(u8::from(coast(x, z) < 0.0))]
            },
        )?,
    ];
    let mut volumes = globe.air(cx, super::air_of_a_view(&globe, 700e3), 0.06)?;
    // Share of the light that dust scatters: 0.90 in the blue, 0.97 in the red; it is thrown forwards with
    // 0.74 (typical of desert dust from sun photometers; unverified).
    let share = |nm: f64| (0.90 + 0.07 * (nm - 440.0) / 230.0).clamp(0.86, 0.98);
    volumes.push(globe.floating(
        (lo, half),
        (0.0, 5e3),
        [520, 42, 410],
        (
            rgb::sampled(|l| 1.0 - share(l.value() * 1e9)),
            Some((rgb::sampled(|l| share(l.value() * 1e9)), 0.74)),
        ),
        |e, s| {
            let d = 2.4 * much * load(e / 1e3, s / 1e3);
            [Column {
                base: 200.0,
                top: 3200.0 + 500.0 * d.min(2.0),
                depth: d,
            }]
        },
    )?);
    volumes.push(globe.clouds((lo, half), 5.5e3, [520, 44, 410], |e, s| {
        let (x, z) = (e / 1e3, s / 1e3);
        let sea = ramp(60.0, 190.0, coast(x, z));
        let c = fair(seed + 60, x, z, -0.9 + 0.92 * sea);
        [Column {
            base: 1000.0,
            top: 1500.0 + 1400.0 * c,
            depth: 12.0 * c,
        }]
    })?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

pub(super) const DUST_PLUME: Phenomenon = Phenomenon {
    id: "dust_plume",
    label: "海へ流れ出す砂漠の塵",
    group: Group::Air,
    terms: &["PH-09-051"],
    about: "砂漠の乾いた窪地から風が巻き上げた塵が、筋になって海の上へ数百 km 流れ出す。塵の量は地面をこする風が砂を動かし始める強さを越えた分から求め、弱い風では出ない。12 m/s のときの濃さ、塵の光の吸収と散乱は代表値。塵の出る所、海岸、流れの乱れは乱数で、実在の場所ではない",
    inputs: &[input("wind", "風速", "m/s", 12.0, 0.0, 20.0), SEED],
    duration: Some(21_600.0),
    view: View::new(
        [-120e3, 705e3, 330e3],
        [10e3, 0.0, 10e3],
        27.0,
        Light::Space(46.0, 40.0),
    ),
    build: dust_plume,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Grains of 0.1 mm start to move at `0.1 √(ρ_p g d/ρ)` = 0.147 m/s at the ground (Bagnold 1941), which
    /// is a wind of 3.39 m/s at 10 m over ground with a roughness of 1 mm (logarithmic wind). Far above that
    /// the sand grows with the third power of the wind.
    #[test]
    fn dust_needs_a_strong_wind() {
        let cx = Cx::new(library::params(), DUST_PLUME.inputs, &[], 0.0).unwrap();
        assert!(moved(&cx, 3.3).unwrap() == 0.0);
        assert!(moved(&cx, 3.5).unwrap() > 0.0);
        let steep = (moved(&cx, 200.0).unwrap() / moved(&cx, 100.0).unwrap()).log2();
        assert!((2.95..3.1).contains(&steep), "{steep}");
    }
}
