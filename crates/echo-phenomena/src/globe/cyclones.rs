//! Storms of the tropics and of the middle latitudes from above.
//!
//! Terms: PH-09-029, PH-09-030, PH-09-031

use echo_atmos::storms::{HollandCyclone, coriolis_parameter, eady_growth_rate};
use echo_core::units::Length;

use super::orbit::{Column, Globe, cells, fair, lumps, ramp, rough, water};
use super::{SEED, text};
use crate::gallery::{Light, View};
use crate::shapes::v;
use crate::{Cx, Group, Parts, Phenomenon, input};

fn hurricane(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let core = cx.get("radius") * 1e3;
    let turn = coriolis_parameter(
        cx.param("env.planet.angular_velocity")?,
        echo_core::units::Dimensionless::new(cx.get("latitude").to_radians()),
    );
    let storm = HollandCyclone::new(
        echo_core::units::Pressure::new(cx.get("deficit") * 100.0),
        Length::new(core),
        cx.param("atmos.storms.cyclone_shape_b")?,
        cx.param("atmos.storms.cyclone_air_density")?,
        echo_core::units::Frequency::new(turn.value().abs()),
    )
    .map_err(text)?;
    let way = if turn.value() < 0.0 { -1.0 } else { 1.0 };
    // Angular speed against the distance, every 2 km.
    let spin: Vec<f64> = (0..600)
        .map(|i| {
            let r = 2e3 * (f64::from(i) + 0.5);
            storm.wind_speed(Length::new(r)).map_or(0.0, |u| u.value()) / r
        })
        .collect();
    let spin = |r: f64| {
        let x = (r / 2e3 - 0.5).clamp(0.0, 598.0);
        let i = x as usize;
        spin[i] + (spin[i + 1] - spin[i]) * (x - i as f64)
    };
    // The rain bands wind inwards at some 15° to the circles (typical; unverified).
    let pitch = 15f64.to_radians().tan();
    // Clouds live for an hour or two; in that time the wind draws them out.
    let life = 3600.0;
    let strong = ramp(5.0, 60.0, cx.get("deficit"));
    let sky = |e: f64, s: f64| -> [Column; 3] {
        let r = e.hypot(s).max(1.0);
        let q = r / 1e3;
        // Counted with the turning of the storm.
        let a = way * (-s).atan2(e) - spin(200e3) * cx.time;
        // Place where the air was a cloud's life ago.
        let back = a - (spin(r) - spin(200e3)) * (life + 0.4 * cx.time.min(life));
        let (px, pz) = (q * back.cos(), q * back.sin());
        let at = |size: f64| v(px / size, 0.0, pz / size);
        let wander = rough(seed + 1, at(160.0), 4, 0.5);
        let bumps = rough(seed + 2, at(34.0), 5, 0.62);
        let fine = rough(seed + 3, at(9.0), 4, 0.6);
        let eye = 0.72 * core / 1e3 * (1.0 + 0.05 * (3.0 * a).sin());
        // Spiral bands: two arms with gaps.
        let arms = 2.0 * (a + q.max(20.0).ln() / pitch) + 1.8 * wander;
        let arm = (0.5 + 0.5 * arms.cos()).powf(1.6);
        // The dense shield around the eye.
        let edge = 235.0 + 60.0 * wander + 45.0 * arms.cos();
        let shield = 1.0 - ramp(edge - 95.0, edge + 45.0, q + 26.0 * bumps);
        // The wall leans outwards: high clouds begin further out than low ones.
        let wall = ramp(eye, eye + 7.0, q);
        let ring = (-((q - eye - 16.0) / 15.0).powi(2)).exp();
        let band = arm * ramp(90.0, 220.0, q) * (1.0 - ramp(430.0, 640.0, q));
        let cell = ramp(0.0, 0.55, bumps + 0.35 * fine + 0.9 * band - 0.42);
        let towers = band * cell;
        let main = shield.max(towers) * wall * strong.max(0.35);
        let rise = 1.1 * bumps + 0.55 * fine;
        let top = 9.5 + 3.4 * shield + 2.6 * ring * strong + rise * (1.0 - 0.45 * ring);
        // Ice blown out at the top turns against the storm as it moves away.
        let out = a + 0.9 * (q / 400.0);
        let fibre = rough(
            seed + 5,
            v(9.0 * out.cos(), q / 260.0, 9.0 * out.sin()),
            5,
            0.68,
        );
        let veil = (1.0 - ramp(260.0, 560.0, q + 130.0 * wander)) * wall;
        let high = 4.0 * veil * ramp(-0.35, 0.8, fibre + 0.3 * veil);
        // Small clouds of the warm sea and the shallow clouds on the floor of the eye.
        let (lx, lz) = (e / 1e3, s / 1e3);
        // The air sinks around the storm and holds the clouds down there.
        let far = ramp(560.0, 740.0, e.abs().max(s.abs()) / 1e3);
        let puff = fair(seed + 7, lx, lz, 0.02 - 0.8 * far);
        let inside = 1.0 - ramp(eye - 2.0, eye + 5.0, q);
        let floor = inside * ramp(-0.3, 0.5, rough(seed + 9, at(7.0), 4, 0.6));
        [
            Column {
                base: 600.0 + 7000.0 * (1.0 - ramp(eye, eye + 16.0, q)) * (1.0 - inside),
                top: 1e3 * top.clamp(1.5, 17.5),
                depth: main * (14.0 + 60.0 * ring + 26.0 * shield + 8.0 * rise),
            },
            Column {
                base: 11.0e3,
                top: 12.6e3,
                depth: high.max(0.0),
            },
            Column {
                base: 600.0,
                top: 1300.0 + 1900.0 * puff,
                depth: (12.0 * puff).max(7.0 * floor),
            },
        ]
    };
    let half = 760e3;
    let clouds = globe.clouds(([-half; 2], [half; 2]), 18e3, [560, 64, 560], sky)?;
    let mut volumes = globe.air(cx, crate::globe::air_of_a_view(&globe, 2300e3), 0.08)?;
    volumes.push(clouds);
    Ok(Parts {
        primitives: vec![globe.sea(cx.get("wind"), water(0.08, 0.0))?],
        volumes,
        ..Parts::default()
    })
}

pub(super) const HURRICANE: Phenomenon = Phenomenon {
    id: "hurricane",
    label: "熱帯低気圧",
    group: Group::Air,
    terms: &["PH-09-029", "PH-09-002"],
    about: "宇宙ステーションほどの高さから見た台風。気圧の下がりから傾度風（Holland の式）を求め、雲の列をその回る速さの差で引き伸ばす。回る向きは緯度で決まる。目の大きさは風が最も強い半径から、雨の帯の傾き 15°、雲の高さと濃さは代表値、雲のむらは乱数。雲の光の散乱と影、空気の青いかすみは計算する",
    inputs: &[
        input("deficit", "中心気圧の下がり", "hPa", 60.0, 5.0, 130.0),
        input("radius", "風が最も強い半径", "km", 40.0, 15.0, 100.0),
        input("latitude", "緯度", "°", 20.0, -40.0, 40.0),
        input("wind", "周りの海の風", "m/s", 8.0, 1.0, 14.0),
        SEED,
    ],
    duration: Some(21_600.0),
    view: View::new(
        [-150e3, 410e3, 760e3],
        [20e3, 0.0, 60e3],
        62.0,
        Light::Space(38.0, 200.0),
    ),
    build: hurricane,
};

/// Turning (rad/s) at the distance `r` (m) of a whirl with the fastest wind `most` (m/s) and the length `l`
/// (m): `v = 2.598 vₘ sech²(r/l) tanh(r/l)` (Doswell 1984).
///
/// Terms: PH-09-031
fn whirl(r: f64, most: f64, l: f64) -> f64 {
    let q = (r / l).max(1e-6);
    1.5 * 3f64.sqrt() * most * q.tanh() / (q.cosh().powi(2) * q * l)
}

fn midlatitude_cyclone(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let growth = eady_growth_rate(
        cx.param("atmos.storms.eady_coriolis")?,
        cx.param("atmos.storms.eady_shear")?,
        cx.param("atmos.storms.eady_buoyancy_frequency")?,
    )
    .map_err(text)?
    .value();
    // The wind grows as e^(σt) and has its full strength after two days.
    let most = cx.get("wind");
    let full = 48.0 * 3600.0;
    let now = cx.get("age") * 3600.0 + cx.time;
    let size = 520e3;
    // Time at the full wind that turns the air as far as the growing wind has done.
    let turned = ((growth * (now - full)).exp() - (-growth * full).exp()) / growth;
    let sky = |e: f64, s: f64| -> [Column; 3] {
        let (x, z) = (e / 1e3, s / 1e3);
        let r = e.hypot(s).max(1.0);
        let a = (-s).atan2(e);
        // Before the storm the front ran from west to east, with the cold air to the north.
        let back = |share: f64| {
            let b = a - whirl(r, most, size) * turned * share;
            (r / 1e3 * b.cos(), r / 1e3 * b.sin())
        };
        let (px, py) = back(1.0);
        let at = |l: f64| v(px / l, 0.0, py / l);
        let wander = rough(seed + 1, at(420.0), 4, 0.5);
        let bumps = rough(seed + 2, at(75.0), 6, 0.62);
        // Threads that the flow has drawn out.
        // Clouds live for some three hours: their own shapes are that young and not drawn out.
        let young = a - whirl(r, most, size) * 3.0 * 3600.0 * (growth * (now - full)).exp();
        let (ax, ay) = (r / 1e3 * young.cos(), r / 1e3 * young.sin());
        let fresh = |k: u64, l: f64, keep: f64| rough(seed + k, v(ax / l, 0.0, ay / l), 6, keep);
        let (lumpy, small) = (fresh(20, 150.0, 0.62), fresh(21, 36.0, 0.68));
        let thread = rough(seed + 3, v(px / 330.0, 0.0, py / 34.0), 5, 0.62);
        let far = r / 1e3;
        let north = py + 45.0 * wander;
        // Warm air climbs over the cold: wide clouds to the east, a narrow belt along the cold front.
        let east = ramp(-420.0, 260.0, px);
        let wide = 120.0 + 420.0 * east;
        let belt = ramp(
            -38.0,
            6.0,
            north + 14.0 * bumps + 55.0 * lumpy + 22.0 * small,
        ) * (1.0
            - ramp(
                0.45 * wide,
                wide,
                north + 70.0 * bumps + 30.0 * thread + 150.0 * lumpy + 45.0 * small,
            ));
        let life = 1.0 - ramp(820.0, 1150.0, far + 120.0 * wander);
        let main = belt * life;
        let texture = 0.25 * bumps + 0.55 * thread + 0.85 * lumpy + 0.45 * small;
        let thick = main * ramp(-1.0, 0.5, texture + 1.1 * main - 0.3);
        // Towers in a line at the front itself.
        let line = (-((north - 2.0) / 15.0).powi(2)).exp() * life * ramp(-0.2, 0.5, bumps + 0.2);
        // High ice clouds run ahead.
        let ice = ramp(-80.0, 60.0, north)
            * (1.0 - ramp(wide, 2.0 * wide + 60.0, north))
            * life
            * ramp(-0.25, 0.75, thread + 0.4 * wander);
        // Cold air over warmer water behind the front: open cells, smaller near the front.
        let cold = ramp(60.0, 240.0, py - 0.75 * wide * ramp(-300.0, 100.0, px)) * (1.0 - main);
        let (c0, c1, _) = cells(
            seed + 4,
            x / 38.0 + 0.4 * rough(seed + 5, v(x / 38.0, 0.0, z / 38.0), 4, 0.6),
            z / 38.0 + 0.4 * rough(seed + 6, v(x / 38.0, 0.0, z / 38.0), 4, 0.6),
            0.0,
        );
        let spot = rough(seed + 7, v(x / 13.0, 0.0, z / 13.0), 5, 0.75);
        // The showers come in groups with gaps.
        let group = ramp(
            -0.45,
            0.25,
            rough(seed + 11, v(x / 260.0, 0.0, z / 260.0), 4, 0.55),
        );
        let open = cold
            * (0.15 + 0.85 * group)
            * ramp(
                0.40,
                1.0,
                (-((c1 - c0) / 0.24).powi(2)).exp() * (0.95 + 0.9 * wander)
                    + 1.15 * spot
                    + 0.3 * group
                    - 0.25,
            );
        // Warm side: decks of low clouds and small heaps.
        let warm = 1.0 - ramp(-160.0, -30.0, north);
        let deck = warm * ramp(0.05, 0.55, wander + 0.35 * bumps);
        let low = deck * (0.35 + 0.65 * lumps(seed + 9, x / 15.0, z / 15.0));
        let heap = fair(seed + 8, x, z, -0.12) * warm;
        // The picture ends in ragged clear air.
        let rag = 260.0 * rough(seed + 10, v(x / 420.0, 0.0, z / 420.0), 5, 0.6);
        let edge = (1.0
            - ramp(1000.0, 1290.0, x.abs() + rag).max(ramp(760.0, 990.0, z.abs() + rag)))
            * (1.0 - ramp(1240.0, 1300.0, x.abs()).max(ramp(940.0, 1000.0, z.abs())));
        let top = 5.5
            + 3.4 * main
            + 1.6 * line
            + (0.8 * bumps + 0.9 * thread + 2.6 * lumpy + 2.0 * small) * main;
        [
            Column {
                base: 900.0,
                top: 1e3 * top.clamp(2.0, 11.5),
                depth: edge * (15.0 * thick * (2.2 * texture).exp().clamp(0.05, 5.0) + 26.0 * line),
            },
            Column {
                base: 8.2e3,
                top: 9.6e3,
                depth: 2.6 * edge * ice,
            },
            Column {
                base: 700.0,
                top: 1500.0 + 2300.0 * open,
                depth: edge * (13.0 * open).max(9.0 * low).max(9.0 * heap),
            },
        ]
    };
    let half = [1300e3, 1000e3];
    let lo = half.map(|a| -a);
    let mut volumes = globe.air(cx, crate::globe::air_of_a_view(&globe, 2600e3), 0.06)?;
    volumes.push(globe.clouds((lo, half), 12e3, [600, 78, 460], sky)?);
    Ok(Parts {
        primitives: vec![globe.sea(9.0, water(0.3, 0.0))?],
        volumes,
        ..Parts::default()
    })
}

pub(super) const MIDLATITUDE_CYCLONE: Phenomenon = Phenomenon {
    id: "midlatitude_cyclone",
    label: "温帯低気圧",
    group: Group::Air,
    terms: &["PH-09-030", "PH-09-031"],
    about: "南北の温度の差から育つ中緯度の低気圧を、高さ 1500 km から見る。東西にまっすぐだった寒気と暖気の境が渦に巻かれて、コンマ形の雲になる。育つ速さは傾圧不安定（Eady）の式から、渦の風は Doswell の形で与える。前線の雲の幅と高さは代表値、むらは乱数。寒気の側には海に温められた雲の細胞が並ぶ",
    inputs: &[
        input("age", "育った時間", "時間", 42.0, 0.0, 60.0),
        input("wind", "2 日後の最大の風", "m/s", 21.0, 5.0, 50.0),
        SEED,
    ],
    duration: Some(43_200.0),
    view: View::new(
        [100e3, 1500e3, 1150e3],
        [0.0, 0.0, 60e3],
        46.0,
        Light::Space(42.0, 160.0),
    ),
    build: midlatitude_cyclone,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The whirl has its fastest wind where `sinh²(r/l) = 1/2`.
    #[test]
    fn whirl_has_the_given_wind() {
        let l = 430e3;
        let r = l * 0.5f64.sqrt().asinh();
        assert!((whirl(r, 27.0, l) * r - 27.0).abs() < 1e-9);
        for q in [0.9, 1.1] {
            assert!(whirl(q * r, 27.0, l) * q * r < 27.0);
        }
    }

    /// Far from the turning of the Earth the fastest wind of a storm is `√(B Δp/(ρ e))`.
    #[test]
    fn wind_of_a_typhoon() {
        let storm = HollandCyclone::new(
            echo_core::units::Pressure::new(6000.0),
            Length::new(40e3),
            echo_core::units::Dimensionless::new(1.5),
            echo_core::units::Density::new(1.15),
            echo_core::units::Frequency::new(1e-9),
        )
        .unwrap();
        let got = storm.wind_speed(Length::new(40e3)).unwrap().value();
        let want = (1.5 * 6000.0 / (1.15 * std::f64::consts::E)).sqrt();
        assert!((got / want - 1.0).abs() < 1e-3, "{got} {want}");
    }
}
