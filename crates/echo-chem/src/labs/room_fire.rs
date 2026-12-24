//! Labs of T-0371: smoke layer, flashover and backdraught of a burning room, for fire safety.

use echo_lab::color::{planck, xyz_of};
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, integrate, invariant, luminance, measured, path_curve,
    solve,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput};
use echo_params::ParamSet;

const G: f64 = 9.806_65;
const CP: f64 = 1005.0;
const SIGMA: f64 = 5.670_374_419e-8;
/// Air at 20 C: temperature (K) and density (kg/m^3).
const T0: f64 = 293.15;
const RHO: f64 = 1.204;
/// Room 4 m x 3 m x 2.4 m, door 2 m high.
const FLOOR: f64 = 12.0;
const HEIGHT: f64 = 2.4;
const DOOR: f64 = 2.0;

/// Air drawn into the plume up to the height `z` (kg/s) by a fire of `q` W (Zukoski 1981).
fn plume(q: f64, z: f64) -> f64 {
    0.21 * RHO * (G * z).sqrt() * z * z * (q / (RHO * CP * T0 * (G * z).sqrt() * z * z)).cbrt()
}

/// State of the room: smoke mass (kg), smoke heat above the outside air (J), soot (kg),
/// heat given off by the fire, lost to the walls and out of the door (J).
fn burn(alpha: f64, width: f64, soot: f64, seconds: usize) -> Vec<(f64, [f64; 6])> {
    let hot = move |y: &[f64; 6]| {
        let t = T0 + y[1] / (CP * y[0].max(1e-3));
        // Bottom of the smoke layer from its volume.
        let deep = (y[0] * t / (RHO * T0) / FLOOR).min(HEIGHT - 0.1);
        (t, HEIGHT - deep)
    };
    solve(
        [1e-3, 0.0, 0.0, 0.0, 0.0, 0.0],
        1.0,
        seconds,
        move |t, y| {
            let q = (alpha * t * t).min(3.0e6);
            let (temp, z) = hot(y);
            let drawn = plume(0.7 * q.max(1.0), z.max(0.1));
            // Smoke leaves through the part of the door above the bottom of the layer.
            let open = (DOOR - z).max(0.0);
            let rho = RHO * T0 / temp;
            let out = 2.0 / 3.0
                * 0.7
                * width
                * rho
                * (2.0 * G * (temp - T0) / T0 * temp / T0).max(0.0).sqrt()
                * open.powf(1.5)
                * (T0 / temp).sqrt();
            let wall = 30.0 * (FLOOR + 14.0 * (HEIGHT - z)) * (temp - T0);
            let share = out / y[0].max(1e-3);
            [
                drawn - out,
                0.7 * q - wall - share * y[1],
                soot * q / 2.0e7 - share * y[2],
                q,
                wall,
                share * y[1],
            ]
        },
    )
}

/// Temperature of the smoke and height of its lower edge.
fn layer(y: &[f64; 6]) -> (f64, f64) {
    let t = T0 + y[1] / (CP * y[0].max(1e-3));
    (
        t,
        HEIGHT - (y[0] * t / (RHO * T0) / FLOOR).min(HEIGHT - 0.1),
    )
}

fn room(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-12-021"];
    const S: &[&str] = &["PH-12-034"];
    let alpha = p.si_value("chem.room_fire.fire_growth")?;
    let width = p.si_value("chem.room_fire.door_width")?;
    let soot = p.si_value("chem.room_fire.soot_yield")?;
    let path = burn(alpha, width, soot, 900);
    // Flashover: heat on the floor reaches 20 kW/m^2.
    let floor = |t: f64| SIGMA * (t.powi(4) - T0.powi(4));
    let when = |p: &[(f64, [f64; 6])]| {
        p.iter()
            .find(|s| floor(layer(&s.1).0) > 2.0e4)
            .map_or(900.0, |s| s.0)
    };
    let test = burn(12.0, 0.9, 0.02, 900);
    let stop = when(&test);
    let fire_then = 12.0 * stop * stop;
    // Thomas (1981): fire that takes a room to flashover, from its walls and its door.
    let opening = 0.9 * DOOR * DOOR.sqrt();
    let walls = 2.0 * FLOOR + 14.0 * HEIGHT - 0.9 * DOOR;
    let thomas = 7.8e3 * walls + 3.78e5 * opening;
    let last = test[900].1;
    // Picture two minutes into the fire: soot takes light away on the 3 m to a white wall.
    let now = path[120].1;
    let (temp, edge) = layer(&now);
    let deep = HEIGHT - edge;
    let dark = 8.7e3 * now[2] / (FLOOR * deep);
    let (w, h) = (192, 128);
    let lamp = xyz_of(|nm| planck(nm, 3000.0));
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        let z = y * HEIGHT;
        let door = (0.62..0.85).contains(&x) && z < DOOR;
        let wall = if door { 0.25 } else { 0.75 };
        let left = if z > edge { (-3.0 * dark).exp() } else { 1.0 };
        // Light scattered back by the smoke itself is a tenth of what it takes away.
        lamp.map(|c| c * (wall * left + 0.1 * (1.0 - left)))
    });
    let picture = LabImage::from_xyz_balanced(
        "smoke_layer",
        "火災の始まりから 2 分後の部屋（電灯の光）。天井の下にたまった煙の層と戸口",
        w,
        h,
        &xyz,
        lamp,
    )?;
    let low = luminance(picture.pixels[(h - 2) * w + 10]);
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "smoke_temperature",
                "time (s)",
                "smoke temperature (C)",
                (1.0, 900.0, 100),
                |t| layer(&path[t as usize].1).0 - 273.15,
            ),
            curve(
                "clear_height",
                "time (s)",
                "lower edge of the smoke (m)",
                (1.0, 900.0, 100),
                |t| layer(&path[t as usize].1).1,
            ),
            curve(
                "visibility",
                "time (s)",
                "how far a lit sign is seen in the smoke (m)",
                (20.0, 900.0, 80),
                |t| {
                    let y = path[t as usize].1;
                    let k = 8.7e3 * y[2] / (FLOOR * (HEIGHT - layer(&y).1));
                    (8.0 / k.max(1e-9)).min(100.0)
                },
            ),
        ],
        checks: vec![
            invariant(
                "heat of the fire minus heat in smoke, walls, door and radiation (kJ)",
                S,
                "energy balance: 30 % of the fire goes straight to the room as radiation",
                (0.7 * last[3] - last[1] - last[4] - last[5]) * 1e-3,
                0.0,
                1e-6,
            ),
            analytic(
                "heat on the floor under smoke of 500 C (kW/m^2)",
                F,
                "sigma T^4 = 20.3 less what the cool floor sends back",
                floor(773.15) * 1e-3,
                20.26 - 0.42,
                2e-3,
            ),
            measured(
                "fire at flashover over the correlation of Thomas (1)",
                F,
                "Thomas (1981); the correlation scatters by a factor of about 1.5",
                fire_then / thomas,
                1.0,
                0.5,
            ),
            measured(
                "air drawn by a 1 MW fire up to 2 m (kg/s)",
                S,
                "another fit to such plumes: 0.071 Q^(1/3) z^(5/3) with Q in kW (Heskestad 1984)",
                plume(1.0e6, 2.0),
                0.071 * 10.0 * 2.0_f64.powf(5.0 / 3.0),
                0.2,
            ),
            converged(
                "luminance of the wall below the smoke (1)",
                S,
                "read back from the picture: 0.75",
                low,
                0.75,
                0.01,
            ),
            invariant(
                "smoke in the picture is warmer than the air (1)",
                S,
                "a layer only forms while it is lighter",
                f64::from(u8::from(temp > T0 + 1.0)),
                1.0,
                0.0,
            ),
        ],
        warnings: vec!["箱を 2 つに分けた簡単な模型。避難や防火の設計には使えない".into()],
        ..LabOutput::default()
    })
}

fn backdraught(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-12-022"];
    let hot = p.si_value("chem.room_fire.room_temperature")?;
    // A door is opened: cool air runs in along the floor as a gravity current.
    let current = |hot: f64| {
        let light = 1.0 - T0 / hot;
        0.44 * (G * light * HEIGHT).sqrt()
    };
    // Exchange through the door: in below, out above the height of equal pressure.
    let flows = |n: f64, hot: f64| {
        let rho = RHO * T0 / hot;
        let half = |depth: f64, rho_flow: f64| {
            integrate(0.0, depth, 4000, |z| {
                0.7 * 0.9 * (2.0 * rho_flow * (RHO - rho) * G * z).sqrt()
            })
        };
        (half(n, RHO), half(DOOR - n, rho))
    };
    let level = |hot: f64| {
        let (mut lo, mut hi) = (0.0, DOOR);
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            let (air, gas) = flows(mid, hot);
            if air < gas {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    // Oxygen share while the air spreads: an even mix of fresh air and room gas (8 % left).
    let mass = RHO * T0 / hot * FLOOR * HEIGHT;
    let air = flows(level(hot), hot).0;
    let mixing = solve([0.08], 0.05, 1200, move |_, y| [air / mass * (0.23 - y[0])]);
    let first = mixing
        .iter()
        .find(|s| s.1[0] > 0.13)
        .map_or(f64::NAN, |s| s.0);
    Ok(LabOutput {
        series: vec![
            path_curve(
                "oxygen",
                "time after the door opens (s)",
                "oxygen in the room (mass share)",
                &mixing,
                0,
            ),
            curve(
                "air_front",
                "temperature of the room (K)",
                "speed of the air along the floor (m/s)",
                (0.6 * hot, 1.3 * hot, 30),
                current,
            ),
        ],
        checks: vec![
            converged(
                "height of equal pressure in the door (m)",
                T,
                "H / (1 + (rho_air / rho_gas)^(1/3))",
                level(700.0),
                DOOR / (1.0 + (700.0 / T0).cbrt()),
                1e-4,
            ),
            invariant(
                "air in minus gas out through the door (kg/s)",
                T,
                "mass balance while the pressure stays the same",
                {
                    let (a, b) = flows(level(hot), hot);
                    a - b
                },
                0.0,
                1e-6,
            ),
            measured(
                "time for the air to reach the back wall 4 m away (s)",
                T,
                "a few seconds: the delay before the flames, seen in room tests (Fleischmann 1994, unverified)",
                4.0 / current(700.0),
                2.5,
                1.5,
            ),
            invariant(
                "time until the room can burn again is after the door opens (1)",
                T,
                "the oxygen limit of about 13 % is crossed once",
                f64::from(u8::from(first > 0.0)),
                1.0,
                0.0,
            ),
        ],
        warnings: vec![
            "消火や救助の判断には使えない。バックドラフトの危険を理解するための模型".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "chem.room_fire",
            title: "煙層の形成とフラッシュオーバー",
            terms: &["PH-12-021", "PH-12-034"],
            params: &[
                "chem.room_fire.fire_growth",
                "chem.room_fire.door_width",
                "chem.room_fire.soot_yield",
            ],
            run: room,
        },
        Lab {
            id: "chem.backdraught",
            title: "バックドラフト",
            terms: &["PH-12-022"],
            params: &["chem.room_fire.room_temperature"],
            run: backdraught,
        },
    ]
}
