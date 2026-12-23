//! 彗星の塵の面密度の試験と画像用の出力（PH-18-040）。
//!
//! 試験用の値：核の軌道は `celestial_tail.rs` と同じ（a = 3 AU、e = 0.6、i = 0.3 rad、近日点は時刻 0）、
//! 太陽の GM = 4π² AU³ yr⁻²。β = 0.3、放出速さ 0.05 AU/yr、粒子半径 1e-3 AU（すべて試験用）。
//! 観測者は軌道面に対して傾いた方向から 40 AU 離れた位置（試験用）。

use echo_core::units::{Length, Time};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::celestial::tail::{Comet, Observer, ScreenGrid, TailSpec, render_surface_density};
use echo_cosmos::kepler::KeplerElements;

const PI: f64 = std::f64::consts::PI;

fn comet() -> Comet {
    Comet {
        gm: GravitationalParameter::from_m3_per_s2(4.0 * PI * PI),
        orbit: KeplerElements {
            semi_major_axis: Length::new(3.0),
            eccentricity: 0.6,
            inclination_rad: 0.3,
            node_rad: 0.5,
            arg_periapsis_rad: 1.0,
            mean_anomaly_epoch_rad: 0.0,
            epoch: Time::new(0.0),
        },
    }
}

fn observer() -> Observer {
    let v = [0.2_f64, -0.4, 0.9];
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let n = [v[0] / l, v[1] / l, v[2] / l];
    Observer {
        position: [40.0 * n[0], 40.0 * n[1], 40.0 * n[2]],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
    }
}

fn spec(t: f64) -> TailSpec {
    TailSpec {
        beta: 0.3,
        particles: 20_000,
        seed: 20261223,
        release_window: [t - 1.0, t],
        speed: 0.05,
        radius: 1e-3,
        steps: 600,
    }
}

fn grid() -> ScreenGrid {
    ScreenGrid {
        u: [-0.1, 0.1],
        v: [-0.1, 0.1],
        width: 200,
        height: 200,
    }
}

#[test]
fn tail_density_is_visible_before_and_after_perihelion() {
    let c = comet();
    let obs = observer();
    let mut maps = Vec::new();
    for t in [-0.8_f64, 0.8] {
        let s = spec(t);
        let d = render_surface_density(&c, &obs, t, &s, &grid()).unwrap();
        let total: f64 = d.values.iter().sum();
        eprintln!(
            "t = {t}: in front {}/{}, inside {}, total surface density {total:e}",
            d.in_front, s.particles, d.inside
        );
        assert!(d.in_front as f64 > 0.99 * s.particles as f64);
        assert!(
            d.inside as f64 > 0.5 * s.particles as f64,
            "inside {}",
            d.inside
        );
        assert!(total > 0.0);
        maps.push(d.values);
    }
    let diff: f64 = maps[0]
        .iter()
        .zip(maps[1].iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    let sum: f64 = maps[0].iter().sum();
    eprintln!(
        "relative difference between before and after: {:.4}",
        diff / sum
    );
    assert!(
        diff / sum > 0.1,
        "before and after look the same: {}",
        diff / sum
    );
}

#[test]
#[ignore = "writes the density grids to target/celestial for the images"]
fn write_tail_density_grids() {
    use std::io::Write;
    let c = comet();
    let obs = observer();
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/celestial");
    std::fs::create_dir_all(dir).unwrap();
    let g = grid();
    for (name, t) in [("tail_before", -0.8_f64), ("tail_after", 0.8)] {
        let d = render_surface_density(&c, &obs, t, &spec(t), &g).unwrap();
        let path = format!("{dir}/{name}.csv");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        for iy in 0..g.height {
            let row: Vec<String> = (0..g.width)
                .map(|ix| format!("{:e}", d.values[iy * g.width + ix]))
                .collect();
            writeln!(f, "{}", row.join(",")).unwrap();
        }
        eprintln!("wrote {path}");
    }
}
