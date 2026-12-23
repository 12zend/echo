//! 画像の材料の出力（PH-18-040、コミットしない）。`target/celestial/` に面密度の格子と目印を書く。
//!
//! 試験用の値は `celestial_tail_density.rs` と同じ。実行：`cargo test -p echo-cosmos --test celestial_tail_images -- --ignored`。

use echo_core::units::{Length, Time};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::celestial::tail::{
    Comet, Observer, ScreenGrid, TailSpec, project, render_surface_density,
};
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

#[test]
#[ignore = "writes images inputs to target/celestial"]
fn write_tail_inputs() {
    use std::io::Write;
    let c = comet();
    let obs = observer();
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/celestial");
    std::fs::create_dir_all(dir).unwrap();
    let g = ScreenGrid {
        u: [-0.13, 0.03],
        v: [-0.08, 0.08],
        width: 400,
        height: 320,
    };
    for (name, t) in [("tail_before", -0.8_f64), ("tail_after", 0.8)] {
        let spec = TailSpec {
            beta: 0.3,
            particles: 400_000,
            seed: 20261223,
            release_window: [t - 1.0, t],
            speed: 0.05,
            radius: 1e-3,
            steps: 600,
        };
        let d = render_surface_density(&c, &obs, t, &spec, &g).unwrap();
        let path = format!("{dir}/{name}.csv");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        for iy in 0..g.height {
            let row: Vec<String> = (0..g.width)
                .map(|ix| format!("{:e}", d.values[iy * g.width + ix]))
                .collect();
            writeln!(f, "{}", row.join(",")).unwrap();
        }
        // 目印：核の画面位置、イオンの尾の向き（太陽から核へ、核から 0.5 AU 先の画面位置）、
        // 塵の平均のずれ（塵の画面位置の平均から核の画面位置を引いたもの）。
        let (rc, _) = c.state(t).unwrap();
        let cu = project(&obs, rc).unwrap().unwrap();
        let rn = (rc[0] * rc[0] + rc[1] * rc[1] + rc[2] * rc[2]).sqrt();
        let ahead = [
            rc[0] + 0.5 * rc[0] / rn,
            rc[1] + 0.5 * rc[1] / rn,
            rc[2] + 0.5 * rc[2] / rn,
        ];
        let iu = project(&obs, ahead).unwrap().unwrap();
        // 塵の平均のずれは、画素の面密度の重心から求める。
        let (mut wsum, mut cu_sum, mut cv_sum) = (0.0, 0.0, 0.0);
        for iy in 0..g.height {
            for ix in 0..g.width {
                let w = d.values[iy * g.width + ix];
                let u = g.u[0] + (ix as f64 + 0.5) * (g.u[1] - g.u[0]) / g.width as f64;
                let v = g.v[0] + (iy as f64 + 0.5) * (g.v[1] - g.v[0]) / g.height as f64;
                wsum += w;
                cu_sum += w * u;
                cv_sum += w * v;
            }
        }
        let sum = [cu_sum / wsum - cu[0], cv_sum / wsum - cu[1]];
        let mut m = std::io::BufWriter::new(
            std::fs::File::create(format!("{dir}/{name}_markers.txt")).unwrap(),
        );
        writeln!(m, "comet_u {} comet_v {}", cu[0], cu[1]).unwrap();
        writeln!(m, "ion_tail_u {} ion_tail_v {}", iu[0], iu[1]).unwrap();
        writeln!(
            m,
            "dust_centroid_offset_u {} dust_centroid_offset_v {}",
            sum[0], sum[1]
        )
        .unwrap();
        eprintln!("wrote {path} and markers");
    }
}
