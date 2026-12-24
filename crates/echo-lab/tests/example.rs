//! A model lab to copy from: a large-amplitude pendulum.
//!
//! What makes its checks independent: the model integrates the equation of motion, and the
//! expected values come from the elliptic-integral period (another formula, evaluated by the
//! arithmetic-geometric mean) and from energy conservation, which the integrator does not impose.

use echo_lab::verify::verify_labs;
use echo_lab::{Check, Evidence, Lab, LabError, LabOutput, Series};
use echo_params::{ParamSet, Registry};

const PARAMS: &str = r#"
[example.pendulum.length]
label       = "振り子の長さ"
unit        = "m"
default     = 1.0
source      = "実験室の設定（1 m の振り子）"
range       = [0.1, 10.0]
propagation = ["direct"]
terms       = ["PH-03-015"]

[example.pendulum.gravity]
label       = "重力加速度"
unit        = "m s^-2"
default     = 9.80665
source      = "標準重力 g_n（CGPM 1901）"
range       = [1.0, 30.0]
propagation = ["direct"]
terms       = ["PH-03-015"]
"#;

/// θ'' = -(g/l) sin θ with velocity Verlet; returns samples of (t, θ, ω).
fn swing(k: f64, theta0: f64, dt: f64, steps: usize) -> Vec<(f64, f64, f64)> {
    let (mut th, mut w) = (theta0, 0.0);
    let mut out = vec![(0.0, th, w)];
    for i in 1..=steps {
        let half = w - 0.5 * dt * k * th.sin();
        th += dt * half;
        w = half - 0.5 * dt * k * th.sin();
        out.push((i as f64 * dt, th, w));
    }
    out
}

fn pendulum(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-03-015"];
    let l = p.si_value("example.pendulum.length")?;
    let g = p.si_value("example.pendulum.gravity")?;
    let theta0 = 1.5_f64;
    let k = g / l;
    let small = std::f64::consts::TAU / k.sqrt();
    let dt = small / 2000.0;
    let path = swing(k, theta0, dt, 5000);

    // First downward zero crossing is a quarter period.
    let i = path
        .windows(2)
        .position(|w| w[0].1 > 0.0 && w[1].1 <= 0.0)
        .ok_or_else(|| LabError("no zero crossing".into()))?;
    let (a, b) = (path[i], path[i + 1]);
    let period = 4.0 * (a.0 + dt * a.1 / (a.1 - b.1));

    // Exact period: 2π sqrt(l/g) / agm(1, cos(θ0/2)).
    let (mut x, mut y) = (1.0, (0.5 * theta0).cos());
    for _ in 0..8 {
        (x, y) = (0.5 * (x + y), (x * y).sqrt());
    }
    let energy = |s: &(f64, f64, f64)| 0.5 * s.2 * s.2 - k * s.1.cos();
    let drift = path
        .iter()
        .map(|s| (energy(s) - energy(&path[0])).abs())
        .fold(0.0, f64::max);
    Ok(LabOutput {
        series: vec![Series::new(
            "angle",
            "time (s)",
            "angle (rad)",
            path.iter().step_by(20).map(|s| (s.0, s.1)).collect(),
        )],
        checks: vec![
            Check::relative(
                "period (s)",
                TERM,
                (Evidence::Analytic, "2π sqrt(l/g) / agm(1, cos(θ0/2))"),
                period,
                small / x,
                2e-6,
            ),
            Check::absolute(
                "largest energy drift / (g/l)",
                TERM,
                (Evidence::Invariant, "energy is conserved"),
                drift / k,
                0.0,
                1e-5,
            ),
        ],
        ..LabOutput::default()
    })
}

#[test]
fn the_example_follows_the_rules() {
    let registry = Registry::from_toml_strs(&[("example", PARAMS)]).unwrap();
    let lab = Lab {
        id: "example.pendulum",
        title: "大きく振れる振り子",
        terms: &["PH-03-015"],
        params: &["example.pendulum.length", "example.pendulum.gravity"],
        run: pendulum,
    };
    let problems = verify_labs(&[lab], &registry);
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
