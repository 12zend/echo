use super::pane::{Drop, Shower, Wetting, film};

fn glass() -> Wetting {
    Wetting {
        advance: 55f64.to_radians().tan(),
        recede: 20f64.to_radians().tan(),
        gravity: 9.80665,
    }
}

/// The shape keeps its volume, and the largest drop that sticks has edges at the two angles: its weight is
/// then what the surface tension of an edge with these slopes can carry, `∮ γ (cos θ) ` for small slopes.
#[test]
fn largest_drop_hangs_by_its_edge() {
    let w = glass();
    let r = w.largest();
    let n = 400;
    let h = 2.0 / f64::from(n);
    let (mut volume, mut below) = (0.0, 0.0);
    for i in 0..n {
        for j in 0..n {
            let (x, s) = (
                h * (f64::from(i) + 0.5) - 1.0,
                h * (f64::from(j) + 0.5) - 1.0,
            );
            if x * x + s * s < 1.0 {
                let a = w.height(r, x, s) * h * h * r * r;
                volume += a;
                below += a * s;
            }
        }
    }
    assert!((w.foot(volume) / r - 1.0).abs() < 0.01);
    assert!(below > 0.0);
    // Slopes of the edge by differences.
    let e = 1e-4;
    let low = w.height(r, 0.0, 1.0 - e) / (e * r);
    let high = w.height(r, 0.0, e - 1.0) / (e * r);
    assert!((low / w.advance - 1.0).abs() < 0.01, "{low}");
    assert!((high / w.recede - 1.0).abs() < 0.01, "{high}");
    // Drops on window glass start to run at a few millimetres.
    assert!((2e-3..5e-3).contains(&r), "{r}");
}

/// Landau-Levich film on a plate drawn out of water at 1 cm/s: some micrometres.
#[test]
fn film_behind_a_drop_is_micrometres_thin() {
    let h = film(0.01, 9.80665);
    // 0.94 · 2.74 mm · (1.55e-4)^(2/3).
    assert!((h / 7.43e-6 - 1.0).abs() < 0.02, "{h}");
    assert!((film(0.08, 9.80665) / h - 4.0).abs() < 1e-9);
}

#[test]
fn the_pane_keeps_its_water() {
    let shower = Shower {
        wet: glass(),
        rate: 700.0,
        slope: 2300.0,
        seed: 3,
    };
    let (drops, came, gone) = shower.after(200.0);
    let left: f64 = drops.iter().map(Drop::water).sum();
    assert!(gone > 0.0);
    assert!(
        ((left + gone) / came - 1.0).abs() < 1e-9,
        "{left} {gone} {came}"
    );
    let largest = drops
        .iter()
        .filter(|d| d.speed <= 0.0)
        .map(|d| shower.wet.foot(d.volume))
        .fold(0.0, f64::max);
    assert!(largest <= shower.wet.largest() * 1.001);
}
