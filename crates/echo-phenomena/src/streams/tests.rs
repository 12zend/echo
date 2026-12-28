use super::ketchup::Heap;
use super::pane::{Drop, Shower, Wetting, film};
use super::ridges::{fog, swelling};
use super::tea::{carried, slowing, spin};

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

/// `β = 3 w / (2 ρ r)` for drops much larger than the waves of light; fog of 0.12 g/m³ hides things after
/// `3.912 / β` = 130 m. Haze of 93 % humidity scatters about three times as much as dry air.
#[test]
fn fog_hides_and_humid_air_dims() {
    let beta = fog(1.2e-4, 6e-6).unwrap();
    assert!((beta / (1.5 * 1.2e-4 / (1000.0 * 6e-6)) - 1.0).abs() < 1e-9);
    assert!((3.912 / beta - 130.4).abs() < 0.1);
    assert!((swelling(0.40) - 1.0).abs() < 1e-12);
    assert!((swelling(0.93) - 2.928).abs() < 1e-3);
}

/// Water that turns as a whole stops by the flow in the thin layer at the bottom, not by viscosity through its
/// depth: `H / √(ν Ω)` is some ten seconds, `H² / ν` more than an hour. Leaves near the edge reach the middle.
#[test]
fn stirred_tea_brings_its_leaves_together() {
    let start = 10.0;
    let ekman = 0.046 / (4.13e-7f64 * start).sqrt();
    assert!((spin(start, slowing(start)) / start - 0.25).abs() < 1e-12);
    assert!((1.0..4.0).contains(&(slowing(start) / ekman)));
    assert!(slowing(start) < 0.02 * 0.046 * 0.046 / 4.13e-7);
    let (edge, inner) = (
        carried(0.022, start, 45.0, 3e-4, 9.81),
        carried(0.010, start, 45.0, 3e-4, 9.81),
    );
    assert!(edge < 0.004 && inner <= edge, "{edge} {inner}");
    // Without stirring they stay.
    assert_eq!(carried(0.022, 0.0, 45.0, 3e-4, 9.81), 0.022);
}

/// A heap that has come to rest on its yield stress has the profile `h² = 2 c (R − r)`, `c = τ / ρ g`, so the
/// volume is `(8 π / 15) √(2 c) R^(5/2)` (Coussot, Proust & Ancey 1996, by hand here).
#[test]
fn a_paste_rests_on_its_yield_stress() {
    let c = 28.0 / (1140.0 * 9.81);
    let mut heap = Heap::new(80, 0.12);
    for i in 0..heap.h.len() {
        let (x, z) = heap.place(i);
        if x.hypot(z) < 0.018 {
            heap.h[i] = 0.030;
        }
    }
    let before = heap.volume();
    heap.settle(c, 0, 12_000);
    assert!((heap.volume() / before - 1.0).abs() < 1e-9);
    let radius = (before * 15.0 / (8.0 * std::f64::consts::PI * (2.0 * c).sqrt())).powf(0.4);
    let area = heap.h.iter().filter(|h| **h > 2e-4).count() as f64 * heap.cell * heap.cell;
    let found = (area / std::f64::consts::PI).sqrt();
    assert!((found / radius - 1.0).abs() < 0.08, "{found} {radius}");
    let top = heap.h.iter().copied().fold(0.0, f64::max);
    assert!(
        (top / (2.0 * c * radius).sqrt() - 1.0).abs() < 0.12,
        "{top}"
    );
}
