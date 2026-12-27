//! Main quantities of the entries against values from elsewhere: exact solutions, conservation, literature.

use std::f64::consts::PI;

use super::crowds::{crossing, cruise, drivers, lanes, ring, upwash};
use super::flowers::{delivered, drift, visits};
use super::grains::{RicePile, soak};
use super::growth::{Flake, Rule, grown, neighbours, parted, raft};
use super::life::{budding, chlorophyll, lake, plot, rotted};
use super::soft::{diffusivity, heap, mobility, setting_time, wander};
use super::swinging::{agreement, double_swing, metronome_swing};
use crate::shapes::v;

fn mean(x: impl IntoIterator<Item = f64>) -> f64 {
    let (n, s) = x.into_iter().fold((0.0, 0.0), |(n, s), x| (n + 1.0, s + x));
    s / n
}

#[test]
fn double_pendulum_keeps_its_energy_and_small_differences_grow() {
    let k = 60.0;
    // Energy over m l², equal masses.
    let energy = |s: &[f64; 4]| {
        let [a, b, p, q] = *s;
        p * p + 0.5 * q * q + p * q * (a - b).cos() - k * (2.0 * a.cos() + b.cos())
    };
    let one = double_swing(k, [2.2, 2.4], 0.004, 12.0);
    let e = energy(&one[0]);
    for s in &one {
        assert!((energy(s) - e).abs() < 1e-3 * k, "{} {e}", energy(s));
    }
    let two = double_swing(k, [2.2 + 1e-6, 2.4], 0.004, 12.0);
    let last = one.len() - 1;
    assert!((one[last][0] - two[last][0]).hypot(one[last][1] - two[last][1]) > 1e-3);
    // Small swings stay small differences: the slow mode has ω² = k (2 − √2).
    let slow = (k * (2.0 - 2f64.sqrt())).sqrt();
    let calm = double_swing(k, [0.01, 0.01 * 2f64.sqrt()], 0.004, 2.0);
    for (i, s) in calm.iter().enumerate() {
        let exact = 0.01 * (slow * 0.004 * i as f64).cos();
        assert!((s[0] - exact).abs() < 2e-5);
    }
}

#[test]
fn metronomes_agree_only_on_a_board_that_rolls() {
    let start = [0.3, 1.9, 3.4, 4.4, 5.6];
    let detune = [0.0, 5e-4, -4e-4, 2e-4, -5e-4];
    let run = |beta: f64| {
        agreement(&metronome_swing(
            &start,
            &detune,
            (0.010, beta, 0.39),
            1500.0,
        ))
    };
    let before = agreement(&metronome_swing(&start, &detune, (0.010, 0.011, 0.39), 0.0));
    assert!(before < 0.5, "{before}");
    assert!(run(0.011) > 0.95, "{}", run(0.011));
    assert!(run(0.0) < 0.9, "{}", run(0.0));
}

#[test]
fn rice_leaves_as_fast_as_it_comes_in_avalanches_of_all_sizes() {
    let long = 32;
    let mut p = RicePile::new(long, 3);
    for _ in 0..4 * long * long {
        p.add();
    }
    let lost = p.lost;
    let n = 20_000;
    let mut sizes: Vec<f64> = (0..n).map(|_| f64::from(p.add())).collect();
    assert!((f64::from(p.lost - lost) / f64::from(n) - 1.0).abs() < 0.02);
    // Each unit goes down through all places on its way: the mean size is the length of the pile.
    assert!((mean(sizes.iter().copied()) / long as f64 - 1.0).abs() < 0.05);
    sizes.sort_by(f64::total_cmp);
    assert!(sizes[sizes.len() - 1] > 20.0 * sizes[sizes.len() / 2].max(1.0));
    // Mean slope of the Oslo model, 1.73 (Christensen et al. 1996).
    let slope = f64::from(p.height[0]) / long as f64;
    assert!((1.5..1.9).contains(&slope), "{slope}");
}

#[test]
fn water_finds_its_way_through_above_one_half() {
    let through = |p: f64| {
        mean((0..24).map(|s| {
            let (n, m) = (60, 60);
            let (_, when) = soak((n, m), p, s);
            if when[n * (m - 1)..].iter().any(Option::is_some) {
                1.0
            } else {
                0.0
            }
        }))
    };
    assert!(through(0.42) < 0.1);
    assert!(through(0.58) > 0.9);
}

#[test]
fn snow_crystal_has_six_equal_arms_and_loses_no_water() {
    let rule = Rule {
        vapour: 0.5,
        beta: 1.4,
        alpha: 0.08,
        theta: 0.025,
        kappa: 0.003,
        mu: 0.07,
        gamma: 0.00005,
    };
    let (f, _) = grown(&rule, 60, 30);
    let at = |i: i32, j: i32| f.mass[(j + f.radius) as usize * f.wide + (i + f.radius) as usize];
    for (i, j) in [(10, 0), (20, 0), (12, 5), (15, 2)] {
        // A turn by 60° takes (i, j) to (−j, i + j).
        assert!((at(i, j) - at(-j, i + j)).abs() < 1e-9);
        assert!((at(i, j) - at(-i, -j)).abs() < 1e-9);
    }
    // Before the vapour from the rim matters, the total is what was there.
    let mut f = Flake::new(60, rule.vapour);
    let start = f.total();
    for _ in 0..60 {
        f.step(&rule);
    }
    assert!(
        (f.total() / start - 1.0).abs() < 1e-3,
        "{} {start}",
        f.total()
    );
}

#[test]
fn liquids_part_without_loss_and_grow_coarser() {
    let n = 96;
    let walls = |f: &[f64]| {
        (0..n * n)
            .filter(|&i| (f[i] > 0.0) != (f[(i / n) * n + (i + 1) % n] > 0.0))
            .count()
    };
    let (a, b) = (
        parted(n, -0.2, 60.0, 1).unwrap(),
        parted(n, -0.2, 600.0, 1).unwrap(),
    );
    let start = parted(n, -0.2, 0.0, 1).unwrap();
    for f in [&a, &b] {
        assert!((mean(f.iter().copied()) - mean(start.iter().copied())).abs() < 1e-9);
    }
    assert!(walls(&b) * 3 < walls(&a) * 2, "{} {}", walls(&a), walls(&b));
    assert!(b.iter().fold(0.0f64, |m, x| m.max(x.abs())) < 1.3);
}

#[test]
fn bubbles_of_one_grain_have_six_neighbours_and_borders_have_defects() {
    let share = |grains: usize| {
        let n = neighbours(&raft(13.0, grains, 0.0, 2), 9.0);
        n.iter().filter(|&&k| k == 6).count() as f64 / n.len() as f64
    };
    assert!(share(1) > 0.97, "{}", share(1));
    let many = share(5);
    assert!((0.5..0.97).contains(&many), "{many}");
}

#[test]
fn jam_appears_on_the_crowded_ring_only() {
    let speeds = |n: usize| {
        let r = ring(n, 230.0, drivers(1.0), 300.0).unwrap();
        r.iter()
            .map(|c| c.1)
            .fold((f64::INFINITY, 0.0f64), |(a, b), u| (a.min(u), b.max(u)))
    };
    let (slow, fast) = speeds(22);
    assert!(slow < 1.0 && fast > 4.0, "{slow} {fast}");
    // The jam runs against the traffic. The experiment has some 20 km/h (Sugiyama et al. 2008); this model of
    // the driver is slower to start again and stays within a factor of two and a bit.
    let middle = |time: f64| {
        let r = ring(22, 230.0, drivers(1.0), time).unwrap();
        let (x, y) = r.iter().fold((0.0, 0.0), |(x, y), c| {
            let (s, k) = (2.0 * PI * c.0 / 230.0).sin_cos();
            let w = (3.0 - c.1).max(0.0);
            (x + w * k, y + w * s)
        });
        f64::atan2(y, x) * 230.0 / (2.0 * PI)
    };
    let back = ((middle(320.0) - middle(300.0) + 115.0).rem_euclid(230.0) - 115.0) / 20.0 * 3.6;
    assert!((-28.0..-9.0).contains(&back), "{back}");
    let (slow, fast) = speeds(8);
    assert!(fast - slow < 0.2, "{slow} {fast}");
}

#[test]
fn people_who_cross_form_lanes_and_do_not_overlap() {
    let w = crossing(150, 13.0, 9.0, 7.0, 1);
    assert_eq!(w.len(), 150);
    // Against people who would walk through each other: the same start, each at the own pace.
    let (mut real, mut ghosts) = (0.0, 0.0);
    for seed in 0..12 {
        real += lanes(&crossing(150, 13.0, 9.0, 8.0, seed), 13.0) / 12.0;
        let mut g = crossing(150, 13.0, 9.0, 0.0, seed);
        for p in &mut g {
            p.at[0] += p.way * p.pace * 8.0;
        }
        ghosts += lanes(&g, 13.0) / 12.0;
    }
    println!("lanes {real} {ghosts}");
    assert!(real > ghosts + 0.1, "{real} {ghosts}");
    // Shoulders are half a metre: nobody stands in another.
    let near = w.iter().enumerate().flat_map(|(i, p)| {
        w[..i]
            .iter()
            .map(move |q| (p.at[0] - q.at[0]).hypot(p.at[1] - q.at[1]))
    });
    let near = near.fold(f64::INFINITY, f64::min);
    assert!(near > 0.25, "{near}");
    // Free walkers go at their own pace.
    let one = crossing(1, 13.0, 9.0, 8.0, 1);
    assert!((one[0].speed[0].abs() - one[0].pace).abs() < 0.02);
}

#[test]
fn goose_gains_most_beside_the_wing_in_front() {
    let best = (0..200)
        .map(|i| 0.01 * f64::from(i))
        .max_by(|a, b| upwash(*a, 0.06).total_cmp(&upwash(*b, 0.06)))
        .unwrap();
    // Lissaman & Shollenberger 1970, Hummel 1983: wing tips a little overlapping, (1 + π/4)/2 ≈ 0.89 spans.
    assert!((best - 0.89).abs() < 0.08, "{best}");
    assert!(upwash(0.0, 0.06) < 0.0);
    // Geese fly at 15 to 20 m/s on their way.
    let u = cruise(3.6, 1.5, 9.81);
    assert!((13.0..24.0).contains(&u), "{u}");
}

#[test]
fn rich_lakes_turn_green() {
    // Carlson (1977), Limnol. Oceanogr. 22, 361: the trophic state from chlorophyll, 9.81 ln c + 30.6, and
    // from phosphorus, 14.42 ln P + 4.15, are the same.
    for tp in [20.0f64, 50.0, 100.0] {
        let carlson = ((14.42 * tp.ln() + 4.15 - 30.6) / 9.81).exp();
        let c = chlorophyll(tp, 1e3, 0.5);
        assert!((c / carlson - 1.0).abs() < 0.25, "{tp} {c} {carlson}");
    }
    let green = |c: f64| lake(c, 550.0) / lake(c, 450.0);
    assert!(
        green(0.1) < 1.0 && green(60.0) > 2.0,
        "{} {}",
        green(0.1),
        green(60.0)
    );
}

#[test]
fn grass_gives_way_to_shrubs_and_trees() {
    let come = [0.5, 6.0, 20.0];
    let (a, b, c) = (plot(5.0, come), plot(25.0, come), plot(120.0, come));
    assert!(a[0] > 0.9 && a[1] == 0.0);
    assert!(b[1] > b[0]);
    // Alone at the end: the tallest takes the light.
    assert!(c[2] > 0.95 && c[0] < 0.05 && c[1] < 0.05, "{c:?}");
}

#[test]
fn log_decays_by_halves_and_twice_as_fast_in_the_warm() {
    let half = 2f64.ln() / 0.035;
    assert!((rotted(half, 0.035, 288.15).0 - 0.5).abs() < 1e-12);
    assert!((rotted(0.5 * half, 0.035, 298.15).0 - 0.5).abs() < 1e-12);
    // Humus against a sum by steps.
    let (mut left, mut humus, dt) = (1.0, 0.0, 1e-3);
    for _ in 0..30_000 {
        let d = 0.035 * left * dt;
        left -= d;
        humus += 0.15 * d - 0.02 * humus * dt;
    }
    assert!((rotted(30.0, 0.035, 288.15).1 - humus).abs() < 1e-5);
}

#[test]
fn duckweed_doubles_at_first_and_fills_the_basin() {
    let n = |days: f64| budding(60, days, 0.33, 0.29, 0.0052, 1).len() as f64;
    let early = n(4.0) / 60.0;
    assert!(
        (early / (1.0 + 0.033f64).powi(40) - 1.0).abs() < 0.15,
        "{early}"
    );
    // Room for one frond: a hexagon of the width 0.72 of the length at the least.
    let most = PI * 0.29f64.powi(2) / (0.75f64.sqrt() * (0.72 * 0.0052f64).powi(2));
    let (late, later) = (n(40.0), n(44.0));
    assert!(late < most && late > 0.5 * most, "{late} {most}");
    assert!(later / late < 1.05);
}

#[test]
fn seeds_go_as_far_as_the_wind_carries_them_while_they_fall() {
    let none = |_: u32| 0.0;
    // Without wind they fall straight.
    let p = drift(v(0.0, 0.3, 0.0), 0.5, 0.0, 0.0, 0.3, &none);
    assert!(p.x.abs() < 1e-12 && (p.y - 0.15).abs() < 1e-9);
    // Twice as heavy to fall, about half as far.
    let far = |fall: f64| {
        mean((0..60).map(|i| {
            drift(
                v(0.0, 0.3, 0.0),
                60.0,
                0.37 * f64::from(i),
                2.0,
                fall,
                &none,
            )
            .x
        }))
    };
    let ratio = far(0.3) / far(0.6);
    assert!((1.6..2.9).contains(&ratio), "{ratio}");
}

#[test]
fn faithful_bees_bring_pollen_of_the_same_kind() {
    let same = |c: f64| {
        let k = visits(40_000, c, 1);
        k.windows(2).filter(|w| w[0] == w[1]).count() as f64 / 39_999.0
    };
    // c + (1 − c)/2 as in the lab.
    assert!((same(0.9) - 0.95).abs() < 0.01);
    assert!((same(0.2) - 0.6).abs() < 0.015);
    let d = delivered(&vec![0; 200], 200);
    assert!((d[0] - 1.0).abs() < 1e-9 && d[1] == 0.0);
}

#[test]
fn milk_sets_within_the_time_of_cheese_makers() {
    let t = |share: f64, slower: f64| setting_time(share, 100e-9, 305.15, slower).unwrap();
    assert!(
        (400.0..2400.0).contains(&t(0.10, 600.0)),
        "{}",
        t(0.10, 600.0)
    );
    // Clusters counted by size, each pair joining at 8 k T / (3 μ W): when the milk sets, the volume that they
    // take up, `Σ n_i i^(3/2.1)` micelles, is of the order of the whole.
    let (share, slower) = (0.10, 600.0);
    let single = 4.0 / 3.0 * PI * 100e-9f64.powi(3);
    let rate = 8.0 * 1.380_649e-23 * 305.15 / (3.0 * 0.8e-3 * slower) * share / single;
    let end = t(share, slower) * rate;
    let (mut n, steps) = (vec![0.0f64; 1500], 3000);
    n[0] = 1.0;
    let dt = end / f64::from(steps);
    for _ in 0..steps {
        let all: f64 = n.iter().sum();
        let top = n.iter().rposition(|x| *x > 1e-12).unwrap();
        let old = n.clone();
        for k in 0..n.len().min(2 * top + 2) {
            let made: f64 = (0..k).map(|i| old[i] * old[k - 1 - i]).sum();
            n[k] += dt * (0.5 * made - old[k] * all);
        }
    }
    let full: f64 = share
        * n.iter()
            .enumerate()
            .map(|(i, x)| x * ((i + 1) as f64).powf(3.0 / 2.1))
            .sum::<f64>();
    assert!((0.7..2.0).contains(&full), "{full}");
    assert!(t(0.15, 600.0) < t(0.10, 600.0));
}

#[test]
fn foam_keeps_its_air_while_bubbles_join() {
    let air = |t: f64| {
        heap(80, 5e-3, 100.0, t, 1)
            .iter()
            .map(|b| b.r.powi(3))
            .sum::<f64>()
    };
    assert!((air(150.0) / air(0.0) - 1.0).abs() < 1e-9);
    let left = heap(80, 5e-3, 100.0, 100.0, 1).len() as f64;
    // e⁻¹ of 80, within three deviations.
    assert!((left - 80.0 / 1f64.exp()).abs() < 13.0, "{left}");
}

#[test]
fn short_dna_is_faster() {
    let m: Vec<f64> = [0.5, 1.0, 2.0, 5.0, 10.0, 48.0].map(mobility).to_vec();
    assert!(m.windows(2).all(|w| w[0] > w[1]));
    // Nothing in a gel is faster than in free water: 3.7e-8 m²/(V s) (Stellwagen et al. 1997).
    assert!(m[0] < 3.7e-8);
    // From 0.5 to 5 kbp the way goes with the logarithm of the length, as on every ladder.
    let p: Vec<(f64, f64)> = [0.5f64, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]
        .map(|l| (l.ln(), mobility(l) * 1e8))
        .to_vec();
    let (x, y) = (mean(p.iter().map(|a| a.0)), mean(p.iter().map(|a| a.1)));
    let sum = |f: &dyn Fn(f64, f64) -> f64| p.iter().map(|a| f(a.0 - x, a.1 - y)).sum::<f64>();
    let r = sum(&|a, b| a * b) / (sum(&|a, _| a * a) * sum(&|_, b| b * b)).sqrt();
    assert!(r < -0.97, "{r}");
}

#[test]
fn grains_spread_as_einstein_says() {
    let d = diffusivity(0.25e-6, 298.15).unwrap();
    // k T / (6 π η r) with η = 0.89 mPa s.
    let exact = 1.380_649e-23 * 298.15 / (6.0 * PI * 0.89e-3 * 0.25e-6);
    assert!((d / exact - 1.0).abs() < 0.02, "{d} {exact}");
    let square = mean((0..3000).map(|i| {
        let p = wander(i, d, 2.0, 2.0, 1);
        p[0].iter().map(|x| x * x).sum::<f64>()
    }));
    assert!(
        (square / (6.0 * d * 2.0) - 1.0).abs() < 0.06,
        "{}",
        square / (12.0 * d)
    );
}
