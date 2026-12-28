//! The main numbers of the entries against values found in another way.

use std::f64::consts::PI;

use super::*;
use crate::library;

fn cx<'a>(id: &str, given: &[(&str, f64)], time: f64) -> crate::Cx<'a> {
    let p = crate::find(id).unwrap();
    let given: Vec<(String, f64)> = given.iter().map(|g| (g.0.to_string(), g.1)).collect();
    crate::Cx::new(library::params(), p.inputs, &given, time).unwrap()
}

fn near(a: f64, b: f64, share: f64) {
    assert!((a / b - 1.0).abs() < share, "{a} against {b}");
}

/// Integral of `f` from `a` to `b` by the midpoint rule.
fn sum(a: f64, b: f64, n: usize, f: impl Fn(f64) -> f64) -> f64 {
    let h = (b - a) / n as f64;
    (0..n).map(|i| f(a + (i as f64 + 0.5) * h) * h).sum()
}

/// Koistinen & Marburger by hand, and the plates in the picture fill that share.
#[test]
fn plates_fill_their_share() {
    let c = cx("martensite", &[("carbon", 0.8)], 0.0);
    let share = micro::turned(&c, 20.0).unwrap();
    near(
        share,
        1.0 - (-0.011f64 * (539.0 - 338.4 - 20.0)).exp(),
        1e-6,
    );
    let (plate, _) = micro::plates(400, 200.0, 60.0, 0.6, 1);
    let filled = plate.iter().filter(|p| **p > 0).count() as f64 / plate.len() as f64;
    near(filled, 0.6, 0.05);
}

/// Vickers number 1.8544 F/d² (kgf, mm) is three times the yield stress; the hardness has a peak in between.
#[test]
fn marks_follow_the_age() {
    let d = micro::vickers(9.80665, 100.0e6);
    near(1.8544 / (1e3 * d).powi(2) * 9.80665, 300.0, 1e-3);
    let c = cx("aged_marks", &[], 0.0);
    let s = |k: f64| micro::aged(&c, 0.3, k, 36_000.0).unwrap().0;
    let all: Vec<f64> = (0..30).map(|i| s(450.0 + 12.0 * f64::from(i))).collect();
    let top = (0..30).max_by(|&i, &j| all[i].total_cmp(&all[j])).unwrap();
    assert!(
        (3..27).contains(&top) && all[top] > 1.5 * all[29],
        "{all:?}"
    );
}

/// In the band the heat of the work is what the slope of the temperature carries away.
#[test]
fn band_is_in_balance() {
    let w = micro::band_width(40.0, 1000.0, 600.0e6, 1.0e5);
    near(40.0 * 1000.0 / (0.5 * w), 600.0e6 * 1.0e5 * 0.5 * w, 1e-9);
}

/// Order of the speeds that Johnston & Gilman saw: 1e-6 m/s at 7 MPa, 1e-3 at 14.
#[test]
fn lines_slide_at_the_known_speed() {
    let c = cx("etch_pits", &[], 0.0);
    for (mpa, speed) in [(7.0, 1e-6), (14.0, 1e-3)] {
        let v = micro::slid(&c, mpa, 1.0).unwrap();
        assert!((v / speed).ln().abs() < 5f64.ln(), "{v} at {mpa} MPa");
    }
}

/// Far from the contact the gap is that of an undeformed ball, less the approach of the two bodies.
#[test]
fn oil_film_outside_is_the_gap_of_a_ball() {
    let r = contact::rolling(&cx("oil_rings", &[], 0.0)).unwrap();
    let radius = 0.5 * 19.05e-3;
    // Hertz: a³ = 3 F R / 4 E*, with E* of steel on glass 58.7 GPa.
    near(r.contact, (0.75f64 * 30.0 * radius / 5.87e10).cbrt(), 0.01);
    let far = 12.0;
    let gap = r.film(far, 0.0) - r.middle;
    near(
        gap,
        r.contact.powi(2) / radius * (0.5 * far * far - 1.0),
        0.06,
    );
    assert!(r.least < r.middle && r.least > 0.0);
    // The thinnest place of the drawn film is the one of the formula.
    let least = (0..200)
        .flat_map(|i| (0..200).map(move |j| (i, j)))
        .map(|(i, j)| r.film(f64::from(i) * 0.02 - 2.0, f64::from(j) * 0.02 - 2.0))
        .fold(f64::INFINITY, f64::min);
    near(least, r.least, 0.03);
}

/// Long bearing after Sommerfeld, short one after Ocvirk.
#[test]
fn bearing_meets_both_limits() {
    let (radius, gap, eta, u, e) = (0.025, 1.0e-3, 0.1, 2.0, 0.5);
    let n = 144;
    let p = contact::bearing((radius, gap, 2.0), e, eta, u, n);
    let s = contact::bearing((radius, gap, 0.002), e, eta, u, n);
    for i in [20, 40, 55, 100] {
        let (sn, cs) = (2.0 * PI * i as f64 / n as f64).sin_cos();
        let h = 1.0 + e * cs;
        let long = 6.0 * eta * u * radius / (gap * gap) * e * sn * (2.0 + e * cs)
            / ((2.0 + e * e) * h * h);
        // Only differences count: the long solution is known up to a constant.
        near(p[i] - p[0], long, 0.03);
        let short = 3.0 * eta * u * e * sn / (radius * gap * gap * h.powi(3)) * 0.001f64.powi(2);
        near(s[i], short, 0.03);
    }
}

/// The heights of the skin carry the force of the finger: integral over a normal distribution by hand.
#[test]
fn finger_is_carried() {
    let (half, d, share) = contact::pressed(1.5);
    let (sigma, tip, e, density) = (2.0e-6, 2.0e-5f64, 1.0e6, 2.0e9);
    let ridges = 0.5 * PI * half[0] * half[1];
    let phi = |z: f64| (-0.5 * (z / sigma).powi(2)).exp() / (sigma * (2.0 * PI).sqrt());
    let top = 6.0 * sigma;
    let load = sum(d, top, 20_000, |z| (z - d).powf(1.5) * phi(z));
    near(
        4.0 / 3.0 * e * tip.sqrt() * density * ridges * load,
        1.5,
        0.01,
    );
    let area = sum(d, top, 20_000, |z| (z - d) * phi(z));
    near(share, PI * tip * density * area, 0.01);
}

/// The groove of the ball holds the volume of Archard's law; without solid contact there is none.
#[test]
fn track_holds_the_worn_metal() {
    let (share, ratio, w) = contact::track(&cx("wear_track", &[], 0.0)).unwrap();
    assert!(share == 1.0 && ratio < 1.0);
    let r = 0.003f64;
    let half = (0.5 * w / r).asin();
    let section = r * r * (half - half.sin() * half.cos());
    let c = cx("wear_track", &[], 0.0);
    let hard = c.si("continuum.granular_flow.wear_hardness").unwrap();
    let worn = 1.0e-6 * 40.0 * 0.05 * 300.0 * 3600.0 / hard;
    near(section * 2.0 * PI * 0.019, worn, 0.01);
    let fast = cx("wear_track", &[("speed", 10.0), ("viscosity", 1.0)], 0.0);
    let (share, ratio, w) = contact::track(&fast).unwrap();
    assert!(share < 1.0 && ratio > 1.0 && w < 0.01, "{share} {ratio}");
}

/// The pressure under the bolt adds up to its force, and more force holds a wider part still.
#[test]
fn bolt_presses_with_its_force() {
    let (p, far) = contact::clamp(25.0e3, 0.0065, 0.010);
    near(
        sum(0.0065, far, 4000, |r| 2.0 * PI * r * p(r)),
        25.0e3,
        1e-4,
    );
    let at = |kn: f64| {
        contact::sticking(&cx("fretting", &[("clamp", kn)], 0.0), 0.0065, 0.010)
            .unwrap()
            .0
    };
    assert!(at(40.0) > at(25.0) && at(25.0) > 0.0065 && at(1.0) == 0.0065);
}

/// The heat that left the bar is the heat that its metal lost.
#[test]
fn quench_keeps_the_heat() {
    let c = cx("quench", &[], 0.0);
    let (r, end) = (0.0125, 4.0);
    let n = 80;
    let out = sum(0.0, end, n, |t| heat::chilled(&c, r, t).unwrap().1) * 2.0 * PI * r;
    let (t, _) = heat::chilled(&c, r, end).unwrap();
    let m = t.len() - 1;
    let lost: f64 = (0..=m)
        .map(|i| {
            let a = (i as f64 - 0.5).max(0.0) * r / m as f64;
            let b = (i as f64 + 0.5).min(m as f64) * r / m as f64;
            4.7e6 * PI * (b * b - a * a) * (880.0 - t[i])
        })
        .sum();
    near(out, lost, 0.01);
}

/// Bend of an elastic wire goes back to nothing; that of a hard one leaves 1.7 σ / E r (full plastic moment).
#[test]
fn wire_springs_back() {
    assert!(heat::springs_back(4.0e-4, 0.5, 2.0).abs() < 1e-4);
    let (r, k) = (4.0e-4f64, 65.0);
    let sigma = 315.0e6 * 2.29f64.powf(0.54);
    let back = 4.0 / 3.0 * r.powi(3) * sigma / (120.0e9 * 0.25 * PI * r.powi(4));
    near(k - heat::springs_back(r, k, 2.28), back, 0.04);
    let c = cx("copper_coils", &[], 0.0);
    near(heat::softened(&c, 200.0, 60.0).unwrap(), 0.5, 1e-6);
    // The same half after the time that Arrhenius gives at 250 °C.
    let faster = (125.0e3 / 8.314_462_6 * (1.0 / 473.15 - 1.0 / 523.15f64)).exp();
    near(heat::softened(&c, 250.0, 60.0 / faster).unwrap(), 0.5, 1e-4);
}

/// 25 µm of melt freezes to a glass, half a millimetre does not.
#[test]
fn thin_ribbon_is_glass() {
    assert!(heat::wheel_rate(25e-6).unwrap() > heat::GLASSY);
    assert!(heat::wheel_rate(500e-6).unwrap() < heat::GLASSY);
}

/// Path difference through the drop against the sum along the ray; the stress on its section balances.
#[test]
fn drop_is_in_balance() {
    let (r, s) = (5.5e-3, 5.0e8);
    let along = |rho: f64| s * (1.0 - 2.0 * (rho / r).powi(2));
    assert!((sum(0.0, r, 4000, |q| 2.0 * PI * q * along(q)) / (PI * r * r * s)).abs() < 1e-6);
    for y in [0.0, 1.5e-3, 4.0e-3] {
        let l = (r * r - y * y as f64).sqrt();
        let way = 2.7e-12 * sum(-l, l, 4000, |q| along(q.hypot(y)));
        near(cracks::locked_in(r, y, s), way, 1e-4);
    }
}

/// Hydrogen that goes into a thick body follows the error function.
#[test]
fn hydrogen_reaches_by_diffusion() {
    let c = cx("hydrogen_bolt", &[], 0.0);
    let get = |k: &str| c.si(&format!("continuum.fracture_modes.{k}")).unwrap();
    let depth = cracks::brittle_depth(&c, 3.0, 0.0051).unwrap();
    let more = (get("hydrogen_partial_molar_volume") * 900.0e6
        / (8.314_462_6 * get("hydrogen_temperature")))
    .exp();
    let z = depth / (2.0 * (get("hydrogen_diffusivity") * 10_800.0).sqrt());
    let erfc = 1.0 - 2.0 / PI.sqrt() * sum(0.0, z, 2000, |t| (-t * t).exp());
    near(
        erfc * get("hydrogen_surface_concentration") * more,
        get("hydrogen_critical_concentration"),
        0.05,
    );
}

/// On the plateau the crack grows by 1 nm every second; below the threshold it does not.
#[test]
fn salt_water_drives_the_crack() {
    let c = cx("dye_cracks", &[], 0.0);
    let way = cracks::corroded_crack(&c, 2.0).unwrap() - cracks::corroded_crack(&c, 1.0).unwrap();
    near(way, 1.0e-9 * 3.156e7, 0.01);
    let weak = cx("dye_cracks", &[("stress", 100.0)], 0.0);
    near(cracks::corroded_crack(&weak, 5.0).unwrap(), 1.0e-3, 1e-9);
}

/// Coffin & Manson by hand: Δε = α ΔT − 2 σ / E, 2N = (Δε / 2 ε')⁻².
#[test]
fn heat_checks_begin_in_time() {
    let c = cx("heat_checks", &[], 0.0);
    let e = c.si("continuum.fracture_modes.steel_youngs").unwrap();
    let y = c
        .si("continuum.fracture_modes.fatigue_yield_stress")
        .unwrap();
    let range = 12.0e-6 * 480.0 - 2.0 * y / e;
    near(
        cracks::first_checks(&c).unwrap(),
        0.5 * (range / 1.0).powi(-2),
        1e-6,
    );
    let cool = cx("heat_checks", &[("swing", 100.0)], 0.0);
    assert!(cracks::first_checks(&cool).unwrap().is_infinite());
}

/// Balls do not overlap, and a poured heap holds 55 to 65 % of its room.
#[test]
fn beads_are_packed() {
    let rng = echo_core::rng::Rng::new(1, 1);
    let (wide, high) = (11.0, 12.0);
    let balls = powder::packed(wide, high, &rng);
    for (i, a) in balls.iter().enumerate() {
        assert!(balls[..i].iter().all(|b| (*a - *b).norm() > 2.0 - 1e-5));
    }
    // Middles inside of a core away from walls, floor and top.
    let core = balls
        .iter()
        .filter(|p| p.x.hypot(p.z) < 7.0 && p.y > 3.0 && p.y < 9.0)
        .count() as f64;
    let share = core * 4.0 / 3.0 * PI / (PI * 49.0 * 6.0);
    assert!((0.52..0.66).contains(&share), "{share}");
}

/// Frenkel: x² = 3 γ a t / 2 η.
#[test]
fn necks_grow_with_the_root_of_time() {
    let c = cx("sintered_beads", &[], 0.0);
    let a = 6.0e-4;
    near(
        powder::neck(&c, a, 10.0).unwrap(),
        (1.5 * 0.3 * 600.0 / (1.0e7 * a)).sqrt(),
        1e-6,
    );
    near(powder::neck(&c, a, 500.0).unwrap(), 0.3, 1e-9);
}

/// Bond: 12 kWh/t takes a very large rock to 80 % under 100 µm, by the meaning of the work index.
#[test]
fn work_index_means_a_tenth_of_a_millimetre() {
    near(powder::bond_size(43_200.0, 43_200.0, 1.0e6), 1.0e-4, 1e-3);
}

/// Early settlement grows with the root of time, 2 √(T/π) of the last; the last is m σ H.
#[test]
fn ground_sinks_by_terzaghi() {
    let c = cx("risen_well", &[], 0.0);
    let last = 5.0e-7 * 1000.0 * 9.80665 * 12.0 * 18.0;
    near(
        powder::settled(&c, 10.0).unwrap(),
        last * 2.0 * (10.0 / 81.0 / PI).sqrt(),
        0.01,
    );
    near(powder::settled(&c, 1000.0).unwrap(), last, 0.01);
}

/// The sand rises by tan ψ times the shear at the sole, and the water it draws dies away outwards.
#[test]
fn sand_draws_its_water_in() {
    let c = cx("drying_footprint", &[], 0.0);
    near(
        powder::drawn_in(&c, 0.0).unwrap(),
        0.05 * 10f64.to_radians().tan() * 0.10,
        0.02,
    );
    assert!(powder::drawn_in(&c, 0.2).unwrap() < 0.05 * powder::drawn_in(&c, 0.0).unwrap());
}

/// Bridge between equal balls: 2 π R γ cos θ. Dry salt has none.
#[test]
fn damp_salt_stands() {
    let c = cx("caked_salt", &[], 0.0);
    let d = 4.2e-4;
    let force = PI * d * 0.0728 * 0.35f64.cos();
    near(
        powder::stands(&c, d).unwrap(),
        2.0 * 1.65 * force / (d * d) / (0.6 * 2160.0 * 9.80665),
        0.01,
    );
    let dry = cx("caked_salt", &[("humidity", 40.0)], 0.0);
    assert!(powder::stands(&dry, d).unwrap() == 0.0);
}

/// Half of the marks: the share that reacted by hand, and the known strength of good concrete after a month.
#[test]
fn concrete_hardens() {
    let c = cx("hardening_concrete", &[], 0.0);
    near(powder::reacted(&c, 8.0).unwrap(), 1.0 - (-1f64).exp(), 1e-3);
    // Mortar with w/c 0.5 and 75 % reacted: 40 to 100 MPa.
    let s = powder::strength(0.75, 0.5);
    assert!((40.0e6..100.0e6).contains(&s), "{s}");
    assert!(powder::dent(60.0, 0.012, 0.0) > 5.0 * powder::dent(60.0, 0.012, 1.0e5));
}

/// A copy with a place or a turn that is not a number is not drawn and nobody notices.
#[test]
fn every_copy_and_corner_is_finite() {
    use echo_light::integrator::PrimitiveShape;
    let ok = |p: crate::shapes::V| p.x.is_finite() && p.y.is_finite() && p.z.is_finite();
    for p in ENTRIES {
        let times = p
            .duration
            .map_or(vec![0.0], |end| vec![0.0, 0.5 * end, end]);
        for time in times {
            let parts = (p.build)(&cx(p.id, &[], time)).unwrap();
            for q in &parts.primitives {
                match &q.shape {
                    PrimitiveShape::Many(h) => {
                        for c in h.copies() {
                            let turned = c.rotation.mul_vec(crate::shapes::v(1.0, 1.0, 1.0));
                            assert!(ok(c.position) && ok(turned) && c.scale > 0.0, "{}", p.id);
                            // A turn keeps the length.
                            near(turned.norm(), 3f64.sqrt(), 1e-6);
                        }
                    }
                    PrimitiveShape::Mesh(m) => {
                        assert!(m.mesh().vertices.iter().all(|v| ok(*v)), "{}", p.id)
                    }
                    PrimitiveShape::Analytic(_) => {}
                }
            }
        }
    }
}
