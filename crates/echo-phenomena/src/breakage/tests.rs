//! The main numbers of the entries against values found in another way.

use echo_core::units::{Dimensionless, Force, Length, Pressure};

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

fn area(p: &[[f64; 2]]) -> f64 {
    (0..p.len())
        .map(|i| {
            let (a, b) = (p[i], p[(i + 1) % p.len()]);
            0.5 * (a[0] * b[1] - a[1] * b[0])
        })
        .sum()
}

/// A plate has the volume of its outline times its thickness, also with a notch, and is closed.
#[test]
fn plates_are_solid() {
    let p = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [1.0, 0.5], [0.0, 2.0]];
    near(wood::volume(&plate(&p, 0.1)), 0.1 * area(&p), 1e-12);
    let half = clip(&p, [0.0, 0.0], [1.0, 2.0]);
    near(area(&half), 0.5 * area(&p), 1e-12);
}

/// The pieces of a pane fill the pane, and a gentle ball leaves it whole.
#[test]
fn a_window_breaks_into_all_of_itself() {
    let (lo, hi) = ([-0.22, -0.48], [0.30, 0.38]);
    for seed in 0..4 {
        let pieces = glass::star(lo, hi, 14, 0.045, seed);
        let all: f64 = pieces.iter().map(|p| area(&p.0)).sum();
        // The gaps take less than a hundredth.
        near(all, 0.52 * 0.86, 0.015);
        assert!(pieces.iter().all(|p| area(&p.0) > 0.0));
    }
    // Ordinary window glass is designed for some tens of MPa.
    let limit = glass::strength(70e-6).unwrap();
    assert!((3.0e7..8.0e7).contains(&limit), "{limit}");
    assert!(glass::impact_stress(0.145, 0.5, 0.003) < limit);
    assert!(glass::impact_stress(0.145, 18.0, 0.003) > limit);
}

/// Early on a thick plate cools like a half space with a film on its face:
/// `1 − e^(x²) erfc x` with `x = h √(κt)/k`.
#[test]
fn cold_water_pulls_at_hot_glass() {
    let c = cx("thermal_shock", &[], 0.0);
    let course = glass::shock(&c, 0.02, 180.0, 5.0).unwrap();
    let &(t, stress) = course.iter().find(|p| p.0 > 0.45).unwrap();
    let x = 2000.0 * (4.8e-7 * t).sqrt();
    let erfc = 1.0 - 2.0 / std::f64::consts::PI.sqrt() * sum(0.0, x, 2000, |u| (-u * u).exp());
    let face = 1.0 - (x * x).exp() * erfc;
    // The whole plate has lost the heat that went through the face, a small share.
    let lost = sum(0.0, t, 2000, |s| {
        let x = 2000.0 * (4.8e-7 * s).sqrt();
        let e = 1.0
            - 2.0 / std::f64::consts::PI.sqrt() * sum(0.0, x, 200, |u| (-u * u).exp());
        2000.0 * (x * x).exp() * e * 4.8e-7 / 0.02
    });
    let expected = 70.0e9 * 9.0e-6 * 175.0 * (face - lost) / (1.0 - 0.23);
    near(stress, expected, 0.12);
    // Hot tap water does not break a tumbler.
    let most = |hot: f64| {
        let c = glass::shock(&c, 0.008, hot, 5.0).unwrap();
        c.iter().fold(0.0f64, |m, p| m.max(p.1))
    };
    let limit = glass::strength(70e-6).unwrap();
    assert!(most(50.0) < limit && most(180.0) > limit);
}

/// Angles of the cleavage rhombohedron of calcite: 101°55′ on a face, 74°55′ between faces.
#[test]
fn calcite_has_its_angles() {
    let [a, b, c] = glass::rhomb();
    for (p, q) in [(a, b), (b, c), (c, a)] {
        assert!((p.dot(q).acos().to_degrees() - 101.917).abs() < 0.1);
    }
    let (m, n) = (a.cross(b).normalized(), b.cross(c).normalized());
    let between = m.dot(n).acos().to_degrees();
    let between = between.min(180.0 - between);
    assert!((between - 74.917).abs() < 0.01, "{between}");
}

/// Pulling keeps the volume, and the waist has the area `A₀ e^(−ε)`.
#[test]
fn a_neck_keeps_the_volume() {
    let law = echo_continuum::inelastic::necking::PowerLawHardening::new(
        Pressure::new(530e6),
        Dimensionless::new(0.26),
    )
    .unwrap();
    let e = -(0.35f64.ln());
    let shape = metal::pulled(&law, 0.005, 0.025, e);
    near(
        metal::half_volume(&shape),
        std::f64::consts::PI * 0.005 * 0.005 * 0.025,
        0.01,
    );
    near((shape[0].1 / 0.005).powi(2), 0.35, 1e-9);
    // Far from the waist the bar stretched to the load maximum, where strain and exponent agree.
    near(shape.last().unwrap().1, 0.005 * (-0.13f64).exp(), 1e-3);
}

/// Moment of the bent section against the sum of the stress over its height.
#[test]
fn a_spoon_yields_at_its_neck() {
    let (w, t, k, n, e) = (0.0064, 0.0024, 1275e6, 0.45, 193e9);
    let (stays, loaded) = metal::set_bend(2.5, w, t, k, n, e);
    let moment = sum(0.0, 0.5 * t, 20_000, |y| 2.0 * w * k * (loaded * y).powf(n) * y);
    near(moment, 2.5, 1e-3);
    near(loaded - stays, 2.5 * 12.0 / (e * w * t.powi(3)), 1e-9);
    let c = cx("bent_spoon", &[], 0.0);
    let bend = |s: f64| metal::spoon_bend(&c, 0.18, 23.0, s).unwrap().1;
    // The narrow part before the bowl bends most.
    assert!(bend(0.115) > 5.0 * bend(0.05));
}

/// Grains grow with the root of the time once they are far larger than at the start.
#[test]
fn grains_grow_and_twins_are_mirror_images() {
    let c = cx("metal_grains", &[], 0.0);
    let d = |h: f64| metal::grain_size(&c, 1000.0, h).unwrap();
    near(d(96.0) / d(24.0), 2.0, 1e-3);
    assert!((0.5e-3..10e-3).contains(&d(24.0)));
    let axes = [v(1.0, 0.0, 0.0), v(0.0, 1.0, 0.0), v(0.0, 0.0, 1.0)];
    let n = v(1.0, 1.0, 1.0).normalized();
    let twin = metal::mirrored(axes, n);
    // Σ3: turned by 60° about the normal the cube axes meet at 2/3 (and signs).
    for (a, b) in axes.iter().zip(&twin) {
        near(a.dot(*b), 1.0 / 3.0, 1e-12);
        near(b.norm(), 1.0, 1e-12);
    }
}

/// The days until the break against the life integral of the domain crate.
#[test]
fn a_shaft_lasts_as_long_as_the_paris_law_says() {
    use echo_continuum::inelastic::fracture::{ParisCoefficient, edge_crack_k, paris_cycles};
    let marks = metal::beach_marks(1e-3, 0.04, 130e6, 25e3, 60e6).unwrap();
    let last = *marks.last().unwrap();
    let wide = 0.04 / 0.6 * 1.02;
    let y = |a: f64| {
        let k = edge_crack_k(Pressure::new(130e6), Length::new(a), Length::new(wide)).unwrap();
        2.0 / std::f64::consts::PI * k.value() / (130e6 * (std::f64::consts::PI * a).sqrt())
    };
    let life = paris_cycles(
        Length::new(1e-3),
        Length::new(last),
        ParisCoefficient::new(6.9e-12 * 1e-18).unwrap(),
        3.0,
        Pressure::new(130e6),
        y,
        2000,
    )
    .unwrap()
    .value();
    let days = marks.len() as f64 - 1.0;
    assert!((life / 25e3 - days).abs() < 1.1, "{} {days}", life / 25e3);
    // The marks spread as the crack speeds up.
    assert!(marks[2] - marks[1] < marks[marks.len() - 2] - marks[marks.len() - 3]);
}

/// The wire has the temperature of the exponential law and is straightened out at the end.
#[test]
fn a_wire_remembers() {
    let c = cx("shape_memory", &[], 0.0);
    near(
        metal::wire_heat(&c, 4.0).unwrap(),
        90.0 - 70.0 * (-1.0f64).exp(),
        1e-9,
    );
    assert!(metal::wire_heat(&c, 0.0).unwrap() < 45.0);
    assert!(metal::wire_heat(&c, 6.0).unwrap() > 65.0);
}

/// All oxygen that reaches the metals takes two atoms of iron per molecule.
#[test]
fn rust_follows_the_oxygen() {
    let c = cx("corroded_pipe", &[], 0.0);
    let (rate, reach) = metal::galvanic(&c).unwrap();
    let oxygen = 2.0e-9 * 0.25 / 5e-4 * (1.0 + 4.0);
    let most = 2.0 * oxygen * 0.055_845 / 7874.0;
    assert!(rate < most && rate > 0.8 * most, "{rate} {most}");
    // In sea water the attack reaches centimetres, in fresh water millimetres.
    let fresh = metal::galvanic(&cx("corroded_pipe", &[("salt", 50.0)], 0.0)).unwrap().1;
    near(reach / fresh, 10.0, 1e-9);
    assert!((0.005..0.05).contains(&reach));
}

/// Bending energy at the front equals the energy set free, and the strip obeys the balance of moments.
#[test]
fn tape_bends_as_an_elastic_strip() {
    let (f, angle, d) = (160.0, 2.0f64, 1.1e-4);
    let h = 1e-7;
    let phi = |s: f64| sheets::arm(s, f, angle, d);
    assert!(phi(0.0).abs() < 1e-12);
    let k = (phi(h) - phi(0.0)) / h;
    near(0.5 * d * k * k, sheets::released(f, angle), 1e-3);
    let (s, h) = (4e-4, 1e-6);
    let second = (phi(s + h) - 2.0 * phi(s) + phi(s - h)) / (h * h);
    near(d * second, -f * (angle - phi(s)).sin(), 1e-3);
}

/// Tearing office paper takes some tenths of a newton to a few newtons.
#[test]
fn paper_tears_with_a_small_force() {
    let (force, radius) = sheets::tear(8e3, 2e-4, 0.075, 3e9).unwrap();
    assert!((0.2..2.0).contains(&force));
    // The work of the force over the quarter turn against the energy stored in it.
    let d = 3e9 * 2e-4f64.powi(3) / 12.0;
    near(force * radius, 0.5 * d * 0.075 / radius, 1e-9);
}

/// Crumpled paper is not stretched, fits into the hands and keeps folds.
#[test]
fn crumpled_paper_keeps_its_length() {
    let s = sheets::crush(0.297, 0.21, 0.045, 0.12, 1);
    let w = s.nx + 1;
    let long: f64 = (0..s.p.len())
        .filter(|k| k % w < s.nx)
        .map(|k| (s.p[k + 1] - s.p[k]).norm())
        .sum();
    let rest = s.step * (s.nx * (s.p.len() / w)) as f64;
    near(long, rest, 0.03);
    let mid = s.p.iter().fold(v(0.0, 0.0, 0.0), |m, p| m + *p) * (1.0 / s.p.len() as f64);
    let far = s.p.iter().map(|p| (*p - mid).norm()).fold(0.0, f64::max);
    assert!(far < 0.09, "{far}");
}

/// A layer stops where the beam formula of the domain crate gives the toughness.
#[test]
fn layers_part_until_the_glue_holds() {
    let (open, h, e, b) = (0.017, 1.8e-3, 8e9, 0.02);
    let a = sheets::parted(open, h, e, 90.0);
    // Load that opens two arms by `open`: C = 8 a³ / (E b h³).
    let load = open * e * b * h.powi(3) / (8.0 * a.powi(3));
    let g = echo_continuum::fracture_modes::interfaces::dcb_energy_release(
        Force::new(load),
        Length::new(a),
        Pressure::new(e),
        Length::new(b),
        Length::new(h),
    )
    .unwrap();
    near(g.value(), 90.0, 1e-9);
}

/// Far from the pith only the difference between the faces bends a board; a flat-sawn one cups away from
/// the pith.
#[test]
fn boards_cup_away_from_the_pith() {
    let far = wood::cup(0.0, 0.012, 10.0, 0.18, 0.06).unwrap();
    near(far, wood::ALONG * 0.06 / 0.012, 0.01);
    assert!(wood::cup(0.05, 0.012, 10.0, 0.18, 0.0).unwrap().abs() < 1e-3);
    assert!(wood::cup(0.05, 0.012, 0.018, 0.18, 0.0).unwrap() > 0.05);
    assert!(wood::cup(0.05, 0.012, 0.018, -0.18, 0.0).unwrap() < -0.05);
}

/// Merchant: φ = 45° + (α − β)/2, and the chip is thicker than the cut.
#[test]
fn chips_are_thicker_than_the_cut() {
    let c = cx("chips", &[], 0.0);
    let (phi, thick) = wood::chip(&c, 2.5e-4, 10f64.to_radians()).unwrap();
    near(phi.to_degrees(), 45.0 + 0.5 * (10.0 - 26.565), 1e-4);
    near(
        thick,
        2.5e-4 * (phi - 10f64.to_radians()).cos() / phi.sin(),
        1e-9,
    );
}

/// The pieces weigh as much as the brick, and half of the mass is below the median of the law.
#[test]
fn pieces_add_up_to_the_brick() {
    let whole = 0.21 * 0.10 * 0.065;
    let list = wood::sizes(whole, 0.026, 2.0, 8e-4).unwrap();
    let mass = |x: f64| 0.5 * x.powi(3);
    let all: f64 = list.iter().map(|&x| mass(x)).sum();
    near(all, whole, 0.03);
    let median = 0.026 * std::f64::consts::LN_2.sqrt();
    let below: f64 = list.iter().filter(|&&x| x < median).map(|&x| mass(x)).sum();
    near(below / all, 0.5, 0.06);
}

/// The hollow holds what the feet took: `K F s / H` per step.
#[test]
fn feet_wear_centimetres_in_centuries() {
    let walks = 900.0 * 365.25 * 400.0;
    let deep = wood::trodden(walks, 0.15, 0.31).unwrap();
    let hollow = sum(-1.0, 1.0, 2000, |x| {
        0.31 * deep * (-0.5 * (x / 0.15f64).powi(2)).exp()
    });
    near(hollow, walks * 2.0e-3 * 700.0 * 0.008 / 1.2e9, 0.03);
    assert!((0.003..0.05).contains(&deep), "{deep}");
}

/// The stretch balances the load, and for a light one Hooke's law with E = 3G holds.
#[test]
fn rubber_stretches_by_its_entropy() {
    let l = soft::stretch(4e5, 4.9, 6.6e-6).unwrap();
    near(4e5 * (l - l.powi(-2)) * 2.0 * 6.6e-6, 4.9, 1e-6);
    let small = soft::stretch(4e5, 0.01, 6.6e-6).unwrap();
    near(small - 1.0, 0.01 / (2.0 * 6.6e-6 * 1.2e6), 0.01);
}

/// Creep of the Maxwell body gives the viscosity Gτ; the strand follows `dλ/dt = λ² ρgZ/3η`.
#[test]
fn putty_flows_like_a_thick_liquid() {
    let eta = soft::creep(1.5e5, 0.3).unwrap();
    near(eta, 4.5e4, 1e-6);
    let (weight, below) = (1100.0 * 9.8, 0.03);
    let (mut l, dt) = (1.0f64, 1e-2);
    for _ in 0..20_000 {
        l += dt * l * l * weight * below / (3.0 * eta);
    }
    near(l, soft::sag(below, 200.0, weight, eta), 0.01);
}

/// Swelling ratio against the dilute limit of the theory, and the course against its two limits.
#[test]
fn gel_drinks_to_its_limit() {
    let c = cx("swollen_gel", &[], 0.0);
    let (ratio, _) = soft::swelling(&c).unwrap();
    // φ^(5/3) (1/2 − χ) = V₁ ν for small φ.
    let phi = (1.8e-5 * 1.3 / 0.05f64).powf(0.6);
    near(ratio, 1.0 / phi, 0.15);
    assert!(soft::swollen(0.0) < 0.01);
    near(
        1.0 - soft::swollen(4.0),
        0.607_927 * (-4.0f64).exp(),
        1e-3,
    );
}

/// Shaken, the large balls come from the bottom to the top.
#[test]
fn large_nuts_rise() {
    let mean = |shakes: usize| {
        let j = grains::shaken((0.0036, 0.0085), 0.036, 500, 0.005, shakes, 1);
        let top = j.p.iter().map(|p| p.y).fold(0.0, f64::max);
        // Nothing overlaps.
        for i in 0..j.p.len() {
            for k in 0..i {
                assert!((j.p[i] - j.p[k]).norm() >= j.r[i] + j.r[k] - 1e-12);
            }
        }
        j.p[..7].iter().map(|p| p.y).sum::<f64>() / 7.0 / top
    };
    assert!(mean(0) < 0.25);
    assert!(mean(60) > 0.75);
}

/// A narrow mouth is blocked by an arch at rest; a wide one lets all through.
#[test]
fn a_narrow_mouth_jams() {
    let d = 0.008;
    let run = |gap: f64| grains::hopper(gap * d, d, 120, 0.5, 9.8, 2.5, 1);
    let narrow = run(2.2);
    let left = narrow.p.iter().filter(|p| p[1] > grains::MOUTH).count();
    assert!(left > 80, "{left}");
    assert!(narrow.fastest(grains::MOUTH) < 1e-3);
    let wide = run(7.0);
    assert!(wide.p.iter().all(|p| p[1] < grains::MOUTH));
}
