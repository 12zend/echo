//! Labs of T-0445: aurora, locked moons, resonances, rings, comets, a turning black hole, dust
//! between the stars, eclipses, phases and seasons, on the models `tides`, `celestial` and
//! `relativity`.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Quantity as Q;
use echo_lab::color::{planck, xyz_of};
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, fail, integrate, invariant, log_slope, map, measured,
    root,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::GravitationalParameter as Gm;
use crate::celestial::{dust, ring_gap, rings, tail};
use crate::eclipse;
use crate::relativity::{gravity, kerr};
use crate::tides::{cr3bp, evolution, resonance};

const AU: f64 = 1.495_978_707e11;
const SUN: f64 = 1.327_124_4e20;
const DAY: f64 = 86_400.0;

fn sunlight(nm: f64) -> f64 {
    planck(nm, 5772.0)
}

/// Height (km) and density (kg/m^3) of the thin upper air (US Standard Atmosphere 1976, rounded).
const THIN: [(f64, f64); 9] = [
    (90.0, 3.4e-6),
    (100.0, 5.6e-7),
    (110.0, 9.7e-8),
    (120.0, 2.2e-8),
    (150.0, 2.1e-9),
    (200.0, 2.5e-10),
    (250.0, 6.1e-11),
    (300.0, 1.9e-11),
    (400.0, 2.8e-12),
];

fn density(km: f64) -> f64 {
    let k = THIN.partition_point(|r| r.0 < km).clamp(1, 8);
    let (a, b) = (THIN[k - 1], THIN[k]);
    (a.1.ln() + (km - a.0) / (b.0 - a.0) * (b.1 / a.1).ln()).exp()
}

fn aurora(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-18-028"];
    let energy = p.si_value("cosmos.existing_s18_b.electron_energy")? / 1.602_176_634e-16;
    // Air above every kilometre from 90 to 400 km (kg/m^2).
    let above = {
        let mut v = vec![0.0; 311];
        let mut sum = 2.8e-12 * 5.0e4;
        for i in (0..311).rev() {
            sum += density(90.0 + i as f64) * 1.0e3;
            v[i] = sum;
        }
        v
    };
    // Heat left by electrons of `kev`: range and shape after Rees (1963) and Semeter and
    // Kamalabadi (2005), unverified.
    let glow = |kev: f64| -> Vec<f64> {
        let range = 10.0 * (4.3e-7 + 5.36e-6 * kev.powf(1.67));
        above
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let s = m / range;
                let shape = 4.2 * s * (-s * s - s).exp() + 0.48 * (-17.4 * s.powf(1.37)).exp();
                shape * density(90.0 + i as f64) * 1.0e3 / range
            })
            .collect()
    };
    let peak = |kev: f64| {
        let g = glow(kev);
        90.0 + (0..311).max_by(|a, b| g[*a].total_cmp(&g[*b])).unwrap_or(0) as f64
    };
    // Green 557.7 nm lives 0.7 s, red 630 nm two minutes: knocks put the red out lower down.
    let lines = |i: usize, heat: f64| -> [f64; 3] {
        let z = 90.0 + i as f64;
        let hits = density(z) / 4.6e-26 * 8.0e-17;
        let green = heat * 1.0 / (1.0 + 0.7 * hits * 0.01) * (-(95.0 / z).powi(30)).exp();
        let red = heat * 0.35 / (1.0 + 110.0 * hits * 0.4);
        let blue = heat * 0.35;
        [green, red, blue]
    };
    let line = |c: f64| xyz_of(|nm| (-0.5 * ((nm - c) / 1.0).powi(2)).exp() / c);
    let tint = [line(557.7), line(630.0), line(427.8)];
    // Curtain: a folded sheet of rays; where it runs along the line of sight it looks brighter.
    let (w, h) = (256_usize, 192_usize);
    let mut sheet = vec![0.0; w];
    let rng = Rng::new(18_028, 0);
    for k in 0..40_000 {
        let s = f64::from(k) / 40_000.0;
        let x = 0.08 + 0.84 * s + 0.05 * (17.0 * s).sin() + 0.02 * (43.0 * s + 1.0).sin();
        let ray = 0.6 + 0.8 * rng.uniform_f64((s * 180.0) as u32, 0, 0);
        let i = (x * w as f64) as usize;
        if i < w {
            sheet[i] += ray * w as f64 / 40_000.0;
        }
    }
    let heat = glow(energy);
    let known = glow(5.0);
    let top = known.iter().copied().fold(0.0, f64::max);
    let night = xyz_of(|nm| planck(nm, 9000.0));
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        let z = 85.0 + 200.0 * y;
        let dark = night.map(|c| 0.004 * c / night[1]);
        if z < 90.0 {
            return dark;
        }
        let i = (z - 90.0) as usize;
        let l = lines(i, heat[i] / top);
        let b = sheet[((x * w as f64) as usize).min(w - 1)];
        core::array::from_fn(|c| {
            dark[c] + b * (0..3).map(|k| l[k] * tint[k][c]).sum::<f64>() / tint[0][1]
        })
    });
    let share: f64 = known.iter().sum();
    Ok(LabOutput {
        images: vec![LabImage::from_xyz(
            "aurora_curtain",
            "横から見たオーロラのカーテン（高さ 85–285 km）。下が緑、上が赤",
            w,
            h,
            &xyz,
            1.0,
        )?],
        series: vec![
            curve(
                "height_over_energy",
                "log10 of the energy (keV)",
                "brightest height (km)",
                (0.0, energy.log10().max(0.1), 20),
                |e| peak(10.0_f64.powf(e)),
            ),
            Series::new(
                "heat_over_height",
                "height (km)",
                "share of the energy left per km (1)",
                heat.iter()
                    .enumerate()
                    .step_by(3)
                    .map(|(i, g)| (90.0 + i as f64, *g))
                    .collect(),
            ),
        ],
        checks: vec![
            measured(
                "brightest height for electrons of 5 keV (km)",
                T,
                "100-120 km (green arcs, Stoermer's triangulation)",
                peak(5.0),
                113.0,
                8.0,
            ),
            converged(
                "energy left in the air over the energy brought (1)",
                T,
                "the shape function has the area one",
                share,
                1.0,
                0.12,
            ),
            invariant(
                "red over green light at 250 km against 110 km is higher (1)",
                T,
                "the slow red line only shines where the air is thin",
                f64::from(u8::from({
                    let (a, b) = (lines(160, 1.0), lines(20, 1.0));
                    a[1] / a[0] > 20.0 * b[1] / b[0]
                })),
                1.0,
                0.0,
            ),
        ],
        warnings: vec!["発光の割合は未照合の丸めた値。カーテンのひだの形は乱数で決めた例".into()],
        ..LabOutput::default()
    })
}

fn locked(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-18-034"];
    const L: &[&str] = &["PH-18-036"];
    const B: &[&str] = &["PH-18-037"];
    let lag = p.si_value("cosmos.existing_s18_b.time_lag")?;
    let mu = p.si_value("cosmos.existing_s18_b.mass_share")?;
    // The Moon, turning once in ten hours at first, near the young Earth (half of today's way).
    let moon = |lag: f64| evolution::CircularTideSystem {
        planet_gm: Gm::from_m3_per_s2(4.902_8e12),
        companion_gm: Gm::from_m3_per_s2(3.986_004e14),
        planet_radius: Q::new(1.7374e6),
        inertia_factor: 0.393,
        love_k2: 0.024,
        time_lag: Q::new(lag),
    };
    let start = evolution::CircularTideState {
        spin_rad_s: 2.0 * PI / 36_000.0,
        semi_major_axis: Q::new(1.92e8),
    };
    let turn = |lag: f64, years: f64| -> Result<Vec<(f64, f64)>, LabError> {
        let s = moon(lag);
        let mut state = start;
        let dt = years * 3.156e7 / 400.0;
        let mut out = Vec::new();
        for i in 0..=400 {
            let sync = evolution::synchronous_spin(&s, state.semi_major_axis).map_err(fail)?;
            out.push((f64::from(i) * years / 400.0, state.spin_rad_s / sync));
            state = evolution::rk4_step(&s, &state, Q::new(dt)).map_err(fail)?;
        }
        Ok(out)
    };
    let here = turn(lag, 2.0e6)?;
    let test = turn(600.0, 2.0e7)?;
    let whole = evolution::total_angular_momentum(&moon(600.0), &start)
        .map_err(fail)?
        .value();
    let later = evolution::integrate(&moon(600.0), &start, Q::new(1.0e11), 2000).map_err(fail)?;
    let kept = evolution::total_angular_momentum(&moon(600.0), &later)
        .map_err(fail)?
        .value()
        / whole;
    // Resting places next to two bodies that circle each other.
    let points = cr3bp::lagrange_points(mu).map_err(fail)?;
    let earth = cr3bp::lagrange_points(0.012_15).map_err(fail)?;
    let force = |x: f64| {
        let (a, b) = (x + 0.012_15, x - 1.0 + 0.012_15);
        x - (1.0 - 0.012_15) * a / a.abs().powi(3) - 0.012_15 * b / b.abs().powi(3)
    };
    let own = root(0.5, 0.95, force)?;
    let near = |mu: f64, seconds: f64| -> Result<f64, LabError> {
        let p = cr3bp::lagrange_points(mu).map_err(fail)?.l4;
        let start = cr3bp::PhaseState {
            position: [p[0] + 1e-3, p[1], 0.0],
            velocity: [0.0; 3],
        };
        let mut s = start;
        let mut far = 0.0_f64;
        for _ in 0..(seconds / 0.005) as usize {
            s = cr3bp::rk4_step(mu, &s, 0.005).map_err(fail)?;
            far = far.max(f64::hypot(s.position[0] - p[0], s.position[1] - p[1]));
        }
        Ok(far)
    };
    // Third body with two starts a millionth apart: chaos, but one number stays.
    let free = |shift: f64| -> Result<(Vec<cr3bp::PhaseState>, f64), LabError> {
        let mut s = cr3bp::PhaseState {
            position: [0.55 + shift, 0.0, 0.0],
            velocity: [0.0, 0.95, 0.0],
        };
        let first = cr3bp::jacobi_constant(0.012_15, &s).map_err(fail)?;
        let mut out = vec![s];
        for _ in 0..80_000 {
            s = cr3bp::rk4_step(0.012_15, &s, 5e-4).map_err(fail)?;
            out.push(s);
        }
        let last = cr3bp::jacobi_constant(0.012_15, &s).map_err(fail)?;
        Ok((out, last - first))
    };
    let (path, drift) = free(0.0)?;
    let (other, _) = free(1e-6)?;
    let apart = |i: usize| {
        f64::hypot(
            path[i].position[0] - other[i].position[0],
            path[i].position[1] - other[i].position[1],
        )
    };
    let potential = |x: f64, y: f64| {
        let (a, b) = (f64::hypot(x + mu, y), f64::hypot(x - 1.0 + mu, y));
        0.5 * (x * x + y * y) + (1.0 - mu) / a.max(0.05) + mu / b.max(0.02)
    };
    Ok(LabOutput {
        images: vec![map(
            "resting_places",
            "2 つの天体と一緒に回る見方での有効ポテンシャル（1.4–2.2、平均の距離を 1 とする ±1.5）。広がりの切れ目がラグランジュ点",
            (192, 192),
            (1.4, 2.2),
            |x, y| potential(3.0 * (x - 0.5), 3.0 * (y - 0.5)),
        )?],
        series: vec![
            Series::new(
                "spin_over_the_orbit",
                "time (years)",
                "turns of the moon per orbit (1)",
                here,
            ),
            Series::new(
                "path_of_a_third_body",
                "x (1)",
                "y (1)",
                path.iter()
                    .step_by(100)
                    .map(|s| (s.position[0], s.position[1]))
                    .collect(),
            ),
            curve(
                "distance_of_l1",
                "mass share of the smaller body (1)",
                "from the smaller body to L1 (1)",
                (0.2 * mu, mu.max(0.001), 20),
                |m| cr3bp::lagrange_points(m).map_or(f64::NAN, |p| 1.0 - m - p.l1[0]),
            ),
        ],
        checks: vec![
            converged(
                "turns of the moon per orbit after twenty million years (1)",
                T,
                "1: it always shows the same face",
                test[400].1,
                1.0,
                0.01,
            ),
            invariant(
                "angular momentum of spin and orbit after over before (1)",
                T,
                "tides only pass it on",
                kept,
                1.0,
                1e-9,
            ),
            converged(
                "place of L1 between Earth and Moon (1)",
                L,
                "where both pulls and the turning cancel, by bisection",
                earth.l1[0],
                own,
                1e-9,
            ),
            measured(
                "distance of L2 from the Moon (km)",
                L,
                "64 500 km (Queqiao's place)",
                (earth.l2[0] - 1.0 + 0.012_15) * 3.844e5,
                64_500.0,
                300.0,
            ),
            invariant(
                "third corner of the triangle: distance to both bodies (1)",
                L,
                "L4 makes an equilateral triangle",
                f64::hypot(points.l4[0] + mu, points.l4[1])
                    + f64::hypot(points.l4[0] - 1.0 + mu, points.l4[1]),
                2.0,
                1e-9,
            ),
            invariant(
                "bodies stay near L4 for a small partner and leave for a large one (1)",
                L,
                "limit of the mass share 0.0385 (Routh 1875; Jupiter's Trojans)",
                f64::from(u8::from(
                    near(0.001, 100.0)? < 0.1 && near(0.08, 100.0)? > 0.3,
                )),
                1.0,
                0.0,
            ),
            invariant(
                "change of the Jacobi constant along a wild path (1)",
                B,
                "the only quantity that is kept (Jacobi 1836)",
                drift,
                0.0,
                1e-6,
            ),
            invariant(
                "starts a millionth apart part by a thousand times that (1)",
                B,
                "sensitive to the start (Poincare 1890)",
                f64::from(u8::from(
                    (0..path.len()).map(apart).fold(0.0, f64::max) > 1e-3,
                )),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn ringed(p: &ParamSet) -> Result<LabOutput, LabError> {
    const R: &[&str] = &["PH-18-039"];
    const S: &[&str] = &["PH-18-035"];
    let moon = p.si_value("cosmos.existing_s18_b.gap_moon")?;
    let deep = p.si_value("cosmos.existing_s18_b.ring_depth")?;
    // Orbits closer than 1.5 mu^(2/7) are wild (Wisdom 1980; Duncan, Quinn and Tremaine 1989).
    let clear = |mu: f64| 1.5 * ring_gap::chaotic_width_scale(133_584.0, mu);
    let bands = [
        rings::RingBand {
            inner: Q::new(7.45e7),
            outer: Q::new(9.2e7),
            tau: 0.1,
        },
        rings::RingBand {
            inner: Q::new(9.2e7),
            outer: Q::new(1.1758e8),
            tau: deep,
        },
        rings::RingBand {
            inner: Q::new(1.1758e8),
            outer: Q::new(1.2217e8),
            tau: 0.1,
        },
        rings::RingBand {
            inner: Q::new(1.2217e8),
            outer: Q::new(1.36775e8),
            tau: 0.5,
        },
    ];
    // Light sent back by a layer of icy lumps, sun and eye 25 degrees above the plane.
    let mu0 = 25.0_f64.to_radians().sin();
    let sent = |tau: f64| 0.5 * 0.6 * 0.25 * (1.0 - (-2.0 * tau / mu0).exp());
    let depth = |km: f64| {
        if (km - 133_584.0).abs() < clear(moon) {
            return 0.0;
        }
        rings::optical_depth_at(&bands, Q::new(1e3 * km))
    };
    let ice = |nm: f64| sunlight(nm) * (0.75 + 0.25 * (nm - 400.0) / 300.0).min(1.05);
    let tone = xyz_of(ice);
    let picture = LabImage::from_xyz_balanced(
        "rings",
        "上から 25 度の方向から見た環（輪の外側の幅 27 万 km、惑星は描いていない）",
        384,
        176,
        &at_pixels(384, 176, |x, y| {
            let (u, v) = (
                290_000.0 * (x - 0.5),
                290_000.0 * 176.0 / 384.0 * (y - 0.5) / mu0,
            );
            let l = sent(depth(f64::hypot(u, v)));
            tone.map(|c| c * l / 0.08)
        }),
        xyz_of(sunlight),
    )?;
    let mimas = |p: u32, q: u32| {
        resonance::inner_semimajor_axis_for_resonance(Q::new(1.8554e8), p, q)
            .map_or(f64::NAN, |a| a.value())
    };
    let year = |a: f64| {
        resonance::orbital_period(Q::new(a), Gm::from_m3_per_s2(3.793_1e16))
            .map_or(f64::NAN, |t| t.value())
    };
    let break_up = rings::rigid_roche_limit(Q::new(6.0268e7), Q::new(687.0), Q::new(917.0))
        .map_err(fail)?
        .value();
    // Pull and spin against self-gravity for a small ball of ice, solved on its own.
    let own = root(4.0e7, 2.0e8, |d| {
        let g = 6.674_3e-11 * 4.0 / 3.0 * PI;
        g * 917.0 - 2.0 * g * 687.0 * (6.0268e7 / d).powi(3)
    })?;
    // Moons of Jupiter: one, two and four turns.
    let laplace = [421_800.0, 671_100.0, 1_070_400.0_f64]
        .map(|a| 2.0 * PI / (a * a * a / 1.266_865e8).sqrt());
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "depth_of_the_rings",
                "distance from the planet (1000 km)",
                "optical depth (1)",
                (70.0, 140.0, 141),
                |r| depth(1e3 * r),
            ),
            curve(
                "cleared_width",
                "log10 of the mass of the moon over the planet",
                "half width of its gap (km)",
                (moon.log10() - 1.0, moon.log10() + 1.0, 20),
                |m| clear(10.0_f64.powf(m)),
            ),
        ],
        checks: vec![
            measured(
                "place where ring lumps turn twice for once of Mimas (1000 km)",
                S,
                "inner edge of the Cassini division at 117.6",
                mimas(2, 1) * 1e-6,
                117.2,
                0.8,
            ),
            invariant(
                "period there over that of Mimas (1)",
                S,
                "one half",
                year(mimas(2, 1)) / year(1.8554e8),
                0.5,
                1e-9,
            ),
            measured(
                "Io, Europa, Ganymede: n1 - 3 n2 + 2 n3 over n1 (1)",
                S,
                "0 (Laplace)",
                (laplace[0] - 3.0 * laplace[1] + 2.0 * laplace[2]) / laplace[0],
                0.0,
                2e-3,
            ),
            converged(
                "distance inside which a loose ice moon falls apart (1000 km)",
                R,
                "tide equal to its own weight; the main rings end at 137",
                break_up * 1e-6,
                own * 1e-6,
                1e-6 * own,
            ),
            measured(
                "half width of the gap of Pan (km)",
                R,
                "163 (Encke gap, 325 km wide)",
                clear(8.7e-12),
                150.0,
                50.0,
            ),
            converged(
                "power of the mass in the width of a gap (1)",
                R,
                "2/7 (Wisdom 1980)",
                log_slope(&[(1e-10, clear(1e-10)), (1e-8, clear(1e-8))]),
                2.0 / 7.0,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn comet(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-18-040"];
    let push = p.si_value("cosmos.existing_s18_b.dust_push")?;
    // Comet on a parabola with its nearest point at half the distance of the Earth.
    let near = 0.5 * AU;
    let at = |t: f64| -> ([f64; 3], [f64; 3]) {
        // Barker's equation.
        let w = 1.5 * (SUN / (2.0 * near.powi(3))).sqrt() * t;
        let y = (w + (w * w + 1.0).sqrt()).cbrt();
        let d = y - 1.0 / y;
        let v = (2.0 * SUN / near).sqrt() / (1.0 + d * d);
        (
            [near * (1.0 - d * d), 2.0 * near * d, 0.0],
            [-v * d, v, 0.0],
        )
    };
    let now = 30.0 * DAY;
    let grain = |beta: f64, age: f64| -> Result<[f64; 3], LabError> {
        let (x, v) = at(now - age);
        Ok(tail::propagate_dust(SUN, beta, x, v, age, 60)
            .map_err(fail)?
            .0)
    };
    let (head, _) = at(now);
    let away = {
        let r = (head[0] * head[0] + head[1] * head[1]).sqrt();
        [head[0] / r, head[1] / r]
    };
    // Picture 0.6 AU wide seen from above the orbit, the sun below.
    let size = 192_usize;
    let mut dots = vec![0.0_f64; size * size];
    let rng = Rng::new(18_040, 0);
    let place = |x: [f64; 3]| {
        let d = [x[0] - head[0], x[1] - head[1]];
        // Up is away from the sun.
        let (along, side) = (
            d[0] * away[0] + d[1] * away[1],
            -d[0] * away[1] + d[1] * away[0],
        );
        (0.7 + side / (0.6 * AU), 0.1 + along / (0.6 * AU))
    };
    for i in 0..30_000 {
        let u = |d: u32| rng.uniform_f64(i, 0, d);
        // Many small grains, few large ones; more of them near the sun.
        let beta = push * u(0).powf(0.7);
        let age = 60.0 * DAY * u(1);
        let (x, y) = place(grain(beta, age)?);
        if (0.0..1.0).contains(&x) && (0.0..1.0).contains(&y) {
            dots[(size - 1 - (y * size as f64) as usize) * size + (x * size as f64) as usize] +=
                1.0;
        }
    }
    let dusty = xyz_of(|nm| sunlight(nm) * (0.85 + 0.3 * (nm - 400.0) / 300.0));
    let ions = xyz_of(|nm| {
        [
            (401.0, 0.3),
            (426.0, 1.0),
            (455.0, 0.8),
            (488.0, 0.5),
            (510.0, 0.25),
        ]
        .iter()
        .map(|(c, a)| a * (-0.5 * ((nm - c) / 4.0).powi(2)).exp())
        .sum()
    });
    let xyz: Vec<[f64; 3]> = at_pixels(size, size, |x, y| {
        let k = (size - 1 - ((y * size as f64) as usize).min(size - 1)) * size
            + ((x * size as f64) as usize).min(size - 1);
        let haze = 0.25 * (1.0 + dots[k]).ln();
        // Gas torn off by the solar wind runs straight away from the sun.
        let (dx, dy) = (x - 0.7, y - 0.1);
        let gas = if dy > 0.0 {
            0.08 * (-(dx / (0.006 + 0.015 * dy)).powi(2) - 1.5 * dy).exp()
        } else {
            0.0
        };
        let coma = 1.2 / (1.0 + (f64::hypot(dx, dy) / 0.012).powi(2));
        core::array::from_fn(|i| dusty[i] / dusty[1] * (haze + coma) + ions[i] / ions[1] * gas)
    });
    // Without light pressure a grain stays with the comet; with beta = 1 it flies straight.
    let lazy = grain(0.0, 40.0 * DAY)?;
    let straight = {
        let (x, v) = at(now - 20.0 * DAY);
        let g = grain(1.0, 20.0 * DAY)?;
        f64::hypot(
            g[0] - x[0] - v[0] * 20.0 * DAY,
            g[1] - x[1] - v[1] * 20.0 * DAY,
        ) / AU
    };
    let ratio = |radius: f64| {
        dust::radiation_pressure_ratio(
            1.0,
            Q::new(3.828e26),
            Gm::from_m3_per_s2(SUN),
            Q::new(299_792_458.0),
            Q::new(1000.0),
            Q::new(radius),
        )
        .unwrap_or(f64::NAN)
    };
    Ok(LabOutput {
        images: vec![LabImage::from_xyz(
            "comet",
            "彗星の 2 本の尾（幅 0.6 天文単位、太陽は下）。まっすぐな青い尾がガス、曲がった白い尾がちり。ガスの尾と頭の明るさは簡単な形",
            size,
            size,
            &xyz,
            1.0,
        )?],
        series: vec![Series::new(
            "dust_of_the_last_60_days",
            "sideways (AU)",
            "away from the sun (AU)",
            (1..=30)
                .map(|i| {
                    let (x, y) = place(grain(push, f64::from(i) * 2.0 * DAY)?);
                    Ok(((x - 0.7) * 0.6, (y - 0.1) * 0.6))
                })
                .collect::<Result<_, LabError>>()?,
        )],
        checks: vec![
            converged(
                "grain that feels no light, away from the comet after 40 days (AU)",
                T,
                "same orbit as the comet",
                f64::hypot(lazy[0] - head[0], lazy[1] - head[1]) / AU,
                0.0,
                1e-4,
            ),
            converged(
                "grain on which light balances gravity, off the straight line (AU)",
                T,
                "no force: free flight",
                straight,
                0.0,
                1e-6,
            ),
            measured(
                "push of light over gravity for a grain of 1 um radius (1)",
                T,
                "0.57 for 1000 kg/m^3 (Burns, Lamy and Soter 1979)",
                ratio(1.0e-6),
                0.574,
                0.005,
            ),
        ],
        ..LabOutput::default()
    })
}

fn sky(p: &ParamSet) -> Result<LabOutput, LabError> {
    const K: &[&str] = &["PH-18-047"];
    const D: &[&str] = &["PH-18-049"];
    let spin = p.si_value("cosmos.existing_s18_b.hole_spin")?;
    let dusty = p.si_value("cosmos.existing_s18_b.dust_column")?;
    let drag = |a: f64, r: f64| kerr::kerr_frame_dragging_omega(a, r, 0.5 * PI).unwrap_or(f64::NAN);
    let rim = |a: f64| kerr::kerr_horizon_radius_norm(a).unwrap_or(f64::NAN);
    // Gravity Probe B: 642 km up over the poles of the Earth.
    let gyro = gravity::schiff_polar_orbit_average(
        Q::new(5.86e33),
        Q::new(7.0274e6),
        6.674_3e-11,
        Q::new(299_792_458.0),
    )
    .map_err(fail)?
    .value()
        * 3.156e7
        * 180.0
        / PI
        * 3.6e6;
    // Extinction law of Cardelli, Clayton and Mathis (1989) for R = 3.1, in the visible.
    let law = |nm: f64| {
        let y = 1000.0 / nm - 1.82;
        let a = 1.0
            + y * (0.176_99
                + y * (-0.504_47
                    + y * (-0.024_27
                        + y * (0.720_85 + y * (0.019_79 + y * (-0.775_30 + y * 0.329_99))))));
        let b = y
            * (1.413_38
                + y * (2.283_05
                    + y * (1.072_33
                        + y * (-5.384_34 + y * (-0.622_51 + y * (5.302_60 - y * 2.090_02))))));
        a + b / 3.1
    };
    let star = |t: f64, mag: f64| xyz_of(|nm| planck(nm, t) * 10.0_f64.powf(-0.4 * mag * law(nm)));
    // The same star cluster behind more and more dust, left to right.
    let rng = Rng::new(18_049, 0);
    let stars: Vec<(f64, f64, f64, f64)> = (0..90)
        .map(|i| {
            let u = |d: u32| rng.uniform_f64(i, 0, d);
            (
                u(0),
                u(1),
                4000.0 + 16_000.0 * u(2).powi(2),
                0.25 + 2.5 * u(3).powi(4),
            )
        })
        .collect();
    let mut xyz = vec![[0.0; 3]; 256 * 128];
    for (x, y, t, power) in stars {
        let light = star(t, 2.0 * dusty * x);
        let own = star(t, 0.0)[1];
        let (cx, cy) = (x * 256.0, y * 128.0);
        for j in 0..9 {
            for i in 0..9 {
                let (px, py) = (cx as i32 + i - 4, cy as i32 + j - 4);
                if (0..256).contains(&px) && (0..128).contains(&py) {
                    let d2 =
                        (f64::from(px) + 0.5 - cx).powi(2) + (f64::from(py) + 0.5 - cy).powi(2);
                    let q = &mut xyz[(py * 256 + px) as usize];
                    for c in 0..3 {
                        q[c] += 3.0 * power * light[c] / own * (-d2 / 1.8).exp();
                    }
                }
            }
        }
    }
    Ok(LabOutput {
        images: vec![LabImage::from_xyz(
            "stars_behind_dust",
            "同じ種類の星の集まり。右へ行くほど手前のちりが多く（右の端は設定の 2 倍）、暗く赤くなる",
            256,
            128,
            &xyz,
            1.0,
        )?],
        series: vec![
            curve(
                "dragged_space",
                "distance (gravitational radii)",
                "turning of space (c^3 / G M)",
                (2.0, 20.0, 60),
                |r| drag(spin, r),
            ),
            curve(
                "extinction_law",
                "wavelength (nm)",
                "dimming (magnitudes)",
                (380.0, 740.0, 60),
                |nm| dusty * law(nm),
            ),
        ],
        checks: vec![
            converged(
                "turning of space far from the hole times r^3 / (2 spin) (1)",
                K,
                "Lense and Thirring (1918)",
                drag(0.7, 1e4) * 1e12 / 1.4,
                1.0,
                1e-3,
            ),
            analytic(
                "turning of space at the edge of the hole (c^3 / G M)",
                K,
                "spin / (2 r+): everything there turns with the hole",
                drag(0.7, rim(0.7) * (1.0 + 1e-12)),
                0.7 / (2.0 * rim(0.7)),
                1e-9,
            ),
            measured(
                "turn of a gyroscope over the poles of the Earth (0.001 arc seconds a year)",
                K,
                "39.2 predicted, 37.2 +- 7.2 found by Gravity Probe B (Everitt et al. 2011)",
                gyro,
                39.2,
                2.0,
            ),
            measured(
                "dimming in blue (445 nm) over that in yellow-green (551 nm) (1)",
                D,
                "1.32: reddening of 1/3.1 of the dimming",
                law(445.0) / law(551.0),
                1.32,
                0.02,
            ),
            invariant(
                "five magnitudes of dimming leave a hundredth of the light (1)",
                D,
                "definition of the magnitude (Pogson 1856)",
                10.0_f64.powf(-0.4 * 5.0),
                0.01,
                1e-15,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Light of the grey rough ground of the Moon (Lommel and Seeliger), full light = 1.
fn ground(into: f64, out: f64) -> f64 {
    if into <= 0.0 {
        0.0
    } else {
        2.0 * into / (into + out.max(1e-6))
    }
}

fn moon(p: &ParamSet) -> Result<LabOutput, LabError> {
    const E: &[&str] = &["PH-18-052"];
    const F: &[&str] = &["PH-18-053"];
    const S: &[&str] = &["PH-18-054"];
    let age = p.si_value("cosmos.existing_s18_b.moon_age")?;
    let miss = p.si_value("cosmos.existing_s18_b.shadow_miss")?;
    let tilt = p.si_value("cosmos.existing_s18_b.obliquity")?;
    let month = 29.530_589 * DAY;
    let grey = xyz_of(|nm| sunlight(nm) * (0.9 + 0.2 * (nm - 550.0) / 300.0));
    let white = xyz_of(sunlight);
    let angle = 2.0 * PI * age / month;
    let disc = |f: &dyn Fn(f64, f64, f64) -> [f64; 3]| {
        at_pixels(192, 192, |x, y| {
            let (u, v) = (2.2 * (x - 0.5), 2.2 * (y - 0.5));
            let r2 = u * u + v * v;
            if r2 < 1.0 {
                f(u, v, (1.0 - r2).sqrt())
            } else {
                [0.0; 3]
            }
        })
    };
    let phase = LabImage::from_xyz_balanced(
        "moon_phase",
        "新月から設定した時間がたった月（北が上、北半球から見た向き）",
        192,
        192,
        &disc(&|u, _, w| {
            let into = u * angle.sin() - w * angle.cos();
            grey.map(|c| 0.8 * c * ground(into, w))
        }),
        white,
    )?;
    let lit = |a: f64| 0.5 * (1.0 - a.cos());
    let counted = {
        // Share of the disc in the light at an age of a fifth of the month.
        let a = 2.0 * PI / 5.0;
        let (mut on, mut all) = (0.0, 0.0);
        for i in 0..400 {
            for j in 0..400 {
                let at = |k: i32| (f64::from(k) + 0.5) / 200.0 - 1.0;
                let (u, v) = (at(i), at(j));
                let r2 = u * u + v * v;
                if r2 < 1.0 {
                    all += 1.0;
                    if u * a.sin() - (1.0 - r2).sqrt() * a.cos() > 0.0 {
                        on += 1.0;
                    }
                }
            }
        }
        on / all
    };
    // Shadow of the Earth at the distance of the Moon.
    let (sun, earth, far, way) = (6.957e8, 6.4381e6, AU, 3.844e8);
    let long = eclipse::umbra_length(Q::new(sun), Q::new(earth), Q::new(far));
    let dark = eclipse::umbra_radius(Q::new(earth), long, Q::new(way)).value();
    let half = earth + way * (sun + earth) / far;
    // Share of the sun seen from a place `d` from the middle of the shadow.
    let share = |d: f64| {
        let (a, b) = (sun / far, earth / way);
        let c = d / way * (1.0 + way / far);
        if c >= a + b {
            1.0
        } else if c <= b - a {
            0.0
        } else {
            let part = |r: f64, s: f64| {
                let x = ((c * c + r * r - s * s) / (2.0 * c * r)).clamp(-1.0, 1.0);
                r * r * (x.acos() - x * (1.0 - x * x).sqrt())
            };
            1.0 - (part(a, b) + part(b, a)) / (PI * a * a)
        }
    };
    // Light bent around the Earth through its air: only red comes through.
    let bent = xyz_of(|nm| sunlight(nm) * (-3.0 * (550.0 / nm).powi(4)).exp());
    let eclipse_picture = LabImage::from_xyz_balanced(
        "lunar_eclipse",
        "地球の影の中の月。長い露光で撮り、影の外の部分は白く飛ぶ",
        192,
        192,
        &disc(&|u, v, w| {
            let d = f64::hypot(1.7374e6 * u, 1.7374e6 * v + miss);
            let s = share(d);
            let red = 1.6 * (0.4 + 0.6 * (d / dark).min(1.0).powi(3));
            core::array::from_fn(|i| ground(w, w) * (600.0 * s * grey[i] + red * bent[i]))
        }),
        white,
    )?;
    // Sunshine through the year.
    let day = |lat: f64, time: f64, tilt: f64| -> (f64, f64) {
        let dec = (tilt.sin() * (2.0 * PI * time).sin()).asin();
        let x = (-lat.tan() * dec.tan()).clamp(-1.0, 1.0);
        let h = x.acos();
        let mean = 1361.0 / PI * (h * lat.sin() * dec.sin() + lat.cos() * dec.cos() * h.sin());
        (mean, 24.0 * h / PI)
    };
    let earth_tilt = 0.409_092_6;
    let whole = integrate(-0.5 * PI, 0.5 * PI, 2000, |lat| {
        day(lat, 0.13, earth_tilt).0 * lat.cos()
    }) / 2.0;
    Ok(LabOutput {
        images: vec![
            phase,
            eclipse_picture,
            map(
                "sunshine_over_the_year",
                "一日平均の太陽の光（0–560 W/m²、大気なし）。横は春分からの 1 年、縦は南極から北極",
                (192, 128),
                (0.0, 560.0),
                |x, y| day(PI * (y - 0.5) * 0.999, x, tilt).0,
            )?,
        ],
        series: vec![
            curve(
                "lit_share",
                "days since new moon",
                "lit share of the disc (1)",
                (0.0, age / DAY, 40),
                |d| lit(2.0 * PI * d * DAY / month),
            ),
            curve(
                "day_length",
                "time since the spring equinox (years)",
                "hours of day at 35 degrees north",
                (0.0, 1.0, 60),
                |t| day(35.0_f64.to_radians(), t, tilt).1,
            ),
            curve(
                "light_in_the_shadow",
                "distance from the middle of the shadow (1000 km)",
                "share of the sun seen (1)",
                (0.0, 1e-6 * (miss + 1.0e7), 60),
                |d| share(1e6 * d),
            ),
        ],
        checks: vec![
            measured(
                "radius of the Earth's shadow at the Moon (km)",
                E,
                "about 4600-4700: 2.65 radii of the Moon (Aristarchus had 2)",
                1e-3 * dark,
                4650.0,
                60.0,
            ),
            converged(
                "share of the sun seen at the edge of the full shadow and of the half shadow",
                E,
                "0 and 1 where the discs touch",
                share(dark * 0.999) + share(half * 1.001),
                1.0,
                3e-3,
            ),
            converged(
                "lit share of the disc after a fifth of the month, counted (1)",
                F,
                "(1 - cos(angle)) / 2",
                counted,
                lit(2.0 * PI / 5.0),
                2e-3,
            ),
            measured(
                "longest day at 35 degrees north (hours)",
                S,
                "14.4 (Tokyo 14.6 with the bending of light)",
                day(35.0_f64.to_radians(), 0.25, earth_tilt).1,
                14.35,
                0.1,
            ),
            invariant(
                "sunshine averaged over the globe on any day (W/m^2)",
                S,
                "a quarter of the solar constant: seasons only move it",
                whole,
                1361.0 / 4.0,
                0.05,
            ),
            invariant(
                "midsummer: the pole gets more in a day than the equator (1)",
                S,
                "24 hours of low sun",
                f64::from(u8::from(
                    day(1.57, 0.25, earth_tilt).0 > day(0.0, 0.25, earth_tilt).0,
                )),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "cosmos.aurora",
            title: "オーロラ",
            terms: &["PH-18-028"],
            params: &["cosmos.existing_s18_b.electron_energy"],
            run: aurora,
        },
        Lab {
            id: "cosmos.locked_and_free",
            title: "潮汐ロック、ラグランジュ点、三体問題",
            terms: &["PH-18-034", "PH-18-036", "PH-18-037"],
            params: &[
                "cosmos.existing_s18_b.time_lag",
                "cosmos.existing_s18_b.mass_share",
            ],
            run: locked,
        },
        Lab {
            id: "cosmos.rings",
            title: "惑星の環と軌道共鳴",
            terms: &["PH-18-035", "PH-18-039"],
            params: &[
                "cosmos.existing_s18_b.gap_moon",
                "cosmos.existing_s18_b.ring_depth",
            ],
            run: ringed,
        },
        Lab {
            id: "cosmos.comet_tail",
            title: "彗星の尾",
            terms: &["PH-18-040"],
            params: &["cosmos.existing_s18_b.dust_push"],
            run: comet,
        },
        Lab {
            id: "cosmos.dragging_and_dust",
            title: "フレーム・ドラッギングと、星間減光・赤化",
            terms: &["PH-18-047", "PH-18-049"],
            params: &[
                "cosmos.existing_s18_b.hole_spin",
                "cosmos.existing_s18_b.dust_column",
            ],
            run: sky,
        },
        Lab {
            id: "cosmos.moon_and_seasons",
            title: "月食、月の満ち欠け、季節",
            terms: &["PH-18-052", "PH-18-053", "PH-18-054"],
            params: &[
                "cosmos.existing_s18_b.moon_age",
                "cosmos.existing_s18_b.shadow_miss",
                "cosmos.existing_s18_b.obliquity",
            ],
            run: moon,
        },
    ]
}
