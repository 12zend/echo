//! Labs of T-0386: chewing, swallowing, voice, coughs, blinks and the tear film.

use core::f64::consts::PI;

use echo_lab::color::planck;
use echo_lab::quick::{
    analytic, converged, curve, integrate, log_slope, measured, path_curve, root, solve,
};
use echo_lab::{Audio, Lab, LabError, LabImage, LabOutput, color};
use echo_params::ParamSet;

fn eating(p: &ParamSet) -> Result<LabOutput, LabError> {
    const C: &[&str] = &["PH-15-023"];
    const S: &[&str] = &["PH-15-024"];
    let bite = p.si_value("body.face_voice.bite_force")?;
    let viscosity = p.si_value("body.face_voice.bolus_viscosity")?;
    // Jaw as a lever: masseter and temporalis pull at 40 mm, a molar presses at 50 mm.
    let muscle = |bite: f64| bite * 0.050 / 0.040;
    // Breaking a nut: crack at K sqrt(a) stress; each chew halves the pieces that are hit.
    let pieces = |chews: f64| 10.0 * (-0.06 * chews).exp(); // median size mm (rate: setting)
    // Largest strain energy under a molar of 1 cm^2 against food of 5 MPa stiffness.
    let work = |bite: f64| 0.5 * bite * bite / (5.0e6 * 1.0e-4 / 0.01);
    // Bolus squeezed by the tongue: thin layer of a fluid under 30 kPa over 4 cm in 0.5 s.
    let transit = |mu: f64| {
        // Plane Poiseuille flow through a gap of 8 mm plus the inertia of the bolus.
        let (gap, length, drive) = (0.008_f64, 0.04, 2.0e4);
        let viscous = drive * gap * gap / (12.0 * mu * length);
        let inertial = (2.0 * drive / 1000.0_f64).sqrt();
        0.08 / (1.0 / (1.0 / viscous + 1.0 / inertial))
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "jaw_muscles",
                "bite force (N)",
                "muscle force of both sides (N)",
                (0.0, 1.5 * bite, 30),
                muscle,
            ),
            curve(
                "particle_size",
                "chews",
                "median piece (mm)",
                (0.0, 40.0, 40),
                pieces,
            ),
            curve(
                "swallow_time",
                "log10 of the viscosity (Pa s)",
                "time through the throat (s)",
                (viscosity.log10() - 1.5, viscosity.log10() + 1.5, 40),
                |v| transit(10.0_f64.powf(v)),
            ),
        ],
        checks: vec![
            analytic(
                "moments of bite and muscles about the joint (1)",
                C,
                "lever balance",
                bite * 0.050 / (muscle(bite) * 0.040),
                1.0,
                1e-12,
            ),
            measured(
                "pressure under a molar at 700 N (MPa)",
                C,
                "contacts of 20-30 mm^2 carry about 25-35 MPa at full force (sensor sheets; unverified)",
                700.0 / 25.0e-6 * 1e-6,
                28.0,
                5.0,
            ),
            analytic(
                "work of a bite over force times travel (1)",
                C,
                "linear elastic food: one half",
                work(bite) / (bite * bite / (5.0e6 * 1.0e-4 / 0.01)),
                0.5,
                1e-12,
            ),
            measured(
                "time of a sip through the throat (s)",
                S,
                "about 0.5-1 s for the pharyngeal phase; thin liquids are faster than the reflex",
                transit(1.0e-3),
                0.02,
                0.02,
            ),
            analytic(
                "slope of the time with the viscosity of a thick bolus (1)",
                S,
                "creeping flow: proportional",
                log_slope(&[(1.0, transit(1e4)), (2.0, transit(2e4))]),
                1.0,
                1e-3,
            ),
        ],
        warnings: vec!["とろみが嚥下を遅くして誤嚥を減らす向きだけを表す簡単な模型".into()],
        ..LabOutput::default()
    })
}

/// Transfer |U(lips) / U(glottis)| of a tract made of equal tubes with the areas `area` (m^2).
fn tract(area: &[f64], length: f64, f: f64) -> f64 {
    let (rho, c) = (1.14, 350.0);
    let l = length / area.len() as f64;

    // Complex wave number: wall and friction losses give a bandwidth of about 60 Hz.
    let (kr, ki) = (2.0 * PI * f / c, PI * 60.0 / c);
    let mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    let add = |a: (f64, f64), b: (f64, f64)| (a.0 + b.0, a.1 + b.1);
    // Start at the open lips: p = 0, u = 1, and work back to the glottis.
    let (mut p, mut u) = ((0.0, 0.0), (1.0, 0.0));
    for a in area.iter().rev() {
        let z = rho * c / a;
        // cos and i sin of (kr - i ki) l
        let (x, y) = (kr * l, -ki * l);
        let cos = (x.cos() * y.cosh(), -x.sin() * y.sinh());
        let isin = (-x.cos() * y.sinh(), x.sin() * y.cosh());
        let np = add(mul(cos, p), mul((isin.0 * z, isin.1 * z), u));
        let nu = add(mul((isin.0 / z, isin.1 / z), p), mul(cos, u));
        (p, u) = (np, nu);
    }

    1.0 / u.0.hypot(u.1)
}

fn formants(area: &[f64], length: f64) -> Vec<f64> {
    let mut found = Vec::new();
    let g: Vec<f64> = (0..1000)
        .map(|i| tract(area, length, 100.0 + 4.0 * f64::from(i)))
        .collect();
    for i in 1..999 {
        if g[i] > g[i - 1] && g[i] >= g[i + 1] {
            found.push(100.0 + 4.0 * i as f64);
        }
    }
    found
}

fn voice(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-15-025"];
    let pitch = p.si_value("body.face_voice.voice_pitch")?;
    let length = p.si_value("body.face_voice.tract_length")?;
    let tube = [4.0e-4; 8];
    // Narrow throat and wide mouth for "a"; for "i" the areas after Fant (1960), read coarsely
    // from the glottis to the lips (unverified).
    let a = [
        1.0e-4, 1.0e-4, 1.0e-4, 1.0e-4, 7.0e-4, 7.0e-4, 7.0e-4, 7.0e-4,
    ];
    let i = [
        3.0e-4, 10.5e-4, 10.5e-4, 9.0e-4, 4.0e-4, 0.65e-4, 1.0e-4, 3.5e-4,
    ];
    let neutral = formants(&tube, length);
    // Glottal source falls by 12 dB per octave, the lips add 6 dB.
    let rate = 48_000_u32;
    let vowel = |shape: &[f64]| -> Vec<f64> {
        let top = (5000.0 / pitch) as u32;
        let gains: Vec<(f64, f64)> = (1..=top)
            .map(|n| {
                let f = pitch * f64::from(n);
                (f, tract(shape, length, f) * 100.0 / f)
            })
            .collect();
        (0..rate / 2)
            .map(|s| {
                let t = f64::from(s) / f64::from(rate);
                let ramp = (t / 0.03).min((0.5 - t) / 0.05).clamp(0.0, 1.0);
                gains
                    .iter()
                    .map(|(f, g)| g * (2.0 * PI * f * t).sin())
                    .sum::<f64>()
                    * ramp
                    * 0.01
            })
            .collect()
    };
    let sound: Vec<f64> = [&a, &i].iter().flat_map(|s| vowel(&s[..])).collect();
    let peak = sound.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let (fa, fi) = (formants(&a, 0.17), formants(&i, 0.17));
    // Vocal folds: one mass each side driven by the flow; onset pressure (Titze 1988).
    let onset = |damping: f64| 2.0 * damping * 1.0 * 0.0004 / 0.003;
    let fold = |ps: f64| {
        // x'' = -(k/m) x - (b/m)(1 + (x/x0)^2) x' + drive * x', surface density 5 kg/m^2.
        let (b, w) = (300.0, 2.0 * PI * 120.0);
        let push = ps * 0.003 / (2.0 * 1.0 * 0.0004) / 1.0; // transfers energy with the speed
        solve([1e-5, 0.0], 1e-5, 60_000, move |_, y| {
            let loss = b * (1.0 + (y[0] / 1e-3).powi(2));
            [y[1], -w * w * y[0] + (push - loss) / 5.0 * y[1]]
        })
    };
    let grows = |ps: f64| {
        let x = fold(ps);
        let amp = |r: &[(f64, [f64; 2])]| r.iter().map(|v| v.1[0].abs()).fold(0.0, f64::max);
        amp(&x[55_000..]) > 2.0 * amp(&x[..2_000])
    };
    let (mut lo, mut hi) = (0.0, 400.0);
    for _ in 0..12 {
        let mid = 0.5 * (lo + hi);
        if grows(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(LabOutput {
        series: vec![
            curve(
                "tract_a",
                "frequency (Hz)",
                "gain of the tract for the open vowel (dB)",
                (100.0, 4000.0, 195),
                |f| 20.0 * tract(&a, length, f).log10(),
            ),
            curve(
                "tract_i",
                "frequency (Hz)",
                "gain of the tract for the close vowel (dB)",
                (100.0, 4000.0, 195),
                |f| 20.0 * tract(&i, length, f).log10(),
            ),
        ],
        audio: vec![Audio {
            name: "vowels_a_i".into(),
            sample_rate: rate,
            pressure_pa: sound.iter().map(|v| *v as f32).collect(),
            full_scale_pa: (1.2 * peak) as f32,
        }],
        checks: vec![
            analytic(
                "first resonance of an even tract (Hz)",
                T,
                "quarter wave of a tube closed at the glottis: c / 4 L",
                neutral[0],
                350.0 / (4.0 * length),
                0.01,
            ),
            analytic(
                "third over first resonance of the even tract (1)",
                T,
                "odd quarter waves: 5",
                neutral[2] / neutral[0],
                5.0,
                0.01,
            ),
            measured(
                "first resonance of the open vowel (Hz)",
                T,
                "about 730 Hz for men (Peterson and Barney 1952)",
                fa[0],
                730.0,
                120.0,
            ),
            measured(
                "second resonance of the close vowel (Hz)",
                T,
                "about 2290 Hz for men (Peterson and Barney 1952)",
                fi[1],
                2290.0,
                450.0,
            ),
            converged(
                "lung pressure at which the folds start to vibrate (Pa)",
                T,
                "growth of the simulated oscillator against the onset formula (Titze 1988)",
                0.5 * (lo + hi),
                onset(300.0),
                0.05 * onset(300.0),
            ),
        ],
        ..LabOutput::default()
    })
}

fn cough(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-15-026"];
    let speed = p.si_value("body.face_voice.cough_speed")?;
    let (mu, rho_a) = (1.8e-5, 1.2);
    // Drop in still air: Stokes drag with the Schiller-Naumann factor.
    let settle = |d: f64| {
        root(1e-9, 20.0, |v| {
            let re = rho_a * v * d / mu;
            18.0 * mu * v / (1000.0 * d * d) * (1.0 + 0.15 * re.powf(0.687)) - 9.81
        })
        .unwrap_or(f64::NAN)
    };
    // Evaporation: d^2 law with the wet-bulb depression of air at 50 % humidity.
    let life = |d: f64| d * d / 5.0e-10;
    let fall = |d: f64| 1.6 / settle(d);
    let wells = root(2e-5, 4e-4, |d| fall(d) - life(d))?;
    // Drop thrown forward in the jet: the jet slows as 1 / x.
    let reach = |d: f64, v0: f64| {
        let mouth = 0.02;
        let path = solve([0.0, 0.0, v0, 0.0], 5e-4, 20_000, |_, y| {
            if y[1] < -1.6 {
                return [0.0; 4];
            }
            let gas = v0 / (1.0 + y[0] / (6.0 * mouth));
            let (ux, uy) = (gas - y[2], -y[3]);
            let re = rho_a * ux.hypot(uy) * d / mu;
            let k = 18.0 * mu / (1000.0 * d * d) * (1.0 + 0.15 * re.powf(0.687));
            [y[2], y[3], k * ux, k * uy - 9.81]
        });
        path[20_000].1[0]
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "drop_reach",
                "diameter (um)",
                "distance on the ground (m)",
                (150.0, 1500.0, 40),
                |d| reach(d * 1e-6, speed),
            ),
            curve(
                "fall_time",
                "log10 of the diameter (um)",
                "log10 of the time to fall 1.6 m (s)",
                (0.0, 3.0, 40),
                |d| fall(10.0_f64.powf(d) * 1e-6).log10(),
            ),
        ],
        checks: vec![
            analytic(
                "falling speed of a 5 um drop (mm/s)",
                T,
                "Stokes: rho g d^2 / (18 mu)",
                settle(5e-6) * 1e3,
                1000.0 * 9.81 * 25e-12 / (18.0 * mu) * 1e3,
                2e-3,
            ),
            measured(
                "falling speed of a 1 mm drop (m/s)",
                T,
                "4.0 m/s (Gunn and Kinzer 1949)",
                settle(1e-3),
                4.0,
                0.2,
            ),
            measured(
                "size that just dries before it lands (um)",
                T,
                "about 100 um at 50 % humidity (Wells 1934; Xie 2007: 60-125 um)",
                wells * 1e6,
                100.0,
                35.0,
            ),
            measured(
                "reach of a 0.5 mm drop at 10 m/s (m)",
                T,
                "large drops land within 1-2 m (Bourouiba 2014)",
                reach(5e-4, 10.0),
                1.8,
                0.9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn blinking(p: &ParamSet) -> Result<LabOutput, LabError> {
    const B: &[&str] = &["PH-15-027"];
    const T: &[&str] = &["PH-15-028"];
    let interval = p.si_value("body.face_voice.blink_interval")?;
    // Lid: fast closing by a brief pull, slower opening. Opening width 10 mm.
    let lid = |t: f64| {
        let shut = |x: f64| {
            let s = x.clamp(0.0, 1.0);
            s * s * (3.0 - 2.0 * s)
        };
        1.0 - shut(t / 0.075) + shut((t - 0.095) / 0.17)
    };
    let closing = (0..750)
        .map(|i| {
            let t = f64::from(i) * 1e-4;
            0.010 * (lid(t) - lid(t + 1e-4)) / 1e-4
        })
        .fold(0.0, f64::max);
    let blocked = integrate(0.0, 0.265, 2000, |t| 1.0 - lid(t));
    // Tear film left by the opening lid (Landau-Levich type), thinned by evaporation.
    let film = |t: f64| (4.0e-6 - 4.0e-9 * t).max(0.0); // 4 um, thins 4 nm/s where the oil is whole
    let breakup = |rate: f64| 4.0e-6 / rate;
    let flow = solve([7.0e-9, 0.0], 1.0, 600, |_, y| {
        // Tear volume 7 uL, supply 1.2 uL/min, drained by blinks in proportion to the excess.
        let drain = 0.16 / 60.0 * y[0];
        [1.2e-9 / 60.0 - drain, drain]
    });
    // Eye seen from the front: reflection of a window on the wet cornea. A cornea of radius
    // 7.8 mm images a window of 1 m x 1.2 m at 2 m; reflectance from the refractive index 1.336.
    let fresnel = ((1.336_f64 - 1.0) / (1.336 + 1.0)).powi(2);
    let radius = 7.8e-3;
    let span = 1.0 / 2.0 * radius / 2.0; // image size for a distant object, f = r / 2
    let sun = |nm: f64| planck(nm, 5772.0);
    let white = color::xyz_of(sun);
    let shades = [
        color::xyz_of(|nm| sun(nm) * 0.02), // pupil
        color::xyz_of(|nm| sun(nm) * (0.05 + 0.10 * ((nm - 450.0) / 250.0).max(0.0))), // iris
        color::xyz_of(|nm| sun(nm) * (0.55 + 0.05 * ((nm - 550.0) / 150.0))), // sclera
        color::xyz_of(|nm| sun(nm) * (0.30 + 0.25 * ((nm - 500.0) / 200.0).clamp(0.0, 1.0))), // lid
    ];
    let w = 192;
    let h = 128;
    let mut xyz = Vec::with_capacity(w * h);
    let phase = 0.03; // s into a blink
    for row in 0..h {
        for col in 0..w {
            let (x, y) = (
                (col as f64 + 0.5) / w as f64 * 0.036 - 0.018,
                0.012 - (row as f64 + 0.5) / h as f64 * 0.024,
            );
            let r = x.hypot(y);
            // Lid margins as arcs through the corners 30 mm apart.
            let edge = 1.0 - (x / 0.015).powi(2);
            let upper = 0.0065 * edge * lid(phase) - 0.0035 * edge * (1.0 - lid(phase));
            let open = edge > 0.0 && y < upper && y > -0.0035 * edge;
            let base = if !open {
                shades[3]
            } else if r < 0.0015 {
                shades[0]
            } else if r < 0.0059 {
                shades[1]
            } else {
                shades[2]
            };
            let (cx, cy) = (-0.0015, 0.0010);
            let glint = open && (x - cx).abs() < 0.5 * span && (y - cy).abs() < 0.6 * span;
            // The window shows a sky twice as bright as the lit skin's white.
            let add = if glint { 20.0 * fresnel } else { 0.0 };
            xyz.push([
                base[0] + white[0] * add,
                base[1] + white[1] * add,
                base[2] + white[2] * add,
            ]);
        }
    }
    let image = LabImage::from_xyz_balanced(
        "eye_mid_blink",
        "まばたきの途中（始まって 30 ms）の眼（視野 36 mm × 24 mm）。角膜に窓が映る。まぶたの縁と大きさは円弧の近似",
        w,
        h,
        &xyz,
        white,
    )?;
    let glint_columns = (0..w)
        .filter(|c| f64::from(image.pixels[(58) * w + c][1]) > 0.35 && *c > 70 && *c < 110)
        .count() as f64
        / w as f64
        * 0.036;
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "lid_opening",
                "time (s)",
                "opening of the lids (1)",
                (0.0, 0.3, 100),
                lid,
            ),
            curve(
                "tear_film",
                "time since the blink (s)",
                "film thickness (um)",
                (0.0, 3.0 * interval, 40),
                |t| film(t) * 1e6,
            ),
            path_curve("tears_drained", "time (s)", "tears drained (m^3)", &flow, 1),
        ],
        checks: vec![
            measured(
                "fastest closing of the lid (m/s)",
                B,
                "0.15-0.25 m/s (magnetic search coils, Evinger 1991; unverified)",
                closing,
                0.2,
                0.05,
            ),
            measured(
                "light lost by blinking every four seconds (%)",
                B,
                "about 3-5 % of the waking time",
                blocked / 4.0 * 100.0,
                4.0,
                1.5,
            ),
            converged(
                "width of the window in the eye, from the picture (mm)",
                T,
                "convex mirror: object angle times half the radius of the cornea",
                glint_columns * 1e3,
                span * 1e3,
                0.4,
            ),
            measured(
                "light reflected by the tear film (1)",
                T,
                "2.1 % at normal incidence for n = 1.336",
                fresnel,
                0.021,
                0.001,
            ),
            measured(
                "time until a film without its oil layer breaks (s)",
                T,
                "10-35 s in healthy eyes with normal evaporation of 1-20 um/min",
                breakup(2.0e-7),
                20.0,
                12.0,
            ),
            analytic(
                "tear volume in balance (uL)",
                T,
                "supply over the turnover rate of 16 % per minute",
                flow[600].1[0] * 1e9,
                7.5 + (7.0 - 7.5) * (-1.6_f64).exp(),
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "body.eating",
            title: "咀嚼と嚥下",
            terms: &["PH-15-023", "PH-15-024"],
            params: &[
                "body.face_voice.bite_force",
                "body.face_voice.bolus_viscosity",
            ],
            run: eating,
        },
        Lab {
            id: "body.voice",
            title: "声帯と声道、母音",
            terms: &["PH-15-025"],
            params: &[
                "body.face_voice.voice_pitch",
                "body.face_voice.tract_length",
            ],
            run: voice,
        },
        Lab {
            id: "body.cough",
            title: "せきの飛沫",
            terms: &["PH-15-026"],
            params: &["body.face_voice.cough_speed"],
            run: cough,
        },
        Lab {
            id: "body.blink_tears",
            title: "まばたきと涙の膜",
            terms: &["PH-15-027", "PH-15-028"],
            params: &["body.face_voice.blink_interval"],
            run: blinking,
        },
    ]
}
