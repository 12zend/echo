//! Labs of T-0450: eggs, toast, chips, laundry, rust and faded cloth, on the models `cooking`
//! and `ageing`.

use echo_core::rng::Rng;
use echo_core::units::Quantity as Q;
use echo_lab::color::{planck, xyz_of};
use echo_lab::quick::{
    analytic, converged, curve, fail, invariant, log_slope, luminance, measured,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::ageing::{corrosion, fading, oxide, rust_layer};
use crate::cooking::kinetics::{Arrhenius, FirstOrderReaction};
use crate::cooking::{drying, optics};

fn sun(nm: f64) -> f64 {
    planck(nm, 5772.0)
}

/// Picture from a table of reflectances: `index(x, y)` picks the row.
fn painted(
    name: &str,
    caption: &str,
    (w, h): (usize, usize),
    rows: usize,
    index: impl Fn(f64, f64) -> usize,
    reflect: impl Fn(usize, f64) -> f64,
) -> Result<LabImage, LabError> {
    echo_lab::quick::sunlit(name, caption, (w, h), rows, index, reflect)
}

fn cooking(p: &ParamSet) -> Result<LabOutput, LabError> {
    const E: &[&str] = &["PH-27-001"];
    const M: &[&str] = &["PH-27-004"];
    const C: &[&str] = &["PH-27-005"];
    const B: &[&str] = &["PH-27-007"];
    let bath = p.si_value("everyday.existing_s27_a.egg_temperature")?;
    let hot = p.si_value("everyday.existing_s27_a.toaster")?;
    // Rates set by the time at a known temperature and the activation energy.
    let law = |minutes: f64, at: f64, energy: f64| -> Result<Arrhenius, LabError> {
        let k = 2.0_f64.ln() / (60.0 * minutes);
        Arrhenius::new(
            Q::new(k * (energy / (8.314_462_618 * at)).exp()),
            Q::new(energy),
        )
        .map_err(fail)
    };
    // Ovotransferrin sets half-way in 10 minutes at 65 C, 400 kJ/mol (unverified).
    let white = law(10.0, 338.15, 4.0e5)?;
    let brown = law(12.0, 423.15, 1.2e5)?;
    let caramel = law(10.0, 443.15, 1.5e5)?;
    let burn = law(5.0, 473.15, 1.8e5)?;
    let done = |a: &Arrhenius, t: f64, minutes: f64| {
        1.0 - (-a.rate(Q::new(t)).value() * 60.0 * minutes).exp()
    };
    // Egg white: clear before, scattering after; seen on a black plate.
    let egg = |share: f64, nm: f64| {
        let scatter = 700.0 * share * (550.0 / nm).powf(1.2);
        let deep = scatter * 0.004;
        0.92 * deep / (1.0 + deep) + 0.03
    };
    // Bread: absorption of the brown grows with the degree, more in the blue; char is black.
    let bread = |minutes: f64, t: f64, nm: f64| -> f64 {
        let (m, c) = (done(&brown, t, minutes), done(&burn, t, minutes));
        let blue = ((560.0 - nm) / 90.0).exp();
        let base = Q::new(0.02 * blue + 1.6 * m * blue + 14.0 * c);
        optics::reflectance_infinite(base).map_or(f64::NAN, |r| r.value())
    };
    let slices = painted(
        "toast",
        "同じ温度で 1・2・4・8・16 分焼いたパン（左から右）。茶色はメイラード反応、黒は焦げ",
        (300, 128),
        6,
        |x, y| {
            let k = ((x * 5.0) as usize).min(4);
            let (u, v) = ((x * 5.0).fract() - 0.5, y - 0.5);
            let crumb = (u / 0.42).powi(8) + (v / 0.36).powi(8) < 1.0;
            if crumb { k } else { 5 }
        },
        |k, nm| {
            if k == 5 {
                0.5
            } else {
                bread(2.0_f64.powi(k as i32), hot, nm)
            }
        },
    )?;
    let eggs = painted(
        "egg_white",
        "湯の中で 0・5・10・20・40 分温めた卵白を黒い皿にのせたもの（左から右）",
        (300, 128),
        6,
        |x, y| {
            let k = ((x * 5.0) as usize).min(4);
            let (u, v) = ((x * 5.0).fract() - 0.5, (y - 0.5) * 2.1);
            if u * u + v * v < 0.18 { k } else { 5 }
        },
        |k, nm| {
            if k == 5 {
                0.03
            } else {
                egg(done(&white, bath, [0.0, 5.0, 10.0, 20.0, 40.0][k]), nm)
            }
        },
    )?;
    let step = FirstOrderReaction::new(law(12.0, 423.15, 1.2e5)?, None);
    let ramp = step
        .integrate(Q::new(0.0), Q::new(600.0), 4000, |t| {
            Q::new(373.15 + 0.1 * t.value())
        })
        .map_err(fail)?
        .value();
    let own = {
        let k = |t: f64| brown.rate(Q::new(373.15 + 0.1 * t)).value();
        1.0 - (-echo_lab::quick::integrate(0.0, 600.0, 20_000, k)).exp()
    };
    let first = luminance(slices.pixels[64 * 300 + 30]);
    let last = luminance(slices.pixels[64 * 300 + 270]);
    Ok(LabOutput {
        images: vec![slices, eggs],
        series: vec![
            curve(
                "egg_white_set",
                "time (min)",
                "share that has set (1)",
                (0.0, 40.0, 40),
                |m| done(&white, bath, m),
            ),
            curve(
                "browning",
                "time (min)",
                "degree of browning (1)",
                (0.0, 16.0, 40),
                |m| done(&brown, hot, m),
            ),
            curve(
                "caramel",
                "time (min)",
                "sugar turned to caramel (1)",
                (0.0, 16.0, 40),
                |m| done(&caramel, hot, m),
            ),
        ],
        checks: vec![
            converged(
                "browning while the oven warms from 100 to 160 C in ten minutes (1)",
                M,
                "integral of the rate over the warming",
                ramp,
                own,
                1e-6,
            ),
            measured(
                "how much faster egg white sets at 70 C than at 65 C (1)",
                E,
                "5-10 times: setting is a sharp change (cooks hold 65 C for an hour)",
                white.rate(Q::new(343.15)).value() / white.rate(Q::new(338.15)).value(),
                8.0,
                3.0,
            ),
            measured(
                "how much faster bread browns at 180 C than at 170 C (1)",
                M,
                "2-3 times per 10 K below 150 C, less above",
                brown.rate(Q::new(453.15)).value() / brown.rate(Q::new(443.15)).value(),
                2.05,
                0.25,
            ),
            invariant(
                "sugar at 170 C half turned after ten minutes (1)",
                C,
                "sucrose caramelises at 160-170 C",
                done(&caramel, 443.15, 10.0),
                0.5,
                1e-9,
            ),
            invariant(
                "bread after 16 minutes is darker than after one (1)",
                B,
                "read back from the picture: black char takes over",
                f64::from(u8::from(last < 0.4 * first)),
                1.0,
                0.0,
            ),
        ],
        warnings: vec!["反応の速さは台所の経験に合わせた丸めた値で、未照合".into()],
        ..LabOutput::default()
    })
}

fn water_out(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-27-009"];
    const D: &[&str] = &["PH-27-012"];
    let time = p.si_value("everyday.existing_s27_a.fry_time")?;
    let damp = p.si_value("everyday.existing_s27_a.room_dryness")?;
    // Crust of a chip in oil of 175 C: heat crosses it and boils the water at its inner side.
    let front = drying::DryingFront::new(
        0.12,
        75.0,
        750.0,
        drying::latent_heat_of_vaporisation(Q::new(373.15)),
    )
    .map_err(fail)?;
    let start = Q::new(5.0e-5);
    let deep = |t: f64| front.depth(start, Q::new(t)).value();
    let own = drying::integrate_front_rk4(&front, start, Q::new(180.0), 4000)
        .map_err(fail)?
        .value();
    // Steam per area and second, and how many 3 mm bubbles that makes on 1 cm^2.
    let bubbles = |t: f64| {
        let steam = front.speed(Q::new(deep(t))) * 750.0;
        steam / 0.49 * 1.0e-4 / (4.0 / 3.0 * core::f64::consts::PI * 0.0015_f64.powi(3))
    };
    // Shirt of 200 g of water in room air.
    let cool = |damp: f64| {
        drying::wet_bulb_temperature(Q::new(293.15), Q::new(damp), Q::new(101_325.0), Q::new(1.0))
            .map_or(f64::NAN, |t| t.value())
    };
    let hours = |damp: f64| {
        // Heat that flows from the air to the colder cloth on both sides dries it.
        let flow = 10.0 * 2.0 * (293.15 - cool(damp));
        0.2 * drying::latent_heat_of_vaporisation(Q::new(cool(damp))).value() / flow / 3600.0
    };
    let mut cloth = drying::WetLayer::new(drying::WetLayerParams {
        dry_mass: Q::new(0.2),
        dry_specific_heat: Q::new(1300.0),
        water_mass: Q::new(0.2),
        water_specific_heat: Q::new(4186.0),
        latent_heat: Q::new(2.26e6),
        boiling_temperature: Q::new(373.15),
        initial_temperature: Q::new(293.15),
    })
    .map_err(fail)?;
    let mut iron = Vec::new();
    for i in 0..600 {
        iron.push((0.1 * f64::from(i), cloth.water_mass().value()));
        cloth.step(Q::new(2.0e4), Q::new(0.1)).map_err(fail)?;
    }
    Ok(LabOutput {
        series: vec![
            curve(
                "crust",
                "time (s)",
                "thickness of the dry crust (m)",
                (0.0, time, 40),
                deep,
            ),
            curve(
                "bubbling",
                "time (s)",
                "bubbles from 1 cm^2 per second",
                (5.0, time, 40),
                bubbles,
            ),
            curve(
                "drying_time",
                "relative humidity (1)",
                "time to dry (h)",
                (0.1, damp, 20),
                hours,
            ),
            Series::new("ironing", "time (s)", "water in the cloth (kg/m^2)", iron),
        ],
        checks: vec![
            converged(
                "crust of a chip after three minutes (mm)",
                F,
                "sqrt(s0^2 + 2 k dT t / (w L)) against small steps",
                1e3 * deep(180.0),
                1e3 * own,
                1e-6,
            ),
            measured(
                "the same (mm)",
                F,
                "1-2 mm crisp crust on thick chips",
                1e3 * deep(180.0),
                1.4,
                0.5,
            ),
            invariant(
                "bubbles after 20 s over those after 160 s (1)",
                F,
                "the bubbling dies down as the crust grows: the cook hears when it is done",
                f64::from(u8::from(bubbles(20.0) > 2.0 * bubbles(160.0))),
                1.0,
                0.0,
            ),
            measured(
                "temperature of wet cloth in air of 20 C and 50 % (C)",
                D,
                "13.8 (wet bulb tables)",
                cool(0.5) - 273.15,
                13.8,
                0.3,
            ),
            invariant(
                "heat put into the ironed cloth minus heat used (J/m^2)",
                D,
                "energy balance",
                cloth.energy_residual(),
                0.0,
                1.0,
            ),
            measured(
                "time to dry 200 g of water from 1 m^2 at 50 % (h)",
                D,
                "1-3 h indoors with some air movement",
                hours(0.5),
                1.1,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn ageing(p: &ParamSet) -> Result<LabOutput, LabError> {
    const R: &[&str] = &["PH-27-017"];
    const F: &[&str] = &["PH-27-018"];
    let years = p.si_value("everyday.existing_s27_a.rust_years")?;
    let shine = p.si_value("everyday.existing_s27_a.sun_hours")?;
    // Rust thickens until oxygen has a hard way through it.
    let thick = |t: f64| {
        rust_layer::rust_thickness(
            Q::new(0.1),
            Q::new(6.4),
            Q::new(0.055_845),
            Q::new(7874.0),
            Q::new(1.0e-11),
            Q::new(0.25),
            2,
            Q::new(t),
        )
        .map_or(f64::NAN, |v| v.value())
    };
    let own = {
        // Current falls with the layer; every step adds what that current makes.
        let (mut x, dt) = (0.0, 6.3e7 / 40_000.0);
        for _ in 0..40_000 {
            let i = rust_layer::corrosion_current(
                Q::new(0.1),
                Q::new(x),
                Q::new(1.0e-11),
                Q::new(0.25),
                2,
            )
            .map_err(fail)?;
            x += 6.4
                * corrosion::thickness_loss_rate(i, Q::new(0.055_845), 2, Q::new(7874.0))
                    .map_err(fail)?
                    .value()
                * dt;
        }
        x
    };
    // Sheet of steel where drops stayed: patches of rust, thicker in the middle.
    let rng = Rng::new(27_017, 0);
    let spots: Vec<[f64; 3]> = (0..26)
        .map(|i| {
            [
                rng.uniform_f64(i, 0, 0),
                rng.uniform_f64(i, 0, 1),
                0.03 + 0.12 * rng.uniform_f64(i, 0, 2),
            ]
        })
        .collect();
    let now = thick(years);
    let levels = 24;
    let steel = painted(
        "rusty_steel",
        "しずくの残った所からさびた鉄板。さびの厚さは酸素の通りやすさから計算した値",
        (192, 192),
        levels,
        |x, y| {
            let cover = spots
                .iter()
                .map(|s| (1.0 - (f64::hypot(x - s[0], y - s[1]) / s[2]).powi(2)).max(0.0))
                .fold(0.0, f64::max);
            ((cover.sqrt() * now / 6.0e-5 * levels as f64) as usize).min(levels - 1)
        },
        |k, nm| {
            // Iron oxide takes blue and green; thin films let the grey metal through.
            let deep = 6.0e-5 * k as f64 / levels as f64;
            let a = 6.0e4 / (1.0 + ((nm - 575.0) / 22.0).exp()) + 5.0e3;
            let pass = (-2.0 * a * deep).exp();
            let red = 0.05 + 0.3 / (1.0 + (-(nm - 590.0) / 25.0).exp());
            0.55 * pass + red * (1.0 - pass)
        },
    )?;
    let loss = corrosion::mass_loss_per_area(Q::new(0.1), Q::new(3.155_76e7), Q::new(0.055_845), 2)
        .map_err(fail)?
        .value();
    // Dye that a photon breaks once in a million hits.
    let rate = {
        let n = 41;
        let step = 5.0e-9;
        let nm = |i: usize| 480.0 + 5.0 * i as f64;
        let light: Vec<_> = (0..n)
            .map(|i| fading::photon_irradiance(Q::new(1.4e9), Q::new(nm(i) * 1e-9)).map_err(fail))
            .collect::<Result<_, LabError>>()?;
        let take: Vec<_> = (0..n)
            .map(|i| Q::new(2000.0 * (-0.5 * ((nm(i) - 560.0) / 35.0).powi(2)).exp()))
            .collect();
        let yield_ = vec![Q::new(1.0e-6); n];
        fading::photobleaching_rate(&fading::SpectralSamples {
            step: Q::new(step),
            quantum_yield: &yield_,
            absorptivity: &take,
            photon_irradiance: &light,
        })
        .map_err(fail)?
        .value()
    };
    let left = |t: f64| {
        fading::remaining_fraction(Q::new(rate), Q::new(t)).map_or(f64::NAN, |v| v.value())
    };
    let cloth = |share: f64, nm: f64| {
        let k = 0.03
            + 6.0 * share * (-0.5 * ((nm - 560.0) / 45.0).powi(2)).exp()
            + 1.2 * share * (-0.5 * ((nm - 440.0) / 50.0).powi(2)).exp();
        fading::kubelka_munk_reflectance(Q::new(k)).map_or(f64::NAN, |r| r.value())
    };
    let curtain = painted(
        "faded_curtain",
        "窓ぎわで色あせた赤紫の布。まん中の帯は、ずっと額縁の陰だった所",
        (192, 128),
        2,
        |x, _| usize::from((0.4..0.6).contains(&x)),
        |k, nm| cloth(if k == 1 { 1.0 } else { left(shine) }, nm),
    )?;
    let half = fading::half_time(Q::new(rate)).map_err(fail)?.value();
    let sun_white = xyz_of(sun)[1];
    let shade = luminance(curtain.pixels[64 * 192 + 96]);
    let shade_model = xyz_of(|nm| sun(nm) * cloth(1.0, nm))[1] / sun_white;
    Ok(LabOutput {
        images: vec![steel, curtain],
        series: vec![
            curve(
                "rust_layer",
                "time (years)",
                "thickness (m)",
                (0.0, years / 3.155_76e7, 40),
                |y| thick(y * 3.155_76e7),
            ),
            curve(
                "dye_left",
                "hours of sun",
                "dye left (1)",
                (0.0, shine / 3600.0, 40),
                |h| left(3600.0 * h),
            ),
        ],
        checks: vec![
            converged(
                "rust after two years (um)",
                R,
                "layer built step by step with the falling current",
                1e6 * thick(6.3e7),
                1e6 * own,
                0.2,
            ),
            converged(
                "power of the time in thick rust (1)",
                R,
                "1/2: oxygen has to cross the layer",
                log_slope(&[(1e12, thick(1e12)), (1e14, thick(1e14))]),
                0.5,
                0.01,
            ),
            measured(
                "iron lost in a year at 0.1 A/m^2 (g/m^2)",
                R,
                "913 g/m^2, 0.116 mm (Faraday's law)",
                1e3 * loss,
                913.0,
                2.0,
            ),
            invariant(
                "iron, oxygen and water against the rust they make (kg/mol)",
                R,
                "mass balance of the reaction",
                {
                    let b = oxide::rust_mass_balance();
                    b.iron.value() + b.oxygen.value() + b.water.value() - b.product.value()
                },
                0.0,
                1e-5,
            ),
            analytic(
                "dye left after one half time (1)",
                F,
                "1/2",
                left(half),
                0.5,
                1e-12,
            ),
            measured(
                "half time in full sun of a dye broken by one photon in a million (hours)",
                F,
                "some hundred hours: weak dyes; good dyes last ten times longer",
                half / 3600.0,
                400.0,
                350.0,
            ),
            converged(
                "luminance of the shaded stripe (1)",
                F,
                "read back from the picture",
                shade,
                shade_model,
                0.01,
            ),
        ],
        warnings: vec!["染料とさびの光の吸収は未照合の丸めた値".into()],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "everyday.cooking",
            title: "タンパク質の変性、メイラード反応、カラメル化、焦げ",
            terms: &["PH-27-001", "PH-27-004", "PH-27-005", "PH-27-007"],
            params: &[
                "everyday.existing_s27_a.egg_temperature",
                "everyday.existing_s27_a.toaster",
            ],
            run: cooking,
        },
        Lab {
            id: "everyday.water_out",
            title: "揚げ物の脱水と気泡、乾燥",
            terms: &["PH-27-009", "PH-27-012"],
            params: &[
                "everyday.existing_s27_a.fry_time",
                "everyday.existing_s27_a.room_dryness",
            ],
            run: water_out,
        },
        Lab {
            id: "everyday.ageing",
            title: "錆の進行と退色",
            terms: &["PH-27-017", "PH-27-018"],
            params: &[
                "everyday.existing_s27_a.rust_years",
                "everyday.existing_s27_a.sun_hours",
            ],
            run: ageing,
        },
    ]
}
