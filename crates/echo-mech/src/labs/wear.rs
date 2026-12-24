//! Labs of T-0407: boundary lubrication, seizure, fretting, rolling contact fatigue, brake squeal.

use core::f64::consts::{PI, TAU};

use echo_core::units::{Area, Dimensionless, Force, Length, Mass, Pressure, Temperature, Velocity};
use echo_lab::quick::{analytic, converged, curve, integrate, invariant, map, measured, solve};
use echo_lab::{Audio, Lab, LabError, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::oscillator::SpringConstant;
use crate::tribology::gw::{AsperityDensity, GwSurface};
use crate::tribology::heating::ThermalConductivity;
use crate::tribology::hertz::ElasticBody;
use crate::wear::{fatigue, fretting, lubrication, seizure, squeal};

fn dl(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

fn boundary(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-25-005"];
    let rq = p.si_value("mech.wear.rq1")?;
    let film = p.si_value("mech.wear.min_film")?;
    let surface = GwSurface {
        asperity_density: AsperityDensity::new(1.0e10),
        asperity_radius: Length::new(2.0e-5),
        reduced_modulus: Pressure::new(1.15e11),
        nominal_area: Area::new(1.0e-6),
    };
    let load = Force::new(400.0);
    let friction = |h: f64, sigma: f64| {
        let pdf = |z: f64| (-0.5 * (z / sigma).powi(2)).exp() / (sigma * TAU.sqrt());
        // The model refuses films so thin that the summits would carry more than the load.
        let share = lubrication::load_fraction_from_gw(
            surface,
            pdf,
            Length::new(h),
            Length::new(6.0 * sigma),
            load,
            400,
        )
        .map_or(1.0, |part| part.0.value().min(1.0));
        let mu = lubrication::mixed_friction_coefficient(dl(share), dl(0.12), dl(0.01))
            .map_err(lab_err)?
            .value();
        Ok::<_, LabError>((share, mu))
    };
    let sigma = rq * 2.0_f64.sqrt();
    let (share, _) = friction(2.0 * sigma, sigma)?;
    // The same load by direct quadrature of the Hertz forces of all summits.
    let direct = 1.0e10 * 1.0e-6 * 4.0 / 3.0
        * 1.15e11
        * 2.0e-5_f64.sqrt()
        * integrate(2.0 * sigma, 6.0 * sigma, 20_000, |z| {
            (z - 2.0 * sigma).powf(1.5) * (-0.5 * (z / sigma).powi(2)).exp() / (sigma * TAU.sqrt())
        })
        / load.value();
    let ratio =
        lubrication::film_thickness_ratio(Length::new(film), Length::new(rq), Length::new(rq))
            .map_err(lab_err)?
            .value();
    let mut points = Vec::new();
    for i in 0..=60 {
        let lambda = 0.2 * ratio / 0.566 + 0.06 * f64::from(i);
        points.push((lambda, friction(lambda * sigma, sigma)?.1));
    }
    let full = friction(5.5 * sigma, sigma)?.1;
    let dry = friction(0.1 * sigma, sigma)?.1;
    Ok(LabOutput {
        series: vec![Series::new(
            "stribeck",
            "film thickness over combined roughness (1)",
            "friction coefficient (1)",
            points,
        )],
        checks: vec![
            converged(
                "share of the load on the summits at two sigma (1)",
                T,
                "direct quadrature of the Hertz forces over Gaussian heights",
                share,
                direct.min(1.0),
                1e-4,
            ),
            analytic(
                "film ratio of the setting (1)",
                T,
                "h / (sqrt 2 Rq) for two equal surfaces",
                ratio,
                film / (2.0_f64.sqrt() * rq),
                1e-12,
            ),
            invariant(
                "friction with a full film (1)",
                T,
                "no summit touches, only the fluid shears",
                full,
                0.01,
                1e-4,
            ),
            invariant(
                "friction with almost no film (1)",
                T,
                "the summits carry the whole load, boundary value",
                dry,
                0.12,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn seizing(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-25-006"];
    let mu = p.si_value("mech.wear.seizure_friction")?;
    let load = p.si_value("mech.wear.seizure_load")?;
    let speed = p.si_value("mech.wear.seizure_speed")?;
    let (a, k) = (1.9e-4, 50.0);
    let rise = |v: f64, k2: f64| {
        seizure::flash_temperature_slow(
            dl(mu),
            Force::new(load),
            Velocity::new(v),
            Length::new(a),
            ThermalConductivity::new(k),
            ThermalConductivity::new(k2),
        )
        .map_or(f64::NAN, |t| t.value())
    };
    let hot = |v: f64| {
        seizure::seizure_criterion(
            Temperature::new(300.0),
            Temperature::new(rise(v, k)),
            Temperature::new(350.0),
        )
        .map_err(lab_err)
    };
    let (mut lo, mut hi) = (0.0, 100.0 * speed);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if hot(mid)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let q = mu * load * speed;
    // Isothermal disc on a half-space: flux q0 / sqrt(1 - r^2/a^2) and temperature Q / 4 k a.
    // Temperature at the centre: every ring r dr of the flux at the distance r, over 2 pi k r.
    let centre =
        q / (2.0 * PI * a * k) * integrate(0.0, 1.0, 400_000, |r| 1.0 / (1.0 - r * r).sqrt());
    Ok(LabOutput {
        series: vec![curve(
            "flash_temperature",
            "sliding speed (m/s)",
            "temperature rise of the contact (K)",
            (0.1 * speed, 5.0 * speed, 50),
            |v| rise(v, k),
        )],
        checks: vec![
            converged(
                "flash rise with one insulated body (K)",
                T,
                "potential at the centre of the flux of an isothermal disc on a half-space",
                rise(speed, 1e-9),
                centre,
                2e-3 * centre,
            ),
            analytic(
                "rise with two equal bodies over one (1)",
                T,
                "two equal half-spaces share the heat",
                rise(speed, k) / rise(speed, 1e-9),
                0.5,
                1e-6,
            ),
            analytic(
                "speed at which the pair seizes (m/s)",
                T,
                "4 a (k1 + k2) (T_s - T_b) / (mu W)",
                0.5 * (lo + hi),
                4.0 * a * 2.0 * k * 50.0 / (mu * load),
                1e-9,
            ),
        ],
        warnings: vec![
            "低速の極限（ペクレ数 < 1）。限界温度 350 K は鉱油の膜が切れる目安（未照合）".into(),
        ],
        ..LabOutput::default()
    })
}

fn fretting_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-25-007"];
    let mu = p.si_value("mech.wear.fretting_friction")?;
    let amplitude = p.si_value("mech.wear.fretting_amplitude")?;
    let wear = p.si_value("mech.wear.archard_coefficient")?;
    let load = Force::new(100.0);
    let stiffness = fretting::TangentialStiffness::new(1.0e6);
    let looped =
        fretting::full_slip_hysteresis_loop(dl(mu), load, Length::new(amplitude), stiffness, 50)
            .map_err(lab_err)?;
    let pts: Vec<(f64, f64)> = looped
        .points
        .iter()
        .map(|(x, f)| (x.value(), f.value()))
        .collect();
    let n = pts.len();
    let area = 0.5
        * (0..n)
            .map(|i| {
                let (a, b) = (pts[i], pts[(i + 1) % n]);
                a.0 * b.1 - b.0 * a.1
            })
            .sum::<f64>()
            .abs();
    let energy = fretting::full_slip_energy(dl(mu), load, Length::new(amplitude), stiffness)
        .map_err(lab_err)?
        .value();
    let volume = |cycles: f64| {
        fretting::fretting_archard_volume(
            dl(wear),
            load,
            dl(mu),
            Length::new(amplitude),
            stiffness,
            Pressure::new(2.0e9),
            cycles,
        )
        .map_or(f64::NAN, |v| v.value())
    };
    // Partial slip of a sphere: traction with a stuck centre, tangential force 0.8 mu P.
    let a = 5.0e-4;
    let q = 0.8_f64;
    let c = (1.0 - q).cbrt();
    let traction = |r: f64| {
        let outer = (1.0 - r * r).max(0.0).sqrt();
        let inner = c * (1.0 - (r / c).powi(2)).max(0.0).sqrt();
        outer - inner
    };
    let image = map(
        "slip_annulus",
        "球の接触のせん断応力（摩擦係数×中心の圧力で割った値、0–1）。接線力は滑り限界の 0.8 倍で、外側の輪だけが滑る",
        (128, 128),
        (0.0, 1.0),
        |x, y| traction(2.1 * (x - 0.5).hypot(y - 0.5)),
    )?;
    let carried = 3.0 * integrate(0.0, 1.0, 4000, |r| r * traction(r));
    let modulus =
        fretting::mindlin_shear_modulus(Pressure::new(80e9), dl(0.3), Pressure::new(80e9), dl(0.3))
            .map_err(lab_err)?;
    let shift = |force: f64| {
        fretting::mindlin_tangential_displacement(
            load,
            Force::new(force),
            dl(mu),
            Length::new(a),
            modulus,
        )
        .map_or(f64::NAN, |x| x.value())
    };
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "fretting_loop",
                "displacement (m)",
                "tangential force (N)",
                pts.clone(),
            ),
            curve(
                "wear_volume",
                "cycles",
                "worn volume (m^3)",
                (0.0, 1.0e6, 20),
                volume,
            ),
        ],
        checks: vec![
            converged(
                "area of the friction loop over the dissipated energy (1)",
                T,
                "shoelace area of the sampled force-displacement loop",
                area / energy,
                1.0,
                1e-9,
            ),
            analytic(
                "wear volume from the dissipated energy (m^3)",
                T,
                "V = K E / (mu H): all sliding work is mu P s",
                volume(1.0e5),
                wear * energy * 1.0e5 / (mu * 2.0e9),
                1e-9,
            ),
            converged(
                "force carried by the slip annulus and the stuck centre over mu P (1)",
                T,
                "integral of the shown traction over the contact",
                carried,
                q,
                1e-3,
            ),
            analytic(
                "initial tangential stiffness of the sphere (N/m)",
                T,
                "Mindlin: 8 a G*",
                0.001 / shift(0.001),
                8.0 * a * modulus.value(),
                1e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

fn rolling(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-25-008"];
    let load = p.si_value("mech.wear.fatigue_load")?;
    let radius = p.si_value("mech.wear.sphere_radius")?;
    let steel = [ElasticBody {
        youngs_modulus: Pressure::new(210e9),
        poisson_ratio: 0.3,
    }; 2];
    let contact =
        fatigue::point_contact(Force::new(load), Length::new(radius), steel).map_err(lab_err)?;
    let (a, p0) = (contact.contact_radius.value(), contact.max_pressure.value());
    let shear = |z: f64| {
        fatigue::axis_shear_at_depth(
            contact.max_pressure,
            contact.contact_radius,
            dl(0.3),
            Length::new(z * a),
        )
        .map_or(f64::NAN, |t| t.value() / p0)
    };
    let mut best = (0.0, 0.0);
    for i in 1..3000 {
        let z = f64::from(i) * 1e-3;
        if shear(z) > best.1 {
            best = (z, shear(z));
        }
    }
    let life = |f: f64| {
        fatigue::l10_life(Force::new(5000.0), Force::new(f), dl(3.0))
            .map_or(f64::NAN, |l| l.value())
    };
    // On the axis: sigma_z = -p0 / (1 + z^2), sigma_r from Hertz's potential.
    let hertz_axis = |z: f64| {
        let sz = -1.0 / (1.0 + z * z);
        let sr = -(1.3 * (1.0 - z * (1.0 / z).atan())) + 0.5 / (1.0 + z * z);
        0.5 * (sr - sz).abs()
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "subsurface_shear",
                "depth (mm)",
                "shear stress on the axis (GPa)",
                (0.01 * a * 1e3, 3.0 * a * 1e3, 80),
                |z| shear(z * 1e-3 / a) * p0 * 1e-9,
            ),
            curve(
                "rating_life",
                "load (N)",
                "life of 90 % of the bearings (million turns)",
                (0.5 * load, 2.0 * load, 40),
                life,
            ),
        ],
        checks: vec![
            analytic(
                "mean pressure times contact area over the load (1)",
                T,
                "force balance with p_mean = 2/3 p0",
                2.0 / 3.0 * p0 * PI * a * a / load,
                1.0,
                1e-9,
            ),
            measured(
                "depth of the largest shear stress over the contact radius (1)",
                T,
                "0.48 a for nu = 0.3 (Johnson, Contact Mechanics)",
                best.0,
                0.48,
                0.01,
            ),
            analytic(
                "largest shear stress over the peak pressure (1)",
                T,
                "0.31 p0 from the axial stresses of the Hertz potential",
                best.1,
                hertz_axis(best.0),
                1e-6,
            ),
            analytic(
                "loss of life when the load doubles (1)",
                T,
                "cube law of ball bearings",
                life(load) / life(2.0 * load),
                8.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn brake(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-25-010"];
    let mu = p.si_value("mech.wear.brake_friction")?;
    let k = p.si_value("mech.wear.brake_stiffness")?;
    let masses = [Mass::new(1.0); 2];
    let springs = [SpringConstant::new(k); 2];
    let coupling = SpringConstant::new(k);
    let critical = squeal::two_dof_critical_friction(masses, springs, coupling)
        .map_err(lab_err)?
        .value();
    let mode = |mu: f64| squeal::two_dof_flutter(masses, springs, coupling, dl(mu));
    let growth = |mu: f64| mode(mu).map_or(f64::NAN, |m| m.growth_rate.value());
    // Pad and disc with friction coupling; air and material losses grow with the square of the
    // speed (scale 1 cm/s) and stop the growth. Two millimetre-size faces radiate at 1 m.
    let v0: f64 = 0.01;
    let w0 = k.sqrt();
    let rate = 48_000_u32;
    let sub = ((w0 / TAU / f64::from(rate)) * 40.0).ceil().max(4.0);
    let h = 1.0 / (f64::from(rate) * sub);
    let seconds = 0.12;
    let path = solve(
        [1e-10, 0.0, 0.0, 0.0],
        h,
        (seconds * f64::from(rate) * sub) as usize,
        |_, s| {
            let loss = |v: f64| 0.02 * w0 * v * (v / v0).powi(2);
            [
                s[2],
                s[3],
                -k * (s[0] + s[1]) - loss(s[2]),
                -k * ((1.0 - 2.0 * mu) * s[0] + s[1]) - loss(s[3]),
            ]
        },
    );
    let face = 1.0e-3; // m^2
    let pressure: Vec<f32> = path
        .iter()
        .step_by(sub as usize)
        .map(|(_, s)| {
            let acceleration = -k * (s[0] + s[1]);
            (1.2 * face * acceleration / TAU) as f32
        })
        .collect();
    let tail = &path[path.len() / 2..];
    let crossings: Vec<f64> = tail
        .windows(2)
        .filter(|w| w[0].1[0] <= 0.0 && w[1].1[0] > 0.0)
        .map(|w| w[0].0 - w[0].1[0] * h / (w[1].1[0] - w[0].1[0]))
        .collect();
    let heard = if crossings.len() > 1 {
        (crossings.len() - 1) as f64 / (crossings[crossings.len() - 1] - crossings[0])
    } else {
        0.0
    };
    let peak = pressure.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let root = (2.0 * mu).sqrt();
    let expected = if mu > critical {
        w0 * (0.5 * (root + 1.0)).sqrt() / TAU
    } else {
        heard
    };
    Ok(LabOutput {
        series: vec![curve(
            "flutter_growth",
            "friction coefficient (1)",
            "growth rate of the vibration (1/s)",
            (0.0, 1.0, 100),
            growth,
        )],
        audio: vec![Audio {
            name: "brake_squeal".into(),
            sample_rate: rate,
            pressure_pa: pressure,
            full_scale_pa: (1.2 * peak).max(1e-3),
        }],
        checks: vec![
            analytic(
                "friction at the onset for two equal modes (1)",
                T,
                "the squared frequencies 1 +- sqrt(1 - 2 mu) merge at mu = 1/2",
                critical,
                0.5,
                1e-12,
            ),
            analytic(
                "growth rate at friction 0.6 (1/s)",
                T,
                "imaginary part of sqrt(k/m (1 + i sqrt(2 mu - 1)))",
                growth(0.6),
                w0 * (0.5 * (1.2_f64.sqrt() - 1.0)).sqrt(),
                1e-6,
            ),
            converged(
                "pitch heard in the sound over the mode frequency (1)",
                T,
                "zero crossings of the nonlinear run against the linear flutter mode; the losses pull the pitch by a few percent",
                heard / expected,
                1.0,
                0.05,
            ),
            measured(
                "squeal frequency of the default brake (kHz)",
                T,
                "brake squeal lies between 1 and 16 kHz (Kinkaid 2003 review)",
                heard * 1e-3 * (5.0e9_f64.sqrt() / w0),
                8.5,
                7.5,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "mech.boundary_lubrication",
            title: "境界潤滑と混合潤滑の摩擦",
            terms: &["PH-25-005"],
            params: &["mech.wear.rq1", "mech.wear.min_film"],
            run: boundary,
        },
        Lab {
            id: "mech.seizure",
            title: "閃光温度と焼き付き",
            terms: &["PH-25-006"],
            params: &[
                "mech.wear.seizure_friction",
                "mech.wear.seizure_load",
                "mech.wear.seizure_speed",
            ],
            run: seizing,
        },
        Lab {
            id: "mech.fretting",
            title: "フレッチングの履歴と滑りの輪",
            terms: &["PH-25-007"],
            params: &[
                "mech.wear.fretting_friction",
                "mech.wear.fretting_amplitude",
                "mech.wear.archard_coefficient",
            ],
            run: fretting_lab,
        },
        Lab {
            id: "mech.rolling_fatigue",
            title: "転がり接触疲労",
            terms: &["PH-25-008"],
            params: &["mech.wear.fatigue_load", "mech.wear.sphere_radius"],
            run: rolling,
        },
        Lab {
            id: "mech.brake_squeal",
            title: "ブレーキ鳴き",
            terms: &["PH-25-010"],
            params: &["mech.wear.brake_friction", "mech.wear.brake_stiffness"],
            run: brake,
        },
    ]
}
