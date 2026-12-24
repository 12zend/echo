//! Labs of T-0449: particles in water that repel, stick, sink or move in a field, and drops of
//! oil that are made and kept apart, on the models of `colloid`.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Quantity as Q;
use echo_lab::quick::{
    analytic, converged, curve, fail, invariant, log_slope, map, measured, path_curve, solve,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

use crate::colloid::{
    aggregation, dlvo, double_layer, electrophoresis, emulsion, pickering, sedimentation,
};

const KT: f64 = 1.380_649e-23 * 298.15;
const WATER: f64 = 8.9e-4;
const G: f64 = 9.806_65;

fn reach(salt: f64) -> Result<f64, LabError> {
    double_layer::debye_length(78.4, Q::new(298.15), Q::new(salt))
        .map(|v| v.value())
        .map_err(fail)
}

fn particles(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-23-001"];
    const A: &[&str] = &["PH-23-002"];
    const B: &[&str] = &["PH-23-003"];
    let radius = p.si_value("soft.existing_s23_a.particle")?;
    let salt = p.si_value("soft.existing_s23_a.salt")?;
    let volts = p.si_value("soft.existing_s23_a.surface_volts")?;
    // Latex in water: 50 kg/m^3 heavier than water.
    let rise = |r: f64| {
        sedimentation::sedimentation_scale_height(
            Q::new(r),
            Q::new(50.0),
            Q::new(G),
            Q::new(298.15),
        )
        .map_or(f64::NAN, |h| h.value())
    };
    // Random walk with a slow sinking in a tube, 1 mm high: share in the lowest scale height.
    let settled = {
        let h = 1.0e-4;
        let d = 2.0e-12;
        let v = d / h;
        let rng = Rng::new(23_001, 0);
        let n = 4000;
        let mut low = 0;
        for i in 0..n {
            let mut z = 2.0e-4 * rng.uniform_f64(i, 0, 0);
            for k in 0..3000 {
                let step = if rng.uniform_f64(i, k + 1, 0) < 0.5 {
                    1.0
                } else {
                    -1.0
                };
                z += step * (2.0 * d * 15.0_f64).sqrt() - v * 15.0;
                if z < 0.0 {
                    z = -z;
                }
            }
            low += u32::from(z < h);
        }
        f64::from(low) / f64::from(n)
    };
    let wall = |salt: f64, volts: f64, radius: f64| -> Result<dlvo::DlvoParameters, LabError> {
        Ok(dlvo::DlvoParameters {
            particle_radius: Q::new(radius),
            hamaker_constant: Q::new(1.0e-20),
            relative_permittivity: 78.4,
            surface_potential: Q::new(volts),
            inverse_debye_length: Q::new(1.0 / reach(salt)?),
            temperature: Q::new(298.15),
        })
    };
    let energy = |w: &dlvo::DlvoParameters, gap: f64| {
        let pull = dlvo::van_der_waals_energy(Q::new(gap), w.particle_radius, w.hamaker_constant);
        let push = dlvo::strong_repulsion_energy(Q::new(gap), w);
        match (pull, push) {
            (Ok(a), Ok(b)) => (a.value() + b.value()) / KT,
            _ => f64::NAN,
        }
    };
    let mine = wall(salt, volts, radius)?;
    let hill = |salt: f64| -> Result<f64, LabError> {
        let w = wall(salt, 0.03, 1.0e-7)?;
        Ok((1..4000)
            .map(|i| energy(&w, 1e-11 * f64::from(i) + 2e-10))
            .fold(f64::MIN, f64::max))
    };
    // Particles that stick at every meeting: numbers of singles, pairs, ...
    let start = 1.0e17;
    let clump = |radius: f64, minutes: f64| {
        let mut bins = vec![Q::new(0.0); 60];
        bins[0] = Q::new(start);
        let steps = 400;
        aggregation::integrate_smoluchowski(
            &bins,
            |i, j| {
                let r = |k: usize| Q::new(radius * ((k + 1) as f64).cbrt());
                aggregation::perikinetic_kernel(r(i), r(j), Q::new(298.15), Q::new(WATER))
            },
            Q::new(60.0 * minutes / f64::from(steps)),
            steps as usize,
        )
        .map_err(fail)
    };
    let now = clump(radius, 1.0)?;
    let half = 3.0 * WATER / (4.0 * KT * start);
    let test = clump(1.0e-7, half / 60.0)?;
    let left = test.total_number(400).map_or(f64::NAN, |n| n.value()) / start;
    let kept = test.total_mass(400).map_or(f64::NAN, |n| n.value()) / start;
    Ok(LabOutput {
        series: vec![
            curve(
                "force_landscape",
                "gap between two particles (nm)",
                "energy (kT)",
                (0.3, 30.0, 120),
                |g| energy(&mine, g * 1e-9).clamp(-50.0, 200.0),
            ),
            Series::new(
                "clumps_after_a_minute",
                "particles in the clump",
                "number (1/m^3)",
                now.final_bins()
                    .iter()
                    .enumerate()
                    .take(20)
                    .map(|(i, n)| (i as f64 + 1.0, n.value()))
                    .collect(),
            ),
            curve(
                "height_of_the_cloud",
                "log10 of the radius (m)",
                "log10 of the height it floats (m)",
                (radius.log10() - 0.5, radius.log10() + 0.5, 20),
                |r| rise(10.0_f64.powf(r)).log10(),
            ),
        ],
        checks: vec![
            converged(
                "share of the floating particles in the lowest scale height (1)",
                D,
                "1 - 1/e: air and particles thin out alike (Perrin 1908)",
                settled,
                1.0 - (-1.0_f64).exp(),
                0.03,
            ),
            converged(
                "power of the radius in the height of the cloud (1)",
                D,
                "-3: large grains settle",
                log_slope(&[(1e-7, rise(1e-7)), (1e-6, rise(1e-6))]),
                -3.0,
                1e-9,
            ),
            converged(
                "push of weakly charged particles, full over linear formula (1)",
                A,
                "both agree for small potentials",
                {
                    let w = wall(10.0, 0.005, 1.0e-7)?;
                    dlvo::strong_repulsion_energy(Q::new(3e-9), &w)
                        .map_err(fail)?
                        .value()
                        / dlvo::electrostatic_repulsion_energy(
                            Q::new(3e-9),
                            w.particle_radius,
                            78.4,
                            w.surface_potential,
                            w.inverse_debye_length,
                            w.temperature,
                        )
                        .map_err(fail)?
                        .value()
                },
                1.0,
                3e-3,
            ),
            invariant(
                "energy hill against sticking: high in fresh water, gone in sea water (1)",
                A,
                "salt lets particles clump: muddy rivers clear at the sea",
                f64::from(u8::from(hill(1.0)? > 15.0 && hill(600.0)? < 1.0)),
                1.0,
                0.0,
            ),
            converged(
                "clumps left after one half time over the first number (1)",
                B,
                "1/2 at 3 eta / (4 kT n) (Smoluchowski 1917); unequal sizes meet a little more often",
                left,
                0.49,
                0.02,
            ),
            invariant(
                "particles in all clumps after over before (1)",
                B,
                "clumping keeps the matter",
                kept,
                1.0,
                1e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

fn layer(p: &ParamSet) -> Result<LabOutput, LabError> {
    const L: &[&str] = &["PH-23-015"];
    const E: &[&str] = &["PH-23-014"];
    let salt = p.si_value("soft.existing_s23_a.salt")?;
    let volts = p.si_value("soft.existing_s23_a.surface_volts")?;
    let far = reach(salt)?;
    let drop = |volts: f64, kappa: f64, x: f64| {
        double_layer::gouy_chapman_potential(
            Q::new(volts),
            Q::new(kappa),
            Q::new(x),
            Q::new(298.15),
        )
        .map_or(f64::NAN, |v| v.value())
    };
    let k = 1.0 / reach(10.0)?;
    let grid = double_layer::solve_planar_poisson_boltzmann(
        78.4,
        Q::new(298.15),
        Q::new(0.1),
        Q::new(k),
        Q::new(12.0 / k),
        600,
    )
    .map_err(fail)?;
    let gap = grid
        .distance
        .iter()
        .zip(&grid.potential)
        .map(|(x, v)| (v.value() - drop(0.1, k, x.value())).abs())
        .fold(0.0, f64::max);
    let charge = double_layer::gouy_chapman_surface_charge(
        78.4,
        Q::new(298.15),
        Q::new(10.0 * 6.022_140_76e23),
        Q::new(0.1),
    )
    .map_err(fail)?
    .value();
    // Charge in the water, added up from the wall outwards, has to undo that of the wall.
    let cloud = {
        let n0 = 10.0 * 6.022_140_76e23 * 1.602_176_634e-19;
        echo_lab::quick::integrate(0.0, 15.0 / k, 60_000, |x| {
            2.0 * n0 * (drop(0.1, k, x) / 0.025_693).sinh()
        })
    };
    let pull = |volts: f64, ratio: f64| {
        electrophoresis::henry_mobility(78.4, Q::new(volts), Q::new(WATER), ratio)
            .map_or(f64::NAN, |m| m.value())
    };
    let thin = electrophoresis::smoluchowski_mobility(78.4, Q::new(0.03), Q::new(WATER))
        .map_err(fail)?
        .value();
    let thick = electrophoresis::huckel_mobility(78.4, Q::new(0.03), Q::new(WATER))
        .map_err(fail)?
        .value();
    Ok(LabOutput {
        images: vec![map(
            "ions_near_a_wall",
            "帯電した壁（左の端）の近くの電位（壁の電位に対する割合）。横は壁から 20 nm まで、縦は塩の濃度 0.1–1000 mol/m³（対数）",
            (160, 128),
            (0.0, 1.0),
            |x, y| {
                let kappa = 1.0 / reach(10.0_f64.powf(4.0 * y - 1.0)).unwrap_or(f64::NAN);
                drop(volts, kappa, 2.0e-8 * x) / volts
            },
        )?],
        series: vec![
            curve(
                "potential_near_the_wall",
                "distance (nm)",
                "potential (V)",
                (0.0, 8e9 * far, 60),
                |x| drop(volts, 1.0 / far, x * 1e-9),
            ),
            curve(
                "speed_in_a_field",
                "log10 of radius over reach",
                "speed in 1000 V/m (um/s)",
                (-1.5, 3.0, 40),
                |r| 1e9 * pull(volts, 10.0_f64.powf(r)),
            ),
        ],
        checks: vec![
            measured(
                "reach of a charge in 0.01 mol/L salt water (nm)",
                L,
                "3.04",
                1e9 * reach(10.0)?,
                3.04,
                0.01,
            ),
            converged(
                "largest gap between grid and closed form at 100 mV (mV)",
                L,
                "Gouy (1910) and Chapman (1913)",
                1e3 * gap,
                0.0,
                0.1,
            ),
            converged(
                "charge in the water over the charge of the wall (1)",
                L,
                "the layer is neutral as a whole",
                cloud / charge,
                1.0,
                1e-3,
            ),
            measured(
                "speed of a particle at 30 mV in 1000 V/m (um/s)",
                E,
                "about 23: 0.78 um cm / V s per 10 mV",
                1e9 * thin,
                23.4,
                0.3,
            ),
            converged(
                "large over small particles, speed in a field (1)",
                E,
                "3/2 between Smoluchowski and Hueckel; Henry (1931) joins them",
                pull(0.03, 1e4) / pull(0.03, 1e-3),
                thin / thick,
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}

fn emulsions(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-23-006"];
    const S: &[&str] = &["PH-23-007"];
    const K: &[&str] = &["PH-23-008"];
    let power = p.si_value("soft.existing_s23_a.stirring")?;
    let angle = p.si_value("soft.existing_s23_a.wetting")?;
    let drop = |power: f64| {
        emulsion::kolmogorov_hinze_max_diameter(Q::new(0.01), Q::new(1000.0), Q::new(power), 0.725)
            .map_or(f64::NAN, |d| d.value())
    };
    // Balance solved here: push of the eddies as large as the drop against its skin.
    let own = echo_lab::quick::root(1e-7, 1e-1, |d| {
        1000.0 * (1000.0_f64 * d).powf(2.0 / 3.0) * d / 0.01 - 0.725_f64.powf(5.0 / 3.0)
    })?;
    let rise = |r: f64| {
        sedimentation::stokes_creaming_velocity(
            Q::new(r),
            Q::new(1000.0),
            Q::new(920.0),
            Q::new(G),
            Q::new(1.0e-3),
        )
        .map_or(f64::NAN, |v| v.value().abs())
    };
    let crowded = |v: f64, share: f64| {
        sedimentation::richardson_zaki_velocity(Q::new(v), Q::new(share), 4.65)
            .map_or(f64::NAN, |v| v.value().abs())
    };
    // Glass of 10 cm, 20 % oil: cream line that moves up at the crowded speed.
    let bottle = |power: f64| {
        let v = crowded(rise(0.5 * drop(power)), 0.2);
        solve([0.0], 600.0, 400, move |_, y| {
            [if y[0] < 0.1 { v } else { 0.0 }]
        })
    };
    let here = bottle(power);
    let hold = |r: f64, angle: f64| {
        pickering::pickering_detachment_energy(Q::new(r), Q::new(0.05), Q::new(angle))
            .map_or(f64::NAN, |e| e.value() / KT)
    };
    let patch = PI * 1.0e-16 * 0.05 / KT;
    let press = emulsion::laplace_pressure(Q::new(0.01), Q::new(1.0e-6))
        .map_err(fail)?
        .value();
    Ok(LabOutput {
        series: vec![
            curve(
                "size_of_the_drops",
                "log10 of the stirring power (W/kg)",
                "log10 of the largest drop (m)",
                (power.log10() - 1.0, power.log10() + 1.0, 20),
                |e| drop(10.0_f64.powf(e)).log10(),
            ),
            path_curve(
                "cream_line",
                "time (s)",
                "clear layer at the bottom (m)",
                &here,
                0,
            ),
            curve(
                "hold_of_a_grain",
                "contact angle (rad)",
                "energy to pull a 10 nm grain off (kT)",
                (0.05, angle, 40),
                |a| hold(1.0e-8, a),
            ),
        ],
        checks: vec![
            converged(
                "largest drop at 1000 W/kg (um)",
                M,
                "eddies against surface tension (Kolmogorov 1949; Hinze 1955)",
                1e6 * drop(1000.0),
                1e6 * own,
                0.5,
            ),
            converged(
                "power of the stirring in the size of the drops (1)",
                M,
                "-2/5",
                log_slope(&[(1e2, drop(1e2)), (1e4, drop(1e4))]),
                -0.4,
                1e-6,
            ),
            measured(
                "extra pressure in an oil drop of 1 um (kPa)",
                M,
                "20: 2 x 0.01 N/m / 1 um",
                1e-3 * press,
                20.0,
                1e-9,
            ),
            measured(
                "rise of fat drops of 2 um radius in milk (mm per hour)",
                S,
                "about 2.5: cream gathers overnight; homogenised milk with 0.3 um stays mixed",
                3.6e6 * rise(2.0e-6),
                2.51,
                0.05,
            ),
            converged(
                "slowing by neighbours at 20 % oil (1)",
                S,
                "(1 - 0.2)^4.65 (Richardson and Zaki 1954)",
                crowded(1.0, 0.2),
                0.8_f64.powf(4.65),
                1e-9,
            ),
            analytic(
                "hold of a grain of 10 nm wetted evenly by oil and water (kT)",
                K,
                "covered patch pi r^2 times the tension: thousands of kT (Pickering 1907)",
                hold(1.0e-8, 0.5 * PI),
                patch,
                1e-9,
            ),
            invariant(
                "hold at 30 degrees over that at 90 degrees (1)",
                K,
                "(1 - cos 30)^2 = 0.018: only half-wetted grains protect",
                hold(1.0e-8, PI / 6.0) / hold(1.0e-8, 0.5 * PI),
                (1.0 - (PI / 6.0).cos()).powi(2),
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "soft.particles",
            title: "コロイド分散、凝集、ブラウン凝集",
            terms: &["PH-23-001", "PH-23-002", "PH-23-003"],
            params: &[
                "soft.existing_s23_a.particle",
                "soft.existing_s23_a.salt",
                "soft.existing_s23_a.surface_volts",
            ],
            run: particles,
        },
        Lab {
            id: "soft.double_layer",
            title: "電気二重層と電気泳動",
            terms: &["PH-23-014", "PH-23-015"],
            params: &[
                "soft.existing_s23_a.salt",
                "soft.existing_s23_a.surface_volts",
            ],
            run: layer,
        },
        Lab {
            id: "soft.emulsions",
            title: "乳化、エマルションの分離、ピッカリング安定化",
            terms: &["PH-23-006", "PH-23-007", "PH-23-008"],
            params: &[
                "soft.existing_s23_a.stirring",
                "soft.existing_s23_a.wetting",
            ],
            run: emulsions,
        },
    ]
}
