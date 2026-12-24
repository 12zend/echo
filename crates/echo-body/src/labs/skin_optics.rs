//! Phenomenon labs of T-0384 (ADR-0008): skin optics and appearance.
//!
//! Every lab renders a camera patch from the spectral skin model and
//! compares the model output with an independent analytic value, conservation
//! law or numerical method.
//!
//! Terms: PH-15-033, PH-15-034, PH-15-035, PH-15-036, PH-15-038, PH-15-039,
//! PH-15-040, PH-15-041, PH-15-042, PH-15-043, PH-15-051

use echo_core::rng::Rng;
use echo_core::units::{Area, InverseLength, Length, Mass, Pressure, Time, Velocity, Volume};
use echo_lab::{Check, Evidence, Lab, LabError, LabOutput, Series};

use crate::skin_optics::aging;
use crate::skin_optics::bruise;
use crate::skin_optics::dehydration;
use crate::skin_optics::edema;
use crate::skin_optics::expression::{ActionUnit, au_offset, blendshape_displacement};
use crate::skin_optics::flushing;
use crate::skin_optics::hair;
use crate::skin_optics::optics::{SkinState, mottled, render_patch};
use crate::skin_optics::piloerection;
use crate::skin_optics::sunburn;
use crate::skin_optics::wound;
use crate::skin_optics::wrinkles;

const PATCH_W: usize = 160;
const PATCH_H: usize = 160;
const YEAR_S: f64 = 365.25 * 86_400.0;
const DAY_S: f64 = 86_400.0;

/// All labs of the skin_optics module.
///
/// Terms: PH-15-033, PH-15-034, PH-15-035, PH-15-036, PH-15-038, PH-15-039,
/// PH-15-040, PH-15-041, PH-15-042, PH-15-043, PH-15-051
pub fn labs() -> Vec<Lab> {
    vec![
        wound_lab(),
        bruise_lab(),
        edema_lab(),
        dehydration_lab(),
        sunburn_lab(),
        flushing_lab(),
        piloerection_lab(),
        expression_lab(),
        wrinkles_lab(),
        hair_lab(),
        aging_lab(),
    ]
}

fn wound_lab() -> Lab {
    Lab {
        id: "body.wound_healing",
        title: "創傷治癒：創傷面積の縮小と反応拡散の前線",
        terms: &["PH-15-033"],
        params: &["body.wound.healing.rate.scale"],
        run: wound_run,
    }
}

fn wound_run(p: &echo_params::ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-15-033"];
    let scale = p.get_f64("body.wound.healing.rate.scale")?;
    let base_rate = 2.0e-5 / DAY_S; // m^2 s^-1, card T0 order of magnitude (unverified)
    let rate = base_rate * scale;
    let area0 = 1.5e-4; // m^2, 1.5 cm^2 scene wound
    let day = 5.0;
    let remaining = wound::closed_area(Area::new(area0), rate, Time::new(day * DAY_S)).value();
    let fraction = wound::wound_fraction(Area::new(area0), Area::new(remaining));
    let radius_frac = fraction.sqrt().max(0.02);

    let image = render_patch(
        "wound_patch",
        "5 日後の創傷パッチ（カメラ色、半径方向に痂皮と再上皮化、周囲は健常皮膚）",
        PATCH_W,
        PATCH_H,
        |x, y| {
            let nx = (x as f64 + 0.5) / PATCH_W as f64 * 2.0 - 1.0;
            let ny = (y as f64 + 0.5) / PATCH_H as f64 * 2.0 - 1.0;
            let r = (nx * nx + ny * ny).sqrt();
            let base = SkinState::resting();
            let state = if r < radius_frac {
                let core = (1.0 - r / radius_frac).clamp(0.0, 1.0);
                // Scab in the centre (dark red-brown), pink new tissue at the rim.
                SkinState {
                    melanin: base.melanin * (1.3 + 0.7 * core),
                    oxy_hemoglobin: base.oxy_hemoglobin + 0.025 + 0.015 * core,
                    deoxy_hemoglobin: base.deoxy_hemoglobin + 0.01 + 0.02 * core,
                    biliverdin: 0.15 * core,
                    bilirubin: 0.12 * core,
                    scatter: 0.9 - 0.15 * core,
                }
            } else if r < radius_frac + 0.12 {
                // Inflammatory pink halo.
                SkinState {
                    melanin: base.melanin * 0.95,
                    oxy_hemoglobin: base.oxy_hemoglobin + 0.012,
                    deoxy_hemoglobin: base.deoxy_hemoglobin + 0.004,
                    biliverdin: 0.0,
                    bilirubin: 0.0,
                    scatter: 1.0,
                }
            } else {
                base
            };
            mottled(state, x, y)
        },
    )?;

    let mut area_series = Vec::new();
    for d in 0..=14 {
        let a = wound::closed_area(Area::new(area0), rate, Time::new(d as f64 * DAY_S));
        area_series.push((d as f64, a.value() * 1.0e4)); // m^2 -> cm^2
    }

    let check_area = {
        let a0 = Area::new(3.0e-4);
        let v = 2.0e-5 / DAY_S;
        let t = Time::new(7.0 * DAY_S);
        let value = wound::closed_area(a0, v, t).value();
        let expected = 3.0e-4 - v * t.value();
        Check::relative(
            "wound area at 7 d (m^2)",
            TERM,
            (
                Evidence::Analytic,
                "dA/dt = -v with constant v gives A = A0 - v t (card T0)",
            ),
            value,
            expected,
            1.0e-6,
        )
    };
    let check_front = {
        let d = 1.0e-6_f64; // m^2 s^-1 test value
        let r = 1.0_f64; // s^-1 test value
        let value = wound::fisher_kpp_front_speed(d, r)
            .map_err(echo_lab::lab_err)?
            .value();
        let expected = 2.0 * (d * r).sqrt();
        Check::relative(
            "Fisher-KPP front speed (m s^-1)",
            TERM,
            (
                Evidence::Analytic,
                "pulled front speed c = 2 sqrt(D r) for u_t = D u_xx + r u (1-u)",
            ),
            value,
            expected,
            1.0e-2,
        )
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "wound_area",
            "days (day)",
            "remaining area (cm^2)",
            area_series,
        )],
        checks: vec![check_area, check_front],
        warnings: vec!["創傷閉鎖の速さ v は一般的な目安で、臨床文献の値は未照合".into()],
        ..LabOutput::default()
    })
}

fn bruise_lab() -> Lab {
    Lab {
        id: "body.bruise",
        title: "内出血・あざ：血色素の分解段階と色の変化",
        terms: &["PH-15-034"],
        params: &["body.bruise.resorption.rate.scale"],
        run: bruise_run,
    }
}

fn bruise_run(p: &echo_params::ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-15-034"];
    let scale = p.get_f64("body.bruise.resorption.rate.scale")?;
    let k_resorb = scale / (10.0 * DAY_S);
    let rates = [
        scale / (2.0 * DAY_S),
        scale / (3.0 * DAY_S),
        scale / (4.0 * DAY_S),
    ];
    let panel_days = [0.0_f64, 2.0, 5.0, 9.0];
    let tile = 128usize;
    let width = tile * panel_days.len();
    let height = tile;
    let image = render_patch(
        "bruise_panels",
        "あざの時間変化（左から 0, 2, 5, 9 日、カメラ色）：赤→青紫→緑→黄",
        width,
        height,
        |px, py| {
            let panel = px / tile;
            let x = (px % tile) as f64 + 0.5;
            let y = py as f64 + 0.5;
            let day = panel_days[panel.min(panel_days.len() - 1)];
            let time = Time::new(day * DAY_S);
            let residual = bruise::residual_volume(Volume::new(1.0), k_resorb, time).value();
            let stages = bruise::stage_fractions([1.0, 0.0, 0.0, 0.0], rates, time);
            let cx = tile as f64 * 0.5;
            let r = (((x - cx) / (tile as f64 * 0.38)).powi(2)
                + ((y - cx) / (tile as f64 * 0.38)).powi(2))
            .sqrt()
            .min(1.0);
            let profile = (1.0 - r * r).max(0.0);
            let extra = 0.075 * residual * profile;
            let base = SkinState::resting();
            mottled(
                SkinState {
                    melanin: base.melanin,
                    oxy_hemoglobin: base.oxy_hemoglobin + extra * stages[0],
                    deoxy_hemoglobin: base.deoxy_hemoglobin + extra * stages[1],
                    biliverdin: base.biliverdin + 3.0 * extra * stages[2],
                    bilirubin: base.bilirubin + 3.0 * extra * stages[3],
                    scatter: base.scatter,
                },
                px,
                py,
            )
        },
    )?;

    let mut series = Vec::new();
    for (idx, name) in ["oxy", "deoxy", "biliverdin", "bilirubin"]
        .iter()
        .enumerate()
    {
        let mut pts = Vec::new();
        for d in 0..=14 {
            let s =
                bruise::stage_fractions([1.0, 0.0, 0.0, 0.0], rates, Time::new(d as f64 * DAY_S));
            pts.push((d as f64, s[idx]));
        }
        series.push(Series::new(
            *name,
            "days (day)",
            "pigment fraction (1)",
            pts,
        ));
    }

    let check_beer = {
        let value = bruise::transmittance_numeric(
            InverseLength::new(1000.0), // 10 cm^-1
            Length::new(0.001),         // 1 mm
        );
        let expected = (-1.0_f64).exp();
        Check::relative(
            "Beer-Lambert T at mu_a=10 cm^-1, d=1 mm",
            TERM,
            (
                Evidence::Analytic,
                "T = exp(-mu_a d) = exp(-1) = 0.3679 (card PH-15-034 §2)",
            ),
            value,
            expected,
            1.0e-6,
        )
    };
    let check_residual = {
        let k = 1.0 / (10.0 * DAY_S);
        let t = Time::new(5.0 * DAY_S);
        let value = bruise::residual_volume(Volume::new(1.0e-6), k, t).value();
        let expected = 1.0e-6 * (-k * t.value()).exp();
        Check::relative(
            "residual blood volume at 5 d (m^3)",
            TERM,
            (Evidence::Analytic, "V(t) = V0 exp(-k t) from dV/dt = -k V"),
            value,
            expected,
            1.0e-6,
        )
    };
    let check_conservation = {
        let s = bruise::stage_fractions([1.0, 0.0, 0.0, 0.0], rates, Time::new(7.0 * DAY_S));
        let sum = s.iter().sum::<f64>();
        Check::absolute(
            "stage fraction sum (1)",
            TERM,
            (
                Evidence::Invariant,
                "sequential stage conversion conserves total pigment (column sums zero)",
            ),
            sum,
            1.0,
            1.0e-9,
        )
    };

    Ok(LabOutput {
        images: vec![image],
        series,
        checks: vec![check_beer, check_residual, check_conservation],
        warnings: vec!["血色素の分解速度と吸収スペクトルは近似で、臨床文献の値は未照合".into()],
        ..LabOutput::default()
    })
}

fn edema_lab() -> Lab {
    Lab {
        id: "body.edema",
        title: "浮腫：Starling の式と組織体積の膨張",
        terms: &["PH-15-035"],
        params: &[
            "body.capillary.filtration.scale",
            "body.capillary.hydrostatic_pressure",
        ],
        run: edema_run,
    }
}

fn edema_run(p: &echo_params::ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-15-035"];
    let kf_scale = p.get_f64("body.capillary.filtration.scale")?;
    let p_c: Pressure = p.get("body.capillary.hydrostatic_pressure")?;
    let kf = 5.0e-12 * kf_scale; // m s^-1 Pa^-1
    let p_i0 = Pressure::new(-200.0); // Pa (~ -1.5 mmHg, card magnitude range)
    let pi_c = Pressure::new(25.0 * 133.322); // Pa (25 mmHg)
    let pi_i = Pressure::new(8.0 * 133.322); // Pa (8 mmHg)
    let sigma = 0.9;
    let surface_area = 0.05; // m^2 capillary surface in the element
    let compliance = 1.0e-9; // m^3 Pa^-1
    let lymph = 1.0e-4; // s^-1
    let v0 = Volume::new(1.0e-6); // 1 mL baseline interstitial volume
    let t = Time::new(4.0 * 3600.0);
    let v = edema::tissue_volume_after(
        v0,
        surface_area,
        kf,
        p_c,
        p_i0,
        sigma,
        pi_c,
        pi_i,
        lymph,
        compliance,
        t,
    );
    let delta = (v.value() - v0.value()).max(0.0);
    let swelling = (delta / 1.5e-6).clamp(0.0, 2.0);

    let image = render_patch(
        "edema_patch",
        "浮腫の皮膚パッチ（4 時間後、カメラ色）：中心の膨らみと蒼白な張り",
        PATCH_W,
        PATCH_H,
        |x, y| {
            let nx = (x as f64 + 0.5) / PATCH_W as f64 * 2.0 - 1.0;
            let ny = (y as f64 + 0.5) / PATCH_H as f64 * 2.0 - 1.0;
            let r2 = nx * nx + ny * ny;
            let bump = (-r2 / 0.18).exp();
            let height = swelling * 0.9 * bump;
            let dz_dx = height * (-2.0 * nx / 0.18);
            let dz_dy = height * (-2.0 * ny / 0.18);
            let shade = piloerection::height_field_shade(dz_dx, dz_dy, [-0.35, -0.45, 0.82]);
            let pale = 1.0 - 0.22 * swelling * bump;
            let base = SkinState::resting();
            mottled(
                SkinState {
                    melanin: base.melanin,
                    oxy_hemoglobin: base.oxy_hemoglobin * pale,
                    deoxy_hemoglobin: base.deoxy_hemoglobin * pale,
                    biliverdin: 0.0,
                    bilirubin: 0.0,
                    scatter: base.scatter * shade * (1.02 + 0.05 * swelling * bump),
                },
                x,
                y,
            )
        },
    )?;

    let mut volume_series = Vec::new();
    for h in 0..=24 {
        let vh = edema::tissue_volume_after(
            v0,
            surface_area,
            kf,
            p_c,
            p_i0,
            sigma,
            pi_c,
            pi_i,
            lymph,
            compliance,
            Time::new(h as f64 * 3600.0),
        );
        volume_series.push((h as f64, (vh.value() - v0.value()) * 1.0e6));
    }

    let check_equilibrium = {
        let p_eq = Pressure::new(p_c.value() - sigma * (pi_c.value() - pi_i.value()));
        let j = edema::starling_velocity(kf, p_c, p_eq, sigma, pi_c, pi_i).value();
        Check::absolute(
            "J_v at Starling equilibrium (m s^-1)",
            TERM,
            (
                Evidence::Analytic,
                "(P_c - P_i) = sigma (pi_c - pi_i) gives J_v = 0",
            ),
            j,
            0.0,
            1.0e-15,
        )
    };
    let check_sign = {
        let j = edema::starling_velocity(kf, p_c, p_i0, sigma, pi_c, pi_i).value();
        let sign = if j > 0.0 {
            1.0
        } else if j < 0.0 {
            -1.0
        } else {
            0.0
        };
        Check::absolute(
            "filtration sign (1 = outward)",
            TERM,
            (
                Evidence::Analytic,
                "capillary pressure above the Starling equilibrium gives filtration J_v > 0",
            ),
            sign,
            1.0,
            0.0,
        )
    };
    let check_volume = {
        let net = (p_c.value() - p_i0.value()) - sigma * (pi_c.value() - pi_i.value());
        let source = surface_area * kf * net;
        let stiffness = surface_area * kf / compliance + lymph;
        let expected = v0.value() + (source / stiffness) * (1.0 - (-stiffness * t.value()).exp());
        Check::relative(
            "tissue volume at 4 h (m^3)",
            TERM,
            (
                Evidence::Analytic,
                "dV/dt = source - stiffness (V - V0) integrates to V0 + (a/b)(1 - exp(-b t))",
            ),
            v.value(),
            expected,
            1.0e-6,
        )
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "tissue_volume_change",
            "time (h)",
            "interstitial volume change (mL)",
            volume_series,
        )],
        checks: vec![check_equilibrium, check_sign, check_volume],
        warnings: vec![
            "Starling の係数（K_f、組織コンプライアンス）は代表値で、文献の値は未照合".into(),
        ],
        ..LabOutput::default()
    })
}

fn dehydration_lab() -> Lab {
    Lab {
        id: "body.dehydration",
        title: "脱水：体水分量と皮膚の張り",
        terms: &["PH-15-036"],
        params: &["body.dehydration.water_fraction"],
        run: dehydration_run,
    }
}

fn dehydration_run(p: &echo_params::ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-15-036"];
    let f_w = p.get_f64("body.dehydration.water_fraction")?;
    let body_mass = Mass::new(70.0);
    let tbw = dehydration::total_body_water(body_mass, f_w);
    let loss_mass = Mass::new(1.4); // 2 % of 70 kg
    let ratio = dehydration::loss_ratio(loss_mass, tbw);
    let plasma = dehydration::plasma_volume_after(Volume::new(3.0e-3), ratio, 2.5);
    let plasma_ratio = plasma.value() / 3.0e-3;
    let turgor = dehydration::skin_turgor(ratio);
    let dryness = 1.0 - turgor;

    let image = render_patch(
        "dehydration_patch",
        "脱水時の皮膚パッチ（カメラ色）：張りの低下と細かな乾燥じわ",
        PATCH_W,
        PATCH_H,
        |x, y| {
            let nx = (x as f64 + 0.5) / PATCH_W as f64 * 2.0 - 1.0;
            let ny = (y as f64 + 0.5) / PATCH_H as f64 * 2.0 - 1.0;
            let line = ((nx * 18.0 + 0.7 * (ny * 3.0).sin()).sin() < -0.86) as u8 as f64;
            let shade = 1.0 - 0.20 * (0.35 + dryness) * line - 0.05 * dryness * ny.abs();
            let base = SkinState::resting();
            mottled(
                SkinState {
                    melanin: base.melanin * (1.02 + 0.08 * dryness),
                    oxy_hemoglobin: base.oxy_hemoglobin * (1.0 - 0.12 * dryness) * plasma_ratio,
                    deoxy_hemoglobin: base.deoxy_hemoglobin * (1.0 - 0.05 * dryness),
                    biliverdin: 0.0,
                    bilirubin: 0.0,
                    scatter: base.scatter * shade * (1.0 - 0.10 * dryness),
                },
                x,
                y,
            )
        },
    )?;

    let mut plasma_series = Vec::new();
    for i in 0..=20 {
        let r = i as f64 * 0.005;
        let vp = dehydration::plasma_volume_after(Volume::new(3.0e-3), r, 2.5);
        plasma_series.push((r * 100.0, vp.value() * 1.0e6)); // % loss vs mL
    }

    let check_tbw = {
        let value = dehydration::total_body_water(Mass::new(70.0), 0.6).value();
        Check::relative(
            "TBW for 70 kg and f_w = 0.6 (kg)",
            TERM,
            (
                Evidence::Analytic,
                "TBW = f_w M = 0.6 * 70 = 42 kg (card PH-15-036 §2)",
            ),
            value,
            42.0,
            1.0e-12,
        )
    };
    let check_loss = {
        let rate = 1.4 / DAY_S;
        let time = Time::new(5.0 * DAY_S);
        let value = dehydration::water_after_loss(Mass::new(42.0), rate, time).value();
        let expected = 42.0 - rate * time.value();
        Check::relative(
            "body water after 5 d of constant loss (kg)",
            TERM,
            (Evidence::Analytic, "dW/dt = -rate gives W = W0 - rate t"),
            value,
            expected,
            1.0e-6,
        )
    };
    let check_conservation = {
        let rate = 1.4 / DAY_S;
        let time = Time::new(5.0 * DAY_S);
        let remaining = dehydration::water_after_loss(Mass::new(42.0), rate, time).value();
        let lost = rate * time.value();
        let value = (remaining + lost) / 42.0;
        Check::absolute(
            "water mass conserved after 5 d of loss (1)",
            TERM,
            (
                Evidence::Invariant,
                "conservation: remaining body water + lost water = initial TBW (42 kg)",
            ),
            value,
            1.0,
            1.0e-9,
        )
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "plasma_volume_vs_loss",
            "body-water loss (%)",
            "plasma volume (mL)",
            plasma_series,
        )],
        checks: vec![check_tbw, check_loss, check_conservation],
        warnings: vec!["体水分量の割合 0.6 は成人男性の代表値で、原典の版・頁は未照合".into()],
        ..LabOutput::default()
    })
}

fn sunburn_lab() -> Lab {
    Lab {
        id: "body.sunburn",
        title: "日焼け・色素沈着：紅斑線量とメラニン応答",
        terms: &["PH-15-038"],
        params: &[
            "body.skin.erythema.threshold.scale",
            "body.skin.melanin.production.scale",
        ],
        run: sunburn_run,
    }
}

fn sunburn_run(p: &echo_params::ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-15-038"];
    let threshold_scale = p.get_f64("body.skin.erythema.threshold.scale")?;
    let melanin_scale = p.get_f64("body.skin.melanin.production.scale")?;
    let uvi = 8.0;
    let exposure = Time::new(1800.0);
    let e_ery = sunburn::erythemal_irradiance(uvi);
    let dose = sunburn::erythema_dose(e_ery, exposure);
    let h_med = 250.0 * threshold_scale; // J m^-2, provisional card value
    let level = sunburn::erythema_level(dose, h_med);
    let k_mel = 5.0e-4 * melanin_scale; // m^2 J^-1
    let k_d = 1.0 / (7.0 * DAY_S);
    let melanin = sunburn::melanin_after(1.0, e_ery, k_mel, k_d, exposure);
    let tan = (melanin - 1.0).max(0.0);

    let image = render_patch(
        "sunburn_patch",
        "30 分の UV 曝露（UVI 8）後の皮膚パッチ（カメラ色）：紅斑とメラニン",
        PATCH_W,
        PATCH_H,
        |x, y| {
            let nx = (x as f64 + 0.5) / PATCH_W as f64 * 2.0 - 1.0;
            let ny = (y as f64 + 0.5) / PATCH_H as f64 * 2.0 - 1.0;
            let spot = (-(nx * nx + ny * ny) / 0.35).exp();
            let base = SkinState::resting();
            mottled(
                SkinState {
                    melanin: base.melanin * (1.0 + 2.2 * tan * spot),
                    oxy_hemoglobin: base.oxy_hemoglobin * (1.0 + 0.9 * level * spot),
                    deoxy_hemoglobin: base.deoxy_hemoglobin * (1.0 + 0.35 * level * spot),
                    biliverdin: 0.0,
                    bilirubin: 0.0,
                    scatter: base.scatter,
                },
                x,
                y,
            )
        },
    )?;

    let mut melanin_series = Vec::new();
    let mut erythema_series = Vec::new();
    for i in 0..=24 {
        let t = Time::new(i as f64 * 300.0);
        let d = sunburn::erythema_dose(e_ery, t);
        erythema_series.push((i as f64 * 5.0, sunburn::erythema_level(d, h_med)));
        melanin_series.push((
            i as f64 * 5.0,
            sunburn::melanin_after(1.0, e_ery, k_mel, k_d, t),
        ));
    }

    let check_uvi = {
        let value = sunburn::erythemal_irradiance(8.0);
        Check::relative(
            "erythemal irradiance at UVI 8 (W m^-2)",
            TERM,
            (
                Evidence::Analytic,
                "UVI 8 = 8 * 0.025 = 0.20 W m^-2 (WHO/WMO definition, card §2)",
            ),
            value,
            0.20,
            1.0e-12,
        )
    };
    let check_time = {
        let value = sunburn::time_to_threshold(250.0, 0.20).value();
        Check::relative(
            "time to MED 250 J m^-2 at 0.20 W m^-2 (s)",
            TERM,
            (
                Evidence::Analytic,
                "H_MED / E_ery = 250 / 0.20 = 1250 s (card §2 numerical example)",
            ),
            value,
            1250.0,
            1.0e-6,
        )
    };
    let check_melanin = {
        let value = sunburn::melanin_after(1.0, 0.20, 5.0e-4, k_d, Time::new(1800.0));
        let e = 0.20;
        let t = 1800.0;
        let kd = k_d;
        let expected = 1.0 * (-kd * t).exp() + (5.0e-4 * e / kd) * (1.0 - (-kd * t).exp());
        Check::relative(
            "melanin after 1800 s at 0.20 W m^-2",
            TERM,
            (
                Evidence::Analytic,
                "solution of dM/dt = k_mel E - k_d M: M0 exp(-k_d t) + (k_mel E/k_d)(1-exp(-k_d t))",
            ),
            value,
            expected,
            1.0e-6,
        )
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "erythema",
                "time (min)",
                "erythema excess (1)",
                erythema_series,
            ),
            Series::new(
                "melanin",
                "time (min)",
                "relative melanin (1)",
                melanin_series,
            ),
        ],
        checks: vec![check_uvi, check_time, check_melanin],
        warnings: vec![
            "H_MED 250 J m^-2、k_mel、k_d は仮の値で、文献の値は未照合".into(),
            "作用スペクトルは UVI の重み付き照度として扱い、波長別の CIE 表は未実装".into(),
        ],
        ..LabOutput::default()
    })
}

fn flushing_lab() -> Lab {
    Lab {
        id: "body.flushing",
        title: "紅潮：Poiseuille 血流と皮膚血液体積分率",
        terms: &["PH-15-039"],
        params: &[
            "body.skin.perfusion.scale",
            "body.skin.baseline_blood_fraction",
        ],
        run: flushing_run,
    }
}

fn flushing_run(p: &echo_params::ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-15-039"];
    let perfusion = p.get_f64("body.skin.perfusion.scale")?;
    let baseline = p.get_f64("body.skin.baseline_blood_fraction")?;
    let phi_b = flushing::blood_fraction(baseline, perfusion);
    let oxy_frac = 0.7;
    let deoxy_frac = 0.3;

    let image = render_patch(
        "flushing_patch",
        "紅潮の皮膚パッチ（カメラ色、中心ほど血管拡張が強い）",
        PATCH_W,
        PATCH_H,
        |x, y| {
            let nx = (x as f64 + 0.5) / PATCH_W as f64 * 2.0 - 1.0;
            let ny = (y as f64 + 0.5) / PATCH_H as f64 * 2.0 - 1.0;
            let center = (-(nx * nx + ny * ny) / 0.4).exp();
            let blood = phi_b * (0.55 + 0.75 * center);
            let base = SkinState::resting();
            mottled(
                SkinState {
                    melanin: base.melanin,
                    oxy_hemoglobin: blood * oxy_frac,
                    deoxy_hemoglobin: blood * deoxy_frac,
                    biliverdin: 0.0,
                    bilirubin: 0.0,
                    scatter: base.scatter,
                },
                x,
                y,
            )
        },
    )?;

    let mut series = Vec::new();
    for g in [0.5_f64, 0.75, 1.0, 1.5, 2.0, 2.5] {
        series.push((g, flushing::blood_fraction(baseline, g)));
    }

    let pressure_drop = Pressure::new(1333.22); // 10 mmHg
    let viscosity = 3.0e-3; // Pa s, card approximate value (unverified)
    let length = Length::new(1.0e-3); // 1 mm vessel
    let r0 = 1.0e-5; // 10 um
    let analytic = |r: f64| {
        std::f64::consts::PI * r.powi(4) * pressure_drop.value()
            / (8.0 * viscosity * length.value())
    };
    let check_flow = {
        let value = flushing::poiseuille_flow(pressure_drop, Length::new(r0), viscosity, length);
        Check::relative(
            "Poiseuille flow for r=10 um (m^3 s^-1)",
            TERM,
            (
                Evidence::Analytic,
                "Hagen-Poiseuille Q = pi r^4 dP / (8 mu L) (numerical velocity-profile integral)",
            ),
            value,
            analytic(r0),
            1.0e-6,
        )
    };
    let check_ratio = {
        let value =
            flushing::poiseuille_flow(pressure_drop, Length::new(2.0 * r0), viscosity, length);
        Check::relative(
            "Poiseuille flow with doubled radius (m^3 s^-1)",
            TERM,
            (
                Evidence::Analytic,
                "Q proportional to r^4, so doubling r multiplies the flow by 16",
            ),
            value,
            16.0 * analytic(r0),
            1.0e-6,
        )
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "blood_fraction",
            "dilation factor g (1)",
            "skin blood volume fraction (1)",
            series,
        )],
        checks: vec![check_flow, check_ratio],
        warnings: vec!["血液粘度 3e-3 Pa s は代表値で、原典の版・頁は未照合".into()],
        ..LabOutput::default()
    })
}

fn piloerection_lab() -> Lab {
    Lab {
        id: "body.piloerection",
        title: "立毛（鳥肌）：毛包の隆起と表面の陰影",
        terms: &["PH-15-040"],
        params: &[
            "body.piloerection.response.scale",
            "body.piloerection.follicle_height.scale",
        ],
        run: piloerection_run,
    }
}

fn piloerection_run(p: &echo_params::ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-15-040"];
    let response = p.get_f64("body.piloerection.response.scale")?;
    let height_scale = p.get_f64("body.piloerection.follicle_height.scale")?;
    let activation = (0.85 * response).clamp(0.0, 1.0);
    let radius = 0.8e-3; // 0.8 mm bump radius, test/scene geometry
    let base_h = 0.4e-3; // 0.4 mm bump height, unverified scene value
    let height = base_h * height_scale * activation;
    let patch_half = 4.0e-3; // 8 mm patch
    let spacing = 1.8e-3;
    let centers: Vec<(f64, f64)> = {
        let rng = Rng::new(0x5049_4c4f, 17);
        let mut out = Vec::new();
        for iy in 0..4 {
            for ix in 0..4 {
                let idx = (iy * 4 + ix) as u32;
                let jx = (rng.uniform_f64(idx, 0, 0) - 0.5) * 0.45e-3;
                let jy = (rng.uniform_f64(idx, 0, 1) - 0.5) * 0.45e-3;
                let cx = (ix as f64 - 1.5) * spacing + jx;
                let cy = (iy as f64 - 1.5) * spacing + jy;
                out.push((cx, cy));
            }
        }
        out
    };
    let height_at = |x: f64, y: f64| -> f64 {
        let mut z = 0.0_f64;
        for &(cx, cy) in &centers {
            let d = ((x - cx).powi(2) + (y - cy).powi(2)).sqrt();
            let zi = height * (1.0 - d / radius).clamp(0.0, 1.0);
            if zi > z {
                z = zi;
            }
        }
        z
    };

    let image = render_patch(
        "piloerection_patch",
        "立毛時の皮膚パッチ（カメラ色、光は左上）：不規則配置の円錐隆起と陰影",
        PATCH_W,
        PATCH_H,
        |x, y| {
            let nx = (x as f64 + 0.5) / PATCH_W as f64 * 2.0 - 1.0;
            let ny = (y as f64 + 0.5) / PATCH_H as f64 * 2.0 - 1.0;
            let px = nx * patch_half;
            let py = ny * patch_half;
            let eps = patch_half / PATCH_W as f64 * 0.5;
            let gx = (height_at(px + eps, py) - height_at(px - eps, py)) / (2.0 * eps);
            let gy = (height_at(px, py + eps) - height_at(px, py - eps)) / (2.0 * eps);
            let shade = piloerection::height_field_shade(gx, gy, [-0.45, -0.35, 0.82]);
            let base = SkinState::resting();
            mottled(
                SkinState {
                    melanin: base.melanin,
                    oxy_hemoglobin: base.oxy_hemoglobin,
                    deoxy_hemoglobin: base.deoxy_hemoglobin,
                    biliverdin: 0.0,
                    bilirubin: 0.0,
                    scatter: base.scatter * shade,
                },
                x,
                y,
            )
        },
    )?;

    let theta_max = 0.7 * response; // rad, provisional maximum tilt
    let mut tilt_series = Vec::new();
    for i in 0..=10 {
        let a = i as f64 / 10.0;
        tilt_series.push((a, piloerection::follicle_tilt(a, theta_max)));
    }

    let check_angle = {
        let h = Length::new(0.5e-3);
        let r = Length::new(1.0e-3);
        let value = piloerection::cone_slope_angle_numeric(h, r);
        let expected = 0.5_f64.atan();
        Check::relative(
            "cone slope angle for h=0.5 mm, R=1 mm (rad)",
            TERM,
            (
                Evidence::Analytic,
                "numerical gradient of z = h(1 - r/R) gives atan(h/R) = atan(0.5) = 26.57 deg",
            ),
            value,
            expected,
            1.0e-6,
        )
    };
    let check_zero = {
        let value = piloerection::follicle_tilt(0.0, 0.7);
        Check::absolute(
            "follicle tilt at activation 0 (rad)",
            TERM,
            (Evidence::Analytic, "theta = theta_max * a, so a=0 gives 0"),
            value,
            0.0,
            0.0,
        )
    };
    let check_coverage = {
        let h = Length::new(0.5e-3);
        let r = Length::new(1.0e-3);
        let value = piloerection::mean_normal_tilt(h, r);
        let expected = std::f64::consts::FRAC_PI_4 * (h.value() / r.value()).atan();
        Check::relative(
            "mean cone normal tilt over [-R,R]^2 (rad)",
            TERM,
            (
                Evidence::Analytic,
                "cone covers pi/4 of the square with constant tilt atan(h/R): mean = (pi/4) atan(h/R)",
            ),
            value,
            expected,
            1.0e-2,
        )
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "follicle_tilt",
            "muscle activation (1)",
            "follicle tilt (rad)",
            tilt_series,
        )],
        checks: vec![check_angle, check_zero, check_coverage],
        warnings: vec!["隆起の高さ・半径・最大傾き角は実験室の幾何で、生理の実測値は未照合".into()],
        ..LabOutput::default()
    })
}

fn expression_lab() -> Lab {
    Lab {
        id: "body.expression",
        title: "表情生成：表情筋の活性による線形ブレンドシェイプ",
        terms: &["PH-15-041"],
        params: &[
            "body.expression.muscle_force.scale",
            "body.expression.skin_stiffness.scale",
        ],
        run: expression_run,
    }
}

fn expression_run(p: &echo_params::ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-15-041"];
    let force = p.get_f64("body.expression.muscle_force.scale")?;
    let stiffness = p.get_f64("body.expression.skin_stiffness.scale")?;
    let unit = Length::new(5.0e-3); // 5 mm AU unit displacement (unverified)
    let w_smile = 0.9;
    let w_brow = 0.35;
    let (smile_dx, smile_dy) = au_offset(ActionUnit::MouthLift, w_smile, force, stiffness, unit);
    let (_, brow_dy) = au_offset(ActionUnit::BrowRaise, w_brow, force, stiffness, unit);

    let patch_half = 0.04; // 8 cm patch across the eyes and mouth
    let image = render_patch(
        "expression_patch",
        "表情（笑い＋眉上げ）の顔パッチ（カメラ色）：口角と眉の変位",
        PATCH_W,
        PATCH_H,
        |x, y| {
            let nx = (x as f64 + 0.5) / PATCH_W as f64 * 2.0 - 1.0;
            let ny = (y as f64 + 0.5) / PATCH_H as f64 * 2.0 - 1.0;
            let px = nx * patch_half;
            let py = ny * patch_half;
            let base = SkinState::resting();
            // Face oval mask.
            let face = (nx * nx / 0.82) + (ny * ny / 0.95) <= 1.0;
            if !face {
                // Hair/background around the face.
                return mottled(
                    SkinState {
                        melanin: 3.8,
                        oxy_hemoglobin: 0.0,
                        deoxy_hemoglobin: 0.0,
                        biliverdin: 0.0,
                        bilirubin: 0.0,
                        scatter: 0.55,
                    },
                    x,
                    y,
                );
            }
            // Eyes (dark almond shapes) and brows that shift with the brow AU.
            let eye_y = -0.03 + brow_dy * 0.0;
            let eye_l = ((px + 0.018) / 0.010).powi(2) + ((py - eye_y) / 0.004).powi(2);
            let eye_r = ((px - 0.018) / 0.010).powi(2) + ((py - eye_y) / 0.004).powi(2);
            let eye = eye_l < 1.0 || eye_r < 1.0;
            let brow_y = -0.018 + brow_dy * 0.6;
            let brow = (py - brow_y).abs() < 0.0025
                && px.abs() > 0.008
                && px.abs() < 0.032
                && (px.abs() - 0.02).abs() < 0.013;
            // Mouth: upper and lower lip line with corners lifted by the smile AU.
            let mouth_half = 0.020 + smile_dx * 0.25;
            let corner_lift = smile_dy * 0.8;
            let mx = px.abs();
            let mouth_center = 0.026
                - corner_lift
                    * if mouth_half > 0.0 {
                        mx / mouth_half
                    } else {
                        0.0
                    };
            let mouth_line = (py - mouth_center).abs() < 0.0018 && mx < mouth_half;
            let mouth_fill =
                ((py - mouth_center) / 0.0032).powi(2) + (mx / mouth_half).powi(2) < 1.0;
            let state = if eye {
                SkinState {
                    melanin: 5.0,
                    oxy_hemoglobin: 0.0,
                    deoxy_hemoglobin: 0.0,
                    biliverdin: 0.0,
                    bilirubin: 0.0,
                    scatter: 0.25,
                }
            } else if brow {
                SkinState {
                    melanin: 4.0,
                    oxy_hemoglobin: 0.0,
                    deoxy_hemoglobin: 0.0,
                    biliverdin: 0.0,
                    bilirubin: 0.0,
                    scatter: 0.4,
                }
            } else if mouth_line || mouth_fill {
                SkinState {
                    melanin: 2.2,
                    oxy_hemoglobin: 0.045,
                    deoxy_hemoglobin: 0.02,
                    biliverdin: 0.0,
                    bilirubin: 0.0,
                    scatter: 0.6,
                }
            } else {
                base
            };
            mottled(state, x, y)
        },
    )?;

    let mut series = Vec::new();
    for i in 0..=10 {
        let w = i as f64 / 10.0;
        let d = blendshape_displacement(w, force, stiffness, unit).value();
        series.push((w, d * 1.0e3));
    }

    let check_linearity = {
        let value = blendshape_displacement(0.5, 1.0, 1.0, Length::new(5.0e-3)).value();
        let expected = 0.5 * 5.0e-3;
        Check::relative(
            "blendshape displacement at w=0.5 (m)",
            TERM,
            (
                Evidence::Analytic,
                "d = w D_i is linear in w, so w=0.5 gives half of D_i = 2.5 mm",
            ),
            value,
            expected,
            1.0e-9,
        )
    };
    let check_zero = {
        let value = blendshape_displacement(0.0, 1.0, 1.0, Length::new(5.0e-3)).value();
        Check::absolute(
            "blendshape displacement at w=0 (m)",
            TERM,
            (
                Evidence::Analytic,
                "d = sum w_i D_i = 0 when all activations are zero",
            ),
            value,
            0.0,
            0.0,
        )
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "au_displacement",
            "activation w (1)",
            "displacement (mm)",
            series,
        )],
        checks: vec![check_linearity, check_zero],
        warnings: vec!["AU の単位変位 5 mm と FACS の対応は簡略化で、原典は未照合".into()],
        ..LabOutput::default()
    })
}

fn wrinkles_lab() -> Lab {
    Lab {
        id: "body.wrinkles",
        title: "皮膚の変形・しわ：薄膜座屈の波長と張力線",
        terms: &["PH-15-042"],
        params: &[
            "body.skin.stiffness_contrast.scale",
            "body.skin.tension_lines.scale",
        ],
        run: wrinkles_run,
    }
}

fn wrinkles_run(p: &echo_params::ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-15-042"];
    let contrast = p.get_f64("body.skin.stiffness_contrast.scale")?;
    let tension = p.get_f64("body.skin.tension_lines.scale")?;
    let thickness = Length::new(0.1e-3);
    let e_f = Pressure::new(1.0e6 * contrast);
    let e_s = Pressure::new(2.0e4);
    let lambda = wrinkles::wrinkle_wavelength(thickness, e_f, e_s)
        .map_err(echo_lab::lab_err)?
        .value();
    let strain = -0.02;
    let patch_half = 4.0e-3; // 8 mm patch
    let theta = 0.22 * tension; // tension lines rotate/tilt with strength
    // A sheet that keeps its length while it is shortened by e buckles into a sine of the
    // amplitude (lambda / pi) sqrt(e).
    let amplitude = lambda / std::f64::consts::PI * f64::sqrt(-strain);
    let image = render_patch(
        "wrinkles_patch",
        "皮膚のしわパッチ（カメラ色）：座屈波長と溝の陰影",
        PATCH_W,
        PATCH_H,
        |x, y| {
            let nx = (x as f64 + 0.5) / PATCH_W as f64 * 2.0 - 1.0;
            let ny = (y as f64 + 0.5) / PATCH_H as f64 * 2.0 - 1.0;
            let px = nx * patch_half;
            let py = ny * patch_half;
            let phase = 0.35 * (py * 2.4e3).sin();
            let u = px * theta.cos() + py * theta.sin();
            let phase_arg = std::f64::consts::TAU * u / lambda + phase;
            let grad_scale = std::f64::consts::TAU / lambda;
            let gx = amplitude * grad_scale * phase_arg.cos() * theta.cos();
            let gy = amplitude * grad_scale * phase_arg.cos() * theta.sin()
                + 0.35 * 2.4e3 * (py * 2.4e3).cos() * phase_arg.cos() * amplitude;
            let shade = piloerection::height_field_shade(gx, gy, [-0.45, -0.35, 0.82]);
            let base = SkinState::resting();
            mottled(
                SkinState {
                    melanin: base.melanin,
                    oxy_hemoglobin: base.oxy_hemoglobin,
                    deoxy_hemoglobin: base.deoxy_hemoglobin,
                    biliverdin: 0.0,
                    bilirubin: 0.0,
                    scatter: base.scatter * shade,
                },
                x,
                y,
            )
        },
    )?;

    let mut series = Vec::new();
    for factor in [0.2_f64, 0.5, 1.0, 2.0, 5.0] {
        let lam =
            wrinkles::wrinkle_wavelength(Length::new(0.1e-3), Pressure::new(1.0e6 * factor), e_s)
                .map_err(echo_lab::lab_err)?;
        series.push((factor, lam.value() * 1.0e3));
    }

    let check_formula = {
        let h = Length::new(0.1e-3);
        let value = wrinkles::wrinkle_wavelength(h, Pressure::new(1.0e6), Pressure::new(1.0e3))
            .map_err(echo_lab::lab_err)?
            .value();
        let expected = std::f64::consts::TAU * 0.1e-3 * (1000.0 / 3.0_f64).cbrt();
        Check::relative(
            "buckling wavelength at Ef/Es=1000, h=0.1 mm (m)",
            TERM,
            (
                Evidence::Analytic,
                "numerical minimisation of F(q)=q^2/12+Es/(2 Ef q) satisfies q^3=3Es/Ef, lambda=2 pi h (Ef/(3Es))^(1/3) = 4.357 mm (card §10)",
            ),
            value,
            expected,
            1.0e-3,
        )
    };
    let check_criterion = {
        let ok = wrinkles::wrinkle_present(-0.02) && !wrinkles::wrinkle_present(0.01);
        Check::absolute(
            "T0 wrinkle criterion: compression yes, tension no",
            TERM,
            (
                Evidence::Analytic,
                "groove appears only for compressive principal strain epsilon_1 < 0",
            ),
            if ok { 1.0 } else { 0.0 },
            1.0,
            0.0,
        )
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "wavelength_vs_contrast",
            "stiffness contrast factor (1)",
            "wavelength (mm)",
            series,
        )],
        checks: vec![check_formula, check_criterion],
        warnings: vec![
            "表皮の厚さ 0.1 mm と弾性率比は実験室の値で、加齢・部位差の実測は未照合".into(),
        ],
        ..LabOutput::default()
    })
}

fn hair_lab() -> Lab {
    Lab {
        id: "body.hair_nails",
        title: "毛髪・爪の成長：線形成長と毛周期の Markov 連鎖",
        terms: &["PH-15-043"],
        params: &["body.hair.growth_rate", "body.nail.growth_rate"],
        run: hair_run,
    }
}

fn hair_run(p: &echo_params::ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-15-043"];
    let v_hair: Velocity = p.get("body.hair.growth_rate")?;
    let v_nail: Velocity = p.get("body.nail.growth_rate")?;
    let elapsed = Time::new(90.0 * DAY_S);
    let hair_len = hair::length_after(Length::new(0.0), v_hair, elapsed).value();
    let nail_len = hair::length_after(Length::new(0.0), v_nail, elapsed).value();

    let image = render_patch(
        "hair_nail_patch",
        "90 日後の頭髪（左）と爪（右）のパッチ（カメラ色）：毛の伸びと爪先の白い部分",
        PATCH_W,
        PATCH_H,
        |x, y| {
            let nx = (x as f64 + 0.5) / PATCH_W as f64;
            let ny = (y as f64 + 0.5) / PATCH_H as f64;
            let base = SkinState::resting();
            if x < PATCH_W / 2 {
                // Left half: scalp with vertical hair strands growing upward.
                let local_x = (nx * 2.0) * 12.0;
                let strand = (local_x - local_x.round()).abs() < 0.18
                    && ((local_x.round() as i32).rem_euclid(3) != 0);
                let len_frac = (hair_len / 0.040).clamp(0.0, 0.92);
                if strand && ny > 0.95 - len_frac {
                    let lx = x;
                    return mottled(
                        SkinState {
                            melanin: 4.2 * (1.0 + 0.12 * ((y as f64) * 0.7).sin()),
                            oxy_hemoglobin: 0.0,
                            deoxy_hemoglobin: 0.0,
                            biliverdin: 0.0,
                            bilirubin: 0.0,
                            scatter: 0.5,
                        },
                        lx,
                        y,
                    );
                }
                return mottled(base, x, y);
            }
            // Right half: nail plate with a white distal free edge growing downward.
            let local_x = ((nx - 0.5) * 2.0 - 0.5) * 2.0;
            let local_y = (ny - 0.5) * 2.0;
            let in_nail = local_x.abs() < 0.55 && local_y.abs() < 0.75;
            if in_nail {
                let tip_frac = (nail_len / 0.025).clamp(0.0, 0.75);
                let is_tip = local_y > 0.75 - 2.0 * 0.75 * tip_frac;
                if is_tip {
                    return mottled(
                        SkinState {
                            melanin: 0.15,
                            oxy_hemoglobin: 0.004,
                            deoxy_hemoglobin: 0.002,
                            biliverdin: 0.0,
                            bilirubin: 0.02,
                            scatter: 1.12,
                        },
                        x,
                        y,
                    );
                }
                return mottled(
                    SkinState {
                        melanin: 0.35,
                        oxy_hemoglobin: 0.014,
                        deoxy_hemoglobin: 0.005,
                        biliverdin: 0.0,
                        bilirubin: 0.0,
                        scatter: 1.05,
                    },
                    x,
                    y,
                );
            }
            mottled(base, x, y)
        },
    )?;

    let rates = [
        1.0 / (1000.0 * DAY_S),
        1.0 / (20.0 * DAY_S),
        1.0 / (100.0 * DAY_S),
    ];
    let mut hair_series = Vec::new();
    let mut nail_series = Vec::new();
    let mut cycle_series = Vec::new();
    for d in [0.0_f64, 30.0, 60.0, 90.0, 180.0, 365.0] {
        let t = Time::new(d * DAY_S);
        hair_series.push((
            d,
            hair::length_after(Length::new(0.0), v_hair, t).value() * 1.0e3,
        ));
        nail_series.push((
            d,
            hair::length_after(Length::new(0.0), v_nail, t).value() * 1.0e3,
        ));
    }
    for d in [0.0_f64, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0] {
        let probs = hair::cycle_probabilities(rates, Time::new(d * DAY_S));
        cycle_series.push((d, probs[0]));
    }

    let check_hair_30 = {
        let v = velocity_from_mm_per_day(0.35);
        let value = hair::length_after(Length::new(0.0), v, Time::new(30.0 * DAY_S)).value();
        Check::relative(
            "hair length after 30 d at 0.35 mm/day (m)",
            TERM,
            (
                Evidence::Analytic,
                "L = L0 + v t = 0.35 mm/day * 30 day = 10.5 mm (card PH-15-043 §10)",
            ),
            value,
            0.0105,
            1.0e-9,
        )
    };
    let check_hair_365 = {
        let v = velocity_from_mm_per_day(0.35);
        let value = hair::length_after(Length::new(0.0), v, Time::new(365.0 * DAY_S)).value();
        Check::relative(
            "hair length after 365 d at 0.35 mm/day (m)",
            TERM,
            (
                Evidence::Analytic,
                "L = 0.35 mm/day * 365 day = 127.75 mm (card PH-15-043 §10)",
            ),
            value,
            0.12775,
            1.0e-9,
        )
    };
    let check_markov = {
        let expected = 20.0 / 1120.0;
        let value = hair::cycle_probabilities(rates, Time::new(20_000.0 * DAY_S));
        Check::relative(
            "hair-cycle stationary catagen probability",
            TERM,
            (
                Evidence::Analytic,
                "stationary vector of the three-state chain: p_i proportional to residence time tau_i; tau_c/tau_sum = 20/1120",
            ),
            value[1],
            expected,
            1.0e-3,
        )
    };
    let check_volume = {
        let value = hair::shaft_volume(Length::new(10.0e-3), Length::new(70.0e-6)).value();
        let expected = std::f64::consts::PI * (35.0e-6_f64).powi(2) * 10.0e-3;
        Check::relative(
            "cylindrical hair-shaft volume (m^3)",
            TERM,
            (
                Evidence::Analytic,
                "cylinder volume pi d^2 L / 4 = pi (35 um)^2 * 10 mm",
            ),
            value,
            expected,
            1.0e-6,
        )
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("hair_length", "time (day)", "hair length (mm)", hair_series),
            Series::new("nail_length", "time (day)", "nail length (mm)", nail_series),
            Series::new(
                "anagen_fraction",
                "time (day)",
                "anagen probability (1)",
                cycle_series,
            ),
        ],
        checks: vec![check_hair_30, check_hair_365, check_markov, check_volume],
        warnings: vec![
            "毛と爪の成長速度、毛周期の継続時間は一般的な目安で、文献の値は未照合".into(),
        ],
        ..LabOutput::default()
    })
}

fn velocity_from_mm_per_day(mm_per_day: f64) -> Velocity {
    Velocity::new(mm_per_day * 1.0e-3 / DAY_S)
}

fn aging_lab() -> Lab {
    Lab {
        id: "body.aging",
        title: "加齢変化：組織の弾性・毛の色素・血管コンプライアンス",
        terms: &["PH-15-051"],
        params: &[
            "body.aging.skin_elasticity.scale",
            "body.aging.hair_graying.scale",
            "body.aging.arterial_stiffness.scale",
        ],
        run: aging_run,
    }
}

fn aging_run(p: &echo_params::ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-15-051"];
    let skin_scale = p.get_f64("body.aging.skin_elasticity.scale")?;
    let gray_scale = p.get_f64("body.aging.hair_graying.scale")?;
    let artery_scale = p.get_f64("body.aging.arterial_stiffness.scale")?;
    let age_years = 60.0;
    let age = Time::new(age_years * YEAR_S);
    let tau_e = Time::new(70.0 * YEAR_S);
    let tau_gray = Time::new(50.0 * YEAR_S);
    let tau_artery = Time::new(60.0 * YEAR_S);
    let elasticity = aging::elasticity_factor(age, tau_e, skin_scale);
    let melanin = aging::hair_melanin_factor(age, tau_gray, gray_scale);
    let _compliance = aging::arterial_compliance_factor(age, tau_artery, artery_scale);

    let image = render_patch(
        "aging_patch",
        "60 歳の皮膚と毛のパッチ（カメラ色）：しわの増加と白髪化",
        PATCH_W,
        PATCH_H,
        |x, y| {
            let nx = (x as f64 + 0.5) / PATCH_W as f64 * 2.0 - 1.0;
            let ny = (y as f64 + 0.5) / PATCH_H as f64 * 2.0 - 1.0;
            // Hair strands in the upper-left background.
            let strand = nx < -0.3 && ((nx * 48.0 + 0.3 * (ny * 3.0).sin()).sin() > 0.72);
            if strand {
                return mottled(
                    SkinState {
                        melanin: 0.4 + 4.0 * melanin,
                        oxy_hemoglobin: 0.0,
                        deoxy_hemoglobin: 0.0,
                        biliverdin: 0.0,
                        bilirubin: 0.0,
                        scatter: 0.55,
                    },
                    x,
                    y,
                );
            }
            let loss = (1.0 - elasticity).clamp(0.0, 1.0);
            let wrinkle_wave = ((nx * 2.4 + ny * 0.5 + 0.35 * (ny * 2.2).sin()) * 1.4).sin();
            let shade = 1.0 - 0.16 * loss * (0.5 + 0.5 * wrinkle_wave) - 0.05 * loss * ny.abs();
            let age_spot =
                (((nx - 0.35) / 0.12).powi(2) + ((ny - 0.15) / 0.09).powi(2)).sqrt() < 1.0;
            let base = SkinState::resting();
            mottled(
                SkinState {
                    melanin: base.melanin * (1.0 + 0.35 * loss + if age_spot { 0.35 } else { 0.0 }),
                    oxy_hemoglobin: base.oxy_hemoglobin * (1.0 - 0.10 * loss),
                    deoxy_hemoglobin: base.deoxy_hemoglobin,
                    biliverdin: 0.0,
                    bilirubin: 0.0,
                    scatter: base.scatter * shade,
                },
                x,
                y,
            )
        },
    )?;

    let mut compliance_series = Vec::new();
    let mut elasticity_series = Vec::new();
    for a in [20.0_f64, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0] {
        let t = Time::new(a * YEAR_S);
        compliance_series.push((
            a,
            aging::arterial_compliance_factor(t, tau_artery, artery_scale),
        ));
        elasticity_series.push((a, aging::elasticity_factor(t, tau_e, skin_scale)));
    }

    let check_e1 = {
        let value = aging::elasticity_factor(Time::new(40.0), Time::new(40.0), 1.0);
        Check::relative(
            "elastic factor at a=40 yr, tau_E=40 yr",
            TERM,
            (
                Evidence::Analytic,
                "E_f(a) = E_f0 exp(-a/tau_E), a=40, tau_E=40 gives exp(-1)=0.3679 (card PH-15-051 §2)",
            ),
            value,
            0.36787944117144233,
            1.0e-4,
        )
    };
    let check_e2 = {
        let value = aging::elasticity_factor(Time::new(80.0), Time::new(40.0), 1.0);
        Check::relative(
            "elastic factor at a=80 yr, tau_E=40 yr",
            TERM,
            (
                Evidence::Analytic,
                "exp(-80/40) = exp(-2) = 0.1353 (card PH-15-051 §2)",
            ),
            value,
            0.1353352832366127,
            1.0e-4,
        )
    };
    let check_mass = {
        let generation = 1.0e-9; // kg s^-1
        let degradation = 1.0 / (30.0 * DAY_S);
        let t = Time::new(60.0 * DAY_S);
        let value = aging::tissue_mass_after(0.0, generation, degradation, t);
        let expected = generation / degradation * (1.0 - (-degradation * t.value()).exp());
        Check::relative(
            "T2 tissue mass balance at 60 d (kg)",
            TERM,
            (
                Evidence::Analytic,
                "dM/dt = generation - degradation M gives (gen/deg)(1 - exp(-deg t))",
            ),
            value,
            expected,
            1.0e-6,
        )
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "arterial_compliance",
                "age (yr)",
                "relative arterial compliance (1)",
                compliance_series,
            ),
            Series::new(
                "skin_elasticity",
                "age (yr)",
                "relative skin elasticity (1)",
                elasticity_series,
            ),
        ],
        checks: vec![check_e1, check_e2, check_mass],
        warnings: vec![
            "加齢曲線の時定数（tau_E=70 yr, tau_gray=50 yr, tau_artery=60 yr）は仮の値で未照合"
                .into(),
            "血管コンプライアンスは診断用の曲線で、直接は見えない".into(),
        ],
        ..LabOutput::default()
    })
}
