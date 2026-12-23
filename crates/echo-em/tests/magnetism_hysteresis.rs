//! Tests for Jiles-Atherton hysteresis (PH-07-022).

use echo_em::magnetism::hysteresis::JilesAtherton;
use echo_em::magnetism::{MagneticFieldStrength, MagnetismError, Magnetization};
use echo_em::plasma::constants::MU_0;

fn model(k: f64) -> JilesAtherton {
    JilesAtherton::new(
        Magnetization::new(1.0e6),
        MagneticFieldStrength::new(1000.0),
        MagneticFieldStrength::new(k),
        0.2,
        1.0e-4,
    )
    .expect("valid JA parameters")
}

/// Periodic loop: after enough sweeps the loop closes, the area/loss is positive,
/// remanence and coercivity have the right signs, and the area converges with step size.
#[test]
fn hysteresis_loop_closes_has_positive_loss_and_converges_with_step() {
    let ja = model(500.0);
    let hmax = MagneticFieldStrength::new(5000.0);
    let coarse = ja.sweep(hmax, 201, 8).expect("sweep");
    let fine = ja.sweep(hmax, 401, 8).expect("sweep");
    let ms = 1.0e6;
    assert!(
        fine.closure_error(ms) < 1e-6,
        "closure error {}",
        fine.closure_error(ms)
    );
    let loss = fine.loss_density().value();
    assert!(loss > 0.0, "loss {loss} must be positive");
    let (mr, hc) = fine.remanence_and_coercivity().expect("coercivity");
    assert!(mr.value() > 0.0, "M_r {} should be positive", mr.value());
    assert!(hc.value() > 0.0, "H_c {} should be positive", hc.value());
    assert!(
        mr.value() <= 1.0e6 && hc.value() <= 5000.0,
        "M_r {} H_c {} out of range",
        mr.value(),
        hc.value()
    );
    let loss_coarse = coarse.loss_density().value();
    let step_rel = (loss - loss_coarse).abs() / loss;
    println!(
        "hysteresis: closure_rel={:.3e}, loss={loss:.4} J/m^3, step_rel={step_rel:.3e}, Mr={:.1} A/m, Hc={:.1} A/m",
        fine.closure_error(ms),
        mr.value(),
        hc.value()
    );
    assert!(step_rel < 2e-3, "coarse {loss_coarse} fine {loss}");
    // The loop area is also positive and consistent with the loss density.
    assert!((MU_0 * fine.area_h_dm() - loss).abs() / loss < 1e-12);
}

/// Increasing the pinning coefficient k increases the loop area; in the k -> 0
/// reversible limit the loop area vanishes (checked through the normalized area).
#[test]
fn hysteresis_loss_decreases_to_zero_as_pinning_vanishes() {
    let hmax = MagneticFieldStrength::new(5000.0);
    let a500 = model(500.0)
        .sweep(hmax, 401, 8)
        .expect("sweep")
        .loss_density()
        .value();
    let a200 = model(200.0)
        .sweep(hmax, 401, 8)
        .expect("sweep")
        .loss_density()
        .value();
    let a50 = model(50.0)
        .sweep(hmax, 801, 8)
        .expect("sweep")
        .loss_density()
        .value();
    assert!(a500 > a200 && a200 > a50, "{a500} {a200} {a50}");
    assert!(a50 > 0.0);
    println!("losses J/m^3: k=500 {a500}, k=200 {a200}, k=50 {a50}");

    // k = 0: exact reversible branch; normalize by mu0 H_max M_s.
    let reversible = model(0.0).sweep(hmax, 401, 1).expect("reversible");
    let norm = MU_0 * hmax.value() * 1.0e6;
    let normalized = reversible.loss_density().value() / norm;
    assert!(
        normalized.abs() < 1e-9,
        "normalized reversible area {normalized}"
    );
    // Normalized area also shrinks with k -> 0.
    let norm50 = a50 / norm;
    assert!(
        norm50 > 0.0 && norm50 < 0.1,
        "normalized k=50 area {norm50}"
    );
}

/// Invalid parameters are rejected.
#[test]
fn hysteresis_rejects_invalid_parameters() {
    assert!(matches!(
        JilesAtherton::new(
            Magnetization::new(-1.0),
            MagneticFieldStrength::new(1000.0),
            MagneticFieldStrength::new(100.0),
            0.1,
            0.0
        ),
        Err(MagnetismError::InvalidParameter(_))
    ));
    assert!(matches!(
        JilesAtherton::new(
            Magnetization::new(1.0),
            MagneticFieldStrength::new(1000.0),
            MagneticFieldStrength::new(100.0),
            1.5,
            0.0
        ),
        Err(MagnetismError::InvalidParameter(_))
    ));
}
