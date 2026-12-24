//! Tests for room reverberation (`waves::room`).
//!
//! Reference values:
//! - the mean free path `4V/S` of a diffuse field, which the image sources must
//!   reproduce as the average wall hits per metre of path,
//! - the Eyring limit as `ᾱ → 0` reduces to Sabine,
//! - the decay rate of the image energy histogram against the Eyring `T60`.
//!
//! Terms: PH-17-011, PH-17-012, PH-17-013, PH-17-014, PH-17-015

use echo_acoustics::waves::room::{RectRoom, eyring_reverberation_time, sabine_reverberation_time};
use echo_core::units::{Area, Dimensionless, Length, Volume};

fn room(alpha: f64) -> RectRoom {
    RectRoom::new(
        [Length::new(5.0), Length::new(4.0), Length::new(3.0)],
        Dimensionless::new(alpha),
    )
}

#[test]
fn sabine_constant_and_units() {
    // V = 200 m³, A = 40 m²: T = 0.161 × 5 = 0.805 s.
    let t = sabine_reverberation_time(Volume::new(200.0), Area::new(40.0));
    assert!((t.value() - 0.805).abs() < 1e-12);
}

#[test]
fn eyring_reduces_to_sabine_for_small_absorption() {
    // −ln(1 − α)/α = 1 + α/2 + …, so the relative gap is about α/2.
    let r = room(0.01);
    let ts = sabine_reverberation_time(r.volume(), Area::new(r.surface().value() * 0.01));
    let te = eyring_reverberation_time(r.volume(), r.surface(), Dimensionless::new(0.01));
    let rel = (te.value() / ts.value() - 1.0).abs();
    assert!(rel < 0.01, "Eyring/Sabine gap {rel}");
    assert!(
        rel > 0.0,
        "the two formulas must differ at finite absorption"
    );
}

#[test]
fn image_sources_reproduce_the_mean_free_path() {
    // In a diffuse field the average wall hits per metre of path is S/(4V).
    let r = room(0.2);
    let src = [Length::new(1.3), Length::new(1.1), Length::new(0.9)];
    let rcv = [Length::new(3.7), Length::new(2.6), Length::new(2.1)];
    let imgs = r.image_sources(src, rcv, Length::new(150.0));
    let (mut hits, mut dist) = (0.0, 0.0);
    for im in &imgs {
        // Only well-separated distances, to avoid the nearest-image transient.
        if im.distance.value() > 60.0 {
            hits += im.reflections as f64;
            dist += im.distance.value();
        }
    }
    let rate = hits / dist;
    let expected = r.surface().value() / (4.0 * r.volume().value());
    let rel = (rate / expected - 1.0).abs();
    eprintln!("hits per metre {rate:.5}, S/(4V) {expected:.5}, relative gap {rel:.2e}");
    assert!(rel < 0.02, "hits per metre {rate} vs S/(4V) {expected}");
}

/// Decay rate (1/s) of the image energy envelope, from a least-squares fit of
/// `ln(Σ w/r²)` over arrival times 0.1 s to 0.3 s, together with the Eyring rate
/// `6 ln10 / T60`.
fn image_decay_and_eyring_rate(alpha: f64) -> (f64, f64) {
    // Energy decays by (1 − α) per wall hit, so the envelope falls as exp(−k t).
    let r = room(alpha);
    let c = 343.0;
    let src = [Length::new(1.3), Length::new(1.1), Length::new(0.9)];
    let rcv = [Length::new(3.7), Length::new(2.6), Length::new(2.1)];
    let rmax = 0.4 * c;
    let imgs = r.image_sources(src, rcv, Length::new(rmax));
    let t60 = eyring_reverberation_time(r.volume(), r.surface(), Dimensionless::new(alpha)).value();
    let k_eyring = 6.0 * core::f64::consts::LN_10 / t60;

    // Bin the image energy by arrival time.
    let dt = 0.01;
    let nb = (0.4 / dt) as usize;
    let mut bins = vec![0.0f64; nb];
    for im in &imgs {
        let t = im.distance.value() / c;
        let b = (t / dt) as usize;
        if b < nb {
            bins[b] += im.weight.value() / (im.distance.value().powi(2));
        }
    }
    let pts: Vec<(f64, f64)> = (10..30)
        .map(|b| ((b as f64 + 0.5) * dt, bins[b].ln()))
        .collect();
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let slope = sxy / sxx;
    (-slope, k_eyring)
}

#[test]
fn image_decay_approaches_eyring_for_small_absorption() {
    // As α → 0 the image decay must reduce to the Sabine/Eyring rate.
    let (image, eyring) = image_decay_and_eyring_rate(0.05);
    let rel = (image / eyring - 1.0).abs();
    eprintln!("alpha 0.05: image decay {image:.3}/s, Eyring {eyring:.3}/s, gap {rel:.3}");
    assert!(rel < 0.05, "decay rate gap {rel}");
}

#[test]
fn image_decay_at_larger_absorption_is_a_known_eyring_gap() {
    // At α = 0.2 the image sum decays more slowly than Eyring's diffuse-field
    // rate: E[(1−α)^h] is not (1−α)^{E h}. This is recorded, not hidden.
    let (image, eyring) = image_decay_and_eyring_rate(0.2);
    let ratio = image / eyring;
    eprintln!("alpha 0.2: image decay {image:.3}/s, Eyring {eyring:.3}/s, ratio {ratio:.3}");
    assert!((0.80..1.0).contains(&ratio), "image/Eyring ratio {ratio}");
}
