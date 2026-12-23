//! Tests for information measures, channel capacity and path attenuation
//! (PH-20-006, PH-20-007, PH-20-008, T-0235).
//!
//! Terms: PH-20-006, PH-20-007, PH-20-008

use echo_core::units::{Dimensionless, Frequency, InverseLength, Length, Power};
use echo_observer::measurement::attenuation::{
    attenuate_signal, beer_lambert_transmittance, path_transmittance,
};
use echo_observer::measurement::info::{
    awgn_capacity_per_sample, binary_symmetric_capacity, conditional_entropy_bits,
    joint_entropy_bits, marginal_x_entropy_bits, marginal_y_entropy_bits, mutual_information_bits,
    shannon_entropy_bits, shannon_entropy_nats, shannon_hartley_capacity,
};

fn close(a: f64, b: f64, rel: f64, what: &str) {
    let tol = rel * b.abs().max(1.0);
    assert!(
        (a - b).abs() <= tol,
        "{what}: got {a}, want {b} (tol {tol})"
    );
}

#[test]
fn shannon_entropy_matches_analytic_values_and_validates() {
    close(
        shannon_entropy_bits(&[0.125; 8]).unwrap(),
        3.0,
        1e-12,
        "uniform-8 bits",
    );
    close(
        shannon_entropy_bits(&[0.5, 0.5]).unwrap(),
        1.0,
        1e-12,
        "fair bit",
    );
    close(
        shannon_entropy_bits(&[0.5, 0.5, 0.0]).unwrap(),
        1.0,
        1e-12,
        "zero-prob term",
    );
    close(
        shannon_entropy_nats(&[0.125; 8]).unwrap(),
        8f64.ln(),
        1e-12,
        "uniform-8 nats",
    );
    close(
        shannon_entropy_bits(&[1.0, 0.0]).unwrap(),
        0.0,
        1e-12,
        "deterministic",
    );
    // Conversion: nats = bits * ln 2.
    let p = [0.1, 0.2, 0.3, 0.4];
    let bits = shannon_entropy_bits(&p).unwrap();
    let nats = shannon_entropy_nats(&p).unwrap();
    close(nats, bits * 2f64.ln(), 1e-12, "nat/bit conversion");

    assert!(shannon_entropy_bits(&[]).is_err());
    assert!(shannon_entropy_bits(&[0.5, 0.4]).is_err());
    assert!(shannon_entropy_bits(&[-0.1, 1.1]).is_err());
    assert!(shannon_entropy_bits(&[f64::NAN, 0.5]).is_err());
    assert!(shannon_entropy_nats(&[0.2, 0.2]).is_err());
}

#[test]
fn chain_rule_and_mutual_information_identities() {
    // Non-product joint distribution (3 x 2), sum = 1.
    let joint = vec![vec![0.12, 0.08], vec![0.18, 0.22], vec![0.15, 0.25]];
    let hxy = joint_entropy_bits(&joint).unwrap();
    let hx = marginal_x_entropy_bits(&joint).unwrap();
    let hy = marginal_y_entropy_bits(&joint).unwrap();
    let hy_given_x = conditional_entropy_bits(&joint).unwrap();
    let mi = mutual_information_bits(&joint).unwrap();

    // Chain rule H(X,Y) = H(X) + H(Y|X).
    close(hxy, hx + hy_given_x, 1e-12, "chain rule");
    // I(X;Y) = H(X) + H(Y) - H(X,Y) = H(Y) - H(Y|X).
    close(mi, hx + hy - hxy, 1e-12, "mutual info (a)");
    close(mi, hy - hy_given_x, 1e-12, "mutual info (b)");
    // Symmetry under transposition.
    let mut transposed = vec![vec![0.0; 3]; 2];
    for (i, row) in joint.iter().enumerate() {
        for (j, &p) in row.iter().enumerate() {
            transposed[j][i] = p;
        }
    }
    close(
        mutual_information_bits(&transposed).unwrap(),
        mi,
        1e-12,
        "mutual info symmetry",
    );
    close(
        joint_entropy_bits(&transposed).unwrap(),
        hxy,
        1e-12,
        "joint entropy symmetry",
    );
    assert!(mi > 0.0);
    assert!(mi <= hx.min(hy) + 1e-12);

    // Independent product distribution: I = 0 and H(X,Y) = H(X) + H(Y).
    let product = vec![vec![0.5 * 0.25, 0.5 * 0.75], vec![0.5 * 0.25, 0.5 * 0.75]];
    close(
        mutual_information_bits(&product).unwrap(),
        0.0,
        1e-12,
        "independent mutual info",
    );
    let hpx = marginal_x_entropy_bits(&product).unwrap();
    let hpy = marginal_y_entropy_bits(&product).unwrap();
    close(
        joint_entropy_bits(&product).unwrap(),
        hpx + hpy,
        1e-12,
        "independent additivity",
    );
    // Margin values: H(X)=1 bit, H(Y)=H_2(0.25).
    close(hpx, 1.0, 1e-12, "H(X)");
    let h2 = -(0.25f64 * 0.25f64.log2() + 0.75f64 * 0.75f64.log2());
    close(hpy, h2, 1e-12, "H(Y)");

    assert!(joint_entropy_bits(&[]).is_err());
    assert!(joint_entropy_bits(&[vec![0.5, 0.5], vec![0.2]]).is_err());
    assert!(joint_entropy_bits(&[vec![0.5, 0.2]]).is_err());
    assert!(mutual_information_bits(&[vec![-0.1, 1.1]]).is_err());
}

#[test]
fn binary_symmetric_and_gaussian_capacities_and_limits() {
    close(
        binary_symmetric_capacity(0.0).unwrap(),
        1.0,
        1e-12,
        "BSC p=0",
    );
    close(
        binary_symmetric_capacity(1.0).unwrap(),
        1.0,
        1e-12,
        "BSC p=1",
    );
    close(
        binary_symmetric_capacity(0.5).unwrap(),
        0.0,
        1e-12,
        "BSC p=0.5",
    );
    let p: f64 = 0.11;
    let want = 1.0 + p * p.log2() + (1.0 - p) * (1.0 - p).log2();
    close(
        binary_symmetric_capacity(p).unwrap(),
        want,
        1e-12,
        "BSC 0.11",
    );
    close(
        binary_symmetric_capacity(0.11).unwrap(),
        binary_symmetric_capacity(0.89).unwrap(),
        1e-12,
        "BSC symmetry",
    );
    assert!(binary_symmetric_capacity(-0.01).is_err());
    assert!(binary_symmetric_capacity(1.01).is_err());
    assert!(binary_symmetric_capacity(f64::NAN).is_err());

    // AWGN per real sample: 1/2 log2(1 + SNR).
    close(
        awgn_capacity_per_sample(Dimensionless::new(1.0)).unwrap(),
        0.5,
        1e-12,
        "AWGN SNR=1",
    );
    close(
        awgn_capacity_per_sample(Dimensionless::new(0.0)).unwrap(),
        0.0,
        1e-12,
        "AWGN SNR=0",
    );
    // Low-SNR limit: C ~ SNR / (2 ln 2).
    let small = 1e-8;
    let c_small = awgn_capacity_per_sample(Dimensionless::new(small)).unwrap();
    let want_small = small / (2.0 * 2f64.ln());
    assert!(
        (c_small - want_small).abs() <= 1e-7 * want_small,
        "low SNR: {c_small} vs {want_small}"
    );
    // High-SNR limit: C ~ 0.5 log2(SNR).
    let large = 1e12;
    let c_large = awgn_capacity_per_sample(Dimensionless::new(large)).unwrap();
    assert!(
        (c_large - 0.5 * large.log2()).abs() < 1e-11,
        "high SNR: {c_large}"
    );
    assert!(awgn_capacity_per_sample(Dimensionless::new(-1.0)).is_err());

    // Shannon-Hartley: B = 1 MHz, S/N = 1 -> 1 Mbit/s (card PH-20-007 §10).
    let c =
        shannon_hartley_capacity(Frequency::new(1.0e6), Power::new(1.0), Power::new(1.0)).unwrap();
    close(c, 1.0e6, 1e-12, "Shannon-Hartley 1 MHz S/N=1");
    let c2 =
        shannon_hartley_capacity(Frequency::new(2.0e6), Power::new(1.0), Power::new(1.0)).unwrap();
    close(c2, 2.0 * c, 1e-12, "bandwidth scaling");

    // Low-SNR limit C/B ~ S/(N ln 2).
    let b = 5000.0;
    let low =
        shannon_hartley_capacity(Frequency::new(b), Power::new(1e-8), Power::new(1.0)).unwrap();
    let want_low = b * 1e-8 / 2f64.ln();
    assert!(
        (low - want_low).abs() <= 1e-7 * want_low,
        "Shannon-Hartley low SNR: {low} vs {want_low}"
    );

    // High-SNR doubling of signal power adds ~B bits/s.
    let x = 1e12;
    let c1 = shannon_hartley_capacity(Frequency::new(b), Power::new(x), Power::new(1.0)).unwrap();
    let c2 =
        shannon_hartley_capacity(Frequency::new(b), Power::new(2.0 * x), Power::new(1.0)).unwrap();
    assert!(
        (c2 - c1 - b).abs() < 1e-8 * b,
        "high SNR increment {}",
        c2 - c1
    );

    assert!(
        shannon_hartley_capacity(Frequency::new(0.0), Power::new(1.0), Power::new(1.0)).is_err()
    );
    assert!(
        shannon_hartley_capacity(Frequency::new(1.0), Power::new(-1.0), Power::new(1.0)).is_err()
    );
    assert!(
        shannon_hartley_capacity(Frequency::new(1.0), Power::new(1.0), Power::new(0.0)).is_err()
    );
}

#[test]
fn beer_lambert_transmittance_is_exponential_and_linear_input_checks() {
    let mu = InverseLength::new(0.1);
    let l = Length::new(3.0);
    let t = beer_lambert_transmittance(mu, l).unwrap().value();
    close(t, (-0.3f64).exp(), 1e-12, "Beer-Lambert");
    close(
        beer_lambert_transmittance(InverseLength::new(0.0), l)
            .unwrap()
            .value(),
        1.0,
        1e-12,
        "zero attenuation",
    );
    close(
        beer_lambert_transmittance(mu, Length::new(0.0))
            .unwrap()
            .value(),
        1.0,
        1e-12,
        "zero length",
    );

    let attenuated = attenuate_signal(Dimensionless::new(5.0), mu, l)
        .unwrap()
        .value();
    close(
        attenuated,
        5.0 * (-0.3f64).exp(),
        1e-12,
        "attenuated intensity",
    );

    // Piecewise path: mu*L = 0.2 + 0.2 + 0.2 = 0.6.
    let coeffs = [
        InverseLength::new(0.1),
        InverseLength::new(0.2),
        InverseLength::new(0.05),
    ];
    let lengths = [Length::new(2.0), Length::new(1.0), Length::new(4.0)];
    let piecewise = path_transmittance(&coeffs, &lengths).unwrap().value();
    close(piecewise, (-0.6f64).exp(), 1e-12, "piecewise path");
    // Splitting a homogeneous path into two segments gives the same result.
    let split = path_transmittance(
        &[InverseLength::new(0.1), InverseLength::new(0.1)],
        &[Length::new(1.0), Length::new(2.0)],
    )
    .unwrap()
    .value();
    let whole = beer_lambert_transmittance(InverseLength::new(0.1), Length::new(3.0))
        .unwrap()
        .value();
    close(split, whole, 1e-15, "split path");
    close(
        path_transmittance(&[], &[]).unwrap().value(),
        1.0,
        1e-15,
        "empty path",
    );

    assert!(beer_lambert_transmittance(InverseLength::new(-0.1), l).is_err());
    assert!(beer_lambert_transmittance(mu, Length::new(-1.0)).is_err());
    assert!(beer_lambert_transmittance(InverseLength::new(f64::NAN), l).is_err());
    assert!(attenuate_signal(Dimensionless::new(f64::INFINITY), mu, l).is_err());
    assert!(path_transmittance(&[mu], &[l, l]).is_err());
    assert!(path_transmittance(&[InverseLength::new(-0.1)], &[l]).is_err());
}
