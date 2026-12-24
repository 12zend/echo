//! Radiation of a hot lava surface: Stefan–Boltzmann, Wien, the visible band, colour, cooling.
//!
//! Reference values:
//! - σ: CODATA 2018 `5.670374419×10⁻⁸ W m⁻² K⁻⁴`.
//! - Exitance and band fractions: Simpson quadrature of `π L_λ` (independent of the series in `radiation.rs`).
//! - Wien peak: a golden-section search of the spectral radiance (independent of `b / T`).
//! - Chromaticity at 3000 K: the CIE 1931 2° Planckian-locus value `(0.4369, 0.4041)`, recalled from
//!   the standard tables; the table itself was not opened for this test, so the tolerance is 2e-3.
//! - Radiative cooling: an RK4 integrator against the closed form.
//!
//! The image test is `#[ignore]`; run it with `cargo test -p echo-geo --test volcanic_radiation -- --ignored`.
//!
//! Terms: PH-13-011

use echo_core::spectral::spectrum::Spectrum;
use echo_core::spectral::xyz::spectrum_to_xyz;
use echo_core::units::{Length, Temperature, Time};
use echo_geo::volcanic::ArealHeatCapacity;
use echo_geo::volcanic::radiation::{
    VISIBLE_MAX, VISIBLE_MIN, band_exitance_quadrature, blackbody_chromaticity, blackbody_exitance,
    crack_exitance, linear_srgb_from_xyz, planck_radiance, radiative_cooling_closed,
    radiative_cooling_rk4, srgb_encode, stefan_boltzmann, visible_fraction, wien_peak,
};

fn t(k: f64) -> Temperature {
    Temperature::new(k)
}

#[test]
fn stefan_boltzmann_constant_matches_codata() {
    let s = stefan_boltzmann();
    assert!(
        (s - 5.670_374_419e-8).abs() / 5.670_374_419e-8 < 1e-8,
        "sigma {s}"
    );
}

#[test]
fn exitance_matches_quadrature_of_planck_spectrum() {
    // The tails beyond 0.05 µm and 1 mm are negligible at 1473 K; the 1 mm tail is ~1e-7.
    let temp = t(1473.0);
    let quad = band_exitance_quadrature(temp, Length::new(0.05e-6), Length::new(1.0e-3), 400_000)
        .unwrap()
        .value();
    let closed = blackbody_exitance(temp).value();
    println!(
        "exitance at 1473 K: quadrature {quad:.6e}, sigma T^4 {closed:.6e}, rel {:.3e}",
        (quad - closed).abs() / closed
    );
    assert!(
        (quad - closed).abs() / closed < 1e-4,
        "quad {quad} closed {closed}"
    );
}

#[test]
fn visible_fraction_from_series_matches_quadrature() {
    for &kelvin in &[1273.0, 1473.0] {
        let temp = t(kelvin);
        let series = visible_fraction(temp).value();
        let quad = band_exitance_quadrature(
            temp,
            Length::new(VISIBLE_MIN),
            Length::new(VISIBLE_MAX),
            2000,
        )
        .unwrap()
        .value()
            / blackbody_exitance(temp).value();
        assert!(
            (series - quad).abs() / quad < 1e-6,
            "T {kelvin}: series {series} quad {quad}"
        );
        println!(
            "visible fraction at {kelvin} K: {:.5} % (series), {:.5} % (quadrature)",
            100.0 * series,
            100.0 * quad
        );
    }
}

#[test]
fn wien_peak_is_the_maximum_of_the_spectral_radiance() {
    let temp = t(1473.0);
    // Golden-section search for the maximum of L_λ between 1 and 3 µm (unimodal there).
    let f = |lam: f64| planck_radiance(Length::new(lam), temp).value();
    let (mut a, mut b) = (1.0e-6_f64, 3.0e-6_f64);
    let g = (5.0_f64.sqrt() - 1.0) / 2.0;
    for _ in 0..200 {
        let c = b - g * (b - a);
        let d = a + g * (b - a);
        if f(c) > f(d) {
            b = d;
        } else {
            a = c;
        }
    }
    let peak = 0.5 * (a + b);
    let wien = wien_peak(temp).value();
    assert!(
        (peak - wien).abs() / wien < 1e-6,
        "numeric {peak} Wien {wien}"
    );
    println!("Wien peak at 1473 K: {:.4} µm", wien * 1e6);
}

#[test]
fn planckian_chromaticity_at_3000_k_and_monotone_with_temperature() {
    let (x, y) = blackbody_chromaticity(t(3000.0)).unwrap();
    println!("3000 K chromaticity: x {x:.5}, y {y:.5} (recalled table 0.4369, 0.4041)");
    assert!((x - 0.4369).abs() < 2e-3, "x {x}");
    assert!((y - 0.4041).abs() < 2e-3, "y {y}");
    let xs: Vec<f64> = [1273.0, 1473.0, 2000.0, 3000.0, 6500.0]
        .iter()
        .map(|&k| blackbody_chromaticity(t(k)).unwrap().0)
        .collect();
    assert!(
        xs.windows(2).all(|w| w[0] > w[1]),
        "x not decreasing with T: {xs:?}"
    );
}

#[test]
fn d65_white_maps_to_srgb_white() {
    let rgb = linear_srgb_from_xyz([0.950_47, 1.0, 1.088_83]);
    for c in rgb {
        assert!((c - 1.0).abs() < 1e-4, "{rgb:?}");
    }
    assert!((srgb_encode(1.0) - 1.0).abs() < 1e-12);
    assert!((srgb_encode(0.0)).abs() < 1e-12);
}

#[test]
fn hot_surface_is_red_and_dim_visible_energy_is_small() {
    // A 1473 K surface: red dominates, blue is weak; visible energy is a small fraction.
    let (x, y) = blackbody_chromaticity(t(1473.0)).unwrap();
    assert!(x > 0.5 && y > 0.3 && x > y, "xy ({x}, {y})");
    let spec_points: Vec<(Length, f64)> = (360..=830)
        .map(|nm| {
            let lam = Length::new(nm as f64 * 1e-9);
            (lam, planck_radiance(lam, t(1473.0)).value())
        })
        .collect();
    let spectrum = Spectrum::new(&spec_points).unwrap();
    let xyz = spectrum_to_xyz(&spectrum);
    let rgb = linear_srgb_from_xyz(xyz);
    assert!(rgb[0] > rgb[1] && rgb[1] > rgb[2], "rgb {rgb:?}");
}

#[test]
fn crack_exitance_interpolates_between_interior_and_crust() {
    use echo_core::units::Dimensionless;
    let (interior, crust, eps) = (t(1473.0), t(900.0), 0.9);
    let m = |f: f64| {
        crack_exitance(Dimensionless::new(f), interior, crust, eps)
            .unwrap()
            .value()
    };
    let s = stefan_boltzmann();
    assert!((m(1.0) - s * 1473.0f64.powi(4)).abs() / m(1.0) < 1e-12);
    assert!((m(0.0) - s * eps * 900.0f64.powi(4)).abs() / m(0.0) < 1e-12);
    // Linear in the open fraction.
    assert!((m(0.5) - 0.5 * (m(0.0) + m(1.0))).abs() / m(0.5) < 1e-12);
    assert!(crack_exitance(Dimensionless::new(1.2), interior, crust, eps).is_err());
}

#[test]
fn radiative_cooling_rk4_matches_closed_form_and_energy_budget() {
    // Surface layer: ρ = 2700, c_p = 1200, h = 0.5 m, ε = 0.9, from 1473 K for one hour.
    let c = ArealHeatCapacity::new(2700.0 * 1200.0 * 0.5);
    let (t0, eps, duration) = (t(1473.0), 0.9, 3600.0);
    let run = radiative_cooling_rk4(t0, eps, c, Time::new(duration), 2000).unwrap();
    let exact = radiative_cooling_closed(t0, eps, c, Time::new(duration))
        .unwrap()
        .value();
    let num = run.temperature.value();
    println!(
        "RK4 2000 steps {num:.9} K vs closed {exact:.9} K, rel {:.3e}",
        (num - exact).abs() / exact
    );
    assert!(
        (num - exact).abs() / exact < 1e-8,
        "RK4 {num} closed {exact}"
    );
    // Energy budget: the drop in stored energy equals the radiated energy.
    let stored_drop = c.value() * (1473.0 - num);
    let radiated = run.radiated_per_area.value();
    assert!(
        (radiated - stored_drop).abs() / stored_drop < 1e-6,
        "radiated {radiated} stored {stored_drop}"
    );
    println!("radiative cooling 1473 K -> {num:.2} K after 1 h (closed form {exact:.2} K)");
}

#[test]
fn rk4_error_falls_with_step_count() {
    let c = ArealHeatCapacity::new(1.0e6);
    let t0 = t(1473.0);
    let exact = radiative_cooling_closed(t0, 0.9, c, Time::new(3600.0))
        .unwrap()
        .value();
    let err = |steps: usize| {
        let v = radiative_cooling_rk4(t0, 0.9, c, Time::new(3600.0), steps)
            .unwrap()
            .temperature
            .value();
        (v - exact).abs()
    };
    let e1 = err(10);
    let e2 = err(20);
    let e3 = err(40);
    // RK4 is fourth order: halving the step divides the error by 16 asymptotically. At these step
    // counts the ratio is still above 16 and decreases towards it (measured 29, then 25).
    let r1 = e1 / e2;
    let r2 = e2 / e3;
    println!("RK4 error ratios: {r1:.3} (10→20), {r2:.3} (20→40)");
    assert!(r2 < r1, "ratio does not approach 16: {r1} then {r2}");
    assert!(r2 > 15.0 && r2 < 30.0, "ratio {r2}");
}

#[test]
#[ignore = "writes a PNG under target/; run with --ignored"]
fn lava_glow_temperature_column_image() {
    use std::io::Write;

    // One column of panels, 1073 K (dark red) to 1473 K (orange-white); one global exposure factor.
    let temps = [1073.0, 1173.0, 1273.0, 1373.0, 1473.0];
    let mut linear: Vec<[f64; 3]> = Vec::new();
    for &k in &temps {
        let points: Vec<(Length, f64)> = (360..=830)
            .map(|nm| {
                let lam = Length::new(nm as f64 * 1e-9);
                (lam, planck_radiance(lam, t(k)).value())
            })
            .collect();
        let spectrum = Spectrum::new(&points).unwrap();
        linear.push(linear_srgb_from_xyz(spectrum_to_xyz(&spectrum)));
    }
    let peak = linear.iter().flatten().cloned().fold(0.0_f64, f64::max);
    let width = 60usize;
    let panel_h = 120usize;
    let height = panel_h * temps.len();
    let mut rows: Vec<u8> = Vec::with_capacity((1 + width * 3) * height);
    for y in 0..height {
        rows.push(0); // PNG filter type 0
        let rgb = linear[y / panel_h];
        let px = [0, 1, 2].map(|c| (255.0 * srgb_encode(rgb[c].max(0.0) / peak)).round() as u8);
        for _ in 0..width {
            rows.extend_from_slice(&px);
        }
    }
    let png = encode_png(width as u32, height as u32, &rows);
    let out = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/T-0282/lava_glow_column.png"
    );
    std::fs::create_dir_all(std::path::Path::new(out).parent().unwrap()).unwrap();
    std::fs::File::create(out).unwrap().write_all(&png).unwrap();
    println!("wrote {out}");
}

/// Minimal PNG encoder: stored (uncompressed) deflate blocks, CRC-32 and Adler-32 computed here.
fn encode_png(width: u32, height: u32, raw_rows: &[u8]) -> Vec<u8> {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc32(&body).to_be_bytes());
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw_rows.chunks(65535).collect();
    for (i, block) in blocks.iter().enumerate() {
        z.push(if i + 1 == blocks.len() { 1 } else { 0 });
        let len = block.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &v in raw_rows {
        a = (a + v as u32) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}
