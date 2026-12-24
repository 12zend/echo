//! Shaded-relief image of an eroded procedural landscape (T-0281, PH-13-013..015).
//!
//! The test is `#[ignore]`: it runs the 256² landscape for a few hundred steps and writes one
//! grey-scale hillshade PNG to `target/landscape/eroded_256.png` (not committed). Run it with
//! `cargo test -p echo-geo --test landscape_image -- --ignored --nocapture`.
//!
//! The image is a diagnostic of the elevation field, not a colour rendering: there is no
//! spectral colour in it, so no CIE conversion is involved.
//!
//! Terms: PH-13-013, PH-13-015

use echo_core::units::{Length, Time, Velocity};
use echo_geo::landscape::{Diffusivity, Landscape, LandscapeParams, value_noise_dem};
use std::path::PathBuf;

const N: usize = 256;
const CELL: f64 = 30.0;

/// CRC-32 (ISO 3309, as used by PNG).
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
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

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + u32::from(x)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

/// Encodes an 8-bit grey image as a PNG with stored (uncompressed) deflate blocks.
fn encode_grey_png(width: usize, height: usize, pixels: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity((width + 1) * height);
    for row in pixels.chunks(width) {
        raw.push(0); // filter: none
        raw.extend_from_slice(row);
    }
    let mut zlib = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (idx, block) in blocks.iter().enumerate() {
        let last = idx + 1 == blocks.len();
        zlib.push(u8::from(last));
        let len = block.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        png.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        png.extend_from_slice(&body);
        png.extend_from_slice(&crc32(&body).to_be_bytes());
    };
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 0, 0, 0, 0]); // 8 bit, grey, deflate, filter 0, no interlace
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &zlib);
    chunk(b"IEND", &[]);
    png
}

/// Lambertian hillshade of the elevation field, light from the north-west at 45°. The shading
/// values are stretched linearly to the full grey range for display only; the elevations are
/// not changed.
fn hillshade(z: &[f64], n: usize, cell: f64) -> Vec<u8> {
    let at = |i: usize, j: usize| z[j * n + i];
    let (lx, ly, lz) = (-1.0_f64, 1.0_f64, 1.0_f64);
    let norm_l = (lx * lx + ly * ly + lz * lz).sqrt();
    let mut shade = vec![0.0_f64; n * n];
    for j in 0..n {
        for i in 0..n {
            let il = i.saturating_sub(1);
            let ir = (i + 1).min(n - 1);
            let jd = j.saturating_sub(1);
            let ju = (j + 1).min(n - 1);
            let dzdx = (at(ir, j) - at(il, j)) / ((ir - il) as f64 * cell);
            let dzdy = (at(i, ju) - at(i, jd)) / ((ju - jd) as f64 * cell);
            let (nx_, ny_, nz_) = (-dzdx, -dzdy, 1.0);
            let norm_n = (nx_ * nx_ + ny_ * ny_ + nz_ * nz_).sqrt();
            shade[j * n + i] = (nx_ * lx + ny_ * ly + nz_ * lz) / (norm_n * norm_l);
        }
    }
    let (lo, hi) = shade
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    shade
        .iter()
        .map(|&v| (255.0 * (v - lo) / (hi - lo)).round() as u8)
        .collect()
}

#[test]
#[ignore = "writes an image; run with --ignored"]
fn eroded_landscape_hillshade_256() {
    let mut dem = value_noise_dem(
        N,
        N,
        Length::new(CELL),
        2026,
        Length::new(600.0),
        Length::new(4000.0),
        5,
    )
    .unwrap();
    for i in 0..N {
        dem.set_outlet(i, 0);
    }
    let params = LandscapeParams {
        uplift: Velocity::new(2.0e-8),
        erodibility: 5.0e-11,
        area_exponent_m: 0.5,
        slope_exponent_n: 1.0,
        hillslope_diffusivity: Diffusivity::new(5.0e-3),
        transport_length: Length::new(500.0),
    };
    let mut l = Landscape::new(dem, params).unwrap();
    let mut outflow = 0.0;
    for _ in 0..300 {
        outflow += l.step(Time::new(2.0e5)).unwrap().value();
    }
    assert!(outflow > 0.0, "sediment must leave through the outlet");

    let z: Vec<f64> = l.dem().heights().to_vec();
    let (min, max) = z
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    eprintln!("elevation range after the run: {min:.2} m .. {max:.2} m, outflow {outflow:.3e} m³");
    let pixels = hillshade(&z, N, CELL);
    let png = encode_grey_png(N, N, &pixels);

    let dir = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/landscape"
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("eroded_256.png");
    std::fs::write(&path, &png).unwrap();
    eprintln!("wrote {} ({} bytes)", path.display(), png.len());
    assert_eq!(
        &png[0..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    );
}
