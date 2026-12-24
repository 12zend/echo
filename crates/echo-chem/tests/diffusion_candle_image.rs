//! Candle-sized diffusion flame image (PH-12-004, PH-12-009, PH-12-010), written to
//! `target/candle/candle_flame.png` (not committed). Run once in release:
//! `cargo test -p echo-chem --release --test diffusion_candle_image -- --ignored --nocapture`.
//!
//! Model: the Burke–Schumann mixture fraction of the top-hat jet (a = 5 mm, U = 3.63 mm/s,
//! D = 2e-5 m²/s; flame tip about 2 cm), composition and temperature by the infinitely fast
//! flame (T_ad = 2226 K, unverified), soot in the fuel-rich side with `f_v = 1e-6` (the card's
//! range; unverified for this flame), soot continuum `κ_λ I_b(λ,T)`, and CH* (431 nm) and C₂*
//! (516 nm) bands on the flame sheet `Z = Z_st` with the strengths below (demonstration inputs,
//! unverified). Each pixel integrates the emission along a line of sight through the axisymmetric
//! flame, gives CIE 1931 XYZ, and gives sRGB with one brightness scalar. Nothing else is tuned.
//!
//! Terms: PH-12-004, PH-12-009, PH-12-010

use std::io::Write;

use echo_chem::combustion::diffusion::emission::{
    Band, band_emission, srgb_encode, xyz_of_spectrum, xyz_to_linear_srgb,
};
use echo_chem::combustion::diffusion::mixture::{
    METHANE, Streams, composition, similarity_mixture_fraction,
};
use echo_chem::combustion::diffusion::radiation::{
    PathSegment, SpectralEmission, march, planck_spectral_radiance,
};
use echo_chem::combustion::diffusion::soot::absorption_function;
use echo_core::units::{Dimensionless, InverseLength, Length, SpectralRadiance, Temperature};

const A: f64 = 0.005; // m, jet radius (test input)
const U: f64 = 3.63e-3; // m/s, jet velocity (test input)
const D: f64 = 2.0e-5; // m²/s (typical gas value; unverified for this run)
const WIDTH: usize = 200;
const HEIGHT: usize = 300;
const X_HALF: f64 = 0.04; // m, half-width of the field of view
const Z_TOP: f64 = 0.035; // m, top of the field of view above the nozzle
const XI_MAX: f64 = 10.0;
const XI_STEP: f64 = 0.1;
const TAU_MIN: f64 = 0.2; // below this the Hankel integral is not used (flame base)
const CHORD_HALF: f64 = 0.04; // m
const CHORD_N: usize = 160;
const SHEET_WIDTH: f64 = 0.01; // in Z, width of the emitting flame sheet (unverified)
const SOOT_PEAK: f64 = 1.0e-6; // card range 1e-7..1e-6 (unverified here)
// Band strengths are order-of-magnitude choices, not calibrated: the band peak is set to be of
// the order of the soot continuum at the sheet (continuum over a 3 nm band ~ 0.3 W m⁻³ sr⁻¹).
const CH_STRENGTH: f64 = 3.0e-2; // W m⁻³ sr⁻¹ (unverified)
const C2_STRENGTH: f64 = 1.0e-2; // W m⁻³ sr⁻¹ (unverified)
const T_AD: f64 = 2226.0; // K (unverified)
const LAMBDA_NM: [f64; 95] = {
    let mut out = [0.0; 95];
    let mut i = 0;
    while i < 95 {
        out[i] = 360.0 + 5.0 * i as f64;
        i += 1;
    }
    out
};

/// Bilinear lookup of the tabulated `Z(ξ)` of one row.
fn lookup(row: &[f64], xi: f64) -> f64 {
    if xi >= XI_MAX {
        return 0.0;
    }
    let s = xi / XI_STEP;
    let k = s.floor() as usize;
    let f = s - k as f64;
    row[k] * (1.0 - f) + row[k + 1] * f
}

fn write_png(path: &std::path::Path, width: usize, height: usize, rgb: &[u8]) {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 == 1 {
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
    let mut raw = Vec::with_capacity((width * 3 + 1) * height);
    for row in 0..height {
        raw.push(0);
        raw.extend_from_slice(&rgb[row * width * 3..(row + 1) * width * 3]);
    }
    // zlib with stored (uncompressed) deflate blocks.
    let mut z = vec![0x78, 0x01];
    let mut blocks = raw.chunks(65535).peekable();
    while let Some(block) = blocks.next() {
        let last = blocks.peek().is_none();
        z.push(u8::from(last));
        let len = block.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &raw {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());

    let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &ihdr);
    chunk(&mut png, b"IDAT", &z);
    chunk(&mut png, b"IEND", &[]);
    std::fs::create_dir_all(path.parent().expect("parent")).expect("dir");
    let mut file = std::fs::File::create(path).expect("create");
    file.write_all(&png).expect("write");
}

#[test]
#[ignore = "writes the candle image to target/candle (run once, in release)"]
fn candle_flame_image() {
    let zst = METHANE.stoichiometric_mixture_fraction().value();
    let streams = Streams {
        fuel_temperature: Temperature::new(300.0),
        oxidiser_temperature: Temperature::new(300.0),
        adiabatic_flame_temperature: Temperature::new(T_AD),
    };
    let lambdas_m: Vec<f64> = LAMBDA_NM.iter().map(|nm| nm * 1e-9).collect();
    let e_of_lambda: Vec<f64> = lambdas_m
        .iter()
        .map(|&l| {
            // Soot is defined in 380–780 nm; outside, it neither emits nor absorbs here.
            if (380e-9..=780e-9).contains(&l) {
                absorption_function(Length::new(l)).expect("valid")
            } else {
                0.0
            }
        })
        .collect();
    let bands = [
        Band {
            centre: Length::new(431e-9),
            sigma: Length::new(1.5e-9),
            strength: SpectralRadiance::new(CH_STRENGTH),
        },
        Band {
            centre: Length::new(516e-9),
            sigma: Length::new(4.0e-9),
            strength: SpectralRadiance::new(C2_STRENGTH),
        },
    ];

    // Mixture-fraction table per image row (τ depends on the height only).
    let tau_of_row = |row: usize| {
        let z = Z_TOP * (1.0 - (row as f64 + 0.5) / HEIGHT as f64);
        (D * z / (U * A * A)).max(TAU_MIN)
    };
    let n_xi = (XI_MAX / XI_STEP).round() as usize;
    let table: Vec<Vec<f64>> = (0..HEIGHT)
        .map(|row| {
            let tau = tau_of_row(row);
            (0..=n_xi + 1)
                .map(|k| similarity_mixture_fraction(k as f64 * XI_STEP, tau, 0.05).expect("valid"))
                .collect()
        })
        .collect();

    let dz = CHORD_HALF * 2.0 / CHORD_N as f64;
    let mut xyz_image = vec![[0.0f64; 3]; WIDTH * HEIGHT];
    for row in 0..HEIGHT {
        for col in 0..WIDTH {
            let x = -X_HALF + (col as f64 + 0.5) * 2.0 * X_HALF / WIDTH as f64;
            let mut intensity = vec![0.0f64; LAMBDA_NM.len()];
            for s in 0..CHORD_N {
                let y = -CHORD_HALF + (s as f64 + 0.5) * dz;
                let r = (x * x + y * y).sqrt();
                let zmix = lookup(&table[row], r / A);
                if zmix < zst - 5.0 * SHEET_WIDTH {
                    continue; // lean and far from the sheet: no soot and no band
                }
                let zc = Dimensionless::new(zmix.clamp(0.0, 1.0));
                let state = composition(&METHANE, &streams, zc).expect("valid");
                let t = state.temperature;
                let u = ((zmix - zst) / (1.0 - zst)).max(0.0);
                let f_v = Dimensionless::new(SOOT_PEAK * u);
                let sheet = (-((zmix - zst) / SHEET_WIDTH).powi(2)).exp();
                let band_bump = Band {
                    centre: bands[0].centre,
                    sigma: bands[0].sigma,
                    strength: SpectralRadiance::new(bands[0].strength.value() * sheet),
                };
                let c2_bump = Band {
                    centre: bands[1].centre,
                    sigma: bands[1].sigma,
                    strength: SpectralRadiance::new(bands[1].strength.value() * sheet),
                };
                for (k, &lambda) in lambdas_m.iter().enumerate() {
                    if !(380e-9..=780e-9).contains(&lambda) {
                        continue;
                    }
                    let l = Length::new(lambda);
                    // Soot continuum κ I_b with the tabulated E(m) of this wavelength.
                    let kappa = 6.0 * std::f64::consts::PI * f_v.value() * e_of_lambda[k] / lambda;
                    let ib = planck_spectral_radiance(l, t).expect("valid").value();
                    let mut j = kappa * ib;
                    j += band_emission(&band_bump, l).expect("valid").value();
                    j += band_emission(&c2_bump, l).expect("valid").value();
                    let seg = PathSegment {
                        length: Length::new(dz),
                        absorption: InverseLength::new(kappa),
                        emission: SpectralEmission::new(j),
                    };
                    intensity[k] = march(SpectralRadiance::new(intensity[k]), &[seg])
                        .expect("valid")
                        .value();
                }
            }
            let points: Vec<(Length, f64)> = lambdas_m
                .iter()
                .zip(&intensity)
                .map(|(&l, &v)| (Length::new(l), v))
                .collect();
            xyz_image[row * WIDTH + col] = xyz_of_spectrum(&points).expect("valid");
        }
    }

    // One brightness scalar: the brightest pixel maps to full scale.
    let max_y = xyz_image.iter().map(|xyz| xyz[1]).fold(0.0_f64, f64::max);
    assert!(max_y > 0.0, "no emission in the image");
    let scale = 1.0 / max_y;
    let mut rgb = vec![0u8; WIDTH * HEIGHT * 3];
    for (p, xyz) in xyz_image.iter().enumerate() {
        let lin = xyz_to_linear_srgb([xyz[0] * scale, xyz[1] * scale, xyz[2] * scale]);
        for (c, value) in lin.iter().enumerate() {
            rgb[p * 3 + c] = (srgb_encode(*value) * 255.0).round() as u8;
        }
    }
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/candle/candle_flame.png");
    write_png(&out, WIDTH, HEIGHT, &rgb);
    println!("wrote {}", out.display());
}
