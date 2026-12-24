//! Candle-sized buoyant diffusion flame image (PH-12-004, PH-12-009, PH-12-010), written to
//! `target/candle/candle_flame.png` (not committed). Run once in release:
//! `cargo test -p echo-chem --release --test diffusion_candle_image -- --ignored --nocapture`.
//!
//! Model: the buoyancy-accelerated plug jet (see `combustion::diffusion::buoyant`). The fuel flow
//! comes from the burning rate 0.1 g/min (unverified; order from a lab sheet and a secondhand
//! figure) and a wax-vapour density at 600 K; the jet radius is a wick-equivalent 2.5 mm
//! (unverified). Gas temperature 1400 K, ambient 300 K (unverified). The image has square pixels
//! (40 mm / 1080 = 50 mm / 1350). Where the local Péclet number is below `PECLET_MIN`, nothing is
//! drawn. Soot is in the fuel-rich side with peak `f_v = 1e-6` (unverified for this flame); CH*
//! and C₂* bands sit on the flame sheet with strengths chosen by order of magnitude (unverified).
//! The blue base is not reproduced at these strengths; it stays unverified. One brightness scalar.
//!
//! Terms: PH-12-004, PH-12-009, PH-12-010

use std::io::Write;

use echo_chem::combustion::diffusion::Diffusivity;
use echo_chem::combustion::diffusion::buoyant::{BuoyantJet, PECLET_MIN};
use echo_chem::combustion::diffusion::emission::{
    Band, band_emission, srgb_encode, xyz_of_spectrum, xyz_to_linear_srgb,
};
use echo_chem::combustion::diffusion::hankel::SimilarityTable;
use echo_chem::combustion::diffusion::mixture::{METHANE, Streams, composition};
use echo_chem::combustion::diffusion::radiation::{
    PathSegment, SpectralEmission, march, planck_spectral_radiance,
};
use echo_chem::combustion::diffusion::soot::absorption_function;
use echo_core::units::{
    Dimensionless, InverseLength, Length, SpectralRadiance, Temperature, Velocity,
};

const A: f64 = 2.5e-3; // m, wick-equivalent jet radius (unverified)
const MDOT: f64 = 1.67e-6; // kg/s, 0.1 g/min (unverified)
const M_WAX: f64 = 0.3527; // kg/mol, C25H52 (unverified)
const P_ATM: f64 = 101_325.0; // Pa
const R_GAS: f64 = 8.314_462_618; // J mol⁻¹ K⁻¹ (exact, SI 2019)
const T_VAPOUR: f64 = 600.0; // K (unverified)
const T_FLAME: f64 = 1400.0; // K, gas temperature driving the buoyancy (unverified)
const T_AMBIENT: f64 = 300.0; // K
const D: f64 = 2.0e-5; // m²/s (unverified for this flame)
const WIDTH: usize = 1080;
const HEIGHT: usize = 1350;
const FOV_W: f64 = 0.040; // m
const FOV_H: f64 = 0.050; // m; FOV_W/WIDTH = FOV_H/HEIGHT (square pixels)
const Z_BOTTOM: f64 = -0.005; // m, height of the bottom edge of the image; z = 0 at the nozzle
const SHEET_WIDTH: f64 = 0.01; // width of the emitting flame sheet in Z (unverified)
const SOOT_PEAK: f64 = 1.0e-6; // card range 1e-7..1e-6 (unverified here)
const CH_STRENGTH: f64 = 3.0e-2; // W m⁻³ sr⁻¹, order-of-magnitude choice (unverified)
const C2_STRENGTH: f64 = 1.0e-2; // W m⁻³ sr⁻¹, order-of-magnitude choice (unverified)
const T_AD: f64 = 2226.0; // K (unverified)
const NZ: usize = 1000;
const NL: usize = 41; // 380–780 nm at 10 nm

fn wavelengths_nm() -> [f64; NL] {
    let mut out = [0.0; NL];
    for (i, v) in out.iter_mut().enumerate() {
        *v = 380.0 + 10.0 * i as f64;
    }
    out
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
    // Fuel flow from the burning rate and the vapour density; the inlet velocity follows.
    let rho_vapour = P_ATM * M_WAX / (R_GAS * T_VAPOUR);
    let q = MDOT / rho_vapour;
    let u0 = q / (std::f64::consts::PI * A * A);
    let jet = BuoyantJet::new(
        Length::new(A),
        Velocity::new(u0),
        Diffusivity::new(D),
        Temperature::new(T_FLAME),
        Temperature::new(T_AMBIENT),
    )
    .expect("valid jet");
    let zst = METHANE.stoichiometric_mixture_fraction();
    let zst_v = zst.value();
    let streams = Streams {
        fuel_temperature: Temperature::new(T_AMBIENT),
        oxidiser_temperature: Temperature::new(T_AMBIENT),
        adiabatic_flame_temperature: Temperature::new(T_AD),
    };
    let tip = jet.flame_height(zst).expect("valid").value();
    println!(
        "fuel flow Q = {q:e} m3/s, U0 = {u0:e} m/s, g_eff = {:.2} m/s2",
        jet.effective_gravity().value()
    );
    println!("flame tip height L_f = {:.2} mm", tip * 1e3);
    for &z_mm in &[2.0, 5.0, 8.0, 12.0, 15.0] {
        let z = Length::new(z_mm * 1e-3);
        let r = jet.radius(z).expect("valid").value();
        let u = jet.velocity(z).expect("valid").value();
        let pe = jet.peclet(z).expect("valid").value();
        match jet.sheet_radius(z, zst) {
            Ok(rs) => println!(
                "z = {z_mm:4.1} mm: u = {u:.3} m/s, R = {:.3} mm, sheet radius = {:.3} mm, Pe = {pe:.1}",
                r * 1e3,
                rs.value() * 1e3
            ),
            Err(_) => println!(
                "z = {z_mm:4.1} mm: u = {u:.3} m/s, R = {:.3} mm, no sheet, Pe = {pe:.1}",
                r * 1e3
            ),
        }
    }

    // Emission and absorption as functions of Z, precomputed on a grid of 1/NZ.
    let wl = wavelengths_nm();
    let e_of: Vec<f64> = wl
        .iter()
        .map(|&nm| {
            if (380.0..=780.0).contains(&nm) {
                absorption_function(Length::new(nm * 1e-9)).expect("valid")
            } else {
                0.0
            }
        })
        .collect();
    let band_ch = Band {
        centre: Length::new(431e-9),
        sigma: Length::new(1.5e-9),
        strength: SpectralRadiance::new(1.0),
    };
    let band_c2 = Band {
        centre: Length::new(516e-9),
        sigma: Length::new(4.0e-9),
        strength: SpectralRadiance::new(1.0),
    };
    let mut kappa_tab = vec![0.0f64; (NZ + 1) * NL];
    let mut emis_tab = vec![0.0f64; (NZ + 1) * NL];
    for i in 0..=NZ {
        let zmix = i as f64 / NZ as f64;
        if zmix < zst_v - 5.0 * SHEET_WIDTH {
            continue;
        }
        let t = composition(&METHANE, &streams, Dimensionless::new(zmix))
            .expect("valid")
            .temperature;
        let f = SOOT_PEAK * ((zmix - zst_v) / (1.0 - zst_v)).max(0.0);
        let s = (-((zmix - zst_v) / SHEET_WIDTH).powi(2)).exp();
        for k in 0..NL {
            let lambda = wl[k] * 1e-9;
            let l = Length::new(lambda);
            let kappa = 6.0 * std::f64::consts::PI * f * e_of[k] / lambda;
            let ib = planck_spectral_radiance(l, t).expect("valid").value();
            let mut j = kappa * ib;
            j += CH_STRENGTH * s * band_emission(&band_ch, l).expect("valid").value();
            j += C2_STRENGTH * s * band_emission(&band_c2, l).expect("valid").value();
            kappa_tab[i * NL + k] = kappa;
            emis_tab[i * NL + k] = j;
        }
    }

    // Similarity table for τ ≥ τ_min (Pe ≥ PECLET_MIN is checked by the jet for each row).
    let table = SimilarityTable::new(40.0, 0.1, 0.5, 0.05).expect("valid table");

    let mut xyz_image = vec![[0.0f64; 3]; WIDTH * HEIGHT];
    let mut lit = vec![false; WIDTH * HEIGHT];
    let mut drawn_rows = 0usize;
    for row in 0..HEIGHT {
        let z = Z_BOTTOM + FOV_H * (1.0 - (row as f64 + 0.5) / HEIGHT as f64);
        if z <= 0.0 {
            continue;
        }
        let Ok(zrow) = jet.row(&table, Length::new(z)) else {
            continue; // Pe below PECLET_MIN: not drawn
        };
        let lower = zst_v - 5.0 * SHEET_WIDTH;
        if zrow[0] < lower {
            continue; // above the tip: no mixture near stoichiometric
        }
        let xi = table.xi();
        let xi_cut = xi
            .iter()
            .zip(&zrow)
            .filter(|&(_, &zv)| zv >= lower)
            .map(|(&x, _)| x)
            .fold(0.0_f64, f64::max);
        let radius = jet.radius(Length::new(z)).expect("valid").value();
        let r_cut = xi_cut * radius;
        let dy = radius / 8.0;
        drawn_rows += 1;
        for col in 0..WIDTH {
            let x = -FOV_W / 2.0 + (col as f64 + 0.5) * FOV_W / WIDTH as f64;
            if x.abs() >= r_cut {
                continue;
            }
            let y_c = (r_cut * r_cut - x * x).sqrt();
            let n = 2 * ((y_c / dy).ceil() as usize).max(1);
            let seg = 2.0 * y_c / n as f64;
            let mut intensity = [0.0f64; NL];
            for k in 0..n {
                let y = -y_c + (k as f64 + 0.5) * seg;
                let r = (x * x + y * y).sqrt();
                let zmix = table.interpolate(&zrow, r / radius).clamp(0.0, 1.0);
                let idx = ((zmix * NZ as f64).round() as usize).min(NZ);
                for (kk, value) in intensity.iter_mut().enumerate() {
                    let kappa = kappa_tab[idx * NL + kk];
                    let j = emis_tab[idx * NL + kk];
                    if kappa == 0.0 && j == 0.0 {
                        continue;
                    }
                    let seg_out = march(
                        SpectralRadiance::new(*value),
                        &[PathSegment {
                            length: Length::new(seg),
                            absorption: InverseLength::new(kappa),
                            emission: SpectralEmission::new(j),
                        }],
                    )
                    .expect("valid");
                    *value = seg_out.value();
                }
            }
            if intensity.iter().any(|&v| v > 0.0) {
                let points: Vec<(Length, f64)> = wl
                    .iter()
                    .zip(&intensity)
                    .map(|(&nm, &v)| (Length::new(nm * 1e-9), v))
                    .collect();
                let p = row * WIDTH + col;
                xyz_image[p] = xyz_of_spectrum(&points).expect("valid");
                lit[p] = true;
            }
        }
    }
    println!("drawn rows: {drawn_rows} of {HEIGHT}");

    // One brightness scalar: the brightest pixel maps to full scale.
    let max_y = xyz_image.iter().map(|xyz| xyz[1]).fold(0.0_f64, f64::max);
    assert!(max_y > 0.0, "no emission in the image");
    let scale = 1.0 / max_y;
    let mut rgb = vec![0u8; WIDTH * HEIGHT * 3];
    for (p, xyz) in xyz_image.iter().enumerate() {
        if !lit[p] {
            continue;
        }
        let lin = xyz_to_linear_srgb([xyz[0] * scale, xyz[1] * scale, xyz[2] * scale]);
        for (c, value) in lin.iter().enumerate() {
            rgb[p * 3 + c] = (srgb_encode(*value) * 255.0).round() as u8;
        }
    }
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/candle/candle_flame.png");
    write_png(&out, WIDTH, HEIGHT, &rgb);
    println!("wrote {}", out.display());
    println!("Pe threshold {PECLET_MIN} refused rows below the drawn region");
}
