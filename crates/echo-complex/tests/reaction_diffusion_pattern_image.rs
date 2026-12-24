//! Renders one Turing pattern (Schnakenberg kinetics, seeded by the counter-based RNG) to PNG under
//! `target/reaction_diffusion/`. Long-running: run with `--release -- --ignored`.
//!
//! The image is a grayscale map of the activator concentration. It is not a spectral CIE 1931 render:
//! no pigment absorption spectrum is defined for this model yet (see the report).
//!
//! Terms: PH-19-006, PH-19-007

use echo_complex::reaction_diffusion::{Grid, ReactionDiffusion, Schnakenberg};
use echo_core::rng::Rng;
use echo_core::units::{Length, Quantity, Time};
use std::path::PathBuf;

/// Terms: PH-19-007
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// Terms: PH-19-007
fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// Writes an 8-bit grayscale PNG using stored (uncompressed) deflate blocks.
/// Terms: PH-19-007
fn write_png_gray(path: &PathBuf, width: u32, height: u32, pixels: &[u8]) -> std::io::Result<()> {
    let mut raw = Vec::with_capacity((width as usize + 1) * height as usize);
    for row in pixels.chunks(width as usize) {
        raw.push(0u8); // filter type None
        raw.extend_from_slice(row);
    }
    let mut zlib = vec![0x78u8, 0x01];
    let chunks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (k, chunk) in chunks.iter().enumerate() {
        zlib.push(if k + 1 == chunks.len() { 1 } else { 0 });
        let len = chunk.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(chunk);
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 0, 0, 0, 0]); // depth 8, gray, deflate, filter 0, no interlace
    for (kind, body) in [(b"IHDR", ihdr), (b"IDAT", zlib), (b"IEND", Vec::new())] {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        let mut typed = kind.to_vec();
        typed.extend_from_slice(&body);
        out.extend_from_slice(&typed);
        out.extend_from_slice(&crc32(&typed).to_be_bytes());
    }
    std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    std::fs::write(path, out)
}

/// Terms: PH-19-007
#[test]
#[ignore = "long run: cargo test --release -- --ignored"]
fn render_turing_pattern_png() {
    let (nx, ny, h) = (192usize, 192usize, 0.05);
    let grid = Grid::new(nx, ny, Length::new(h)).expect("grid");
    let kin = Schnakenberg { a: 0.1, b: 0.9 };
    let mut sys = ReactionDiffusion::new(grid, Quantity::new(0.05), Quantity::new(1.0), kin);
    let [us, vs] = kin.steady_state();
    let rng = Rng::new(20_261_224, 0);
    for j in 0..ny {
        for i in 0..nx {
            let pixel = (i + nx * j) as u32;
            let noise = rng.uniform_f64(pixel, 0, 0) - 0.5;
            sys.set(i, j, [us + 1e-3 * noise, vs]);
        }
    }
    let dt = 0.01;
    for _ in 0..(60.0 / dt) as usize {
        sys.step(Time::new(dt));
    }

    let u = sys.field(0);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for j in 0..ny {
        for i in 0..nx {
            lo = lo.min(u.get(i, j));
            hi = hi.max(u.get(i, j));
        }
    }
    assert!(hi - lo > 0.05, "no pattern formed: range {lo}..{hi}");
    let mut pixels = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let t = (u.get(i, j) - lo) / (hi - lo);
            pixels.push((255.0 * t).round().clamp(0.0, 255.0) as u8);
        }
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/reaction_diffusion/turing_schnakenberg.png");
    write_png_gray(&path, nx as u32, ny as u32, &pixels).expect("write png");
    eprintln!("wrote {} (u range {lo:.4}..{hi:.4})", path.display());
}
