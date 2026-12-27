//! Tests for the free square plate and the Chladni figure (PH-17-037).
//!
//! Checks: rigid-body modes give zero, eigenvalues converge in the basis order, the mode
//! shapes are mass-normalised and orthogonal on an independent midpoint quadrature grid, and
//! the Rayleigh quotient from a finite-difference evaluation of the shape matches λ².
//! An image is written by the ignored test `chladni_figure_image`.

use echo_acoustics::instruments::plate::FreeSquarePlate;

const NU: f64 = 0.3;

#[test]
fn rigid_body_modes_are_zero() {
    let s = FreeSquarePlate::solve(10, NU);
    #[allow(clippy::needless_range_loop)]
    for k in 0..3 {
        assert!(
            s.lambda_sq[k].abs() < 1e-6,
            "rigid mode {k}: λ² = {}",
            s.lambda_sq[k]
        );
    }
    assert!(
        s.lambda_sq[3] > 10.0,
        "first elastic mode is {}",
        s.lambda_sq[3]
    );
}

#[test]
fn eigenvalues_converge_with_basis_order() {
    let coarse = FreeSquarePlate::solve(8, NU);
    let mid = FreeSquarePlate::solve(10, NU);
    let fine = FreeSquarePlate::solve(12, NU);
    for k in 3..7 {
        let d1 = (coarse.lambda_sq[k] - fine.lambda_sq[k]).abs();
        let d2 = (mid.lambda_sq[k] - fine.lambda_sq[k]).abs();
        assert!(d2 <= d1 + 1e-12, "mode {k}: p=10 is worse than p=8");
        assert!(
            d2 / fine.lambda_sq[k] < 1e-4,
            "mode {k}: p=10 relative error {}",
            d2 / fine.lambda_sq[k]
        );
    }
}

#[test]
fn first_elastic_eigenvalues_match_card_values() {
    // The card lists λ² = 13.47, 19.60, 24.27 for the free square plate with ν = 0.3.
    // These were reproduced here by Ritz; the literature source is not yet checked (unverified).
    let s = FreeSquarePlate::solve(12, NU);
    assert!(
        (s.lambda_sq[3] - 13.47).abs() < 0.01,
        "λ²₁ = {}",
        s.lambda_sq[3]
    );
    assert!(
        (s.lambda_sq[4] - 19.60).abs() < 0.01,
        "λ²₂ = {}",
        s.lambda_sq[4]
    );
    assert!(
        (s.lambda_sq[5] - 24.27).abs() < 0.01,
        "λ²₃ = {}",
        s.lambda_sq[5]
    );
}

#[test]
fn mode_shapes_are_orthonormal_on_an_independent_grid() {
    // Midpoint rule on a 160×160 grid: an independent quadrature, not the Gauss rule used to build the matrices.
    let s = FreeSquarePlate::solve(10, NU);
    let n = 160;
    let h = 1.0 / n as f64;
    let modes = [3_usize, 4, 5];
    // grid[mode] holds the samples row by row, index i * n + j.
    let grid: Vec<Vec<f64>> = modes
        .iter()
        .map(|&k| {
            (0..n * n)
                .map(|idx| {
                    let x = ((idx / n) as f64 + 0.5) * h;
                    let y = ((idx % n) as f64 + 0.5) * h;
                    s.deflection(k, x, y)
                })
                .collect()
        })
        .collect();
    for a in 0..modes.len() {
        for b in a..modes.len() {
            let dot: f64 = grid[a].iter().zip(&grid[b]).map(|(x, y)| x * y).sum();
            let dot = dot * h * h;
            if a == b {
                assert!((dot - 1.0).abs() < 2e-3, "mode {a}: ∫w² = {dot}");
            } else {
                assert!(dot.abs() < 2e-3, "modes {a},{b}: ∫w_a w_b = {dot}");
            }
        }
    }
}

#[test]
fn rayleigh_quotient_of_the_shape_matches_lambda_squared() {
    // Kirchhoff energy evaluated with finite differences of the sampled shape, and the
    // kinetic norm from the same samples. The ratio must give √μ = λ² (since λ² = √μ for a = 1).
    let s = FreeSquarePlate::solve(10, NU);
    let n = 400;
    let h = 1.0 / n as f64;
    for &k in &[3_usize, 4, 5] {
        let w = |i: i64, j: i64| {
            let x = (i as f64 + 0.5) * h;
            let y = (j as f64 + 0.5) * h;
            s.deflection(k, x, y)
        };
        let mut energy = 0.0;
        let mut kinetic = 0.0;
        // Every cell of the plate, including the free edges. The shape is a polynomial, so the
        // one-cell ghost points just outside the edge are evaluated by the same formula.
        for i in 0..n as i64 {
            for j in 0..n as i64 {
                let wxx = (w(i + 1, j) - 2.0 * w(i, j) + w(i - 1, j)) / (h * h);
                let wyy = (w(i, j + 1) - 2.0 * w(i, j) + w(i, j - 1)) / (h * h);
                let wxy = (w(i + 1, j + 1) - w(i + 1, j - 1) - w(i - 1, j + 1) + w(i - 1, j - 1))
                    / (4.0 * h * h);
                let lap = wxx + wyy;
                energy += lap * lap - 2.0 * (1.0 - NU) * (wxx * wyy - wxy * wxy);
                kinetic += w(i, j) * w(i, j);
            }
        }
        energy *= h * h;
        kinetic *= h * h;
        // λ² = √μ with μ = U / T (both with the same D and ρh factors).
        let mu = energy / kinetic;
        let lambda_sq_fd = mu.sqrt();
        let exact = s.lambda_sq[k];
        let rel = (lambda_sq_fd - exact).abs() / exact;
        assert!(
            rel < 2e-3,
            "mode {k}: FD Rayleigh λ² {lambda_sq_fd} vs Ritz {exact}"
        );
    }
}

#[test]
fn frequency_scales_with_side_and_rigidity() {
    use echo_acoustics::instruments::{AreaDensity, plate::FlexuralRigidity};
    use echo_core::units::Length;
    let s = FreeSquarePlate::solve(10, NU);
    // Steel plate: h = 1 mm, E = 200 GPa, ν = 0.3, ρ = 7850 kg/m³ (typical values, inputs here).
    let h = 1.0e-3_f64;
    let e = 200.0e9_f64;
    let d = e * h.powi(3) / (12.0 * (1.0 - NU * NU));
    let rho_h = 7850.0 * h;
    let f = s
        .frequency(
            3,
            Length::new(0.2),
            FlexuralRigidity::new(d),
            AreaDensity::new(rho_h),
        )
        .value();
    let f_half = s
        .frequency(
            3,
            Length::new(0.4),
            FlexuralRigidity::new(d),
            AreaDensity::new(rho_h),
        )
        .value();
    // A plate's frequency scales as 1/a² (two-dimensional), so doubling the side divides it by four.
    assert!(
        (f / f_half - 4.0).abs() < 1e-10,
        "f ∝ 1/a² violated: {}",
        f / f_half
    );
    // Hand value: D = 18.32 N m, ρh = 7.85 kg/m², sqrt(D/ρh) = 1.528 rad s⁻¹ m;
    // f = λ²/(2π a²) · sqrt(D/ρh) = 13.468 / (2π · 0.04) · 1.528 ≈ 81.8 Hz.
    assert!((f - 81.8).abs() < 0.2, "f = {f}");
}

/// Writes a PNG (8-bit RGB, stored deflate blocks) to `path`.
fn write_png(path: &std::path::Path, width: usize, height: usize, rgb: &[u8]) {
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffff_u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xedb8_8320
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
    // Raw scanlines with filter type 0.
    let mut raw = Vec::with_capacity(height * (1 + 3 * width));
    for row in rgb.chunks(3 * width) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    // zlib stream with stored blocks.
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, block) in blocks.iter().enumerate() {
        z.push(u8::from(i + 1 == blocks.len()));
        let len = block.len() as u16;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(block);
    }
    let (mut a, mut b) = (1_u32, 0_u32);
    for &byte in &raw {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    std::fs::create_dir_all(path.parent().expect("has a parent")).expect("create dir");
    std::fs::write(path, out).expect("write png");
}

/// Sand on a vibrating plate collects where the deflection is zero. The image shows the
/// nodal lines of one free-plate mode as a sand-density map. The sand is drawn as a neutral
/// grey, so this is not a spectral rendering.
#[test]
#[ignore = "writes a PNG to target/; run once with --ignored"]
fn chladni_figure_image() {
    let s = FreeSquarePlate::solve(12, NU);
    let k = 4_usize; // λ² = 19.60
    let n = 256_usize;
    let mut vals = vec![0.0; n * n];
    let mut peak = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let x = (i as f64 + 0.5) / n as f64;
            let y = 1.0 - (j as f64 + 0.5) / n as f64;
            let w = s.deflection(k, x, y);
            vals[j * n + i] = w;
            peak = peak.max(w.abs());
        }
    }
    let sigma = 0.03 * peak;
    let mut rgb = Vec::with_capacity(n * n * 3);
    for w in &vals {
        let sand = (-(w / sigma).powi(2)).exp();
        let v = (0.10 + 0.90 * sand).clamp(0.0, 1.0);
        let byte = (v * 255.0).round() as u8;
        rgb.extend_from_slice(&[byte, byte, byte]);
    }
    let path = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/wave15-T0291/chladni_free_square_lambda2_19p60.png"
    ));
    write_png(path, n, n, &rgb);
    assert!(path.exists());
}
