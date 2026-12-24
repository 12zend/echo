//! Shared helpers of the landscape tests: a grey-scale PNG encoder (stored deflate, no crate)
//! and a Lambertian hillshade. Used by the image tests only.

/// CRC-32 (ISO 3309, as used by PNG).
pub fn crc32(data: &[u8]) -> u32 {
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

/// Adler-32 (RFC 1950), the checksum of the zlib stream.
pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + u32::from(x)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

/// Encodes an 8-bit grey image as a PNG with stored (uncompressed) deflate blocks.
pub fn encode_grey_png(width: usize, height: usize, pixels: &[u8]) -> Vec<u8> {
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

/// Lambertian hillshade of an `nx × ny` elevation field (row-major), light from the north-west
/// at 45°. The shading values are stretched linearly between their 1 % and 99 % quantiles, for
/// display only; the elevations are not changed.
pub fn hillshade(z: &[f64], nx: usize, ny: usize, cell: f64) -> Vec<u8> {
    let at = |i: usize, j: usize| z[j * nx + i];
    let (lx, ly, lz) = (-1.0_f64, 1.0_f64, 1.0_f64);
    let norm_l = (lx * lx + ly * ly + lz * lz).sqrt();
    let mut shade = vec![0.0_f64; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let il = i.saturating_sub(1);
            let ir = (i + 1).min(nx - 1);
            let jd = j.saturating_sub(1);
            let ju = (j + 1).min(ny - 1);
            let dzdx = (at(ir, j) - at(il, j)) / ((ir - il) as f64 * cell);
            let dzdy = (at(i, ju) - at(i, jd)) / ((ju - jd) as f64 * cell);
            let (nx_, ny_, nz_) = (-dzdx, -dzdy, 1.0);
            let norm_n = (nx_ * nx_ + ny_ * ny_ + nz_ * nz_).sqrt();
            shade[j * nx + i] = (nx_ * lx + ny_ * ly + nz_ * lz) / (norm_n * norm_l);
        }
    }
    // Display range: the 1 % and 99 % quantiles, so that a few steep nodes do not flatten the rest.
    let mut sorted = shade.clone();
    sorted.sort_by(f64::total_cmp);
    let lo = sorted[sorted.len() / 100];
    let hi = sorted[sorted.len() - 1 - sorted.len() / 100];
    shade
        .iter()
        .map(|&v| (255.0 * ((v - lo) / (hi - lo)).clamp(0.0, 1.0)).round() as u8)
        .collect()
}
