//! Minimal PNG writer (8-bit RGB, stored deflate blocks), so labs need no image dependency.
//!
//! Format: W3C PNG specification, second edition; zlib RFC 1950; deflate RFC 1951.
//!
//! Terms: PH-28-010

use crate::LabImage;
use crate::color::srgb_encode;

/// Encodes an image as sRGB 8-bit PNG bytes.
pub fn encode(image: &LabImage) -> Vec<u8> {
    let mut raw = Vec::with_capacity(image.height * (1 + 3 * image.width));
    for row in image.pixels.chunks_exact(image.width) {
        raw.push(0);
        for px in row {
            raw.extend(px.map(|v| (srgb_encode(f64::from(v)) * 255.0).round() as u8));
        }
    }
    let mut z = vec![0x78, 0x01];
    let mut blocks = raw.chunks(65_535).peekable();
    while let Some(b) = blocks.next() {
        let len = b.len() as u16;
        z.push(u8::from(blocks.peek().is_none()));
        z.extend(len.to_le_bytes());
        z.extend((!len).to_le_bytes());
        z.extend_from_slice(b);
    }
    z.extend(adler32(&raw).to_be_bytes());

    let mut head = Vec::new();
    head.extend((image.width as u32).to_be_bytes());
    head.extend((image.height as u32).to_be_bytes());
    head.extend([8, 2, 0, 0, 0]);

    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut out, b"IHDR", &head);
    chunk(&mut out, b"sRGB", &[0]);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend((data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend(crc.to_be_bytes());
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &v in data {
        a = (a + u32::from(v)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checksums_match_published_check_values() {
        // CRC-32/ISO-HDLC check value and the RFC 1950 example string.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }
}
