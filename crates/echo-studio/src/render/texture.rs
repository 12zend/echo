//! Images: decoding, linearization and a cache.

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::{Arc, Mutex};

use echo_observer::output::srgb_decode;
use image::ImageReader;

use echo_light::integrator::texture::Image;

use crate::doc::{ColorSpace, ImageData};

/// Decoded image, linear RGBA, row-major from the top.
pub struct Texture {
    /// Width, px.
    pub width: usize,
    /// Height, px.
    pub height: usize,
    /// Texels.
    pub texels: Vec<[f32; 4]>,
}

fn open(bytes: &[u8]) -> Result<ImageReader<Cursor<&[u8]>>, String> {
    let r = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    if r.format().is_none() {
        return Err("画像の形式が分からない".into());
    }
    Ok(r)
}

/// Width and height without decoding the pixels.
pub fn size(bytes: &[u8]) -> Result<(u32, u32), String> {
    open(bytes)?.into_dimensions().map_err(|e| e.to_string())
}

fn decode(bytes: &[u8]) -> Result<image::DynamicImage, String> {
    open(bytes)?.decode().map_err(|e| e.to_string())
}

/// Whether some pixel is not opaque.
pub fn has_alpha(bytes: &[u8]) -> bool {
    decode(bytes).is_ok_and(|i| i.color().has_alpha() && i.to_rgba8().pixels().any(|p| p[3] < 250))
}

/// Whether the image looks like a tangent-space normal map: vectors of unit length that point
/// mostly out of the surface, and not a grey picture.
pub fn looks_like_normals(bytes: &[u8]) -> bool {
    let Ok(i) = decode(bytes) else {
        return false;
    };
    let i = i.to_rgb8();
    let step = (i.pixels().len() / 4096).max(1);
    let (mut n, mut unit, mut up) = (0u32, 0u32, 0.0);
    for p in i.pixels().step_by(step) {
        let v = [p[0], p[1], p[2]].map(|x| f64::from(x) / 127.5 - 1.0);
        let l = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        n += 1;
        unit += u32::from((l - 1.0).abs() < 0.15);
        up += v[2];
    }
    n > 0 && f64::from(unit) > 0.8 * f64::from(n) && up / f64::from(n) > 0.5
}

/// Decodes to linear RGBA.
pub fn linear(bytes: &[u8], space: ColorSpace) -> Result<Texture, String> {
    let img = decode(bytes)?;
    // Floating-point files are linear whatever the material says.
    let float = matches!(
        img.color(),
        image::ColorType::Rgb32F | image::ColorType::Rgba32F
    );
    let img = img.into_rgba32f();
    let (w, h) = img.dimensions();
    // 8-bit sRGB values are the common case: a table of the exact curve.
    let table: Vec<f32> = (0..=255)
        .map(|i| srgb_decode(f64::from(i) / 255.0) as f32)
        .collect();
    let curve = |x: f32| {
        let k = x * 255.0;
        if (k - k.round()).abs() < 1e-3 && (0.0..=255.5).contains(&k) {
            table[k.round() as usize]
        } else {
            srgb_decode(f64::from(x)) as f32
        }
    };
    let texels = img
        .pixels()
        .map(|p| {
            let c = p.0.map(|x| if x.is_finite() { x } else { 0.0 });
            if space == ColorSpace::Srgb && !float {
                [curve(c[0]), curve(c[1]), curve(c[2]), c[3]]
            } else {
                c
            }
        })
        .collect();
    Ok(Texture {
        width: w as usize,
        height: h as usize,
        texels,
    })
}

/// Images of the renderer, keyed by the identity of the encoded bytes.
#[derive(Default)]
pub struct Cache {
    map: Mutex<HashMap<(usize, ColorSpace), Entry>>,
}

#[derive(Clone)]
struct Entry {
    /// The key is an address: the bytes are kept alive with the entry.
    _bytes: Arc<Vec<u8>>,
    image: Arc<Image>,
    mean: [f32; 4],
}

impl Cache {
    /// Decoded image without caching; a broken one becomes mid-grey.
    pub fn decode(&self, image: &ImageData, space: ColorSpace) -> Texture {
        linear(&image.encoded, space).unwrap_or(Texture {
            width: 1,
            height: 1,
            texels: vec![[0.5, 0.5, 0.5, 1.0]],
        })
    }

    fn entry(&self, image: &ImageData, space: ColorSpace) -> Entry {
        let key = (Arc::as_ptr(&image.encoded) as usize, space);
        let lock = || self.map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = lock().get(&key) {
            return e.clone();
        }
        let t = self.decode(image, space);
        let n = t.texels.len() as f64;
        let mean = std::array::from_fn(|k| {
            (t.texels.iter().map(|x| f64::from(x[k])).sum::<f64>() / n) as f32
        });
        let e = Entry {
            _bytes: image.encoded.clone(),
            image: Arc::new(
                Image::new(t.width, t.height, t.texels).expect("the decoder fills the image"),
            ),
            mean,
        };
        lock().insert(key, e.clone());
        e
    }

    /// Image for the renderer.
    pub fn get(&self, image: &ImageData, space: ColorSpace) -> Arc<Image> {
        self.entry(image, space).image
    }

    /// Mean of the texels.
    pub fn mean(&self, image: &ImageData, space: ColorSpace) -> [f32; 4] {
        self.entry(image, space).mean
    }
}
