//! Rendering of a document.

pub mod build;
pub mod develop;
pub mod engine;
pub mod prepare;
pub mod texture;

use std::path::Path;

use crate::doc::Develop;

/// Saves the developed picture: PNG (16 bit, sRGB) or EXR (linear sRGB, unclipped, 1 = display
/// white at the exposure in effect).
pub fn save_image(p: &engine::Picture, d: &Develop, path: &Path) -> Result<(), String> {
    let (w, h) = (p.width as u32, p.height as u32);
    let linear = develop::linear(&develop::exposed(p, d), d);
    let fail = |e: image::ImageError| format!("保存できません: {e}");
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "png" => {
            let v: Vec<u16> = linear
                .iter()
                .flatten()
                .map(|&x| (develop::encode(x, d.tone) * 65535.0 + 0.5) as u16)
                .collect();
            image::ImageBuffer::<image::Rgb<u16>, _>::from_raw(w, h, v)
                .ok_or("画像がありません")?
                .save(path)
                .map_err(fail)
        }
        "exr" => image::Rgb32FImage::from_raw(w, h, linear.into_flattened())
            .ok_or("画像がありません")?
            .save(path)
            .map_err(fail),
        _ => Err("保存できるのは .png と .exr です".into()),
    }
}
