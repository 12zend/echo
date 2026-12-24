//! MTL: the 1995 Phong-style format, with the PBR lines that Blender and others add.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::doc::{
    BaseColor, ClearKind, ColorSpace, EmissionColor, EmissionSpec, ImageData, Material, MetalKind,
    NoteLevel, Scalar, TexUse, WrapMode,
};

/// One `newmtl` block as written.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Raw {
    /// Name.
    pub name: String,
    kd: Option<[f32; 3]>,
    ks: Option<[f32; 3]>,
    ke: Option<[f32; 3]>,
    tf: Option<[f32; 3]>,
    ns: Option<f32>,
    ni: Option<f32>,
    d: Option<f32>,
    illum: Option<u32>,
    pr: Option<f32>,
    pm: Option<f32>,
    pc: Option<f32>,
    pcr: Option<f32>,
    /// `(statement, arguments)` of the texture lines.
    maps: Vec<(String, String)>,
    other: Vec<String>,
}

/// Parses MTL text.
pub fn parse(text: &str) -> Vec<Raw> {
    let mut out: Vec<Raw> = Vec::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((key, rest)) = line.split_once(char::is_whitespace) else {
            continue;
        };
        let rest = rest.trim();
        if key.eq_ignore_ascii_case("newmtl") {
            out.push(Raw {
                name: rest.into(),
                ..Raw::default()
            });
            continue;
        }
        let Some(m) = out.last_mut() else {
            continue;
        };
        let nums: Vec<f32> = rest
            .split_whitespace()
            .map_while(|x| x.parse().ok())
            .filter(|x: &f32| x.is_finite())
            .collect();
        let one = nums.first().copied();
        // A single number stands for grey.
        let rgb = one.map(|r| {
            [
                r,
                nums.get(1).copied().unwrap_or(r),
                nums.get(2).copied().unwrap_or(r),
            ]
        });
        match key.to_ascii_lowercase().as_str() {
            "kd" => m.kd = rgb,
            "ks" => m.ks = rgb,
            "ke" => m.ke = rgb,
            "tf" => m.tf = rgb,
            "ns" => m.ns = one,
            "ni" => m.ni = one,
            "d" => m.d = one,
            "tr" => m.d = m.d.or(one.map(|t| 1.0 - t)),
            "illum" => m.illum = one.map(|x| x as u32),
            "pr" => m.pr = one,
            "pm" => m.pm = one,
            "pc" => m.pc = one,
            "pcr" => m.pcr = one,
            "ka" | "map_ka" => {}
            k if k.starts_with("map_") || matches!(k, "bump" | "norm" | "disp" | "refl") => {
                m.maps.push((k.into(), rest.into()));
            }
            // Zeros say that a feature is off.
            k if nums.iter().any(|&x| x != 0.0) || nums.is_empty() => m.other.push(k.into()),
            _ => {}
        }
    }
    out
}

/// Images shared by the materials of one file.
pub struct Images<'a> {
    /// Directory of the MTL file.
    pub dir: &'a Path,
    /// Loaded images.
    pub list: Vec<ImageData>,
    paths: Vec<PathBuf>,
}

impl<'a> Images<'a> {
    /// No image yet.
    pub fn new(dir: &'a Path) -> Self {
        Self {
            dir,
            list: Vec::new(),
            paths: Vec::new(),
        }
    }

    fn load(&mut self, name: &str) -> Result<usize, String> {
        let name = name.trim().trim_matches('"').replace('\\', "/");
        let given = Path::new(&name);
        let base = given.file_name().unwrap_or_default();
        // Absolute paths of the author's machine are common: look for the bare name as well.
        let path = [
            self.dir.join(given),
            self.dir.join(base),
            self.dir.join("textures").join(base),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| format!("画像が見つからない: {name}"))?;
        if let Some(i) = self.paths.iter().position(|p| *p == path) {
            return Ok(i);
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("{name}: {e}"))?;
        crate::render::texture::size(&bytes).map_err(|e| format!("{name}: {e}"))?;
        self.paths.push(path);
        self.list.push(ImageData {
            name: base.to_string_lossy().into_owned(),
            encoded: Arc::new(bytes),
        });
        Ok(self.list.len() - 1)
    }
}

/// Options of a texture line and the file name (which may contain spaces).
fn map_line(args: &str) -> (TexUse, f32, String) {
    let mut t = TexUse::new(0, ColorSpace::Srgb);
    let mut bump = 1.0;
    let mut scale = [1.0_f32; 2];
    let mut offset = [0.0_f32; 2];
    let words: Vec<&str> = args.split_whitespace().collect();
    let mut i = 0;
    while i < words.len() && words[i].starts_with('-') && words[i].len() > 1 {
        let opt = words[i];
        i += 1;
        match opt {
            "-s" | "-o" | "-t" => {
                let mut v = Vec::new();
                while v.len() < 3 && i < words.len() {
                    let Ok(x) = words[i].parse::<f32>() else {
                        break;
                    };
                    v.push(x);
                    i += 1;
                }
                let target = match opt {
                    "-s" => &mut scale,
                    "-o" => &mut offset,
                    _ => continue,
                };
                for (a, b) in target.iter_mut().zip(v) {
                    *a = b;
                }
            }
            "-bm" => {
                bump = words.get(i).and_then(|x| x.parse().ok()).unwrap_or(1.0);
                i += 1;
            }
            "-mm" => i += 2,
            "-clamp" => {
                if words.get(i) == Some(&"on") {
                    t.wrap = [WrapMode::Clamp; 2];
                }
                i += 1;
            }
            // -blendu, -blendv, -cc, -imfchan, -texres, -type, -boost: one argument.
            _ => i += 1,
        }
    }
    // The coordinates are stored with v = 0 at the top: v' = 1 − v. In the file's own frame
    // the lookup is `s v + o`, which becomes `s v' + (1 − s − o)`.
    t.transform = [
        [scale[0], 0.0, offset[0]],
        [0.0, scale[1], 1.0 - scale[1] - offset[1]],
    ];
    // The name is the untouched rest of the line.
    let mut rest = args;
    for w in &words[..i.min(words.len())] {
        rest = rest.trim_start().strip_prefix(w).unwrap_or(rest);
    }
    (t, bump, rest.trim().to_string())
}

/// GGX roughness of a Phong exponent: `α = √(2 / (Ns + 2))` (Walter et al. 2007, §5), `r = √α`.
fn roughness_of_phong(ns: f32) -> f32 {
    (2.0 / (ns.max(0.0) + 2.0)).sqrt().sqrt()
}

/// Blender writes `Ns = 1000 (1 − r)²`.
fn roughness_of_blender(ns: f32) -> f32 {
    1.0 - (ns.clamp(0.0, 1000.0) / 1000.0).sqrt()
}

/// Index with normal-incidence reflectance `f0`.
pub fn ior_of_f0(f0: f32) -> f32 {
    let s = f0.clamp(0.0, 0.9).sqrt();
    (1.0 + s) / (1.0 - s)
}

fn max3(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2])
}

/// Converts one material. `blender` says that Blender wrote the file, which fixes the meaning of
/// `Ns`, `Kd` and `Ks`.
pub fn convert(raw: &Raw, blender: bool, images: &mut Images) -> Material {
    use NoteLevel::{Assumed, Converted, Dropped};
    let kd = raw.kd.unwrap_or([0.8; 3]).map(|x| x.clamp(0.0, 1.0));
    let ks = raw.ks.unwrap_or([0.0; 3]).map(|x| x.clamp(0.0, 1.0));
    let mut m = Material::matte(raw.name.clone(), kd);

    let mut find = |m: &mut Material, keys: &[&str], space: ColorSpace| {
        let (key, args) = raw.maps.iter().find(|(k, _)| keys.contains(&k.as_str()))?;
        let (mut t, bump, name) = map_line(args);
        match images.load(&name) {
            Ok(i) => {
                t.image = i;
                t.space = space;
                Some((t, bump))
            }
            Err(e) => {
                m.note(Dropped, format!("{key}: {e}"));
                None
            }
        }
    };
    let map_kd = find(&mut m, &["map_kd"], ColorSpace::Srgb);
    let map_pr = find(&mut m, &["map_pr"], ColorSpace::Linear);
    let map_pm = find(&mut m, &["map_pm"], ColorSpace::Linear);
    let map_ns = find(&mut m, &["map_ns"], ColorSpace::Linear);
    let map_d = find(&mut m, &["map_d", "map_tr"], ColorSpace::Linear);
    let map_ke = find(&mut m, &["map_ke"], ColorSpace::Srgb);
    let norm = find(&mut m, &["norm", "map_norm", "map_kn"], ColorSpace::Linear);
    let bump = find(&mut m, &["map_bump", "bump"], ColorSpace::Linear);

    // Colour.
    let factor = match &map_kd {
        // Blender's texture replaces the colour; other writers leave Kd black beside a texture.
        Some(_) if blender || max3(kd) < 1e-3 => [1.0; 3],
        _ => kd,
    };
    m.base = BaseColor::Rgb {
        color: factor,
        texture: map_kd.map(|t| t.0),
    };
    m.note(
        Assumed,
        "色 (Kd) は RGB の 3 値しかないので、同じ色になる最も滑らかな反射スペクトルを当てた",
    );
    if !blender {
        m.note(
            Assumed,
            "MTL は Kd が線形か sRGB かを決めていない。線形とみなした",
        );
    }

    // Roughness.
    let roughness = match (raw.pr, raw.ns) {
        (Some(r), _) => {
            m.note(Converted, "粗さは Pr から取った");
            r
        }
        (None, Some(ns)) if blender => {
            let r = roughness_of_blender(ns);
            m.note(
                Converted,
                format!("Ns {ns:.0} は Blender の書き出し式を逆に解いて粗さ {r:.2}"),
            );
            r
        }
        (None, Some(ns)) => {
            let r = roughness_of_phong(ns);
            m.note(
                Assumed,
                format!("Phong の指数 Ns {ns:.0} を GGX の粗さ {r:.2} に換算した"),
            );
            r
        }
        (None, None) => 0.5,
    };
    m.roughness = Scalar::new(roughness.clamp(0.0, 1.0));
    if let Some((t, _)) = map_pr {
        m.roughness = Scalar {
            value: 1.0,
            texture: Some((t, 0)),
            invert: false,
        };
    } else if let Some((t, _)) = map_ns {
        // Blender's exporter links the roughness image here; the format says exponent.
        m.roughness = Scalar {
            value: 1.0,
            texture: Some((t, 0)),
            invert: !blender,
        };
        m.note(
            Assumed,
            if blender {
                "map_Ns は粗さの画像とみなした"
            } else {
                "map_Ns は光沢の画像とみなし、白黒を反転して粗さにした"
            },
        );
    }

    // Metal.
    m.metallic = Scalar::new(raw.pm.unwrap_or(0.0).clamp(0.0, 1.0));
    if let Some((t, _)) = map_pm {
        m.metallic = Scalar {
            value: 1.0,
            texture: Some((t, 0)),
            invert: false,
        };
    }
    let has_pm = raw.pm.is_some() || m.metallic.texture.is_some();
    if !has_pm {
        let mirror = matches!(raw.illum, Some(3 | 5 | 8)) && blender;
        if mirror {
            // Blender: illum 3 marks a metal, whose colour is Kd.
            m.metallic = Scalar::new(1.0);
            m.note(
                Converted,
                "illum 3 は Blender が金属に付ける印なので金属にした",
            );
        } else if max3(kd) < 0.05 && max3(ks) > 0.4 && m_texture_free(&m) {
            m.metallic = Scalar::new(1.0);
            m.base = BaseColor::Rgb {
                color: ks,
                texture: None,
            };
            m.note(
                Assumed,
                "拡散色が黒く鏡面色が明るいので金属とみなし、Ks を垂直反射率にした",
            );
        }
    }
    metal_note(&mut m);

    // Transparency.
    let d = raw.d.unwrap_or(1.0).clamp(0.0, 1.0);
    let ni = raw.ni.filter(|n| (1.0..=4.0).contains(n));
    let declared = matches!(raw.illum, Some(4 | 6 | 7 | 9));
    let named = super::clear_by_name(&raw.name).filter(|_| m_texture_free(&m) && map_d.is_none());
    if (declared || named.is_some()) && m.metallic.value < 0.5 {
        m.transmission = Scalar::new(1.0);
        let n = ni.filter(|&n| n > 1.0).or(named).unwrap_or(1.5);
        m.clear = ClearKind::Constant(n);
        if declared {
            let illum = raw.illum.unwrap_or(0);
            m.note(
                Converted,
                format!("illum {illum} は屈折する透明体。屈折率 {n:.3}"),
            );
        } else {
            m.note(
                Assumed,
                format!(
                    "ファイルには透明と書かれていないが、名前から透明体（屈折率 {n:.3}）と判断した。違うなら種類を選び直すこと"
                ),
            );
        }
        m.note(
            Assumed,
            "MTL には波長ごとの屈折率がないので、虹色の分散は出ない（実測ガラスに替えると出る）",
        );
        // `Tf` is the transmission filter. Without it a dark Kd only means "no diffuse".
        let tint = raw.tf.filter(|t| max3(*t) > 0.0);
        let color = tint.unwrap_or(if blender || max3(kd) > 0.3 {
            kd
        } else {
            [1.0; 3]
        });
        m.base = BaseColor::Rgb {
            color,
            texture: None,
        };
    } else {
        if let Some((mut t, _)) = map_d {
            // Alpha if the image has one that varies, else its grey value.
            let alpha = crate::render::texture::has_alpha(&images.list[t.image].encoded);
            t.space = ColorSpace::Linear;
            m.opacity = Scalar {
                value: if blender { 1.0 } else { d.max(1e-3) },
                texture: Some((t, if alpha { 3 } else { 0 })),
                invert: false,
            };
            m.note(
                Converted,
                "map_d は切り抜きにした（0.5 を境に、ある・ないの 2 値）",
            );
        } else if d < 1.0 {
            m.opacity = Scalar::new(d);
            m.note(
                Dropped,
                format!(
                    "半透明 d {d:.2} は使わない（不透明にした）。ガラスなら種類を「透明体」にする"
                ),
            );
        }
        // Coating.
        if max3(ks) > 0.0 || raw.pr.is_some() || has_pm {
            let n = ni.filter(|&n| n > 1.05).unwrap_or(1.5);
            m.coating = Some(n);
            super::gloss_note(&mut m);
        } else {
            m.note(Converted, "Ks が 0 なので、つやのない面にした");
        }
    }

    // Clear coat.
    if let Some(pc) = raw.pc.filter(|&x| x > 0.0) {
        m.note(Dropped, format!("クリアコート (Pc {pc:.2}) には未対応"));
    }

    // Emission.
    let ke = raw.ke.unwrap_or([0.0; 3]);
    if max3(ke) > 0.0 || map_ke.is_some() {
        let ke = if max3(ke) > 0.0 { ke } else { [1.0; 3] };
        let k = max3(ke);
        m.emission = Some(EmissionSpec {
            color: EmissionColor::Rgb(ke.map(|x| x / k)),
            luminance: k * super::DISPLAY_WHITE * super::luma(ke.map(|x| x / k)),
            texture: map_ke.map(|t| t.0),
        });
        emission_note(&mut m);
    }

    // Relief.
    if let Some((t, _)) = norm {
        m.normal_map = Some((t, 1.0));
        normal_note(&mut m);
    } else if let Some((t, bm)) = bump {
        if crate::render::texture::looks_like_normals(&images.list[t.image].encoded) {
            m.normal_map = Some((t, if bm > 0.0 { bm } else { 1.0 }));
            normal_note(&mut m);
        } else {
            m.note(
                Dropped,
                "map_Bump は高さの画像で、実寸の深さが書かれていないので使わない",
            );
        }
    }
    for (k, _) in &raw.maps {
        if matches!(k.as_str(), "map_ks" | "disp" | "refl" | "map_ps" | "map_pc") {
            m.note(Dropped, format!("{k} には未対応"));
        }
    }
    if !raw.other.is_empty() {
        m.note(Dropped, format!("使わない項目: {}", raw.other.join(", ")));
    }
    m
}

fn m_texture_free(m: &Material) -> bool {
    matches!(m.base, BaseColor::Rgb { texture: None, .. })
}

pub(super) fn metal_note(m: &mut Material) {
    if m.metallic.value > 0.0 && m.metal == MetalKind::FromColor {
        m.note(
            NoteLevel::Assumed,
            "金属の複素屈折率はファイルにない。垂直反射率が元の色と一致する n, k を波長ごとに求めた",
        );
    }
}

pub(super) fn emission_note(m: &mut Material) {
    let l = m.emission.as_ref().map_or(0.0, |e| e.luminance);
    m.note(
        NoteLevel::Assumed,
        format!(
            "発光の強さに単位がないので、1.0 を sRGB の基準白 80 cd/m² とみなした（最大 {l:.0} cd/m²）。照明なら実際の輝度に直すこと"
        ),
    );
}

pub(super) fn normal_note(m: &mut Material) {
    m.note(
        NoteLevel::Dropped,
        "法線マップは使わない（echo は実際の形の面の向きで計算する）",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(text: &str, blender: bool) -> Material {
        let dir = std::env::temp_dir();
        convert(&parse(text)[0], blender, &mut Images::new(&dir))
    }

    #[test]
    fn texture_options_and_names_with_spaces() {
        let (t, bm, name) = map_line("-bm 0.5 -s 2 3 1 -o 0.25 0 -clamp on my wood (1).png");
        assert_eq!(name, "my wood (1).png");
        assert_eq!(bm, 0.5);
        assert_eq!(t.wrap, [WrapMode::Clamp; 2]);
        // File frame (u, v) = (0.5, 0.25): lookup (1.25, 0.75), i.e. v from the top 0.25.
        let (u, v) = (0.5, 1.0 - 0.25);
        let m = t.transform;
        assert!((m[0][0] * u + m[0][2] - 1.25).abs() < 1e-6);
        assert!((m[1][1] * v + m[1][2] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn phong_glass_metal_and_matte() {
        let m = one(
            "newmtl a\nKd 0.5 0.1 0.1\nKs 0.3 0.3 0.3\nNs 100\nillum 2",
            false,
        );
        assert_eq!(m.coating, Some(1.5));
        let alpha = m.roughness.value * m.roughness.value;
        assert!((alpha - (2.0_f32 / 102.0).sqrt()).abs() < 1e-6);
        let m = one("newmtl g\nKd 0 0 0\nNi 1.33\nd 0.1\nillum 7", false);
        assert_eq!(m.transmission.value, 1.0);
        assert_eq!(m.clear, ClearKind::Constant(1.33));
        assert_eq!(m.opacity.value, 1.0, "d is not coverage for glass");
        let m = one(
            "newmtl c\nKd 0 0 0\nKs 0.95 0.64 0.54\nNs 500\nillum 3",
            false,
        );
        assert_eq!(m.metallic.value, 1.0);
        let m = one("newmtl w\nKd 0.7 0.7 0.7\nKs 0 0 0", false);
        assert_eq!(m.coating, None);
        // Blender writes glass as an opaque white surface; only the name is left.
        let m = one(
            "newmtl Clear_Glass\nKd 1 1 1\nNs 1000\nNi 1.45\nd 1\nillum 2",
            true,
        );
        assert_eq!(
            (m.transmission.value, &m.clear),
            (1.0, &ClearKind::Constant(1.45))
        );
        assert!(
            m.notes
                .iter()
                .any(|n| n.level == NoteLevel::Assumed && n.text.contains("名前"))
        );
        let m = one("newmtl Glass_Frame\nKd 0.1 0.1 0.1\nillum 2", true);
        assert_eq!(m.transmission.value, 0.0);
        let m = one("newmtl t\nKd 0.7 0.7 0.7\nTr 0.25", false);
        assert_eq!(m.opacity.value, 0.75);
    }

    #[test]
    fn blender_exponent_round_trips() {
        for r in [0.0_f32, 0.2, 0.5, 1.0] {
            let ns = 1000.0 * (1.0 - r) * (1.0 - r);
            assert!((roughness_of_blender(ns) - r).abs() < 1e-5);
        }
    }

    #[test]
    fn missing_texture_is_reported() {
        let m = one("newmtl a\nmap_Kd nowhere/else.png", false);
        assert!(
            m.notes
                .iter()
                .any(|n| n.level == NoteLevel::Dropped && n.text.contains("else.png"))
        );
    }
}
