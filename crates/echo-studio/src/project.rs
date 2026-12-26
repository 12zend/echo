//! Project file (`.echostudio`): magic, length of the JSON part, the JSON part, then the binary blobs
//! it lists. Models and images are stored inside, so a project can be moved freely.

use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::doc::{Document, ImageData, MeshData};

const MAGIC: &[u8; 8] = b"ECHOST01";

#[derive(Serialize, Deserialize)]
struct MeshHead {
    vertices: usize,
    triangles: usize,
    normals: bool,
    uvs: bool,
    colors: bool,
}

#[derive(Serialize, Deserialize)]
struct Head {
    document: Document,
    meshes: Vec<MeshHead>,
    images: Vec<(String, usize)>,
}

/// Writes the project. The old file stays until the new one is complete.
pub fn save(doc: &Document, path: &Path) -> Result<(), String> {
    let head = Head {
        document: doc.clone(),
        meshes: doc
            .meshes
            .iter()
            .map(|m| MeshHead {
                vertices: m.positions.len(),
                triangles: m.triangles.len(),
                normals: m.normals.is_some(),
                uvs: m.uvs.is_some(),
                colors: m.colors.is_some(),
            })
            .collect(),
        images: doc
            .images
            .iter()
            .map(|i| (i.name.clone(), i.encoded.len()))
            .collect(),
    };
    let json = serde_json::to_vec(&head).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("echostudio.part");
    let write = || -> std::io::Result<()> {
        let mut f = BufWriter::new(std::fs::File::create(&tmp)?);
        f.write_all(MAGIC)?;
        f.write_all(&(json.len() as u64).to_le_bytes())?;
        f.write_all(&json)?;
        for m in &doc.meshes {
            f.write_all(bytemuck::cast_slice(&m.positions))?;
            f.write_all(bytemuck::cast_slice(&m.triangles))?;
            if let Some(a) = &m.normals {
                f.write_all(bytemuck::cast_slice(a))?;
            }
            if let Some(a) = &m.uvs {
                f.write_all(bytemuck::cast_slice(a))?;
            }
            if let Some(a) = &m.colors {
                f.write_all(bytemuck::cast_slice(a))?;
            }
        }
        for i in &doc.images {
            f.write_all(&i.encoded)?;
        }
        f.into_inner()?.sync_all()?;
        std::fs::rename(&tmp, path)
    };
    write().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("保存できません: {e}")
    })
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.0.len() {
            return Err("ファイルが途中で切れています".into());
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }

    fn list<T: bytemuck::Pod>(&mut self, n: usize) -> Result<Vec<T>, String> {
        let n = n.checked_mul(size_of::<T>()).ok_or("大きさが不正です")?;
        Ok(bytemuck::pod_collect_to_vec(self.bytes(n)?))
    }
}

/// Reads a project.
pub fn load(path: &Path) -> Result<Document, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("開けません: {e}"))?;
    let mut r = Reader(&bytes);
    if r.bytes(8)? != MAGIC {
        return Err("echo studio のプロジェクトではありません".into());
    }
    let n = u64::from_le_bytes(r.bytes(8)?.try_into().map_err(|_| "壊れています")?);
    let json = r.bytes(usize::try_from(n).map_err(|_| "壊れています")?)?;
    let head: Head = serde_json::from_slice(json).map_err(|e| format!("内容を読めません: {e}"))?;
    let mut doc = head.document;
    for h in head.meshes {
        doc.meshes.push(Arc::new(MeshData {
            positions: r.list(h.vertices)?,
            triangles: r.list(h.triangles)?,
            normals: h.normals.then(|| r.list(h.triangles)).transpose()?,
            uvs: h.uvs.then(|| r.list(h.triangles)).transpose()?,
            colors: h.colors.then(|| r.list(h.triangles)).transpose()?,
        }));
    }
    for (name, len) in head.images {
        doc.images.push(ImageData {
            name,
            encoded: Arc::new(r.bytes(len)?.to_vec()),
        });
    }
    doc.check()?;
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc::{ObjectKind, Transform};
    use crate::import;

    /// A textured OBJ goes through import, project file and back, and renders with the colour of its
    /// texture.
    #[test]
    fn import_save_load_render() {
        let dir = std::env::temp_dir().join(format!("echo-studio-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        image::RgbImage::from_pixel(4, 4, image::Rgb([200, 30, 30]))
            .save(dir.join("red paint.png"))
            .unwrap();
        std::fs::write(
            dir.join("a.mtl"),
            "newmtl m\nKd 1 1 1\nKs 0 0 0\nmap_Kd red paint.png\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("a.obj"),
            "mtllib a.mtl\nv -1 0 0\nv 1 0 0\nv 1 2 0\nv -1 2 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n\
             usemtl m\nf 1/1 2/2 3/3 4/4\n",
        )
        .unwrap();
        let mut doc = Document::default();
        let id = import::insert(
            &mut doc,
            import::load(&dir.join("a.obj")).unwrap(),
            Transform::default(),
        )[0];
        doc.world.sky = crate::doc::Sky::Uniform(1000.0);
        doc.camera.eye = glam::DVec3::new(0.0, 1.0, 3.0);
        doc.camera.target = glam::DVec3::new(0.0, 1.0, 0.0);
        let file = dir.join("p.echostudio");
        save(&doc, &file).unwrap();
        let back = load(&file).unwrap();
        assert_eq!(back.materials, doc.materials);
        assert_eq!(back.objects, doc.objects);
        assert_eq!(back.meshes[0].positions, doc.meshes[0].positions);
        assert_eq!(back.meshes[0].uvs, doc.meshes[0].uvs);
        assert_eq!(back.images[0].encoded, doc.images[0].encoded);
        assert!(matches!(
            back.object(id).unwrap().kind,
            ObjectKind::Model(_)
        ));
        let p = crate::render::engine::render(&back, (16, 16), 32).unwrap();
        let plain = crate::doc::Develop {
            auto_white: false,
            ..back.develop
        };
        let rgb = crate::render::develop::linear(&p.xyz, &plain)[8 * 16 + 8];
        // sRGB 200 and 30 are 0.578 and 0.013 in linear light.
        assert!((rgb[1] / rgb[0] - 0.0224).abs() < 0.02, "{rgb:?}");

        // A damaged file is an error, not a panic.
        let bytes = std::fs::read(&file).unwrap();
        for n in [0, 5, 12, 100, bytes.len() / 2, bytes.len() - 1] {
            std::fs::write(&file, &bytes[..n]).unwrap();
            assert!(load(&file).is_err());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
