//! `echo-studio [file]` opens the window. `echo-studio render <file> --out <image>` renders without one.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use echo_studio::doc::{Document, Transform};
use echo_studio::render::{develop, engine};
use echo_studio::{import, project};

const USAGE: &str = "使い方:
  echo-studio [プロジェクト | モデル]
  echo-studio render <プロジェクト | モデル | 現象の名前> --out <画像.png|.exr> [--size 幅x高さ] [--spp 数]
  echo-studio report <モデル>";

fn main() -> ExitCode {
    if let Some(folder) = echo_cli::sky_cache::usual_folder() {
        echo_cli::sky_cache::keep_in(folder);
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("render") => render(&args[1..]),
        Some("report") => report(&args[1..]),
        Some("-h" | "--help") => {
            println!("{USAGE}");
            Ok(())
        }
        // Finder starts bundles with a process serial number.
        Some(a) if a.starts_with("-psn") => echo_studio::gui::run(None),
        Some(a) => echo_studio::gui::run(Some(PathBuf::from(a))),
        None => echo_studio::gui::run(None),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("エラー: {e}");
            ExitCode::FAILURE
        }
    }
}

fn open(path: &Path) -> Result<Document, String> {
    if let Some(p) = path
        .to_str()
        .filter(|_| !path.exists())
        .and_then(echo_phenomena::find)
    {
        let mut doc = Document::default();
        let what = echo_studio::phenomena::Use {
            id: p.id.into(),
            inputs: std::collections::BTreeMap::new(),
            time: 0.5 * p.duration.unwrap_or(0.0),
        };
        let kind = echo_studio::doc::ObjectKind::Phenomenon(what);
        let id = doc.add(p.label, Transform::default(), kind);
        doc.show(id);
        return Ok(doc);
    }
    if !import::is_model(path) {
        return project::load(path);
    }
    let mut doc = Document::default();
    let file = import::load(path)?;
    let framed = file.camera.is_some();
    let id = import::insert(&mut doc, file, Transform::default())[0];
    if !framed {
        echo_studio::gui::view::frame(&mut doc, id);
    }
    Ok(doc)
}

fn render(args: &[String]) -> Result<(), String> {
    let mut it = args.iter();
    let input = it.next().ok_or(USAGE)?;
    let mut doc = open(Path::new(input))?;
    let mut out = None;
    while let Some(a) = it.next() {
        let v = it.next().ok_or(USAGE)?;
        match a.as_str() {
            "--out" => out = Some(PathBuf::from(v)),
            "--spp" => doc.render.spp = v.parse().map_err(|_| USAGE)?,
            "--size" => {
                let (w, h) = v.split_once('x').ok_or(USAGE)?;
                doc.render.width = w.parse().map_err(|_| USAGE)?;
                doc.render.height = h.parse().map_err(|_| USAGE)?;
            }
            _ => return Err(USAGE.into()),
        }
    }
    let out = out.ok_or(USAGE)?;
    let size = (doc.render.width as usize, doc.render.height as usize);
    let p = engine::render(&doc, size, doc.render.spp)?;
    println!(
        "{} x {}, {} spp, {:.1} s, シャッター {:.3e} s",
        p.width,
        p.height,
        p.samples,
        p.seconds,
        develop::shutter(&p.xyz, &doc.develop)
    );
    echo_studio::render::save_image(&p, &doc.develop, &out)
}

fn report(args: &[String]) -> Result<(), String> {
    let file = import::load(Path::new(args.first().ok_or(USAGE)?))?;
    println!(
        "{}: 三角形 {}, 大きさ {}",
        file.name,
        file.triangles(),
        import::length(file.extent())
    );
    let print = |n: &echo_studio::doc::Note| {
        use echo_studio::doc::NoteLevel;
        let mark = match n.level {
            NoteLevel::Converted => "変換",
            NoteLevel::Assumed => "仮定",
            NoteLevel::Dropped => "不使用",
        };
        println!("  [{mark}] {}", n.text);
    };
    file.notes.iter().for_each(print);
    for m in &file.materials {
        println!("材質「{}」", m.name);
        m.notes.iter().for_each(print);
        for s in &m.suggestions {
            println!("  [候補] {}", s.label());
        }
    }
    Ok(())
}
