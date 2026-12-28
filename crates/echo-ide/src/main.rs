//! `echo-ide [file]` opens the window. `run` and `check` work without one.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use echo_ide::gui::Options;
use echo_ide::player;
use echo_ide::program::Project;
use echo_ide::vm::{Input, Machine};
use echo_studio::render::engine;

const USAGE: &str = "使い方:
  echo-ide [プロジェクト.echo] [--picture 画像.png] [--seconds 秒] [--play yes]
      画面を開く。--picture は、その秒数のあとで画面を画像に書いて終わる
  echo-ide run <プロジェクト.echo> [--out フォルダー] [--seconds 秒] [--spp 数] [--size 幅x高さ] [--last 画像.png]
      画面なしで実行し、「写真」と「一コマずつ保存」の画像を書き出す。--last は最後の場面も一枚描く
  echo-ide check <プロジェクト.echo>
      実行せずに、ブロックの問題だけを調べる
  echo-ide examples <フォルダー>
      見本のプログラムを書き出す";

fn main() -> ExitCode {
    if let Some(folder) = echo_cli::sky_cache::usual_folder() {
        echo_cli::sky_cache::keep_in(folder);
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("run") => run(&args[1..]),
        Some("check") => check(&args[1..]),
        Some("examples") => examples(&args[1..]),
        Some("-h" | "--help") => {
            println!("{USAGE}");
            Ok(())
        }
        // Finder starts bundles with a process serial number.
        Some(a) if !a.starts_with("-psn") => window(&args),
        _ => echo_ide::gui::run(Options::default()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("エラー: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `[file] [--picture out.png] [--seconds 5] [--play yes]`
fn window(args: &[String]) -> Result<(), String> {
    let mut o = Options {
        seconds: 3.0,
        ..Options::default()
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if !a.starts_with("--") {
            o.file = Some(a.into());
            continue;
        }
        let v = it.next().ok_or(USAGE)?;
        match a.as_str() {
            "--picture" => o.picture = Some(v.into()),
            "--seconds" => o.seconds = v.parse().map_err(|_| USAGE)?,
            "--play" => o.play = v == "yes",
            _ => return Err(USAGE.into()),
        }
    }
    echo_ide::gui::run(o)
}

fn describe(project: &Project, p: &echo_ide::compile::Problem) -> String {
    let words = project
        .block(p.block)
        .and_then(|b| echo_ide::blocks::form(project, &b.op))
        .map(|f| echo_ide::blocks::words(&f.pieces));
    match words {
        Some(w) => format!("「{w}」: {}", p.text),
        None => p.text.clone(),
    }
}

fn check(args: &[String]) -> Result<(), String> {
    let project = Project::load(Path::new(args.first().ok_or(USAGE)?))?;
    let code = echo_ide::compile::compile(&project, None);
    if code.problems.is_empty() {
        println!("問題はありません（命令 {} 個）", code.ins.len());
        return Ok(());
    }
    let list: Vec<_> = code
        .problems
        .iter()
        .map(|p| describe(&project, p))
        .collect();
    Err(format!("{} 件の問題\n  {}", list.len(), list.join("\n  ")))
}

fn examples(args: &[String]) -> Result<(), String> {
    let folder = Path::new(args.first().ok_or(USAGE)?);
    std::fs::create_dir_all(folder).map_err(|e| e.to_string())?;
    for e in echo_ide::examples::ALL {
        let path = folder.join(format!("{}.echo", e.name));
        if path.exists() {
            println!("すでにあるので書きません: {}", path.display());
            continue;
        }
        (e.build)().save(&path)?;
        println!("{}", path.display());
    }
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    let mut it = args.iter();
    let file = PathBuf::from(it.next().ok_or(USAGE)?);
    let mut project = Project::load(&file)?;
    let mut folder = player::folder(Some(&file));
    let (mut seconds, mut spp, mut last) = (10.0_f64, None, None);
    while let Some(a) = it.next() {
        let v = it.next().ok_or(USAGE)?;
        match a.as_str() {
            "--out" => folder = PathBuf::from(v),
            "--seconds" => seconds = v.parse().map_err(|_| USAGE)?,
            "--spp" => spp = Some(v.parse::<u32>().map_err(|_| USAGE)?.max(1)),
            "--size" => {
                let (w, h) = v.split_once('x').ok_or(USAGE)?;
                let side = |x: &str| x.parse::<u32>().map(|x| x.clamp(16, 8192));
                project.settings.size = [side(w).map_err(|_| USAGE)?, side(h).map_err(|_| USAGE)?];
            }
            "--last" => last = Some(PathBuf::from(v)),
            _ => return Err(USAGE.into()),
        }
    }
    let mut m = Machine::new(&project, None);
    let (mut film, mut said, mut told) = (None, 0, 0);
    loop {
        m.tick(Input::default());
        while let Some(shot) = m.shots.pop_front() {
            let r = shot.doc.render;
            let size = (r.width as usize, r.height as usize);
            let p = engine::render(&shot.doc, size, spp.unwrap_or(shot.spp))?;
            println!("{}", player::save(&p, &shot, &folder, &mut film)?.display());
        }
        // The log drops its oldest lines; this program prints them as they come.
        for (t, text) in m.log.iter().skip(said) {
            println!("[{t:.2} s] {text}");
        }
        said = m.log.len();
        for p in m.problems.iter().skip(told) {
            eprintln!("問題: {}", describe(&project, p));
        }
        told = m.problems.len();
        if let Some(q) = m.question.clone() {
            println!("{q}");
            let mut line = String::new();
            std::io::stdin()
                .read_line(&mut line)
                .map_err(|e| e.to_string())?;
            m.answer(line.trim_end());
        }
        if m.idle() || m.fresh() && m.time() >= seconds {
            break;
        }
    }
    if let Some(path) = last {
        let doc = m.stage.document();
        let r = doc.render;
        let p = engine::render(
            &doc,
            (r.width as usize, r.height as usize),
            spp.unwrap_or(64),
        )?;
        echo_studio::render::save_image(&p, &doc.develop, &path)?;
        println!("{}（{:.1} 秒）", path.display(), p.seconds);
    }
    if m.problems.is_empty() {
        Ok(())
    } else {
        Err(format!("{} 件の問題がありました", m.problems.len()))
    }
}
