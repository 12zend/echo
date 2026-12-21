//! `echo-cli` binary: `echo-cli render <scene.toml> --out <dir> [--params <dir>] [--threads <n>]`.
//!
//! Terms: PH-08-087, PH-28-004

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use echo_cli::{CliError, err, load_registry, output, render, setup};

const USAGE: &str =
    "usage: echo-cli render <scene.toml> --out <dir> [--params <dir>] [--threads <n>]";

struct RenderArgs {
    scene: PathBuf,
    out: PathBuf,
    params: PathBuf,
    threads: usize,
}

fn parse_render_args(args: &[String]) -> Result<RenderArgs, CliError> {
    let mut scene = None;
    let mut out = None;
    let mut params = PathBuf::from("params");
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => out = Some(PathBuf::from(next_value(&mut it, "--out")?)),
            "--params" => params = PathBuf::from(next_value(&mut it, "--params")?),
            "--threads" => {
                threads = next_value(&mut it, "--threads")?.parse().map_err(err)?;
            }
            other if other.starts_with("--") => {
                return Err(CliError(format!("unknown option: {other}\n{USAGE}")));
            }
            other => {
                if scene.replace(PathBuf::from(other)).is_some() {
                    return Err(CliError(format!("only one scene file is allowed\n{USAGE}")));
                }
            }
        }
    }
    Ok(RenderArgs {
        scene: scene.ok_or_else(|| CliError(format!("missing scene file\n{USAGE}")))?,
        out: out.ok_or_else(|| CliError(format!("missing --out <dir>\n{USAGE}")))?,
        params,
        threads: threads.max(1),
    })
}

fn next_value<'a>(
    it: &mut impl Iterator<Item = &'a String>,
    flag: &str,
) -> Result<&'a str, CliError> {
    it.next()
        .map(String::as_str)
        .ok_or_else(|| CliError(format!("{flag} needs a value")))
}

fn run_render(args: &[String]) -> Result<(), CliError> {
    let a = parse_render_args(args)?;
    let text = std::fs::read_to_string(&a.scene)
        .map_err(|e| CliError(format!("cannot read {}: {e}", a.scene.display())))?;
    let base = a.scene.parent().unwrap_or(std::path::Path::new("."));
    let registry = load_registry(&a.params)?;
    let started = Instant::now();
    let setup = setup::build(&text, base, &registry)?;
    let frame = render::render(&setup, a.threads)?;
    output::write_outputs(&a.out, &setup, &frame)?;
    eprintln!(
        "rendered {}x{} at {} spp in {:.2} s with {} thread(s) -> {}",
        setup.width,
        setup.height,
        setup.spp,
        started.elapsed().as_secs_f64(),
        a.threads,
        a.out.display()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("render") => run_render(&args[1..]),
        _ => Err(CliError(USAGE.to_string())),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
