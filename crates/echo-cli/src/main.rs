//! `echo-cli` binary: `echo-cli render <scene.toml> --out <dir> [--params <dir>] [--threads <n>]`.
//!
//! Terms: PH-08-087, PH-28-004

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use echo_cli::{CliError, err, load_registry, output, render, setup};

const USAGE: &str = "usage: echo-cli render <scene.toml> --out <dir> [--params <dir>] [--threads <n>]\n       echo-cli sky-dome <scene.toml> --out <dir> [--params <dir>] [--utc <YYYY-MM-DDTHH:MM:SSZ>]\n       echo-cli moon-view <scene.toml> --out <dir> [--params <dir>] [--utc <YYYY-MM-DDTHH:MM:SSZ>]\n       echo-cli planet-view <scene.toml> --out <dir> [--params <dir>] [--utc <YYYY-MM-DDTHH:MM:SSZ>]\n       echo-cli lab list|verify [--params <dir>]\n       echo-cli lab run <id> --out <dir> [--set <param>=<SI value>]... [--params <dir>]";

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

/// `echo-cli sky-dome <scene.toml> --out <dir> [--params <dir>] [--utc <YYYY-MM-DDTHH:MM:SSZ>]`
/// (T-0078): the physical sky of the scene's place, drawn as a fisheye dome.
fn run_sky_dome(args: &[String]) -> Result<(), CliError> {
    let mut scene = None;
    let mut out = None;
    let mut params = PathBuf::from("params");
    let mut utc = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => out = Some(PathBuf::from(next_value(&mut it, "--out")?)),
            "--params" => params = PathBuf::from(next_value(&mut it, "--params")?),
            "--utc" => utc = Some(next_value(&mut it, "--utc")?.to_owned()),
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
    let scene = scene.ok_or_else(|| CliError(format!("missing scene file\n{USAGE}")))?;
    let out = out.ok_or_else(|| CliError(format!("missing --out <dir>\n{USAGE}")))?;
    let text = std::fs::read_to_string(&scene)
        .map_err(|e| CliError(format!("cannot read {}: {e}", scene.display())))?;
    let file: echo_cli::dome::DomeFile = toml::from_str(&text).map_err(err)?;
    let registry = load_registry(&params)?;
    let defaults = echo_cli::default_params(&registry)?;
    let started = Instant::now();
    let report = echo_cli::dome::render_dome(&defaults, &file, utc.as_deref(), &out)?;
    eprintln!(
        "sky dome: sun altitude {:.2}°, zenith luminance {:.4e} cd/m², max DoLP {:.3}, median DoLP {:.3}, zenith CCT {}, in {:.2} s -> {}",
        report.sun_altitude_deg,
        report.zenith_luminance_cd_m2,
        report.max_dolp,
        report.median_dolp,
        report
            .zenith_cct_k
            .map_or("undefined".to_owned(), |t| format!("{t:.0} K")),
        started.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}

/// `echo-cli moon-view <scene.toml> --out <dir> [--params <dir>] [--utc <YYYY-MM-DDTHH:MM:SSZ>]`
/// (T-0098): the Moon of the scene's place, drawn through a narrow field.
fn run_moon_view(args: &[String]) -> Result<(), CliError> {
    let mut scene = None;
    let mut out = None;
    let mut params = PathBuf::from("params");
    let mut utc = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => out = Some(PathBuf::from(next_value(&mut it, "--out")?)),
            "--params" => params = PathBuf::from(next_value(&mut it, "--params")?),
            "--utc" => utc = Some(next_value(&mut it, "--utc")?.to_owned()),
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
    let scene = scene.ok_or_else(|| CliError(format!("missing scene file\n{USAGE}")))?;
    let out = out.ok_or_else(|| CliError(format!("missing --out <dir>\n{USAGE}")))?;
    let text = std::fs::read_to_string(&scene)
        .map_err(|e| CliError(format!("cannot read {}: {e}", scene.display())))?;
    let file: echo_cli::moon::MoonFile = toml::from_str(&text).map_err(err)?;
    let registry = load_registry(&params)?;
    let defaults = echo_cli::default_params(&registry)?;
    let started = Instant::now();
    let report = echo_cli::moon::render_moon(&defaults, &file, utc.as_deref(), &out)?;
    let g = &report.geometry;
    eprintln!(
        "moon view: illuminated {:.4}, phase {:.2} deg, V {:.2} (outside atmosphere), altitude {:.2} deg, in {:.2} s -> {}",
        g.illuminated_fraction,
        g.phase_angle_rad.to_degrees(),
        report.magnitude_outside,
        g.altitude_rad.to_degrees(),
        started.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}

/// `echo-cli lab ...` (ADR-0008): lists, runs or verifies the phenomenon labs.
fn run_lab_command(args: &[String]) -> Result<(), CliError> {
    let mut words = Vec::new();
    let mut out = None;
    let mut params = PathBuf::from("params");
    let mut overrides = echo_params::Overrides::new();
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => out = Some(PathBuf::from(next_value(&mut it, "--out")?)),
            "--params" => params = PathBuf::from(next_value(&mut it, "--params")?),
            "--set" => {
                let text = next_value(&mut it, "--set")?;
                let (id, value) = text
                    .split_once('=')
                    .ok_or_else(|| CliError(format!("--set needs <param>=<value>: {text}")))?;
                overrides.set(id, value.parse().map_err(err)?);
            }
            other if other.starts_with("--") => {
                return Err(CliError(format!("unknown option: {other}\n{USAGE}")));
            }
            other => words.push(other),
        }
    }
    match words.as_slice() {
        ["list"] => {
            for lab in echo_cli::lab::all_labs() {
                println!("{}\t{}\t{}", lab.id, lab.title, lab.terms.join(" "));
            }
            Ok(())
        }
        ["verify"] => {
            let labs = echo_cli::lab::all_labs();
            let problems = echo_lab::verify::verify_labs(&labs, &load_registry(&params)?);
            println!("{} labs, {} problems", labs.len(), problems.len());
            if problems.is_empty() {
                Ok(())
            } else {
                Err(CliError(problems.join("\n")))
            }
        }
        ["run", id] => {
            let out = out.ok_or_else(|| CliError(format!("missing --out <dir>\n{USAGE}")))?;
            let result = echo_cli::lab::run_lab(id, &overrides, &load_registry(&params)?, &out)?;
            for c in &result.checks {
                println!(
                    "{} {}: {:.6e} (expected {:.6e} ± {:.2e}, {})",
                    if c.passed() { "ok  " } else { "FAIL" },
                    c.name,
                    c.value,
                    c.expected,
                    c.tolerance,
                    c.basis
                );
            }
            println!("-> {}", out.display());
            Ok(())
        }
        _ => Err(CliError(USAGE.to_string())),
    }
}

/// `echo-cli planet-view <scene.toml> --out <dir> [--params <dir>] [--utc <YYYY-MM-DDTHH:MM:SSZ>]`
/// (T-0100): the planet seen from space, with its sea, land and atmosphere.
fn run_planet_view(args: &[String]) -> Result<(), CliError> {
    let mut scene = None;
    let mut out = None;
    let mut params = PathBuf::from("params");
    let mut utc = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => out = Some(PathBuf::from(next_value(&mut it, "--out")?)),
            "--params" => params = PathBuf::from(next_value(&mut it, "--params")?),
            "--utc" => utc = Some(next_value(&mut it, "--utc")?.to_owned()),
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
    let scene = scene.ok_or_else(|| CliError(format!("missing scene file\n{USAGE}")))?;
    let out = out.ok_or_else(|| CliError(format!("missing --out <dir>\n{USAGE}")))?;
    let text = std::fs::read_to_string(&scene)
        .map_err(|e| CliError(format!("cannot read {}: {e}", scene.display())))?;
    let file: echo_cli::planet_view::PlanetFile = toml::from_str(&text).map_err(err)?;
    let registry = load_registry(&params)?;
    let defaults = echo_cli::default_params(&registry)?;
    let started = Instant::now();
    let report = echo_cli::planet_view::render_planet_view(&defaults, &file, utc.as_deref(), &out)?;
    eprintln!(
        "planet view: phase {:.2} deg, ground {} / top {} / missing {} px, sea {:.3}, in {:.2} s -> {}",
        report.phase_angle_rad.to_degrees(),
        report.ground_pixels,
        report.escape_pixels,
        report.missing_pixels,
        report.sea_fraction,
        started.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}

/// `echo-cli rainbow <scene.toml> --out <dir> ...` (T-0227): the sky of the scene's place seen
/// through a thin rain curtain, with the primary and the secondary rainbow.
fn run_rainbow(args: &[String]) -> Result<(), CliError> {
    use echo_cli::rainbow::{Camera, Curtain};
    let mut scene = None;
    let mut out = None;
    let mut params = PathBuf::from("params");
    let mut utc = None;
    let mut rate = 5.0;
    let mut distance = 200.0;
    let mut thickness = 50.0;
    let mut top = 1000.0;
    let mut width = 480usize;
    let mut height = 320usize;
    let mut hfov = 110.0;
    let mut pitch = 10.0;
    let mut observer = 1.5;
    let mut cache = PathBuf::from("target/rainbow/cache");
    fn number(it: &mut std::slice::Iter<'_, String>, flag: &str) -> Result<f64, CliError> {
        next_value(it, flag)?
            .parse::<f64>()
            .map_err(|e| CliError(format!("{flag}: {e}")))
    }
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => out = Some(PathBuf::from(next_value(&mut it, "--out")?)),
            "--params" => params = PathBuf::from(next_value(&mut it, "--params")?),
            "--utc" => utc = Some(next_value(&mut it, "--utc")?.to_owned()),
            "--rate" => rate = number(&mut it, "--rate")?,
            "--distance" => distance = number(&mut it, "--distance")?,
            "--thickness" => thickness = number(&mut it, "--thickness")?,
            "--top" => top = number(&mut it, "--top")?,
            "--width" => width = number(&mut it, "--width")? as usize,
            "--height" => height = number(&mut it, "--height")? as usize,
            "--hfov" => hfov = number(&mut it, "--hfov")?,
            "--pitch" => pitch = number(&mut it, "--pitch")?,
            "--observer-height" => observer = number(&mut it, "--observer-height")?,
            "--cache" => cache = PathBuf::from(next_value(&mut it, "--cache")?),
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
    let scene = scene.ok_or_else(|| CliError(format!("missing scene file\n{USAGE}")))?;
    let out = out.ok_or_else(|| CliError(format!("missing --out <dir>\n{USAGE}")))?;
    let text = std::fs::read_to_string(&scene)
        .map_err(|e| CliError(format!("cannot read {}: {e}", scene.display())))?;
    let file = echo_cli::rainbow::parse_scene(&text)?;
    let registry = load_registry(&params)?;
    let defaults = echo_cli::default_params(&registry)?;
    let curtain = Curtain {
        rate_mm_h: rate,
        distance_m: distance,
        thickness_m: thickness,
        top_m: top,
    };
    let camera = Camera {
        width,
        height,
        hfov_deg: hfov,
        pitch_deg: pitch,
        observer_height_m: observer,
    };
    let started = Instant::now();
    let report = echo_cli::rainbow::render_rainbow(
        &defaults,
        &file,
        &text,
        utc.as_deref(),
        curtain,
        camera,
        &params,
        &cache,
        &out,
    )?;
    eprintln!(
        "rainbow: sun altitude {:.2} deg, sky {:.1} s (cache hit {}), mie table {:.1} s, render {:.1} s, total {:.1} s -> {}",
        report.sun_altitude_deg,
        report.timing.sky_seconds,
        report.timing.sky_cached,
        report.timing.table_seconds,
        report.render_seconds,
        started.elapsed().as_secs_f64(),
        out.display()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("render") => run_render(&args[1..]),
        Some("sky-dome") => run_sky_dome(&args[1..]),
        Some("rainbow") => run_rainbow(&args[1..]),
        Some("moon-view") => run_moon_view(&args[1..]),
        Some("planet-view") => run_planet_view(&args[1..]),
        Some("lab") => run_lab_command(&args[1..]),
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
