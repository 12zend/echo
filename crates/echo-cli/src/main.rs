//! `echo-cli` binary: `echo-cli render <scene.toml> --out <dir> [--params <dir>] [--threads <n>]`.
//!
//! Terms: PH-08-087, PH-28-004

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use echo_cli::world::{self, World};
use echo_cli::{CliError, err, film, output};

const USAGE: &str = "usage: echo-cli render <scene.toml> --out <dir> [--params <dir>] [--threads <n>]\n       echo-cli sky-dome <scene.toml> --out <dir> [--params <dir>] [--utc <YYYY-MM-DDTHH:MM:SSZ>]\n       echo-cli moon-view <scene.toml> --out <dir> [--params <dir>] [--utc <YYYY-MM-DDTHH:MM:SSZ>]\n       echo-cli planet-view <scene.toml> --out <dir> [--params <dir>] [--utc <YYYY-MM-DDTHH:MM:SSZ>]\n       echo-cli lab list|verify [--params <dir>]\n       echo-cli lab example <id> > <scene.toml>\n       echo-cli lab run <id> --out <dir> [--params <dir>]\n       echo-cli phenomena [<id>]\n       echo-cli phenomena example <id> > <scene.toml>";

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

fn run_render(args: &[String], world: &World) -> Result<(), CliError> {
    let a = parse_render_args(args)?;
    let text = std::fs::read_to_string(&a.scene)
        .map_err(|e| CliError(format!("cannot read {}: {e}", a.scene.display())))?;
    let base = a.scene.parent().unwrap_or(std::path::Path::new("."));
    let registry = world.registry(&a.params)?;
    let started = Instant::now();
    let extra = world.overrides(&a.params, &registry)?;
    let mut file: echo_cli::config::SceneFile = toml::from_str(&text).map_err(err)?;
    if world.clock != 0.0 {
        file = film::later(&file, world.clock);
    }
    let taken = film::take(&file, base, &registry, &extra, a.threads)?;
    let setup = &taken.setup;
    world::record(&a.out, &taken.params)?;
    output::write_outputs(&a.out, setup, &taken.frame)?;
    if let (Some(photo), Some(section)) = (&taken.photo, &file.photo) {
        film::write_photo(&a.out, photo, section.jpeg_quality)?;
    }
    if let Some(ears) = &file.ears {
        let heard = echo_cli::ears::hear(&file, &taken.params, ears)?;
        echo_cli::ears::write_sound(&a.out, &heard)?;
    }
    if let Some(eye) = &taken.eye {
        film::write_eye(&a.out, (setup.width, setup.height), eye, film::EYE_FILE)?;
    }
    if let Some(between) = file.eye.as_ref().and_then(|e| e.between_m) {
        for (side, name) in [(-0.5, "eye_left.png"), (0.5, "eye_right.png")] {
            let one = film::beside(&file, side * between);
            let taken = film::take(&one, base, &registry, &extra, a.threads)?;
            if let Some(eye) = &taken.eye {
                film::write_eye(&a.out, (setup.width, setup.height), eye, name)?;
            }
        }
    }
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
fn run_sky_dome(args: &[String], world: &World) -> Result<(), CliError> {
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
    let registry = world.registry(&params)?;
    let defaults = registry
        .with_overrides(&world.overrides(&params, &registry)?)
        .map_err(err)?;
    world::record(&out, &defaults)?;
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
fn run_moon_view(args: &[String], world: &World) -> Result<(), CliError> {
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
    let registry = world.registry(&params)?;
    let defaults = registry
        .with_overrides(&world.overrides(&params, &registry)?)
        .map_err(err)?;
    world::record(&out, &defaults)?;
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
fn run_lab_command(args: &[String], world: &World) -> Result<(), CliError> {
    let mut words = Vec::new();
    let mut out = None;
    let mut params = PathBuf::from("params");
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => out = Some(PathBuf::from(next_value(&mut it, "--out")?)),
            "--params" => params = PathBuf::from(next_value(&mut it, "--params")?),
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
            let problems = echo_lab::verify::verify_labs(&labs, &world.registry(&params)?);
            println!("{} labs, {} problems", labs.len(), problems.len());
            if problems.is_empty() {
                Ok(())
            } else {
                Err(CliError(problems.join("\n")))
            }
        }
        ["example", id] => {
            print!("{}", echo_cli::screen::example(id)?);
            Ok(())
        }
        ["run", id] => {
            let out = out.ok_or_else(|| CliError(format!("missing --out <dir>\n{USAGE}")))?;
            let registry = world.registry(&params)?;
            let overrides = world.overrides(&params, &registry)?;
            let result = echo_cli::lab::run_lab(id, &overrides, &registry, &out)?;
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
fn run_planet_view(args: &[String], world: &World) -> Result<(), CliError> {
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
    let registry = world.registry(&params)?;
    let defaults = registry
        .with_overrides(&world.overrides(&params, &registry)?)
        .map_err(err)?;
    world::record(&out, &defaults)?;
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
fn run_rainbow(args: &[String], world: &World) -> Result<(), CliError> {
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
    let registry = world.registry(&params)?;
    let defaults = registry
        .with_overrides(&world.overrides(&params, &registry)?)
        .map_err(err)?;
    world::record(&out, &defaults)?;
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

fn dispatch(command: &str, args: &[String], world: &World) -> Result<(), CliError> {
    match command {
        "render" => run_render(args, world),
        "sky-dome" => run_sky_dome(args, world),
        "rainbow" => run_rainbow(args, world),
        "moon-view" => run_moon_view(args, world),
        "planet-view" => run_planet_view(args, world),
        "lab" => run_lab_command(args, world),
        _ => Err(CliError(format!("{USAGE}\n{}", world::WORLD_USAGE))),
    }
}

/// The value of `flag` in `args`, or `default`.
fn flag_path(args: &[String], flag: &str, default: Option<&str>) -> Result<PathBuf, CliError> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
        .or(default)
        .map(PathBuf::from)
        .ok_or_else(|| CliError(format!("missing {flag} <dir>\n{USAGE}")))
}

/// `args` with the value of `--out` replaced.
fn with_out(args: &[String], out: &std::path::Path) -> Vec<String> {
    let mut args = args.to_vec();
    if let Some(i) = args.iter().position(|a| a == "--out") {
        if let Some(v) = args.get_mut(i + 1) {
            *v = out.display().to_string();
        }
    }
    args
}

/// Runs one command, once or once per frame of the keyframes.
fn run_world(command: &str, args: &[String], world: &World) -> Result<(), CliError> {
    let params = flag_path(args, "--params", Some("params"))?;
    let Some(times) = world.frame_times(&params)? else {
        return dispatch(command, args, world);
    };
    if world.play.is_some() && command != "render" {
        return Err(CliError("--play works with render only".into()));
    }
    let out = flag_path(args, "--out", None)?;
    for (i, &time) in times.iter().enumerate() {
        let frame = World {
            time: world.keyframes.is_some().then_some(time),
            clock: if world.play.is_some() { time } else { 0.0 },
            play: None,
            frames: None,
            ..world.clone()
        };
        eprintln!("frame {i}: t = {time} s");
        let args = with_out(args, &out.join(format!("frame_{i:04}")));
        dispatch(command, &args, &frame)?;
    }
    Ok(())
}

/// `echo-cli compare <command ...>`: the same command in reality and in the changed world.
fn run_compare(args: &[String], world: &World) -> Result<(), CliError> {
    let (command, args) = args
        .split_first()
        .ok_or_else(|| CliError(world::WORLD_USAGE.to_string()))?;
    if world.frames.is_some() {
        return Err(CliError("compare draws one time: use --time".into()));
    }
    let out = flag_path(args, "--out", None)?;
    let (reality, changed) = (out.join("reality"), out.join("counterfactual"));
    dispatch(command, &with_out(args, &reality), &World::default())?;
    dispatch(command, &with_out(args, &changed), world)?;
    for (name, mean) in world::compare_dirs(&reality, &changed, &out)? {
        println!("{name}: mean difference {:.2} / 255", mean * 255.0);
    }
    Ok(())
}

/// `phenomena [id]`: the catalogue or the inputs of an entry. `phenomena example <id>`: a scene file.
fn run_phenomena(args: &[String]) -> Result<(), CliError> {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    let text = match words.as_slice() {
        [] => echo_cli::phenomena::list(None)?,
        ["write-docs"] => echo_cli::docs::write(std::path::Path::new("."))?,
        ["example", id] => echo_cli::phenomena::example(id)?,
        [id] => echo_cli::phenomena::list(Some(id))?,
        _ => return Err(CliError(format!("phenomena [id] | example <id>\n{USAGE}"))),
    };
    print!("{text}");
    Ok(())
}

fn run_presets(args: &[String]) -> Result<(), CliError> {
    let params = flag_path(args, "--params", Some("params"))?;
    for p in world::load_presets(&params)? {
        println!("{}\t{}\t{}", p.name, p.label, p.description);
    }
    Ok(())
}

/// `export-usd <scene.toml> --out <file.usda>` and `import-usd <file.usda> --out <scene.toml>`.
fn run_usd(args: &[String], export: bool) -> Result<(), CliError> {
    let out = flag_path(args, "--out", None)?;
    let input = args
        .first()
        .filter(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .ok_or_else(|| CliError("missing input file".into()))?;
    let text = std::fs::read_to_string(&input)
        .map_err(|e| CliError(format!("cannot read {}: {e}", input.display())))?;
    let base = input.parent().unwrap_or(std::path::Path::new("."));
    let result = if export {
        let text = echo_cli::usd::anchor_paths(&text, base)?;
        echo_cli::usd::export(&text)?.to_usda()
    } else {
        let layer = echo_scene::usd::Layer::parse(&text).map_err(err)?;
        let (scene, notes) = echo_cli::usd::import(&layer)?;
        for n in notes {
            eprintln!("note: {n}");
        }
        scene
    };
    std::fs::write(&out, result).map_err(err)?;
    println!("-> {}", out.display());
    Ok(())
}

fn run(args: &[String]) -> Result<(), CliError> {
    let (world, args) = World::split(args)?;
    match args.split_first() {
        Some((c, rest)) if c == "compare" => run_compare(rest, &world),
        Some((c, rest)) if c == "presets" => run_presets(rest),
        Some((c, rest)) if c == "phenomena" => run_phenomena(rest),
        Some((c, rest)) if c == "export-usd" => run_usd(rest, true),
        Some((c, rest)) if c == "import-usd" => run_usd(rest, false),
        Some((c, rest)) => run_world(c, rest, &world),
        None => Err(CliError(format!("{USAGE}\n{}", world::WORLD_USAGE))),
    }
}

fn main() -> ExitCode {
    if let Some(folder) = echo_cli::sky_cache::usual_folder() {
        echo_cli::sky_cache::keep_in(folder);
    }
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
