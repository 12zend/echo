//! `cargo xtask bench` — runs the `echo-bench` micro-benchmarks, stores the result and warns
//! about regressions (T-0032).
//!
//! Steps:
//! 1. Runs each benchmark binary in release mode. Each prints one JSON measurement on stdout.
//! 2. Writes `bench/results/<date>-<git short hash>.json`, date from `date +%F`.
//! 3. Finds the most recently modified older result file. If there is one, runs `bench-compare`
//!    on the pair. Items 20% or more slower are printed as warnings.
//!
//! Regressions never fail the command. A failed benchmark run does.
//! Commands run from the repository root. The `CARGO` environment variable is used when set.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Benchmark binaries of `echo-bench`, in run order.
const BENCH_BINS: [&str; 3] = ["bench-philox", "bench-planck", "bench-path"];

const USAGE: &str = "usage: cargo xtask bench";

/// Entry point for `cargo xtask bench`.
pub fn run(args: &[String]) -> Result<(), String> {
    if let Some(arg) = args.first() {
        if arg == "-h" || arg == "--help" {
            println!("{USAGE}");
            return Ok(());
        }
        return Err(format!("unknown argument `{arg}`\n{USAGE}"));
    }

    let root = repo_root();
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let commit = command_stdout(&root, "git", &["rev-parse", "--short", "HEAD"])?;
    let date = command_stdout(&root, "date", &["+%F"])?;

    let mut items = Vec::with_capacity(BENCH_BINS.len());
    for bin in BENCH_BINS {
        println!("==> {bin}");
        let line = cargo_stdout(&root, &cargo, &run_args(bin))?;
        let line = line.trim();
        if !line.starts_with('{') {
            return Err(format!("`{bin}` did not print a JSON measurement: {line}"));
        }
        println!("    {line}");
        items.push(line.to_string());
    }

    let results_dir = root.join("bench").join("results");
    fs::create_dir_all(&results_dir).map_err(|e| format!("{}: {e}", results_dir.display()))?;
    let path = results_dir.join(format!("{date}-{commit}.json"));
    let json = format!(
        "{{\"date\":\"{date}\",\"commit\":\"{commit}\",\"items\":[{}]}}\n",
        items.join(",")
    );
    fs::write(&path, json).map_err(|e| format!("{}: {e}", path.display()))?;
    println!("saved {}", path.display());

    match previous_result(&results_dir, &path)? {
        None => println!("no previous result to compare with"),
        Some(previous) => {
            println!("==> compare with {}", previous.display());
            let compare_args = [
                "run",
                "-q",
                "--release",
                "-p",
                "echo-bench",
                "--bin",
                "bench-compare",
                "--",
            ];
            let mut args: Vec<String> = compare_args.iter().map(|s| s.to_string()).collect();
            args.push(previous.display().to_string());
            args.push(path.display().to_string());
            let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
            match cargo_stdout(&root, &cargo, &arg_refs) {
                Ok(out) if out.trim().is_empty() => println!("no regressions (20% threshold)"),
                Ok(out) => print!("{out}"),
                Err(e) => println!("warning: comparison failed: {e}"),
            }
        }
    }
    Ok(())
}

/// Arguments that run one benchmark binary in release mode with quiet cargo output.
fn run_args(bin: &str) -> Vec<&str> {
    vec!["run", "-q", "--release", "-p", "echo-bench", "--bin", bin]
}

/// The most recently modified `.json` file in `dir` other than `current`, if any.
fn previous_result(dir: &Path, current: &Path) -> Result<Option<PathBuf>, String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = entry.path();
        if path == current || path.extension().is_none_or(|ext| ext != "json") {
            continue;
        }
        let modified = entry
            .metadata()
            .and_then(|m| m.modified())
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if best.as_ref().is_none_or(|(time, _)| modified > *time) {
            best = Some((modified, path));
        }
    }
    Ok(best.map(|(_, path)| path))
}

/// Runs cargo with inherited stderr and returns its stdout. `Err` on a non-zero exit status.
fn cargo_stdout(root: &Path, cargo: &str, args: &[&str]) -> Result<String, String> {
    let output = Command::new(cargo)
        .args(args)
        .current_dir(root)
        .stderr(std::process::Stdio::inherit())
        .output()
        .map_err(|e| format!("failed to start `{cargo}`: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "`{cargo} {}` failed ({})",
            args.join(" "),
            output.status
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Runs a program and returns its trimmed stdout. `Err` on a non-zero exit status.
fn command_stdout(root: &Path, program: &str, args: &[&str]) -> Result<String, String> {
    let output = Command::new(program)
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|e| format!("failed to start `{program}`: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "`{program} {}` failed ({})",
            args.join(" "),
            output.status
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// The repository root: the parent of the `xtask` crate directory.
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_args_select_release_quiet_bin() {
        assert_eq!(
            run_args("bench-planck"),
            vec![
                "run",
                "-q",
                "--release",
                "-p",
                "echo-bench",
                "--bin",
                "bench-planck"
            ]
        );
    }

    #[test]
    fn benchmark_list_has_three_items() {
        assert_eq!(BENCH_BINS.len(), 3);
    }
}
