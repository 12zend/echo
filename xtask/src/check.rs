//! `cargo xtask check` — runs the repository check sequence (T-0008).
//!
//! Steps, run in this order. Each prints its name, the command, the result and the duration:
//! 1. `fmt`      : `cargo fmt --all -- --check`
//! 2. `clippy`   : `cargo clippy --workspace --all-targets --all-features -- -D warnings`
//! 3. `test`     : `cargo test --workspace --all-features` (GPU tests skip when no adapter)
//! 4. `golden`   : `cargo test -p echo-params --test golden`. Only when `params/DEFAULTS.lock`
//!    exists; otherwise skipped (T-0005 not integrated yet).
//! 5. `coverage` : `cargo run --quiet --package xtask -- coverage --check`. Skipped while the
//!    coverage command reports "not implemented" (T-0009 not integrated yet).
//!
//! Options:
//! - `--skip <step>`   do not run the named step (repeatable; `--skip=<step>` also accepted)
//! - `--only <step>`   run only the named steps (repeatable; `--only=<step>` also accepted)
//! - `-h`, `--help`    print usage
//!
//! Step names: `fmt`, `clippy`, `test`, `golden`, `coverage`.
//!
//! Execution stops at the first failing step; the returned error names that step.
//! Commands run from the repository root. The `CARGO` environment variable is used when set.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};
use std::time::{Duration, Instant};

const STEP_NAMES: [&str; 5] = ["fmt", "clippy", "test", "golden", "coverage"];

const USAGE: &str = "usage: cargo xtask check [--skip <step>]... [--only <step>]...\n\
steps: fmt, clippy, test, golden, coverage";

#[derive(Debug, Default, PartialEq, Eq)]
struct Options {
    skip: Vec<String>,
    only: Vec<String>,
    help: bool,
}

/// Parses the arguments that follow `check`.
fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut opts = Options::default();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((flag, value)) => (flag, Some(value.to_string())),
            None => (arg.as_str(), None),
        };
        match flag {
            "-h" | "--help" if inline.is_none() => opts.help = true,
            "--skip" | "--only" => {
                let value = match inline {
                    Some(value) => value,
                    None => iter
                        .next()
                        .cloned()
                        .ok_or_else(|| format!("{flag} requires a step name"))?,
                };
                validate_step(&value)?;
                if flag == "--skip" {
                    opts.skip.push(value);
                } else {
                    opts.only.push(value);
                }
            }
            other => return Err(format!("unknown argument `{other}`\n{USAGE}")),
        }
    }
    Ok(opts)
}

fn validate_step(name: &str) -> Result<(), String> {
    if STEP_NAMES.contains(&name) {
        Ok(())
    } else {
        Err(format!(
            "unknown step `{name}` (expected one of: {})",
            STEP_NAMES.join(", ")
        ))
    }
}

/// A step runs when it is listed in `--only` (if any is given) and not listed in `--skip`.
fn is_selected(opts: &Options, name: &str) -> bool {
    (opts.only.is_empty() || opts.only.iter().any(|s| s == name))
        && !opts.skip.iter().any(|s| s == name)
}

enum Outcome {
    Passed,
    Skipped(String),
    Failed(ExitStatus),
}

struct Record {
    name: &'static str,
    result: String,
    elapsed: Duration,
}

/// Entry point for `cargo xtask check`.
pub fn run(args: &[String]) -> Result<(), String> {
    let opts = parse_args(args)?;
    if opts.help {
        println!("{USAGE}");
        return Ok(());
    }

    let root = repo_root();
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let selected: Vec<&'static str> = STEP_NAMES
        .iter()
        .copied()
        .filter(|name| is_selected(&opts, name))
        .collect();
    if selected.is_empty() {
        println!("check: no steps selected");
        return Ok(());
    }

    let total = selected.len();
    let mut records: Vec<Record> = Vec::new();
    for (index, name) in selected.iter().enumerate() {
        println!("==> [{}/{}] {}", index + 1, total, name);
        let start = Instant::now();
        let outcome = execute(name, &root, &cargo)?;
        let elapsed = start.elapsed();
        let result = match outcome {
            Outcome::Passed => {
                println!("    ok ({})", fmt_duration(elapsed));
                "ok".to_string()
            }
            Outcome::Skipped(reason) => {
                println!("    skipped: {reason}");
                format!("skipped ({reason})")
            }
            Outcome::Failed(status) => {
                println!("    FAILED ({}, {})", fmt_duration(elapsed), status);
                records.push(Record {
                    name,
                    result: format!("FAILED ({status})"),
                    elapsed,
                });
                print_summary(&records);
                return Err(format!("check failed at step `{name}` ({status})"));
            }
        };
        records.push(Record {
            name,
            result,
            elapsed,
        });
    }

    print_summary(&records);
    println!("check: all steps passed");
    Ok(())
}

/// Runs one step. `Err` means the step could not be started at all.
fn execute(name: &str, root: &Path, cargo: &str) -> Result<Outcome, String> {
    match name {
        "fmt" => run_cargo(root, cargo, &["fmt", "--all", "--", "--check"]),
        "clippy" => run_cargo(
            root,
            cargo,
            &[
                "clippy",
                "--workspace",
                "--all-targets",
                "--all-features",
                "--",
                "-D",
                "warnings",
            ],
        ),
        "test" => run_cargo(root, cargo, &["test", "--workspace", "--all-features"]),
        "golden" => {
            if !root.join("params/DEFAULTS.lock").is_file() {
                return Ok(Outcome::Skipped(
                    "params/DEFAULTS.lock not found (T-0005 not integrated)".to_string(),
                ));
            }
            run_cargo(
                root,
                cargo,
                &["test", "-p", "echo-params", "--test", "golden"],
            )
        }
        "coverage" => run_coverage(root, cargo),
        other => Err(format!("internal error: unknown step `{other}`")),
    }
}

/// Runs `cargo <args>` with inherited stdio so the output streams to the terminal.
fn run_cargo(root: &Path, cargo: &str, args: &[&str]) -> Result<Outcome, String> {
    println!("    $ {cargo} {}", args.join(" "));
    let status = Command::new(cargo)
        .args(args)
        .current_dir(root)
        .status()
        .map_err(|e| format!("failed to start `{cargo}`: {e}"))?;
    Ok(if status.success() {
        Outcome::Passed
    } else {
        Outcome::Failed(status)
    })
}

/// Runs the coverage consistency check in a child process, skipping it while unimplemented.
fn run_coverage(root: &Path, cargo: &str) -> Result<Outcome, String> {
    let args = [
        "run",
        "--quiet",
        "--package",
        "xtask",
        "--",
        "coverage",
        "--check",
    ];
    println!("    $ {cargo} {}", args.join(" "));
    let output = Command::new(cargo)
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|e| format!("failed to start `{cargo}`: {e}"))?;
    if output.status.success() {
        print!("{}", String::from_utf8_lossy(&output.stdout));
        return Ok(Outcome::Passed);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.contains("not implemented") {
        return Ok(Outcome::Skipped(
            "coverage is not implemented yet (T-0009 not integrated)".to_string(),
        ));
    }
    print!("{}", String::from_utf8_lossy(&output.stdout));
    eprint!("{stderr}");
    Ok(Outcome::Failed(output.status))
}

fn print_summary(records: &[Record]) {
    println!("--- summary");
    for record in records {
        println!(
            "    {:<9} {:<28} {}",
            record.name,
            record.result,
            fmt_duration(record.elapsed)
        );
    }
}

fn fmt_duration(elapsed: Duration) -> String {
    format!("{:.2}s", elapsed.as_secs_f64())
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

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn no_arguments_selects_everything() {
        let opts = parse_args(&[]).unwrap();
        assert_eq!(opts, Options::default());
        for name in STEP_NAMES {
            assert!(is_selected(&opts, name));
        }
    }

    #[test]
    fn skip_accepts_separate_and_inline_values() {
        let opts = parse_args(&args(&["--skip", "clippy", "--skip=test"])).unwrap();
        assert_eq!(opts.skip, vec!["clippy", "test"]);
        assert!(!is_selected(&opts, "clippy"));
        assert!(!is_selected(&opts, "test"));
        assert!(is_selected(&opts, "fmt"));
    }

    #[test]
    fn only_restricts_selection() {
        let opts = parse_args(&args(&["--only", "golden", "--only=fmt"])).unwrap();
        assert!(is_selected(&opts, "golden"));
        assert!(is_selected(&opts, "fmt"));
        assert!(!is_selected(&opts, "test"));
    }

    #[test]
    fn skip_wins_over_only() {
        let opts = parse_args(&args(&["--only", "fmt", "--skip", "fmt"])).unwrap();
        assert!(!is_selected(&opts, "fmt"));
    }

    #[test]
    fn help_flag_is_recognised() {
        assert!(parse_args(&args(&["-h"])).unwrap().help);
        assert!(parse_args(&args(&["--help"])).unwrap().help);
    }

    #[test]
    fn unknown_step_is_rejected() {
        let err = parse_args(&args(&["--skip", "lint"])).unwrap_err();
        assert!(err.contains("unknown step `lint`"), "{err}");
    }

    #[test]
    fn missing_step_name_is_rejected() {
        let err = parse_args(&args(&["--only"])).unwrap_err();
        assert!(err.contains("--only requires a step name"), "{err}");
    }

    #[test]
    fn unknown_argument_is_rejected() {
        let err = parse_args(&args(&["--fast"])).unwrap_err();
        assert!(err.contains("unknown argument `--fast`"), "{err}");
    }

    #[test]
    fn repo_root_contains_workspace_manifest() {
        assert!(repo_root().join("Cargo.toml").is_file());
    }
}
