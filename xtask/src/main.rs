//! `cargo xtask <command>` — repository automation.
//!
//! Commands:
//! - `check`    : fmt, clippy, tests, default-value golden, coverage consistency (T-0008)
//! - `coverage` : coverage table aggregation and term-ID consistency (T-0009)
//! - `bench`    : run benchmarks and warn on >20% regressions (T-0032)

mod bench;
mod check;
mod coverage;

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("bench") => bench::run(&args[1..]),
        Some("check") => check::run(&args[1..]),
        Some("coverage") => coverage::run(&args[1..]),
        _ => {
            eprintln!("usage: cargo xtask <bench|check|coverage> [args]");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("xtask: {e}");
            ExitCode::FAILURE
        }
    }
}
