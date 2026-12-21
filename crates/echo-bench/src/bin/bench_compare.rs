//! Compares two benchmark reports and prints a warning per item that became at least 20%
//! slower. Exits 0 when both files parse: regressions are warnings, not failures.
//!
//! Usage: `bench-compare <previous.json> <current.json>`

use std::path::Path;
use std::process::ExitCode;

use echo_bench::{REGRESSION_THRESHOLD, find_regressions, read_report};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [previous, current] = args.as_slice() else {
        eprintln!("usage: bench-compare <previous.json> <current.json>");
        return ExitCode::from(2);
    };
    let (prev, cur) = match (
        read_report(Path::new(previous)),
        read_report(Path::new(current)),
    ) {
        (Ok(p), Ok(c)) => (p, c),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("bench-compare: {e}");
            return ExitCode::FAILURE;
        }
    };
    for r in find_regressions(&prev.items, &cur.items, REGRESSION_THRESHOLD) {
        println!(
            "WARNING: {} is {:.0}% slower than {} ({:.3} ms -> {:.3} ms)",
            r.name,
            (r.ratio - 1.0) * 100.0,
            prev.commit,
            r.previous_ns / 1e6,
            r.current_ns / 1e6,
        );
    }
    ExitCode::SUCCESS
}
