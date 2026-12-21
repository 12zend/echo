//! Generates term ID constants from `coverage/s*.md` (T-0009).
//! Placeholder: emits an empty file until T-0009 implements the parser.

use std::{env, fs, path::PathBuf};

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR")).join("terms_generated.rs");
    fs::write(out, "// generated: no terms yet\n").expect("write terms_generated.rs");
    println!("cargo:rerun-if-changed=build.rs");
}
