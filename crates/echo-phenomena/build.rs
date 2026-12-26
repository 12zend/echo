//! Lists the files of `params/`, so that the library carries all definitions with it.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::{env, fs};

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    println!("cargo::rerun-if-changed={}", dir.display());
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .expect("params/ exists")
        .map(|e| e.expect("readable entry").path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect(&p, out);
        } else if p.extension().is_some_and(|e| e == "toml") {
            out.push(p);
        }
    }
}

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("set by cargo"));
    let root = root.join("../../params").canonicalize().expect("params/");
    let mut files = Vec::new();
    collect(&root, &mut files);
    let mut text = String::from("[\n");
    for f in &files {
        let name = f.strip_prefix(&root).expect("inside params/");
        writeln!(
            text,
            "({:?}, include_str!({f:?})),",
            name.display().to_string()
        )
        .expect("write to a string");
    }
    text.push(']');
    let out = PathBuf::from(env::var("OUT_DIR").expect("set by cargo"));
    fs::write(out.join("params.rs"), text).expect("write the list");
}
