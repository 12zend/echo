//! `cargo xtask coverage [--check]` — coverage table aggregation and term-ID consistency (T-0009).
//!
//! Reads `coverage/s*.md` and the `.rs` files under `crates/` (skipping `target/`) and reports:
//! 1. state totals per section and overall (printed unless `--check`);
//! 2. table problems: malformed or duplicate IDs, gaps in a section's numbering, a section number
//!    that differs from the file name, rows whose cell count differs from the header, unknown states;
//! 3. `PH-xx-yyy` / `PH_xx_yyy` references in code that are not in the tables;
//! 4. terms in state IMPL or later that no code references (the generated `tests/labs_*.rs`
//!    term lists do not count);
//! 5. terms in state VERIFIED or DEMO that no phenomenon lab (`src/labs/`, ADR-0008) names.
//!
//! With `--check`, any violation of (2) to (5) makes the command fail.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

const STATES: [&str; 6] = ["TODO", "CARD", "SPEC", "IMPL", "VERIFIED", "DEMO"];
/// States that require the term to be referenced from code (check 4).
const CODED_STATES: [&str; 3] = ["IMPL", "VERIFIED", "DEMO"];

#[derive(Debug, Clone, PartialEq, Eq)]
struct Term {
    id: String,
    state: String,
    section: u32,
    /// `coverage/s01.md:12`
    location: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Violation {
    location: String,
    message: String,
}

#[derive(Debug, Default)]
struct Analysis {
    terms: Vec<Term>,
    violations: Vec<Violation>,
}

#[derive(Debug, Clone, Copy)]
struct Columns {
    /// Number of cells in the header row.
    count: usize,
    id: usize,
    state: usize,
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut check = false;
    for arg in args {
        match arg.as_str() {
            "--check" => check = true,
            other => {
                return Err(format!(
                    "unknown argument `{other}` (usage: cargo xtask coverage [--check])"
                ));
            }
        }
    }

    let analysis = analyze(&repo_root())?;
    if !check {
        print_summary(&analysis);
    }
    for v in &analysis.violations {
        eprintln!("{}: {}", v.location, v.message);
    }
    match (analysis.violations.is_empty(), check) {
        (true, _) => {
            println!("coverage: no violations");
            Ok(())
        }
        (false, true) => Err(format!("{} violation(s) found", analysis.violations.len())),
        (false, false) => {
            println!(
                "coverage: {} violation(s) (not failing without --check)",
                analysis.violations.len()
            );
            Ok(())
        }
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives under the repository root")
        .to_path_buf()
}

fn analyze(root: &Path) -> Result<Analysis, String> {
    let mut a = Analysis::default();
    for (section, path) in section_files(&root.join("coverage"))? {
        let file = relative(root, &path);
        let text = fs::read_to_string(&path).map_err(|e| format!("{file}: {e}"))?;
        parse_section(&text, section, &file, &mut a);
    }
    check_duplicates(&mut a);
    check_references(root, &mut a)?;
    Ok(a)
}

/// Reads one section table. Rows are the lines of the first table whose header has an `ID` column.
fn parse_section(text: &str, section: u32, file: &str, a: &mut Analysis) {
    let mut columns: Option<Columns> = None;
    // Next expected sequence number within this section.
    let mut expected = 1u32;
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if !trimmed.starts_with('|') {
            continue;
        }
        let loc = format!("{file}:{}", idx + 1);
        let cells = split_cells(trimmed);
        let Some(cols) = columns else {
            if let Some(id) = cells.iter().position(|c| c == "ID") {
                match cells.iter().position(|c| c == "状態") {
                    Some(state) => {
                        columns = Some(Columns {
                            count: cells.len(),
                            id,
                            state,
                        })
                    }
                    None => a.violations.push(Violation {
                        location: loc,
                        message: "表の見出しに「状態」列がない".into(),
                    }),
                }
            }
            continue;
        };
        let id = cells.get(cols.id).cloned().unwrap_or_default();
        if !id.starts_with("PH-") {
            continue; // separator row or other text
        }
        if cells.len() != cols.count {
            a.violations.push(Violation {
                location: loc,
                message: format!(
                    "列数が見出し（{} 列）と違う（{} 列）",
                    cols.count,
                    cells.len()
                ),
            });
            continue;
        }
        if !is_term_id(&id) {
            a.violations.push(Violation {
                location: loc,
                message: format!("ID の形式が不正: {id}"),
            });
            continue;
        }
        let id_section: u32 = id[3..5].parse().expect("digits checked by is_term_id");
        let number: u32 = id[6..9].parse().expect("digits checked by is_term_id");
        if id_section != section {
            a.violations.push(Violation {
                location: loc.clone(),
                message: format!("ID {id} の分野番号 {id_section:02} が表のファイル名の分野 {section:02} と一致しない"),
            });
        }
        if number != expected {
            a.violations.push(Violation {
                location: loc.clone(),
                message: format!("連番が不正（期待 PH-{section:02}-{expected:03}、実際 {id}）: 欠番または並び順の違い"),
            });
        }
        expected = number + 1;

        let state = cells.get(cols.state).cloned().unwrap_or_default();
        if !STATES.contains(&state.as_str()) {
            a.violations.push(Violation {
                location: loc.clone(),
                message: format!("状態が不正: {state}（{}のいずれか）", STATES.join("/")),
            });
        }
        a.terms.push(Term {
            id,
            state,
            section,
            location: loc,
        });
    }
    if columns.is_none() {
        a.violations.push(Violation {
            location: file.to_string(),
            message: "表の見出し（ID 列）が見つからない".into(),
        });
    }
}

/// Reports IDs that appear more than once across all tables.
fn check_duplicates(a: &mut Analysis) {
    let mut first: HashMap<&str, &str> = HashMap::new();
    let mut dups = Vec::new();
    for t in &a.terms {
        match first.get(t.id.as_str()) {
            Some(prev) => dups.push(Violation {
                location: t.location.clone(),
                message: format!("用語 ID {} が重複（先の定義: {prev}）", t.id),
            }),
            None => {
                first.insert(&t.id, &t.location);
            }
        }
    }
    a.violations.extend(dups);
}

/// Check (3) and (4): code references must exist in the tables; coded states must be referenced.
fn check_references(root: &Path, a: &mut Analysis) -> Result<(), String> {
    let mut referenced: HashSet<String> = HashSet::new();
    let mut in_labs: HashSet<String> = HashSet::new();
    let mut found = Vec::new();
    {
        let known: HashSet<&str> = a.terms.iter().map(|t| t.id.as_str()).collect();
        for path in rust_files(&root.join("crates"))? {
            let file = relative(root, &path);
            let text = fs::read_to_string(&path).map_err(|e| format!("{file}: {e}"))?;
            for (idx, line) in text.lines().enumerate() {
                for id in find_term_refs(line) {
                    if known.contains(id.as_str()) {
                        if file.contains("/src/labs/") {
                            in_labs.insert(id.clone());
                        }
                        if !file.contains("/tests/labs_") {
                            referenced.insert(id);
                        }
                    } else {
                        found.push(Violation {
                            location: format!("{file}:{}", idx + 1),
                            message: format!(
                                "未定義の用語 ID {id} を参照している（coverage/ に無い）"
                            ),
                        });
                    }
                }
            }
        }
    }
    for t in &a.terms {
        if CODED_STATES.contains(&t.state.as_str()) && !referenced.contains(&t.id) {
            found.push(Violation {
                location: t.location.clone(),
                message: format!(
                    "状態 {} の用語 {} がコードで参照されていない（crates/ に {} か {} が必要）",
                    t.state,
                    t.id,
                    t.id,
                    t.id.replace('-', "_")
                ),
            });
        }
    }
    for t in &a.terms {
        if ["VERIFIED", "DEMO"].contains(&t.state.as_str()) && !in_labs.contains(&t.id) {
            found.push(Violation {
                location: t.location.clone(),
                message: format!(
                    "状態 {} の用語 {} の実験室が無い（crates/*/src/labs/ で挙げる。ADR-0008）",
                    t.state, t.id
                ),
            });
        }
    }
    a.violations.extend(found);
    Ok(())
}

fn print_summary(a: &Analysis) {
    let mut rows: BTreeMap<u32, [usize; 6]> = BTreeMap::new();
    for t in &a.terms {
        if let Some(si) = STATES.iter().position(|s| *s == t.state) {
            rows.entry(t.section).or_default()[si] += 1;
        }
    }
    let state_header: String = STATES.iter().map(|s| format!("{s:>10}")).collect();
    println!("{:<6}{:>7}{state_header}", "分野", "用語数");
    let mut grand = [0usize; 6];
    for (section, counts) in &rows {
        for (g, c) in grand.iter_mut().zip(counts) {
            *g += c;
        }
        let sum: usize = counts.iter().sum();
        let cells: String = counts.iter().map(|c| format!("{c:>10}")).collect();
        println!("{:<6}{sum:>7}{cells}", format!("s{section:02}"));
    }
    let total: usize = grand.iter().sum();
    let cells: String = grand.iter().map(|c| format!("{c:>10}")).collect();
    println!("{:<6}{total:>7}{cells}", "合計");
}

/// `coverage/s01.md` .. `coverage/s31.md`, sorted by section number.
fn section_files(dir: &Path) -> Result<Vec<(u32, PathBuf)>, String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut files = Vec::new();
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        let number = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_prefix('s')?.strip_suffix(".md"))
            .and_then(|digits| digits.parse::<u32>().ok());
        if let Some(number) = number {
            files.push((number, path));
        }
    }
    files.sort();
    Ok(files)
}

/// All `.rs` files under `dir`, skipping `target/` directories.
fn rust_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    if !dir.exists() {
        return Ok(out);
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let entries = fs::read_dir(&current).map_err(|e| format!("{}: {e}", current.display()))?;
        for entry in entries {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.is_dir() {
                if path.file_name().is_none_or(|name| name != "target") {
                    stack.push(path);
                }
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }
    out.sort();
    Ok(out)
}

fn split_cells(line: &str) -> Vec<String> {
    let inner = line.strip_prefix('|').unwrap_or(line);
    let inner = inner.strip_suffix('|').unwrap_or(inner);
    inner
        .split('|')
        .map(|cell| cell.trim().to_string())
        .collect()
}

/// `PH-xx-yyy` with ASCII digits.
fn is_term_id(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 9
        && &b[..3] == b"PH-"
        && b[5] == b'-'
        && b[3..5].iter().chain(&b[6..]).all(u8::is_ascii_digit)
}

/// Finds `PH-xx-yyy` and `PH_xx_yyy` (the generated constant form) as whole tokens.
/// Returns them normalized to the `PH-xx-yyy` form.
fn find_term_refs(line: &str) -> Vec<String> {
    let b = line.as_bytes();
    let is_word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut out = Vec::new();
    let mut i = 0;
    while i + 9 <= b.len() {
        let matched = b[i] == b'P'
            && b[i + 1] == b'H'
            && (b[i + 2] == b'-' || b[i + 2] == b'_')
            && (i == 0 || !is_word(b[i - 1]))
            && b[i + 3].is_ascii_digit()
            && b[i + 4].is_ascii_digit()
            && b[i + 5] == b[i + 2]
            && b[i + 6..i + 9].iter().all(u8::is_ascii_digit)
            && (i + 9 == b.len() || !is_word(b[i + 9]));
        if matched {
            out.push(format!(
                "PH-{}-{}",
                &line[i + 3..i + 5],
                &line[i + 6..i + 9]
            ));
            i += 9;
        } else {
            i += 1;
        }
    }
    out
}

fn relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .display()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = "| ID | 用語 | 説明 | 区分 | 最低ティア | 目標ティア | チャネル | 状態 | 備考 |\n|---|---|---|---|---|---|---|---|---|\n";

    fn row(id: &str, state: &str) -> String {
        format!("| {id} | 用語 | 説明 | C | T1 | T2 | 基盤 | {state} | |\n")
    }

    /// `# 見出し`, a blank line, the header, then the rows: the first row is on line 5.
    fn table(rows: &[String]) -> String {
        format!("# 試験\n\n{HEADER}{}", rows.concat())
    }

    /// A temporary repository layout, removed on drop.
    struct Fixture(PathBuf);

    impl Fixture {
        fn new(name: &str, files: &[(&str, String)]) -> Self {
            let root = std::env::temp_dir()
                .join(format!("echo-xtask-coverage-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            for (rel, text) in files {
                let path = root.join(rel);
                fs::create_dir_all(path.parent().expect("parent")).expect("create dir");
                fs::write(path, text).expect("write fixture");
            }
            Fixture(root)
        }

        fn analyze(&self) -> Analysis {
            analyze(&self.0).expect("analyze fixture")
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn messages(a: &Analysis) -> Vec<String> {
        a.violations
            .iter()
            .map(|v| format!("{}: {}", v.location, v.message))
            .collect()
    }

    #[test]
    fn clean_tables_and_references_pass() {
        let fx = Fixture::new(
            "clean",
            &[
                (
                    "coverage/s01.md",
                    table(&[row("PH-01-001", "TODO"), row("PH-01-002", "IMPL")]),
                ),
                (
                    "crates/a/src/lib.rs",
                    "// Terms: PH-01-002\npub const X: u8 = 1;\n// PH_01_001\n".to_string(),
                ),
            ],
        );
        let a = fx.analyze();
        assert!(a.violations.is_empty(), "{:?}", messages(&a));
        assert_eq!(a.terms.len(), 2);
        assert_eq!(a.terms.iter().filter(|t| t.state == "IMPL").count(), 1);
    }

    #[test]
    fn reports_unknown_reference_with_location_and_skips_target() {
        let fx = Fixture::new(
            "unknown",
            &[
                ("coverage/s01.md", table(&[row("PH-01-001", "TODO")])),
                (
                    "crates/a/src/lib.rs",
                    "pub fn f() {}\n// PH-01-999 is missing\n".to_string(),
                ),
                ("crates/a/target/gen.rs", "// PH-01-998\n".to_string()),
            ],
        );
        let a = fx.analyze();
        assert_eq!(messages(&a).len(), 1, "{:?}", messages(&a));
        assert_eq!(a.violations[0].location, "crates/a/src/lib.rs:2");
        assert!(a.violations[0].message.contains("PH-01-999"));
    }

    #[test]
    fn reports_duplicate_and_gap() {
        let fx = Fixture::new(
            "dup-gap",
            &[(
                "coverage/s01.md",
                table(&[
                    row("PH-01-001", "TODO"),
                    row("PH-01-001", "TODO"),
                    row("PH-01-003", "TODO"),
                ]),
            )],
        );
        let msgs = messages(&fx.analyze());
        assert!(
            msgs.iter()
                .any(|m| m.contains("重複") && m.contains("PH-01-001")),
            "{msgs:?}"
        );
        assert!(msgs.iter().any(|m| m.contains("連番")), "{msgs:?}");
    }

    #[test]
    fn reports_section_mismatch_bad_state_and_column_count() {
        let short_row = "| PH-01-002 | 用語 | 説明 | C | T1 | T2 | 基盤 | TODO |\n".to_string();
        let fx = Fixture::new(
            "shape",
            &[(
                "coverage/s02.md",
                table(&[row("PH-01-001", "TODO"), row("PH-02-002", "FOO"), short_row]),
            )],
        );
        let msgs = messages(&fx.analyze());
        assert!(msgs.iter().any(|m| m.contains("分野番号")), "{msgs:?}");
        assert!(msgs.iter().any(|m| m.contains("状態が不正")), "{msgs:?}");
        assert!(msgs.iter().any(|m| m.contains("列数")), "{msgs:?}");
    }

    #[test]
    fn reports_coded_term_without_reference() {
        let fx = Fixture::new(
            "unreferenced",
            &[("coverage/s01.md", table(&[row("PH-01-001", "IMPL")]))],
        );
        let a = fx.analyze();
        assert_eq!(messages(&a).len(), 1, "{:?}", messages(&a));
        assert_eq!(a.violations[0].location, "coverage/s01.md:5");
        assert!(a.violations[0].message.contains("PH-01-001"));
    }

    #[test]
    fn find_term_refs_requires_token_boundaries() {
        assert_eq!(
            find_term_refs("XPH-01-001 PH-01-0011 PH-01-001_x PH_01_002 PH-01-003,"),
            vec!["PH-01-002".to_string(), "PH-01-003".to_string()]
        );
    }
}
