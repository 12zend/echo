//! Keeps the lists in the documents in step with the catalogue: `echo-cli phenomena write-docs`.
//!
//! `docs/guides/phenomena.md` gets the tables of entries, finishes and sounds, and the notes of
//! `coverage/s*.md` name, for each term, what shows it in a rendered scene (`3D: ...`).
//!
//! Terms: PH-31-017

use std::collections::BTreeMap;
use std::fmt::Write;
use std::fs;
use std::path::Path;

use echo_phenomena::{Group, entries, sounds::SOUNDS, surfaces::FINISHES};

use crate::{CliError, err};

/// Terms that a rendered scene shows without an entry of the catalogue, by the part that computes them.
const BUILT_IN: &[(&str, &[&str])] = &[
    (
        "光の計算",
        &[
            "PH-08-001",
            "PH-08-002",
            "PH-08-005",
            "PH-08-006",
            "PH-08-007",
            "PH-08-008",
            "PH-08-009",
            "PH-08-010",
            "PH-08-011",
            "PH-08-012",
            "PH-08-017",
            "PH-08-019",
            "PH-08-020",
            "PH-08-027",
            "PH-08-028",
            "PH-08-038",
            "PH-08-051",
            "PH-08-057",
            "PH-08-084",
            "PH-08-085",
            "PH-08-087",
            "PH-08-088",
            "PH-07-032",
            "PH-07-033",
        ],
    ),
    (
        "空（[atmosphere]）",
        &[
            "PH-08-013",
            "PH-08-024",
            "PH-08-059",
            "PH-08-074",
            "PH-08-106",
            "PH-18-054",
        ],
    ),
    (
        "カメラ",
        &[
            "PH-08-047",
            "PH-08-048",
            "PH-08-049",
            "PH-28-001",
            "PH-28-002",
            "PH-28-003",
            "PH-28-004",
            "PH-28-005",
            "PH-28-006",
            "PH-28-007",
            "PH-28-008",
            "PH-28-009",
            "PH-28-010",
            "PH-28-011",
            "PH-28-013",
            "PH-06-017",
            "PH-20-002",
            "PH-20-004",
            "PH-20-015",
        ],
    ),
    (
        "レンズの設計（model = \"lens\"）",
        &[
            "PH-08-041",
            "PH-08-042",
            "PH-08-043",
            "PH-08-044",
            "PH-08-045",
            "PH-08-046",
        ],
    ),
    (
        "眼（[eye]）",
        &[
            "PH-16-004",
            "PH-16-009",
            "PH-16-025",
            "PH-16-026",
            "PH-16-027",
            "PH-16-028",
            "PH-16-033",
            "PH-16-073",
            "PH-16-010",
            "PH-16-011",
            "PH-16-012",
            "PH-16-014",
            "PH-16-015",
            "PH-16-016",
            "PH-16-017",
            "PH-16-018",
            "PH-16-019",
            "PH-16-031",
            "PH-16-032",
            "PH-16-072",
            "PH-08-056",
        ],
    ),
    (
        "耳（[ears]）",
        &[
            "PH-17-001",
            "PH-17-002",
            "PH-17-003",
            "PH-17-007",
            "PH-17-013",
            "PH-17-015",
            "PH-17-016",
            "PH-17-017",
            "PH-17-027",
            "PH-17-029",
            "PH-16-046",
            "PH-16-047",
        ],
    ),
    (
        "空気（[air]）",
        &[
            "PH-05-026",
            "PH-05-030",
            "PH-09-009",
            "PH-09-010",
            "PH-09-012",
            "PH-06-005",
            "PH-09-067",
        ],
    ),
];

/// For each term, what shows it.
///
/// Terms: PH-31-017
pub fn shown() -> BTreeMap<&'static str, Vec<String>> {
    let mut out: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    let mut add = |terms: &[&'static str], what: String| {
        for t in terms {
            let list = out.entry(t).or_default();
            if !list.contains(&what) {
                list.push(what.clone());
            }
        }
    };
    for (part, terms) in BUILT_IN {
        add(terms, (*part).to_string());
    }
    for p in entries() {
        add(p.terms, p.id.to_string());
    }
    for f in FINISHES {
        add(f.terms, format!("@{}", f.id));
    }
    for s in SOUNDS {
        add(s.terms, format!("音 {}", s.id));
    }
    out
}

/// The tables of the guide, from the heading of the phenomena up to the next hand-written one.
fn tables() -> String {
    let mut s = String::from("## 現象\n");
    for g in Group::ALL {
        let _ = write!(
            s,
            "\n### {}\n\n| 名前 | 現象 | 内容 | 用語 |\n|---|---|---|---|\n",
            g.label()
        );
        for p in entries().filter(|p| p.group == g) {
            let _ = writeln!(
                s,
                "| `{}` | {} | {} | {} |",
                p.id,
                p.label,
                p.about,
                p.terms.join(" ")
            );
        }
    }
    s.push_str("\n## 仕上げ\n\n| 名前 | 仕上げ | 内容 | 用語 |\n|---|---|---|---|\n");
    for f in FINISHES {
        let _ = writeln!(
            s,
            "| `{}` | {} | {} | {} |",
            f.id,
            f.label,
            f.about,
            f.terms.join(" ")
        );
    }
    s.push_str("\n## 音\n\n| 現象 | 内容 | 用語 |\n|---|---|---|\n");
    for x in SOUNDS {
        let _ = writeln!(s, "| `{}` | {} | {} |", x.id, x.about, x.terms.join(" "));
    }
    s.push('\n');
    s
}

/// The guide with fresh tables.
fn guide(old: &str) -> Result<String, CliError> {
    let (start, end) = ("## 現象\n", "## 3D の場面に置いていないもの");
    let a = old.find(start);
    let b = old.find(end);
    let (Some(a), Some(b)) = (a, b) else {
        return Err(CliError(format!("the guide has lost a heading: {end}")));
    };
    Ok(format!("{}{}{}", &old[..a], tables(), &old[b..]))
}

/// For each term, the labs that compute it: `[[screen]]` shows them on a monitor in a scene.
///
/// Terms: PH-20-007, PH-31-017
pub fn on_screen() -> BTreeMap<&'static str, Vec<String>> {
    let mut out: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    for lab in crate::lab::all_labs() {
        for t in lab.terms {
            out.entry(t).or_default().push(lab.id.to_string());
        }
    }
    out
}

/// A coverage table with fresh notes at the end of the last cell: `3D:` names what shows the term in a
/// scene; a term without one has `画面:` with the first lab that a monitor can show.
fn coverage(
    old: &str,
    shown: &BTreeMap<&'static str, Vec<String>>,
    screens: &BTreeMap<&'static str, Vec<String>>,
) -> String {
    let mut out = String::with_capacity(old.len());
    for line in old.lines() {
        let id = line
            .strip_prefix("| PH-")
            .and_then(|l| l.split(' ').next())
            .map(|n| format!("PH-{n}"));
        let Some(id) = id else {
            out.push_str(line);
            out.push('\n');
            continue;
        };
        let body = line.trim_end().trim_end_matches('|').trim_end();
        let (cells, note) = body.rsplit_once('|').unwrap_or((body, ""));
        let own = note
            .split("3D:")
            .next()
            .unwrap_or("")
            .split("画面:")
            .next()
            .unwrap_or("")
            .trim()
            .trim_end_matches(';')
            .trim();
        let fresh = shown
            .get(id.as_str())
            .map(|l| format!("3D: {}", l.join(", ")))
            .or_else(|| Some(format!("画面: {}", screens.get(id.as_str())?.first()?)));
        let note = match (own, fresh) {
            ("", None) => String::new(),
            ("", Some(f)) => f,
            (o, None) => o.to_string(),
            (o, Some(f)) => format!("{o}; {f}"),
        };
        let _ = writeln!(out, "{cells}| {note} |");
    }
    out
}

/// Files that are out of step under the repository `root`, with their fresh text.
///
/// # Errors
/// Fails when a file cannot be read.
pub fn stale(root: &Path) -> Result<Vec<(std::path::PathBuf, String)>, CliError> {
    let mut out = Vec::new();
    let mut check = |path: std::path::PathBuf, fresh: String, old: &str| {
        if fresh != old {
            out.push((path, fresh));
        }
    };
    let path = root.join("docs/guides/phenomena.md");
    let old = fs::read_to_string(&path).map_err(err)?;
    check(path, guide(&old)?, &old);
    let (shown, screens) = (shown(), on_screen());
    for i in 1..=31 {
        let path = root.join(format!("coverage/s{i:02}.md"));
        let old = fs::read_to_string(&path).map_err(err)?;
        check(path, coverage(&old, &shown, &screens), &old);
    }
    Ok(out)
}

/// Rewrites the files that are out of step. Returns a summary.
///
/// # Errors
/// Fails when a file cannot be read or written.
pub fn write(root: &Path) -> Result<String, CliError> {
    let stale = stale(root)?;
    let shown = shown();
    for (path, text) in &stale {
        fs::write(path, text).map_err(err)?;
    }
    Ok(format!(
        "{} files written; {} terms are shown in rendered scenes ({} entries, {} finishes, {} sounds), \
         {} more on a monitor\n",
        stale.len(),
        shown.len(),
        entries().count(),
        FINISHES.len(),
        SOUNDS.len(),
        on_screen()
            .keys()
            .filter(|t| !shown.contains_key(*t))
            .count()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notes_are_replaced_and_kept() {
        let shown = BTreeMap::from([("PH-01-001", vec!["a".to_string(), "b".to_string()])]);
        let old = "| ID | 備考 |\n| PH-01-001 | T-1 lab; 3D: old |\n| PH-01-002 | T-2; 3D: gone |\n| PH-01-003 |  |\n";
        let new = "| ID | 備考 |\n| PH-01-001 | T-1 lab; 3D: a, b |\n| PH-01-002 | T-2 |\n| PH-01-003 | 画面: x.y |\n";
        let screens = BTreeMap::from([
            ("PH-01-001", vec!["x.y".to_string()]),
            ("PH-01-003", vec!["x.y".to_string(), "x.z".to_string()]),
        ]);
        assert_eq!(coverage(old, &shown, &screens), new);
        // Writing twice changes nothing.
        assert_eq!(coverage(new, &shown, &screens), new);
    }

    /// `echo-cli phenomena write-docs` brings the documents up to date.
    #[test]
    fn the_documents_are_in_step_with_the_catalogue() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let files: Vec<_> = stale(&root).unwrap().into_iter().map(|f| f.0).collect();
        assert!(
            files.is_empty(),
            "run `echo-cli phenomena write-docs`: {files:?}"
        );
    }
}
