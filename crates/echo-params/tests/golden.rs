//! Golden test: the defaults of `params/` must match `params/DEFAULTS.lock`.
//!
//! Changing a default changes this hash. Such a change needs lead approval
//! (AGENTS.md §1, docs/04 §1). After approval, update the lock with the new hash.

use std::fs;
use std::path::PathBuf;

use echo_params::Registry;

#[test]
fn golden() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../params");
    let registry = Registry::load_dir(&root).unwrap_or_else(|e| panic!("params/ must load: {e}"));

    let lock_path = root.join("DEFAULTS.lock");
    let lock = fs::read_to_string(&lock_path).unwrap_or_else(|e| {
        panic!(
            "{} not readable ({e}). Create it with the defaults hash.",
            lock_path.display()
        )
    });
    let expected = lock
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#'))
        .unwrap_or_else(|| panic!("{} has no hash line", lock_path.display()));

    let actual = registry.defaults_hash();
    assert!(
        actual == expected,
        "既定値が params/DEFAULTS.lock と一致しない。\n  lock:   {expected}\n  actual: {actual}\n\
         既定値の変更はリード承認が必要。承認後に lock を更新すること（更新手順は lock ファイル先頭のコメント）。"
    );
}
