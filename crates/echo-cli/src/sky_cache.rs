//! Keeps the traced light of the sky between runs of the program.
//!
//! The light of the sky takes half a minute for a final picture and depends on the place, the time and the
//! atmosphere only. The program computes the same numbers for the same input, so a file from an
//! earlier run can stand in. When it is read, a few of its directions are traced again: unless they agree
//! to the last bit (the program or a parameter has changed), the file is ignored and written anew.
//!
//! Terms: PH-08-024

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::sync::OnceLock;

/// Stokes vector and its standard errors, for one direction and wavelength.
pub(crate) type Traced = ([f64; 4], [f64; 4]);

const SIZE: usize = 64;
/// How many directions are traced again.
const PROBES: usize = 12;

static FOLDER: OnceLock<PathBuf> = OnceLock::new();

/// Turns the cache on, in `folder`. Without this call nothing is read or written.
pub fn keep_in(folder: PathBuf) {
    // The first call counts.
    let _ = FOLDER.set(folder);
}

/// The usual folder for files that can be computed again.
pub fn usual_folder() -> Option<PathBuf> {
    let var = |k: &str| {
        std::env::var_os(k)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let base = if cfg!(target_os = "macos") {
        var("HOME")?.join("Library/Caches")
    } else if cfg!(windows) {
        var("LOCALAPPDATA")?
    } else {
        var("XDG_CACHE_HOME").or_else(|| Some(var("HOME")?.join(".cache")))?
    };
    Some(base.join("echo").join("sky"))
}

/// Results of the `count` tasks: from the file for `key`, or from `trace`, which computes all of them.
pub(crate) fn traced(
    key: &[f64],
    count: usize,
    one: impl Fn(usize) -> Traced,
    all: impl FnOnce() -> Vec<Traced>,
) -> Vec<Traced> {
    let Some(folder) = FOLDER.get() else {
        return all();
    };
    load_or(folder, key, count, one, all)
}

fn load_or(
    folder: &std::path::Path,
    key: &[f64],
    count: usize,
    one: impl Fn(usize) -> Traced,
    all: impl FnOnce() -> Vec<Traced>,
) -> Vec<Traced> {
    let mut h = DefaultHasher::new();
    count.hash(&mut h);
    key.iter().for_each(|x| x.to_bits().hash(&mut h));
    let path = folder.join(format!("{:016x}.sky", h.finish()));
    if let Some(old) = std::fs::read(&path).ok().and_then(|b| decode(&b, count)) {
        let bits = |t: &Traced| (t.0.map(f64::to_bits), t.1.map(f64::to_bits));
        let step = (count / PROBES).max(1);
        if (0..count)
            .step_by(step)
            .all(|i| bits(&one(i)) == bits(&old[i]))
        {
            return old;
        }
    }
    let new = all();
    // A full or read-only disk only costs time at the next run. The rename keeps other programs from
    // reading half a file.
    let part = path.with_extension(format!("{}.part", std::process::id()));
    let _ = std::fs::create_dir_all(folder)
        .and_then(|()| std::fs::write(&part, encode(&new)))
        .and_then(|()| std::fs::rename(&part, &path));
    new
}

fn encode(v: &[Traced]) -> Vec<u8> {
    v.iter()
        .flat_map(|(a, b)| a.iter().chain(b).flat_map(|x| x.to_le_bytes()))
        .collect()
}

fn decode(bytes: &[u8], count: usize) -> Option<Vec<Traced>> {
    if bytes.len() != count * SIZE {
        return None;
    }
    let at = |c: &[u8], k: usize| {
        let mut b = [0; 8];
        b.copy_from_slice(&c[8 * k..8 * k + 8]);
        f64::from_le_bytes(b)
    };
    Some(
        bytes
            .chunks_exact(SIZE)
            .map(|c| {
                (
                    std::array::from_fn(|k| at(c, k)),
                    std::array::from_fn(|k| at(c, 4 + k)),
                )
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kept_sky_is_used_until_the_program_changes() {
        let folder = std::env::temp_dir().join(format!("echo-sky-{}", std::process::id()));
        let sky = |k: f64| move |i: usize| ([i as f64 * k + 0.1; 4], [k; 4]);
        let run = |k: f64, key: f64| {
            let mut traced = false;
            let v = load_or(&folder, &[key], 100, sky(k), || {
                traced = true;
                (0..100).map(sky(k)).collect()
            });
            assert_eq!(v[57], sky(k)(57));
            traced
        };
        assert!(run(1.0, 0.0), "nothing is there yet");
        assert!(!run(1.0, 0.0), "kept");
        assert!(run(1.0, 1.0), "another sky");
        assert!(run(2.0, 0.0), "another program");
        assert!(!run(2.0, 0.0));
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
