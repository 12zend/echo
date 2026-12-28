//! What the menus of the blocks offer.

use echo_phenomena::library;
use echo_phenomena::{Input, surfaces};

use crate::blocks::Take;
use crate::program::{AssetKind, Block, Project};

/// Name of the ground in the blocks for materials and contacts.
pub const GROUND: &str = "地面";
/// Name of the surroundings that `put_place` puts.
pub const BACKDROP: &str = "背景";

/// Entry of a menu.
#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    /// Value in the slot.
    pub id: String,
    /// Label.
    pub label: String,
    /// Heading above it, if the menu has any.
    pub group: String,
    /// Further explanation.
    pub about: String,
}

fn choice(id: impl Into<String>, label: impl Into<String>) -> Choice {
    Choice {
        id: id.into(),
        label: label.into(),
        group: String::new(),
        about: String::new(),
    }
}

/// Menus that never change.
#[rustfmt::skip]
fn fixed(menu: &str) -> Option<&'static [(&'static str, &'static str)]> {
    Some(match menu {
        "stop" => &[("this", "この並び"), ("others", "ほかの並び"), ("all", "全部")],
        "arith" => &[("add", "＋"), ("sub", "−"), ("mul", "×"), ("div", "÷"), ("rem", "を割った余り"), ("pow", "の べき乗")],
        "compare" => &[("eq", "＝"), ("ne", "≠"), ("lt", "＜"), ("le", "≦"), ("gt", "＞"), ("ge", "≧")],
        "logic" => &[("and", "かつ"), ("or", "または"), ("xor", "片方だけ")],
        "truth" => &[("1", "はい"), ("0", "いいえ")],
        "math" => &[
            ("sqrt", "平方根"), ("abs", "絶対値"), ("neg", "符号を逆に"), ("sin", "sin"), ("cos", "cos"), ("tan", "tan"),
            ("asin", "asin"), ("acos", "acos"), ("atan", "atan"), ("ln", "自然対数"), ("log10", "常用対数"),
            ("exp", "e の"), ("floor", "切り下げ"), ("ceil", "切り上げ"), ("sign", "符号"), ("pi", "円周率 ×"),
        ],
        "minmax" => &[("max", "大きい方"), ("min", "小さい方")],
        "order" => &[("up", "小さい"), ("down", "大きい")],
        "fold" => &[("sum", "合計"), ("mean", "平均"), ("max", "最大"), ("min", "最小")],
        "shape" => &[
            ("box", "箱"), ("ball", "球"), ("cylinder", "円柱"), ("cone", "円すい"), ("capsule", "カプセル"),
            ("torus", "輪"), ("pyramid", "四角すい"), ("sheet", "板（厚さなし）"),
        ],
        "lamp" => &[("ball", "丸い明かり"), ("panel", "下向きの面の明かり")],
        "show" => &[("1", "見せる"), ("0", "隠す")],
        "onoff" => &[("1", "入れる"), ("0", "切る")],
        "end" => &[("hold", "終わったら止まる"), ("loop", "終わったら始めに戻る")],
        "axis" => &[("x", "x"), ("y", "y"), ("z", "z")],
        "prop" => &[
            ("x", "x"), ("y", "y"), ("z", "z"), ("rx", "向き x"), ("ry", "向き y"), ("rz", "向き z"),
            ("w", "幅"), ("h", "高さ"), ("d", "奥行き"), ("scale", "倍率"), ("speed", "速さ"),
            ("vx", "速さ x"), ("vy", "速さ y"), ("vz", "速さ z"), ("mass", "重さ"), ("energy", "運動エネルギー"),
        ],
        "develop" => &[("glare", "レンズのにじみ（%）"), ("denoise", "ざらつき除去（0〜2）"), ("local", "明暗差の圧縮（0〜1）"), ("grain", "センサーのノイズ（0 か 1）")],
        "tone" => &[("Camera", "カメラ"), ("SoftHighlights", "明るい所だけ圧縮"), ("Clip", "切り捨て")],
        "camera" => &[
            ("x", "x"), ("y", "y"), ("z", "z"), ("tx", "見ている点の x"), ("ty", "見ている点の y"), ("tz", "見ている点の z"),
            ("lens", "レンズ（mm）"), ("f", "絞り"), ("distance", "見ている点までの距離"),
        ],
        "mouse" => &[("x", "x（m）"), ("z", "z（m）"), ("u", "横の割合"), ("v", "縦の割合")],
        "key" => &[
            ("space", "スペース"), ("up", "↑"), ("down", "↓"), ("left", "←"), ("right", "→"), ("enter", "Enter"),
            ("a", "A"), ("b", "B"), ("c", "C"), ("d", "D"), ("e", "E"), ("f", "F"), ("g", "G"), ("h", "H"), ("i", "I"),
            ("j", "J"), ("k", "K"), ("l", "L"), ("m", "M"), ("n", "N"), ("o", "O"), ("p", "P"), ("q", "Q"), ("r", "R"),
            ("s", "S"), ("t", "T"), ("u", "U"), ("v", "V"), ("w", "W"), ("x", "X"), ("y", "Y"), ("z", "Z"),
            ("0", "0"), ("1", "1"), ("2", "2"), ("3", "3"), ("4", "4"), ("5", "5"), ("6", "6"), ("7", "7"), ("8", "8"), ("9", "9"),
        ],
        _ => return None,
    })
}

/// Colour as `[0, 1]` sRGB values.
pub fn color(text: &str) -> Option<[f32; 3]> {
    let n = u32::from_str_radix(text.strip_prefix('#')?, 16).ok()?;
    (text.len() == 7).then(|| [n >> 16, n >> 8, n].map(|c| (c & 255) as f32 / 255.0))
}

/// Names of things that the program puts.
pub fn things(project: &Project) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    project.visit(&mut |b| {
        let name = match b.op.as_str() {
            "put_shape" | "put_phenomenon" | "put_on" | "put_lamp" | "put_model" | "copy" => {
                b.fixed("name")
            }
            "put_place" => Some(BACKDROP.into()),
            _ => None,
        };
        if let Some(n) = name.filter(|n| !n.is_empty() && !out.contains(n)) {
            out.push(n);
        }
    });
    out
}

/// Entries that the program puts under a name.
fn entries_of(project: &Project, thing: &str) -> Vec<String> {
    let mut out = Vec::new();
    project.visit(&mut |b| {
        let id = match b.op.as_str() {
            "put_phenomenon" | "put_on" if b.fixed("name").as_deref() == Some(thing) => {
                b.fixed("id")
            }
            "put_place" if thing == BACKDROP => b.fixed("place"),
            // A copy has the inputs of the original.
            "copy" if b.fixed("name").as_deref() == Some(thing) => {
                if let Some(from) = b.fixed("thing").filter(|f| f != thing) {
                    out.extend(entries_of(project, &from));
                }
                None
            }
            _ => None,
        };
        out.extend(id);
    });
    out
}

fn inputs(list: &[Input], group: &str) -> Vec<Choice> {
    list.iter()
        .map(|i| Choice {
            id: i.key.into(),
            label: if i.unit == "1" {
                i.label.into()
            } else {
                format!("{}（{}）", i.label, i.unit)
            },
            group: group.into(),
            about: format!("既定 {}、範囲 {}〜{}", i.default, i.min, i.max),
        })
        .collect()
}

/// Joins lists; an input with the same key counts once.
fn joined(lists: impl Iterator<Item = Vec<Choice>>) -> Vec<Choice> {
    let mut out: Vec<Choice> = Vec::new();
    for c in lists.flatten() {
        if !out.iter().any(|o| o.id == c.id) {
            out.push(c);
        }
    }
    out
}

/// Entries of the menu of a slot of `block`.
pub fn choices(project: &Project, take: Take, block: &Block) -> Vec<Choice> {
    let pairs = |list: &[(&str, &str)]| list.iter().map(|&(a, b)| choice(a, b)).collect();
    let names = |list: &[String]| list.iter().map(|n| choice(n, n)).collect();
    let assets = |kind: AssetKind| {
        project
            .assets
            .iter()
            .filter(|a| a.kind == kind)
            .map(|a| choice(&a.name, &a.name))
            .collect()
    };
    let menu = match take {
        Take::Var => return names(&project.variables),
        Take::List => return names(&project.lists),
        Take::Thing => {
            let mut out = things(project);
            out.push(GROUND.into());
            return names(&out);
        }
        Take::Signal => {
            let mut out: Vec<String> = Vec::new();
            project.visit(&mut |b| {
                if let Some(s) = b.fixed("signal").filter(|s| !out.contains(s)) {
                    out.push(s);
                }
            });
            return names(&out);
        }
        Take::Pick(menu) => menu,
        _ => return Vec::new(),
    };
    if let Some(list) = fixed(menu) {
        return pairs(list);
    }
    match menu {
        "phenomenon" | "place" => {
            let mut out = Vec::new();
            for g in echo_phenomena::Group::ALL {
                if menu == "place" && g != echo_phenomena::Group::Place {
                    continue;
                }
                out.extend(
                    echo_phenomena::entries()
                        .filter(|p| p.group == g)
                        .map(|p| Choice {
                            id: p.id.into(),
                            label: p.label.into(),
                            group: g.label().into(),
                            about: p.about.into(),
                        }),
                );
            }
            out
        }
        "finish" => surfaces::FINISHES
            .iter()
            .map(|f| Choice {
                about: f.about.into(),
                ..choice(f.id, f.label)
            })
            .collect(),
        "metal" => pairs(&library::METALS),
        "clear" => pairs(&library::CLEARS),
        "surface" => pairs(&library::SURFACES),
        "model" => assets(AssetKind::Model),
        "image" => assets(AssetKind::Image),
        "input" => {
            let mine = block.fixed("thing").map(|t| entries_of(project, &t));
            let mine: Vec<_> = mine
                .iter()
                .flatten()
                .filter_map(|id| echo_phenomena::find(id))
                .collect();
            if mine.is_empty() {
                // The thing is known only when the program runs: everything that is put somewhere.
                let mut all = Vec::new();
                project.visit(&mut |b| {
                    let id = b.fixed("id").or_else(|| b.fixed("place"));
                    all.extend(id.and_then(|id| echo_phenomena::find(&id)));
                });
                return joined(all.iter().map(|p| inputs(p.inputs, p.label)));
            }
            joined(mine.iter().map(|p| inputs(p.inputs, p.label)))
        }
        "finish_input" => {
            let thing = block.fixed("thing");
            let mut mine = Vec::new();
            project.visit(&mut |b| {
                if b.op == "mat_finish" && (thing.is_none() || b.fixed("thing") == thing) {
                    mine.extend(b.fixed("finish").and_then(|f| surfaces::find(&f)));
                }
            });
            joined(mine.iter().map(|f| inputs(f.inputs, f.label)))
        }
        "param" => {
            let r = library::registry();
            r.ids()
                .filter_map(|id| r.def(id).ok())
                .map(|d| Choice {
                    id: d.id.clone(),
                    label: d.label.clone(),
                    group: d.id.split('.').next().unwrap_or("").into(),
                    about: format!(
                        "{}\n現実の値 {:e} {}、範囲 {:e}〜{:e}\n{}",
                        d.id, d.default, d.unit_str, d.range.0, d.range.1, d.source
                    ),
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

/// Label of the entry in a slot.
pub fn label(project: &Project, take: Take, block: &Block, id: &str) -> String {
    let known = match take {
        // The long lists are looked up directly.
        Take::Pick("phenomenon" | "place") => echo_phenomena::find(id).map(|p| p.label.into()),
        Take::Pick("finish") => surfaces::find(id).map(|f| f.label.into()),
        Take::Pick("param") => library::registry().def(id).ok().map(|d| d.label.clone()),
        Take::Pick(menu) => match fixed(menu) {
            Some(list) => list.iter().find(|c| c.0 == id).map(|c| c.1.into()),
            None => choices(project, take, block)
                .into_iter()
                .find(|c| c.id == id)
                .map(|c| c.label),
        },
        _ => Some(id.into()),
    };
    match known {
        Some(l) => l,
        None if id.is_empty() => "選ぶ".into(),
        None => id.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks;
    use crate::program::Lit;

    /// Every menu of the table exists, and a new block starts with an entry of it.
    #[test]
    fn menus_have_the_defaults() {
        let p = Project::default();
        // These depend on the project.
        let own = ["input", "finish_input", "model", "image"];
        for s in blocks::all() {
            for (key, take, default) in s.slots() {
                match take {
                    Take::Pick(m) if !own.contains(&m) => {
                        let list = choices(&p, take, &s.block(1));
                        assert!(
                            list.iter().any(|c| c.id == default.text()),
                            "{} {key}",
                            s.id
                        );
                    }
                    Take::Color => assert!(color(&default.text()).is_some(), "{} {key}", s.id),
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn inputs_follow_the_thing() {
        let mut p = Project::default();
        let put = p.fresh("put_phenomenon").unwrap();
        p.put(vec![put], &crate::program::Place::Loose(0, [0.0; 2]));
        let mut set = p.fresh("ph_set").unwrap();
        let take = Take::Pick("input");
        let keys = |p: &Project, b: &Block| -> Vec<String> {
            choices(p, take, b).into_iter().map(|c| c.id).collect()
        };
        assert_eq!(keys(&p, &set), ["speed", "soot", "temperature"]);
        set.slots.get_mut("thing").unwrap().lit = Lit::Text("?".into());
        assert_eq!(keys(&p, &set), ["speed", "soot", "temperature"]);
        assert!(things(&p).contains(&"ろうそく".to_string()));
        assert_eq!(color("#ff8000"), Some([1.0, 128.0 / 255.0, 0.0]));
        assert_eq!(color("#ff80"), None);
    }
}
