//! What the menus of the blocks offer.

use echo_phenomena::library;

use crate::blocks::Take;
use crate::data;
use crate::program::{AssetKind, Project};

/// Name of the ground in the blocks for materials and contacts.
pub const GROUND: &str = "地面";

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
        "here" => &[("x", "x"), ("y", "y"), ("z", "z"), ("u", "u"), ("v", "v"), ("nm", "波長（nm）")],
        "cells" => &[("near", "近い点までの距離"), ("second", "二番目の点までの距離"), ("tone", "近い点の番号")],
        "edge" => &[("hold", "端の値"), ("zero", "0"), ("wrap", "反対側へ続く")],
        "channel" => &[("rgb", "反射率"), ("0", "赤の量"), ("1", "緑の量"), ("2", "青の量")],
        "ways" => &[("straight", "まっすぐ"), ("round", "円く")],
        "hull" => &[("box", "囲む箱"), ("ball", "球")],
        "show" => &[("1", "見せる"), ("0", "隠す")],
        "onoff" => &[("1", "入れる"), ("0", "切る")],
        "axis" => &[("x", "x"), ("y", "y"), ("z", "z")],
        "prop" => &[
            ("x", "x"), ("y", "y"), ("z", "z"), ("rx", "向き x"), ("ry", "向き y"), ("rz", "向き z"),
            ("w", "幅"), ("h", "高さ"), ("d", "奥行き"), ("volume", "体積（m³）"), ("area", "表面積（m²）"),
            ("sx", "倍率 x"), ("sy", "倍率 y"), ("sz", "倍率 z"), ("speed", "速さ"),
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
            "put_solid" | "put_surface" | "put_hull" | "put_faces" | "put_model" | "put_gas"
            | "put_source" | "copy" => b.fixed("name"),
            _ => None,
        };
        if let Some(n) = name.filter(|n| !n.is_empty() && !out.contains(n)) {
            out.push(n);
        }
    });
    out
}

/// Entries of the menu of a slot.
pub fn choices(project: &Project, take: Take) -> Vec<Choice> {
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
        "data" => data::curves()
            .into_iter()
            .map(|(group, id, label)| Choice {
                id,
                label,
                group: group.into(),
                about: String::new(),
            })
            .collect(),
        "model" => assets(AssetKind::Model),
        "image" => assets(AssetKind::Image),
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
pub fn label(project: &Project, take: Take, id: &str) -> String {
    let known = match take {
        // The long list is looked up directly.
        Take::Pick("param") => library::registry().def(id).ok().map(|d| d.label.clone()),
        Take::Pick(menu) => match fixed(menu) {
            Some(list) => list.iter().find(|c| c.0 == id).map(|c| c.1.into()),
            None => choices(project, take)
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

    /// Every menu of the table exists, and a new block starts with an entry of it.
    #[test]
    fn menus_have_the_defaults() {
        let p = Project::default();
        // These depend on the project.
        let own = ["model", "image"];
        for s in blocks::all() {
            for (key, take, default) in s.slots() {
                match take {
                    Take::Pick(m) if !own.contains(&m) => {
                        let list = choices(&p, take);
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
    fn names_are_offered() {
        let mut p = Project::default();
        let put = p.fresh("put_gas").unwrap();
        p.put(vec![put], &crate::program::Place::Loose(0, [0.0; 2]));
        assert_eq!(things(&p), ["煙"]);
        let about = |id: &str| label(&p, Take::Pick("data"), id);
        assert_eq!(
            (about("Au.n").as_str(), about("?").as_str()),
            ("金の n", "?")
        );
        assert_eq!(color("#ff8000"), Some([1.0, 128.0 / 255.0, 0.0]));
        assert_eq!(color("#ff80"), None);
    }
}
