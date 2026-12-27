//! Sparks, induction, electrolysis, batteries and light from solids.
//!
//! Terms: PH-07-001, PH-07-004, PH-07-005, PH-07-015, PH-07-016, PH-07-020, PH-07-021, PH-07-036,
//! PH-07-038, PH-07-047, PH-07-049, PH-07-051

mod coils;
mod magnets;

use crate::gallery::{Light, Setting, View};
use crate::{Group, Phenomenon, input};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "induction_heating",
        label: "コイルの中で赤くなる鋼",
        group: Group::Electric,
        terms: &["PH-07-036", "PH-07-013", "PH-07-038"],
        about: "交流の磁場が鋼の表面近くに渦電流を流し、その熱で縁から赤くなる。電流の深さ、熱の伝わり、放射を計算する。磁場はコイルの軸の上の値を使い、鋼がコイルに及ぼす影響は入れない。鋼の値は代表値（未照合）。画面の外の弱い作業灯を一つ足す",
        inputs: &[
            input(
                "current",
                "コイルの電流（最大値）",
                "A",
                2700.0,
                100.0,
                4000.0,
            ),
            input("frequency", "周波数", "kHz", 30.0, 3.0, 200.0),
            input("diameter", "鋼の直径", "mm", 36.0, 20.0, 60.0),
        ],
        duration: Some(20.0),
        view: View::new(
            [0.055, 0.215, 0.165],
            [0.0, 0.080, -0.006],
            32.0,
            Light::Dark,
        ),
        build: coils::induction_heating,
    },
    Phenomenon {
        id: "eddy_brake",
        label: "銅の輪の中をゆっくり落ちる磁石",
        group: Group::Electric,
        terms: &["PH-07-016", "PH-07-013"],
        about: "穴のあいた同じ磁石を二本の棒に沿って同時に落とし、等しい間隔の閃光で写した連続写真。右の棒は銅の輪が囲み、輪に流れる渦電流が落下を止めようとし、すぐ一定の速さになる。光るたびの像を重ねる代わりに、その場所に磁石を置く。磁石は小さな双極子として扱い、輪どうしの影響と棒の摩擦は入れない",
        inputs: &[
            input("wall", "銅の輪の厚さ", "mm", 2.5, 0.2, 8.0),
            input(
                "remanence",
                "磁石の強さ（残留磁束密度）",
                "T",
                1.25,
                0.0,
                1.4,
            ),
            input("flash", "閃光の間隔", "ms", 50.0, 10.0, 200.0),
        ],
        duration: Some(0.9),
        view: View::new([0.06, 0.25, 0.56], [0.0, 0.182, 0.0], 37.0, Light::Studio),
        build: coils::eddy_brake,
    },
    Phenomenon {
        id: "paramagnetic_oxygen",
        label: "磁石につく液体酸素",
        group: Group::Electric,
        terms: &["PH-07-020"],
        about: "酸素の分子は小さな磁石なので、液体酸素は磁場の強い所に引かれ、磁極の間に浮いて橋を作る。液面は磁場の圧力と重さの釣り合いから求め、沸騰で少しずつ減る。色は分子の対の吸収。磁極の磁場は面に並べた双極子の和で、表面張力、泡、霧、霜は入れない",
        inputs: &[
            input("field", "磁極の中央の磁束密度", "T", 1.0, 0.3, 2.0),
            input("gap", "磁極の間隔", "mm", 13.0, 6.0, 20.0),
            input("volume", "はじめの液体の量", "cm³", 6.5, 0.2, 12.0),
        ],
        duration: Some(20.0),
        view: View::new([0.03, 0.112, 0.19], [0.0, 0.093, 0.0], 19.0, Light::Studio),
        build: magnets::paramagnetic_oxygen,
    },
    Phenomenon {
        id: "floating_graphite",
        label: "磁石の上に浮く黒鉛の板",
        group: Group::Electric,
        terms: &["PH-07-021"],
        about: "黒鉛は磁場をわずかに嫌うので、N 極と S 極を交互に並べた磁石の上で、電源も冷却も無しに浮く。高さと向きは磁場のエネルギーと重さの釣り合いから求める。板の縁の重なりは乱数",
        inputs: &[
            input("magnet", "磁石の一辺", "mm", 12.0, 4.0, 30.0),
            input(
                "remanence",
                "磁石の強さ（残留磁束密度）",
                "T",
                1.3,
                0.0,
                1.45,
            ),
            input("plate", "板の一辺", "mm", 12.0, 3.0, 30.0),
            input("thickness", "板の厚さ", "mm", 0.5, 0.1, 3.0),
        ],
        duration: None,
        view: View::new(
            [0.030, 0.0235, 0.072],
            [0.0, 0.0145, 0.0],
            21.0,
            Light::Studio,
        ),
        build: magnets::floating_graphite,
    },
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("induction_heating", Setting::Place("room")),
    ("eddy_brake", Setting::Place("room")),
    ("paramagnetic_oxygen", Setting::Place("room")),
    ("floating_graphite", Setting::Place("room")),
];
