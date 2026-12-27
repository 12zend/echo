//! Ignition, spreading fire, blast waves, char and extinction.
//!
//! The entries are built in the modules below; this file holds their table and their surroundings.

use crate::gallery::{Light, Setting, View};
use crate::{Group, Phenomenon, input};

mod ball;
mod flame;
mod flicker;
mod log;
mod paper;
mod round;
mod stove;
mod wool;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "flicker",
        label: "管の中で歌う炎",
        group: Group::Fire,
        terms: &["PH-12-027", "PH-12-007"],
        about: "両端の開いたガラス管の中の炎。熱の出方が音とそろうと音が育ち、ガスの速さが音の高さで揺れて青い円錐に段がつく。音の育ち方は炎の置き場所と管の長さから、段は G 方程式から計算する。時間はスローモーション。揺れの上限と音の損失は与えた値",
        inputs: &[
            input("length", "管の長さ", "m", 1.5, 0.6, 1.6),
            input(
                "place",
                "炎の位置（管の下端から、長さに対する比）",
                "1",
                0.25,
                0.05,
                0.9,
            ),
            input("speed", "ガスの速さ", "m/s", 1.0, 0.6, 2.0),
        ],
        duration: Some(0.12),
        view: View::new([0.0, 0.455, 0.30], [0.0, 0.438, 0.0], 10.5, Light::Overcast),
        build: flicker::build,
    },
    Phenomenon {
        id: "gas_stove_yellow",
        label: "空気の足りないガスこんろ",
        group: Group::Fire,
        terms: &["PH-12-028", "PH-12-008"],
        about: "ガスに先に混ざる空気が少ないと、炎が長く黄色くなり、一酸化炭素が残る。空気の割合から炎の長さとすすの量を求める。黄色はすすの光で、一酸化炭素は見えない（その分の熱だけ減らす）。先の揺れと穴ごとの差は乱数",
        inputs: &[
            input(
                "air",
                "先に混ざる空気（必要な量に対して）",
                "%",
                12.0,
                8.0,
                65.0,
            ),
            input("power", "火力", "kW", 3.5, 2.8, 6.0),
            input("soot", "すすの量", "ppm", 1.0, 0.0, 10.0),
            input("seed", "揺れの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(2.0),
        view: View::new([0.0, 0.17, 0.34], [0.0, 0.045, 0.0], 32.0, Light::Dark),
        build: stove::build,
    },
    Phenomenon {
        id: "smoulder",
        label: "くすぶって燃え広がる紙",
        group: Group::Fire,
        terms: &["PH-12-012", "PH-12-024", "PH-12-025"],
        about: "炎を出さずに進む赤い縁。縁の前の温度から紙が茶色く焦げて炭になる進み方を反応速度で求め、縁の後ろで炭が燃えて灰が残る。縁の進む速さは与えた値で、そのむら、灰の反りと割れ方は乱数。煙は空気の流れの計算",
        inputs: &[
            input("speed", "縁の進む速さ", "mm/s", 0.3, 0.1, 1.0),
            input("temperature", "縁の温度", "°C", 800.0, 500.0, 950.0),
            input("ash", "紙に含まれる鉱物（灰）", "%", 15.0, 0.0, 30.0),
            input("seed", "むらの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(180.0),
        view: View::new(
            [-0.035, 0.085, 0.10],
            [-0.040, 0.003, 0.012],
            27.0,
            Light::Overcast,
        ),
        build: paper::build,
    },
    Phenomenon {
        id: "log_char",
        label: "炭になってひび割れた薪",
        group: Group::Fire,
        terms: &["PH-12-024"],
        about: "火に当たった側から決まった速さで炭になり、縮んで四角いひびが入った薪。ひびの間隔は炭の深さに合わせる。表面の温度は炭の燃える熱と外へ逃げる熱のつり合いで、深いひびほど熱が逃げず明るく光る。ひびの並び、空気の当たり方、灰の付き方は乱数",
        inputs: &[
            input("minutes", "火に当たった時間", "分", 20.0, 3.0, 60.0),
            input("rate", "炭になる速さ", "mm/分", 0.65, 0.3, 1.5),
            input("burning", "炭の燃える熱", "kW/m²", 28.0, 0.0, 80.0),
            input("seed", "形の種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(300.0),
        view: View::new(
            [0.10, 0.25, 0.42],
            [0.03, 0.045, 0.0],
            32.0,
            Light::Overcast,
        ),
        build: log::build,
    },
    Phenomenon {
        id: "steel_wool",
        label: "燃えるスチールウール",
        group: Group::Fire,
        terms: &["PH-11-012", "PH-11-023"],
        about: "細い鉄の繊維が空気の酸素と結びついて赤く光り、黒い酸化鉄になる。繊維の温度は、酸化の熱と放射・空気への熱のつり合いを時間で解く。火の進む速さは与えた値、繊維の形は乱数",
        inputs: &[
            input("fibre", "繊維の太さ", "µm", 50.0, 20.0, 120.0),
            input("speed", "火の進む速さ", "mm/s", 9.0, 1.0, 40.0),
            input("fibres", "繊維の数", "1", 2600.0, 100.0, 8000.0),
            input("seed", "形の種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(12.0),
        view: View::new([0.04, 0.115, 0.19], [0.0, 0.02, 0.0], 34.0, Light::Overcast),
        build: wool::build,
    },
    Phenomenon {
        id: "microgravity_flame",
        label: "無重力で燃える燃料の滴",
        group: Group::Fire,
        terms: &["PH-12-019"],
        about: "細い糸に付けたヘプタンの滴。浮力が無いので蒸気は拡散だけで広がり、空気と出合う所に丸い青い炎ができる。滴の直径の 2 乗は決まった速さで減り、炎の大きさは蒸気の広がりの計算から決まる。縮む速さは与えた値",
        inputs: &[
            input("diameter", "はじめの滴の直径", "mm", 3.0, 1.0, 6.0),
            input("rate", "直径の 2 乗が減る速さ", "mm²/s", 0.75, 0.3, 1.2),
            input("temperature", "炎の温度", "K", 1700.0, 1200.0, 2300.0),
            input("soot", "すすの量", "ppm", 0.0, 0.0, 1.0),
        ],
        duration: Some(10.0),
        view: View::new([0.03, 0.065, 0.22], [0.0, 0.05, 0.0], 19.0, Light::Void),
        build: ball::build,
    },
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("flicker", Setting::Place("room")),
    ("smoulder", Setting::Place("room")),
    ("log_char", Setting::Ground("soil")),
    ("steel_wool", Setting::Place("room")),
    ("gas_stove_yellow", Setting::Place("room")),
];
