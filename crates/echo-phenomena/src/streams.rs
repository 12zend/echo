//! Flows in pipes and bowls, winds, rain and running water.
//!
//! Terms: PH-04-022, PH-05-042, PH-05-085, PH-08-023, PH-09-022, PH-09-023

use crate::gallery::{Light, Setting, View};
use crate::{Group, Phenomenon, input};

mod pane;
mod ridges;
mod street;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "rain_on_window",
        label: "窓ガラスを伝う雨粒",
        group: Group::Water,
        terms: &["PH-04-022", "PH-05-042", "PH-05-085"],
        about: "夕暮れの窓の外側に雨粒が当たってくっつき、触れ合うと一つになって育つ。粒の形は、壁についた滴のヤング・ラプラスの式（傾きが小さいとした解）で、重さのために下ほど厚い。上と下の縁の角度の差が、水が進むときと退くときの接触角の差を超えると流れ落ち、通り道の粒を飲み込み、後ろに薄い膜（ランダウ・レヴィッチの厚さ）を残す。膜は切れて小さな粒の列になる。雨粒の大きさは Marshall–Palmer の分布。粒の一つ一つが、向こうの街を上下逆さまに映す小さなレンズになる。窓まで届く雨粒の割合、二つの接触角、流れる速さの式の対数の値、膜の幅と粒の間隔は代表値（unverified）。足の縁のでこぼこは乱数、流れる粒の尾の形は決まった形。蒸発とガラスの厚みの中の屈折（向きは変わらない）は入れない。街並み、車、灯りの明るさは決まった形と代表値（unverified）",
        inputs: &[
            input("rain", "雨の強さ", "mm/h", 14.0, 0.5, 50.0),
            input("wind", "窓へ向かう風", "m/s", 3.0, 0.2, 10.0),
            input("seconds", "降り始めてからの時間", "秒", 517.75, 0.0, 900.0),
            input("advancing", "進むときの接触角", "°", 46.0, 20.0, 75.0),
            input("receding", "退くときの接触角", "°", 20.0, 2.0, 60.0),
            input("dusk", "空の明るさ", "cd/m²", 35.0, 0.1, 2000.0),
            input("seed", "並び", "1", 1.0, 0.0, 99.0),
        ],
        duration: Some(8.0),
        view: View::new([0.075, 1.475, 1.05], [0.0, 1.5, 0.0], 6.4, Light::Void),
        build: pane::rain_on_window,
    },
    Phenomenon {
        id: "misty_ranges",
        label: "朝もやに重なる山なみ",
        group: Group::Air,
        terms: &["PH-08-023", "PH-09-022", "PH-09-023"],
        about: "湿った朝の空気の中に、木に覆われた尾根が何重にも重なる。目までの空気が光を散らして足すので、遠い尾根ほど山の色を失い、青白い空の色に近づく。もやは湿気でふくらんだ小さな粒で、量は乾いたときの散乱と湿度から決まり（ふくらみ方の指数は unverified）、短い波長ほど強く散らし（オングストローム指数 1.3）、上へ 500 m ごとに 1/e に薄くなる（代表値、unverified）。谷には晴れた夜に冷えてできた霧がたまる。霧の濃さは水の量と水滴の大きさから（echo-atmos）、散らす向きの分布はミー理論。谷の霧の上端の高さは入力で、冷え方からは計算しない。山の形、霧の上面の波とちぎれ方、木の並びは決まった形と乱数。4 km より遠い森は木の大きさのでこぼこで表す",
        inputs: &[
            input("dust", "乾いた空気のちりの散乱", "1/Mm", 30.0, 0.0, 500.0),
            input("humidity", "湿度", "%", 93.0, 40.0, 99.5),
            input("water", "霧の水の量", "g/m³", 0.12, 0.001, 0.5),
            input("drops", "霧の水滴の半径", "µm", 6.0, 2.0, 15.0),
            input("top", "霧の上端の高さ", "m", 300.0, 0.0, 600.0),
        ],
        duration: Some(60.0),
        view: View::new(
            ridges::EYE,
            [0.0, 380.0, -2900.0],
            21.0,
            Light::Bare(13.0, 196.0),
        ),
        build: ridges::misty_ranges,
    },
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    // The plain beyond the mountains.
    ("misty_ranges", Setting::Ground("turf")),
];

#[cfg(test)]
mod tests;
