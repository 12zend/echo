//! Flows in pipes and bowls, winds, rain and running water.
//!
//! Terms: PH-04-022, PH-05-042, PH-05-085

use crate::gallery::{Light, Setting, View};
use crate::{Group, Phenomenon, input};

mod pane;
mod street;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[Phenomenon {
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
}];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[];

#[cfg(test)]
mod tests;
