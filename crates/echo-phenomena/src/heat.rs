//! Heat, melting, boiling and other changes of phase, as the things of a laboratory or a kitchen
//! show them: thermometers, tubes, rails, pistons and walls.
//!
//! Terms: PH-06-006, PH-06-007, PH-06-009, PH-06-010, PH-06-019

use crate::gallery::{Light, Setting, View};
use crate::{Group, Phenomenon, input};

mod cold;
mod expand;
mod tools;
mod walls;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "ice_water",
        label: "氷水と温度計",
        group: Group::Water,
        terms: &["PH-06-009", "PH-06-010", "PH-06-019"],
        about: "冷凍庫の角氷を水に入れてかき混ぜると、水の熱が氷を 0 °C まで温め、一部を融かして、すぐに全体が 0 °C で釣り合う（熱平衡）。その後は部屋からコップを通って入る熱がすべて融解の潜熱になり、氷が残る間は温度計は融点の 0 °C を指したまま動かない。氷が無くなってから水は部屋の温度へ近づく。融点と潜熱、水と氷の比熱と密度は IAPWS の式（echo-thermo）。外側の熱伝達は空気の自然対流（鉛直面の簡略式、Holman）と放射。コップの外につく露と、上に出た氷が遅く融けることは入れない。角氷は同じ速さで小さくなり、角が丸くなるのは決まった形。氷の山は浮力で浮く高さに置く。並びと傾きは乱数",
        inputs: &[
            input("cubes", "角氷の数", "個", 8.0, 1.0, 12.0),
            input("side", "角氷の一辺", "cm", 2.5, 1.5, 3.0),
            input("freezer", "冷凍庫の温度", "°C", -18.0, -30.0, -1.0),
            input("water", "水の量", "g", 150.0, 60.0, 250.0),
            input("start", "注いだ水の温度", "°C", 15.0, 1.0, 40.0),
            input("room", "部屋の温度", "°C", 22.0, 5.0, 35.0),
            input("seed", "並び", "1", 3.0, 0.0, 99.0),
        ],
        duration: Some(14_400.0),
        view: View::new(
            [0.13, 0.14, 0.27],
            [0.0, 0.07, 0.0],
            24.0,
            Light::Day(35.0, 150.0),
        ),
        build: cold::ice_water,
    },
    Phenomenon {
        id: "rail_joint",
        label: "レールのつなぎ目のすき間",
        group: Group::Matter,
        terms: &["PH-06-006", "PH-06-007"],
        about: "25 m のレールを継ぎ目板でつなぎ、伸び縮みのためのすき間を空けて敷く。鋼の熱膨張（準調和模型、echo-thermo、室温で約 1.2×10⁻⁵ /K）で、冷えたレールは縮んですき間が開き、日に焼けたレールは伸びてすき間が閉じる。閉じた後は伸びられずに押し合う（座屈は入れない）。敷いたときの温度とすき間は代表値（unverified）。レールは 50 kg レールを箱で近似した形、枕木の並びとゆがみは決まった形と乱数",
        inputs: &[
            input("rail", "レールの温度", "°C", 0.0, -20.0, 60.0),
            input("laid", "敷いたときの温度", "°C", 20.0, 0.0, 40.0),
            input("gap", "敷いたときのすき間", "mm", 6.0, 0.0, 15.0),
            input("length", "レールの長さ", "m", 25.0, 10.0, 50.0),
        ],
        duration: None,
        view: View::new(
            [0.9, 0.7, 1.7],
            [0.0, 0.17, 0.45],
            24.0,
            Light::Day(30.0, 110.0),
        ),
        build: expand::rail_joint,
    },
    Phenomenon {
        id: "ghost_lines",
        label: "天井に浮かぶ梁の筋（熱泳動）",
        group: Group::Air,
        terms: &["PH-06-057"],
        about: "冬、断熱材の入った天井では、熱をよく通す木の梁の下だけ天井の面が少し冷たい。部屋の暖かい空気の中のすすは、温度の勾配で冷たい側へ流される（熱泳動）ので、梁の下に多くつき、455 mm おきの灰色の筋になる。面の温度は板・断熱材・梁の熱抵抗（ISO 6946 の表面抵抗、代表的な熱伝導率、unverified）から、板の中の熱の広がりはぼかしで近似。流される速さは連続体の熱泳動の式（echo-thermo、K_T = 0.5）。すすの量と色の濃さの比は写真に合わせた値（unverified）",
        inputs: &[
            input("room", "部屋の温度", "°C", 21.0, 10.0, 28.0),
            input("attic", "屋根裏の温度", "°C", 0.0, -15.0, 20.0),
            input("insulation", "断熱材の厚さ", "mm", 105.0, 50.0, 300.0),
            input("years", "年数", "年", 10.0, 0.0, 30.0),
        ],
        duration: None,
        view: View::new(
            [0.6, 0.55, 2.3],
            [-0.7, 1.81, -0.6],
            50.0,
            Light::Day(30.0, 150.0),
        ),
        build: walls::ghost_lines,
    },
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("ice_water", Setting::Ground("concrete")),
    ("rail_joint", Setting::Place("gravel")),
    ("ghost_lines", Setting::Place("room")),
];

#[cfg(test)]
mod tests;
