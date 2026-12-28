//! Heat, melting, boiling and other changes of phase, as the things of a laboratory or a kitchen
//! show them: thermometers, tubes, rails, pistons and walls.
//!
//! Terms: PH-04-056, PH-06-006, PH-06-007, PH-06-009, PH-06-010, PH-06-019, PH-06-027, PH-06-054

mod beds;
#[cfg(test)]
mod checks;
mod cryo;
mod engines;
mod hot;
mod kit;
mod scales;
mod sections;
mod tubes;
use crate::gallery::{Light, Setting, View};
use crate::{Group, Phenomenon, input};

mod blown;
mod cold;
mod expand;
mod pond;
mod shore;
mod tools;
mod walls;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "ice_water",
        label: "氷水と温度計",
        group: Group::Water,
        terms: &["PH-06-009", "PH-06-010", "PH-06-019"],
        about: "冷凍庫の角氷を水に入れてかき混ぜると、水の熱が氷を 0 °C まで温め、一部を融かして、すぐに全体が 0 °C で釣り合う（熱平衡）。その後は部屋からコップを通って入る熱がすべて融解の潜熱になり、氷が残る間は温度計は融点の 0 °C を指したまま動かない。氷が無くなってから水は部屋の温度へ近づく。融点と潜熱、水と氷の比熱と密度は IAPWS の式（echo-thermo）。外側の熱伝達は空気の自然対流（鉛直面の簡略式、Holman）と放射。乾いた冬の部屋（露点が 0 °C 以下）とし、コップの外に露はつかない。上に出た氷が遅く融けることは入れない。角氷は同じ速さで小さくなり、角の丸み、中の気泡とひびは決まった形と乱数。水はガラス・氷・温度計のふちで毛管の高さだけ上がる。氷の山は浮力で浮く高さに置く。並びと傾きは乱数。机と窓、器と布は飾り",
        inputs: &[
            input("cubes", "角氷の数", "個", 8.0, 1.0, 12.0),
            input("side", "角氷の一辺", "cm", 2.5, 1.5, 3.0),
            input("freezer", "冷凍庫の温度", "°C", -18.0, -30.0, -1.0),
            input("water", "水の量", "g", 150.0, 60.0, 250.0),
            input("start", "注いだ水の温度", "°C", 15.0, 1.0, 40.0),
            input("room", "部屋の温度", "°C", 22.0, 5.0, 35.0),
            input("seed", "並び", "1", 3.0, 0.0, 99.0),
        ],
        duration: Some(1200.0),
        view: View::new([0.075, 0.165, 0.34], [0.0, 0.060, 0.0], 24.5, Light::Void),
        build: cold::ice_water,
    },
    Phenomenon {
        id: "rail_joint",
        label: "レールのつなぎ目のすき間",
        group: Group::Matter,
        terms: &["PH-06-006", "PH-06-007"],
        about: "25 m のレールを継ぎ目板でつなぎ、伸び縮みのためのすき間を空けて敷く。鋼の熱膨張（準調和模型、echo-thermo、室温で約 1.2×10⁻⁵ /K）で、冷えたレールは縮んですき間が開き、日に焼けたレールは伸びてすき間が閉じる。閉じた後は伸びられずに押し合う（座屈は入れない）。敷いたときの温度とすき間は代表値（unverified）。レールの断面は 50 kg レールの寸法を丸めたもの。砕石、枕木の割れ、さび、継ぎ目の油と土ぼこりは決まった形と乱数",
        inputs: &[
            input("rail", "レールの温度", "°C", 0.0, -20.0, 60.0),
            input("laid", "敷いたときの温度", "°C", 20.0, 0.0, 40.0),
            input("gap", "敷いたときのすき間", "mm", 6.0, 0.0, 15.0),
            input("length", "レールの長さ", "m", 25.0, 10.0, 50.0),
        ],
        duration: None,
        view: View::new(
            [0.62, 0.62, 1.75],
            [0.02, 0.17, 0.45],
            27.0,
            Light::Bare(52.0, 118.0),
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
        view: View::new([-1.0, 0.62, 1.9], [0.62, 1.70, -0.35], 52.0, Light::Void),
        build: walls::ghost_lines,
    },
    Phenomenon {
        id: "frozen_lake",
        label: "澄んだ氷と泡の柱、氷の下の魚",
        group: Group::Water,
        terms: &["PH-06-054"],
        about: "水は約 4 °C で最も重い（IAPWS の式、echo-thermo）。湖は冷えると 4 °C の水が底にたまり、0 °C の軽い水が上に残って上から凍り、水より軽い氷が浮いてふたになる。魚は氷の下の暖かい水にいる。氷の厚さは寒さの続いた日数からシュテファンの式（水からの熱と雪は入れない）。湖底から出るガスは毎日同じ所に上がり、氷の下で平たい泡になって凍り込む。氷は時間の平方根で厚くなるので、泡の円盤の間は下ほど狭い。円盤の厚さは毛管長から（接触角は unverified）。氷と水の屈折率の差（1.31 と 1.33）は無視して一つの透明な体とし、水の色は純水と岩の粉の吸収と、深い水が返す光（Morel と Prieur の式、粉の係数は unverified）。返す光は魚より下の一つの面から出るとする。氷の下の温度の層の厚さは代表値（unverified）。泡の場所と形、ひび、雪、魚、山は決まった形と乱数",
        inputs: &[
            input("days", "寒さの続いた日数", "日", 16.0, 4.0, 60.0),
            input("air", "気温", "°C", -8.0, -30.0, -2.0),
            input("every", "泡の出る間", "時間", 24.0, 12.0, 72.0),
            input("flour", "水に混じる岩の粉", "g/m³", 4.0, 0.1, 10.0),
            input("fish", "魚の数", "匹", 2.0, 0.0, 2.0),
            input("seed", "並び", "1", 1.0, 0.0, 99.0),
        ],
        duration: None,
        view: View::new(
            [0.0, 1.5, 3.2],
            [0.0, 0.0, -1.7],
            56.0,
            Light::Bare(30.0, 160.0),
        ),
        build: pond::frozen_lake,
    },
    Phenomenon {
        id: "wet_sand_footprint",
        label: "濡れた砂浜の足あと（ダイラタンシー）",
        group: Group::Matter,
        terms: &["PH-04-056"],
        about: "波が引いた砂は粒が密に詰まり、すき間が水で満ちて光っている。足が沈むと周りの砂がずれて粒どうしが乗り上げ、すき間が増える（ダイラタンシー、増え方はずれの tan ψ 倍、echo-continuum）。増えたすき間が表面の水を吸い込むので、足あとの周りだけ白っぽく乾いて見える。水は砂の中をしみ上がって戻り（ダルシーの流れ、透水係数はヘーゼンの式）、十数秒で元の暗い濡れた色に戻る。ずれが及ぶ幅、光る水の膜の厚さ、水の戻る勾配（1 とする）は代表値（unverified）。砂の色は測定値（乾と湿）の間を混ぜる。足の形、縁の崩れ、泡、貝がら、小石は決まった形と乱数",
        inputs: &[
            input("sink", "足の沈む深さ", "mm", 14.0, 5.0, 40.0),
            input("angle", "ダイラタンシー角", "°", 16.0, 0.0, 25.0),
            input(
                "grain",
                "砂粒の大きさ（細かい方から 10 %）",
                "mm",
                0.12,
                0.08,
                0.6,
            ),
            input("seed", "並び", "1", 1.0, 0.0, 99.0),
        ],
        duration: Some(8.0),
        view: View::new(
            [0.0, 0.50, 0.52],
            [0.0, 0.0, -0.10],
            45.0,
            Light::Bare(48.0, 205.0),
        ),
        build: shore::footprints,
    },
    Phenomenon {
        id: "blown_glass",
        label: "吹きガラス（ガラス転移と粘度）",
        group: Group::Fire,
        terms: &["PH-06-027"],
        about: "ガラスには決まった融点がなく、冷えるにつれて粘度が連続して大きくなり、やがて固体のようになる（ガラス転移）。炉から出した約 1050 °C のガラスを竿の先で吹く。ガラスと息の量から球の大きさと壁の厚さが決まり、壁は放射と空気で冷えるので、薄い側面は早く暗くなり、厚い先と首は熱が残る。竿は首の熱を奪う（その深さと届く長さは写真に合わせた値、unverified）。回す手を止めると、首が粘度（VFT の式、SRM 710 の定数、unverified）に応じて重みで曲がる。光はガラスの中の全体から出て、通る厚さと吸収で決まる（キルヒホッフ）。吸収は色の薄いこはく色のガラス程度の一つの値（unverified）、熱容量と放射率は代表値（unverified）。壁の厚さの中の温度の差は入れない。球の形、作業場、道具、鎖は決まった形と乱数",
        inputs: &[
            input("hot", "炉から出したときの温度", "°C", 1050.0, 900.0, 1250.0),
            input("seconds", "炉から出してからの時間", "秒", 12.0, 0.0, 60.0),
            input("glass", "ガラスの量", "g", 330.0, 100.0, 800.0),
            input("air", "吹き込んだ息", "mL", 260.0, 60.0, 1200.0),
            input("still", "竿を回さない時間", "秒", 1.0, 0.0, 10.0),
            input("dark", "ガラスの光の吸収", "1/m", 30.0, 1.0, 300.0),
            input("furnace", "炉の温度", "°C", 1180.0, 900.0, 1400.0),
        ],
        duration: Some(6.0),
        view: View::new([0.12, 1.13, 0.84], [0.045, 0.983, 0.0], 18.5, Light::Void),
        build: blown::blown_glass,
    },
    scales::BIMETAL_DIAL,
    scales::WET_AND_DRY,
    tubes::CRITICAL_TUBES,
    tubes::TRIPLE_POINT_CELL,
    tubes::BUMPING_TUBE,
    hot::CURIE_RELEASE,
    hot::FIRE_SYRINGE,
    sections::SOLDER_SECTION,
    sections::IRON_METEORITE,
    beds::CHARCOAL_DECOLOUR,
    beds::MIXED_BEADS,
    cryo::HELIUM_FOUNTAIN,
    cryo::CO2_EXTINGUISHER,
    engines::STIRLING_ENGINE,
    engines::RIJKE_TUBE,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[];

#[cfg(test)]
mod tests;
