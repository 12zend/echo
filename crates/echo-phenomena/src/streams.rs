//! Flows in pipes and bowls, winds, rain and running water.
//!
//! Terms: PH-04-022, PH-05-042, PH-05-057, PH-05-071, PH-05-076, PH-05-084,
//! PH-05-085, PH-08-023, PH-09-022, PH-09-023

use crate::gallery::{Light, Setting, View};
use crate::{Group, Phenomenon, input};

mod jets;
mod kit;
mod lab;
mod pastes;
mod rain;
mod waters;
mod winds;
// Parts of other modules that are private there: implicit bodies, tanks and dyes.
#[allow(dead_code, clippy::duplicate_mod)]
#[path = "terrain/common.rs"]
mod common;
mod ketchup;
mod pane;
mod ridges;
mod rivers;
mod street;
mod tea;
#[allow(dead_code, clippy::duplicate_mod)]
#[path = "splash/tools.rs"]
mod tools;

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
            22.5,
            Light::Bare(13.0, 196.0),
        ),
        build: ridges::misty_ranges,
    },
    Phenomenon {
        id: "tea_leaves",
        label: "かき混ぜた紅茶の底に集まる茶葉",
        group: Group::Water,
        terms: &["PH-05-071"],
        about: "かき混ぜた紅茶が回ると、外側の圧力が高くなる。底のすぐ上では水がカップにこすれて遅く回るので、この圧力に負けて中央へ流れる（二次流れ）。底の茶葉はこの流れに運ばれて真ん中に集まる。回る速さは、底の薄い層が水を入れ替えながら止めていく式（1/(1+t/τ)²）で落ち、茶葉は水が決まった速さより遅くなると摩擦で止まる。底の流れの速さの割合、摩擦、茶葉の重さは代表値（unverified）。湯気は空気の流れを三次元で解く（echo-atmos）。紅茶の色は波長ごとの吸収（値は unverified）と深さから出る。茶葉の形と向き、積み重なり方は乱数と決まった形で、積み重なりの力は計算しない。カップ、受け皿、さじは飾り",
        inputs: &[
            input("turns", "混ぜ終わりの回る速さ", "回/秒", 1.6, 0.0, 4.0),
            input("seconds", "混ぜ終わってからの時間", "秒", 45.0, 0.0, 600.0),
            input("leaves", "茶葉の数", "枚", 170.0, 0.0, 300.0),
            input(
                "strength",
                "紅茶の濃さ（450 nm の吸収）",
                "1/m",
                130.0,
                0.0,
                1000.0,
            ),
            input("drink", "紅茶の温度", "°C", 70.0, 25.0, 95.0),
            input("seed", "並び", "1", 1.0, 0.0, 99.0),
        ],
        duration: Some(8.0),
        view: View::new(
            [0.03, 0.42, 0.21],
            [0.008, 0.02, -0.004],
            24.5,
            Light::Studio,
        ),
        build: tea::tea_leaves,
    },
    Phenomenon {
        id: "ketchup",
        label: "形を保つケチャップとポテト（降伏応力）",
        group: Group::Matter,
        terms: &["PH-05-076"],
        about: "ケチャップは、かかる力が決まった大きさ（降伏応力）を超えるまで流れない。瓶から出た太いひもが皿の上で渦に重なり、底にかかるずれの力 ρgh|∇s| が降伏応力より小さくなった所で止まるので、山のまま残り、ひだも消えない。水なら平らに広がる。小さな角は、表面張力がかける圧力が降伏応力の 2 倍より小さくなるまで丸くなる。止まるまでの速さは計算しない（止まった形だけが意味を持つ）。降伏応力、密度、表面張力は代表値（unverified）。ひもの太さと瓶の動き、引き上げたときに残る先のとがりは決まった形と乱数。ポテトは、上から降ろして二か所で支えられる所に置く（転がりは入れない）。形、焼き色、塩、皿は決まった形と乱数",
        inputs: &[
            input("yield", "降伏応力", "Pa", 28.0, 0.5, 100.0),
            input("grams", "ケチャップの量", "g", 24.0, 2.0, 40.0),
            input("chips", "ポテトの数", "本", 60.0, 0.0, 80.0),
            input("seed", "並び", "1", 1.0, 0.0, 99.0),
        ],
        duration: None,
        view: View::new(
            [0.12, 0.155, 0.30],
            [0.012, 0.016, 0.020],
            22.5,
            Light::Studio,
        ),
        build: ketchup::ketchup,
    },
    Phenomenon {
        id: "muddy_plume",
        label: "濁った川と澄んだ川の合流",
        group: Group::Earth,
        terms: &["PH-05-057", "PH-05-084"],
        about: "細かい泥を抱えた川（懸濁）と澄んだ川が一つになっても、水はすぐには混ざらない。速さの違う二つの流れの境目は波打って渦に巻き上がり（ケルビン・ヘルムホルツ不安定性）、下流ほど太い混ざり目になる。境目は、岬の先から流れ出る渦の列として平面の中で計算し（ビオ・サバールの式、丸い芯）、今そこにある水がどちらの川から来たかを、流れを逆にたどって決める。水の色は、水と泥の吸収と後方散乱から（Morel と Prieur の式、泥の係数は unverified）、浅い所は川底の色も透ける。川底から起こる小さい乱れの強さは代表値（unverified）で、形は乱数。両岸の摩擦、深さ方向の流れ、泥の沈降は入れない。境目が岬を離れるときの揺れ、泥のむら、川の形、岸、林は決まった形と乱数",
        inputs: &[
            input("silt", "濁った川の泥", "g/m³", 130.0, 0.0, 5000.0),
            input("clear_silt", "澄んだ川の泥", "g/m³", 2.0, 0.1, 5000.0),
            input("muddy_speed", "濁った川の速さ", "m/s", 1.7, 0.3, 4.0),
            input("clear_speed", "澄んだ川の速さ", "m/s", 0.7, 0.3, 4.0),
            input("deep", "川の深さ", "m", 3.0, 0.3, 20.0),
            input("seed", "並び", "1", 1.0, 0.0, 99.0),
        ],
        duration: Some(20.0),
        view: View::new(
            [22.0, 66.0, 66.0],
            [-1.0, 0.0, -56.0],
            38.0,
            Light::Bare(48.0, 205.0),
        ),
        build: rivers::muddy_plume,
    },
    lab::VANES,
    lab::PLATE,
    lab::PIPE_FLOW,
    lab::UNMIXING,
    lab::FAN,
    jets::ENTRAINED,
    jets::BURST,
    jets::TWO_PHASE,
    jets::DIE,
    pastes::KETCHUP,
    pastes::TOOTHPASTE,
    pastes::THINNING,
    pastes::MUD,
    rain::DROPS,
    rain::PAINT,
    rain::STONE,
    rain::SOAK,
    winds::BREEZE_FRONT,
    winds::RIDGE_CLOUDS,
    winds::FOEHN,
    winds::GRASS,
    winds::WARM_RAIN,
    waters::SURGE,
    waters::EGG,
    waters::BRINICLE,
    waters::JAM,
    waters::THAW,
    waters::SOUR,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    // The plain beyond the mountains.
    ("misty_ranges", Setting::Ground("turf")),
    ("ketchup", Setting::Place("room")),
    ("tea_leaves", Setting::Place("room")),
    ("vorticity_vanes", Setting::Place("room")),
    ("pipe_front", Setting::Place("room")),
    ("unmixing_dye", Setting::Place("room")),
    ("fan_ribbons", Setting::Place("room")),
    ("vortex_breakdown", Setting::Place("room")),
    ("two_phase_pipes", Setting::Place("room")),
    ("die_swell", Setting::Place("room")),
    ("raindrop_shapes", Setting::Place("meadow")),
    ("running_paint", Setting::Place("room")),
    ("acid_rain_stone", Setting::Place("gravel")),
    ("rain_on_soils", Setting::Place("room")),
    ("egg_between_waters", Setting::Place("room")),
    ("sour_sea_water", Setting::Place("room")),
    ("ketchup_heaps", Setting::Place("room")),
    ("toothpaste", Setting::Place("room")),
    ("shear_thinning_front", Setting::Place("room")),
    ("settling_jars", Setting::Place("room")),
];

#[cfg(test)]
mod tests;
