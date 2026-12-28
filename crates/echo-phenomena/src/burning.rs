//! Ignition, spreading fire, blast waves, char and extinction.
//!
//! The entries are built in the modules below; this file holds their table and their surroundings.

use crate::gallery::{Light, Setting, View};
use crate::{Group, Phenomenon, input};

mod ball;
mod blast;
mod candle;
mod churn;
mod field;
mod flame;
mod flames;
mod flicker;
mod glow;
mod log;
mod paper;
mod rooms;
mod round;
mod small;
mod stove;
mod strike;
mod tubes;
mod whirl;
mod wool;

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "flicker",
        label: "小皿の燃料でちらつく炎",
        group: Group::Fire,
        terms: &["PH-12-004", "PH-12-008", "PH-12-010"],
        about: "小さな鋼の皿で燃えるヘプタン。軽い熱い気体が上がり、冷たい空気との境が渦の輪に巻いて炎を締めつけ、上の部分がちぎれて消える。これが 1 秒に 12 回ほどくり返す（同じ大きさの皿の測定の式では 9〜10 回）。気体のふくらみ、浮力、混ざり方を軸のまわりに丸い流れとして解き、リズムは計算から出る。燃料の減る速さとすすのでき方は与えた値、わずかな傾きは乱数、部屋の明かりは決まった形",
        inputs: &[
            input("diameter", "皿の直径", "mm", 25.0, 18.0, 40.0),
            input("rate", "燃料の減る速さ", "g/(m² s)", 14.0, 8.0, 22.0),
            input("soot", "すすの量", "ppm", 0.4, 0.0, 5.0),
            input("seed", "傾きの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(0.19),
        view: View::new([0.03, 0.13, 0.60], [0.0, 0.096, 0.0], 21.0, Light::Dark),
        build: flicker::build,
    },
    Phenomenon {
        id: "gas_stove_yellow",
        label: "空気の足りないガスこんろ",
        group: Group::Fire,
        terms: &["PH-12-028", "PH-12-008"],
        about: "ガスに先に混ざる空気が少ないと、炎が長く黄色くなり、一酸化炭素が残る。空気の割合から炎の長さとすすの量を求める。黄色はすすの光で、一酸化炭素は見えない（その分の熱だけ減らす）。先の揺れと穴ごとの差は乱数。台所の明かりと鍋は決まった形",
        inputs: &[
            input(
                "air",
                "先に混ざる空気（必要な量に対して）",
                "%",
                15.0,
                8.0,
                65.0,
            ),
            input("power", "火力", "kW", 4.2, 2.4, 6.0),
            input("soot", "すすの量", "ppm", 0.8, 0.0, 10.0),
            input("seed", "揺れの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(2.0),
        view: View::new(
            [-0.09, 0.27, 0.34],
            [0.022, 0.036, -0.022],
            31.0,
            Light::Dark,
        ),
        build: stove::build,
    },
    Phenomenon {
        id: "smoulder",
        label: "くすぶって燃え広がる紙",
        group: Group::Fire,
        terms: &["PH-12-012", "PH-12-024", "PH-12-025"],
        about: "炎を出さずに進む赤い縁。縁の前の温度から紙が茶色く焦げて炭になる進み方を反応速度で求め、縁の後ろで炭が燃えて灰が残る。紙は罫線のある便せん。縁の進む速さは与えた値で、そのむら、灰の反りと割れ方は乱数。煙は空気の流れの計算",
        inputs: &[
            input("speed", "縁の進む速さ", "mm/s", 0.3, 0.1, 1.0),
            input("temperature", "縁の温度", "°C", 800.0, 500.0, 950.0),
            input("ash", "紙に含まれる鉱物（灰）", "%", 15.0, 0.0, 30.0),
            input("seed", "むらの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(180.0),
        view: View::new(
            [-0.015, 0.075, 0.105],
            [-0.038, 0.002, 0.006],
            27.0,
            Light::Dark,
        ),
        build: paper::build,
    },
    Phenomenon {
        id: "log_char",
        label: "炭になってひび割れた薪",
        group: Group::Fire,
        terms: &["PH-12-024"],
        about: "火に当たった側から決まった速さで炭になり、縮んで四角いひびが入った薪。ひびの間隔は炭の深さに合わせる。表面の温度は炭の燃える熱と外へ逃げる熱のつり合いで、深いひびほど熱が逃げず明るく光る。ひびの並び、空気の当たり方、灰の付き方、樹皮の溝、灰の床・炭のかけら・石の並びは乱数で、奥の二本は手前の薪の写し",
        inputs: &[
            input("minutes", "火に当たった時間", "分", 20.0, 3.0, 60.0),
            input("rate", "炭になる速さ", "mm/分", 0.65, 0.3, 1.5),
            input("burning", "炭の燃える熱", "kW/m²", 28.0, 0.0, 80.0),
            input("seed", "形の種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(300.0),
        view: View::new(
            [0.12, 0.24, 0.42],
            [0.03, 0.06, 0.0],
            33.0,
            Light::Bare(24.0, 140.0),
        ),
        build: log::build,
    },
    Phenomenon {
        id: "steel_wool",
        label: "燃えるスチールウール",
        group: Group::Fire,
        terms: &["PH-11-012", "PH-11-023"],
        about: "細い鉄の繊維が空気の酸素と結びついて赤く光り、黒い酸化鉄になる。繊維の温度は、酸化の熱と放射・空気への熱のつり合いを時間で解き、溶けた酸化鉄は小さな玉になる。火の進む速さは与えた値、繊維の形と飛ぶ火花の数・向きは乱数",
        inputs: &[
            input("fibre", "繊維の太さ", "µm", 60.0, 20.0, 120.0),
            input("speed", "火の進む速さ", "mm/s", 4.0, 1.0, 40.0),
            input("fibres", "繊維の数", "1", 4400.0, 100.0, 9000.0),
            input("seed", "形の種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(12.0),
        view: View::new(
            [0.050, 0.105, 0.150],
            [0.012, 0.022, 0.002],
            28.0,
            Light::Dark,
        ),
        build: wool::build,
    },
    Phenomenon {
        id: "microgravity_flame",
        label: "無重力で燃える燃料の滴",
        group: Group::Fire,
        terms: &["PH-12-019"],
        about: "細い糸に付けたヘプタンの滴。浮力が無いので蒸気は拡散だけで広がり、空気と出合う所に丸い青い炎ができる。滴の直径の 2 乗は決まった速さで減り、炎の大きさは蒸気の広がりの計算から決まる。縮む速さと、滴のまわりで光るすすの殻の量と位置は与えた値",
        inputs: &[
            input("diameter", "はじめの滴の直径", "mm", 3.0, 1.0, 6.0),
            input("rate", "直径の 2 乗が減る速さ", "mm²/s", 0.75, 0.3, 1.2),
            input("temperature", "炎の温度", "K", 1700.0, 1200.0, 2300.0),
            input("soot", "すすの量", "ppm", 0.004, 0.0, 1.0),
        ],
        duration: Some(10.0),
        view: View::new([0.03, 0.065, 0.22], [0.0, 0.05, 0.0], 24.0, Light::Void),
        build: ball::build,
    },
    Phenomenon {
        id: "candle_out",
        label: "吹き消したばかりのろうそく",
        group: Group::Fire,
        terms: &["PH-12-015", "PH-12-033"],
        about: "炎が吹き消され、芯の先だけが赤く残ったろうそく。まだ熱い芯から出るろうの蒸気が冷えて細かい滴になり、白い煙の帯になる。芯の熱が起こす上昇気流は層流の解、煙の濃さはろうの量と滴の大きさから求め、煙の薄い膜を流れに乗せて運ぶ。部屋の空気のゆっくりした渦は乱数。火の消えたあとの蒸気の減り方は与えた値、ろうのたれと窓の光は決まった形",
        inputs: &[
            input("ember", "芯の先の温度", "°C", 900.0, 550.0, 1000.0),
            input("stir", "部屋の空気の動き", "cm/s", 3.5, 0.0, 20.0),
            input("seed", "渦の種", "1", 5.0, 0.0, 999.0),
        ],
        duration: Some(8.0),
        view: View::new([0.04, 0.25, 1.06], [-0.018, 0.208, 0.0], 9.4, Light::Void),
        build: candle::build,
    },
    Phenomenon {
        id: "wildfire",
        label: "枯れ草を燃え進む火の線",
        group: Group::Fire,
        terms: &["PH-12-023"],
        about: "林のふちの枯れ草を、火の線が林へ向かって燃え進む。火の線の強さから炎の長さ（バイラムの式）と進む速さが決まり、線の後ろには黒い灰と、時間とともに冷えていく赤い燃え残りが続く。炎の光はすすの熱放射、気体の上がる速さは測定の式。炎と煙の細かい形は、大きさごとの強さだけを乱流に合わせた乱数で、流れの計算ではない。火の線の曲がり、草の生え方も乱数",
        inputs: &[
            input("intensity", "火の線の強さ", "kW/m", 900.0, 100.0, 4000.0),
            input("wind", "風", "m/s", 1.5, 0.0, 6.0),
            input("temperature", "炎の温度", "K", 1600.0, 1100.0, 1800.0),
            input("soot", "すすの量", "ppm", 0.5, 0.0, 3.0),
            input("seed", "形の種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(3.0),
        view: View::new(
            [1.0, 1.55, 12.5],
            [0.0, 1.75, 0.0],
            32.0,
            Light::Bare(4.0, 250.0),
        ),
        build: field::build,
    },
    Phenomenon {
        id: "fire_whirl",
        label: "畑の火に立つ火災旋風",
        group: Group::Fire,
        terms: &["PH-12-020"],
        about: "刈り株の燃える畑に立つ、数メートルの炎の渦。まわりは自由渦、中心は一つに回る渦（バーガース渦）で、気体は回りながら上がるため、燃える筋がらせんに巻かれる。炎の高さは火の強さからヘスケスタッドの式で求め、渦で伸びる倍率は与えた値。炎と煙の細かい形は、大きさごとの強さを乱流に合わせた乱数で、流れの計算ではない。渦の軸の曲がりと飛ぶ火の粉も乱数",
        inputs: &[
            input("power", "火の強さ", "kW", 1500.0, 500.0, 4000.0),
            input("circulation", "渦の強さ（循環）", "m²/s", 13.0, 2.0, 40.0),
            input("temperature", "炎の温度", "K", 1650.0, 1100.0, 1800.0),
            input("soot", "すすの量", "ppm", 0.32, 0.0, 3.0),
            input("seed", "形の種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(3.0),
        view: View::new(
            [2.0, 1.6, 15.0],
            [0.0, 3.4, 0.0],
            33.0,
            Light::Bare(4.0, 250.0),
        ),
        build: whirl::build,
    },
    Phenomenon {
        id: "match_strike",
        label: "擦った瞬間のマッチ",
        group: Group::Fire,
        terms: &["PH-12-001"],
        about: "箱で擦られて火がついた直後のマッチ。頭の薬が自分の酸素で一気に燃え、熱いガスが割れ目から四方へ噴き出して炎になり、白い煙が巻く。削れた粒は光りながら飛び、空気の抵抗と重力で曲がる（計算）。炎の大きさ、温度、すす、煙になる割合は与えた値、噴き出す向きと煙の巻き方は乱数。軸を持つ手は写っていない",
        inputs: &[
            input("size", "炎の大きさ（半径）", "mm", 8.5, 5.0, 25.0),
            input("temperature", "炎の温度", "K", 2100.0, 1600.0, 2500.0),
            input("soot", "すすの量", "ppm", 3.0, 0.0, 5.0),
            input("sparks", "火花の数", "1", 80.0, 0.0, 300.0),
            input("seed", "形の種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(0.3),
        view: View::new([0.10, 0.20, 1.05], [0.002, 0.030, 0.0], 3.7, Light::Dark),
        build: strike::build,
    },
    small::MATCH_COIL,
    small::CANDLE_RELIT,
    small::BURNING_DRIP,
    small::SINGING_FLAME,
    tubes::FLAME_FRONT,
    glow::SOOT_FOIL,
    rooms::ROOM_FIRE,
    rooms::BACKDRAFT,
    blast::BLAST_WAVE,
    blast::DUST_EXPLOSION,
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("flicker", Setting::Place("room")),
    ("smoulder", Setting::Place("room")),
    ("steel_wool", Setting::Place("room")),
    ("match_strike", Setting::Place("room")),
    ("gas_stove_yellow", Setting::Place("room")),
];

#[cfg(test)]
mod tests {
    use super::{blast, flames, rooms, small, tubes};

    fn near(a: f64, b: f64, share: f64) {
        assert!((a - b).abs() <= share * b.abs(), "{a} is not {b}");
    }

    /// Terms: PH-12-006, PH-12-023
    #[test]
    fn heights_and_rhythm_of_flames() {
        // Heskestad by hand: 1 MW on 1 m. 1000^0.4 = 15.849.
        near(flames::flame_height(1.0e6, 1.0), 2.704, 1e-3);
        near(flames::puffing(4.0), 0.75, 1e-9);
        // The age is the integral of dy/u.
        let n = 200_000;
        let sum: f64 = (0..n)
            .map(|i| {
                2.0 / f64::from(n) / (6.8 * ((f64::from(i) + 0.5) * 2.0 / f64::from(n)).sqrt())
            })
            .sum();
        near(flames::age(2.0), sum, 2e-3);
    }

    /// Terms: PH-12-001
    #[test]
    fn a_hotter_coil_lights_the_match_sooner() {
        let slow = small::delay(5.670_374e-8, 1100.0).expect("delay");
        let fast = small::delay(5.670_374e-8, 1300.0).expect("delay");
        assert!(fast < slow && fast > 0.0);
        // The delay goes as the flux to the power −2, and the flux as T⁴ nearly.
        near(slow / fast, (1300.0f64 / 1100.0).powi(8), 0.05);
    }

    /// Terms: PH-12-027
    #[test]
    fn an_open_tube_sings_with_the_flame_low() {
        let at = |x: f64| small::swell(0.6, 343.0, x * 0.6, 1.0e-3, 0.02).expect("rate");
        // Rayleigh: a Rijke tube sounds with the heat in the lower half and is damped by it in the upper.
        assert!(at(0.25) > 0.0);
        near(at(0.75), -at(0.25), 1e-6);
        assert!(at(0.5).abs() < 1e-6 * at(0.25));
    }

    /// Terms: PH-12-002
    #[test]
    fn bowls_and_balls_of_flame() {
        near(tubes::stretch(0.02, 0.0), 1.0, 1e-4);
        // Half a sphere has twice the area of its circle.
        near(tubes::stretch(0.02, 0.02), 2.0, 0.05);
        assert!(tubes::burning_speed(1.05) > tubes::burning_speed(0.7));
    }

    /// Terms: PH-12-021, PH-12-034
    #[test]
    fn smoke_fills_a_room_until_it_flashes_over() {
        // Zukoski by hand: 0.21 (ρ² g / (cp T))^(1/3) Q^(1/3) z^(5/3).
        let k: f64 = 0.21 * (1.204f64.powi(2) * 9.806_65 / (1005.0 * 293.15)).cbrt();
        near(
            rooms::drawn(5.0e5, 1.7),
            k * 5.0e5f64.cbrt() * 1.7f64.powf(5.0 / 3.0),
            1e-9,
        );
        let room = rooms::Box4 {
            room: [3.8, 3.0, 2.4],
            open: [2.7, 2.02],
        };
        let at = |t| rooms::zones(room, 190.0, 0.012, t);
        let list: Vec<_> = [15.0, 40.0, 80.0].map(at).into();
        assert!(list.windows(2).all(|w| w[1].kelvin > w[0].kelvin));
        assert!(list[1].edge < list[0].edge && list[2].edge > 0.4);
        // Flashover power of Thomas (1981) in kW: 7.8 A_walls + 378 A √H; the model must be near it.
        let flash = at(300.0).flash.expect("flashover");
        let (area, open) = (
            2.0 * (3.8 * 3.0 + 6.8 * 2.4) - 2.7 * 2.02,
            2.7 * 2.02f64.powf(1.5),
        );
        let thomas = 7.8 * area + 378.0 * open;
        let model = 190.0 * flash * flash * 1e-3;
        assert!(
            model > 0.5 * thomas && model < 2.0 * thomas,
            "{model} {thomas}"
        );
        // A small fire never gets there.
        assert!(rooms::zones(room, 3.0, 0.012, 150.0).flash.is_none());
    }

    /// Terms: PH-12-022
    #[test]
    fn cool_air_runs_into_a_hot_room() {
        assert!(rooms::inflow(293.15, 2.0).abs() < 1e-9);
        near(rooms::inflow(586.3, 2.0), 0.44 * 9.806_65f64.sqrt(), 1e-9);
    }

    /// Terms: PH-12-032
    #[test]
    fn shocks_slow_down_to_sound() {
        near(blast::squeeze(1.0), 1.0, 1e-12);
        // Rankine–Hugoniot table for γ = 1.4: M = 2 gives 2.667; the limit is 6.
        near(blast::squeeze(2.0), 8.0 / 3.0, 1e-9);
        near(blast::squeeze(1e4), 6.0, 1e-4);
        let r = |t| blast::radius(t, 30.0, 343.0);
        // Early: r ∝ t^(2/5).
        near((r(4e-5) / r(2e-5)).log2(), 0.4, 0.01);
        // Late: the speed of sound.
        near((r(2.01) - r(2.0)) / 0.01, 343.0, 0.01);
    }
}
