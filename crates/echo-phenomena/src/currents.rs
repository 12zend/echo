//! Sparks, induction, electrolysis, batteries and light from solids.
//!
//! Terms: PH-07-001, PH-07-004, PH-07-005, PH-07-015, PH-07-016, PH-07-020, PH-07-021, PH-07-036,
//! PH-07-038, PH-07-047, PH-07-049, PH-07-051

mod charge;
mod coils;
mod magnets;
mod sparks;

use crate::gallery::{Light, Setting, View};
use crate::{Group, Phenomenon, input};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "static_hair",
        label: "静電気で逆立つ髪",
        group: Group::Electric,
        terms: &["PH-07-001", "PH-07-002", "PH-07-047"],
        about: "毛糸の帽子を脱いで同じ種類の電気を帯びた髪が、互いに押し合って広がる。髪の一本ずつを、曲げの硬さ、重さ、ほかの髪の電気の力が釣り合う形にする。電気は髪に均等に分けて置き（一本ごとの差は乱数）、時間とともに空気へ逃げて髪が下りる。動く髪は、計算では太さ 0.075 mm、絵では数本が寄った細い束として太く描く。頭に沿って寝たままの大多数の髪は一枚の面で代える。頭は発泡材のかつら台で、決まった形",
        inputs: &[
            input("charge", "髪にたまった電気", "nC", 900.0, 0.0, 4000.0),
            input("length", "髪の長さ", "cm", 17.0, 2.0, 40.0),
            input(
                "count",
                "電気を帯びて動く髪の数",
                "本",
                4500.0,
                100.0,
                12000.0,
            ),
            input("drawn", "描く太さ", "mm", 0.32, 0.05, 2.0),
            input("leak", "電気が 1/e に減る時間", "s", 60.0, 1.0, 10000.0),
            SEED,
        ],
        duration: Some(60.0),
        view: View::new([0.40, 0.36, 0.62], [0.0, 0.265, 0.0], 32.0, Light::Studio),
        build: charge::static_hair,
    },
    Phenomenon {
        id: "charged_balloon",
        label: "押し合う風船と吸いつく紙くず",
        group: Group::Electric,
        terms: &["PH-07-001", "PH-07-047", "PH-07-004"],
        about: "同じ布でこすった二つの風船が押し合って離れ、机の紙くずを引き上げる。開く角度はクーロンの力と重さの釣り合い、紙が飛ぶ場所は机に呼び出された電気（鏡像法）で決まる。風船の電気は中心の点に置き換える。紙の場所と飛び出す時刻は乱数",
        inputs: &[
            input("charge", "風船ひとつの電気", "nC", 400.0, 0.0, 3500.0),
            input("weight", "風船の重さ", "g", 4.0, 0.5, 30.0),
            input("height", "机からの高さ", "cm", 2.2, 0.5, 60.0),
            input("paper", "紙くずの数", "枚", 700.0, 0.0, 3000.0),
            SEED,
        ],
        duration: Some(0.8),
        view: View::new([0.10, 0.25, 0.86], [0.0, 0.135, 0.0], 34.0, Light::Studio),
        build: charge::charged_balloon,
    },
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
    Phenomenon {
        id: "tesla_coil",
        label: "テスラコイル",
        group: Group::Electric,
        terms: &["PH-07-049", "PH-07-051", "PH-07-015"],
        about: "下の渦巻きのコイルに放電した電気が上のコイルを揺さぶり、頂の輪の電圧が上がって空気へ放電が伸びる。電圧は二つの回路の計算、届く長さは 5 kV/cm で割った値、枝は電位の高い所ほど伸びやすい規則と乱数で決める。写真 1 枚に数回分の放電が写る",
        inputs: &[
            input("voltage", "はじめのコンデンサの電圧", "kV", 9.0, 2.0, 25.0),
            input("rate", "放電の回数", "回/s", 100.0, 1.0, 400.0),
            input("shots", "写真に写る回数", "回", 9.0, 1.0, 40.0),
            input(
                "glow",
                "描く太さ（明るさの合計は変えない）",
                "mm",
                2.2,
                0.1,
                10.0,
            ),
            SEED,
        ],
        duration: Some(1.0),
        view: View::new([0.30, 0.60, 1.45], [0.0, 0.45, 0.0], 38.0, Light::Dark),
        build: sparks::tesla_coil,
    },
    Phenomenon {
        id: "spark_gap",
        label: "金属の球の間の火花",
        group: Group::Electric,
        terms: &["PH-07-051", "PH-07-005"],
        about: "二つのライデン瓶にたまった電気が、空気の絶縁が破れる電圧で一気に流れる。破れる電圧は球の間隔から求め（パッシェンの法則）、与えた電圧が足りなければ火花は飛ばない。道の折れ方は乱数、光になる割合は 2 % とする。真ちゅうの色は金で代える",
        inputs: &[
            input("gap", "球の間隔", "mm", 30.0, 1.0, 60.0),
            input("voltage", "起電機の出せる電圧", "kV", 110.0, 1.0, 200.0),
            input("capacitance", "瓶の電気容量", "pF", 200.0, 10.0, 2000.0),
            input("shots", "写真に写る回数", "回", 4.0, 1.0, 20.0),
            SEED,
        ],
        duration: None,
        view: View::new([0.05, 0.205, 0.31], [0.0, 0.140, 0.0], 28.0, Light::Dark),
        build: sparks::spark_gap,
    },
    Phenomenon {
        id: "st_elmo",
        label: "セントエルモの火",
        group: Group::Electric,
        terms: &["PH-07-049"],
        about: "雷雲の下で帆船のマストの先に電場が集まり、空気が青紫に光る。先の電場は細長い回転楕円体の解、光り始める電場はピークの式、光る長さは電場が 5 kV/cm に下がる所まで。線の散り方と雲の模様は乱数、光になる割合は 0.3 % とする。雲は決まった明るさで光る遠い層で代える",
        inputs: &[
            input("field", "雷雲の下の電場", "kV/m", 20.0, 0.5, 40.0),
            input("dusk", "空の明るさ", "cd/m²", 0.12, 0.0, 10.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [2.15, 16.25, 0.75],
            [1.13, 16.63, -0.135],
            42.0,
            Light::Void,
        ),
        build: sparks::st_elmo,
    },
];

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("static_hair", Setting::Place("room")),
    ("charged_balloon", Setting::Place("room")),
    ("induction_heating", Setting::Place("room")),
    ("eddy_brake", Setting::Place("room")),
    ("paramagnetic_oxygen", Setting::Place("room")),
    ("floating_graphite", Setting::Place("room")),
    ("tesla_coil", Setting::Place("room")),
    ("spark_gap", Setting::Place("room")),
];
