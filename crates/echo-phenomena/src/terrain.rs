//! Eruptions, slides, glaciers and the shaping of land and coast.

pub(crate) mod coast;
mod common;
pub(crate) mod ice;
mod rocks;
pub(crate) mod slopes;
pub(crate) mod volcano;

use crate::gallery::{Light, Setting, View};
use crate::{Group, Phenomenon, input};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

const fn seen(from: ([f64; 3], [f64; 3]), fov: f64, sun: (f64, f64)) -> View {
    View::new(from.0, from.1, fov, Light::Bare(sun.0, sun.1))
}

/// Entries of the catalogue.
pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "eruption",
        label: "噴火と噴煙",
        group: Group::Earth,
        terms: &["PH-13-009", "PH-13-008", "PH-13-007"],
        about: "昇るマグマは圧力が下がって泡立ち、砕けて噴き出す。灰の熱で空気が温まり、噴煙は周りの空気と釣り合う高さまで昇って横に広がる。柱の太さ・高さ・広がりは計算、もくもくした形は乱数、山の形は決まった式",
        inputs: &[
            input("rate", "噴き出す量", "10⁶ kg/s", 1.0, 0.05, 300.0),
            input("water", "マグマの水", "%", 4.0, 0.5, 7.0),
            input("wind", "風", "m/s", 9.0, 0.0, 40.0),
            SEED,
        ],
        duration: Some(1200.0),
        view: seen(volcano::ERUPTION, 42.0, (32.0, 35.0)),
        build: volcano::eruption,
    },
    Phenomenon {
        id: "pyroclastic_flow",
        label: "火砕流",
        group: Group::Earth,
        terms: &["PH-13-010"],
        about: "重い灰と熱いガスの混ざりが谷を駆け下りる。先端の速さは灰の重さと沈む速さから計算し、上の灰かぐらは通り過ぎた後に昇る。雲の凹凸は乱数。災害の予測には使えない",
        inputs: &[
            input("volume", "幅 1 m あたりの体積", "10⁵ m²", 1.0, 0.1, 10.0),
            input("climb", "灰の雲が昇る速さ", "m/s", 13.0, 2.0, 40.0),
            SEED,
        ],
        duration: Some(70.0),
        view: seen(volcano::FLOW, 36.0, (38.0, 80.0)),
        build: volcano::pyroclastic_flow,
    },
    Phenomenon {
        id: "geyser",
        label: "間欠泉",
        group: Group::Earth,
        terms: &["PH-13-026", "PH-13-027"],
        about: "深い管の底の水は重みで 100 ℃ を超えても沸かない。あふれて軽くなると一気に沸き、蒸気が残りの水を噴き上げる。高さは管の深さと口の太さから計算する。周りの地面と水しぶきの形は乱数",
        inputs: &[
            input("depth", "管の深さ", "m", 20.0, 5.0, 60.0),
            input("mouth", "口の直径", "m", 1.2, 0.2, 4.0),
            input("store", "噴き出す熱水", "t", 40.0, 1.0, 300.0),
            input("wind", "風", "m/s", 2.5, 0.0, 12.0),
            SEED,
        ],
        duration: Some(36.0),
        view: seen(volcano::GEYSER, 36.0, (34.0, 60.0)),
        build: volcano::geyser,
    },
    Phenomenon {
        id: "landslide",
        label: "地すべり",
        group: Group::Earth,
        terms: &["PH-13-016"],
        about: "雨で土の中の水圧が上がると、丸いすべり面での支える力が重みに負けて斜面が動き出す。支える力の比と動く距離は計算、崩れた土の凹凸と木は乱数。実際の斜面の安全の判断には使えない",
        inputs: &[
            input(
                "water",
                "土の中の水圧（重みに対する割合）",
                "%",
                40.0,
                0.0,
                70.0,
            ),
            input("cohesion", "土の粘り", "kPa", 18.0, 0.0, 200.0),
            input("friction", "土の摩擦角", "°", 28.0, 5.0, 45.0),
            input("deep", "すべり面の深さ", "m", 21.0, 6.0, 45.0),
            input("wide", "幅", "m", 84.0, 20.0, 200.0),
            SEED,
        ],
        duration: Some(24.0),
        view: seen(slopes::SLIDE, 36.0, (42.0, 40.0)),
        build: slopes::landslide,
    },
    Phenomenon {
        id: "debris_flow",
        label: "土石流",
        group: Group::Earth,
        terms: &["PH-13-017"],
        about: "水と土と岩の混ざりが谷を下る。ある強さまでは流れない泥（ビンガム流体）として、速さと切り立った先頭の形を計算する。大きな岩は先頭に集まる（置き方は乱数）。災害の予測には使えない",
        inputs: &[
            input("slope", "谷の傾き", "°", 11.0, 3.0, 30.0),
            input("depth", "深さ", "m", 1.6, 0.3, 5.0),
            input("density", "密度", "kg/m³", 2000.0, 1300.0, 2300.0),
            input("strength", "流れ出す強さ", "Pa", 2500.0, 50.0, 10000.0),
            input("viscosity", "粘り", "Pa·s", 420.0, 20.0, 5000.0),
            input("wide", "谷底の幅", "m", 6.0, 2.0, 20.0),
            SEED,
        ],
        duration: Some(12.0),
        view: seen(slopes::DEBRIS, 48.0, (48.0, 60.0)),
        build: slopes::debris_flow,
    },
    Phenomenon {
        id: "rockfall",
        label: "落石",
        group: Group::Earth,
        terms: &["PH-13-029"],
        about: "崖から外れた岩が斜面で跳ね、回りながら落ちる。跳ね返りと回転は計算、当たる面の向きのばらつきと土ぼこりの形は乱数",
        inputs: &[
            input("slope", "斜面の傾き", "°", 37.0, 20.0, 60.0),
            input("size", "一番大きい岩の直径", "m", 3.2, 0.2, 8.0),
            input("count", "岩の数", "1", 9.0, 1.0, 40.0),
            input("bounce", "跳ね返り", "1", 0.36, 0.0, 0.9),
            input("grip", "摩擦", "1", 0.55, 0.0, 1.5),
            SEED,
        ],
        duration: Some(7.0),
        view: seen(slopes::FALL, 44.0, (46.0, 35.0)),
        build: slopes::rockfall,
    },
    Phenomenon {
        id: "liquefaction",
        label: "液状化した街",
        group: Group::Earth,
        terms: &["PH-13-018"],
        about: "地震で揺すられた緩い砂が水の中でばらばらになり、液体のように振る舞う。軽いマンホールは浮き、家は傾き、砂と水が噴き出す。液状化する深さと浮く高さは計算、噴き出す場所と傾きの向きは決めたもの。実際の土地の判断には使えない",
        inputs: &[
            input(
                "shaking",
                "揺れの強さ（重力に対する割合）",
                "1",
                0.25,
                0.0,
                0.8,
            ),
            input("table", "地下水までの深さ", "m", 1.0, 0.2, 10.0),
            input("uneven", "家の重さの偏りによる傾き", "%/m", 0.9, 0.0, 5.0),
            SEED,
        ],
        duration: Some(60.0),
        view: seen(slopes::QUAKE, 44.0, (40.0, 60.0)),
        build: slopes::liquefaction,
    },
    Phenomenon {
        id: "folded_strata",
        label: "褶曲した地層",
        group: Group::Earth,
        terms: &["PH-13-015", "PH-13-036", "PH-13-003"],
        about: "海の底に積もった砂と泥の層が、埋もれて押し固まり、大陸どうしがぶつかる力で縮んで波打つ。層の縮み・波の長さ・高さは計算、層の厚さの並びと崖の凹凸は乱数",
        inputs: &[
            input("short", "土地が縮んだ割合", "%", 24.0, 0.0, 60.0),
            input("bed", "硬い層の厚さ", "m", 1.1, 0.2, 5.0),
            input(
                "ratio",
                "硬い層と軟らかい層の粘りの比",
                "1",
                60.0,
                7.0,
                1000.0,
            ),
            input("buried", "埋もれた深さ", "km", 3.0, 0.0, 8.0),
            SEED,
        ],
        duration: None,
        view: seen(rocks::FOLDS, 40.0, (44.0, 55.0)),
        build: rocks::folded_strata,
    },
    Phenomenon {
        id: "fossil",
        label: "アンモナイトの化石",
        group: Group::Earth,
        terms: &["PH-13-038"],
        about: "埋もれた殻が、溶けてなくなる前に地下水の鉱物に置き換わると石になって残る。残る割合は二つの速さの競争で決まり、少ないとつぶれた跡だけになる。殻は対数らせん、石の割れ方は乱数",
        inputs: &[
            input("age", "埋もれてからの時間", "百万年", 180.0, 0.0, 400.0),
            input("loss", "殻が溶ける速さ", "10⁻⁴/年", 0.1, 0.0, 100.0),
            input("size", "殻の直径", "cm", 11.0, 1.0, 100.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.04, 0.32, 0.27],
            [0.0, 0.035, 0.0],
            40.0,
            Light::Bare(36.0, 200.0),
        ),
        build: rocks::fossil,
    },
    Phenomenon {
        id: "tafoni",
        label: "蜂の巣状に風化した岩",
        group: Group::Earth,
        terms: &["PH-13-012"],
        about: "海辺の砂岩に塩がしみ、乾くたびに粒を押し外す。くぼみは湿ったままなので先に深くなる。深さは年数で決まり、穴の並びは模様を作る一般の式（スウィフト・ホーエンバーグ）で、塩の動きは解かない",
        inputs: &[
            input("rate", "削れる速さ", "mm/年", 0.8, 0.0, 10.0),
            input("cell", "穴の間隔", "cm", 11.0, 4.0, 60.0),
            SEED,
        ],
        duration: Some(400.0 * common::YEAR),
        view: seen(rocks::TAFONI, 38.0, (48.0, 20.0)),
        build: rocks::tafoni,
    },
    Phenomenon {
        id: "limestone_cave",
        label: "鍾乳洞",
        group: Group::Earth,
        terms: &["PH-13-020", "PH-11-018", "PH-13-019"],
        about: "土の中の二酸化炭素を含む水が石灰岩を溶かし、洞の空気に触れてガスが抜けると石灰分が析出して、つららと筍が伸びる。伸びる速さと地下水の高さは計算。滴る場所と洞の形は乱数。明かりは観光用の電灯",
        inputs: &[
            input("soil", "土の中の二酸化炭素", "%", 2.0, 0.1, 10.0),
            input("cave", "洞の中の二酸化炭素", "%", 0.2, 0.04, 5.0),
            input("rain", "しみ込む雨", "mm/年", 300.0, 10.0, 3000.0),
            input("seep", "岩の水の通しやすさ", "10⁻⁴ m/s", 1.0, 0.1, 100.0),
            SEED,
        ],
        duration: Some(24_000.0 * common::YEAR),
        view: View::new(rocks::CAVE.0, rocks::CAVE.1, 56.0, Light::Void),
        build: rocks::limestone_cave,
    },
    Phenomenon {
        id: "alluvial_fan",
        label: "扇状地",
        group: Group::Earth,
        terms: &["PH-13-034", "PH-10-019"],
        about: "谷を出た洪水は勾配がゆるむと土砂を落とし、自分の道をふさいで向きを変える。それを何千回も重ねて扇の形ができる。洪水の道は勾配と乱数で選び、水の流れそのものは解かない。山の形は乱数",
        inputs: &[
            input("slope", "土砂を運べる勾配", "°", 4.5, 0.5, 15.0),
            input("floods", "洪水の回数", "1", 9000.0, 0.0, 30000.0),
            input("load", "一度に積もる厚さの合計", "m", 38.0, 0.5, 300.0),
            SEED,
        ],
        duration: None,
        view: seen(rocks::FAN, 46.0, (30.0, 10.0)),
        build: rocks::alluvial_fan,
    },
    Phenomenon {
        id: "delta",
        label: "三角州",
        group: Group::Earth,
        terms: &["PH-13-034", "PH-10-019"],
        about: "川が海に入ると流れが止まって土砂が沈み、陸が沖へ伸びる。道が長くなると別の向きへ切り替わり、枝分かれした岸ができる。洪水の道は勾配と乱数で選ぶ。濁りの広がりは決まった形",
        inputs: &[
            input("slope", "土砂を運べる勾配", "10⁻³", 0.8, 0.1, 10.0),
            input("floods", "洪水の回数", "1", 9000.0, 0.0, 30000.0),
            input("load", "一度に積もる厚さの合計", "m", 12.0, 0.5, 60.0),
            input("deep", "沖の深さ", "m", 14.0, 2.0, 100.0),
            SEED,
        ],
        duration: None,
        view: seen(rocks::DELTA, 46.0, (42.0, 60.0)),
        build: rocks::delta,
    },
    Phenomenon {
        id: "glacier",
        label: "氷河",
        group: Group::Water,
        terms: &["PH-10-015", "PH-10-016"],
        about: "高い所に積もった雪が氷になり、自分の重みでゆっくり流れ下って、低い所で融けて終わる。厚さと長さと速さは、氷の流れの式を千年分解いて決める。引き伸ばされる所に裂け目が開き、深さは引く力で決まる。裂け目の並びと山の形は乱数",
        inputs: &[
            input(
                "line",
                "雪が解け残る高さ（谷の底から）",
                "m",
                520.0,
                150.0,
                900.0,
            ),
            input(
                "melt",
                "高さ 1 km あたりの融け方の差",
                "m/年",
                7.0,
                1.0,
                15.0,
            ),
            SEED,
        ],
        duration: None,
        view: seen(ice::GLACIER, 46.0, (44.0, 62.0)),
        build: ice::glacier,
    },
    Phenomenon {
        id: "ice_calving",
        label: "氷河の崩落と氷山の転覆",
        group: Group::Water,
        terms: &["PH-10-037", "PH-10-038"],
        about: "海に浮いた氷の端が底まで割れて離れる。幅が高さより狭い塊は立っていられず、浮力で回って横倒しになる。回り方は浮力と水の抵抗から計算、波は水の速さから決めた形、崖の凹凸と砕けた氷は乱数",
        inputs: &[
            input("thick", "氷の厚さ", "m", 420.0, 60.0, 1000.0),
            input("ratio", "塊の幅（厚さに対する割合）", "1", 0.35, 0.1, 2.0),
            SEED,
        ],
        duration: Some(120.0),
        view: seen(ice::CALVING, 25.0, (32.0, 40.0)),
        build: ice::ice_calving,
    },
    Phenomenon {
        id: "sea_ice",
        label: "海氷",
        group: Group::Water,
        terms: &["PH-10-012", "PH-10-013", "PH-10-014"],
        about: "冷えた海の表面が凍り、寒さの続いた日数で厚くなる。風と海流で割れて動き、ぶつかった所は氷が積み重なって尾根になる。厚さ・浮く高さ・流れる速さ・尾根の高さは計算、割れ方は乱数",
        inputs: &[
            input("days", "凍り始めてからの日数", "日", 120.0, 1.0, 400.0),
            input("air", "気温", "°C", -25.0, -50.0, -2.5),
            input("snow", "雪の深さ", "cm", 15.0, 0.0, 60.0),
            input("wind", "風", "m/s", 9.0, 0.0, 30.0),
            input("floe", "氷盤の大きさ", "m", 62.0, 5.0, 1000.0),
            input("open", "開いた水面の割合", "%", 16.0, 0.0, 80.0),
            input("press", "押し合いの強さ", "1", 0.6, 0.0, 1.0),
            SEED,
        ],
        duration: Some(7200.0),
        view: seen(ice::PACK, 46.0, (20.0, -60.0)),
        build: ice::sea_ice,
    },
    Phenomenon {
        id: "permafrost_polygons",
        label: "凍土の多角形",
        group: Group::Earth,
        terms: &["PH-10-018", "PH-10-036"],
        about: "寒さで縮んだ凍土がひび割れ、割れ目に入った水が毎年凍って氷のくさびになる。土は押されて縁が盛り上がる。暖かくなると融ける深さが増し、くさびの上が沈んで溝に水がたまる。深さと高さは計算、割れ目の並びと草の色は乱数",
        inputs: &[
            input("size", "多角形の大きさ", "m", 17.0, 5.0, 60.0),
            input("warmer", "夏の気温の上がり方", "K", 1.0, 0.0, 8.0),
            input("years", "くさびが育った年数", "年", 600.0, 0.0, 5000.0),
            SEED,
        ],
        duration: None,
        view: seen(ice::TUNDRA, 46.0, (30.0, -50.0)),
        build: ice::permafrost_polygons,
    },
    Phenomenon {
        id: "tsunami",
        label: "岸に着く津波",
        group: Group::Water,
        terms: &["PH-05-039"],
        about: "深い海で低く長かった波が、浅くなるにつれて遅く高くなり、岸に乗り上げる。高さの増し方と、湾での水の動きは浅水波の式で解く。しぶきと泡の模様は乱数、建物は動かない。災害の予測には使えない",
        inputs: &[
            input("height", "沖での高さ", "m", 1.0, 0.0, 4.0),
            input("deep", "沖の深さ", "km", 4.0, 0.1, 8.0),
            SEED,
        ],
        duration: Some(90.0),
        view: seen(coast::WAVE, 34.0, (38.0, 80.0)),
        build: coast::tsunami,
    },
    Phenomenon {
        id: "whirlpool",
        label: "渦潮",
        group: Group::Water,
        terms: &["PH-10-024", "PH-10-007"],
        about: "狭い海峡の両側で潮の高さが違うと速い流れが走り、その縁が巻いて渦になる。流れの速さ、渦の回る速さ、くぼみの深さは計算。泡の筋は決まった渦巻きの形で、流れそのものは解かない",
        inputs: &[
            input("tide", "潮の高さの半分", "m", 0.75, 0.0, 6.0),
            input("depth", "海峡の外の深さ", "m", 40.0, 5.0, 200.0),
            input("narrow", "海峡で速くなる倍率", "倍", 9.0, 1.0, 20.0),
            input("wide", "渦に巻き込む縁の長さ", "m", 8.0, 1.0, 40.0),
            SEED,
        ],
        duration: Some(20.0),
        view: seen(coast::WHIRL, 46.0, (40.0, -60.0)),
        build: coast::whirlpool,
    },
    Phenomenon {
        id: "rogue_wave",
        label: "巨大波（フリーク波）",
        group: Group::Water,
        terms: &["PH-10-025", "PH-10-009"],
        about: "そろったうねりの中で、波どうしが力を集めて一つだけ三倍の高さになる。深い水の波の式（非線形シュレーディンガー方程式）の厳密な解を使う。風の波は統計から作り、崩れる泡は波の急さで決める。横の広がりは決まった形",
        inputs: &[
            input("swell", "周りのうねりの高さ", "m", 7.0, 0.5, 14.0),
            input("period", "うねりの周期", "秒", 12.0, 6.0, 20.0),
            input("wind", "風", "m/s", 15.0, 2.0, 30.0),
            SEED,
        ],
        duration: Some(24.0),
        view: seen(coast::FREAK, 27.0, (30.0, 60.0)),
        build: coast::rogue_wave,
    },
    Phenomenon {
        id: "rip_current",
        label: "離岸流",
        group: Group::Water,
        terms: &["PH-10-020", "PH-10-021"],
        about: "波は沖の浅瀬で砕けて岸へ水を運び、水は浅瀬の切れ目から沖へ戻る。切れ目は深いので波が砕けず、白い帯の中の暗い道に見える。波の向き、砕ける所、岸に沿う流れと沖への流れは式から計算。浅瀬の形と泡の模様は乱数",
        inputs: &[
            input("height", "波の高さ", "m", 1.1, 0.1, 4.0),
            input("period", "波の周期", "秒", 8.0, 3.0, 18.0),
            input("angle", "波の来る向き（沖で）", "°", 12.0, 0.0, 60.0),
            input("minutes", "流れ始めてからの時間", "分", 4.0, 0.0, 30.0),
            input("pull", "流れの強さ", "倍", 1.0, 0.0, 3.0),
            SEED,
        ],
        duration: Some(24.0),
        view: seen(coast::RIP, 48.0, (52.0, 60.0)),
        build: coast::rip_current,
    },
    Phenomenon {
        id: "tide_flat",
        label: "干潟",
        group: Group::Water,
        terms: &["PH-10-006"],
        about: "月の引力で海面が半日ごとに上下し、遠浅の岸が現れたり沈んだりする。海面の高さは一番大きい成分（12 時間 25 分）だけで計算。砂の波模様、水路、生き物の跡は乱数",
        inputs: &[
            input("range", "干満の差", "m", 3.0, 0.1, 14.0),
            input("slope", "岸の傾き（1 km で）", "m", 2.0, 0.2, 20.0),
            SEED,
        ],
        duration: Some(44_714.0),
        view: seen(coast::FLAT, 50.0, (24.0, -128.0)),
        build: coast::tide_flat,
    },
];

/// Surroundings of the entries in their sample pictures.
pub(crate) static SETTINGS: &[(&str, Setting)] = &[
    ("fossil", Setting::Place("gravel")),
    ("tafoni", Setting::Ground("sand")),
];

#[cfg(test)]
mod tests {
    use super::*;

    const G: f64 = 9.806_65;

    fn near(a: f64, b: f64, share: f64) {
        assert!((a / b - 1.0).abs() < share, "{a} against {b}");
    }

    /// Entry with inputs, for the quantities that are computed from them.
    fn cx(id: &str, given: &[(&str, f64)], time: f64) -> crate::Cx<'static> {
        let e = ENTRIES.iter().find(|e| e.id == id).unwrap();
        let given: Vec<(String, f64)> = given.iter().map(|g| (g.0.to_string(), g.1)).collect();
        crate::Cx::new(crate::library::params(), e.inputs, &given, time).unwrap()
    }

    #[test]
    fn plumes_reach_the_height_of_briggs() {
        // Δh = 5.0 F^(1/4) N^(−3/4), F over π (Briggs 1969), for a start without momentum of its own.
        let (f, n2): (f64, f64) = (2.0e6, 1.1e-4);
        let top = volcano::column(f, n2, 1.0, 1.0).last().unwrap().0;
        near(top, 5.0 * f.powf(0.25) * n2.powf(-0.375), 0.1);
    }

    #[test]
    fn magma_bursts_at_the_pressure_of_sparks() {
        // 10–20 MPa and some hundred m/s for 4 % of water (Sparks 1978, unverified); none without water.
        let (speed, pressure) = volcano::blast(0.04).unwrap();
        assert!((8e6..2.2e7).contains(&pressure), "{pressure}");
        assert!((250.0..700.0).contains(&speed), "{speed}");
        assert!(volcano::blast(1e-4).is_none());
    }

    #[test]
    fn ash_flows_run_as_far_as_the_box_model() {
        // (5 Fr √(g' c) V^1.5 / v)^(2/5), Dade & Huppert (1995).
        let v = 3.0e4;
        let end = volcano::run_out(v, G).last().unwrap().1;
        let far = 5.0 * 1.19 * (4000.0 * G * 0.005f64).sqrt() * v.powf(1.5) / 0.3;
        near(end, (far + 100.0f64.powf(2.5)).powf(0.4), 0.05);
    }

    #[test]
    fn deep_water_boils_hotter_and_jets_as_high_as_old_faithful() {
        // Steam tables: 120.2 °C at 2 bar, 179.9 °C at 10 bar.
        near(volcano::boil(2.0e5) - 273.15, 120.2, 0.005);
        near(volcano::boil(1.0e6) - 273.15, 179.9, 0.01);
        let (_, _, high) = volcano::spout(20.0, 0.6, G);
        assert!((15.0..56.0).contains(&high), "{high}");
    }

    #[test]
    fn wet_slopes_fail_and_dry_ones_hold() {
        let (dry, still) = slopes::slide(&cx("landslide", &[("water", 0.0)], 0.0), 12.0).unwrap();
        let (wet, way) = slopes::slide(&cx("landslide", &[], 0.0), 12.0).unwrap();
        assert!(dry > 1.0 && still == 0.0, "{dry} {still}");
        assert!(wet < 1.0 && (5.0..150.0).contains(&way), "{wet} {way}");
    }

    #[test]
    fn mud_at_rest_balances_its_strength() {
        // Slope of the surface from the balance of forces, against differences of the profile.
        let (plug, slope) = (0.7, 0.19f64);
        for s in [0.5, 2.0, 6.0] {
            let e = 1e-3;
            let h = slopes::snout(s, plug, slope, 1.0);
            let rise = (slopes::snout(s + e, plug, slope, 1.0)
                - slopes::snout(s - e, plug, slope, 1.0))
                / (2.0 * e);
            near(h * (slope.tan() + rise), plug * slope.tan(), 1e-3);
        }
        near(slopes::snout(1e3, plug, slope, 1.0), plug, 1e-6);
    }

    #[test]
    fn rocks_fall_freely_before_they_strike() {
        use echo_core::units::{Acceleration, Length};
        use echo_geo::slope::rockfall::Rockfall;
        let law = Rockfall::new(Acceleration::new(G), Length::new(0.5), 0.3, 0.5).unwrap();
        // On level ground the path is that of a ball that is let go: 5 m take √(2 h / g).
        let fall = (10.0 / G).sqrt();
        let p = slopes::tumble(&law, (0.0, 1e3), 5.0, 0.9 * fall, |_| 0.0).unwrap();
        near(p.at[1] - 0.5, 5.0 * (1.0 - 0.81), 1e-9);
        let p = slopes::tumble(&law, (0.0, 1e3), 5.0, 1.1 * fall, |_| 0.0).unwrap();
        assert_eq!(p.hits.len(), 1);
        near(p.hits[0].0, fall, 1e-9);
    }

    #[test]
    fn loose_sand_fails_only_when_shaken_hard() {
        assert!(slopes::liquid_layer(0.05, 1.0).is_none());
        let (top, foot) = slopes::liquid_layer(0.25, 1.0).unwrap();
        assert!(top < 2.0 && foot > 8.0, "{top} {foot}");
        // 3 m down with the water at 1 m: 0.65 a σ/σ' r_d = 0.25 at 0.25 g and σ/σ' = 57/37.4.
        near(
            slopes::shaken(3.0, 0.25, 1.0) * 0.11,
            0.65 * 0.25 * 57.0 / 37.38 * 0.977,
            1e-3,
        );
    }

    #[test]
    fn folds_keep_the_length_of_the_beds() {
        // For low folds the length grows by (π A/λ)²: 1/(1 − e) = 1 + π² a².
        let e = 1e-3;
        near(rocks::fold_height(e), e.sqrt() / std::f64::consts::PI, 0.01);
        // Biot (1961): 2π h (R/6)^(1/3).
        near(
            rocks::fold_length(1.0, 48.0),
            4.0 * std::f64::consts::PI,
            1e-12,
        );
        // Grains are kept: 40 % of a bed of mud at the top, 1 − 0.6/e at 2 km.
        near(
            rocks::pressed(1.0, 2000.0),
            0.4 / (1.0 - 0.6 / std::f64::consts::E),
            1e-12,
        );
    }

    #[test]
    fn shells_are_replaced_or_lost() {
        let (stone, lost) = rocks::replaced(1e8, 3e-4);
        near(stone, 0.25, 1e-9);
        near(stone + lost, 1.0, 1e-9);
    }

    #[test]
    fn hollows_grow_at_the_rate_and_stop() {
        near(rocks::eaten(1.0, 1.0, 0.1), 1e-3, 0.01);
        near(rocks::eaten(1e6, 1.0, 0.1), 0.09, 1e-9);
    }

    #[test]
    fn caves_grow_by_the_calcium_of_the_soil() {
        // 0.48 mol/m³ under open air, and the cube root of the pressure (Stumm & Morgan).
        near(rocks::dissolved(4e-4), 0.48, 0.1);
        near(
            rocks::dissolved(2e-2) / rocks::dissolved(4e-4),
            50f64.cbrt(),
            0.02,
        );
        // 0.01–0.3 mm a year are measured (unverified); no growth without a difference.
        let rate = 1e3 * rocks::dripstone(0.02, 0.002);
        assert!((0.01..0.3).contains(&rate), "{rate}");
        assert_eq!(rocks::dripstone(0.002, 0.002), 0.0);
        // The form widens upwards.
        assert!(rocks::ideal(3.0) > rocks::ideal(2.0) && rocks::ideal(1.0).abs() < 1e-12);
    }

    #[test]
    fn floods_build_a_cone_of_the_slope_that_they_need() {
        let (n, cell, load, floods) = (120usize, 10.0, 20.0, 6000usize);
        let slope = |need: f64| {
            let f = rocks::Floods::run((n, cell), need, None, floods, load, 3, |_, _| 0.0);
            // No more lies there than the floods brought; a part has left over the edges.
            let lies: f64 = f.h.iter().sum();
            let share = lies / (load * floods as f64);
            assert!((0.5..1.05).contains(&share), "{share}");
            let h = |j: usize| (50..70).map(|i| f.h[j * n + i]).sum::<f64>() / 20.0;
            (h(15) - h(45)) / (30.0 * cell)
        };
        // Channels wind, so that the ground falls a little less than they do.
        let (a, b) = (slope(0.05), slope(0.1));
        assert!((0.4..1.0).contains(&(a / 0.05)), "{a}");
        near(b / a, 2.0, 0.25);
    }

    #[test]
    fn glaciers_carry_what_falls_on_them() {
        let s = ice::stream(520.0, 7e-3, G).unwrap();
        // Ice through a section is all that has gathered above it.
        let i = 25;
        let gathered: f64 = (0..=i)
            .filter(|&k| s.thick[k] > 1.0)
            .map(|k| s.gain[k] * s.dx)
            .sum();
        near(s.thick[i] * s.speed[i] / 1.25, gathered, 0.1);
        assert!((60.0..400.0).contains(&s.thick.iter().copied().fold(0.0, f64::max)));
        assert!(s.end() < 90.0 * s.dx);
    }

    #[test]
    fn narrow_bergs_roll_and_wide_ones_stand() {
        // Critical width over height √(6 r (1 − r)).
        let r = ice::ICE / ice::SEA;
        let least = (6.0 * r * (1.0 - r)).sqrt();
        let tilt = |k: f64| {
            ice::roll(k * least * 100.0, 100.0, 0.02, 60.0, G)
                .tilt
                .abs()
        };
        assert!(tilt(0.6) > 0.6, "{}", tilt(0.6));
        assert!(tilt(1.3) < 0.05, "{}", tilt(1.3));
        // Archimedes: afloat at rest the share r is under water.
        near(
            ice::sunk(50.0, 100.0, 50.0 - 100.0 * r, 0.0).0,
            5000.0 * r,
            1e-9,
        );
    }

    #[test]
    fn sea_ice_thickens_as_the_root_of_the_cold() {
        // Stefan without snow: √(2 k ΔT t / (ρ L)), 120 days at 23.13 K below freezing.
        let h = ice::frozen(120.0, -25.0, 0.0).unwrap();
        near(
            h,
            f64::sqrt(2.0 * 2.1 * 23.13 * 120.0 * 86_400.0 / (917.0 * 3.34e5)),
            5e-3,
        );
        assert!(ice::frozen(120.0, -25.0, 0.15).unwrap() < h);
    }

    #[test]
    fn warm_summers_thaw_deeper() {
        near(
            ice::thawed(90.0, 10.0).unwrap() / ice::thawed(90.0, 5.0).unwrap(),
            2f64.sqrt(),
            1e-9,
        );
        assert!((0.3..1.5).contains(&ice::thawed(90.0, 5.0).unwrap()));
        assert!((0.05..0.9).contains(&ice::heaved(600.0).unwrap()));
    }

    #[test]
    fn whirls_are_as_deep_as_their_speed_allows() {
        // Lamb and Oseen: the depth at the middle is Γ² ln 2 / (4π² g · 2 ν t) with v² /(g r) summed over r.
        let (gamma, nu, age) = (60.0, 0.1, 20.0);
        let k = gamma * gamma / (4.0 * std::f64::consts::PI.powi(2) * G);
        // ∫ (1 − e^(−r²/a))² / r³ dr = ln 2 / a.
        near(
            coast::hollow(gamma, nu, age, 0.0, G),
            k * 2f64.ln() / (4.0 * nu * age),
            0.01,
        );
    }

    #[test]
    fn freak_waves_are_three_times_as_high_and_obey_their_equation() {
        let (a, k, omega) = (2.0, 0.03, 0.54);
        let size = |x, t| {
            let (re, im) = coast::breather(x, t, a, k, omega);
            f64::hypot(re, im)
        };
        near(size(0.0, 0.0), 3.0, 1e-12);
        near(size(1e6, 0.0), 1.0, 1e-3);
        // i A_t = ± ((ω/8k²) A_xx + (ω k²/2)|A|² A).
        let f = |x, t| coast::breather(x, t, a, k, omega);
        let (x, t, dx, dt) = (90.0, 60.0, 0.5, 0.5);
        let (p, q, m) = (f(x + dx, t), f(x - dx, t), f(x, t));
        let bend = |a: f64, b: f64, c: f64| (a + b - 2.0 * c) / (dx * dx);
        let own = 0.5 * omega * k * k * a * a * (m.0 * m.0 + m.1 * m.1);
        let c = omega / (8.0 * k * k);
        let right = (
            c * bend(p.0, q.0, m.0) + own * m.0,
            c * bend(p.1, q.1, m.1) + own * m.1,
        );
        let (late, soon) = (f(x, t + dt), f(x, t - dt));
        let left = (
            -(late.1 - soon.1) / (2.0 * dt),
            (late.0 - soon.0) / (2.0 * dt),
        );
        let sign = if left.0 * right.0 + left.1 * right.1 > 0.0 {
            1.0
        } else {
            -1.0
        };
        let off = (left.0 - sign * right.0).hypot(left.1 - sign * right.1);
        assert!(off < 1e-3 * right.0.hypot(right.1), "{off}");
    }

    #[test]
    fn the_tide_turns_twice_a_day() {
        let day = 24.841_2 * 3600.0;
        near(coast::tide(1.5, 0.0), 1.5, 1e-12);
        near(coast::tide(1.5, 0.25 * day), -1.5, 1e-9);
        near(coast::tide(1.5, 0.5 * day), 1.5, 1e-9);
    }
}
