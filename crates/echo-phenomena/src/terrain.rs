//! Eruptions, slides, glaciers and the shaping of land and coast.

mod common;
mod ice;
mod rocks;
mod slopes;
mod volcano;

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
];

/// Surroundings of the entries in their sample pictures.
pub(crate) static SETTINGS: &[(&str, Setting)] = &[
    ("fossil", Setting::Place("gravel")),
    ("tafoni", Setting::Ground("sand")),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_is_not_empty() {
        assert!(!ENTRIES.is_empty() && !SETTINGS.is_empty());
    }
}
