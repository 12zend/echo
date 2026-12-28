//! Things that bend for good, tear, break, wear and sort themselves.
//!
//! Terms: PH-04-002, PH-04-007, PH-04-008, PH-04-009

pub(crate) mod glass;
pub(crate) mod grains;
mod metal;
mod sheets;
mod soft;
mod wood;

#[cfg(test)]
mod tests;

use echo_light::integrator::SpectralSurface;
use echo_light::integrator::{Material, Scattering};
use echo_optmat::dispersion::Glass;

use crate::gallery::{Light, Setting, View};
use crate::shapes::{Surf, v};
use crate::{Group, Phenomenon, input};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Clear body inside of another one (`None`: in air).
fn medium(glass: Glass, exterior: Option<Glass>) -> Material {
    Material::surface(SpectralSurface::Dielectric {
        glass,
        alpha: 0.0,
        exterior,
        scattering: Scattering::Single,
    })
}

/// Twice the signed area.
fn turn(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Triangles that fill a simple outline that runs counter-clockwise.
fn ears(p: &[[f64; 2]]) -> Vec<[u32; 3]> {
    let mut left: Vec<usize> = (0..p.len()).collect();
    let mut out = Vec::new();
    while left.len() > 3 {
        let n = left.len();
        let good = |i: usize| {
            let (a, b, c) = (left[(i + n - 1) % n], left[i], left[(i + 1) % n]);
            let (pa, pb, pc) = (p[a], p[b], p[c]);
            turn(pa, pb, pc) > 0.0
                && left.iter().all(|&k| {
                    k == a
                        || k == b
                        || k == c
                        || turn(pa, pb, p[k]) < 0.0
                        || turn(pb, pc, p[k]) < 0.0
                        || turn(pc, pa, p[k]) < 0.0
                })
        };
        // The roundest ear first keeps slivers away.
        let best = (0..n).filter(|&i| good(i)).max_by(|&i, &j| {
            let shape = |i: usize| {
                let (a, b, c) = (p[left[(i + n - 1) % n]], p[left[i]], p[left[(i + 1) % n]]);
                let d = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
                turn(a, b, c) / (d(a, b) + d(b, c) + d(c, a)).max(1e-300)
            };
            shape(i).total_cmp(&shape(j))
        });
        // An outline that touches itself has no proper ear left: take the flattest corner.
        let i = best.unwrap_or(0);
        out.push([left[(i + n - 1) % n], left[i], left[(i + 1) % n]].map(|k| k as u32));
        left.remove(i);
    }
    if left.len() == 3 {
        out.push([left[0] as u32, left[1] as u32, left[2] as u32]);
    }
    out
}

/// Plate with the counter-clockwise outline `p` in `x`, `y` and its faces at `z = ±t/2`.
fn plate(p: &[[f64; 2]], t: f64) -> Surf {
    let mut s = Surf::default();
    let n = p.len() as u32;
    for z in [0.5 * t, -0.5 * t] {
        s.v.extend(p.iter().map(|q| v(q[0], q[1], z)));
    }
    for [a, b, c] in ears(p) {
        s.push(a, b, c);
        s.push(n + a, n + c, n + b);
    }
    for i in 0..n {
        let k = (i + 1) % n;
        s.push(i, n + i, n + k);
        s.push(i, n + k, k);
    }
    s
}

/// Part of an outline inside of the rectangle `lo..hi`.
fn clip(p: &[[f64; 2]], lo: [f64; 2], hi: [f64; 2]) -> Vec<[f64; 2]> {
    let lines = [
        ([1.0, 0.0], lo[0]),
        ([0.0, 1.0], lo[1]),
        ([-1.0, 0.0], -hi[0]),
        ([0.0, -1.0], -hi[1]),
    ];
    lines.iter().fold(p.to_vec(), |p, (n, d)| cut(&p, *n, *d))
}

/// Part of an outline where `n · x ≥ d`.
fn cut(p: &[[f64; 2]], n: [f64; 2], d: f64) -> Vec<[f64; 2]> {
    let side = |q: [f64; 2]| n[0] * q[0] + n[1] * q[1] - d;
    let mut out = Vec::with_capacity(p.len() + 2);
    for (i, &a) in p.iter().enumerate() {
        let b = p[(i + 1) % p.len()];
        let (x, y) = (side(a), side(b));
        if x >= 0.0 {
            out.push(a);
        }
        if (x >= 0.0) != (y >= 0.0) {
            let t = x / (x - y);
            out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    out
}

/// Outline moved inwards by `by`, without corners that lie on each other.
fn shrink(p: &[[f64; 2]], by: f64) -> Vec<[f64; 2]> {
    let mut q: Vec<[f64; 2]> = Vec::with_capacity(p.len());
    for &a in p {
        if q.last()
            .is_none_or(|b| (a[0] - b[0]).hypot(a[1] - b[1]) > 1e-5)
        {
            q.push(a);
        }
    }
    while q.len() > 1 && (q[0][0] - q[q.len() - 1][0]).hypot(q[0][1] - q[q.len() - 1][1]) < 1e-5 {
        q.pop();
    }
    let n = q.len();
    if n < 3 {
        return Vec::new();
    }
    let normal = |a: [f64; 2], b: [f64; 2]| {
        let l = (b[0] - a[0]).hypot(b[1] - a[1]);
        [-(b[1] - a[1]) / l, (b[0] - a[0]) / l]
    };
    (0..n)
        .map(|i| {
            let (a, b) = (
                normal(q[(i + n - 1) % n], q[i]),
                normal(q[i], q[(i + 1) % n]),
            );
            let m = [a[0] + b[0], a[1] + b[1]];
            let k = by / (0.5 * (m[0] * m[0] + m[1] * m[1])).max(0.2);
            [q[i][0] + m[0] * k, q[i][1] + m[1] * k]
        })
        .collect()
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

/// Entries of the catalogue.
pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "broken_window",
        label: "球で割れた窓",
        group: Group::Matter,
        terms: &["PH-04-008", "PH-04-028", "PH-04-052"],
        about: "窓に球が当たったときの曲げの応力を、板の動く抵抗と球のばねから求め、傷の先に集まる応力が破壊靱性を超えると割れる。遅い球では割れない。ひびの数は速さの平方根に比例（Vandenberghe ら 2013、係数は写真に合わせた。unverified）。ひびの曲がり方、輪の割れの間隔、落ちる破片は乱数。割れ口の細かい段は、光を散らす白っぽい面で表す（色は unverified）",
        inputs: &[
            input("speed", "球の速さ", "m/s", 18.0, 0.2, 60.0),
            input("mass", "球の重さ", "g", 145.0, 5.0, 1000.0),
            input("thickness", "ガラスの厚さ", "mm", 3.0, 1.0, 12.0),
            input("flaw", "表面の傷の深さ", "µm", 70.0, 1.0, 500.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [-0.32, 1.56, 1.25],
            [0.27, 1.43, 0.0],
            30.0,
            Light::Bare(38.0, 40.0),
        ),
        build: glass::broken_window,
    },
    Phenomenon {
        id: "thermal_shock",
        label: "熱いコップに冷水",
        group: Group::Matter,
        terms: &["PH-04-047", "PH-04-008"],
        about: "熱したコップに冷水を注いだときの底の温度分布を熱伝導で解き、冷えた面の引張り応力が傷で決まる強さを超えた時刻にひびが入る。温度差が小さいと割れない。ひびの数は応力の二乗から見積もる。ひびの曲がり方と、漏れた水の形は乱数",
        inputs: &[
            input("hot", "コップの温度", "°C", 180.0, 0.0, 400.0),
            input("cold", "水の温度", "°C", 5.0, 0.0, 100.0),
            input("base", "底の厚さ", "mm", 8.0, 2.0, 20.0),
            input("flaw", "表面の傷の深さ", "µm", 70.0, 1.0, 500.0),
            SEED,
        ],
        duration: Some(3.0),
        view: View::new([0.05, 0.18, 0.27], [0.0, 0.074, 0.0], 26.0, Light::Overcast),
        build: glass::thermal_shock,
    },
    Phenomenon {
        id: "cleaved_calcite",
        label: "へき開した方解石",
        group: Group::Matter,
        terms: &["PH-04-049"],
        about: "表面エネルギーの最も小さい面で割れる。方解石の割れた面どうしの角度は 74°55′ と 105°5′ で、どのかけらも同じ角度を持つ。中の割れ目は薄いすき間で、全反射で光る。大きさ、段、割れ目の場所は乱数。複屈折（二重の像）は入れない",
        inputs: &[
            input("size", "大きなかけらの長さ", "cm", 4.0, 0.5, 20.0),
            input("pieces", "かけらの数", "1", 16.0, 1.0, 60.0),
            SEED,
        ],
        duration: None,
        view: View::new([0.03, 0.16, 0.22], [0.0, 0.04, 0.01], 32.0, Light::Overcast),
        build: glass::cleaved_calcite,
    },
    Phenomenon {
        id: "necked_bar",
        label: "引きちぎれた丸棒",
        group: Group::Matter,
        terms: &[
            "PH-04-030",
            "PH-04-009",
            "PH-04-002",
            "PH-04-006",
            "PH-04-007",
        ],
        about: "焼きなました軟鋼の丸棒の引張試験。伸びは荷重が最大になる所（コンシデールの条件）まで一様で、その後はくびれだけが伸びる。体積は変わらない。破面は、中央が空洞のつながった粗い面、縁が 45° のせん断面（杯と円錐）。くびれの長さは棒の太さに比例させ、破面の凹凸は乱数。右の 1 本は引く前の棒",
        inputs: &[
            input("diameter", "棒の太さ", "mm", 10.0, 2.0, 50.0),
            input("hardening", "加工硬化指数", "1", 0.26, 0.02, 0.6),
            input("reduction", "破断までの断面の減り", "%", 65.0, 5.0, 90.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [-0.024, 0.036, 0.062],
            [-0.002, 0.004, 0.0],
            40.0,
            Light::Studio,
        ),
        build: metal::necked_bar,
    },
    Phenomenon {
        id: "bent_spoon",
        label: "曲がったスプーン",
        group: Group::Matter,
        terms: &["PH-04-002", "PH-04-006", "PH-04-007"],
        about: "柄の先を押したときの曲げモーメントから、加工硬化するステンレス鋼の曲がりを長さに沿って計算する。離すと弾性の分だけ戻り、残りが永久変形になる。細い首で一番曲がる。手前は曲げる前の同じスプーン。スプーンの形は決まった形",
        inputs: &[
            input("force", "押す力", "N", 23.0, 0.0, 60.0),
            input("length", "長さ", "cm", 18.0, 8.0, 40.0),
        ],
        duration: None,
        view: View::new([0.02, 0.17, 0.36], [0.0, 0.045, 0.01], 31.0, Light::Studio),
        build: metal::bent_spoon,
    },
    Phenomenon {
        id: "metal_grains",
        label: "腐食液で見えた金属の粒と双晶",
        group: Group::Matter,
        terms: &["PH-04-035", "PH-04-033"],
        about: "磨いて腐食液に浸した銅合金の板。粒の大きさは焼きなましの温度と時間から粒成長の式で決める。向きは乱数で、腐食でできる立方体の面の段が粒ごとに違う向きへ光を返す。粒の中の帯は変形双晶で、{111} 面で鏡映した向きを持ち、幅は圧縮ひずみから決まる。粒界の移動度は unverified。色は純銅の実測値",
        inputs: &[
            input(
                "temperature",
                "焼きなましの温度",
                "°C",
                1000.0,
                300.0,
                1080.0,
            ),
            input("hours", "焼きなましの時間", "時間", 24.0, 0.01, 1000.0),
            input("squeeze", "圧縮ひずみ", "%", 5.0, 0.0, 20.0),
            input("side", "板の一辺", "mm", 40.0, 5.0, 200.0),
            SEED,
        ],
        duration: None,
        view: View::new([0.0, 0.062, 0.05], [0.0, 0.004, 0.001], 33.0, Light::Studio),
        build: metal::metal_grains,
    },
    Phenomenon {
        id: "fatigue_surface",
        label: "疲労で折れた軸の破面",
        group: Group::Matter,
        terms: &["PH-04-010"],
        about: "繰り返し曲げで傷から広がった亀裂の跡。1 日ごとの亀裂の深さをパリス則で積分し、止まった位置に貝殻の模様（ビーチマーク）を置く。応力拡大係数が破壊靱性に達すると残りが一度に折れ、粗い面になる。前線の形は円弧、面の凹凸と帯の濃さは乱数",
        inputs: &[
            input("diameter", "軸の太さ", "mm", 40.0, 10.0, 200.0),
            input("stress", "繰り返し応力の幅", "MPa", 130.0, 20.0, 500.0),
            input("cycles", "1 日の回数", "千回", 25.0, 1.0, 5000.0),
            input("toughness", "破壊靱性", "MPa√m", 60.0, 10.0, 200.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.015, 0.105, 0.06],
            [0.0, 0.026, 0.001],
            30.0,
            Light::Studio,
        ),
        build: metal::fatigue_surface,
    },
    Phenomenon {
        id: "shape_memory",
        label: "温めると戻る針金",
        group: Group::Matter,
        terms: &["PH-04-040"],
        about: "手で曲げたニッケルチタンの針金を熱い鉄板に置く。針金の温度は指数関数で上がり、逆変態の温度の間で、残ったひずみが消えて覚えたクリップの形に戻る。曲げ方と浮き方は乱数、温まる時定数は unverified。色はチタンの実測値",
        inputs: &[
            input("plate", "鉄板の温度", "°C", 90.0, 20.0, 200.0),
            input("start", "戻り始める温度", "°C", 45.0, -20.0, 110.0),
            input("width", "戻り終わるまでの温度の幅", "K", 20.0, 1.0, 60.0),
            input("strain", "曲げのひずみ", "%", 5.0, 0.0, 8.0),
            input("wire", "針金の太さ", "mm", 1.0, 0.2, 3.0),
            SEED,
        ],
        duration: Some(6.0),
        view: View::new([0.0, 0.13, 0.10], [0.0, 0.002, 0.004], 42.0, Light::Studio),
        build: metal::shape_memory,
    },
    Phenomenon {
        id: "corroded_pipe",
        label: "銅とつないで錆びた鋼管",
        group: Group::Matter,
        terms: &["PH-04-016", "PH-11-051"],
        about: "銅の継手につないだ、海水のかかる鋼管。酸素の拡散で決まる電流と鉄の溶け方の釣り合い（混成電位）から減る速さを、水の膜の抵抗から電流の届く長さを求める。継手に近いほど鋼が速く錆び、銅は残る。錆の体積は鉄の約 3 倍。むらの形は乱数、錆と曇った銅の色、電極反応の定数は unverified",
        inputs: &[
            input("years", "年数", "年", 4.0, 0.0, 100.0),
            input("wet", "濡れている時間の割合", "%", 12.0, 0.0, 100.0),
            input("copper", "鋼に対する銅の面積", "1", 4.0, 0.0, 50.0),
            input("salt", "水の導電率", "mS/m", 5000.0, 1.0, 5000.0),
            input("film", "水の膜の厚さ", "mm", 3.0, 0.01, 50.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.1, 1.28, 0.42],
            [0.045, 1.2, 0.04],
            26.0,
            Light::Bare(42.0, 50.0),
        ),
        build: metal::corroded_pipe,
    },
    Phenomenon {
        id: "peeling_tape",
        label: "はがれるテープ",
        group: Group::Matter,
        terms: &["PH-04-018", "PH-04-017"],
        about: "机に貼った紙テープを一定の力で引いてはがす。はがす力と角度から離れる面積あたりのエネルギーを求め、はがれる速さはその累乗で決まる。帯の曲がりは張力のかかった弾性の帯（エラスティカ）の厳密解。先端では粘着剤が糸を引く。粘着の強さと速さの指数は代表値（unverified）、糸の位置は乱数。引く手は描かない",
        inputs: &[
            input("force", "幅 1 cm あたりの引く力", "N/cm", 1.6, 0.05, 20.0),
            input("angle", "引く角度", "°", 115.0, 20.0, 175.0),
            input("width", "テープの幅", "mm", 25.0, 3.0, 100.0),
            input(
                "tack",
                "1 mm/s ではがすエネルギー",
                "J/m²",
                200.0,
                5.0,
                2000.0,
            ),
            SEED,
        ],
        duration: Some(10.0),
        view: View::new(
            [-0.04, 0.026, 0.05],
            [0.0, 0.005, 0.004],
            32.0,
            Light::Studio,
        ),
        build: sheets::peeling_tape,
    },
    Phenomenon {
        id: "torn_paper",
        label: "破れた紙",
        group: Group::Matter,
        terms: &["PH-04-051"],
        about: "表に色のついた紙を手で裂いた 2 枚。裂く力は破壊エネルギーと厚さから決まり、その力で曲がった半径と降伏応力から、残る反りを計算する。裂け目の線は粗さの指数 0.65 の乱数、白い層の幅と毛羽（パルプの繊維 1〜2 mm）も乱数",
        inputs: &[
            input("thickness", "紙の厚さ", "mm", 0.2, 0.03, 1.0),
            input("toughness", "引き裂きのエネルギー", "kJ/m²", 8.0, 0.5, 50.0),
            input("red", "色 赤", "1", 0.55, 0.0, 1.0),
            input("green", "色 緑", "1", 0.06, 0.0, 1.0),
            input("blue", "色 青", "1", 0.05, 0.0, 1.0),
            SEED,
        ],
        duration: None,
        view: View::new([0.015, 0.09, 0.085], [0.0, 0.0, 0.0], 32.0, Light::Studio),
        build: sheets::torn_paper,
    },
    Phenomenon {
        id: "crumpled_paper",
        label: "丸めた紙",
        group: Group::Matter,
        terms: &["PH-04-064"],
        about: "伸びない紙を縮む球の中に押し込み、離して机に置く。点と伸びない線の網で解く。曲げが降伏の角度を超えた所は折り目として残り、残りは弾性で開く。紙どうしはぶつかる。網の目（約 3 mm）より細かい折り目は出ない。摩擦は簡単な減衰で置いた。最初の乱れは乱数",
        inputs: &[
            input("length", "紙の長い辺", "cm", 29.7, 5.0, 60.0),
            input("width", "紙の短い辺", "cm", 21.0, 5.0, 60.0),
            input("ball", "押し固めた球の直径", "cm", 8.5, 4.0, 30.0),
            SEED,
        ],
        duration: None,
        view: View::new([0.05, 0.13, 0.24], [0.0, 0.035, 0.0], 30.0, Light::Studio),
        build: sheets::crumpled_paper,
    },
    Phenomenon {
        id: "delaminated",
        label: "層のはがれた合板",
        group: Group::Matter,
        terms: &["PH-04-069"],
        about: "濡れて接着の弱った合板の端で、板の層が離れて反り上がる。端の開きから、層を梁と見て、はがれが止まる長さ（エネルギー解放率が接着の靱性に等しい所）とたわみの形を求める。どの層がどれだけ開くかは決まった割合、端のささくれは乱数",
        inputs: &[
            input("opening", "端の開き", "mm", 32.0, 0.0, 120.0),
            input("ply", "層の厚さ", "mm", 1.8, 0.4, 6.0),
            input("toughness", "接着の靱性", "J/m²", 90.0, 1.0, 2000.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [-0.2, 0.10, 0.27],
            [-0.06, 0.02, 0.0],
            30.0,
            Light::Day(38.0, 165.0),
        ),
        build: sheets::delaminated,
    },
    Phenomenon {
        id: "warped_board",
        label: "反った板",
        group: Group::Matter,
        terms: &["PH-04-066", "PH-04-042"],
        about: "乾いて反った板目の板と、同じ木の柾目の板。木は年輪に沿う向きに、年輪を横切る向きの約 2 倍縮む。断面の各点で縮みの向きを年輪の中心から求め、幅に沿って曲がりを積分する。両面の乾き方の差の分も加える。樹種の値はナラの代表値（unverified）",
        inputs: &[
            input("dry", "失った水分", "%", 18.0, -30.0, 30.0),
            input(
                "gradient",
                "上の面が余計に失った水分",
                "%",
                6.0,
                -20.0,
                20.0,
            ),
            input("width", "板の幅", "cm", 26.0, 5.0, 60.0),
            input("thickness", "板の厚さ", "mm", 12.0, 4.0, 80.0),
            input(
                "pith",
                "年輪の中心から板の下の面まで",
                "mm",
                18.0,
                2.0,
                500.0,
            ),
        ],
        duration: None,
        view: View::new(
            [-0.55, 0.22, 0.14],
            [-0.1, 0.0, -0.08],
            38.0,
            Light::Day(36.0, 120.0),
        ),
        build: wood::warped_board,
    },
    Phenomenon {
        id: "split_wood",
        label: "割れた薪",
        group: Group::Matter,
        terms: &["PH-04-042", "PH-04-008"],
        about: "台の上で縦に割れた丸太。木は繊維に沿って割れやすく、横には割れにくい。割れ目が年輪の芯を通って繊維に沿って走り、繊維をまたぐ段の数は、横と縦の靱性の比から決める。段の場所、皮の形は乱数。斧は描かない",
        inputs: &[
            input("diameter", "太さ", "cm", 20.0, 5.0, 60.0),
            input("length", "長さ", "cm", 32.0, 10.0, 100.0),
            input("ratio", "横と縦の靱性の比", "1", 8.0, 1.0, 40.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.1, 1.05, 0.72],
            [0.0, 0.48, 0.0],
            34.0,
            Light::Day(40.0, 50.0),
        ),
        build: wood::split_wood,
    },
    Phenomenon {
        id: "chips",
        label: "旋盤の切り屑",
        group: Group::Matter,
        terms: &["PH-04-053"],
        about: "刃で削られた鋼の切り屑。せん断面の角度をマーチャントの式で、切り屑の厚さをその角度から求める。のこぎり状の裏面はせん断の段。巻きの半径と長さは決まった範囲の乱数、黄や青の色は摩擦の熱で 6 秒間に伸びた酸化膜の干渉（焼き戻し色の式を高温へ外挿、unverified）",
        inputs: &[
            input("cut", "切り込みの厚さ", "mm", 0.25, 0.02, 2.0),
            input("width", "切削の幅", "mm", 3.0, 0.3, 15.0),
            input("rake", "すくい角", "°", 10.0, -20.0, 40.0),
            input("curl", "巻きの半径", "mm", 4.5, 1.0, 30.0),
            input("heat", "切り屑の温度", "°C", 700.0, 20.0, 1000.0),
            input("pieces", "数", "1", 14.0, 1.0, 60.0),
            SEED,
        ],
        duration: None,
        view: View::new([0.02, 0.1, 0.14], [0.0, 0.006, 0.004], 32.0, Light::Studio),
        build: wood::chips,
    },
    Phenomenon {
        id: "crushed_brick",
        label: "砕けたれんが",
        group: Group::Matter,
        terms: &["PH-04-050"],
        about: "叩いて砕いたれんが 1 個分のかけら。大きさは重さの分布がロジン・ラムラーの式に従い、合計の重さは元のれんがと同じ。かけらは凸多面体で、切り口の向きと散らばり方は乱数。0.8 mm より細かい粉は床の色で表す",
        inputs: &[
            input("size", "特性寸法", "mm", 26.0, 3.0, 100.0),
            input("spread", "散らばりの広さ", "cm", 17.0, 5.0, 200.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.05, 0.42, 0.5],
            [0.0, 0.0, 0.0],
            32.0,
            Light::Day(38.0, 150.0),
        ),
        build: wood::crushed_brick,
    },
    Phenomenon {
        id: "worn_step",
        label: "すり減った石段",
        group: Group::Matter,
        terms: &["PH-04-014", "PH-04-015"],
        about: "何百年も踏まれた石灰岩の段。1 歩で失う体積はアーチャードの式（荷重×すべり÷硬さ）から、踏む場所は左右 2 本の筋に正規分布で広がるとして、段の減りを積もらせる。雨の流れは低い所を通り、せん断侵食で少しずつ削る。人数、すべる長さ、摩耗係数は概算（unverified）、石の凹凸は乱数",
        inputs: &[
            input("years", "年数", "年", 400.0, 0.0, 3000.0),
            input("people", "1 日に通る人", "人", 900.0, 0.0, 50000.0),
            input("steps", "段の数", "1", 6.0, 2.0, 20.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.45, 1.35, 1.75],
            [0.0, 0.42, -0.75],
            38.0,
            Light::Day(48.0, 30.0),
        ),
        build: wood::worn_step,
    },
    Phenomenon {
        id: "rubber_band",
        label: "おもりで伸びる輪ゴム",
        group: Group::Matter,
        terms: &["PH-04-044", "PH-04-043"],
        about: "棒に掛けた同じ輪ゴム 3 本に、おもり無し、半分、全部の重さを吊るす。伸びは網目状の高分子のエントロピー弾性（ネオ・フック）の式を解いて求める。体積は変わらないので、伸びた分だけ幅と厚さが細くなる。印は伸ばす前に 1 cm おきに付けた。伸びきる手前の硬化は入れない",
        inputs: &[
            input("mass", "一番重いおもり", "g", 900.0, 0.0, 1500.0),
            input("modulus", "ゴムのせん断弾性率", "MPa", 0.4, 0.05, 3.0),
            input("width", "ゴムの幅", "mm", 6.0, 1.0, 20.0),
            input("thickness", "ゴムの厚さ", "mm", 1.1, 0.3, 5.0),
            input("loop", "輪を平らにした長さ", "cm", 6.0, 2.0, 15.0),
        ],
        duration: None,
        view: View::new([0.08, 0.22, 0.46], [0.0, 0.145, 0.0], 32.0, Light::Studio),
        build: soft::rubber_band,
    },
    Phenomenon {
        id: "silly_putty",
        label: "垂れるシリコーン粘土",
        group: Group::Matter,
        terms: &["PH-04-003", "PH-04-004"],
        about: "板の穴に載せた、弾む粘土（マクスウェル型の粘弾性体）が自分の重さで何分もかけて垂れる。一定の応力でのずれの速さを粘弾性モデルで求め、垂れた部分の各断面が下の重さで伸びる式を解く。上の塊は同じ粘さでつぶれる。体積は変わらない。弾性率と緩和時間は代表値（unverified）、表面張力は入れない",
        inputs: &[
            input("modulus", "弾性率", "kPa", 150.0, 1.0, 2000.0),
            input("relax", "緩和時間", "s", 0.3, 0.01, 100.0),
            input("hang", "最初に下へ出ている長さ", "mm", 40.0, 10.0, 80.0),
        ],
        duration: Some(300.0),
        view: View::new([0.09, 0.19, 0.34], [0.0, 0.125, 0.0], 31.0, Light::Studio),
        build: soft::silly_putty,
    },
    Phenomenon {
        id: "swollen_gel",
        label: "水を吸って膨らむゲルの玉",
        group: Group::Matter,
        terms: &["PH-04-068"],
        about: "乾いた高吸水性の玉（手前）と、水に浸けた後の玉（皿の中）。膨らむ限界はフローリー・レーナーの式、膨らむ速さは網目の協同拡散（田中・フィルモアの級数）。体積が増えた分だけ色素が薄まる。架橋の密度と拡散係数は unverified。途中で表面にできるしわは入れない。並べ方は決まった形",
        inputs: &[
            input("dry", "乾いた玉の直径", "mm", 2.6, 0.5, 10.0),
            input("links", "架橋の密度", "mol/m³", 1.3, 0.1, 2000.0),
            input("chi", "高分子と水の相互作用", "1", 0.45, 0.0, 0.7),
        ],
        duration: Some(14400.0),
        view: View::new(
            [0.05, 0.16, 0.18],
            [0.01, 0.034, 0.012],
            38.0,
            Light::Overcast,
        ),
        build: soft::swollen_gel,
    },
    Phenomenon {
        id: "brazil_nut",
        label: "振ると上がる大きい木の実",
        group: Group::Matter,
        terms: &["PH-04-059", "PH-04-024"],
        about: "大豆の底に入れたヘーゼルナッツが、瓶を上下に振るたびに上がる。1 回振るごとに全体を持ち上げ、重ならない向きへ少しずつ落とす計算（Rosato ら 1987 の方法）。小さい粒は大きい粒の下のすき間に入れるが、逆はできない。粒は球、摩擦と反発は入れない。瓶の壁は、反射はするが光を曲げない薄い膜で表す。1 秒に 3 回振る",
        inputs: &[
            input("large", "大きい実の直径", "mm", 17.0, 8.0, 30.0),
            input("lift", "1 回の持ち上げ", "mm", 5.0, 0.5, 20.0),
            input("beans", "豆の数", "1", 700.0, 50.0, 1500.0),
            SEED,
        ],
        duration: Some(20.0),
        view: View::new([0.03, 0.16, 0.26], [0.0, 0.055, 0.0], 27.0, Light::Studio),
        build: grains::brazil_nut,
    },
    Phenomenon {
        id: "hopper_arch",
        label: "詰まった漏斗",
        group: Group::Matter,
        terms: &["PH-04-025", "PH-04-057"],
        about: "薄い漏斗から落ちるガラス玉が、口の上でアーチを作って止まる。玉 1 個ずつの接触（ばね、減衰、摩擦）を平面の中で解く。この計算では、口が玉の 3 倍ほどだと詰まり、4 倍以上では流れきる。玉は 1 層で、奥行きの動きは無い。手前の透明な板は描かない。最初の並びは乱数",
        inputs: &[
            input("outlet", "口の幅（玉の直径の何倍か）", "1", 3.2, 1.2, 12.0),
            input("bead", "玉の直径", "mm", 8.0, 3.0, 20.0),
            input("count", "玉の数", "1", 300.0, 20.0, 600.0),
            input("friction", "摩擦係数", "1", 0.5, 0.0, 1.5),
            SEED,
        ],
        duration: Some(4.0),
        view: View::new(
            [-0.232, 0.25, 0.354],
            [0.0, 0.165, 0.0],
            32.0,
            Light::Studio,
        ),
        build: grains::hopper_arch,
    },
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("broken_window", Setting::Ground("concrete")),
    ("necked_bar", Setting::Place("room")),
    ("bent_spoon", Setting::Place("room")),
    ("metal_grains", Setting::Place("room")),
    ("fatigue_surface", Setting::Place("room")),
    ("shape_memory", Setting::Place("room")),
    ("corroded_pipe", Setting::Ground("concrete")),
    ("peeling_tape", Setting::Place("room")),
    ("torn_paper", Setting::Place("room")),
    ("crumpled_paper", Setting::Place("room")),
    ("delaminated", Setting::Ground("concrete")),
    ("warped_board", Setting::Ground("concrete")),
    ("chips", Setting::Place("room")),
    ("split_wood", Setting::Place("meadow")),
    ("crushed_brick", Setting::Ground("concrete")),
    ("worn_step", Setting::Ground("soil")),
    ("rubber_band", Setting::Place("room")),
    ("silly_putty", Setting::Place("room")),
    ("brazil_nut", Setting::Place("room")),
    ("hopper_arch", Setting::Place("room")),
];
