//! Tops, coupled swings, rockets, flutter and flight.
//!
//! Terms: PH-03-046, PH-03-018, PH-03-019, PH-03-057, PH-03-017, PH-03-047, PH-03-036, PH-03-031

use std::f64::consts::PI;

use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::{Material, Primitive};

use crate::gallery::{Light, Setting, View};
use crate::shapes::{Surf, V, perpendicular, v};
use crate::{Cx, Group, Phenomenon, input};

pub(crate) mod flight;
mod push;
mod rub;
mod sand;
mod slide;
mod spin;
mod swing;
mod turn;

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

fn gravity(cx: &Cx) -> Result<f64, String> {
    cx.si("env.planet.surface_gravity")
}

fn ball(c: V, r: f64, material: &Material) -> Primitive {
    Primitive::new(Shape::Sphere(Sphere::new(c, r)), material.clone())
}

/// Coil spring of the coil radius `coil` and the wire radius `wire` with `turns` turns from `a` to
/// `b`, with a straight hook at each end.
fn helix(a: V, b: V, coil: f64, wire: f64, turns: usize) -> Surf {
    let axis = b - a;
    let long = axis.norm();
    let t = axis * (1.0 / long);
    let (p, q) = (perpendicular(t), t.cross(perpendicular(t)));
    let hook = (0.08 * long).min(0.012);
    let n = turns * 24;
    let mut path = vec![a];
    for i in 0..=n {
        let s = i as f64 / n as f64;
        let (sin, cos) = (2.0 * PI * turns as f64 * s).sin_cos();
        path.push(a + t * (hook + (long - 2.0 * hook) * s) + (p * cos + q * sin) * coil);
    }
    path.push(b);
    Surf::tube(&path, 8, |_| wire)
}

/// Bar of the width `wide` at the height `high` on two posts with feet `deep` long.
fn post_frame(wide: f64, high: f64, deep: f64) -> Surf {
    let t = 0.012;
    let mut s = Surf::block(
        v(-0.5 * wide - 2.0 * t, high, -t),
        v(0.5 * wide + 2.0 * t, high + 2.0 * t, t),
        0.002,
    );
    for x in [-0.5 * wide - 2.0 * t, 0.5 * wide] {
        s.add(Surf::block(
            v(x, 2.0 * t, -t),
            v(x + 2.0 * t, high, t),
            0.002,
        ));
        s.add(Surf::block(
            v(x - t, 0.0, -deep),
            v(x + 3.0 * t, 2.0 * t, deep),
            0.002,
        ));
    }
    s
}

/// Entries of the catalogue.
pub(crate) const ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "coupled_pendulums",
        label: "ばねでつないだ二つの振り子",
        group: Group::Matter,
        terms: &["PH-03-046"],
        about: "同じ長さの振り子をばねでつなぐ。片方だけを揺らすと、揺れがもう片方へ移り、また戻る。移る周期は二つの基準振動の振動数の差で決まる。小さな振れ（直線の式）で解き、空気の抵抗は入れない",
        inputs: &[
            input("length", "糸の長さ", "m", 0.5, 0.2, 1.0),
            input("spring", "ばね定数", "N/m", 1.5, 0.1, 10.0),
            input("swing", "初めの振れ", "cm", 5.0, 0.5, 10.0),
        ],
        duration: Some(20.0),
        view: View::new(
            [0.12, 0.3, 0.62],
            [0.0, 0.2, 0.0],
            34.0,
            Light::Day(40.0, 120.0),
        ),
        build: swing::coupled_pendulums,
    },
    Phenomenon {
        id: "driven_springs",
        label: "揺すった棒に下げたばねの列（共振）",
        group: Group::Matter,
        terms: &["PH-03-018", "PH-03-019", "PH-03-057", "PH-03-017"],
        about: "同じばねに 50〜250 g のおもりを下げ、棒を上下に揺する。揺する振動数と固有振動数が近いおもりだけが大きく揺れ、ほかはほとんど動かない。静止から始めるので、初めは揺れが育ち、減衰で決まった大きさに落ち着く。ばねの重さは入れない",
        inputs: &[
            input("drive", "揺する振動数", "Hz", 1.84, 0.5, 4.0),
            input("stroke", "揺する振幅", "mm", 4.0, 0.5, 15.0),
            input("stiffness", "ばね定数", "N/m", 20.0, 5.0, 60.0),
            input("damping", "減衰比", "1", 0.03, 0.005, 0.3),
        ],
        duration: Some(15.0),
        view: View::new(
            [0.05, 0.5, 0.75],
            [0.0, 0.46, 0.0],
            34.0,
            Light::Day(40.0, 120.0),
        ),
        build: swing::driven_springs,
    },
    Phenomenon {
        id: "parametric",
        label: "上下に揺すると倒れない逆さの振り子（カピッツァ振り子）",
        group: Group::Matter,
        terms: &["PH-03-047", "PH-03-036"],
        about: "支点を速く上下に揺すると、逆さに立てた棒が倒れずにゆっくり揺れる。揺する速さ aΩ が √(2gℓ)（ℓ は棒の長さの 2/3）より小さいと倒れる。支点の摩擦は代表値（unverified）",
        inputs: &[
            input("length", "棒の長さ", "m", 0.2, 0.05, 0.5),
            input("drive", "揺する振動数", "Hz", 40.0, 5.0, 80.0),
            input("stroke", "揺する振幅", "mm", 10.0, 1.0, 20.0),
            input("tilt", "初めの傾き", "°", 25.0, 0.0, 60.0),
        ],
        duration: Some(4.0),
        view: View::new(
            [0.1, 0.26, 0.75],
            [0.0, 0.2, 0.0],
            30.0,
            Light::Day(40.0, 120.0),
        ),
        build: swing::parametric,
    },
    Phenomenon {
        id: "rotating_bucket",
        label: "回るコップの水の放物面",
        group: Group::Matter,
        terms: &["PH-03-031"],
        about: "一緒に回る水は、遠心力と重力の釣り合いで放物面になる。深さの差は ω²R²/(2g) で、水の量は変わらない。回り始めの遅れと表面張力は入れない",
        inputs: &[
            input("turns", "回転数", "回/分", 200.0, 0.0, 400.0),
            input("fill", "水の深さ", "cm", 8.0, 2.0, 12.0),
        ],
        duration: None,
        view: View::new(
            [0.0, 0.3, 0.42],
            [0.0, 0.11, 0.0],
            30.0,
            Light::Day(40.0, 120.0),
        ),
        build: spin::rotating_bucket,
    },
    Phenomenon {
        id: "spinning_top",
        label: "首を振るこま",
        group: Group::Matter,
        terms: &["PH-03-002", "PH-03-008", "PH-03-009", "PH-03-010"],
        about: "先が止まったまま回る重いこま。軸の向きと角運動量の式を解く。傾けて放すと、軸は重さのねじりで回り（歳差）、小さくうなずく（章動）。速く回るほど倒れにくく、首振りは遅い。こまの重さと慣性モーメントは形とブナの密度から求める。先の摩擦と空気で回転が落ちるのは入れない",
        inputs: &[
            input("spin", "回転数", "回/s", 25.0, 5.0, 60.0),
            input("tilt", "放すときの傾き", "°", 20.0, 0.0, 40.0),
        ],
        duration: Some(3.0),
        view: View::new(
            [0.06, 0.12, 0.3],
            [0.0, 0.035, 0.0],
            30.0,
            Light::Day(40.0, 120.0),
        ),
        build: spin::spinning_top,
    },
    Phenomenon {
        id: "race_down_ramp",
        label: "坂を転がる球・円板・輪の競走",
        group: Group::Matter,
        terms: &["PH-03-037", "PH-03-038"],
        about: "滑らずに転がると、加速度は g sinα/(1 + I/(mR²)) で、大きさと重さによらない。質量が外にある輪ほど遅い。鋼の球（2/5）、木の円板（1/2）、銅の輪（約 0.85）を同時に放す。転がり抵抗と空気は入れない",
        inputs: &[input("slope", "坂の角度", "°", 6.0, 1.0, 20.0)],
        duration: Some(1.8),
        view: View::new(
            [0.35, 0.55, 1.25],
            [0.0, 0.06, 0.0],
            40.0,
            Light::Day(40.0, 120.0),
        ),
        build: spin::race_down_ramp,
    },
    Phenomenon {
        id: "ballistic_trail",
        label: "エアテーブルの円盤の衝突（連続写真）",
        group: Group::Matter,
        terms: &["PH-03-022", "PH-03-012", "PH-03-040"],
        about: "摩擦のない台で、動く円盤が止まった円盤に斜めに当たる。中心を結ぶ向きにだけ力積が働き、はね返りの係数の分だけ運動エネルギーが減る。等しい時間ごとに写すので、二つの重心は当たる前も後も同じ直線を同じ速さで進む。台の穴は空気の出口で、空気の流れは解かない",
        inputs: &[
            input("speed", "初めの速さ", "m/s", 0.5, 0.1, 1.5),
            input("offset", "中心のずれ", "mm", 30.0, 0.0, 69.0),
            input("ratio", "重さの比", "1", 2.0, 0.5, 4.0),
            input("restitution", "はね返り係数", "1", 0.6, 0.0, 1.0),
            input("flash", "ストロボの間隔", "ms", 160.0, 40.0, 300.0),
        ],
        duration: Some(3.0),
        view: View::new([0.0, 1.3, 0.45], [0.0, 0.0, 0.0], 40.0, Light::Studio),
        build: flight::ballistic_trail,
    },
    Phenomenon {
        id: "curve_ball",
        label: "回転で曲がる卓球の球（連続写真）",
        group: Group::Matter,
        terms: &["PH-05-051"],
        about: "同じ速さと向きで打った二つの球を等しい時間ごとに写す。回さない橙の球は台を越え、前に回る白い球は回転で下へ押されて台に落ちる（マグヌス効果）。抵抗係数 0.5 と、揚力係数を回転の速さの比で表す式は野球の球の測定から（unverified）。回転は飛ぶ間に変わらないとする。弾んだ後は写さない",
        inputs: &[
            input("speed", "打ち出す速さ", "m/s", 11.0, 4.0, 25.0),
            input("angle", "打ち出す角度", "°", 6.0, -10.0, 30.0),
            input("spin", "白い球の前回転", "回/s", 60.0, 0.0, 150.0),
            input("flash", "ストロボの回数", "回/s", 60.0, 20.0, 200.0),
        ],
        duration: Some(0.8),
        view: View::new([-0.3, 1.05, 3.4], [-0.3, 0.84, 0.0], 38.0, Light::Studio),
        build: flight::curve_ball,
    },
    Phenomenon {
        id: "brake_disc",
        label: "強いブレーキで赤く光るディスク",
        group: Group::Matter,
        terms: &["PH-25-009"],
        about: "1400 kg の車が 1.2 g で減速するとき、前の一枚が受け持つ仕事を摩擦の熱としてこすれる面に入れる。熱はパッドより鉄に多く入り（熱浸透率の比）、外ほど速くこすれるので外ほど熱い。面の温度は板の厚さ方向の熱伝導と、放射と空気で冷える分から解き、その温度の熱放射で光る。車とディスクの値は代表値（unverified）",
        inputs: &[
            input("from", "ブレーキ前の速さ", "km/h", 250.0, 100.0, 330.0),
            input("decel", "減速度", "g", 1.2, 0.3, 1.6),
            input(
                "before",
                "ブレーキ前のディスクの温度",
                "°C",
                350.0,
                20.0,
                600.0,
            ),
        ],
        duration: Some(8.0),
        view: View::new([0.3, 0.42, 0.8], [0.0, 0.31, 0.0], 32.0, Light::Dark),
        build: rub::brake_disc,
    },
    Phenomenon {
        id: "foucault",
        label: "砂を落とす振り子（フーコーの振り子）",
        group: Group::Matter,
        terms: &["PH-03-032"],
        about: "長い振り子のおもりから細い砂が落ち続ける。地球の自転によるコリオリの力で、振れる面は北半球では上から見て時計回りに、一時間に 15° × sin(緯度) だけ回るので、砂の線が扇のように並ぶ。空気で振れは小さくなる（時定数は代表値、unverified）。砂の山の形は落ちた量を流れの幅に広げたもので、崩れは解かない",
        inputs: &[
            input("latitude", "緯度", "°", 35.0, -90.0, 90.0),
            input("length", "糸の長さ", "m", 2.0, 0.5, 20.0),
            input("swing", "初めの振れ", "cm", 22.0, 5.0, 28.0),
            input("flow", "砂の流れ", "g/s", 0.03, 0.005, 0.5),
        ],
        duration: Some(7200.0),
        view: View::new(
            [0.0, 0.75, 0.55],
            [0.0, 0.02, -0.02],
            42.0,
            Light::Day(25.0, 200.0),
        ),
        build: sand::foucault,
    },
    Phenomenon {
        id: "water_rocket",
        label: "水を噴いて飛び上がるペットボトルのロケット",
        group: Group::Matter,
        terms: &["PH-03-044", "PH-03-045"],
        about: "空気を押し込んだ 2 L のボトルが、口から水を噴いて真上に飛ぶ。水が出るほど軽くなる（質量の変わる物の運動方程式）。水の速さはボトルの中の圧力と水の重さ（加速中は重く感じる）からベルヌーイの式で求め、空気は熱を出入りさせずに膨らむ。水がなくなると残りの空気が噴き出す。噴いた水は出たときの速さで投げ出され、その後は落ちるだけとし、粒への分かれ方と空気の抵抗は解かない。ボトルの重さ、口の太さ、抵抗係数は代表値（unverified）。PET の屈折率はガラスの値で代える",
        inputs: &[
            input("water", "水の量", "L", 0.7, 0.1, 1.5),
            input("pressure", "空気の圧力（ゲージ）", "bar", 4.0, 1.0, 7.0),
        ],
        duration: Some(0.2),
        view: View::new(
            [0.9, 0.35, 1.6],
            [0.0, 0.55, 0.0],
            34.0,
            Light::Day(40.0, 120.0),
        ),
        build: push::water_rocket,
    },
    Phenomenon {
        id: "spin_faster",
        label: "おもりを引き寄せると速く回る回転台",
        group: Group::Matter,
        terms: &["PH-03-051", "PH-03-038"],
        about: "軸受けで回る棒に二つの鋼のおもり。回っている途中で糸を引いておもりを軸に寄せると、慣性モーメントが小さくなり、角運動量を保って速く回る。軸受けの摩擦と糸を引く手は入れない。棒とおもりの慣性モーメントは形と密度から求める",
        inputs: &[
            input("spin", "初めの回転数", "回/s", 0.5, 0.1, 2.0),
            input("out", "初めのおもりの位置", "cm", 25.0, 10.0, 28.0),
            input("in", "引き寄せた位置", "cm", 5.0, 3.0, 25.0),
            input("pull", "引き寄せる時間", "s", 1.0, 0.2, 3.0),
        ],
        duration: Some(4.0),
        view: View::new(
            [0.3, 0.55, 0.8],
            [0.0, 0.17, 0.0],
            34.0,
            Light::Day(40.0, 120.0),
        ),
        build: turn::spin_faster,
    },
    Phenomenon {
        id: "gear_train",
        label: "おもりで回る歯車とはずみ車",
        group: Group::Matter,
        terms: &["PH-03-039", "PH-03-038"],
        about: "糸の張力のトルクが太鼓を回し、60 枚歯の歯車が 15 枚歯の歯車とはずみ車を 4 倍の速さで回す。はずみ車の慣性モーメントは歯車の比の 2 乗で効くので、おもりはゆっくり落ちる。歯はインボリュート（圧力角 20°、モジュール 2 mm）。摩擦と歯のすき間は入れない",
        inputs: &[
            input("weight", "おもりの重さ", "kg", 0.2, 0.05, 1.0),
            input("flywheel", "はずみ車の半径", "cm", 4.5, 2.0, 6.0),
        ],
        duration: Some(6.0),
        view: View::new(
            [0.35, 0.42, 0.75],
            [0.0, 0.3, 0.0],
            34.0,
            Light::Day(40.0, 120.0),
        ),
        build: turn::gear_train,
    },
    Phenomenon {
        id: "rock_on_slope",
        label: "ゆっくり傾けた板の上で滑り出す石",
        group: Group::Matter,
        terms: &["PH-03-025", "PH-03-026"],
        about: "板を少しずつ傾ける。石は静止摩擦で止まっていて、tan θ が静止摩擦係数を超えたときに滑り出し、動摩擦で決まる加速度で滑り下りる。動摩擦は静止摩擦より小さいので、一度動くと止まらない。摩擦係数は石と木の代表値（unverified）。石の面の凹凸は乱数",
        inputs: &[
            input("static", "静止摩擦係数", "1", 0.6, 0.2, 1.0),
            input("kinetic", "動摩擦係数", "1", 0.45, 0.1, 0.9),
            input("rate", "傾ける速さ", "°/s", 1.0, 0.2, 5.0),
        ],
        duration: Some(40.0),
        view: View::new(
            [0.2, 0.35, 0.95],
            [0.0, 0.12, 0.0],
            32.0,
            Light::Day(40.0, 120.0),
        ),
        build: slide::rock_on_slope,
    },
];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[
    ("coupled_pendulums", Setting::Place("room")),
    ("driven_springs", Setting::Place("room")),
    ("parametric", Setting::Place("room")),
    ("rotating_bucket", Setting::Place("room")),
    ("spinning_top", Setting::Place("room")),
    ("race_down_ramp", Setting::Ground("concrete")),
    ("ballistic_trail", Setting::Place("room")),
    ("foucault", Setting::Ground("concrete")),
    ("water_rocket", Setting::Place("meadow")),
    ("spin_faster", Setting::Place("room")),
    ("gear_train", Setting::Place("room")),
    ("rock_on_slope", Setting::Place("room")),
];

#[cfg(test)]
mod tests;
