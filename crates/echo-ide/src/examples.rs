//! Programs to start from. Each one puts together blocks of the table; none has code of its own.

use crate::blocks;
use crate::program::{Block, Function, Lit, Param, Place, Project};

/// Program to start from.
pub struct Example {
    /// Name.
    pub name: &'static str,
    /// What it shows.
    pub about: &'static str,
    /// Makes it.
    pub build: fn() -> Project,
}

/// All of them.
pub const ALL: &[Example] = &[
    Example {
        name: "木と焚き火",
        about: "林の空き地に木を置き、そばで火をたく。スペースキーで火を強くする",
        build: tree_and_fire,
    },
    Example {
        name: "水とガラス",
        about: "透明な物に素材を付けて、窓辺の机に並べる",
        build: water_and_glass,
    },
    Example {
        name: "積み木くずし",
        about: "くり返しで積み木を積み、クリックで玉をぶつける（物理）",
        build: blocks_and_ball,
    },
    Example {
        name: "振り子の列",
        about: "長さの違う振り子を、ひもでつないで揺らす（物理）",
        build: pendulums,
    },
    Example {
        name: "月と地球で跳ねる玉",
        about: "重力を変えて、同じ玉を落とす（もしもの世界）",
        build: moon,
    },
    Example {
        name: "玉ころがし",
        about: "矢印キーで玉を押して、輪を集める（変数・リスト・判定）",
        build: game,
    },
    Example {
        name: "らせんの明かり",
        about: "三角関数で小さな明かりを並べ、暗い部屋で光らせる",
        build: spiral,
    },
    Example {
        name: "枝分かれ",
        about: "自分を呼ぶ関数で、枝を伸ばす",
        build: branches,
    },
    Example {
        name: "炎を比べる写真",
        about: "ろうそくの「すす」を変えて並べ、写真を撮って保存する",
        build: candles,
    },
    Example {
        name: "氷水と温度計",
        about: "echo の現象を一つ置き、見本の眺めで見る。一覧のどの現象でも同じ",
        build: one_phenomenon,
    },
];

/// Value for a slot.
enum V {
    Lit(Lit),
    Block(Block),
}

impl From<f64> for V {
    fn from(x: f64) -> Self {
        Self::Lit(Lit::Num(x))
    }
}

impl From<&str> for V {
    fn from(x: &str) -> Self {
        Self::Lit(Lit::Text(x.into()))
    }
}

impl From<Block> for V {
    fn from(x: Block) -> Self {
        Self::Block(x)
    }
}

/// Block with values for its first slots; the others keep their defaults.
fn fill<const N: usize>(p: &Project, op: &str, values: [V; N]) -> Block {
    let mut b = p.fresh(op).unwrap_or_else(|| panic!("no block `{op}`"));
    let form = blocks::form(p, op).expect("the block is known");
    let keys: Vec<String> = blocks::slots(&form.pieces).map(|s| s.0.into()).collect();
    assert!(N <= keys.len(), "too many values for `{op}`");
    for (key, v) in keys.into_iter().zip(values) {
        let slot = b.slots.get_mut(&key).expect("a new block has all slots");
        match v {
            V::Lit(l) => slot.lit = l,
            V::Block(x) => slot.block = Some(Box::new(x)),
        }
    }
    b
}

fn inside(mut b: Block, key: &str, list: Vec<Block>) -> Block {
    b.bodies.insert(key.into(), list);
    b
}

/// Shorthand for one project: `b!("op", values..; [blocks], [blocks])`.
macro_rules! writer {
    ($d:tt $p:ident $b:ident) => {
        macro_rules! $b {
            ($d op:expr $d (, $d v:expr)*) => { fill(&$p, $d op, [$d (V::from($d v)),*]) };
            ($d op:expr $d (, $d v:expr)* ; $d key:literal => [$d ($d x:expr),* $d (,)?]) => {
                inside(fill(&$p, $d op, [$d (V::from($d v)),*]), $d key, vec![$d ($d x),*])
            };
        }
    };
}

fn stack(p: &mut Project, list: Vec<Block>) {
    let n = p.sheets[0].stacks.len() as f32;
    let list = p.renumbered(&list);
    p.put(list, &Place::Loose(0, [40.0 + 640.0 * n, 40.0]));
}

fn vars(variables: &[&str], lists: &[&str]) -> Project {
    let own = |l: &[&str]| l.iter().map(|s| (*s).to_string()).collect();
    Project {
        variables: own(variables),
        lists: own(lists),
        ..Project::default()
    }
}

fn tree_and_fire() -> Project {
    let mut p = Project::default();
    writer!($ p b);
    let list = vec![
        b!("on_run"),
        b!(
            "note",
            "林の空き地に木を置いて、そばで火をたく。名前を変えれば、何でも同じように置ける"
        ),
        b!("sky_sun", 14.0, 200.0),
        b!("put_place", "woods"),
        b!("ph_set", "背景", "clearing", 6.0),
        b!("put_phenomenon", "tree", "木", 0.0, 0.0, 0.0),
        b!("ph_set", "木", "height", 7.0),
        b!("ph_set", "木", "leaves", 40000.0),
        b!("cam_to", 2.6, 1.3, 6.0),
        b!("cam_look", 0.6, 1.25, 0.0),
        b!("cam_lens", 28.0),
        b!("wait", 1.0),
        b!("put_phenomenon", "campfire", "火", 1.3, 0.0, 2.2),
        b!("ph_set", "火", "radius", 0.28),
        b!("ph_play", "火", 0.5, "loop"),
        b!("caption", "スペースキーで火が強くなる"),
    ];
    let more = vec![
        b!("on_key", "space"),
        b!(
            "ph_set",
            "火",
            "supply",
            b!("arith", b!("ph_get", "火", "supply"), "add", 0.5)
        ),
        b!(
            "say",
            b!("join", "火力の倍率 ", b!("ph_get", "火", "supply"))
        ),
    ];
    stack(&mut p, list);
    stack(&mut p, more);
    p
}

fn water_and_glass() -> Project {
    let mut p = Project::default();
    writer!($ p b);
    let list = vec![
        b!("on_run"),
        b!("sky_sun", 28.0, 190.0),
        b!("put_place", "room"),
        b!(
            "note",
            "窓のある部屋の机に、ガラスの玉、色ガラス、水を閉じこめた箱、氷を並べる"
        ),
        b!(
            "put_shape",
            "ball",
            "ガラス玉",
            -0.13,
            0.04,
            0.05,
            0.08,
            0.08,
            0.08
        ),
        b!("mat_clear", "ガラス玉", "N-BK7", 0.0),
        b!(
            "put_shape",
            "cylinder",
            "色ガラス",
            -0.02,
            0.06,
            -0.07,
            0.05,
            0.12,
            0.05
        ),
        b!("mat_clear", "色ガラス", "fused_silica", 0.0),
        b!("mat_tint", "色ガラス", 0.03, "#2f8fd0"),
        b!(
            "put_shape",
            "box",
            "ガラスの箱",
            0.12,
            0.045,
            -0.01,
            0.1,
            0.09,
            0.07
        ),
        b!("mat_clear", "ガラスの箱", "N-BK7", 0.0),
        b!(
            "put_shape",
            "box",
            "水",
            0.12,
            0.04,
            -0.01,
            0.09,
            0.07,
            0.06
        ),
        b!("mat_clear", "水", "water", 0.0),
        b!("turn_by", "ガラスの箱", "y", -20.0),
        b!("turn_by", "水", "y", -20.0),
        b!(
            "put_shape",
            "box",
            "氷",
            0.02,
            0.015,
            0.09,
            0.035,
            0.03,
            0.035
        ),
        b!("mat_clear", "氷", "ice", 0.15),
        b!("turn_by", "氷", "y", 25.0),
        b!("cam_to", 0.3, 0.24, 0.62),
        b!("cam_look", 0.0, 0.045, 0.0),
        b!("cam_f", 8.0),
        b!("forever"; "body" => [b!("cam_orbit", 0.3)]),
    ];
    stack(&mut p, list);
    p
}

fn blocks_and_ball() -> Project {
    let mut p = vars(&["段", "列", "名前", "数"], &[]);
    writer!($ p b);
    let var = |n: &str| b!("var", n);
    let row = b!(
        "arith",
        b!("arith", var("列"), "mul", 0.42),
        "add",
        b!("arith", b!("arith", var("段"), "rem", 2.0), "mul", 0.15)
    );
    let brick = vec![
        b!("var_add", "数", 1.0),
        b!("var_set", "名前", b!("join", "積み木", var("数"))),
        b!(
            "put_shape",
            "box",
            var("名前"),
            b!("arith", row, "sub", 1.4),
            b!("arith", b!("arith", var("段"), "mul", 0.2), "sub", 0.1),
            0.0,
            0.4,
            0.2,
            0.2
        ),
        b!("if_else", b!("compare", b!("arith", var("数"), "rem", 2.0), "eq", 0.0);
            "then" => [b!("mat_finish", var("名前"), "oak")]),
        b!("phys_on", var("名前"), 11.0),
        b!("phys_surface", var("名前"), 0.1, 0.6, 0.5),
    ];
    let mut brick = brick;
    brick[3] = inside(
        brick[3].clone(),
        "else",
        vec![b!("mat_finish", var("名前"), "pine")],
    );
    let list = vec![
        b!("on_run"),
        b!("sky_sun", 32.0, 60.0),
        b!("put_place", "road"),
        b!("cam_to", 0.9, 1.6, 7.4),
        b!("cam_look", -0.2, 0.6, 0.0),
        b!("var_set", "数", 0.0),
        inside(
            b!("count", "段", 1.0, 6.0, 1.0),
            "body",
            vec![inside(b!("count", "列", 1.0, 5.0, 1.0), "body", brick)],
        ),
        b!("put_shape", "ball", "玉", -1.2, 0.25, 2.6, 0.5, 0.5, 0.5),
        b!("mat_metal", "玉", "Fe", 0.25),
        b!("note", "鉄の玉の重さは、大きさから決まる約 515 kg"),
        b!("phys_on", "玉", 515.0),
        b!("caption", "玉をクリックすると飛んでいく"),
    ];
    let go = vec![
        b!("on_click", "玉"),
        b!("velocity", "玉", 4.0, 2.4, -9.0),
        b!("caption", ""),
    ];
    stack(&mut p, list);
    stack(&mut p, go);
    p
}

fn pendulums() -> Project {
    let mut p = vars(&["i", "x"], &[]);
    writer!($ p b);
    let var = |n: &str| b!("var", n);
    let name = |t: &str| b!("join", t, b!("var", "i"));
    // The longer ones swing slower: n + 6 swings while the first one makes 7.
    let length = || {
        b!(
            "remap",
            b!(
                "arith",
                1.0,
                "div",
                b!(
                    "arith",
                    b!("arith", b!("var", "i"), "add", 11.0),
                    "pow",
                    2.0
                )
            ),
            0.0,
            1.0,
            0.0,
            30.0
        )
    };
    let one = vec![
        b!(
            "var_set",
            "x",
            b!("arith", b!("arith", var("i"), "sub", 5.0), "mul", 0.033)
        ),
        b!(
            "put_shape",
            "ball",
            name("留め"),
            var("x"),
            0.25,
            0.0,
            0.004,
            0.004,
            0.004
        ),
        b!("phys_fixed", name("留め")),
        b!(
            "put_shape",
            "ball",
            name("玉"),
            var("x"),
            b!(
                "arith",
                0.25,
                "sub",
                b!("arith", length(), "mul", b!("math", "cos", 25.0))
            ),
            b!("arith", length(), "mul", b!("math", "sin", 25.0)),
            0.022,
            0.022,
            0.022
        ),
        b!("mat_metal", name("玉"), "Cu", 0.12),
        b!("phys_on", name("玉"), 0.05),
        b!("rope", name("玉"), name("留め"), length()),
    ];
    let list = vec![
        b!("on_run"),
        b!("sky_sun", 28.0, 190.0),
        b!("put_place", "room"),
        b!("cam_to", 0.42, 0.26, 0.72),
        b!("cam_look", 0.0, 0.13, 0.0),
        b!("cam_lens", 50.0),
        b!("cam_f", 5.6),
        b!("put_shape", "box", "梁", 0.0, 0.258, 0.0, 0.36, 0.014, 0.02),
        b!("mat_finish", "梁", "walnut"),
        b!(
            "put_shape",
            "box",
            "左の柱",
            -0.173,
            0.1255,
            0.0,
            0.014,
            0.251,
            0.02
        ),
        b!("mat_finish", "左の柱", "walnut"),
        b!(
            "put_shape",
            "box",
            "右の柱",
            0.173,
            0.1255,
            0.0,
            0.014,
            0.251,
            0.02
        ),
        b!("mat_finish", "右の柱", "walnut"),
        inside(b!("count", "i", 1.0, 9.0, 1.0), "body", one),
    ];
    stack(&mut p, list);
    p
}

fn moon() -> Project {
    let mut p = vars(&["跳ねた回数"], &[]);
    writer!($ p b);
    let list = vec![
        b!("on_run"),
        b!("sky_space", 25.0, 130.0),
        b!("ground_off"),
        b!(
            "note",
            "一辺 100 m の月面を、たいらな所が高さ 0 になるようにずらして置く"
        ),
        b!("put_phenomenon", "craters", "月面", 15.0, -2.16, -36.0),
        b!("ph_set", "月面", "size", 0.1),
        b!("cam_to", 0.0, 1.6, 6.5),
        b!("cam_look", 0.0, 1.4, 0.0),
        b!("cam_auto", -1.5),
        b!("world_set", "env.planet.surface_gravity", 1.62),
        b!("send", "落とす"),
        b!(
            "caption",
            "いまは月。E キーで地球、M キーで月の重力にして落とし直す"
        ),
    ];
    let drop = vec![
        b!("on_signal", "落とす"),
        b!("var_set", "跳ねた回数", 0.0),
        b!("put_shape", "ball", "玉", 0.0, 3.0, 0.0, 0.5, 0.5, 0.5),
        b!("mat_color", "玉", "#e2572b"),
        b!("phys_on", "玉", 0.5),
        b!("phys_surface", "玉", 0.85, 0.6, 0.5),
    ];
    let earth = vec![
        b!("on_key", "e"),
        b!("world_real"),
        b!(
            "caption",
            b!(
                "join",
                "地球の重力 ",
                b!("world_get", "env.planet.surface_gravity")
            )
        ),
        b!("send", "落とす"),
    ];
    let moon = vec![
        b!("on_key", "m"),
        b!("world_set", "env.planet.surface_gravity", 1.62),
        b!(
            "caption",
            b!(
                "join",
                "月の重力 ",
                b!("world_get", "env.planet.surface_gravity")
            )
        ),
        b!("send", "落とす"),
    ];
    let hit = vec![
        b!("on_hit", "玉", "地面"),
        b!("var_add", "跳ねた回数", 1.0),
        b!("say", b!("join", b!("var", "跳ねた回数"), " 回目")),
    ];
    for s in [list, drop, earth, moon, hit] {
        stack(&mut p, s);
    }
    p
}

fn game() -> Project {
    let mut p = vars(&["点", "i", "印"], &["残り"]);
    writer!($ p b);
    let var = |n: &str| b!("var", n);
    let place = |lo: f64, hi: f64| b!("random", lo, hi);
    let start = vec![
        b!("on_run"),
        b!("sky_sun", 30.0, 210.0),
        b!("put_place", "road"),
        b!("var_set", "点", 0.0),
        b!("list_clear", "残り"),
        b!("put_shape", "ball", "玉", 0.0, 0.25, 0.0, 0.5, 0.5, 0.5),
        b!("mat_finish", "玉", "oak"),
        b!("phys_on", "玉", 2.0),
        b!("phys_surface", "玉", 0.4, 0.8, 0.7),
        inside(
            b!("count", "i", 1.0, 6.0, 1.0),
            "body",
            vec![
                b!("var_set", "印", b!("join", "印", var("i"))),
                b!(
                    "put_shape",
                    "torus",
                    var("印"),
                    place(-4.0, 4.0),
                    0.4,
                    place(-2.5, 2.5),
                    0.5,
                    0.12,
                    0.5
                ),
                b!("turn_by", var("印"), "x", 90.0),
                b!("mat_metal", var("印"), "Au", 0.3),
                b!("list_add", "残り", var("印")),
            ],
        ),
        b!("cam_to", 0.0, 2.2, 7.0),
        b!("cam_follow", "玉"),
        b!("caption", "矢印キーで玉を転がして、金の輪を集める"),
    ];
    let key = |k: &str, x: f64, z: f64| {
        inside(
            b!("if", b!("key_down", k)),
            "then",
            vec![b!("push", "玉", x, 0.0, z)],
        )
    };
    let steer = vec![
        b!("on_run"),
        inside(
            b!("forever"),
            "body",
            vec![inside(
                b!("if", b!("exists", "玉")),
                "then",
                vec![
                    key("left", -0.35, 0.0),
                    key("right", 0.35, 0.0),
                    key("up", 0.0, -0.35),
                    key("down", 0.0, 0.35),
                ],
            )],
        ),
    ];
    let near = b!("compare", b!("distance", "玉", var("印")), "lt", 0.6);
    let collect = vec![
        b!("on_run"),
        b!("next_frame"),
        inside(
            b!("forever"),
            "body",
            vec![inside(
                b!("each", "残り", "印"),
                "body",
                vec![
                    b!("turn_by", var("印"), "y", 4.0),
                    inside(
                        b!("if", near),
                        "then",
                        vec![
                            b!("remove", var("印")),
                            b!("list_remove", "残り", b!("list_find", "残り", var("印"))),
                            b!("var_add", "点", 1.0),
                            b!("caption", b!("join", b!("var", "点"), " 個")),
                        ],
                    ),
                ],
            )],
        ),
    ];
    let won = vec![
        b!("on_when", b!("compare", var("点"), "eq", 6.0)),
        b!(
            "caption",
            b!(
                "join",
                b!("join", "全部集めた！ ", b!("round", b!("time"), 1.0)),
                " 秒"
            )
        ),
    ];
    for s in [start, steer, collect, won] {
        stack(&mut p, s);
    }
    p
}

fn spiral() -> Project {
    let mut p = vars(&["i", "角"], &[]);
    writer!($ p b);
    let var = |n: &str| b!("var", n);
    let round = |f: &str| {
        b!(
            "arith",
            b!("math", f, b!("var", "角")),
            "mul",
            b!("remap", b!("var", "i"), 1.0, 24.0, 0.17, 0.05)
        )
    };
    let list = vec![
        b!("on_run"),
        b!("sky_black"),
        b!("put_place", "room"),
        b!("cam_to", 0.1, 0.34, 0.95),
        b!("cam_look", 0.0, 0.13, 0.0),
        inside(
            b!("count", "i", 1.0, 24.0, 1.0),
            "body",
            vec![
                b!("var_set", "角", b!("arith", var("i"), "mul", 40.0)),
                b!(
                    "put_lamp",
                    "ball",
                    b!("join", "明かり", var("i")),
                    round("cos"),
                    b!("arith", var("i"), "mul", 0.0115),
                    round("sin"),
                    2.0,
                    b!("remap", var("i"), 1.0, 24.0, 1800.0, 9000.0),
                    0.008
                ),
                b!("wait", 0.1),
            ],
        ),
        b!("put_shape", "ball", "玉", 0.0, 0.045, 0.0, 0.09, 0.09, 0.09),
        b!("mat_metal", "玉", "Ag", 0.08),
    ];
    stack(&mut p, list);
    p
}

fn branches() -> Project {
    let mut p = vars(&["数", "葉"], &[]);
    let names = ["x", "y", "傾き", "長さ", "段"];
    p.functions.push(Function {
        id: "branch".into(),
        name: "枝を伸ばす".into(),
        params: names
            .iter()
            .enumerate()
            .map(|(i, n)| Param {
                key: format!("p{i}"),
                name: (*n).into(),
            })
            .collect(),
        returns: false,
    });
    writer!($ p b);
    let arg = |i: usize| b!(&format!("param:branch:p{i}"));
    let name = || b!("join", "枝", b!("var", "数"));
    let leaf = || b!("join", "葉", b!("var", "葉"));
    // Where the branch ends (k = 1) or has its middle (k = 0.5).
    let along = |axis: usize, k: f64| {
        let f = if axis == 0 { "sin" } else { "cos" };
        let way = b!(
            "arith",
            b!("arith", arg(3), "mul", k),
            "mul",
            b!("math", f, arg(2))
        );
        b!("arith", arg(axis), "add", way)
    };
    let next = |turn: f64, k: f64| {
        b!(
            "call:branch",
            along(0, 1.0),
            along(1, 1.0),
            b!(
                "arith",
                b!("arith", arg(2), "add", turn),
                "add",
                b!("random", -8.0, 8.0)
            ),
            b!("arith", arg(3), "mul", k),
            b!("arith", arg(4), "sub", 1.0)
        )
    };
    let thick = || b!("arith", arg(3), "mul", 0.11);
    let body = vec![
        b!("define:branch"),
        inside(
            b!("if", b!("compare", arg(4), "lt", 1.0)),
            "then",
            vec![b!("return", 0.0)],
        ),
        b!("var_add", "数", 1.0),
        b!(
            "put_shape",
            "capsule",
            name(),
            along(0, 0.5),
            along(1, 0.5),
            0.0,
            thick(),
            b!("arith", arg(3), "mul", 1.1),
            thick()
        ),
        b!("turn_to", name(), 0.0, 0.0, b!("math", "neg", arg(2))),
        b!("mat_finish", name(), "bark"),
        inside(
            b!("if", b!("compare", arg(4), "eq", 1.0)),
            "then",
            vec![inside(
                b!("repeat", 9.0),
                "body",
                vec![
                    b!("var_add", "葉", 1.0),
                    b!(
                        "put_shape",
                        "ball",
                        leaf(),
                        b!("arith", along(0, 0.8), "add", b!("random", -0.2, 0.2)),
                        b!("arith", along(1, 0.8), "add", b!("random", -0.2, 0.2)),
                        b!("random", -0.2, 0.2),
                        0.09,
                        0.003,
                        0.12
                    ),
                    b!(
                        "turn_to",
                        leaf(),
                        b!("random", 0.0, 50.0),
                        b!("random", 0.0, 360.0),
                        0.0
                    ),
                    b!("mat_surface", leaf(), "leaf_maple"),
                ],
            )],
        ),
        b!("next_frame"),
        next(-28.0, 0.76),
        next(26.0, 0.72),
    ];
    let list = vec![
        b!("on_run"),
        b!("sky_sun", 30.0, 60.0),
        b!("put_place", "meadow"),
        b!("ph_set", "背景", "clearing", 0.8),
        b!("cam_to", 0.6, 1.5, 7.5),
        b!("cam_look", 0.0, 2.1, 0.0),
        b!("var_set", "数", 0.0),
        b!("var_set", "葉", 0.0),
        b!("call:branch", 0.0, 0.0, 0.0, 1.1, 6.0),
        b!("say", b!("join", b!("var", "数"), " 本の枝")),
    ];
    stack(&mut p, list);
    stack(&mut p, body);
    p
}

fn candles() -> Project {
    let mut p = vars(&["量", "名前", "x"], &["すすの量"]);
    writer!($ p b);
    let var = |n: &str| b!("var", n);
    let list = vec![
        b!("on_run"),
        b!("sky_black"),
        b!("put_place", "room"),
        b!("list_split", "すすの量", "0,0.5,1,3", ","),
        b!("var_set", "x", -0.075),
        inside(
            b!("each", "すすの量", "量"),
            "body",
            vec![
                b!("var_set", "名前", b!("join", "ろうそく", var("量"))),
                b!("put_phenomenon", "candle", var("名前"), var("x"), 0.0, 0.0),
                b!("ph_set", var("名前"), "soot", var("量")),
                b!("var_add", "x", 0.05),
            ],
        ),
        b!("cam_to", 0.0, 0.14, 0.62),
        b!("cam_look", 0.0, 0.09, 0.0),
        b!("cam_lens", 70.0),
        b!("cam_f", 11.0),
        b!("photo", "炎を比べる", 128.0),
        b!("say", "写真を保存した"),
    ];
    stack(&mut p, list);
    p
}

fn one_phenomenon() -> Project {
    let mut p = Project::default();
    writer!($ p b);
    let list = vec![
        b!("on_run"),
        b!(
            "note",
            "「氷水と温度計」を、焼入れ、ガスこんろ、雲、結晶などに選び直せる"
        ),
        b!("put_phenomenon", "ice_water", "氷水", 0.0, 0.0, 0.0),
        b!("ph_view", "氷水"),
    ];
    stack(&mut p, list);
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::{Input, Machine};

    /// The programs compile, survive a file and run for some seconds without a problem.
    #[test]
    fn examples_run() {
        for e in ALL {
            let p = (e.build)();
            let back = Project::from_text(&p.to_text()).unwrap();
            assert_eq!(back, p, "{}", e.name);
            let mut m = Machine::new(&p, None);
            assert!(m.code_len() > 5);
            for f in 0..150 {
                let mut input = Input::default();
                if f == 60 {
                    input.pressed = vec!["space".into(), "e".into()];
                    input.clicked = vec!["玉".into()];
                }
                if f > 60 {
                    input.held.insert("right".into());
                }
                m.tick(input);
                m.shots.clear();
                assert_eq!(m.problems, [], "{}", e.name);
            }
            m.stage.document().check().unwrap();
        }
    }

    #[test]
    fn the_wall_falls_only_after_the_hit() {
        let p = blocks_and_ball();
        let mut m = Machine::new(&p, None);
        let high = |m: &Machine| {
            let l = m.stage.list();
            l.iter()
                .filter(|t| t.0.starts_with("積み木") && t.2.y > 0.95)
                .count()
        };
        for _ in 0..90 {
            m.tick(Input::default());
        }
        assert_eq!(high(&m), 5);
        m.tick(Input {
            clicked: vec!["玉".into()],
            ..Input::default()
        });
        for _ in 0..90 {
            m.tick(Input::default());
        }
        assert!(high(&m) < 3, "{}", high(&m));
    }
}
