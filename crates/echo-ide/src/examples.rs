//! Programs to start from. Each one puts together blocks of the table; none has code of its own, and nothing
//! in them comes from a list of ready things: shapes, materials, gases and skies are formulas.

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
        name: "河原の石",
        about: "球の式を乱れでくずして、一つずつ違う石を作る（式と形）",
        build: stones,
    },
    Example {
        name: "色ガラスの鉢",
        about: "回した形を式で作り、波長ごとの吸収で色を付ける（透明な素材）",
        build: bowl,
    },
    Example {
        name: "積み木くずし",
        about: "木目を式で作り、くり返しで積み木を積んで、クリックで玉をぶつける（物理）",
        build: bricks,
    },
    Example {
        name: "振り子の列",
        about: "長さの違う振り子を、ひもでつないで揺らす（物理と計算）",
        build: pendulums,
    },
    Example {
        name: "ろうそく",
        about: "すすの量と温度の式から炎を作り、蝋の中で光を散らす（気体）",
        build: candle,
    },
    Example {
        name: "枝分かれする木",
        about: "自分を呼ぶ関数で枝を伸ばし、点と三角形から葉と草を作る（関数とリスト）",
        build: tree,
    },
    Example {
        name: "シャボン玉",
        about: "膜の厚さを式で決めると、干渉の色が出る（薄い膜）",
        build: bubbles,
    },
    Example {
        name: "壺に育つ模様",
        about: "反応と拡散の方程式を格子の上で解き、その答えを壺の模様にする（格子）",
        build: vase,
    },
    Example {
        name: "雲",
        about: "大きさの違う乱れを重ねて、晴れた空に雲を浮かべる（気体と空）",
        build: cloud,
    },
    Example {
        name: "月面の玉ころがし",
        about: "自分の空とクレーターの式、弱い重力。矢印キーで玉を転がして輪を集める（ゲーム）",
        build: moon,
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
            V::Lit(l) => *slot = l.into(),
            V::Block(x) => slot.block = Some(Box::new(x)),
        }
    }
    b
}

fn inside(mut b: Block, key: &str, list: Vec<Block>) -> Block {
    b.bodies.insert(key.into(), list);
    b
}

/// Shorthand for one project: `b!("op", values..; "body" => [blocks])`.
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

/// Puts a stack to the right of the others. What runs first stands left of the functions, where the window
/// opens.
fn stack(p: &mut Project, list: Vec<Block>) {
    let runs = |b: Option<&Block>| b.is_some_and(|b| b.op == "on_run");
    let stacks = &mut p.sheets[0].stacks;
    let mut n = stacks.len();
    if runs(list.first()) {
        n = stacks.iter().filter(|s| runs(s.blocks.first())).count();
    }
    let x = 40.0 + 760.0 * n as f32;
    for s in stacks.iter_mut().filter(|s| s.at[0] >= x) {
        s.at[0] += 760.0;
    }
    let mut list = list;
    let head = list.first().and_then(|b| b.op.strip_prefix("define:"));
    let inside = head.map(String::from);
    p.settled(&mut list, inside.as_deref(), &mut 1);
    let list = p.renumbered(&list);
    p.put(list, &Place::Loose(0, [x, 40.0]));
}

fn vars(variables: &[&str], lists: &[&str]) -> Project {
    let own = |l: &[&str]| l.iter().map(|s| (*s).to_string()).collect();
    Project {
        variables: own(variables),
        lists: own(lists),
        ..Project::default()
    }
}

/// Function without steps; the name of its head is `define:<name>`.
fn function(p: &mut Project, name: &str, params: &[&str], returns: bool) {
    let params = params.iter().map(|n| Param {
        key: (*n).into(),
        name: (*n).into(),
    });
    p.functions.push(Function {
        id: name.into(),
        name: name.into(),
        params: params.collect(),
        returns,
    });
}

/// Function that is one formula.
fn formula(p: &mut Project, name: &str, params: &[&str], text: &str) {
    function(p, name, params, true);
    let give = fill(p, "return", [V::from(fill(p, "field", [V::from(text)]))]);
    let head = fill(p, &format!("define:{name}"), []);
    stack(p, vec![head, give]);
}

/// Several sizes of noise on top of each other, each half as large and half as strong.
fn rough(p: &mut Project) {
    formula(
        p,
        "乱れ",
        &["大きさ", "種"],
        "noise(x/大きさ,y/大きさ,z/大きさ,種)+noise(x/(大きさ/2),y/(大きさ/2),z/(大きさ/2),種+1)/2\
         +noise(x/(大きさ/4),y/(大きさ/4),z/(大きさ/4),種+2)/4+noise(x/(大きさ/8),y/(大きさ/8),z/(大きさ/8),種+3)/8",
    );
}

/// Board with cut edges, from half its sides.
fn slab(p: &mut Project) {
    formula(
        p,
        "板",
        &["横", "縦", "奥", "面取り"],
        "min(min(横-abs(x),縦-abs(y),奥-abs(z)),\
         min(横+縦-面取り-abs(x)-abs(y),横+奥-面取り-abs(x)-abs(z),縦+奥-面取り-abs(y)-abs(z)))",
    );
}

/// Floor of wooden boards along the first axis.
fn boards(p: &mut Project) {
    formula(
        p,
        "床板",
        &["幅"],
        "木目(x,0.02,mod(z,幅)-幅/2,floor(z/幅))",
    );
}

/// Wood with its grain along the first axis: rings about a line beside the piece, and fibres.
fn wood(p: &mut Project) {
    formula(
        p,
        "年輪",
        &["a", "b", "c", "種"],
        "mod(280*length(b+0.07+0.012*noise(a*1.5,0,0,種), c+0.05+0.012*noise(a*1.5,5,0,種))\
         +0.5*noise(a*2,b*14,c*14,種),1)",
    );
    formula(
        p,
        "木目",
        &["a", "b", "c", "種"],
        "mix(#d0a570,#85562f,0.75*smooth(0,0.85,年輪(a,b,c,種))*smooth(1,0.88,年輪(a,b,c,種))\
         +0.16*noise(a*25,b*700,c*700,種)+0.12)",
    );
}

fn stones() -> Project {
    let mut p = vars(&["i", "大", "平", "名"], &[]);
    rough(&mut p);
    formula(
        &mut p,
        "石",
        &["a", "b", "c", "種"],
        "1-length(a,b,c)+0.3*noise(a*1.1,b*1.1,c*1.1,種)+0.1*noise(a*2.7,b*2.7,c*2.7,種+9)\
         +0.02*noise(a*9,b*9,c*9,種+5)",
    );
    writer!($ p b);
    let one = vec![
        b!("var_set", "名", b!("join", "石", b!("var", "i"))),
        b!("var_set", "大", b!("field", "0.012+0.05*random(0,1)^3")),
        b!("var_set", "平", b!("field", "random(0.45,0.8)")),
        b!(
            "put_solid",
            "大*石(x/大,y/大/平,z/大,i)",
            b!("var", "名"),
            "random(-0.75,0.75)",
            "大*平*0.55",
            "random(-1.1,0.45)",
            "大*2.9",
            "大*2.9",
            "大*2.9",
            40.0
        ),
        b!(
            "turn_to",
            b!("var", "名"),
            "random(-12,12)",
            "random(0,360)",
            "random(-12,12)"
        ),
        b!(
            "mat_matte",
            b!("var", "名"),
            "mix(mix(#a39a8c,#6d7074,random(0,1)),#8d6f58,random(0,0.6))\
             *(0.85+0.18*乱れ(0.011,i)+0.12*(tone(x/0.0011,y/0.0011,z/0.0011,i)-0.5))",
            1.5,
            "random(0.55,0.8)"
        ),
        b!("mat_relief", b!("var", "名"), "0.0004*乱れ(0.0033,i)"),
    ];
    let list = vec![
        b!("on_run"),
        b!("sky_sun", 24.0, 35.0),
        b!("note", "砂。色の粒と、風のあとの凹凸"),
        b!(
            "mat_matte",
            "地面",
            "mix(#b8a283,#8f7a5e,0.5+0.35*乱れ(0.33,1))*(0.75+0.5*tone(x/0.0009,y/0.0009,z/0.0009))",
            1.0,
            1.0
        ),
        b!(
            "mat_relief",
            "地面",
            "0.004*noise(x/0.07,y/0.07,z/0.07)+0.0012*noise(x/0.017,y/0.017,z/0.017)+0.0005*noise(x/0.002,y/0.002,z/0.002)"
        ),
        b!("note", "大きな石。同じ式で、大きさと種だけを変える"),
        b!(
            "put_solid",
            "0.19*石(x/0.21,y/0.13,z/0.17,41)+0.004*noise(x/0.017,y/0.017,z/0.017)",
            "大石",
            0.02,
            0.085,
            -0.02,
            0.66,
            0.5,
            0.56,
            150.0
        ),
        b!(
            "mat_matte",
            "大石",
            "mix(#77736c,#a89c8a,0.5+0.5*at(乱れ(0.11,3),x,y*2.4,z))\
             *(0.7+0.6*tone(x/0.0024,y/0.0024,z/0.0024))*(1-0.55*smooth(0.25,0.1,near(x/0.004,y/0.004,z/0.004,7)))",
            1.5,
            0.65
        ),
        b!(
            "mat_relief",
            "大石",
            "0.0016*乱れ(0.014,2)+0.0003*noise(x/0.0011,y/0.0011,z/0.0011)"
        ),
        inside(b!("count", "i", 1.0, 90.0, 1.0), "body", one),
        b!("cam_to", 0.35, 0.36, 1.15),
        b!("cam_look", 0.02, 0.07, 0.0),
        b!("cam_lens", 50.0),
        b!("cam_f", 5.6),
    ];
    stack(&mut p, list);
    p
}

fn bowl() -> Project {
    let mut p = vars(&["i", "名"], &["色"]);
    wood(&mut p);
    slab(&mut p);
    writer!($ p b);
    let one = vec![
        b!("var_set", "名", b!("join", "玉", b!("var", "i"))),
        b!(
            "put_solid",
            "0.011-length(x,y,z)",
            b!("var", "名"),
            "0.125+0.034*i-0.02*i*i",
            0.011,
            "0.03+0.028*i",
            0.023,
            0.023,
            0.023,
            56.0
        ),
        b!("mat_glass", b!("var", "名"), "1.516+4200/nm^2", 0.0),
        b!("mat_inside", b!("var", "名"), "色[i]", 0.0, 0.0),
    ];
    let list = vec![
        b!("on_run"),
        b!("sky_sun", 26.0, 215.0),
        b!("note", "机の板。木目の式は「木目」という関数"),
        b!(
            "put_solid",
            "板(0.45,0.02,0.3,0.01)",
            "机",
            0.0,
            -0.02,
            0.0,
            0.92,
            0.05,
            0.62,
            48.0
        ),
        b!("mat_matte", "机", "木目(x,y+0.03,z,3)", 1.5, 0.35),
        b!(
            "mat_relief",
            "机",
            "0.00004*noise(x*25,y*700,z*700,3)-0.00003*年輪(x,y+0.03,z,3)"
        ),
        b!("ground_off"),
        b!(
            "note",
            "鉢。中心からの距離が半径に近い所だけを残し、上と下を切って、足を付ける。目が粗いと、光の模様に点々が出る"
        ),
        b!(
            "put_solid",
            "max(min(0.0032-abs(length(x,y,z)-0.085),-0.012-y+0.002*sin(3*angle(x,z))),\
             min(0.0045-abs(y+0.0845),0.034-length(x,z)))",
            "鉢",
            -0.03,
            0.089,
            0.0,
            0.19,
            0.19,
            0.19,
            420.0
        ),
        b!(
            "note",
            "屈折率はコーシーの式、吸収は波長と 1/m の表。コバルトは黄色と橙を吸う"
        ),
        b!("mat_glass", "鉢", "1.52+4200/nm^2", 0.0),
        b!(
            "mat_inside",
            "鉢",
            "60*curve(\"400:0.06,450:0.03,480:0.15,520:0.55,545:0.5,590:1,620:0.8,650:0.95,680:0.4,700:0.15\",nm)",
            0.0,
            0.0
        ),
        b!("note", "リストには式も入れられる。玉ごとに違う吸収を選ぶ"),
        b!("list_clear", "色"),
        b!("list_add", "色", b!("field", "110*smooth(560,480,nm)")),
        b!(
            "list_add",
            "色",
            b!("field", "90*smooth(500,430,nm)+110*smooth(560,640,nm)")
        ),
        b!("list_add", "色", b!("field", "260*smooth(620,570,nm)")),
        inside(b!("count", "i", 1.0, 3.0, 1.0), "body", one),
        b!("cam_to", 0.12, 0.27, 0.52),
        b!("cam_look", 0.03, 0.03, 0.02),
        b!("cam_lens", 60.0),
        b!("cam_f", 11.0),
    ];
    stack(&mut p, list);
    p
}

fn bricks() -> Project {
    let mut p = vars(&["段", "列", "名前", "数"], &[]);
    rough(&mut p);
    wood(&mut p);
    slab(&mut p);
    writer!($ p b);
    let name = || b!("var", "名前");
    let brick = vec![
        b!("var_add", "数", 1.0),
        b!("var_set", "名前", b!("join", "積み木", b!("var", "数"))),
        b!(
            "put_solid",
            "板(0.2,0.1,0.1,0.006)",
            name(),
            "0.42*列+0.15*mod(段,2)-1.4",
            "0.2*段-0.1",
            0.0,
            0.4,
            0.2,
            0.2,
            40.0
        ),
        b!(
            "mat_matte",
            name(),
            "木目(x,y,z,数)*(0.8+0.2*random(0,1))*if(mod(数,2)=0,1,0.62)",
            1.5,
            0.45
        ),
        b!("phys_on", name(), "700*0.4*0.2*0.2"),
        b!("phys_surface", name(), 0.1, 0.6, 0.5),
    ];
    let list = vec![
        b!("on_run"),
        b!("sky_sun", 32.0, 60.0),
        b!("note", "アスファルト。骨材の粒は「散らばった点」"),
        b!(
            "mat_matte",
            "地面",
            "(0.09+0.05*乱れ(1.25,1)+0.13*tone(x/0.008,y/0.008,z/0.008)*smooth(0.55,0.35,near(x/0.008,y/0.008,z/0.008)))\
             *(1+0.1*(nm-550)/150)",
            1.5,
            0.8
        ),
        b!(
            "mat_relief",
            "地面",
            "0.0022*smooth(0.6,0.1,near(x/0.008,y/0.008,z/0.008))+0.004*noise(x/0.33,y/0.33,z/0.33)"
        ),
        b!("cam_to", 0.9, 1.6, 7.4),
        b!("cam_look", -0.2, 0.6, 0.0),
        b!("var_set", "数", 0.0),
        inside(
            b!("count", "段", 1.0, 6.0, 1.0),
            "body",
            vec![inside(b!("count", "列", 1.0, 5.0, 1.0), "body", brick)],
        ),
        b!(
            "put_solid",
            "0.25-length(x,y,z)",
            "玉",
            -1.2,
            0.25,
            2.6,
            0.52,
            0.52,
            0.52,
            72.0
        ),
        b!(
            "mat_conductor",
            "玉",
            "data(\"Fe.n\")",
            "data(\"Fe.k\")",
            0.25
        ),
        b!("note", "重さは体積に鉄の密度を掛けて決める"),
        b!(
            "phys_on",
            "玉",
            b!("arith", b!("prop", "玉", "volume"), "mul", 7870.0),
            "ball"
        ),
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
    let mut p = vars(&["i", "長さ"], &["角"]);
    rough(&mut p);
    wood(&mut p);
    boards(&mut p);
    formula(
        &mut p,
        "窓",
        &[],
        "smooth(0.5,0.62,-x)*smooth(0.05,0.12,y)*smooth(0.75,0.65,y)*smooth(0.62,0.5,abs(z-0.15))",
    );
    function(
        &mut p,
        "角材",
        &["名", "中x", "中y", "幅", "高", "奥"],
        false,
    );
    writer!($ p b);
    let corner = |a: &str| vec![b!("list_add", "角", b!("field", a))];
    let mut eight = Vec::new();
    for k in 0..8 {
        let s = |bit: i32| if k >> bit & 1 == 1 { "" } else { "-" };
        eight.extend(corner(&format!("{}(幅/2-0.001)", s(0))));
        eight.extend(corner(&format!("{}(高/2-0.001)", s(1))));
        eight.extend(corner(&format!("{}(奥/2-0.001)", s(2))));
    }
    let mut beam = vec![
        b!("define:角材"),
        b!(
            "note",
            "八つの角を 1 mm の玉にして包むと、角の丸い角材になる"
        ),
        b!("list_clear", "角"),
    ];
    beam.append(&mut eight);
    beam.extend([
        b!(
            "put_hull",
            "角",
            0.001,
            b!("param:角材:名"),
            "中x",
            "中y",
            0.0
        ),
        b!(
            "mat_matte",
            b!("param:角材:名"),
            "0.55*if(幅>高,木目(x,y,z,2),木目(y,x,z,4))*rgb(1,0.8,0.62)",
            1.5,
            0.3
        ),
    ]);
    stack(&mut p, beam);
    writer!($ p c);
    let name = |t: &str| c!("join", t, c!("var", "i"));
    let one = vec![
        c!(
            "note",
            "一番目が 12 回揺れる間に、i 番目は i + 11 回揺れる長さ"
        ),
        c!("var_set", "長さ", c!("field", "30/(i+11)^2")),
        c!(
            "put_solid",
            "0.002-length(x,y,z)",
            name("留め"),
            "(i-5)*0.033",
            0.25,
            0.0,
            0.005,
            0.005,
            0.005,
            12.0
        ),
        c!("phys_fixed", name("留め")),
        c!(
            "put_solid",
            "0.011-length(x,y,z)",
            name("玉"),
            "(i-5)*0.033",
            "0.25-長さ*cos(25)",
            "長さ*sin(25)",
            0.023,
            0.023,
            0.023,
            48.0
        ),
        c!(
            "mat_conductor",
            name("玉"),
            "data(\"Cu.n\")",
            "data(\"Cu.k\")",
            0.12
        ),
        c!("phys_on", name("玉"), 0.05, "ball"),
        c!("rope", name("玉"), name("留め"), "長さ"),
    ];
    let list = vec![
        c!("on_run"),
        c!("note", "部屋の代わりに、大きな窓が一つある空を式で作る"),
        c!("sky_own", "shine(data(\"D65\"),60+5000*窓())"),
        c!("mat_matte", "地面", "床板(0.12)", 1.5, 0.35),
        c!(
            "put_surface",
            "4*(u-0.5)",
            "2.4*(1-v)",
            "-1.2",
            "壁",
            0.0,
            0.0,
            0.0,
            1.0,
            1.0
        ),
        c!("mat_matte", "壁", "#b9b4a8*(1+0.04*乱れ(0.25,8))", 1.0, 1.0),
        c!("mat_relief", "壁", "0.0006*乱れ(0.017,1)"),
        c!("cam_to", 0.42, 0.26, 0.72),
        c!("cam_look", 0.0, 0.13, 0.0),
        c!("cam_lens", 50.0),
        c!("cam_f", 5.6),
        c!("call:角材", "梁", 0.0, 0.258, 0.36, 0.014, 0.02),
        c!("call:角材", "左の柱", -0.173, 0.1255, 0.014, 0.251, 0.02),
        c!("call:角材", "右の柱", 0.173, 0.1255, 0.014, 0.251, 0.02),
        inside(c!("count", "i", 1.0, 9.0, 1.0), "body", one),
    ];
    stack(&mut p, list);
    p
}

fn candle() -> Project {
    let mut p = vars(&["揺れ"], &["芯"]);
    rough(&mut p);
    wood(&mut p);
    boards(&mut p);
    formula(&mut p, "高さ", &[], "(y+0.024)/0.046");
    formula(
        &mut p,
        "太さ",
        &[],
        "0.0105*sqrt(max(高さ(),0))*max(1-高さ(),0)^0.8+0.00001",
    );
    formula(
        &mut p,
        "内側",
        &[],
        "1-length(x-揺れ*max(高さ(),0)^2,z)/太さ()",
    );
    writer!($ p b);
    let mut wick = vec![b!("list_clear", "芯")];
    for x in [0.0, 0.0, 0.0, 0.0003, 0.008, 0.0, 0.0022, 0.0125, 0.0] {
        wick.push(b!("list_add", "芯", x));
    }
    wick.push(b!("put_hull", "芯", 0.0006, "芯", 0.0, 0.0845, 0.0));
    wick.push(b!("mat_matte", "芯", 0.03, 1.0, 1.0));
    let mut list = vec![
        b!("on_run"),
        b!("note", "暗い部屋。窓の外は日の暮れたあとの青い光"),
        b!(
            "sky_own",
            "shine(data(\"D65\")*(550/nm)^2,0.25*smooth(-0.2,0.8,-x))"
        ),
        b!("mat_matte", "地面", "床板(0.14)*0.75", 1.5, 0.35),
        b!(
            "put_surface",
            "4*(u-0.5)",
            "2.4*(1-v)",
            "-0.5",
            "壁",
            0.0,
            0.0,
            0.0,
            1.0,
            1.0
        ),
        b!("mat_matte", "壁", "#a89c8b*(1+0.05*乱れ(0.2,8))", 1.0, 1.0),
        b!("mat_relief", "壁", "0.0008*乱れ(0.02,1)"),
        b!("note", "蝋。上のくぼみは、玉の形をくり抜いて作る"),
        b!(
            "put_solid",
            "min(0.021+0.0005*noise(x*90,y*25,z*90)-length(x,z),0.043-abs(y),length(x,y-0.0545,z)-0.0165)",
            "蝋",
            0.0,
            0.043,
            0.0,
            0.046,
            0.09,
            0.046,
            110.0
        ),
        b!("mat_glass", "蝋", 1.44, 0.35),
        b!("mat_inside", "蝋", "1.5+6*smooth(480,400,nm)", 900.0, 0.0),
    ];
    list.append(&mut wick);
    list.push(inside(
        b!("forever"),
        "body",
        vec![
            b!(
                "var_set",
                "揺れ",
                b!("field", "0.0025*noise(time()*2,0,0)+0.0012*noise(time()*6,3,0)")
            ),
            b!("note", "すすは、炎の外の縁より少し内側の、中ほどから上にある"),
            b!(
                "put_gas",
                "炎",
                0.0,
                0.118,
                0.0,
                0.03,
                0.052,
                0.03,
                96.0,
                "26*(550/nm)*smooth(0.12,0.45,高さ())*smooth(0,0.35,内側())",
                0.0,
                0.0
            ),
            b!(
                "gas_heat",
                "炎",
                "1500+420*smooth(0.9,0.15,内側())*smooth(0.1,0.5,高さ())"
            ),
            b!("note", "根もとの青は、CH（431 nm）と C2（516 nm）の光"),
            b!(
                "gas_shine",
                "炎",
                "1.3*curve(\"415:0,428:0.7,431:1,434:0,465:0,473:0.35,475:0,505:0,516:0.6,518:0\",nm)\
                 *smooth(0.42,0.1,高さ())*smooth(0,0.15,内側())*smooth(0.6,0.3,内側())"
            ),
        ],
    ));
    list.splice(
        1..1,
        [
            b!("cam_to", 0.1, 0.135, 0.42),
            b!("cam_look", 0.0, 0.088, 0.0),
            b!("cam_lens", 62.0),
            b!("cam_f", 4.0),
            b!("cam_white", 3000.0),
        ],
    );
    stack(&mut p, list);
    p
}

fn tree() -> Project {
    let mut p = vars(
        &[
            "k", "番", "曲", "向", "ax", "ay", "az", "bx", "by", "bz", "葉",
        ],
        &["幹の点", "幹の面", "葉の点", "葉の面", "草の点", "草の面"],
    );
    rough(&mut p);
    function(
        &mut p,
        "枝",
        &["px", "py", "pz", "dx", "dy", "dz", "長", "太", "段"],
        false,
    );
    function(&mut p, "一枚", &["px", "py", "pz", "大"], false);
    function(
        &mut p,
        "伸ばす",
        &["px", "py", "pz", "dx", "dy", "dz", "長", "太", "段"],
        false,
    );
    writer!($ p b);
    let add = |list: &str, v: &[&str]| -> Vec<Block> {
        v.iter()
            .map(|t| b!("list_add", list, b!("field", *t)))
            .collect()
    };

    // A tube from the lower to the upper end, then two or three further ones from there.
    let mut ring = add(
        "幹の点",
        &[
            "px+太*(ax*cos(k*45)+bx*sin(k*45))",
            "py+太*(ay*cos(k*45)+by*sin(k*45))",
            "pz+太*(az*cos(k*45)+bz*sin(k*45))",
            "px+長*dx+0.72*太*(ax*cos(k*45)+bx*sin(k*45))",
            "py+長*dy+0.72*太*(ay*cos(k*45)+by*sin(k*45))",
            "pz+長*dz+0.72*太*(az*cos(k*45)+bz*sin(k*45))",
        ],
    );
    ring.extend(add(
        "幹の面",
        &[
            "番+2*k+1",
            "番+2*mod(k+1,8)+1",
            "番+2*k+2",
            "番+2*k+2",
            "番+2*mod(k+1,8)+1",
            "番+2*mod(k+1,8)+2",
        ],
    ));
    let leaves = inside(
        b!("if", b!("field", "段<4")),
        "then",
        vec![inside(
            b!("repeat", 14.0),
            "body",
            vec![b!(
                "call:一枚",
                b!("field", "px+長*dx*random(0,1)+random(-0.09,0.09)"),
                b!("field", "py+長*dy*random(0,1)+random(-0.09,0.06)"),
                b!("field", "pz+長*dz*random(0,1)+random(-0.09,0.09)"),
                b!("field", "random(0.05,0.09)")
            )],
        )],
    );
    let set = |n: &str, t: &str| b!("var_set", n, b!("field", t));
    let onwards = |length: &str, thick: &str, spread: &str| {
        let f = |t: String| b!("field", t.as_str());
        b!(
            "call:伸ばす",
            b!("field", "px+長*dx"),
            b!("field", "py+長*dy"),
            b!("field", "pz+長*dz"),
            f(format!("dx+{spread}*random(-1,1)")),
            f(format!("dy+0.08+{spread}*random(-0.8,0.9)")),
            f(format!("dz+{spread}*random(-1,1)")),
            f(format!("長*{length}")),
            f(format!("太*{thick}")),
            b!("field", "段-1")
        )
    };
    let branch = vec![
        b!("define:枝"),
        b!(
            "note",
            "向き d に直角な二つの向き a と b を作り、下の端と上の端に八角の輪を置く"
        ),
        set("向", "length(dy,dz)"),
        set("ax", "0"),
        set("ay", "dz/向"),
        set("az", "-dy/向"),
        set("bx", "dy*az-dz*ay"),
        set("by", "-dx*az"),
        set("bz", "dx*ay"),
        set("番", "len(幹の点)/3"),
        inside(b!("count", "k", 0.0, 7.0, 1.0), "body", ring),
        leaves,
        inside(
            b!("if", b!("field", "段>0")),
            "then",
            vec![
                b!(
                    "note",
                    "先へ伸びる枝と、横へ出る枝。向きは少しずつ乱数で変わる"
                ),
                onwards("random(0.8,0.95)", "0.74", "0.3"),
                onwards("random(0.6,0.85)", "0.6", "0.85"),
                inside(
                    b!("if", b!("field", "random(0,1)<0.45")),
                    "then",
                    vec![onwards("random(0.5,0.75)", "0.5", "1")],
                ),
            ],
        ),
    ];
    let grow = vec![
        b!("define:伸ばす"),
        b!("note", "向きの長さを 1 にそろえてから、枝を呼ぶ"),
        b!(
            "call:枝",
            b!("param:伸ばす:px"),
            b!("param:伸ばす:py"),
            b!("param:伸ばす:pz"),
            b!("field", "dx/length(dx,dy,dz)"),
            b!("field", "dy/length(dx,dy,dz)"),
            b!("field", "dz/length(dx,dy,dz)"),
            b!("param:伸ばす:長"),
            b!("param:伸ばす:太"),
            b!("param:伸ばす:段")
        ),
    ];
    // Four corners, folded a little along the middle.
    let mut leaf = vec![
        b!("define:一枚"),
        set("曲", "random(0,360)"),
        set("向", "random(-50,30)"),
        set("番", "len(葉の点)/3"),
    ];
    leaf.extend(add(
        "葉の点",
        &[
            "px",
            "py",
            "pz",
            "px+大*(0.5*cos(曲)*cos(向)-0.3*sin(曲))",
            "py+大*(0.5*sin(向)+0.07)",
            "pz+大*(0.5*sin(曲)*cos(向)+0.3*cos(曲))",
            "px+大*cos(曲)*cos(向)",
            "py+大*(sin(向)-0.08)",
            "pz+大*sin(曲)*cos(向)",
            "px+大*(0.5*cos(曲)*cos(向)+0.3*sin(曲))",
            "py+大*(0.5*sin(向)+0.07)",
            "pz+大*(0.5*sin(曲)*cos(向)-0.3*cos(曲))",
        ],
    ));
    leaf.extend(add(
        "葉の面",
        &["番+1", "番+2", "番+3", "番+1", "番+3", "番+4"],
    ));
    let mut blade = vec![
        set("ax", "random(-1,1)*random(0,1)*9"),
        set("az", "4.6-random(0,1)*13"),
        set("曲", "random(0,360)"),
        set("向", "random(0.04,0.13)*(1+0.5*noise(ax,0,az))"),
        set("番", "len(草の点)/3"),
    ];
    blade.extend(add(
        "草の点",
        &[
            "ax-0.003*sin(曲)",
            "0",
            "az+0.003*cos(曲)",
            "ax+0.003*sin(曲)",
            "0",
            "az-0.003*cos(曲)",
            "ax+向*random(0.1,0.7)*cos(曲)",
            "向",
            "az+向*random(0.1,0.7)*sin(曲)",
        ],
    ));
    blade.extend(add("草の面", &["番+1", "番+2", "番+3"]));
    let list = vec![
        b!("on_run"),
        b!("sky_sun", 38.0, 40.0),
        b!("cam_to", 0.8, 1.5, 9.0),
        b!("cam_look", 0.0, 2.6, 0.0),
        b!("cam_lens", 31.0),
        b!(
            "mat_matte",
            "地面",
            "mix(#5e5a34,#4d5c26,0.5+0.5*乱れ(0.5,1))*(0.8+0.3*noise(x/0.011,y/0.011,z/0.011))",
            1.0,
            1.0
        ),
        b!("mat_relief", "地面", "0.01*乱れ(0.08,4)"),
        b!("note", "遠くの林。乱れで高さを変えた、葉の色の面"),
        b!(
            "put_surface",
            "400*(u-0.5)",
            "(1-v)*(8+3*noise(u*25,0,0)+7*abs(noise(u*60,0,0))+2.5*abs(noise(u*300,v*4,0)))",
            "-110+8*abs(noise(u*60,v*2,3))+4*abs(noise(u*250,v*6,4))-6*(1-v)",
            "林",
            0.0,
            0.0,
            0.0,
            1200.0,
            48.0
        ),
        b!(
            "mat_matte",
            "林",
            "data(\"leaf_maple\")*(0.3+0.6*tone(x/0.8,y/0.8,z/0.8))",
            1.0,
            1.0
        ),
        b!("caption", "木が伸びるまで、少し待つ"),
        b!("call:枝", 0.0, -0.05, 0.0, 0.02, 1.0, 0.01, 1.05, 0.13, 8.0),
        b!("put_faces", "幹の点", "幹の面", "幹", 0.0, 0.0, 0.0, 70.0),
        b!(
            "mat_matte",
            "幹",
            "#6a5a4a*(0.8+0.45*at(乱れ(0.04,1),x,y/4,z))",
            1.0,
            1.0
        ),
        b!("mat_relief", "幹", "0.006*at(乱れ(0.033,1),x,y/4,z)"),
        b!("put_faces", "葉の点", "葉の面", "葉", 0.0, 0.0, 0.0, 60.0),
        b!(
            "mat_matte",
            "葉",
            "data(\"leaf_maple\")*(0.85+0.4*noise(x/0.14,y/0.14,z/0.14))",
            1.45,
            0.5
        ),
        b!("mat_through", "葉", 0.45),
        inside(b!("repeat", 26000.0), "body", blade),
        b!("put_faces", "草の点", "草の面", "草"),
        b!(
            "mat_matte",
            "草",
            "data(\"leaf_maple\")*(1+0.5*noise(x/0.7,0,z/0.7))*mix(1,rgb(1,0.85,0.5),smooth(-0.2,0.6,noise(x*40,0,z*40)))",
            1.45,
            0.6
        ),
        b!("mat_through", "草", 0.4),
        b!("caption", ""),
    ];
    for s in [branch, grow, leaf, list] {
        stack(&mut p, s);
    }
    p
}

fn bubbles() -> Project {
    let mut p = vars(&["i", "大"], &["並び"]);
    rough(&mut p);
    writer!($ p b);
    let name = || b!("join", "玉", b!("var", "i"));
    let one = vec![
        b!("var_set", "大", b!("field", "0.02+0.03*random(0,1)")),
        b!(
            "put_solid",
            "大-length(x,y,z)",
            name(),
            "並び[3*i-2]",
            "並び[3*i-1]",
            "並び[3*i]",
            "大*2.05",
            "大*2.05",
            "大*2.05",
            90.0
        ),
        b!("note", "中身は空気のまま（屈折率 1）、膜だけを重ねる"),
        b!("mat_glass", name(), 1.0, 0.0),
        b!("note", "水は下へ流れるので、上ほど薄い。渦は膜の中の流れ"),
        b!(
            "mat_film",
            name(),
            "1.33+3000/nm^2",
            0.0,
            "max(30,520-430*y/大+130*at(乱れ(0.045,i),x+0.027*noise(x*50,y*50,z*50,i),y*2.7,z))"
        ),
    ];
    let mut list = vec![
        b!("on_run"),
        b!("sky_sun", 42.0, 75.0),
        b!("note", "日かげの植え込みのような、暗い緑の地面と奥の面"),
        b!(
            "mat_matte",
            "地面",
            "data(\"leaf_maple\")*(0.25+0.35*smooth(-0.3,0.6,乱れ(0.2,2)))",
            1.0,
            1.0
        ),
        b!("mat_relief", "地面", "0.03*乱れ(0.07,3)"),
        b!(
            "put_surface",
            "14*(u-0.5)",
            "3.4*(1-v)+0.5*noise(u*14,v*5,1)",
            "-5+0.9*noise(u*13,v*4,2)+0.35*noise(u*50,v*13,3)+0.12*noise(u*190,v*50,4)",
            "茂み",
            0.0,
            0.0,
            0.0,
            420.0,
            120.0
        ),
        b!(
            "mat_matte",
            "茂み",
            "data(\"leaf_maple\")*(0.3+0.7*tone(x/0.08,y/0.08,z/0.08))",
            1.45,
            0.5
        ),
        b!("list_clear", "並び"),
    ];
    for x in [
        0.0, 0.3, 0.0, 0.11, 0.38, -0.1, -0.12, 0.36, -0.05, -0.05, 0.22, 0.05, 0.13, 0.24, 0.03,
        -0.2, 0.25, -0.2, 0.03, 0.42, -0.2, 0.22, 0.32, -0.25,
    ] {
        list.push(b!("list_add", "並び", x));
    }
    let float = vec![b!(
        "move_by",
        name(),
        "0.0012*noise(time()*0.7,i*3.1,0)",
        "0.0008*noise(time()*0.6,i*3.1,9)+0.0002",
        "0.0008*noise(time()*0.5,i*3.1,20)"
    )];
    list.extend([
        inside(b!("count", "i", 1.0, 8.0, 1.0), "body", one),
        b!("cam_to", 0.0, 0.3, 0.75),
        b!("cam_look", 0.01, 0.31, 0.0),
        b!("cam_lens", 50.0),
        b!("cam_f", 4.0),
        inside(
            b!("forever"),
            "body",
            vec![inside(b!("count", "i", 1.0, 8.0, 1.0), "body", float)],
        ),
    ]);
    stack(&mut p, list);
    p
}

fn vase() -> Project {
    let mut p = vars(&["U", "V", "次", "回"], &[]);
    rough(&mut p);
    wood(&mut p);
    formula(
        &mut p,
        "半径",
        &["h"],
        "0.052+0.028*sin(h*250+10)+0.012*smooth(0.86,1,h)-0.008*smooth(0.1,0,h)",
    );
    // Down the outside, across the foot, over the floor inside and up again.
    formula(
        &mut p,
        "道の半径",
        &[],
        "if(v<0.5,半径(1-2*v),if(v<0.52,半径(0)*(0.52-v)/0.02,\
         if(v<0.54,(半径(0)-0.004)*(v-0.52)/0.02,半径((v-0.54)/0.46)-0.004*(1-smooth(0.985,1,v)))))",
    );
    formula(
        &mut p,
        "道の高さ",
        &[],
        "0.26*if(v<0.5,1-2*v,if(v<0.52,0,if(v<0.54,0.02,0.02+0.98*(v-0.54)/0.46)))",
    );
    formula(
        &mut p,
        "窓",
        &[],
        "smooth(0.45,0.6,-x)*smooth(0.1,0.2,y)*smooth(0.85,0.7,y)*smooth(0.7,0.5,abs(z-0.2))",
    );
    boards(&mut p);
    formula(
        &mut p,
        "まわり",
        &["f"],
        "at(f,x+1/128,y,0)+at(f,x-1/128,y,0)+at(f,x,y+1/128,0)+at(f,x,y-1/128,0)-4*f",
    );
    formula(
        &mut p,
        "模様",
        &[],
        "smooth(0.14,0.24,at(V,angle(x,z)/180,y/0.24,0))",
    );
    writer!($ p b);
    let grid = |f: &str| b!("bake", f, 1.0, 1.0, 1.0, 128.0, 128.0, 1.0, "wrap");
    let step = vec![
        b!("var_set", "次", grid("U+0.16*まわり(U)-U*V^2+0.035*(1-U)")),
        b!(
            "var_set",
            "V",
            grid("V+0.08*まわり(V)+U*V^2-(0.035+0.06)*V")
        ),
        b!("var_set", "U", b!("var", "次")),
    ];
    let paint = vec![
        b!(
            "mat_matte",
            "壺",
            "mix(#d9cdb4,#27405c,模様())*(1+0.05*乱れ(0.025,1))",
            1.5,
            0.12
        ),
        b!("mat_relief", "壺", "0.0004*模様()"),
    ];
    let mut round = vec![inside(b!("repeat", 60.0), "body", step)];
    round.extend(paint);
    round.push(b!("next_frame"));
    let list = vec![
        b!("on_run"),
        b!("note", "明るい窓のある部屋"),
        b!("sky_own", "shine(data(\"D65\"),250+7000*窓())"),
        b!("mat_matte", "地面", "床板(0.16)", 1.5, 0.3),
        b!(
            "put_surface",
            "5*(u-0.5)",
            "2.6*(1-v)",
            "-0.9",
            "壁",
            0.0,
            0.0,
            0.0,
            1.0,
            1.0
        ),
        b!("mat_matte", "壁", "#a9a59b*(1+0.04*乱れ(0.25,8))", 1.0, 1.0),
        b!("mat_relief", "壁", "0.0008*乱れ(0.025,1)"),
        b!("note", "壺。u で一周し、v で外側を下りて、内側を上がる"),
        b!(
            "put_surface",
            "cos(360*u)*道の半径()",
            "道の高さ()",
            "sin(360*u)*道の半径()",
            "壺",
            0.0,
            0.0,
            0.0,
            160.0,
            300.0
        ),
        b!("cam_to", 0.25, 0.34, 0.85),
        b!("cam_look", 0.0, 0.13, 0.0),
        b!("cam_lens", 60.0),
        b!("cam_f", 5.6),
        b!(
            "note",
            "グレイ・スコットの方程式。二つの薬の濃さ U と V が、広がりながら反応する"
        ),
        b!("var_set", "U", grid("1-0.5*(tone(x*9,y*9,0)>0.8)")),
        b!(
            "var_set",
            "V",
            grid("0.3*(tone(x*9,y*9,0)>0.8)*(0.8+0.4*noise(x*40,y*40,0))")
        ),
        b!("caption", "模様が育っていく"),
        inside(b!("count", "回", 1.0, 90.0, 1.0), "body", round),
        b!("caption", ""),
    ];
    stack(&mut p, list);
    p
}

fn cloud() -> Project {
    let mut p = vars(&[], &[]);
    rough(&mut p);
    formula(
        &mut p,
        "かたまり",
        &[],
        "max(1-length((x+70)/300,(y+20)/170,z/260),0.85-length((x-190)/210,(y+50)/120,(z-40)/200),\
         0.8-length((x+290)/190,(y+70)/100,(z+30)/190))",
    );
    writer!($ p b);
    let list = vec![
        b!("on_run"),
        b!("sky_sun", 40.0, 25.0),
        b!(
            "mat_matte",
            "地面",
            "mix(#6f7a3a,#8b8250,0.5+0.5*乱れ(50,5))*(0.8+0.3*乱れ(1.7,2))",
            1.0,
            1.0
        ),
        b!(
            "note",
            "雲。大きなかたまりの式を、細かい乱れで削る。下は平ら"
        ),
        b!(
            "put_gas",
            "雲",
            0.0,
            750.0,
            -1500.0,
            1000.0,
            440.0,
            700.0,
            224.0,
            0.0,
            "0.07*smooth(0.12,0.3,かたまり()+0.36*乱れ(120,3)+0.08*noise(x/11,y/11,z/11))\
             *smooth(-150,-128,y+10*noise(x/60,0,z/60))",
            0.85
        ),
        b!("cam_to", 0.0, 1.7, 0.0),
        b!("cam_look", 0.0, 690.0, -1500.0),
        b!("cam_lens", 50.0),
    ];
    stack(&mut p, list);
    p
}

fn moon() -> Project {
    let mut p = vars(&["点", "i", "印"], &["残り"]);
    rough(&mut p);
    formula(
        &mut p,
        "穴",
        &["t"],
        "if(t<1,t^2-1,0)+0.35*exp(-((t-1)/0.22)^2)",
    );
    formula(
        &mut p,
        "クレーター",
        &["幅", "種"],
        "幅*0.075*tone(x/幅,0,z/幅,種)*穴(near(x/幅,0,z/幅,種)/(0.12+0.26*tone(x/幅,0,z/幅,種)))",
    );
    formula(
        &mut p,
        "起伏",
        &[],
        "smooth(5,14,length(x,z))*(クレーター(9,1)+クレーター(31,2)+クレーター(160,3))\
         +0.6*smooth(2,6,length(x,z))*クレーター(2.1,4)+0.35*クレーター(0.6,5)\
         +0.006*乱れ(0.5,6)+260*smooth(500,2600,length(x,z))*max(0,0.15+乱れ(900,7))\
         -length(x,z)^2/2/1737400",
    );
    formula(&mut p, "遠さ", &[], "0.03*exp(v*12.2)");
    formula(
        &mut p,
        "地球の形",
        &[],
        "(acos(clamp(0.2*x+0.14*y-0.97*z,-1,1))<0.95)*smooth(-0.006,0.01,(0.2-x)*0.9+(y-0.14)*0.4)",
    );
    formula(
        &mut p,
        "地球の色",
        &[],
        "mix(rgb(0.06,0.14,0.35),0.85,smooth(-0.1,0.5,at(乱れ(0.014,3),x,y*2.3,z)))",
    );
    writer!($ p b);
    let start = vec![
        b!("on_run"),
        b!("world_set", "env.planet.surface_gravity", 1.62),
        b!(
            "note",
            "空気が無いので空は暗い。地球だけを式で描く（見かけの幅は約 2 度）"
        ),
        b!("sky_own", "shine(data(\"D65\"),9000)*地球の色()*地球の形()"),
        b!("sky_disk", 17.0, 160.0, 1.0),
        b!("ground_off"),
        b!(
            "note",
            "地面は、中心から遠いほど目の粗い面。遠くには山があり、月の丸みで沈む"
        ),
        b!(
            "put_surface",
            "遠さ()*cos(360*u)",
            "at(起伏(),遠さ()*cos(360*u),0,遠さ()*sin(360*u))",
            "-遠さ()*sin(360*u)",
            "月面",
            0.0,
            0.0,
            0.0,
            900.0,
            1000.0
        ),
        b!(
            "mat_matte",
            "月面",
            "(0.085+0.05*(nm-400)/300)*(1+0.12*乱れ(1.4,9)+0.2*(tone(x/0.0033,y/0.0033,z/0.0033)-0.5))",
            1.0,
            1.0
        ),
        b!("mat_relief", "月面", "0.0025*乱れ(0.045,8)"),
        b!("var_set", "点", 0.0),
        b!("list_clear", "残り"),
        b!(
            "put_solid",
            "0.25-length(x,y,z)",
            "玉",
            0.0,
            0.25,
            0.0,
            0.52,
            0.52,
            0.52,
            80.0
        ),
        b!(
            "mat_matte",
            "玉",
            "if(abs(y)<0.05,#d8d4cc,if(y>0,#b5341f,#d8d4cc))",
            1.5,
            0.3
        ),
        b!("phys_on", "玉", 2.0, "ball"),
        b!("phys_surface", "玉", 0.4, 0.8, 0.7),
        inside(
            b!("count", "i", 1.0, 6.0, 1.0),
            "body",
            vec![
                b!("var_set", "印", b!("join", "印", b!("var", "i"))),
                b!(
                    "put_solid",
                    "0.03-length(length(x,y)-0.22,z)",
                    b!("var", "印"),
                    "random(-4,4)",
                    0.4,
                    "random(-3.5,2)",
                    0.52,
                    0.52,
                    0.08,
                    96.0
                ),
                b!(
                    "mat_conductor",
                    b!("var", "印"),
                    "data(\"Au.n\")",
                    "data(\"Au.k\")",
                    0.25
                ),
                b!("list_add", "残り", b!("var", "印")),
            ],
        ),
        b!("cam_to", 0.0, 1.5, 6.6),
        b!("cam_look", 0.0, 0.8, 0.0),
        b!("cam_lens", 32.0),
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
                    key("left", -0.12, 0.0),
                    key("right", 0.12, 0.0),
                    key("up", 0.0, -0.12),
                    key("down", 0.0, 0.12),
                ],
            )],
        ),
    ];
    let near = b!("compare", b!("distance", "玉", b!("var", "印")), "lt", 0.45);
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
                    b!("turn_about", b!("var", "印"), 0.0, 1.0, 0.0, 3.0),
                    inside(
                        b!("if", near),
                        "then",
                        vec![
                            b!("remove", b!("var", "印")),
                            b!(
                                "list_remove",
                                "残り",
                                b!("list_find", "残り", b!("var", "印"))
                            ),
                            b!("var_add", "点", 1.0),
                            b!("caption", b!("join", b!("var", "点"), " 個")),
                        ],
                    ),
                ],
            )],
        ),
    ];
    let won = vec![
        b!("on_when", b!("field", "点=6")),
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

#[cfg(test)]
mod tests {
    use rayon::prelude::*;

    use super::*;
    use crate::vm::{Input, Machine};

    /// Values are blocks or numbers everywhere: in the examples and in every new block.
    #[test]
    fn nothing_is_left_in_words() {
        let look = |p: &Project, b: &Block| {
            let form = blocks::form(p, &b.op).unwrap();
            for (key, take, _) in blocks::slots(&form.pieces) {
                let s = &b.slots[key];
                let words = matches!(take, blocks::Take::Num | blocks::Take::Field)
                    && s.block.is_none()
                    && matches!(s.lit, Lit::Text(_));
                assert!(!words, "{} {key}: {:?}", b.op, s.lit);
            }
        };
        for e in ALL {
            let p = (e.build)();
            p.visit(&mut |b| look(&p, b));
        }
        let p = Project::default();
        for spec in blocks::all() {
            p.fresh(spec.id).unwrap().visit(&mut |b| look(&p, b));
        }
    }

    /// The programs compile, survive a file and run for some seconds without a problem.
    #[test]
    fn examples_run() {
        ALL.par_iter().for_each(|e| {
            let p = (e.build)();
            let back = Project::from_text(&p.to_text()).unwrap();
            assert_eq!(back, p, "{}", e.name);
            let mut m = Machine::new(&p, None);
            assert!(m.code_len() > 5);
            for f in 0..150 {
                let mut input = Input::default();
                if f == 60 {
                    input.pressed = vec!["space".into()];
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
        });
    }

    #[test]
    fn the_wall_falls_only_after_the_hit() {
        let p = bricks();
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
