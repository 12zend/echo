//! The blocks: what each one says, which slots it has and what it means.
//!
//! The wording of a block is one line of [`TABLE`]. `{key:type=default}` is a slot, `{!key}` a place for
//! further blocks. The table is all that the editor, the file format and the compiler know about a block; what
//! a command does is in [`crate::stage`] and [`crate::vm`].

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::program::{Block, Lit, Project, Slot};

/// Section of the palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Category {
    /// When something begins.
    Start,
    /// Order of the steps.
    Flow,
    /// Numbers and truth.
    Calc,
    /// Text.
    Text,
    /// Variables and lists.
    Data,
    /// Own blocks.
    Function,
    /// Things of the scene.
    Thing,
    /// Phenomena of echo.
    Phenomenon,
    /// Places and movement.
    Motion,
    /// Materials.
    Material,
    /// Rigid bodies and forces.
    Physics,
    /// Sky, ground and air.
    Sky,
    /// Camera and development.
    Camera,
    /// Pictures and messages.
    Output,
    /// Keyboard, pointer, clock.
    Sense,
    /// Laws and constants that differ from reality.
    World,
}

impl Category {
    /// All sections in display order.
    pub const ALL: [Self; 16] = [
        Self::Start,
        Self::Flow,
        Self::Thing,
        Self::Phenomenon,
        Self::Material,
        Self::Motion,
        Self::Physics,
        Self::Sky,
        Self::Camera,
        Self::Output,
        Self::Sense,
        Self::Calc,
        Self::Text,
        Self::Data,
        Self::Function,
        Self::World,
    ];

    /// Label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Start => "はじまり",
            Self::Flow => "流れ",
            Self::Calc => "計算",
            Self::Text => "文字",
            Self::Data => "変数とリスト",
            Self::Function => "関数",
            Self::Thing => "物を置く",
            Self::Phenomenon => "現象",
            Self::Motion => "動き",
            Self::Material => "素材",
            Self::Physics => "物理",
            Self::Sky => "空と空気",
            Self::Camera => "カメラ",
            Self::Output => "撮影と表示",
            Self::Sense => "調べる",
            Self::World => "もしも",
        }
    }

    /// Colour, sRGB.
    pub fn color(self) -> [u8; 3] {
        match self {
            Self::Start => [214, 158, 46],
            Self::Flow => [196, 106, 60],
            Self::Calc => [92, 138, 116],
            Self::Text => [70, 140, 150],
            Self::Data => [176, 92, 118],
            Self::Function => [150, 96, 168],
            Self::Thing => [66, 122, 186],
            Self::Phenomenon => [208, 82, 66],
            Self::Motion => [84, 112, 204],
            Self::Material => [160, 124, 84],
            Self::Physics => [116, 104, 196],
            Self::Sky => [62, 146, 190],
            Self::Camera => [104, 122, 140],
            Self::Output => [58, 150, 124],
            Self::Sense => [130, 140, 66],
            Self::World => [188, 78, 148],
        }
    }
}

/// Role of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Head of a stack: says when it runs.
    Head,
    /// Step.
    Step,
    /// Step after which nothing can follow.
    Last,
    /// Value.
    Value(Ty),
}

/// Type of a value block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    /// Number.
    Num,
    /// Truth value.
    Truth,
    /// Text.
    Text,
    /// Anything, known only when the program runs.
    Any,
}

/// What a slot takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Take {
    /// Number.
    Num,
    /// Truth value.
    Truth,
    /// Text.
    Text,
    /// Name of a thing of the scene.
    Thing,
    /// Any value.
    Any,
    /// Colour `#rrggbb`, picked.
    Color,
    /// Variable, picked.
    Var,
    /// List, picked.
    List,
    /// Signal, typed or picked.
    Signal,
    /// Entry of a menu, picked. See [`crate::menus`].
    Pick(&'static str),
}

impl Take {
    /// Whether a value block fits. Picked slots take none.
    pub fn accepts(self, t: Ty) -> bool {
        match self {
            Self::Num => matches!(t, Ty::Num | Ty::Any),
            Self::Truth => matches!(t, Ty::Truth | Ty::Any),
            Self::Text | Self::Thing | Self::Any => true,
            Self::Color | Self::Var | Self::List | Self::Signal | Self::Pick(_) => false,
        }
    }

    /// Whether the slot opens a menu.
    pub fn is_picked(self) -> bool {
        matches!(
            self,
            Self::Color | Self::Var | Self::List | Self::Signal | Self::Pick(_)
        )
    }
}

/// Part of the wording.
#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    /// Words.
    Words(String),
    /// Slot.
    Slot {
        /// Name in files.
        key: String,
        /// What it takes.
        take: Take,
        /// Value in a new block.
        default: Lit,
    },
    /// Place for further blocks.
    Body(String),
}

/// Block of the table.
#[derive(Debug, Clone)]
pub struct Spec {
    /// Name in files.
    pub id: &'static str,
    /// Section.
    pub category: Category,
    /// Role.
    pub kind: Kind,
    /// Wording.
    pub pieces: Vec<Piece>,
    /// Explanation.
    pub about: &'static str,
}

impl Spec {
    /// Slots in order.
    pub fn slots(&self) -> impl Iterator<Item = (&str, Take, &Lit)> {
        slots(&self.pieces)
    }

    /// New block with the default values.
    pub fn block(&self, id: u64) -> Block {
        fresh(self.id, &self.pieces, id)
    }

    /// The wording with the default values, for searching.
    pub fn words(&self) -> String {
        words(&self.pieces)
    }
}

/// Slots of a wording in order.
pub fn slots(pieces: &[Piece]) -> impl Iterator<Item = (&str, Take, &Lit)> {
    pieces.iter().filter_map(|p| match p {
        Piece::Slot { key, take, default } => Some((key.as_str(), *take, default)),
        _ => None,
    })
}

/// Wording as text.
pub fn words(pieces: &[Piece]) -> String {
    pieces
        .iter()
        .map(|p| match p {
            Piece::Words(w) => w.clone(),
            Piece::Slot { default, .. } => format!("［{}］", default.text()),
            Piece::Body(_) => " ".into(),
        })
        .collect()
}

/// New block of a wording.
pub fn fresh(op: &str, pieces: &[Piece], id: u64) -> Block {
    let mut b = Block::new(op, id);
    for p in pieces {
        match p {
            Piece::Slot { key, default, .. } => {
                b.slots.insert(key.clone(), Slot::from(default.clone()));
            }
            Piece::Body(key) => {
                b.bodies.insert(key.clone(), Vec::new());
            }
            Piece::Words(_) => {}
        }
    }
    b
}

fn take(name: &'static str) -> Take {
    match name {
        "num" => Take::Num,
        "truth" => Take::Truth,
        "text" => Take::Text,
        "thing" => Take::Thing,
        "any" => Take::Any,
        "color" => Take::Color,
        "var" => Take::Var,
        "list" => Take::List,
        "signal" => Take::Signal,
        _ => match name.strip_prefix("pick.") {
            Some(menu) => Take::Pick(menu),
            None => panic!("unknown type `{name}` in the table of blocks"),
        },
    }
}

fn parse(line: &'static str) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(i) = rest.find('{') {
        let words = rest[..i].trim();
        if !words.is_empty() {
            out.push(Piece::Words(words.into()));
        }
        let end = i + rest[i..].find('}').expect("a slot is closed");
        let slot = &rest[i + 1..end];
        rest = &rest[end + 1..];
        if let Some(key) = slot.strip_prefix('!') {
            out.push(Piece::Body(key.into()));
            continue;
        }
        let (head, default) = slot.split_once('=').unwrap_or((slot, ""));
        let (key, ty) = head.split_once(':').expect("a slot has a type");
        let take = take(ty);
        let default = match take {
            Take::Num => Lit::Num(default.parse().unwrap_or(0.0)),
            Take::Truth => Lit::Truth(default == "1"),
            Take::Any => default
                .parse()
                .map_or_else(|_| Lit::Text(default.into()), Lit::Num),
            _ => Lit::Text(default.into()),
        };
        out.push(Piece::Slot {
            key: key.into(),
            take,
            default,
        });
    }
    if !rest.trim().is_empty() {
        out.push(Piece::Words(rest.trim().into()));
    }
    out
}

/// All blocks in display order.
pub fn all() -> &'static [Spec] {
    static ALL: OnceLock<Vec<Spec>> = OnceLock::new();
    ALL.get_or_init(|| {
        TABLE
            .iter()
            .flat_map(|(category, list)| {
                list.iter().map(|&(id, kind, line, about)| Spec {
                    id,
                    category: *category,
                    kind,
                    pieces: parse(line),
                    about,
                })
            })
            .collect()
    })
}

/// Block of the table by its name.
pub fn find(id: &str) -> Option<&'static Spec> {
    static INDEX: OnceLock<HashMap<&'static str, usize>> = OnceLock::new();
    let index = INDEX.get_or_init(|| all().iter().enumerate().map(|(i, s)| (s.id, i)).collect());
    index.get(id).map(|&i| &all()[i])
}

/// Form of a block in a project: also the calls and heads of its functions.
#[derive(Debug, Clone)]
pub struct Form {
    /// Section.
    pub category: Category,
    /// Role.
    pub kind: Kind,
    /// Wording.
    pub pieces: Vec<Piece>,
    /// Explanation.
    pub about: String,
}

/// Name of the calls of a function.
pub const CALL: &str = "call:";
/// Name of the head of a function.
pub const DEFINE: &str = "define:";
/// Name of a parameter of a function, `param:<function>:<key>`.
pub const PARAM: &str = "param:";

/// Form of a block, `None` for one that this version does not know.
pub fn form(project: &Project, op: &str) -> Option<Form> {
    if let Some(s) = find(op) {
        return Some(Form {
            category: s.category,
            kind: s.kind,
            pieces: s.pieces.clone(),
            about: s.about.into(),
        });
    }
    let made = |kind, pieces, about: &str| {
        Some(Form {
            category: Category::Function,
            kind,
            pieces,
            about: about.into(),
        })
    };
    if let Some(id) = op.strip_prefix(CALL) {
        let f = project.function(id)?;
        let mut pieces = vec![Piece::Words(f.name.clone())];
        for p in &f.params {
            pieces.push(Piece::Words(p.name.clone()));
            pieces.push(Piece::Slot {
                key: p.key.clone(),
                take: Take::Any,
                default: Lit::Num(0.0),
            });
        }
        let kind = if f.returns {
            Kind::Value(Ty::Any)
        } else {
            Kind::Step
        };
        return made(kind, pieces, "自分で作った関数を呼ぶ");
    }
    if let Some(id) = op.strip_prefix(DEFINE) {
        let f = project.function(id)?;
        let mut text = format!("関数 {} の中身", f.name);
        if !f.params.is_empty() {
            let names: Vec<_> = f.params.iter().map(|p| p.name.as_str()).collect();
            text += &format!("（{}）", names.join("、"));
        }
        return made(
            Kind::Head,
            vec![Piece::Words(text)],
            "この下に、関数がすることを並べる",
        );
    }
    if let Some((id, key)) = op.strip_prefix(PARAM).and_then(|r| r.split_once(':')) {
        let p = project.function(id)?.params.iter().find(|p| p.key == key)?;
        return made(
            Kind::Value(Ty::Any),
            vec![Piece::Words(p.name.clone())],
            "呼ばれたときに渡された値。その関数の中だけで使える",
        );
    }
    None
}

type Row = (&'static str, Kind, &'static str, &'static str);

const NUM: Kind = Kind::Value(Ty::Num);
const TRUTH: Kind = Kind::Value(Ty::Truth);
const TEXT: Kind = Kind::Value(Ty::Text);
const ANY: Kind = Kind::Value(Ty::Any);
use Kind::{Head, Last, Step};

/// The table.
#[rustfmt::skip]
static TABLE: &[(Category, &[Row])] = &[
    (Category::Start, &[
        ("on_run", Head, "実行したとき", "「実行」を押すと、この下を上から順に行う。いくつあってもよく、同時に進む"),
        ("on_key", Head, "キー {key:pick.key=space} が押されたとき", "舞台を選んだ状態でキーを押すと始まる"),
        ("on_click", Head, "{thing:thing=箱} がクリックされたとき", "舞台の中のその物をクリックすると始まる"),
        ("on_signal", Head, "合図 {signal:signal=合図1} を受けたとき", "同じ名前の合図が送られると始まる"),
        ("on_when", Head, "{cond:truth} になったとき", "条件が「いいえ」から「はい」に変わるたびに始まる。毎コマ調べる"),
        ("on_every", Head, "{secs:num=1} 秒ごとに", "舞台の時間で、その間隔ごとに始まる。前の回が終わっていなければ、その回は飛ばす"),
        ("on_hit", Head, "{a:thing=玉} と {b:thing=箱} が触れたとき", "物理で動く二つの物が触れ始めるたびに始まる。片方に「地面」と書ける"),
        ("send", Step, "合図 {signal:signal=合図1} を送る", "受ける側を始めて、待たずに次へ進む"),
        ("send_wait", Step, "合図 {signal:signal=合図1} を送って終わるまで待つ", "受けた側が全部終わってから次へ進む"),
    ]),
    (Category::Flow, &[
        ("wait", Step, "{secs:num=1} 秒待つ", "舞台の時間で待つ"),
        ("next_frame", Step, "次のコマまで待つ", "一コマ（既定は 1/30 秒）だけ待つ。くり返しの中に入れると、動きが一コマずつ見える"),
        ("wait_until", Step, "{cond:truth} になるまで待つ", "毎コマ調べる"),
        ("repeat", Step, "{n:num=10} 回くり返す {!body}", "中に待つブロックが無ければ、全部の回が一コマのうちに終わる"),
        ("count", Step, "{var:var} を {from:num=1} から {to:num=10} まで {step:num=1} ずつ変えてくり返す {!body}", "変数が数えながら変わる。減らすときは負の数を入れる"),
        ("each", Step, "{list:list} の中身を一つずつ {var:var} に入れてくり返す {!body}", "始めたときのリストの中身を使う"),
        ("while", Step, "{cond:truth} の間くり返す {!body}", "条件が「いいえ」になると抜ける"),
        ("forever", Last, "ずっとくり返す {!body}", "一回ごとに一コマ進む"),
        ("if", Step, "もし {cond:truth} なら {!then}", "条件が「はい」のときだけ行う"),
        ("if_else", Step, "もし {cond:truth} なら {!then} そうでなければ {!else}", "条件でどちらかを行う"),
        ("break", Last, "くり返しを抜ける", "いちばん内側のくり返しを終える"),
        ("continue", Last, "次の回へ進む", "いちばん内側のくり返しの残りを飛ばす"),
        ("stop", Last, "{what:pick.stop=this} を止める", "この並び、ほかの並び、または全部を止める"),
        ("note", Step, "メモ {text:text=ここに説明を書く}", "何もしない。説明を書くためのブロック"),
    ]),
    (Category::Calc, &[
        ("arith", NUM, "{a:num=1} {op:pick.arith=add} {b:num=1}", "足す、引く、掛ける、割る、余り、べき乗"),
        ("compare", TRUTH, "{a:any=1} {op:pick.compare=lt} {b:any=2}", "二つの値を比べる。大小は数として比べる"),
        ("logic", TRUTH, "{a:truth} {op:pick.logic=and} {b:truth}", "両方、どちらか、片方だけ"),
        ("not", TRUTH, "{a:truth} ではない", "「はい」と「いいえ」を逆にする"),
        ("truth", TRUTH, "{v:pick.truth=1}", "はい、または、いいえ"),
        ("math", NUM, "{f:pick.math=sqrt} （{x:num=2}）", "平方根、三角関数（角は度）、対数など"),
        ("round", NUM, "{x:num=3.14159} を小数 {digits:num=2} 桁に丸める", "四捨五入"),
        ("random", NUM, "{a:num=0} から {b:num=1} までの乱数", "一様な小数の乱数。プロジェクトの「乱数の種」が同じなら、毎回同じ並びになる"),
        ("random_int", NUM, "{a:num=1} から {b:num=6} までの整数の乱数", "両端を含む"),
        ("pick_max", NUM, "{a:num=1} と {b:num=2} の {which:pick.minmax=max}", "大きい方か小さい方"),
        ("limit", NUM, "{x:num=1} を {lo:num=0} から {hi:num=1} に収める", "はみ出した分を端にそろえる"),
        ("remap", NUM, "{x:num=0.5} を {a:num=0}〜{b:num=1} から {c:num=0}〜{d:num=100} に写す", "範囲の中の割合を保って、別の範囲の値にする"),
        ("choose", ANY, "{cond:truth} なら {a:any=1} ちがえば {b:any=0}", "条件で値を選ぶ"),
        ("angle", NUM, "横 {x:num=1} 縦 {y:num=1} の向きの角", "度。横が正の向きを 0 として、左回り"),
    ]),
    (Category::Text, &[
        ("join", TEXT, "{a:any=こんにちは} と {b:any=echo} をつなぐ", "文字をつなげる。数も入れられる"),
        ("text_len", NUM, "{t:any=echo} の文字数", "空白も数える"),
        ("text_at", TEXT, "{t:any=echo} の {n:num=1} 番目の文字", "先頭が 1。無ければ空"),
        ("text_part", TEXT, "{t:any=echo} の {a:num=1} 番目から {b:num=2} 番目まで", "両端を含む"),
        ("text_has", TRUTH, "{t:any=echo} に {part:any=ch} が含まれる", "大文字と小文字は区別する"),
        ("text_replace", TEXT, "{t:any=echo} の {a:any=e} を {b:any=E} に置き換える", "全部の箇所を置き換える"),
        ("text_num", NUM, "{t:any=12.5} を数として読む", "読めなければそこで止まり、「問題」に出る"),
        ("text_is_num", TRUTH, "{t:any=12.5} は数として読める", "読む前に調べる"),
    ]),
    (Category::Data, &[
        ("var", ANY, "{var:var}", "変数の値"),
        ("var_set", Step, "{var:var} を {value:any=0} にする", "変数に値を入れる"),
        ("var_add", Step, "{var:var} を {by:num=1} だけ増やす", "減らすときは負の数を入れる"),
        ("list_add", Step, "{list:list} の最後に {value:any=1} を加える", "リストを一つ長くする"),
        ("list_insert", Step, "{list:list} の {n:num=1} 番目に {value:any=1} を差し込む", "後ろは一つずつずれる"),
        ("list_set", Step, "{list:list} の {n:num=1} 番目を {value:any=1} にする", "その番目が無いと「問題」に出る"),
        ("list_remove", Step, "{list:list} の {n:num=1} 番目を除く", "後ろは一つずつ詰まる"),
        ("list_clear", Step, "{list:list} を空にする", "全部除く"),
        ("list_split", Step, "{list:list} を {t:text=赤,青,緑} を {by:text=,} で区切ったものにする", "文字を分けて入れる"),
        ("list_sort", Step, "{list:list} を {order:pick.order=up} 順に並べる", "全部が数なら数として、そうでなければ文字として並べる"),
        ("list_get", ANY, "{list:list} の {n:num=1} 番目", "先頭が 1"),
        ("list_len", NUM, "{list:list} の長さ", "入っている数"),
        ("list_has", TRUTH, "{list:list} に {value:any=1} がある", "同じ値を探す"),
        ("list_find", NUM, "{list:list} の中の {value:any=1} の番目", "無ければ 0"),
        ("list_sum", NUM, "{list:list} の {f:pick.fold=sum}", "合計、平均、最大、最小"),
        ("list_all", ANY, "{list:list} 全体", "表示するときや、関数に渡すとき"),
    ]),
    (Category::Function, &[
        ("return", Last, "{value:any=0} を返して終わる", "関数の答えを決めて、呼んだ所に戻る"),
    ]),
    (Category::Thing, &[
        ("put_shape", Step, "{shape:pick.shape=box} {name:text=箱} を x {x:num=0} y {y:num=0.5} z {z:num=0} に置く 幅 {w:num=1} 高さ {h:num=1} 奥行き {d:num=1}", "長さは m。y が上で、地面が 0。位置は形の中心。同じ名前の物があれば置き換える"),
        ("put_phenomenon", Step, "{id:pick.phenomenon=candle} {name:text=ろうそく} を x {x:num=0} y {y:num=0} z {z:num=0} に置く", "echo の現象の一覧から選んで置く。炎、水、木、雲、結晶、星など。位置は現象の足元。時間で変わる現象は、途中の姿で置かれる"),
        ("put_on", Step, "{id:pick.phenomenon=campfire} {name:text=火} を {thing:thing=箱} に重ねる", "現象を、物の足元に置き、その物についていかせる。大きさは変えない"),
        ("put_lamp", Step, "{lamp:pick.lamp=ball} {name:text=明かり} を x {x:num=0} y {y:num=3} z {z:num=0} に置く 光束 {lumens:num=800} lm 色温度 {kelvin:num=2700} K 大きさ {size:num=0.1} m", "一般的な 60 W 形の電球が約 800 lm"),
        ("lamp_set", Step, "{thing:thing=明かり} を光束 {lumens:num=800} lm 色温度 {kelvin:num=2700} K にする", "置いた明かりを変える。くり返しに入れると、ちらつかせられる"),
        ("lamp_color", Step, "{thing:thing=明かり} の光を {color:color=#ffb46b} にする", "色付きの明かり。光束はそのまま"),
        ("put_model", Step, "モデル {model:pick.model=} {name:text=モデル} を x {x:num=0} y {y:num=0} z {z:num=0} に置く", "「ファイル」から取り込んだ GLB、OBJ などの形"),
        ("put_place", Step, "{place:pick.place=meadow} を背景にする", "部屋や草地など、場所ごと置く。名前は「背景」になる"),
        ("copy", Step, "{thing:thing=箱} の写しを {name:text=箱2} という名前で作る", "同じ場所に同じ物を作る。物理の状態は写さない"),
        ("remove", Step, "{thing:thing=箱} を消す", "舞台から取り除く"),
        ("remove_all", Step, "全部の物を消す", "空とカメラはそのまま残る"),
        ("show", Step, "{thing:thing=箱} を {on:pick.show=1}", "見えるようにする、または隠す。隠しても物理では動く"),
        ("follow", Step, "{a:thing=火} を {b:thing=箱} についていかせる", "今の位置の差を保って、一緒に動く"),
        ("unfollow", Step, "{a:thing=火} を離す", "ついていくのをやめる"),
        ("exists", TRUTH, "{thing:thing=箱} がある", "その名前の物が舞台にある"),
        ("things", NUM, "物の数", "舞台にある物の数"),
        ("last_clicked", TEXT, "最後にクリックした物", "名前。まだ無ければ空"),
    ]),
    (Category::Phenomenon, &[
        ("ph_view", Step, "{thing:thing=ろうそく} を見本の眺めにする", "カメラ、空、置き場所を、その現象がよく見えるように決めた見本に合わせる"),
        ("ph_set", Step, "{thing:thing=ろうそく} の {input:pick.input=} を {value:num=1} にする", "現象の入力を変える。範囲の外の値は端にそろえる"),
        ("ph_reset", Step, "{thing:thing=ろうそく} の入力を現実の値に戻す", "入力を全部、既定の値にする"),
        ("ph_time", Step, "{thing:thing=ろうそく} を始まりから {secs:num=0} 秒の姿にする", "時間で変わる現象の、見たい瞬間を決める"),
        ("ph_play", Step, "{thing:thing=ろうそく} の時間を {rate:num=1} 倍の速さで進める {end:pick.end=hold}", "「始まりから」で時間を決めていなければ、始めから進む。一コマごとに計算し直すので、重い現象では描画が遅くなる"),
        ("ph_pause", Step, "{thing:thing=ろうそく} の時間を止める", "今の姿で止める"),
        ("ph_get", NUM, "{thing:thing=ろうそく} の {input:pick.input=}", "現象の入力の今の値"),
        ("ph_now", NUM, "{thing:thing=ろうそく} の時間", "始まりからの秒"),
        ("ph_length", NUM, "{thing:thing=ろうそく} の長さ", "始まりから終わりまでの秒。時間で変わらない現象は 0"),
    ]),
    (Category::Material, &[
        ("mat_color", Step, "{thing:thing=箱} を {color:color=#c8553d} のつや消しにする", "その色に見える反射率の面。「地面」にも使える"),
        ("mat_image", Step, "{thing:thing=箱} に画像 {image:pick.image=} を貼る", "「ファイル」から取り込んだ画像を、つや消しの面の色にする"),
        ("mat_finish", Step, "{thing:thing=箱} の素材を {finish:pick.finish=oak} にする", "木、石、布、シャボン膜、赤熱した鉄など、echo の素材の一覧から選ぶ"),
        ("mat_input", Step, "{thing:thing=箱} の素材の {input:pick.finish_input=} を {value:num=1} にする", "素材の入力を変える"),
        ("mat_metal", Step, "{thing:thing=箱} を {metal:pick.metal=Au} にする 粗さ {rough:num=0.2}", "実測の屈折率を持つ金属。粗さは 0 が鏡、1 がざらざら"),
        ("mat_clear", Step, "{thing:thing=箱} を透明な {clear:pick.clear=N-BK7} にする 粗さ {rough:num=0}", "ガラス、水、氷。実測の分散で屈折する"),
        ("mat_tint", Step, "{thing:thing=箱} の中を {dist:num=0.1} m 進むと {color:color=#7fc8a9} になるようにする", "透明な物の中の吸収。先に「透明な…にする」を使う"),
        ("mat_cloudy", Step, "{thing:thing=箱} の中を {dist:num=0.02} m ごとに一回散らばるように濁らせる", "牛乳やすりガラスの中のような散乱。先に「透明な…にする」を使う"),
        ("mat_surface", Step, "{thing:thing=箱} の表面を実測の {surface:pick.surface=sand_del2_dry} にする", "砂、葉、雪などの、測った反射率"),
        ("mat_glow", Step, "{thing:thing=箱} を {kelvin:num=2700} K の色で {nits:num=1000} cd/m² に光らせる", "昼の白い紙が約 10000、画面が約 200。0 で消える"),
        ("mat_screen", Step, "{thing:thing=箱} を {color:color=#66ccff} の光で {nits:num=300} cd/m² に光らせる", "画面やネオンのような色付きの光"),
    ]),
    (Category::Motion, &[
        ("move_to", Step, "{thing:thing=箱} を x {x:num=0} y {y:num=0.5} z {z:num=0} に動かす", "すぐに移す"),
        ("move_by", Step, "{thing:thing=箱} を x {x:num=0.1} y {y:num=0} z {z:num=0} だけ動かす", "今の場所から"),
        ("glide", Step, "{thing:thing=箱} を {secs:num=1} 秒かけて x {x:num=1} y {y:num=0.5} z {z:num=0} へ動かす", "着くまで待つ。速さは一定"),
        ("set_axis", Step, "{thing:thing=箱} の {axis:pick.axis=x} を {v:num=0} にする", "一つの向きだけ変える"),
        ("forward", Step, "{thing:thing=箱} を前へ {dist:num=0.1} m 進める", "前は、回す前の z の向き"),
        ("turn_to", Step, "{thing:thing=箱} の向きを x {x:num=0} y {y:num=0} z {z:num=0} 度にする", "x、y、z の順に回した向き"),
        ("turn_by", Step, "{thing:thing=箱} を {axis:pick.axis=y} の軸で {deg:num=15} 度回す", "世界の軸のまわりに、今の向きから回す"),
        ("face", Step, "{thing:thing=箱} を {to:thing=玉} の方へ向ける", "前（z の向き）が相手を指す"),
        ("scale_to", Step, "{thing:thing=箱} の大きさを {k:num=1} 倍にする", "置いたときの大きさに対する倍率。現象も模型として拡大する"),
        ("on_top", Step, "{a:thing=玉} を {b:thing=箱} の上に載せる", "大きさから高さを決める"),
        ("prop", NUM, "{thing:thing=箱} の {prop:pick.prop=x}", "位置、向き、大きさ、速さなど"),
        ("distance", NUM, "{a:thing=箱} と {b:thing=玉} の距離", "中心の間、m"),
    ]),
    (Category::Physics, &[
        ("phys_on", Step, "{thing:thing=玉} を重さ {mass:num=1} kg の動く物にする", "重力で落ち、ぶつかり、転がる（剛体）。箱と球は形のとおり、ほかの形は外側を囲む箱としてぶつかる。現象は動かせない"),
        ("phys_fixed", Step, "{thing:thing=箱} を固定した物にする", "動かないが、ほかの物はぶつかる"),
        ("phys_off", Step, "{thing:thing=玉} の物理をやめる", "今の場所で止まる"),
        ("phys_surface", Step, "{thing:thing=玉} の表面を 弾み {e:num=0.5} 静止摩擦 {s:num=0.5} 動摩擦 {k:num=0.4} にする", "弾みは 0〜1。ぶつかる二つの、弾みは小さい方、摩擦は相乗平均を使う"),
        ("push", Step, "{thing:thing=玉} を x {x:num=0} y {y:num=0} z {z:num=-1} N·s で打つ", "力積。1 kg の物なら、その数だけ速さ（m/s）が変わる"),
        ("force", Step, "{thing:thing=玉} に x {x:num=0} y {y:num=0} z {z:num=0} N の力をかけ続ける", "変えるまで続く。0 でやめる"),
        ("velocity", Step, "{thing:thing=玉} の速さを x {x:num=0} y {y:num=0} z {z:num=0} m/s にする", "動きを直接決める"),
        ("spin", Step, "{thing:thing=玉} の回る速さを x {x:num=0} y {y:num=0} z {z:num=0} 度/秒にする", "軸ごとの回る速さ"),
        ("spring", Step, "{a:thing=玉} と {b:thing=箱} をばねでつなぐ 強さ {k:num=50} N/m 抵抗 {c:num=0.5} N·s/m 長さ {len:num=1} m", "中心どうしをつなぐ"),
        ("rope", Step, "{a:thing=玉} と {b:thing=箱} を長さ {len:num=1} m のひもでつなぐ", "たるむが、伸びない。振り子が作れる"),
        ("unlink", Step, "{a:thing=玉} と {b:thing=箱} のつなぎを外す", "ばねとひもを外す"),
        ("drag", Step, "{thing:thing=玉} に空気の抵抗を {on:pick.onoff=1}", "静かな空気の中の抗力。球は 0.47、箱は 1.05 の抗力係数（乱れた流れの標準の値）を使う"),
        ("floor", Step, "地面にぶつかるのを {on:pick.onoff=1}", "高さ 0 の面。切ると下へ落ち続ける"),
        ("touching", TRUTH, "{a:thing=玉} と {b:thing=箱} が触れている", "物理の物どうし。片方に「地面」と書ける"),
    ]),
    (Category::Sky, &[
        ("sky_sun", Step, "晴れた空で太陽の高さ {elevation:num=40} 度 向き {azimuth:num=140} 度にする", "大気の散乱から空の色を計算する。向きは x から z へ測る。その場所の太陽が届く高さまで"),
        ("sky_when", Step, "北緯 {lat:num=35.68} 東経 {lon:num=139.77} 日時 {utc:text=2026-04-20T00:30:00Z} の空にする", "日時は世界時（日本の時刻から 9 時間引く）。夜は選べない"),
        ("sky_uniform", Step, "全体が {nits:num=5000} cd/m² の白い空にする", "曇り空や撮影用の幕のような、むらのない光"),
        ("sky_black", Step, "外の光を無くす", "明かりや炎だけの場面に"),
        ("sky_space", Step, "空気の無い宇宙で太陽の高さ {elevation:num=30} 度 向き {azimuth:num=140} 度にする", "黒い空と太陽だけ"),
        ("sky_image", Step, "画像 {image:pick.image=} を周りの景色にする 白の明るさ {nits:num=5000} cd/m² 回転 {turn:num=0} 度", "「ファイル」から取り込んだ、上下 180 度・左右 360 度の画像"),
        ("sky_far", Step, "見通しを {km:num=40} km にする", "空気の中の塵で遠くがかすむ。晴れた空のときだけ効く"),
        ("ground_on", Step, "地面を {color:color=#9e9e9e} の平らな面にする", "高さ 0 で、どこまでも続く。素材のブロックで「地面」と書けば変えられる"),
        ("ground_off", Step, "地面を無くす", "見える面だけを無くす。物理の地面は「地面にぶつかる」で切る"),
        ("air_on", Step, "全部の物が一つの空気を分け合うようにする 気温 {celsius:num=20} °C 湿度 {humidity:num=50} %", "熱い物の上に空気が昇り、煙と湯気が流れる。計算は重い"),
        ("air_off", Step, "分け合う空気をやめる", "現象ごとの空気に戻す"),
        ("air_wind", Step, "風を x {x:num=1} z {z:num=0} m/s にする", "分け合う空気の風。先に「一つの空気を分け合う」を使う"),
        ("air_haze", Step, "暖かい空気で光が曲がるのを {on:pick.onoff=1}", "陽炎。分け合う空気だけ"),
        ("air_time", Step, "分け合う空気が動いた時間を {secs:num=5} 秒にする", "くり返しの中で増やすと、煙が流れていく。一コマごとに計算し直す"),
        ("air_box", Step, "分け合う空気の範囲を 幅 {w:num=4} 高さ {h:num=4} 奥行き {d:num=4} m にする 細かさ {cells:num=72}", "原点の上の箱。使わなければ、物のまわりを自動で囲む。細かさは長い辺の分割の数"),
        ("air_open", Step, "分け合う空気の横から新しい空気が入るのを {on:pick.onoff=1}", "切ると、横へ同じ場面が続いているとみなす"),
        ("air_layers", Step, "よく混ざった空気を高さ {m:num=1000} m までにし その上を 1 km ごとに {k:num=5} K 暖かくする", "上の安定した層で煙や雲が止まる。先に「一つの空気を分け合う」を使う"),
    ]),
    (Category::Camera, &[
        ("cam_to", Step, "カメラを x {x:num=3} y {y:num=1.7} z {z:num=4} に置く", "見ている点はそのまま"),
        ("cam_look", Step, "カメラを x {x:num=0} y {y:num=0.5} z {z:num=0} に向ける", "その点が真ん中に写り、ピントも合う"),
        ("cam_look_at", Step, "カメラを {thing:thing=箱} に向ける", "今の場所から、物の真ん中を見る"),
        ("cam_frame", Step, "カメラに {thing:thing=箱} の全体を入れる", "向きは変えずに、離れる距離を決める"),
        ("cam_follow", Step, "カメラを {thing:thing=箱} に向け続ける", "毎コマ、物の方を向く"),
        ("cam_unfollow", Step, "カメラを向け続けるのをやめる", "今の向きで止まる"),
        ("cam_orbit", Step, "カメラを見ている点のまわりに {deg:num=10} 度回す", "上から見て左回り"),
        ("cam_glide", Step, "カメラを {secs:num=2} 秒かけて x {x:num=3} y {y:num=1.7} z {z:num=4} へ動かす", "着くまで待つ"),
        ("cam_lens", Step, "レンズを {mm:num=50} mm にする", "大きいほど望遠。撮像面の幅は 36 mm"),
        ("cam_sensor", Step, "撮像面の幅を {mm:num=36} mm にする", "36 が 35 mm 判。小さいと同じレンズでも狭く写る"),
        ("cam_f", Step, "絞りを f/{f:num=8} にする", "小さいほど、ピントの合わない所がぼける"),
        ("cam_focus", Step, "ピントを {m:num=0} m に合わせる", "0 にすると、見ている点に合わせる"),
        ("cam_roll", Step, "カメラを {deg:num=0} 度傾ける", "見ている向きのまわりの傾き"),
        ("cam_polarizer", Step, "偏光フィルターを {on:pick.onoff=1} 角度 {deg:num=0} 度", "水面やガラスの反射、空の青さが変わる"),
        ("cam_auto", Step, "露出を自動にする 補正 {ev:num=0} 段", "写真の明るさをカメラが決める"),
        ("cam_shutter", Step, "シャッターを {secs:num=0.01} 秒 ISO {iso:num=100} にする", "明るさを自分で決める"),
        ("cam_white", Step, "白の基準を {kelvin:num=0} K にする", "0 なら自動。電球は約 2700、昼は約 5500"),
        ("cam_develop", Step, "現像の {what:pick.develop=glare} を {v:num=1} にする", "レンズのにじみ（%）、ざらつき除去、明暗差の圧縮"),
        ("cam_tone", Step, "階調を {tone:pick.tone=Camera} にする", "明るさを画面の値に直す曲線"),
        ("cam_get", NUM, "カメラの {what:pick.camera=x}", "位置やレンズの値"),
    ]),
    (Category::Output, &[
        ("say", Step, "{text:any=こんにちは} と記録に書く", "右下の「記録」に出る"),
        ("caption", Step, "舞台の下に {text:any=字幕} と出す", "空にすると消える。写真には写らない"),
        ("ask", Step, "{text:text=名前は？} と聞いて、答えを {var:var} に入れる", "答えるまで待つ"),
        ("photo", Step, "写真 {name:text=写真} を {spp:num=64} 回重ねて撮る", "echo で最後まで計算して PNG に保存する。回数が多いほどざらつきが減る。撮り終わるまで舞台の時間は止まる"),
        ("film_on", Step, "ここから一コマずつ {name:text=動画} に保存する {spp:num=32} 回重ね", "コマごとに番号の付いた PNG になる。動画にまとめるのは別の道具で行う"),
        ("film_off", Step, "コマの保存を終える", "「一コマずつ保存する」を終える"),
        ("size", Step, "写真の大きさを {w:num=1280} × {h:num=720} にする", "ピクセル。舞台の縦横の比も変わる"),
    ]),
    (Category::Sense, &[
        ("time", NUM, "始めてからの秒", "舞台の時間"),
        ("frame", NUM, "始めてからのコマ数", "一コマは既定で 1/30 秒"),
        ("frame_secs", NUM, "一コマの秒", "速さを掛けて、一コマに動く量を出すときに使う"),
        ("key_down", TRUTH, "キー {key:pick.key=space} が押されている", "今、押されているか"),
        ("mouse_down", TRUTH, "舞台が押されている", "舞台の上でボタンが押されているか"),
        ("mouse", NUM, "指している所の {what:pick.mouse=x}", "指している先の地面の x と z（m）、または舞台の中の割合（0〜1）"),
    ]),
    (Category::World, &[
        ("world_set", Step, "{param:pick.param=env.planet.surface_gravity} を {value:num=1.62} にする", "物理の定数や法則の値を変える。単位は SI。使える伝わり方の一つ目を使い、範囲の外なら「問題」に出る"),
        ("world_scale", Step, "{param:pick.param=env.planet.surface_gravity} を現実の {k:num=0.5} 倍にする", "現実の値に対する倍率"),
        ("world_reset", Step, "{param:pick.param=env.planet.surface_gravity} を現実に戻す", "一つだけ戻す"),
        ("world_real", Step, "全部を現実に戻す", "変えた値を全部やめる"),
        ("world_get", NUM, "{param:pick.param=env.planet.surface_gravity} の値", "今の世界の値、SI 単位"),
    ]),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_sound() {
        let mut seen = std::collections::HashSet::new();
        for s in all() {
            assert!(seen.insert(s.id), "{} twice", s.id);
            assert!(!s.about.is_empty());
            let mut keys = std::collections::HashSet::new();
            for p in &s.pieces {
                let key = match p {
                    Piece::Slot { key, .. } | Piece::Body(key) => key,
                    Piece::Words(_) => continue,
                };
                assert!(keys.insert(key.clone()), "{}: {key}", s.id);
            }
            if matches!(s.kind, Kind::Value(_) | Kind::Head) {
                assert!(!s.pieces.iter().any(|p| matches!(p, Piece::Body(_))));
            }
        }
        for c in Category::ALL {
            assert!(all().iter().any(|s| s.category == c), "{c:?}");
        }
    }
}
