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
    /// Formulas of the place and the wavelength, and grids.
    Field,
    /// Smoke, flames and glowing gas.
    Gas,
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
    pub const ALL: [Self; 17] = [
        Self::Start,
        Self::Flow,
        Self::Field,
        Self::Thing,
        Self::Material,
        Self::Gas,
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
            Self::Thing => "形",
            Self::Field => "式と場",
            Self::Gas => "気体",
            Self::Motion => "動き",
            Self::Material => "素材",
            Self::Physics => "物理",
            Self::Sky => "空と地面",
            Self::Camera => "カメラ",
            Self::Output => "撮影と表示",
            Self::Sense => "調べる",
            Self::World => "もしも",
        }
    }

    /// Colour, sRGB.
    pub fn color(self) -> [u8; 3] {
        match self {
            Self::Start => [224, 146, 10],
            Self::Flow => [234, 104, 38],
            Self::Calc => [56, 162, 78],
            Self::Text => [16, 156, 164],
            Self::Data => [234, 82, 134],
            Self::Function => [188, 84, 214],
            Self::Thing => [36, 138, 248],
            Self::Field => [234, 74, 74],
            Self::Gas => [174, 116, 188],
            Self::Motion => [76, 108, 250],
            Self::Material => [178, 118, 58],
            Self::Physics => [128, 92, 244],
            Self::Sky => [20, 156, 214],
            Self::Camera => [100, 126, 152],
            Self::Output => [16, 162, 128],
            Self::Sense => [126, 148, 30],
            Self::World => [214, 58, 164],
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
    /// Number that may differ from place to place: a number, blocks, or a formula in words
    /// ([`crate::formula`]).
    Field,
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
            Self::Field => matches!(t, Ty::Num | Ty::Truth | Ty::Any),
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
        "field" => Take::Field,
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
            Take::Any | Take::Field => default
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
        ("on_click", Head, "{thing:thing=物} がクリックされたとき", "舞台の中のその物をクリックすると始まる"),
        ("on_signal", Head, "合図 {signal:signal=合図1} を受けたとき", "同じ名前の合図が送られると始まる"),
        ("on_when", Head, "{cond:truth} になったとき", "条件が「いいえ」から「はい」に変わるたびに始まる。毎コマ調べる"),
        ("on_every", Head, "{secs:num=1} 秒ごとに", "舞台の時間で、その間隔ごとに始まる。前の回が終わっていなければ、その回は飛ばす"),
        ("on_hit", Head, "{a:thing=玉} と {b:thing=物} が触れたとき", "物理で動く二つの物が触れ始めるたびに始まる。片方に「地面」と書ける"),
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
        ("add", NUM, "{a:num=1} + {b:num=1}", "足す"),
        ("sub", NUM, "{a:num=1} - {b:num=1}", "引く"),
        ("mul", NUM, "{a:num=1} * {b:num=1}", "掛ける"),
        ("div", NUM, "{a:num=1} / {b:num=1}", "割る"),
        ("rem", NUM, "{a:num=7} を {b:num=3} で割った余り", "0 以上で、割る数より小さい"),
        ("pow", NUM, "{a:num=2} の {b:num=3} 乗", "べき乗"),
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
        ("put_solid", Step, "{f:field=0.5-length(x,y,z)} が 0 より大きい所を {name:text=物} という形にして x {x:num=0} y {y:num=0.5} z {z:num=0} に置く 箱 {w:num=1.1} × {h:num=1.1} × {d:num=1.1} m 細かさ {cells:num=64}", "長さは m。y が上で、地面が 0。式の x・y・z は箱の真ん中から測る。箱からはみ出した所は平らに切れる。細かさは長い辺の分割の数。同じ名前の物があれば置き換える"),
        ("put_surface", Step, "u・v（0〜1）の面 x {fx:field=u-0.5} y {fy:field=0.1*sin(360*u)} z {fz:field=v-0.5} を {name:text=面} として x {x:num=0} y {y:num=0.5} z {z:num=0} に置く 細かさ {nu:num=64} × {nv:num=64}", "u と v を動かしたときの点が作る面。端どうしが重なれば閉じる。閉じた面だけが、中身のある物になる"),
        ("put_hull", Step, "点のリスト {list:list} を半径 {r:num=0.002} m の玉にして包む形を {name:text=物} として x {x:num=0} y {y:num=0} z {z:num=0} に置く", "リストには x、y、z を順に並べる。玉の半径が角の丸みになり、その分だけ外へ太る。八つの点で箱、二つで丸棒、一つで球。0 なら角がとがる"),
        ("put_faces", Step, "点のリスト {points:list} と三角形のリスト {faces:list} の形を {name:text=物} として x {x:num=0} y {y:num=0} z {z:num=0} に置く {smooth:num=0} 度より緩い折れはなめらかにする", "点は x、y、z を順に。三角形は点の番号（先頭が 1）を三つずつ、外から見て左回りに。形を自分で一から組み立てる。角度を大きくすると、つながった面が丸く見える"),
        ("put_model", Step, "モデル {model:pick.model=} {name:text=モデル} を x {x:num=0} y {y:num=0} z {z:num=0} に置く", "「ファイル」から取り込んだ GLB、OBJ などの形"),
        ("copy", Step, "{thing:thing=物} の写しを {name:text=物2} という名前で作る", "同じ場所に同じ物を作る。物理の状態は写さない"),
        ("remove", Step, "{thing:thing=物} を消す", "舞台から取り除く"),
        ("remove_all", Step, "全部の物を消す", "空とカメラはそのまま残る"),
        ("show", Step, "{thing:thing=物} を {on:pick.show=1}", "見えるようにする、または隠す。隠しても物理では動く"),
        ("follow", Step, "{a:thing=物} を {b:thing=玉} についていかせる", "今の位置の差を保って、一緒に動く"),
        ("unfollow", Step, "{a:thing=物} を離す", "ついていくのをやめる"),
        ("exists", TRUTH, "{thing:thing=物} がある", "その名前の物が舞台にある"),
        ("things", NUM, "物の数", "舞台にある物の数"),
        ("last_clicked", TEXT, "最後にクリックした物", "名前。まだ無ければ空"),
    ]),
    (Category::Field, &[
        ("field", ANY, "式 {f:field=x}", "中のブロックを、場所や波長で変わる一つの値にする。変数やリストに入れたり、関数に渡したりできる。作ったときの変数の値を写し取る"),
        ("x", NUM, "x", "計算している所の x（m）。物では、物の置いた点が 0。空では、見上げた向きの x"),
        ("y", NUM, "y", "計算している所の y（m）。上が正。空では、見上げた向きの y"),
        ("z", NUM, "z", "計算している所の z（m）。空では、見上げた向きの z"),
        ("nm", NUM, "波長", "計算している光の波長、nm。見えるのは約 400〜700"),
        ("u", NUM, "u", "「面」を作る式で、横の割合 0〜1"),
        ("v", NUM, "v", "「面」を作る式で、縦の割合 0〜1"),
        ("at_place", NUM, "{f:field=0} を（{x:field=x} {y:field=y} {z:field=z} {nm:field=nm}）の所で読む", "式の値を、別の場所や波長で調べる。くり返し模様、ゆがみ、となりのマスとの差が作れる。式の外でも使える"),
        ("noise", NUM, "乱れ（{x:field=x} {y:field=y} {z:field=z}） 大きさ {size:field=0.1} 種 {seed:field=1}", "場所でなめらかに変わる、でたらめな値。およそ −1〜1。大きさを変えて足し合わせると、雲や岩の細かさになる"),
        ("cells", NUM, "散らばった点の {what:pick.cells=near} （{x:field=x} {y:field=y} {z:field=z}） 大きさ {size:field=0.1} 種 {seed:field=1}", "空間にでたらめに散らばった点。いちばん近い点と二番目までの距離（大きさを 1 とした割合）、いちばん近い点の番号（0〜1）。粒、ひび、細胞が作れる"),
        ("smooth", NUM, "{x:num=0.5} が {a:num=0} から {b:num=1} へ変わる間を 0 から 1 へなめらかに", "範囲の外は 0 と 1。ぼかした境目に使う"),
        ("mix", NUM, "{a:field=0} と {b:field=1} を {t:field=0.5} の割合で混ぜる", "割合が 0 なら前、1 なら後ろ、間は直線。色どうしも混ぜられる"),
        ("length", NUM, "（{x:num=1} {y:num=1} {z:num=1}）の長さ", "原点からの距離"),
        ("bake", ANY, "{f:field=0} を 幅 {w:num=1} 高さ {h:num=1} 奥行き {d:num=1} m の箱で {nx:num=32} × {ny:num=32} × {nz:num=32} マスに写し取る 外は {edge:pick.edge=hold}", "式の値をマスごとに計算して、格子にする。結果も式として使える。前の格子から次の格子を作れば、波、熱、反応などの計算を自分で組める。箱の真ん中が原点"),
        ("fold", NUM, "{f:field=0} の {what:pick.fold=mean} 箱 {w:num=1} × {h:num=1} × {d:num=1} m {nx:num=32} × {ny:num=32} × {nz:num=1} マス", "箱の中のマスの真ん中で計算した値の、合計、平均、最大、最小"),
        ("curve", NUM, "表 {points:text=400:0.1, 500:0.4, 600:0.2} を {x:field=nm} で引く", "「値:答え」を並べた表。間は直線でつなぎ、端の外は端の値。自分で測ったスペクトルを入れられる"),
        ("data", NUM, "実測の {data:pick.data=Au.n}", "echo が持つ測定値。波長で変わる数"),
        ("color", NUM, "色 {color:color=#c8553d} の反射率", "昼の光の下でその色に見える、なめらかな反射率。波長で変わる数"),
        ("rgb", NUM, "赤 {r:field=0.8} 緑 {g:field=0.3} 青 {b:field=0.1} の反射率", "0〜1。画面の値ではなく、光の量に比例する値"),
        ("image", NUM, "画像 {image:pick.image=} の横 {u:field=x+0.5} 縦 {v:field=0.5-y} の {ch:pick.channel=rgb}", "「ファイル」から取り込んだ画像。横と縦は 0〜1 で、その先はくり返す。縦は上から"),
        ("planck", NUM, "{t:field=3000} K の黒体の放射", "プランクの式。W/(m²·sr·nm)。もしもの世界の定数に従う"),
        ("shine", NUM, "形が {f:field=1} の光で {nits:field=1000} cd/m² の放射", "光の色の形（波長の式）に、明るさを合わせる。昼の白い紙が約 10000、画面が約 200。W/(m²·sr·nm)"),
    ]),
    (Category::Material, &[
        ("mat_matte", Step, "{thing:thing=物} を不透明にする 反射率 {r:field=#c8553d} つやの屈折率 {n:num=1.5} 粗さ {rough:field=0.5}", "反射率は 0〜1 で、場所と波長の式。#rrggbb とも書ける。屈折率 1 はつや無し、塗装や木が約 1.5。粗さは 0 が鏡、1 がざらざら。「地面」にも使える"),
        ("mat_relief", Step, "{thing:thing=物} の表面に高さ {h:field=0.001*noise(x*50,y*50,z*50)} m の凹凸をつける", "不透明な物だけ。輪郭は変えずに、面の傾きを変える。大きな凹凸は形の式で作る"),
        ("mat_through", Step, "{thing:thing=物} に当たった光の {k:num=0.3} を裏へ通す", "葉や紙。不透明な物だけ"),
        ("mat_cloth", Step, "{thing:thing=物} を布にする すき間 {open:num=0.02} まっすぐ抜ける {ahead:num=0.1} 広がり {spread:num=15} 度 毛羽 {fuzz:num=0.05}", "すき間と抜ける割合は 0〜1、毛羽は光の通りにくさ。不透明な物だけ"),
        ("mat_conductor", Step, "{thing:thing=物} を金属にする n {n:field=data(\"Fe.n\")} k {k:field=data(\"Fe.k\")} 粗さ {rough:num=0.2}", "複素屈折率 n + ik を波長の式で決める。実測の値も、自分で決めた値も使える"),
        ("mat_grooves", Step, "{thing:thing=物} に溝を刻む 間隔 {pitch:num=1600} nm 深さ {depth:num=150} nm 溝の割合 {duty:num=0.35} {ways:pick.ways=straight} 軸 x {x:num=1} y {y:num=0} z {z:num=0}", "光の波長に近い溝は、色を分ける（回折）。まっすぐな溝では軸が溝を横切る向き、円い溝では円の軸。金属だけ"),
        ("mat_glass", Step, "{thing:thing=物} を透明にする 屈折率 {n:field=1.5} 粗さ {rough:num=0}", "閉じた形だけ。屈折率を波長の式にすると、虹のように色が分かれる"),
        ("mat_inside", Step, "{thing:thing=物} の中 吸収 {a:field=0} 1/m 散乱 {s:field=0} 1/m 前へ散る度合い {g:num=0}", "透明な物の中身。1 m 進む間に吸われる・散らばる割合の目安で、波長の式。度合いは −1〜1"),
        ("mat_dye", Step, "{thing:thing=物} を蛍光にする 反射率 {r:field=0.1} 吸収 {a:field=smooth(520,480,nm)*0.8} 出る光 {e:field=exp(-((nm-540)/25)^2)} 効率 {yield:num=0.9}", "短い波長の光を吸って、長い波長の光を出す。どれも波長の式。効率は光の粒の割合"),
        ("mat_back", Step, "{thing:thing=物} を来た方へ光を返す面にする 反射率 {r:field=0.5} 広がり {deg:num=1} 度", "道路標識や反射材"),
        ("mat_filter", Step, "{thing:thing=物} を光を {t:field=0.5} だけ通す薄い膜にする", "色ガラスやセロハン。波長の式"),
        ("mat_polarizer", Step, "{thing:thing=物} を偏光板にする 軸 x {x:num=1} y {y:num=0} z {z:num=0}", "二枚を重ねて回すと暗くなる"),
        ("mat_retarder", Step, "{thing:thing=物} を光を遅らせる膜にする 差 {d:field=300} nm 軸 x {x:num=1} y {y:num=1} z {z:num=0}", "二枚の偏光板にはさむと色が付く。差は場所の式"),
        ("mat_film", Step, "{thing:thing=物} に薄い膜を重ねる 屈折率 {n:field=1.33} 吸収 {k:field=0} 厚さ {d:field=400} nm", "シャボン膜、油、反射防止、焼けた鉄の色。厚さは場所の式。重ねるたびに外側へ増える。透明な物の屈折率を 1 にすると、膜だけになる"),
        ("mat_film_off", Step, "{thing:thing=物} の膜を全部はがす", "下の素材はそのまま"),
        ("mat_shine", Step, "{thing:thing=物} を光らせる 放射 {f:field=shine(1,1000)} W/(m²·sr·nm)", "場所と波長の式。0 で消える。「形が…の光」や「黒体の放射」と一緒に使う"),
        ("mat_heat", Step, "{thing:thing=物} の温度を {t:field=1200} K にする", "熱い物は、吸収する分だけ自分で光る。場所の式。0 でやめる"),
    ]),
    (Category::Motion, &[
        ("move_to", Step, "{thing:thing=物} を x {x:num=0} y {y:num=0.5} z {z:num=0} に動かす", "すぐに移す"),
        ("move_by", Step, "{thing:thing=物} を x {x:num=0.1} y {y:num=0} z {z:num=0} だけ動かす", "今の場所から"),
        ("glide", Step, "{thing:thing=物} を {secs:num=1} 秒かけて x {x:num=1} y {y:num=0.5} z {z:num=0} へ動かす", "着くまで待つ。速さは一定"),
        ("set_axis", Step, "{thing:thing=物} の {axis:pick.axis=x} を {v:num=0} にする", "一つの向きだけ変える"),
        ("forward", Step, "{thing:thing=物} を前へ {dist:num=0.1} m 進める", "前は、回す前の z の向き"),
        ("turn_to", Step, "{thing:thing=物} の向きを x {x:num=0} y {y:num=0} z {z:num=0} 度にする", "x、y、z の順に回した向き"),
        ("turn_about", Step, "{thing:thing=物} を x {x:num=0} y {y:num=1} z {z:num=0} の向きの軸で {deg:num=15} 度回す", "世界の軸のまわりに、今の向きから回す"),
        ("face", Step, "{thing:thing=物} を {to:thing=玉} の方へ向ける", "前（z の向き）が相手を指す"),
        ("scale_axes", Step, "{thing:thing=物} の大きさを x {x:num=1} y {y:num=1} z {z:num=1} 倍にする", "置いたときの大きさに対する、物自身の軸ごとの倍率。素材の模様も一緒に伸びる"),
        ("on_top", Step, "{a:thing=玉} を {b:thing=物} の上に載せる", "大きさから高さを決める"),
        ("prop", NUM, "{thing:thing=物} の {prop:pick.prop=x}", "位置、向き、大きさ、体積、表面積、速さなど"),
        ("distance", NUM, "{a:thing=物} と {b:thing=玉} の距離", "中心の間、m"),
    ]),
    (Category::Physics, &[
        ("phys_on", Step, "{thing:thing=玉} を重さ {mass:num=1} kg の動く物にする 当たる形 {hull:pick.hull=box}", "重力で落ち、ぶつかり、転がる（剛体）。当たるのは、形を囲む箱か球。重さは「体積」に密度を掛けて決められる"),
        ("phys_fixed", Step, "{thing:thing=物} を固定した物にする 当たる形 {hull:pick.hull=box}", "動かないが、ほかの物はぶつかる"),
        ("phys_off", Step, "{thing:thing=玉} の物理をやめる", "今の場所で止まる"),
        ("phys_surface", Step, "{thing:thing=玉} の表面を 弾み {e:num=0.5} 静止摩擦 {s:num=0.5} 動摩擦 {k:num=0.4} にする", "弾みは 0〜1。ぶつかる二つの、弾みは小さい方、摩擦は相乗平均を使う"),
        ("push", Step, "{thing:thing=玉} を x {x:num=0} y {y:num=0} z {z:num=-1} N·s で打つ", "力積。1 kg の物なら、その数だけ速さ（m/s）が変わる"),
        ("force", Step, "{thing:thing=玉} に x {x:num=0} y {y:num=0} z {z:num=0} N の力をかけ続ける", "変えるまで続く。0 でやめる"),
        ("velocity", Step, "{thing:thing=玉} の速さを x {x:num=0} y {y:num=0} z {z:num=0} m/s にする", "動きを直接決める"),
        ("spin", Step, "{thing:thing=玉} の回る速さを x {x:num=0} y {y:num=0} z {z:num=0} 度/秒にする", "軸ごとの回る速さ"),
        ("spring", Step, "{a:thing=玉} と {b:thing=物} をばねでつなぐ 強さ {k:num=50} N/m 抵抗 {c:num=0.5} N·s/m 長さ {len:num=1} m", "中心どうしをつなぐ"),
        ("rope", Step, "{a:thing=玉} と {b:thing=物} を長さ {len:num=1} m のひもでつなぐ", "たるむが、伸びない。振り子が作れる"),
        ("unlink", Step, "{a:thing=玉} と {b:thing=物} のつなぎを外す", "ばねとひもを外す"),
        ("drag_set", Step, "{thing:thing=玉} に空気の抵抗をつける 抗力係数 {cd:num=0.47} 面積 {area:num=0.01} m²", "静かな空気の中の抗力。乱れた流れでは球が約 0.47、箱が約 1.05。面積は進む向きから見た影。0 でやめる"),
        ("accelerate", Step, "動く物すべてに 場所ごとの加速度 x {x:field=0} y {y:field=0} z {z:field=0} m/s² をかけ続ける", "重力に足される。世界の座標の式で、渦、引力の中心、風のような力が作れる。変えるまで続く"),
        ("floor", Step, "地面にぶつかるのを {on:pick.onoff=1}", "高さ 0 の面。切ると下へ落ち続ける"),
        ("touching", TRUTH, "{a:thing=玉} と {b:thing=物} が触れている", "物理の物どうし。片方に「地面」と書ける"),
    ]),
    (Category::Gas, &[
        ("put_gas", Step, "気体 {name:text=煙} を x {x:num=0} y {y:num=0.5} z {z:num=0} に置く 箱 {w:num=1} × {h:num=1} × {d:num=1} m 細かさ {cells:num=48} 吸収 {a:field=0} 1/m 散乱 {s:field=20*smooth(0.5,0.1,length(x,y,z))} 1/m 前へ散る度合い {g:num=0.5}", "雲、煙、霧、炎の体。場所と波長の式で濃さを決める。白い雲は吸収 0、黒い煙は吸収が大きい"),
        ("gas_heat", Step, "気体 {thing:thing=煙} の温度を {t:field=1800} K にする", "吸収する所が、その温度で光る。すすの光る炎に使う。0 でやめる"),
        ("gas_shine", Step, "気体 {thing:thing=煙} に光 {f:field=0} W/(m³·sr·nm) を出させる", "放電やプラズマのように、決まった波長で光る気体。場所と波長の式"),
        ("gas_bend", Step, "気体 {thing:thing=煙} の屈折率を 1 より {f:field=0.0003} だけ大きくする", "場所で変わると光が曲がる（陽炎、蜃気楼）。空気は約 0.00027 で、絶対温度に反比例する"),
        ("gas_tiny", Step, "気体 {thing:thing=煙} の粒を光の波長よりずっと小さくする", "空の青のような、前後に等しく散る形にする。散乱の量は、自分で波長の 4 乗に反比例させる"),
        ("put_source", Step, "空気に出すもと {name:text=もと} を x {x:num=0} y {y:num=0} z {z:num=0} に置く 半径 {r:num=0.1} m 高さ {h:num=0.1} m 熱 {heat:num=500} W 水蒸気 {vapour:num=0} g/s 煙の吸収 {a:num=0} 散乱 {s:num=0} m²/s", "分け合う空気に、熱、湯気、煙を出し続ける柱。計算された流れに乗って動く。先に「一つの空気を分け合う」を使う"),
        ("air_on", Step, "全部の物が一つの空気を分け合うようにする 気温 {celsius:num=20} °C 湿度 {humidity:num=50} %", "流れを方程式から計算する。物は流れをさえぎり、「もと」から煙や湯気が流れる。計算は重い"),
        ("air_off", Step, "分け合う空気をやめる", "流れの計算をやめる"),
        ("air_wind", Step, "風を x {x:num=1} z {z:num=0} m/s にする", "分け合う空気の風。先に「一つの空気を分け合う」を使う"),
        ("air_haze", Step, "暖かい空気で光が曲がるのを {on:pick.onoff=1}", "陽炎。分け合う空気だけ"),
        ("air_time", Step, "分け合う空気が動いた時間を {secs:num=5} 秒にする", "くり返しの中で増やすと、煙が流れていく。一コマごとに計算し直す"),
        ("air_box", Step, "分け合う空気の範囲を 幅 {w:num=4} 高さ {h:num=4} 奥行き {d:num=4} m にする 細かさ {cells:num=72}", "原点の上の箱。使わなければ、物のまわりを自動で囲む。細かさは長い辺の分割の数"),
        ("air_open", Step, "分け合う空気の横から新しい空気が入るのを {on:pick.onoff=1}", "切ると、横へ同じ場面が続いているとみなす"),
        ("air_layers", Step, "よく混ざった空気を高さ {m:num=1000} m までにし その上を 1 km ごとに {k:num=5} K 暖かくする", "上の安定した層で煙や雲が止まる。先に「一つの空気を分け合う」を使う"),
    ]),
    (Category::Sky, &[
        ("sky_sun", Step, "空気のある空で太陽の高さ {elevation:num=40} 度 向き {azimuth:num=140} 度にする", "大気の散乱から空の色を計算する。向きは x から z へ測る。北緯 35 度の太陽が届く高さまで"),
        ("sky_place", Step, "北緯 {lat:num=35.68} 東経 {lon:num=139.77} 日時 {utc:text=2026-04-20T00:30:00Z} 北の向き {north:num=0} 度 の空にする", "日時は世界時（日本の時刻から 9 時間引く）。北の向きは x から z へ測る。夜は選べない"),
        ("sky_far", Step, "見通しを {km:num=40} km にする", "空気の中の塵で遠くがかすむ。空気のある空のときだけ効く"),
        ("sky_own", Step, "空からの光を {f:field=shine(data(\"D65\"),3000)} W/(m²·sr·nm) にする", "見上げた向き x・y・z（長さ 1、y が上）と波長の式。0 なら真っ暗。画像を貼るには、向きを横と縦に直して読む"),
        ("sky_disk", Step, "自分の空に太陽を出す 高さ {elevation:num=30} 度 向き {azimuth:num=140} 度 光の通る割合 {t:field=1}", "空気の無い所の太陽。割合は波長の式で、夕日の赤や雲を通った弱い光が作れる。先に「空からの光を…にする」を使う"),
        ("ground_on", Step, "地面を置く", "高さ 0 の、どこまでも続く平らな面。素材は、素材のブロックに「地面」と書いて決める"),
        ("ground_off", Step, "地面を無くす", "見える面だけを無くす。物理の地面は「地面にぶつかる」で切る"),
    ]),
    (Category::Camera, &[
        ("cam_to", Step, "カメラを x {x:num=3} y {y:num=1.7} z {z:num=4} に置く", "見ている点はそのまま"),
        ("cam_look", Step, "カメラを x {x:num=0} y {y:num=0.5} z {z:num=0} に向ける", "その点が真ん中に写り、ピントも合う"),
        ("cam_look_at", Step, "カメラを {thing:thing=物} に向ける", "今の場所から、物の真ん中を見る"),
        ("cam_frame", Step, "カメラに {thing:thing=物} の全体を入れる", "向きは変えずに、離れる距離を決める"),
        ("cam_follow", Step, "カメラを {thing:thing=物} に向け続ける", "毎コマ、物の方を向く"),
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
