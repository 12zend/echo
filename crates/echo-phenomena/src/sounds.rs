//! What the phenomena sound like.
//!
//! A [`Voice`] is a small source: the sound pressure that it makes one metre away in open air, and where it
//! is. `echo-cli` carries the voices to the ears of the scene: distance, air, ground, walls, head.
//!
//! Terms: PH-17-001, PH-17-002

use crate::shapes::{V, v};
use crate::{Cx, Phenomenon};
use echo_params::ParamSet;

mod air;
mod earth;
mod fronts;
mod ground;
mod impacts;
mod kit;
mod play;
mod small;
mod tones;
mod water;

/// Samples per second of a voice.
pub const RATE: f64 = 48_000.0;

/// Small source of sound.
#[derive(Debug, Clone, PartialEq)]
pub struct Voice {
    /// Times (s) and places (m, in the frame of the entry), in order. One place for a source at rest.
    pub path: Vec<(f64, V)>,
    /// Time of the first sample, s after the time of the scene.
    pub start: f64,
    /// Sound pressure at one metre in open air, Pa, [`RATE`] samples per second.
    pub pressure: Vec<f32>,
}

impl Voice {
    /// Source at rest.
    pub(crate) fn at(place: V, start: f64, pressure: Vec<f32>) -> Self {
        Self {
            path: vec![(0.0, place)],
            start,
            pressure,
        }
    }

    /// Place at the time `t`.
    pub fn place(&self, t: f64) -> V {
        let i = self.path.partition_point(|p| p.0 <= t);
        if i == 0 || i == self.path.len() {
            return self.path[i.min(self.path.len() - 1)].1;
        }
        let ((a, p), (b, q)) = (self.path[i - 1], self.path[i]);
        p + (q - p) * ((t - a) / (b - a))
    }
}

/// Sound of an entry.
pub struct Sound {
    /// Entry of the catalogue.
    pub id: &'static str,
    /// Terms of the glossary.
    pub terms: &'static [&'static str],
    /// What is computed, and what is left out.
    pub about: &'static str,
    make: fn(&Cx, f64) -> Result<Vec<Voice>, String>,
}

/// Entries that can be heard.
pub const SOUNDS: &[Sound] = &[
    Sound {
        id: "bouncing_ball",
        terms: &["PH-17-043", "PH-03-020", "PH-17-002"],
        about: "はずむたびに球が急に止まって押し返す空気の音。床の板の響きは入れていない。触れている時間は代表値",
        make: bouncing_ball,
    },
    Sound {
        id: "lightning",
        terms: &["PH-09-027"],
        about: "絵と同じ道の各部から短い圧力の波（N 波）が出る。遠い部分ほど遅れて届くので長く鳴る。枝と、繰り返しの放電は入れていない。道の細かい折れは乱数。1 m あたりの熱と音になる割合は桁の値",
        make: air::lightning,
    },
    Sound {
        id: "campfire",
        terms: &["PH-17-002"],
        about: "炎の揺らぎの低い音と、木の中の蒸気が割れ目から噴き出すはぜる音。はぜる時刻と大きさは乱数で、数と体積は桁の値",
        make: air::campfire,
    },
    Sound {
        id: "gas_burner",
        terms: &["PH-17-002", "PH-17-041"],
        about: "流れの揺れで燃える量が変わり、膨らむ気体が空気を押す音と、ガスの細い噴流の音。揺れの大きさは桁の値",
        make: air::gas_burner,
    },
    Sound {
        id: "tap_stream",
        terms: &["PH-17-022"],
        about: "滴が水面に落ちて閉じ込めた泡が鳴る。滴の来る時刻は絵と同じ。下に浅い水があるとした。どの滴が泡を作るかと泡の大きさは乱数",
        make: water::tap_stream,
    },
    Sound {
        id: "jet_transition",
        terms: &["PH-17-022"],
        about: "乱れた右の水だけが空気を巻き込み、泡が鳴る。滑らかな左の水は鳴らない。巻き込む量は桁の値",
        make: water::jet_transition,
    },
    Sound {
        id: "pond_ripples",
        terms: &["PH-17-022"],
        about: "滴がくぼみの底に閉じ込めた泡の音。滴の時刻と場所は絵と同じ。泡の大きさは乱数",
        make: water::pond_ripples,
    },
    Sound {
        id: "sea",
        terms: &["PH-17-022", "PH-05-038"],
        about: "白波が巻き込んだ泡の音の重なり。白波の広さは風で決まり、砕ける時刻は乱数。巻き込む空気の量は桁の値",
        make: water::sea,
    },
    Sound {
        id: "breaking_wave",
        terms: &["PH-17-022", "PH-05-038"],
        about: "波頭が横へ順に落ち、巻き込んだ空気が泡に分かれて鳴る。空気の量は波の高さの二乗で決める。泡の雲が吸う分は桁の値。空気の筒から押し出される低い音の強さは、高さ 1 m の波の測定に合わせて決めた",
        make: water::breaking_wave,
    },
    Sound {
        id: "rain_shower",
        terms: &["PH-17-002"],
        about: "雨粒が葉や土を押す力の変化が空気を揺らす。粒の数は絵と同じ。粒ごとの時刻は乱数。水たまりの泡の音は入れていない",
        make: water::rain_shower,
    },
    Sound {
        id: "soda",
        terms: &["PH-17-002"],
        about: "水面で割れる泡から、表面張力で押されていた気体が出る音。時刻と大きさは絵と同じ。1 m では聞こえないほど小さい",
        make: water::soda,
    },
    Sound {
        id: "fountain",
        terms: &["PH-17-022"],
        about: "落ちた水が巻き込んだ泡の音。水の量と落ちる高さは絵と同じ。巻き込む空気の割合は桁の値",
        make: water::fountain,
    },
    Sound {
        id: "boiling_pot",
        terms: &["PH-17-022"],
        about: "蒸気の泡が離れ、合わさるときの響き。蒸気の量と泡の大きさは絵と同じ。揺れの大きさは桁の値で、鍋の板の響きは入れていない",
        make: water::boiling_pot,
    },
    Sound {
        id: "deep_fry",
        terms: &["PH-17-022"],
        about: "衣の水が油の中で蒸気になって出る泡の音。皮が厚くなるほど静かになる。油も水と同じ重さとみなす",
        make: water::deep_fry,
    },
    Sound {
        id: "sink_vortex",
        terms: &["PH-17-022"],
        about: "渦の芯が排水口に届くと空気を吸い込み、大きな泡がごぼごぼ鳴る。吸い込む間合いは乱数で、量は桁の値。管の響きは入れていない",
        make: water::sink_vortex,
    },
    Sound {
        id: "cornstarch",
        terms: &["PH-17-002"],
        about: "皿を揺するスピーカーの音。粉の水がはねる音は入れていない",
        make: water::cornstarch,
    },
    Sound {
        id: "guitar_string",
        terms: &["PH-17-035", "PH-17-012"],
        about: "弦が駒を引く力で胴が揺れて鳴る。弦の動きは絵と同じ。胴の共鳴は代表的な 15 個で、特定のギターではない",
        make: tones::guitar_string,
    },
    Sound {
        id: "drum_head",
        terms: &["PH-17-036", "PH-17-011"],
        about: "砂が跳ねる強さで鳴り続ける膜の一つの振動。膜の張りは代表値。膜と一緒に動く空気の重さと、砂の音は入れていない",
        make: tones::drum_head,
    },
    Sound {
        id: "chladni",
        terms: &["PH-17-011", "PH-17-023"],
        about: "砂が跳ねる強さで鳴り続ける鋼の板の一つの振動。砂の音は入れていない",
        make: tones::chladni,
    },
    Sound {
        id: "rubens_tube",
        terms: &["PH-17-011"],
        about: "管を鳴らすスピーカーの裏から漏れる音と、炎の大きさが揺れる音。共鳴の鋭さと炎の遅れは桁の値",
        make: tones::rubens_tube,
    },
    Sound {
        id: "kundt_tube",
        terms: &["PH-17-011"],
        about: "管を鳴らす音がピストンの所から漏れる。粉が動き出す速さは桁の値",
        make: tones::kundt_tube,
    },
    Sound {
        id: "tuning_fork_water",
        terms: &["PH-17-023"],
        about: "二本の枝が逆に動いて打ち消し合う、とても小さい音。水のしぶきの音は入れていない",
        make: tones::tuning_fork_water,
    },
    Sound {
        id: "dominoes",
        terms: &["PH-17-043", "PH-17-023"],
        about: "絵と同じ剛体の計算で当たった時刻と強さを求め、一枚ずつ両端の自由な棒として鳴らす。机の響きは入れていない。硬さは代表値",
        make: impacts::dominoes,
    },
    Sound {
        id: "wall_hit",
        terms: &["PH-17-043", "PH-17-023"],
        about: "絵と同じ剛体の計算で当たった時刻と強さを求め、木片を短い棒として鳴らす。床の響きは入れていない。木の硬さは代表値",
        make: impacts::wall_hit,
    },
    Sound {
        id: "broken_window",
        terms: &["PH-17-043", "PH-17-023"],
        about: "球が窓を押す音、割れた破片の響き、地面に落ちて砕ける音。割れるかどうかは絵と同じ式。破片の数・大きさ・落ち方は乱数",
        make: impacts::broken_window,
    },
    Sound {
        id: "whip",
        terms: &["PH-17-040"],
        about: "絵と同じむちの速さから、先の後ろにできる渦が鳴る風切り音。先が音より速くなったときだけ衝撃波が出る",
        make: impacts::whip,
    },
    Sound {
        id: "grain_pile",
        terms: &["PH-17-043"],
        about: "粒が跳ねるたびに空気が揺れるさらさらした音。粒の数と落ちる間隔は絵と同じ。跳ね方は一粒ずつの式と乱数",
        make: impacts::grain_pile,
    },
    Sound {
        id: "brake_disc",
        terms: &["PH-17-042", "PH-25-010"],
        about: "こする音がディスクの固有の音で響き、遅くなると鳴きが出る。鳴きの強さと出始める速さは桁の値",
        make: impacts::brake_disc,
    },
    Sound {
        id: "spark_gap",
        terms: &["PH-17-002"],
        about: "火花の熱が作る短い衝撃波。強さは瓶にたまったエネルギーで決まる",
        make: air::spark_gap,
    },
    Sound {
        id: "tesla_coil",
        terms: &["PH-17-002"],
        about: "放電のたびに出る短い衝撃波が続いて、放電の回数の高さのうなりになる。熱になる割合は桁の値",
        make: air::tesla_coil,
    },
    Sound {
        id: "climbing_arc",
        terms: &["PH-17-002"],
        about: "交流で一秒に 100 回強まるアークの熱が空気を膨らませる音（電源は 50 Hz とする）。昇って切れ、打ち直す音も入る",
        make: air::climbing_arc,
    },
    Sound {
        id: "tornado",
        terms: &["PH-17-041"],
        about: "地面の物に当たる風の唸り。音の強さは風の六乗で決まり、係数は桁の値。風と一緒に回る",
        make: air::tornado,
    },
    Sound {
        id: "dust_devil",
        terms: &["PH-17-041"],
        about: "小石や草に当たる風の音。音の強さは風の六乗で決まり、係数は桁の値。風と一緒に回る",
        make: air::dust_devil,
    },
    Sound {
        id: "water_rocket",
        terms: &["PH-17-041", "PH-17-002"],
        about: "水が噴き出す音と、水がなくなって残りの空気が吹き出す音。時刻は絵と同じ式。水の音になる割合は桁の値",
        make: air::water_rocket,
    },
    Sound {
        id: "shock_diamonds",
        terms: &["PH-17-041"],
        about: "超音速の噴流が空気と混ざる轟音と、衝撃波の列が作る甲高い音（スクリーチ）。音になる割合は桁の値。向きによる違いは入れていない",
        make: air::shock_diamonds,
    },
    Sound {
        id: "schlieren_bullet",
        terms: &["PH-17-026"],
        about: "弾が 1 m 横を通ったときの衝撃波（ホイッタムの式）。銃声は入れていない。円錐形に広がる向きは入れていない",
        make: air::schlieren_bullet,
    },
    Sound {
        id: "vapour_cone",
        terms: &["PH-17-041"],
        about: "音とほぼ同じ速さで来る飛行機のエンジンの噴流の音。エンジンの値は代表値。機体の衝撃波は入れていない",
        make: air::vapour_cone,
    },
    Sound {
        id: "contrail",
        terms: &["PH-17-041"],
        about: "高い空を行く旅客機のエンジンの噴流の音。エンジンの値は代表値",
        make: air::contrail,
    },
    Sound {
        id: "tidal_bore",
        terms: &["PH-17-022", "PH-17-002"],
        about: "段の先の白い渦が巻き込む泡の音と、泡の層がまとめて揺れる低い唸り。段の高さと流れは絵と同じ式。空気の量は跳水の式。泡の層の厚さと混ざり方、唸りの大きさは桁の見積もり",
        make: ground::tidal_bore,
    },
    Sound {
        id: "debris_flow",
        terms: &["PH-17-043", "PH-17-002"],
        about: "速い表面が石を先頭へ運び、石が縁から落ちて濡れた地面を打つ鈍い音。流れの速さと先頭の場所は絵と同じ式。石の数は絵に近い値、落ちる時刻は乱数。大きさは桁の見積もり。石どうしの当たる音と、耳に聞こえない低い波は入れていない",
        make: ground::debris_flow,
    },
    Sound {
        id: "sandstorm",
        terms: &["PH-17-041"],
        about: "近づく風が地面の石や草に当たる唸り。壁の場所と速さは絵と同じ。強さは風の六乗で決まり、大きさは桁の見積もり。遠くで出た音が遅れて届く。砂粒の音は入れていない",
        make: air::sandstorm,
    },
    Sound {
        id: "gust_front",
        terms: &["PH-17-041"],
        about: "冷たい空気の先端の後ろで、風が草や木に当たる音。先端の場所と速さは絵と同じ式。強さは風の六乗で決まり、大きさは桁の見積もり。雷と雨の音は入れていない",
        make: air::gust_front,
    },
    Sound {
        id: "fireball",
        terms: &["PH-17-002"],
        about: "燃えた気体が膨らんで空気を押す低い一発の音。絵は燃え終わった所から始まるので、音はその前に出ていて、離れた所にだけ遅れて届く。燃える時間は燃料の量の式。炎のごうごうという音は入れていない",
        make: air::fireball,
    },
    Sound {
        id: "ballistic_trail",
        terms: &["PH-17-043", "PH-03-020"],
        about: "二つの円盤が当たる一回の音。時刻と速さの変わり方は絵と同じ。円盤の硬さは代表値で、音の大きさは桁の見積もり。円盤の響きと、台の穴から出る空気の音は入れていない",
        make: play::ballistic_trail,
    },
    Sound {
        id: "race_down_ramp",
        terms: &["PH-17-043", "PH-17-023"],
        about: "球、円板、輪が坂の下の止めに当たる音と、板と銅の輪の響き。着く時刻と速さは絵と同じ。木の硬さと響きの消え方は代表値で、大きさは桁の見積もり。転がる音は入れていない",
        make: play::race_down_ramp,
    },
    Sound {
        id: "brazil_nut",
        terms: &["PH-17-043"],
        about: "瓶を振るたびに豆が落ちて当たり合う音。振る時刻は絵と同じ。粒ごとの時刻と速さは乱数。豆の硬さは代表値で、大きさは桁の見積もり。瓶の響きは入れていない",
        make: play::brazil_nut,
    },
    Sound {
        id: "rockfall",
        terms: &["PH-17-043"],
        about: "岩が斜面で跳ねるたびの鈍い音と、砕けた小石が当たる音。跳ねる時刻と強さは絵と同じ計算。小石の速さは乱数。岩の角がつぶれる強さは代表値で、大きさは桁の見積もり",
        make: earth::rockfall,
    },
    Sound {
        id: "eruption",
        terms: &["PH-17-041"],
        about: "火口から音より速く噴き出す灰と気体の噴流の轟音。速さと太さは絵と同じ計算。大部分は低すぎて聞こえず、聞こえるのは高い側の端だけ。強弱の波は決めた形で、大きさは桁の見積もり。岩の落ちる音と雷は入れていない",
        make: earth::eruption,
    },
    Sound {
        id: "geyser",
        terms: &["PH-17-041", "PH-17-022"],
        about: "蒸気と湯の噴流の音と、落ちてくる湯が巻き込む泡の音。速さ、高さ、終わる時刻は絵と同じ計算。落ちる湯はその飛ぶ時間だけ遅れる。大きさは桁の見積もり",
        make: earth::geyser,
    },
    Sound {
        id: "ice_calving",
        terms: &["PH-17-022"],
        about: "回る氷の側面が海をたたいて泡立てる音。回る速さは絵と同じ計算で、泡の量は砕ける波と同じ式。大きさは桁の見積もり。氷が割れる音は、割れ方を計算していないので入れていない",
        make: earth::ice_calving,
    },
    Sound {
        id: "rogue_wave",
        terms: &["PH-17-022"],
        about: "うねりの山が急になって崩れるときの泡の音。山の高さ、急さ、時刻は絵と同じ計算で、泡の量は砕ける波と同じ式。中央の一つがいちばん大きい。大きさは桁の見積もり。風で立つ小さな白波と風の音は入れていない",
        make: fronts::rogue_wave,
    },
    Sound {
        id: "tsunami",
        terms: &["PH-17-022"],
        about: "波の前面が空気を巻き込む泡の音。前面の場所と段差は絵と同じ浅水波の計算から取り、空気の量は跳水の測定式で決める。乾いた陸に上がった先端、物が壊れて流れる音は入れていない。大きさは桁の見積もり",
        make: fronts::tsunami,
    },
    Sound {
        id: "dam_break",
        terms: &["PH-17-022"],
        about: "流れの前面が空気を巻き込む泡の音。前面の場所と段差は絵と同じ浅水波の計算から取り、空気の量は跳水の測定式で決める。前面が水槽を出た後（深さ 20 cm で約 1 秒）と、下流が乾いているときは鳴らない。仕切り板を抜く音と柱に当たるしぶきは入れていない。大きさは桁の見積もり",
        make: fronts::dam_break,
    },
    Sound {
        id: "thermal_shock",
        terms: &["PH-17-023"],
        about: "底が割れる瞬間の音。時刻と割れ目の数は絵と同じ計算。ためた弾性のエネルギーの 0.3 % が底の板を鳴らすと置いた、桁の見積もり。割れなければ鳴らない。注ぐ水と湯気の音は入れていない",
        make: small::thermal_shock,
    },
    Sound {
        id: "hopper_arch",
        terms: &["PH-17-043", "PH-04-025"],
        about: "玉が玉や壁に当たるたびの音。当たる時刻と速さは絵と同じ玉一つずつの計算から取り、触れている時間はガラスのヘルツ接触で求める。毎秒 2 cm より遅い接触と、こすれる音、漏斗と皿の板が鳴る音は入れていない",
        make: small::hopper_arch,
    },
    Sound {
        id: "curve_ball",
        terms: &["PH-17-043", "PH-17-023"],
        about: "球が台に落ちた瞬間の音。落ちる時刻、場所、速さは絵と同じ計算。球が急に向きを変える音と、台の板が押されて動く音を足す。球の殻が鳴る高い音（文献ではラケットに当てたとき 8.5〜12 kHz）と、打つ音は入れていない。台を外れた球は鳴らさない",
        make: small::curve_ball,
    },
    Sound {
        id: "fizzing_acid",
        terms: &["PH-17-022"],
        about: "水面に着いた泡がはじける音。着く時刻は絵と同じ計算。泡の中の圧力が抜ける量は表面張力から求める。はじけるまでの時間は平均 6 秒の乱数。初めの数十秒は泡が離れないので鳴らず、その後も 1 m ではほとんど聞こえないほど小さい",
        make: small::fizzing_acid,
    },
];

/// Sound of the entry `id`.
pub fn find(id: &str) -> Option<&'static Sound> {
    SOUNDS.iter().find(|s| s.id == id)
}

impl Phenomenon {
    /// Voices of the entry from `time` on for `seconds`. Empty for a silent one.
    ///
    /// # Errors
    /// Fails for an unknown input or outside the range of a model.
    ///
    /// Terms: PH-17-001
    pub fn listen(
        &self,
        params: &ParamSet,
        given: &[(String, f64)],
        time: f64,
        seconds: f64,
    ) -> Result<Vec<Voice>, String> {
        let Some(sound) = find(self.id) else {
            return Ok(Vec::new());
        };
        let cx = Cx::new(params, self.inputs, given, time)?;
        (sound.make)(&cx, seconds).map_err(|e| format!("{}: {e}", self.label))
    }
}

/// Density (kg/m³) and speed of sound (m/s) of air at 20 °C and 101 325 Pa (ISO 9613-1).
pub(crate) const AIR: (f64, f64) = (1.204, 343.2);

/// The ball stops within the time of contact: half a sine of force. A small sphere that is accelerated
/// radiates as a dipole, `p = ρ a³ ȧ / (2 c r)` along its way (Morse & Ingard, §7.1), and the floor
/// doubles it.
fn bouncing_ball(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let radius = 0.5e-3 * cx.get("ball");
    let back = cx.get("restitution");
    // A tennis ball touches the floor for about 5 ms (unverified).
    let contact = 5e-3 * radius / 0.0335;
    let mut speed = (2.0 * g * cx.get("height")).sqrt();
    let mut t = speed / g;
    let mut voices = Vec::new();
    let (rho, c) = AIR;
    while t < cx.time + seconds && speed > 0.05 {
        // ∫ a dt over the contact is the change of speed.
        let peak = (1.0 + back) * speed * std::f64::consts::PI / (2.0 * contact);
        let n = (contact * RATE).ceil() as usize;
        let slope = |i: usize| {
            let s = i as f64 / RATE / contact;
            peak * std::f64::consts::PI / contact * (std::f64::consts::PI * s).cos()
        };
        // A contact that has begun before the time asked for is heard from its middle.
        let past = ((cx.time - t) * RATE).ceil().max(0.0) as usize;
        let pressure: Vec<f32> = (past..n)
            .map(|i| (rho * radius.powi(3) * slope(i) / c) as f32)
            .collect();
        if !pressure.is_empty() {
            let start = (t - cx.time + past as f64 / RATE).max(0.0);
            voices.push(Voice::at(v(0.0, radius, 0.0), start, pressure));
        }
        speed *= back;
        t += 2.0 * speed / g;
    }
    Ok(voices)
}

/// Measures of a sound, for the tests: none of them uses the parts that make it.
#[cfg(test)]
mod check {
    use super::{AIR, RATE, Voice};
    use crate::shapes::V;
    use std::f64::consts::PI;

    /// Sum of all voices, each at one metre.
    pub(super) fn heard_from(id: &str, given: &[(&str, f64)], time: f64, seconds: f64) -> Vec<f64> {
        let given: Vec<(String, f64)> = given.iter().map(|(k, x)| ((*k).into(), *x)).collect();
        let list = crate::find(id)
            .unwrap()
            .listen(crate::library::params(), &given, time, seconds)
            .unwrap();
        let mut out = vec![0.0; (seconds * RATE) as usize];
        for w in list {
            let first = (w.start.max(0.0) * RATE).round() as usize;
            for (i, p) in w.pressure.iter().enumerate() {
                if let Some(o) = out.get_mut(first + i) {
                    *o += f64::from(*p);
                }
            }
        }
        out
    }

    /// Voices at rest at the place `ear`: late by r/c, weaker by 1/r.
    pub(super) fn carried(list: &[Voice], ear: V, seconds: f64) -> Vec<f64> {
        let mut out = vec![0.0; (seconds * RATE) as usize];
        for w in list {
            let r = (w.path[0].1 - ear).norm();
            let first = ((w.start + r / AIR.1) * RATE).round() as i64;
            for (i, p) in w.pressure.iter().enumerate() {
                let j = first + i as i64;
                if j >= 0 && (j as usize) < out.len() {
                    out[j as usize] += f64::from(*p) / r;
                }
            }
        }
        out
    }

    /// Sound pressure level, dB over 20 µPa.
    pub(super) fn level(p: &[f64]) -> f64 {
        let mean = p.iter().map(|x| x * x).sum::<f64>() / p.len().max(1) as f64;
        10.0 * (mean / 4e-10).max(1e-12).log10()
    }

    /// Amplitude of the tone `f` under a Hann window.
    pub(super) fn strength(p: &[f64], f: f64) -> f64 {
        let n = p.len() as f64;
        let (mut re, mut im) = (0.0, 0.0);
        for (i, x) in p.iter().enumerate() {
            let w = 1.0 - (2.0 * PI * (i as f64 + 0.5) / n).cos();
            let (s, c) = (2.0 * PI * f * i as f64 / RATE).sin_cos();
            re += x * w * c;
            im += x * w * s;
        }
        2.0 * re.hypot(im) / n
    }

    /// Power spectrum: width of a line (Hz) and the lines.
    fn spectrum(p: &[f64]) -> (f64, Vec<f64>) {
        use echo_micro::quantum::{Complex, fft};
        let n = p.len().next_power_of_two();
        let mut a: Vec<Complex> = p
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let w = 1.0 - (2.0 * PI * (i as f64 + 0.5) / p.len() as f64).cos();
                Complex::new(x * w, 0.0)
            })
            .collect();
        a.resize(n, Complex::ZERO);
        let a = fft(&a).unwrap();
        (
            RATE / n as f64,
            a[..n / 2].iter().map(|c| c.norm2()).collect(),
        )
    }

    /// Strongest tone between two others.
    pub(super) fn peak_tone<T: Copy + Into<f64>>(p: &[T], lo: f64, hi: f64) -> f64 {
        let p: Vec<f64> = p.iter().map(|x| (*x).into()).collect();
        let (df, s) = spectrum(&p);
        (0..s.len())
            .filter(|k| (lo..hi).contains(&(*k as f64 * df)))
            .max_by(|a, b| s[*a].total_cmp(&s[*b]))
            .map_or(0.0, |k| k as f64 * df)
    }

    /// Power between two tones, in units of its own.
    pub(super) fn band(p: &[f64], lo: f64, hi: f64) -> f64 {
        let (df, s) = spectrum(p);
        (0..s.len())
            .filter(|k| (lo..hi).contains(&(*k as f64 * df)))
            .map(|k| s[k])
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{entries, library};

    #[test]
    fn every_sound_belongs_to_an_entry() {
        let mut ids = std::collections::HashSet::new();
        for s in SOUNDS {
            assert!(entries().any(|e| e.id == s.id), "{}", s.id);
            assert!(ids.insert(s.id) && !s.terms.is_empty(), "{}", s.id);
        }
    }

    /// Voices are finite, within the time, and no louder than a jet engine.
    #[test]
    fn every_sound_can_be_made() {
        for s in SOUNDS {
            let e = crate::find(s.id).unwrap();
            // The first crest breaks later than that, and the first bubbles take most of a minute to grow.
            let time = match s.id {
                "rogue_wave" => 11.0,
                "fizzing_acid" => 90.0,
                _ => 0.0,
            };
            let voices = e.listen(library::params(), &[], time, 3.0).unwrap();
            assert!(!voices.is_empty(), "{}", s.id);
            let mut top = 0.0f32;
            for w in &voices {
                // Sound from far away that is still on its way began earlier.
                let far = EARLIER.contains(&s.id);
                assert!(!w.path.is_empty() && (w.start >= 0.0 || far), "{}", s.id);
                assert!(w.pressure.iter().all(|p| p.is_finite()), "{}", s.id);
                top = w.pressure.iter().fold(top, |a, b| a.max(b.abs()));
            }
            assert!(top > 1e-6, "{}: {top} Pa", s.id);
        }
    }

    /// These begin before the scene, for the way of the sound; `carried` tests them.
    const EARLIER: &[&str] = &[
        "lightning",
        "contrail",
        "sandstorm",
        "gust_front",
        "fireball",
        "rockfall",
        "eruption",
        "geyser",
        "ice_calving",
        "rogue_wave",
        "tsunami",
    ];

    /// What is heard from 0.7 s on is the rest of what is heard from the start.
    #[test]
    fn every_sound_goes_on() {
        // All voices of the time from 0 on; what began earlier is cut off, not moved.
        let heard = |id: &str, time: f64, seconds: f64| {
            let e = crate::find(id).unwrap();
            let mut p = vec![0.0f64; (seconds * RATE).round() as usize];
            for w in e.listen(library::params(), &[], time, seconds).unwrap() {
                let first = (w.start * RATE).round() as i64;
                for (i, x) in w.pressure.iter().enumerate() {
                    let at = usize::try_from(first + i as i64).ok();
                    if let Some(q) = at.and_then(|k| p.get_mut(k)) {
                        *q += f64::from(*x);
                    }
                }
            }
            p
        };
        let mut bad = Vec::new();
        for s in SOUNDS {
            let whole = heard(s.id, 0.0, 1.5);
            let rest = heard(s.id, 0.7, 0.8);
            let first = (0.7 * RATE).round() as usize;
            let off = whole[first..].iter().zip(&rest);
            let off = off.fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
            let top = whole.iter().fold(0.0f64, |a, x| a.max(x.abs()));
            if off > 0.01 * top {
                bad.push(format!("{} {:.3}", s.id, off / top));
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// Levels at one metre (all voices together, mean over 3 s) lie where such things are known to lie. The
    /// ranges are common experience and handbook tables, wide on purpose and unverified one by one.
    #[test]
    fn sounds_are_as_loud_as_in_life() {
        for (id, lo, hi) in LEVELS {
            let l = check::level(&check::heard_from(id, &[], 0.0, 3.0));
            assert!((*lo..*hi).contains(&l), "{id}: {l:.1} dB");
        }
        // Wide things, for an ear among them or beside them (no walls, no air, no ground).
        for (id, ear, lo, hi) in WIDE {
            let e = crate::find(id).unwrap();
            let list = e.listen(library::params(), &[], 0.0, 4.0).unwrap();
            let p = check::carried(&list, v(ear[0], ear[1], ear[2]), 4.0);
            let l = check::level(&p[(2.0 * RATE) as usize..]);
            assert!((*lo..*hi).contains(&l), "{id}: {l:.1} dB");
        }
    }

    const WIDE: &[(&str, [f64; 3], f64, f64)] = &[
        ("sea", [0.0, 4.0, 0.0], 50.0, 78.0),
        ("rain_shower", [0.0, 1.6, 2.0], 45.0, 70.0),
        ("tornado", [500.0, 2.0, 0.0], 75.0, 105.0),
        ("dust_devil", [10.0, 1.7, 0.0], 30.0, 60.0),
        ("tidal_bore", [30.0, 2.0, 0.0], 55.0, 85.0),
        ("debris_flow", [0.0, 2.0, 15.0], 50.0, 90.0),
        ("sandstorm", [0.0, 2.0, 0.0], 35.0, 75.0),
        ("gust_front", [0.0, 2.0, 0.0], 30.0, 70.0),
    ];

    const LEVELS: &[(&str, f64, f64)] = &[
        ("campfire", 45.0, 80.0),
        ("gas_burner", 30.0, 60.0),
        ("tap_stream", 30.0, 60.0),
        ("boiling_pot", 35.0, 65.0),
        ("deep_fry", 45.0, 70.0),
        ("fountain", 60.0, 85.0),
        ("guitar_string", 60.0, 85.0),
        ("drum_head", 60.0, 100.0),
        ("dominoes", 45.0, 75.0),
        ("wall_hit", 60.0, 95.0),
        ("broken_window", 70.0, 105.0),
        ("tesla_coil", 85.0, 115.0),
        ("climbing_arc", 50.0, 80.0),
        ("shock_diamonds", 140.0, 165.0),
    ];

    /// The time between bounces shrinks by the coefficient of restitution.
    #[test]
    fn a_ball_bounces_faster_and_faster() {
        let e = crate::find("bouncing_ball").unwrap();
        let t: Vec<f64> = e
            .listen(library::params(), &[], 0.0, 5.0)
            .unwrap()
            .iter()
            .map(|w| w.start)
            .collect();
        assert!((t[0] - (2.0 * 0.9 / 9.80665f64).sqrt()).abs() < 1e-3);
        assert!(((t[3] - t[2]) / (t[2] - t[1]) - 0.75).abs() < 1e-9);
    }
}
