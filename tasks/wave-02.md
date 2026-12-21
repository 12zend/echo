# Wave 02 — 光学ブリッジの接続とカメラの最小経路（P1）

- 目標：
  1. wave 01 の光学部品を一つの BSDF にまとめ、パストレーサから使えるようにする（複素数型を echo-core に一本化）。
  2. カメラの最小経路：カメラ方程式（放射輝度 → 像面照度）、薄レンズ、逐次面レンズ（Sellmeier 硝材）、分光 → XYZ → プレビュー画像。
  3. 簡易太陽（docs/02 §7：Planck 5772 K ＋周縁減光）。
  4. §8 の 061〜119 のカード起草、§8 前半・§20・§28 のカードのレビューと承認。
- リード：Claude Opus 5.5　ワーカー：Claude Haiku 5.5
- 起動順：B 列・D 列を同時に起動。E 列（リード）は並行。

| 列 | タスク | ワーカー | 依存 | self-merge |
|---|---|---|---|---|
| B | T-0024 複素数型の一本化 | implementer | — | lead-only |
| B | T-0025 誘電体・導体・粗面 BSDF | implementer | — | lead-only |
| B | T-0026 カメラ方程式と薄レンズ | implementer | — | lead-only |
| B | T-0027 逐次面レンズの光線追跡 | implementer | — | lead-only |
| B | T-0028 簡易太陽 | implementer | — | lead-only |
| B | T-0029 分光画像 → XYZ → プレビュー出力 | implementer | — | lead-only |
| B | T-0032 `cargo xtask bench` の骨格 | implementer | — | lead-only |
| D | T-0121〜T-0126 カード起草 §8 061〜119 | card-writer | — | lead-only |
| E | T-0030 カードのレビューと承認（§8 001〜060、§20、§28、PH-03-016、PH-06-004） | lead | — | — |
| E | T-0031 AGENTS.md の coverage 更新規則の整合、`clippy.toml`（ADR-0002 §4） | lead | — | — |

### リード注記（2026-12-21）

- **共有ファイルは用意済み**：`echo-core/src/math/mod.rs` に `pub mod complex;`、`echo-optmat` に `bsdf`・`emission::sun`、`echo-observer` に `camera`・`lens`・`output` を宣言（プレースホルダ）。依存は追加済み（echo-observer に `echo-optmat` `serde` `toml`、echo-light に `rayon`）。`lib.rs`・`mod.rs` の宣言行と `Cargo.toml` は変更しない。
- **worktree**：作業開始時に必ず `git merge --ff-only main`。
- **coverage は変更しない**（統合時にリードが更新する。AGENTS.md も T-0031 でこの規則に揃える）。
- **テストの比較対象は実装と独立な値**（解析解、文献・データシートの表値、保存則）。同じ式を二度評価して比べるテストは受け入れ条件を満たさない。表値が入手できない場合は中断して報告する。
- 公開 API の物理量は `echo_core::units` の型。無次元量・角度は `f64`。
- 確認コマンド：`cargo xtask check`（`clippy.toml` で外部乱数・`SystemTime::now`・`RandomState` を禁止済み）。

---

### T-0024: 複素数型の一本化
- 種類: refactor　用語ID: PH-08-078、PH-08-052
- 担当パス: `crates/echo-core/src/math/complex.rs`、`crates/echo-core/tests/complex.rs`、`crates/echo-optmat/src/fresnel/`、`crates/echo-optmat/src/thinfilm/`
- 仕様: `echo_core::math::complex::Complex64`（`re`, `im`、四則、共役、絶対値、偏角、`sqrt`（主値、分岐を doc に明記）、`exp`、`from_polar`）。fresnel と thinfilm の自前複素数型を削除してこれに置き換える。**fresnel・thinfilm の公開関数名とシグネチャ（複素数の型名以外）は変えない**（T-0025 が並行して使う）。
- 受け入れ条件:
  - [x] 複素数の恒等式テスト（|z|² = z·z̄、sqrt(z)² = z、exp(iπ) = −1、分岐の不連続の位置）
  - [x] 既存の fresnel・thinfilm のテストが変更なしで全て通る
  - [x] `cargo xtask check` が通る

### T-0025: 誘電体・導体・粗面 BSDF
- 種類: implement　用語ID: PH-08-005、PH-08-008、PH-08-011、PH-08-083（異方性は後続。等方のみ）
- 担当パス: `crates/echo-optmat/src/bsdf/`、`crates/echo-optmat/tests/bsdf.rs`
- 読むべき文書: `AGENTS.md`、`docs/01_architecture.md` §6、`docs/02_light_transport_and_observer.md` §3.1、`crates/echo-optmat/src/{fresnel,microfacet,thinfilm}/` の公開 API
- **結果：部分完了**。`ThinFilmCoated` は仕様の `base` が二通りに読めるためワーカーが中断（正しい判断）。リード定義：「薄膜で被覆した滑らかな界面。フレネル項を多層膜（T-0017）の反射率・透過率に置き換える。`base` は基板の複素屈折率」として wave 03 に持ち越し。
- 仕様: 単一波長で評価する `Bsdf` 列挙型（`Lambert { albedo }`、`SmoothConductor { ior }`、`SmoothDielectric { eta_i, eta_t }`、`RoughConductor { ior, alpha }`、`RoughDielectric { eta_i, eta_t, alpha }`（Walter et al. 2007 "Microfacet Models for Refraction through Rough Surfaces"）、`ThinFilmCoated { base, layers }`（薄膜の反射率をフレネル項に使う））。`eval(wi, wo) -> f64`、`sample(wo, u: [f64;3]) -> Option<BsdfSample { wi, value, pdf, is_delta }>`、`pdf(wi, wo)`。局所座標（法線 +z）。放射輝度の η² スケーリング（非対称性）の扱いを doc に明記（Veach 1997 §5.2）。
- 受け入れ条件:
  - [x] 滑らかな誘電体：サンプルされる反射・透過の確率がフレネル R・T と一致（10⁵ サンプル、5σ）
  - [x] 粗い誘電体の白色炉：損失のない界面で ∫(反射＋透過) が α → 0 で 1、α = 0.5 で 1 以下（多重散乱の欠損）
  - [x] 相反性：反射成分で f(wi,wo) = f(wo,wi)、透過成分で f(wi,wo)/ηₒ² = f(wo,wi)/ηᵢ²（1e-10）（注：値 1e-3 以上で相対 1e-10、それ未満は絶対 1e-14。全反射近傍の 1/cos² 増幅のため。リード承認）
  - [x] `sample` の pdf と `pdf()` が一致し、MC 推定 ∫ f cos/pdf が数値積分と 5σ で一致
  - [x] `cargo xtask check` が通る

### T-0026: カメラ方程式と薄レンズ
- 種類: implement　用語ID: PH-28-001（露出）、PH-28-007（周辺減光）、PH-08-048（被写界深度）、PH-08-047（焦点形成）
- 担当パス: `crates/echo-observer/src/camera/`、`crates/echo-observer/tests/camera.rs`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §4
- 仕様: `ThinLensCamera { focal_length: Length, f_number: f64, focus_distance: Length, sensor_width: Length, sensor_height: Length }`。像面照度 `irradiance_on_sensor(L: Radiance or SpectralRadiance, field_angle) -> 照度` をカメラ方程式 E = π L T cos⁴θ / (4 N² (1+m)²)（m は倍率。出典：Kingslake "Lens Design Fundamentals" または Ray "Applied Photographic Optics"。版は確認できたものを書く）。薄レンズの光線生成（開口上の一様サンプリング、焦点面上の点を通る）。錯乱円径の解析式。
- 受け入れ条件:
  - [x] 開口を MC 積分した像面照度が、カメラ方程式（無限遠、軸上）と 5σ 以内（注：MC は近軸式ではなく厳密形 πL·a²/(v²+a²) に収束するため、MC は厳密形と 5σ、近軸式と厳密形の差は予測値 ε = a²/v² と一致することで検査。受け入れ条件の文言の不備をリードが承認）
  - [x] 軸外で cos⁴θ 則（薄レンズ・ケラレなし）と MC が 5σ 以内
  - [x] 焦点外の点光源のボケ径が錯乱円の解析式（c = A·|s−s_f|/s · f/(s_f−f)）と 1e-9
  - [x] `cargo xtask check` が通る

### T-0027: 逐次面レンズの光線追跡
- 種類: implement　用語ID: PH-08-041（色収差）、PH-08-042（球面収差）、PH-08-047（焦点形成）
- 担当パス: `crates/echo-observer/src/lens/`、`crates/echo-observer/tests/lens.rs`、`data/optics/lenses/`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §4.1、`crates/echo-optmat/src/dispersion/` の公開 API
- 仕様: レンズ処方 TOML（面ごとの曲率半径・面間隔・硝材名（`data/optics/glass/` の名前、空気は "air"）・有効半径、絞り面）。球面のみ（非球面は後続）。光線を物体側から像側へ逐次屈折（ベクトル形のスネル則、全反射・ケラレで終了）。近軸量（有効焦点距離、後側焦点距離）を近軸光線追跡で計算。空気の屈折率は 1（後続で Edlén 式）と doc に明記。テスト用処方はリードが実在設計を選ぶまで **N-BK7 の両凸単レンズ**（自作、`data/optics/lenses/test_biconvex_bk7.toml`、「テスト用」と明記）。
- 受け入れ条件:
  - [x] 薄肉近似の焦点距離がレンズメーカーの式（厚肉の式も）と 1e-9 相対で一致（近軸追跡）
  - [x] 実光線の焦点位置が開口高さとともに手前にずれる（正の単レンズの球面収差の符号）
  - [x] 486.1 nm（F 線）と 656.3 nm（C 線）の近軸焦点距離の差が、厚肉の式に N-BK7 の n_F・n_C を入れた値と 1e-9 相対（軸上色収差）
  - [x] エタンデュ（光線束の n²·A·Ω）がレンズ通過前後で保存される（MC、5σ）
  - [x] `cargo xtask check` が通る

### T-0028: 簡易太陽
- 種類: implement　用語ID: PH-08-059（黒体放射）、PH-08-058（熱放射光）
- 担当パス: `crates/echo-optmat/src/emission/sun.rs`、`crates/echo-optmat/tests/sun.rs`、`params/astro/sun.toml`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §3.5・§7、`docs/04_counterfactual_parameters.md` §4、`crates/echo-optmat/src/emission/planck.rs`
- 仕様: 太陽を「有効温度 T_eff の Planck 放射 × 周縁減光」の円盤とする（P1 の簡易モデル。P2 で恒星モデルに置換）。パラメータを `params/astro/sun.toml` に出典付きで登録：公称太陽半径 R☉ = 6.957×10⁸ m と公称有効温度 5772 K（IAU 2015 Resolution B3）、1 AU = 149 597 870 700 m（IAU 2012 Resolution B2）。周縁減光は一次の法則 I(μ)/I(1) = 1 − u(1 − μ)。u の値は出典（例：Allen's Astrophysical Quantities の可視域の値）で確認できたものだけを使い、確認できなければ u を波長に依らない定数として「要確認」の出典付きで置かず、中断して報告。円盤の放射輝度は、周縁減光込みの円盤平均が Planck(T_eff) になるよう規格化（全放射束が σT_eff⁴ 4πR² になる）。
- 受け入れ条件:
  - [x] 1 AU での全放射照度が σT_eff⁴ (R☉/1 AU)² と 1e-6 相対（円盤の数値積分。この値は約 1361 W m⁻² になる。TSI の観測値 1360.8 ± 0.5 W m⁻²（Kopp & Lean 2011, GRL 38, L01706）と 0.5% 以内であることも確認）
  - [x] 円盤中心と周縁の比が 1 − u（1e-12）
  - [x] パラメータの既定値ゴールデン（`params/DEFAULTS.lock`）を更新（リード承認：本タスクで新規登録する 3 パラメータに限る）
  - [x] `cargo xtask check` が通る

### T-0029: 分光画像 → XYZ → プレビュー出力
- 種類: implement　用語ID: PH-28-013（トーンマッピング）、PH-16-013（色覚）
- 担当パス: `crates/echo-observer/src/output/`、`crates/echo-observer/tests/output.rs`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §4.4・§4.5、`crates/echo-core/src/spectral/` の公開 API
- 仕様: 画素ごとの分光値（`Spectrum` または XYZ の累積）→ CIE XYZ → 線形 sRGB（IEC 61966-2-1:1999 の行列、D65）→ 露出係数を掛けて sRGB の伝達関数でエンコード → 8 bit の PPM（P6）と 32 bit float の PFM（外部 crate を使わない）。プレビューは「現像段（非物理）」であることを doc とファイルのコメントに明記。トーンマッピングは当面クリップのみ。
- 受け入れ条件:
  - [x] D65 白（XYZ = (0.95047, 1, 1.08883)）が線形 sRGB (1,1,1) に 1e-4 で写る（規格の行列の精度）
  - [x] sRGB 伝達関数の境界（0.0031308）で連続、既知点（線形 0.5 → 0.7353569…）と 1e-6
  - [x] PPM・PFM を書いて読み戻すとビット一致（PFM のエンディアン規約を doc に明記）
  - [x] `cargo xtask check` が通る

### T-0032: `cargo xtask bench` の骨格
- 種類: implement
- 担当パス: `xtask/src/bench.rs`（新規）、`crates/echo-bench/`（`Cargo.toml` を含む）
- 注意: `xtask/src/main.rs` への `bench` サブコマンドの追加は **リードが統合時に行う**（main.rs は変更しない。`pub fn run(args: &[String]) -> Result<(), String>` を用意する）。
- 仕様: `echo-bench` に std だけで書いた小さな計測器（ウォームアップ・反復・中央値・MAD）と最初のベンチ 3 本（Philox 10⁶ 個、Planck 10⁶ 評価、パストレーサの 64×64・16 spp 白色炉）を `[[bin]]` で用意。`cargo xtask bench` はそれを実行し、結果を `bench/results/<日付>-<git short hash>.json` に保存し、直前の結果と比べて 20% 以上遅くなった項目を警告する（失敗にはしない）。
- 受け入れ条件:
  - [x] ベンチ 3 本が走り JSON が出る（中央値・MAD・反復数・コミット）
  - [x] 回帰検出のロジックの単体テスト
  - [x] `cargo xtask check` が通る（bench は check に含めない）

### T-0121〜T-0126: 現象カード起草（§8 061〜119）
- 種類: card　ワーカー: echo-card-writer
- 読むべき文書: `AGENTS.md`、`templates/phenomenon_card.md`、`docs/adr/ADR-0002-foundation-placement.md` §2・§6、`docs/03_physics_domains.md` §8、`docs/02_light_transport_and_observer.md`、`coverage/s08.md` の該当行
- 担当パス: `cards/s08/` の該当 ID のファイルのみ

| タスク | 範囲 |
|---|---|
| T-0121 | PH-08-061 〜 PH-08-070 |
| T-0122 | PH-08-071 〜 PH-08-080 |
| T-0123 | PH-08-081 〜 PH-08-090 |
| T-0124 | PH-08-091 〜 PH-08-100 |
| T-0125 | PH-08-101 〜 PH-08-110 |
| T-0126 | PH-08-111 〜 PH-08-119 |

- 受け入れ条件
  - [x] 範囲内の全 ID にカードがあり、13 節すべての見出しがある
  - [x] 物理定数の値は書かず `params/` の ID で参照（ADR-0002 §2）。材料値は出典付きか「要確認」
  - [x] 実装済みの用語（PH-08-078, 079, 084, 085）は、実装（`crates/echo-optmat/src/fresnel/`・`microfacet/`、`crates/echo-light/src/integrator/`）とテストを読み、実装と一致させる

### T-0030: カードのレビューと承認（リード）
- 対象: §8 001〜060、§20、§28、PH-03-016、PH-06-004。
- 受け入れ条件
  - [x] 全カードの数値と出典を照合し、誤りを修正（物性・定数の表行を全件抽出して照合。誤り：空気の屈折率 1.000293 は 0 °C の値 → 15 °C の 1.000277 に修正。CODATA 2018 の版表記 7 箇所を SI 2019 / CODATA 2022 に修正）
  - [x] 横断的な論点（反事実パラメータの命名 `optics.*`/`observer.*`、区分の見直し、まとめカードの粒度、現像段の既定値）を ADR-0003 で決める
  - [x] 該当カードを SPEC、coverage を SPEC 以上に

### T-0031: 規則の整合（リード）
- 受け入れ条件
  - [x] AGENTS.md §3 手順 7 を「wave 中は coverage をリードが統合時に更新」に改める
  - [x] `clippy.toml` で外部乱数・`SystemTime::now`・`RandomState` を禁止（済）

---

## 振り返り（ウェーブ終了時にリードが記入）
- 完了 / 中断 / 差し戻し: **16 タスク**（B 7、D 6、E 2 ＋リード作業）。完了 15、部分完了 1（T-0025：`ThinFilmCoated` のみ未実装、仕様の曖昧さによる正しい中断）。中断→再開 1（T-0028：周縁減光の係数と IAU 公称値の出典が未確認で中断 → リードが IAU 2015 B3 を一次資料（arXiv:1510.07674 / Prša et al. 2016 Table 1）で確認し、周縁減光は経験係数を要しない灰色大気の Eddington 近似を T0 に採用して再開）。
  - 光学ブリッジ：複素数型の一本化（`Complex64`）、BSDF（Lambert・滑らか/粗い導体・誘電体、Walter 2007）、簡易太陽（1 AU の放射照度 1361 W m⁻² を σT⁴(R/AU)² と 1e-6、IAU 公称・Kopp & Lean の TSI と 0.5% 以内で再現）。
  - カメラ：カメラ方程式（厳密形と近軸形）、薄レンズ・錯乱円、逐次面レンズ（近軸 EFL・軸上色収差を厚肉の式と 1e-9、エタンデュ保存）、XYZ → sRGB プレビュー（PPM/PFM）。
  - 道具：`cargo xtask bench`（3 本、回帰 20% で警告）、`clippy.toml`（外部乱数・`SystemTime::now`・`RandomState` を禁止）。
  - カード：§8 の 061〜119 を起草（§8 は全 119 用語にカード）。§8 001〜060・§20・§28 を承認（ADR-0003）。
- リードの判断・修正:
  - ADR-0003（パラメータの名前空間、区分の見直し 3 件、多重散乱を省略しない、現像段は制作出力に適用しない、量子系は echo-micro の診断、規約の固定表）。
  - カードの空気の屈折率（1.000293 は 0 °C の値）を 15 °C の 1.000277 に修正、CODATA 2018 の版表記 7 箇所を修正。
  - T-0026 の受け入れ条件の文言不備（MC は近軸式ではなく厳密形に収束）を認め、厳密形を基準に再定義。
- 学び:
  - 「出典で確認できなければ中断」は今回も 2 件で機能した（N-BK7 は wave 01、太陽は wave 02）。リードが一次資料を探す手間は Web 検索＋取得エージェントで数分。**出典の確認はカードを書く段階（リード）で済ませておく**と、ワーカーの中断が減る。
  - 受け入れ条件の文言を物理的に厳密に書かないと、ワーカーは「満たせない」か「満たしたように見えるテスト」のどちらかになる（T-0026、wave 01 の T-0016）。T-0026 のワーカーは前者で正直に報告した。
  - ワーカー間の API 依存（T-0024 と T-0025）は「公開名を変えない」という制約を両方のカードに書くことで衝突せず並行できた。
  - カード 6 体・実装 7 体の並列で、リードの統合とレビューが律速。カードのレビューは「数値行の一括抽出→照合」が効率的。
- 次ウェーブの重点（wave 03）:
  1. **最初の画像**：太陽（T0）＋地面＋ガラス球のシーンを、BSDF 付きパストレーサ → 薄レンズ → センサー → RAW → sRGB プレビューまで通す（P1 の D1 への最短経路）。分光の白色炉（カラーブリーディングの閉形式）を追加。
  2. `ThinFilmCoated` の実装（リード定義どおり）、パストレーサへの BSDF 接続（ヒーロー波長・分散で単波長に縮退）。
  3. 逐次面レンズ → カメラへの接続（レンズを通した光線生成）、実在設計のレンズ処方を出典付きで 1 本。
  4. §8 061〜119 のカード承認。§6（熱放射の周辺）と §20/§28 の未実装用語の実装計画。
  5. 持ち越し：Malitson 原表照合、N-BK7 の有効波長範囲の確認、Rydberg 定数の登録要否。

### coverage 集計（wave 02 終了時）

```
分野        用語数      TODO      CARD      SPEC      IMPL  VERIFIED      DEMO
s01        47         0         0        41         6         0         0
s03        59        58         0         0         1         0         0
s06        62        61         0         0         1         0         0
s08       119         0        55        40        24         0         0
s20        22         0         0        19         3         0         0
s28        13         0         0         8         5         0         0
s30        40         0         0        35         5         0         0
s31        18         0         0        18         0         0         0
合計       1378      1117        55       161        45         0         0
```
