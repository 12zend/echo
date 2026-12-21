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
  - [ ] 複素数の恒等式テスト（|z|² = z·z̄、sqrt(z)² = z、exp(iπ) = −1、分岐の不連続の位置）
  - [ ] 既存の fresnel・thinfilm のテストが変更なしで全て通る
  - [ ] `cargo xtask check` が通る

### T-0025: 誘電体・導体・粗面 BSDF
- 種類: implement　用語ID: PH-08-005、PH-08-008、PH-08-011、PH-08-083（異方性は後続。等方のみ）
- 担当パス: `crates/echo-optmat/src/bsdf/`、`crates/echo-optmat/tests/bsdf.rs`
- 読むべき文書: `AGENTS.md`、`docs/01_architecture.md` §6、`docs/02_light_transport_and_observer.md` §3.1、`crates/echo-optmat/src/{fresnel,microfacet,thinfilm}/` の公開 API
- 仕様: 単一波長で評価する `Bsdf` 列挙型（`Lambert { albedo }`、`SmoothConductor { ior }`、`SmoothDielectric { eta_i, eta_t }`、`RoughConductor { ior, alpha }`、`RoughDielectric { eta_i, eta_t, alpha }`（Walter et al. 2007 "Microfacet Models for Refraction through Rough Surfaces"）、`ThinFilmCoated { base, layers }`（薄膜の反射率をフレネル項に使う））。`eval(wi, wo) -> f64`、`sample(wo, u: [f64;3]) -> Option<BsdfSample { wi, value, pdf, is_delta }>`、`pdf(wi, wo)`。局所座標（法線 +z）。放射輝度の η² スケーリング（非対称性）の扱いを doc に明記（Veach 1997 §5.2）。
- 受け入れ条件:
  - [ ] 滑らかな誘電体：サンプルされる反射・透過の確率がフレネル R・T と一致（10⁵ サンプル、5σ）
  - [ ] 粗い誘電体の白色炉：損失のない界面で ∫(反射＋透過) が α → 0 で 1、α = 0.5 で 1 以下（多重散乱の欠損）
  - [ ] 相反性：反射成分で f(wi,wo) = f(wo,wi)、透過成分で f(wi,wo)/ηₒ² = f(wo,wi)/ηᵢ²（1e-10）
  - [ ] `sample` の pdf と `pdf()` が一致し、MC 推定 ∫ f cos/pdf が数値積分と 5σ で一致
  - [ ] `cargo xtask check` が通る

### T-0026: カメラ方程式と薄レンズ
- 種類: implement　用語ID: PH-28-001（露出）、PH-28-007（周辺減光）、PH-08-048（被写界深度）、PH-08-047（焦点形成）
- 担当パス: `crates/echo-observer/src/camera/`、`crates/echo-observer/tests/camera.rs`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §4
- 仕様: `ThinLensCamera { focal_length: Length, f_number: f64, focus_distance: Length, sensor_width: Length, sensor_height: Length }`。像面照度 `irradiance_on_sensor(L: Radiance or SpectralRadiance, field_angle) -> 照度` をカメラ方程式 E = π L T cos⁴θ / (4 N² (1+m)²)（m は倍率。出典：Kingslake "Lens Design Fundamentals" または Ray "Applied Photographic Optics"。版は確認できたものを書く）。薄レンズの光線生成（開口上の一様サンプリング、焦点面上の点を通る）。錯乱円径の解析式。
- 受け入れ条件:
  - [ ] 開口を MC 積分した像面照度が、カメラ方程式（無限遠、軸上）と 5σ 以内
  - [ ] 軸外で cos⁴θ 則（薄レンズ・ケラレなし）と MC が 5σ 以内
  - [ ] 焦点外の点光源のボケ径が錯乱円の解析式（c = A·|s−s_f|/s · f/(s_f−f)）と 1e-9
  - [ ] `cargo xtask check` が通る

### T-0027: 逐次面レンズの光線追跡
- 種類: implement　用語ID: PH-08-041（色収差）、PH-08-042（球面収差）、PH-08-047（焦点形成）
- 担当パス: `crates/echo-observer/src/lens/`、`crates/echo-observer/tests/lens.rs`、`data/optics/lenses/`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §4.1、`crates/echo-optmat/src/dispersion/` の公開 API
- 仕様: レンズ処方 TOML（面ごとの曲率半径・面間隔・硝材名（`data/optics/glass/` の名前、空気は "air"）・有効半径、絞り面）。球面のみ（非球面は後続）。光線を物体側から像側へ逐次屈折（ベクトル形のスネル則、全反射・ケラレで終了）。近軸量（有効焦点距離、後側焦点距離）を近軸光線追跡で計算。空気の屈折率は 1（後続で Edlén 式）と doc に明記。テスト用処方はリードが実在設計を選ぶまで **N-BK7 の両凸単レンズ**（自作、`data/optics/lenses/test_biconvex_bk7.toml`、「テスト用」と明記）。
- 受け入れ条件:
  - [ ] 薄肉近似の焦点距離がレンズメーカーの式（厚肉の式も）と 1e-9 相対で一致（近軸追跡）
  - [ ] 実光線の焦点位置が開口高さとともに手前にずれる（正の単レンズの球面収差の符号）
  - [ ] 486.1 nm（F 線）と 656.3 nm（C 線）の近軸焦点距離の差が、厚肉の式に N-BK7 の n_F・n_C を入れた値と 1e-9 相対（軸上色収差）
  - [ ] エタンデュ（光線束の n²·A·Ω）がレンズ通過前後で保存される（MC、5σ）
  - [ ] `cargo xtask check` が通る

### T-0028: 簡易太陽
- 種類: implement　用語ID: PH-08-059（黒体放射）、PH-08-058（熱放射光）
- 担当パス: `crates/echo-optmat/src/emission/sun.rs`、`crates/echo-optmat/tests/sun.rs`、`params/astro/sun.toml`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §3.5・§7、`docs/04_counterfactual_parameters.md` §4、`crates/echo-optmat/src/emission/planck.rs`
- 仕様: 太陽を「有効温度 T_eff の Planck 放射 × 周縁減光」の円盤とする（P1 の簡易モデル。P2 で恒星モデルに置換）。パラメータを `params/astro/sun.toml` に出典付きで登録：公称太陽半径 R☉ = 6.957×10⁸ m と公称有効温度 5772 K（IAU 2015 Resolution B3）、1 AU = 149 597 870 700 m（IAU 2012 Resolution B2）。周縁減光は一次の法則 I(μ)/I(1) = 1 − u(1 − μ)。u の値は出典（例：Allen's Astrophysical Quantities の可視域の値）で確認できたものだけを使い、確認できなければ u を波長に依らない定数として「要確認」の出典付きで置かず、中断して報告。円盤の放射輝度は、周縁減光込みの円盤平均が Planck(T_eff) になるよう規格化（全放射束が σT_eff⁴ 4πR² になる）。
- 受け入れ条件:
  - [ ] 1 AU での全放射照度が σT_eff⁴ (R☉/1 AU)² と 1e-6 相対（円盤の数値積分。この値は約 1361 W m⁻² になる。TSI の観測値 1360.8 ± 0.5 W m⁻²（Kopp & Lean 2011, GRL 38, L01706）と 0.5% 以内であることも確認）
  - [ ] 円盤中心と周縁の比が 1 − u（1e-12）
  - [ ] パラメータの既定値ゴールデン（`params/DEFAULTS.lock`）を更新（リード承認：本タスクで新規登録する 3 パラメータに限る）
  - [ ] `cargo xtask check` が通る

### T-0029: 分光画像 → XYZ → プレビュー出力
- 種類: implement　用語ID: PH-28-013（トーンマッピング）、PH-16-013（色覚）
- 担当パス: `crates/echo-observer/src/output/`、`crates/echo-observer/tests/output.rs`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §4.4・§4.5、`crates/echo-core/src/spectral/` の公開 API
- 仕様: 画素ごとの分光値（`Spectrum` または XYZ の累積）→ CIE XYZ → 線形 sRGB（IEC 61966-2-1:1999 の行列、D65）→ 露出係数を掛けて sRGB の伝達関数でエンコード → 8 bit の PPM（P6）と 32 bit float の PFM（外部 crate を使わない）。プレビューは「現像段（非物理）」であることを doc とファイルのコメントに明記。トーンマッピングは当面クリップのみ。
- 受け入れ条件:
  - [ ] D65 白（XYZ = (0.95047, 1, 1.08883)）が線形 sRGB (1,1,1) に 1e-4 で写る（規格の行列の精度）
  - [ ] sRGB 伝達関数の境界（0.0031308）で連続、既知点（線形 0.5 → 0.7353569…）と 1e-6
  - [ ] PPM・PFM を書いて読み戻すとビット一致（PFM のエンディアン規約を doc に明記）
  - [ ] `cargo xtask check` が通る

### T-0032: `cargo xtask bench` の骨格
- 種類: implement
- 担当パス: `xtask/src/bench.rs`（新規）、`crates/echo-bench/`（`Cargo.toml` を含む）
- 注意: `xtask/src/main.rs` への `bench` サブコマンドの追加は **リードが統合時に行う**（main.rs は変更しない。`pub fn run(args: &[String]) -> Result<(), String>` を用意する）。
- 仕様: `echo-bench` に std だけで書いた小さな計測器（ウォームアップ・反復・中央値・MAD）と最初のベンチ 3 本（Philox 10⁶ 個、Planck 10⁶ 評価、パストレーサの 64×64・16 spp 白色炉）を `[[bin]]` で用意。`cargo xtask bench` はそれを実行し、結果を `bench/results/<日付>-<git short hash>.json` に保存し、直前の結果と比べて 20% 以上遅くなった項目を警告する（失敗にはしない）。
- 受け入れ条件:
  - [ ] ベンチ 3 本が走り JSON が出る（中央値・MAD・反復数・コミット）
  - [ ] 回帰検出のロジックの単体テスト
  - [ ] `cargo xtask check` が通る（bench は check に含めない）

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
  - [ ] 範囲内の全 ID にカードがあり、13 節すべての見出しがある
  - [ ] 物理定数の値は書かず `params/` の ID で参照（ADR-0002 §2）。材料値は出典付きか「要確認」
  - [ ] 実装済みの用語（PH-08-078, 079, 084, 085）は、実装（`crates/echo-optmat/src/fresnel/`・`microfacet/`、`crates/echo-light/src/integrator/`）とテストを読み、実装と一致させる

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
- 完了 / 中断 / 差し戻し:
- 学び:
- 次ウェーブの重点:
