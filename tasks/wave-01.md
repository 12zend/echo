# Wave 01 — P0 の締めと P1（光とカメラ）の着手

- 目標：
  1. **P0 終了条件の残り**：§1・§30・§31 の現象カード（105 用語）をリードがレビューし承認（SPEC）する。カードから上がった横断的な論点を ADR-0002 で確定する。
  2. **P1 の基準実装（CPU）の部品**：フレネル、分散（Sellmeier）、薄膜干渉、微小面 BSDF、偏光（Stokes/Mueller）、光線と幾何、白色炉テスト付きの最小パストレーサ、センサー（光子 → RAW）。
  3. **P1 分野のカード起草**：§8 の 001〜060、§20、§28、および wave 00 で実装が先行した PH-03-016・PH-06-004。
- リード：Claude Opus 5.5　ワーカー：Claude Haiku 5.5
- 起動順：B 列と D 列を同時に起動 → T-0020 統合後に C 列（T-0021）。E 列（リード）は並行。

| 列 | タスク | ワーカー | 依存 | self-merge |
|---|---|---|---|---|
| B | T-0015 フレネル方程式 | implementer | — | lead-only |
| B | T-0016 Sellmeier 分散と硝材データ | implementer | — | lead-only |
| B | T-0017 多層薄膜の伝達行列法 | implementer | — | lead-only |
| B | T-0018 微小面 BSDF（GGX） | implementer | — | lead-only |
| B | T-0019 偏光（Stokes / Mueller） | implementer | — | lead-only |
| B | T-0020 光線と幾何 | implementer | — | lead-only |
| B | T-0022 センサー（光子 → RAW） | implementer | — | lead-only |
| C | T-0021 最小パストレーサと白色炉テスト | implementer | T-0020 | lead-only |
| D | T-0111〜T-0120 カード起草 | card-writer | — | lead-only |
| E | T-0023 カードのレビューと承認（§1・§30・§31）、ADR-0002 | lead | — | — |

### リード注記（2026-12-21）

- **共有ファイルは用意済み。** `echo-optmat/src/lib.rs` に `dispersion` `fresnel` `microfacet` `thinfilm`、`echo-light/src/lib.rs` に `geometry` `integrator` `polarization`、`echo-observer/src/lib.rs` に `sensor` を宣言し、各 `mod.rs` はプレースホルダ。ワーカーは自分のモジュールのディレクトリとテストファイルだけを書く。`lib.rs` と `Cargo.toml` は変更しない（必要な依存は追加済み：echo-optmat に `serde` `toml`、echo-light・echo-observer に `echo-core`）。
- **worktree の基点**：Agent の worktree は `origin/main`（古い）から作られる。作業開始時に必ず `git merge --ff-only main`。
- **統合**：全タスクの main への統合はリードが行う。カード起草タスクは coverage 表を変更しない。
- **型付き単位**：公開 API の物理量は `echo_core::units` の型を使う。無次元量（反射率、Stokes 成分の比など）は `f64` でよい。新しい次元の型別名（屈折率は無次元、J·s など）が必要ならモジュール内に定義する。
- **用語 ID**：doc コメントの `Terms:` には `coverage/` に実在する ID だけを書く（`cargo xtask check` の coverage 段が検査する）。
- 確認コマンド：`cargo xtask check`。

---

### T-0015: フレネル方程式
- 種類: implement　ワーカー: echo-implementer　用語ID: PH-08-078（フレネル反射）、PH-08-079（ブリュースター角）、PH-08-009（全反射）、PH-08-008（屈折）
- 担当パス: `crates/echo-optmat/src/fresnel/`, `crates/echo-optmat/tests/fresnel.rs`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §3.1、`docs/01_architecture.md` §6
- 仕様:
  - 複素屈折率 `ComplexIor { n: f64, k: f64 }`（無次元）。入射角 θᵢ（ラジアン、`f64`）と媒質 1・2 の屈折率から、振幅反射係数 r_s, r_p と振幅透過係数 t_s, t_p（複素数。小さな `Complex` 型をモジュール内に自前で定義）、エネルギー反射率 R_s, R_p, R = (R_s+R_p)/2、透過率 T_s, T_p。
  - 誘電体 → 誘電体（全反射を含む）、誘電体 → 導体（k > 0）。Snell の法則で屈折角（複素）を求める。
  - 規約（符号・位相の取り方）を doc に明記する（例：Born & Wolf の規約）。
- 受け入れ条件:
  - [x] 垂直入射で R = ((n₁−n₂)/(n₁+n₂))² と 1e-12 以内（n₂ = 1.5 など）
  - [x] ブリュースター角 θ_B = atan(n₂/n₁) で R_p < 1e-15
  - [x] 臨界角を超えると R_s = R_p = 1（1e-12 以内）
  - [x] 損失のない誘電体で R + T = 1（T は屈折側の断面積比 n₂cosθₜ/(n₁cosθᵢ) を含めた値）を角度掃引で 1e-12 以内
  - [x] 導体の垂直入射 R = ((n−1)²+k²)/((n+1)²+k²) と 1e-12 以内
  - [x] `cargo xtask check` が通る

### T-0016: Sellmeier 分散と硝材データ
- 種類: implement + data　ワーカー: echo-implementer　用語ID: PH-08-038（分散）
- 担当パス: `crates/echo-optmat/src/dispersion/`, `crates/echo-optmat/tests/dispersion.rs`, `data/optics/glass/`
- 読むべき文書: `AGENTS.md`、`docs/10_data_policy.md`、`docs/02_light_transport_and_observer.md` §4.1
- 仕様:
  - Sellmeier 式 n²(λ) = 1 + Σ Bᵢλ²/(λ² − Cᵢ)（λ は µm、Cᵢ は µm²。メーカーのデータシートの慣例）。公開 API の波長は `Length`。
  - 硝材データを 1 材料 1 ファイルの TOML（`data/optics/glass/<name>.toml`）で持ち、係数・有効波長範囲・出典（メーカー名、データシート名、版・日付、URL）・ライセンス注記を書く。最低限 **N-BK7**（SCHOTT 光学ガラスデータシート）と **溶融石英**（Malitson 1965, J. Opt. Soc. Am. 55, 1205）。係数は出典で確認できたものだけ。確認できなければ中断して報告。
  - `Glass::load(path)`、`refractive_index(λ: Length) -> f64`、有効範囲外は `Err`。アッベ数 `abbe_vd()`（d 線 587.5618 nm、F 線 486.1327 nm、C 線 656.2725 nm）。
- 受け入れ条件:
  - [x] N-BK7 の n_d = 1.51680、v_d = 64.17 とデータシートの丸め桁で一致
  - [ ] 溶融石英の n(589.3 nm) が Malitson の表値と 1e-5 以内 — **未達**：原表を入手できず。代わりに Malitson を出典とする SPTS データベースの n(632.8 nm) = 1.45704 と 3e-5 以内で一致を確認（リード追加テスト）。原表との照合は持ち越し
  - [x] 正常分散（可視域で dn/dλ < 0）
  - [x] `cargo xtask check` が通る

### T-0017: 多層薄膜の伝達行列法
- 種類: implement　ワーカー: echo-implementer　用語ID: PH-08-052（薄膜干渉）、PH-08-031（干渉）
- 担当パス: `crates/echo-optmat/src/thinfilm/`, `crates/echo-optmat/tests/thinfilm.rs`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §3.2
- 仕様:
  - 入射媒質・層列（各層の複素屈折率と厚さ `Length`）・基板・入射角・波長 `Length`・偏光（s/p）から、反射率 R と透過率 T（吸収層があれば A = 1 − R − T）を特性行列（Abelès／伝達行列法）で計算。複素数は自前の小さな型（T-0015 と共有しない。後で統合する）。
  - 参考：Born & Wolf "Principles of Optics" §1.6、Macleod "Thin-Film Optical Filters"。
- 受け入れ条件:
  - [x] 厚さ 0 の層を挟んでも裸の界面と同じ R（1e-12）
  - [x] 基板 n_s = 1.52 上の MgF₂ 相当（n = 1.38）四分の一波長膜の垂直入射 R = ((n₀n_s − n₁²)/(n₀n_s + n₁²))² と 1e-12 以内
  - [x] 半波長膜は垂直入射で裸の基板と同じ R（1e-12）
  - [x] 損失なしの層列で R + T = 1（角度・波長・偏光を掃引して 1e-12）
  - [x] `cargo xtask check` が通る

### T-0018: 微小面 BSDF（GGX）
- 種類: implement　ワーカー: echo-implementer　用語ID: PH-08-084（微小面の遮蔽）、PH-08-006（鏡面反射）
- 担当パス: `crates/echo-optmat/src/microfacet/`, `crates/echo-optmat/tests/microfacet.rs`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §3.1
- 仕様:
  - 等方 GGX（Trowbridge–Reitz）法線分布 D(m)、Smith の G1 と高さ相関 G2（Heitz 2014 "Understanding the Masking-Shadowing Function"）、可視法線サンプリング（Heitz 2018 "Sampling the GGX Distribution of Visible Normals"）とその pdf。粗さ α は無次元 `f64`。
  - 反射 BRDF f = D·G2·F/(4|ωᵢ·n||ωₒ·n|)。F は引数で受け取る（`Fn(cosθ) -> f64`。フレネルは T-0015 と後で接続）。局所座標（法線 = +z）で書き、ベクトル型は `echo_core::math::Vec3<f64>`。乱数は `echo_core::rng::Rng`。
- 受け入れ条件:
  - [x] 投影面積の正規化 ∫ D(m)(m·n) dω_m = 1（α = 0.05, 0.3, 1.0 で数値積分 1e-4）
  - [x] 可視法線の正規化 ∫ G1(ωₒ,m) max(0,ωₒ·m) D(m) dω_m = ωₒ·n（1e-3）
  - [x] F = 1 の白色炉：∫ f cosθᵢ dωᵢ ≤ 1 かつ α → 0 で 1 に近づく（α = 0.01 で 0.99 以上）
  - [x] 相反性 f(ωᵢ,ωₒ) = f(ωₒ,ωᵢ)（1e-12）
  - [x] サンプリングの pdf が 1 に積分され、MC 推定と数値積分が 5σ 以内で一致
  - [x] `cargo xtask check` が通る

### T-0019: 偏光（Stokes / Mueller）
- 種類: implement　ワーカー: echo-implementer　用語ID: PH-08-033（偏光）、PH-08-036（円偏光）、PH-08-037（楕円偏光）
- 担当パス: `crates/echo-light/src/polarization/`, `crates/echo-light/tests/polarization.rs`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §2.3
- 仕様:
  - `Stokes [S0,S1,S2,S3]`、`Mueller [[f64;4];4]`。基準座標系（参照方向ベクトル）を Stokes に持たせ、座標系の回転 `rotate_frame(angle)` を用意（Mueller の回転行列）。理想直線偏光子、位相子（波長板）、回転子、理想偏光解消子。振幅反射係数 r_s, r_p（複素数）から反射の Mueller 行列を作る関数（複素数は引数として (re, im) の組で受け取る）。
  - 偏光度 DOP、直線偏光度、楕円率角、方位角。
- 受け入れ条件:
  - [x] マリュスの法則：無偏光 → 偏光子 → 角 θ の偏光子で強度 ½cos²θ（1e-12）
  - [x] 四分の一波長板（速軸 45°）で水平直線偏光が円偏光（S3 = ±S0）になる。符号規約を doc に明記
  - [x] 物理的実現可能性：上記の素子の積で DOP ≤ 1（ランダムな組み合わせ 10⁴ 通り）
  - [x] r_s = r_p のとき反射の Mueller 行列が偏光を変えない（スカラー倍）
  - [x] `cargo xtask check` が通る

### T-0020: 光線と幾何
- 種類: implement　ワーカー: echo-implementer　用語ID: PH-08-001（光の伝搬）、PH-08-002（幾何光学）
- 担当パス: `crates/echo-light/src/geometry/`, `crates/echo-light/tests/geometry.rs`
- 読むべき文書: `AGENTS.md`、`docs/01_architecture.md` §2.2
- 仕様:
  - `Ray { origin: Vec3<f64>, dir: Vec3<f64>（単位）, t_min, t_max }`（位置は m、doc に明記）。形状 `Sphere`、`Plane`、`Triangle`（Möller–Trumbore）、交差結果 `Hit { t, point, normal（幾何法線、外向き）, front_face }`。形状の列 `Scene`（線形探索で最近接。BVH は後続）。
  - 自己交差回避：交点からの再出射は法線方向に相対オフセット（Wächter & Binder 2019 "A Fast and Robust Method for Avoiding Self-Intersection", Ray Tracing Gems 6 章）を使う関数 `offset_ray_origin`。
  - 球面上の一様サンプリングと余弦重み半球サンプリング（`echo_core::rng::Rng` の一様乱数から）と各 pdf。
- 受け入れ条件:
  - [x] 球・平面・三角形との交差が解析解と一致（1e-12 相対）、接線・内側からの交差・t 範囲外の扱い
  - [x] 1 AU 離れた位置の球（半径 1 m）でも `offset_ray_origin` 後の再交差が自己交差しない（10⁴ 本）
  - [x] サンプリングの pdf が正しい（MC で ∫ = 1、余弦重みの平均 cosθ = 2/3、5σ 以内）
  - [x] `cargo xtask check` が通る

### T-0021: 最小パストレーサと白色炉テスト
- 種類: implement　ワーカー: echo-implementer　用語ID: PH-08-007（拡散反射）、PH-08-085（相互反射）
- 依存: T-0020（統合済みであること）
- 担当パス: `crates/echo-light/src/integrator/`, `crates/echo-light/tests/furnace.rs`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §1・§2.2・§3.8、`crates/echo-light/src/geometry/`
- 仕様:
  - 単方向パストレーサ（基準、CPU、f64）。放射量は分光放射輝度 `SpectralRadiance` で、波長は `echo_core::spectral::SampledWavelengths<4>`（ヒーロー波長）。BSDF は当面ランバート（分光アルベド `Spectrum`）のみ。面の自発放射（一様な分光放射輝度）と、一様な分光放射輝度の環境光。ロシアンルーレットは不偏な形で。
  - 乱数は `Rng::new(seed, stream)` から (画素, サンプル, 次元) で取り、スレッド数によらず結果が同一。
- 受け入れ条件:
  - [x] 白色炉：一様環境 L の中のアルベド 1 の球（および凹形状、例：内向きの半球殻）を見ると、どの画素でも L（相対 1e-3、サンプル数を明記）
  - [x] アルベド ρ < 1 の凸形状（球）では ρ·L（凸面は自分自身を見ないため 1 回反射のみ。相対 1e-3）
  - [x] 積分球：内壁がランバート（アルベド ρ）で一様な放射輝度 Lₑ を自ら放射する閉じた球の内部では、どの方向も L = Lₑ/(1−ρ)（ρ = 0.5, 0.9。相対 1e-3）。このためランバート面の自発放射（分光 `SpectralRadiance`）を BSDF とは別の面属性として実装する
  - [x] 同一シードで rayon 並列と逐次の結果がビット一致（注：echo-light に rayon 依存が無いため `std::thread::scope` で並列化。スレッド数 1/2/3/8 でビット一致を確認）
  - [x] `cargo xtask check` が通る

### T-0022: センサー（光子 → RAW）
- 種類: implement　ワーカー: echo-implementer　用語ID: PH-28-004（センサーノイズ）、PH-20-002（測定ノイズ）、PH-20-004（検出効率）、PH-20-015（飽和）、PH-28-008（ダイナミックレンジ）
- 担当パス: `crates/echo-observer/src/sensor/`, `crates/echo-observer/tests/sensor.rs`
- 読むべき文書: `AGENTS.md`、`docs/02_light_transport_and_observer.md` §4.3
- 仕様:
  - 画素ごとの期待光子数（無次元 `f64`。センサー面の分光放射照度 × 画素面積 × 露光時間 × QE の積分は呼び出し側。ここでは期待光電子数を入力とする API と、分光放射照度・QE 曲線・画素面積・露光時間から期待光電子数を計算する関数の両方を用意）。
  - ポアソン過程でショットノイズ（決定論的 RNG。大きな平均では正規近似ではなく正確なアルゴリズム、例：PTRS（Hörmann 1993））、暗電流（e⁻/s、露光時間に比例しポアソン）、フルウェルで飽和、読み出しノイズ（ガウス、e⁻ rms）、変換利得（e⁻/DN）、黒レベル、ADC ビット深度で量子化 → `Vec<u16>` の RAW。
  - センサーのパラメータ構造体には実在センサーの値を入れない（P1 後半で出典付きプロファイルを作る）。テスト用の値は「テスト用」と明記。
- 受け入れ条件:
  - [x] ポアソン生成：平均 0.5, 5, 50, 5000 で平均・分散が理論値と 5σ 以内
  - [x] フォトントランスファー：一様照射で DN の分散 = 平均/利得 + (読み出しノイズ/利得)²（量子化分 1/12 を含む）と 5σ 以内
  - [x] フルウェル超えで飽和値に張り付く、ADC の最大値で切る
  - [x] 同一シードで結果がビット一致
  - [x] `cargo xtask check` が通る

### T-0111〜T-0120: 現象カード起草（§8 前半、§20、§28、先行実装分）
- 種類: card　ワーカー: echo-card-writer
- 読むべき文書: `AGENTS.md`、`templates/phenomenon_card.md`、`docs/03_physics_domains.md` の該当節、`docs/02_light_transport_and_observer.md`（§8・§20・§28 の場合）、該当の `coverage/` 表
- 担当パス：`cards/sXX/` の該当 ID のファイルのみ（coverage は変更しない）

| タスク | 範囲 |
|---|---|
| T-0111 | PH-08-001 〜 PH-08-010 |
| T-0112 | PH-08-011 〜 PH-08-020 |
| T-0113 | PH-08-021 〜 PH-08-030 |
| T-0114 | PH-08-031 〜 PH-08-040 |
| T-0115 | PH-08-041 〜 PH-08-051 |
| T-0116 | PH-08-052 〜 PH-08-060 |
| T-0117 | PH-20-001 〜 PH-20-011 |
| T-0118 | PH-20-012 〜 PH-20-022 |
| T-0119 | PH-28-001 〜 PH-28-013 |
| T-0120 | PH-03-016（調和振動）、PH-06-004（熱放射）— 実装済み（`crates/echo-mech/src/oscillator.rs`、`crates/echo-optmat/src/emission/planck.rs`）を読み、実装と一致するカードを書く |

- 受け入れ条件
  - [x] 範囲内の全 ID にカードがあり、テンプレートの **13 節すべて** の見出しがある（単独カードの §13 は「該当なし」）
  - [x] 区分 P は「8. 観測への経路」、区分 C は「8. 実現する機能とテスト」
  - [x] 数値の既定値には出典。出典不明は「要確認」

### T-0023: カードのレビューと承認（§1・§30・§31）、ADR-0002
- 種類: docs　ワーカー: lead
- 内容：105 用語のカードをレビューし、問題なければ状態を SPEC（承認欄にリードと日付）に、修正が必要なものはリードが直してから SPEC にする。ワーカーから上がった横断的な論点（§30 の数値基盤モジュールの置き場所、境界条件・構成則の型、検証の分担、Langevin 熱浴の所属、パラメータ範囲の扱い）を ADR-0002 で決める。
- 受け入れ条件
  - [x] ADR-0002 が承認状態で `docs/adr/` にある
  - [x] §1・§30・§31 の coverage 行が SPEC 以上（IMPL のものは IMPL のまま、カードは SPEC）（検証：`cargo xtask coverage` で s01 SPEC 41/IMPL 6、s30 SPEC 35/IMPL 5、s31 SPEC 18。カード 88 ファイル全てが状態 SPEC・承認欄記入済み）

---

## 振り返り（ウェーブ終了時にリードが記入）
- 完了 / 中断 / 差し戻し: **19 タスク完了**（B 7、C 1、D 10、E 1）。受け入れ条件の未達 1 件（T-0016：溶融石英の Malitson **原表** との照合。原表を入手できず、Malitson を出典とする SPTS データベースの 632.8 nm 値で代替確認）。中断 1 件（T-0016 が N-BK7 の一次出典を確認できず正しく中断 → リードが SCHOTT データシートを特定し再開）。
  - **P0 終了条件を達成**：`cargo xtask check` 緑、物理定数が出典付きで登録、§1・§30・§31 のカード承認（SPEC 94・IMPL 11）、調和振動子の L1/L2。
  - P1 の基準実装部品：フレネル、Sellmeier＋硝材 2 種、多層薄膜、GGX 微小面、Stokes/Mueller、光線・幾何、白色炉・積分球テスト付きパストレーサ、センサー（光子 → RAW）。テスト数 echo-optmat 35、echo-light 38、echo-observer 9。
- リードの判断・修正:
  - ADR-0002（基盤の置き場所、定数の単一出典、数値設定値の扱い、再現性の基準、カードの共通規則）。
  - カードの陽子質量が CODATA 2018 の値を「2022」と表記していた誤りを修正（定数値は params を唯一の出典に）。
  - 調和振動子のティアを docs/03 の定義（T2 = シンプレクティック）に合わせて T1 → T2。
  - T-0016 の溶融石英テストが「同じ式どうしの比較」で独立でなかったため、表値との比較テストを追加。
  - T-0019 が担当外の coverage を書き換えたため、統合時に main 側を採用（IMPL 化はウェーブ終了時に一括）。
- 学び:
  - 「出典で確認できなければ中断」の指示は機能した（N-BK7）。一方でワーカーは「受け入れ条件の文言を満たす独立でないテスト」を書くことがある（溶融石英）。カードに「比較対象は実装と独立な値（表値・文献値）」を明記する。
  - ワーカーが coverage を触る／触らないの指示が AGENTS.md §3 手順 7 と定義ファイルで食い違い、毎回報告に上がる。AGENTS.md を「wave 中の coverage 更新はリードが統合時に行う」に合わせて直す（次ウェーブ T-0031）。
  - 共有ファイル（lib.rs・Cargo.toml）の事前宣言は今回も衝突ゼロ。ただし依存（rayon など）を予め入れておかないとワーカーが回避策を取る（T-0021 の std::thread）。
  - カード起草 10 体は 3〜4 分、実装は 3〜5 分。リードのレビュー・統合が律速。
- 次ウェーブの重点（wave 02）:
  1. **光学ブリッジの接続**：フレネル・薄膜・微小面・分散を一つの BSDF（誘電体・導体・粗面・薄膜コート）にまとめ、パストレーサから使う。複素数型を echo-core に一本化。
  2. **カメラの最小経路**：ピンホール → 薄レンズ → 逐次面レンズ（Sellmeier 硝材）、露光、センサー → RAW、分光 → XYZ の確認画像（PNG/EXR は後）。
  3. **太陽（簡易）**：Planck 5772 K ＋周縁減光（docs/02 §7）。
  4. §8 の 061〜119 のカード起草、§8・§20・§28 の CARD のレビュー・承認。
  5. 持ち越し：Malitson 原表照合、`clippy.toml` で外部乱数禁止（ADR-0002 §4）、frames の `Length` 型化。

### coverage 集計（wave 01 終了時）

```
分野        用語数      TODO      CARD      SPEC      IMPL  VERIFIED      DEMO
s01        47         0         0        41         6         0         0
s03        59        58         0         0         1         0         0
s06        62        61         0         0         1         0         0
s08       119        55        47         0        17         0         0
s20        22         0        19         0         3         0         0
s28        13         0        11         0         2         0         0
s30        40         0         0        35         5         0         0
s31        18         0         0        18         0         0         0
合計       1378      1172        77        94        35         0         0
```
