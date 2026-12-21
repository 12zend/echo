# Wave 00 — 基盤の立ち上げ（P0）

- 目標：リポジトリを作り、`cargo xtask check` が緑の状態で、単位・定数・パラメータ・分光型・RNG・状態ストア・スケジューラの最小版と、カバレッジ集計が動くこと。並行して §1・§30・§31 の現象カードの起草を始める。
- リード：Claude Opus 5.5　ワーカー：Claude Haiku 5.5（`.claude/agents/`）
- 起動順：**A 列（リード）を先に終えて main に統合** → B 列（並列）→ C 列（並列）。カード起草（D 列）は A 列の T-0001 完了後ならいつでも並列で走らせてよい。

| 列 | タスク | ワーカー | 依存 | self-merge |
|---|---|---|---|---|
| A | T-0001 リポジトリ初期化 | lead | — | — |
| A | T-0002 ワークスペース骨格と ADR-0001 確定 | lead | T-0001 | — |
| B | T-0003 型付き単位 | implementer | T-0002 | lead-only |
| B | T-0004 物理定数 TOML | implementer | T-0002 | allowed |
| B | T-0007 カウンタベース RNG | implementer | T-0002 | lead-only |
| B | T-0008 xtask check | implementer | T-0002 | lead-only |
| B | T-0009 coverage ツール | implementer | T-0002 | lead-only |
| B | T-0011 数学・階層座標 | implementer | T-0002 | lead-only |
| C | T-0005 パラメータレジストリ | implementer | T-0003, T-0004 | lead-only |
| C | T-0006 分光型と CIE 等色関数 | implementer | T-0003 | lead-only |
| C | T-0010 状態ストアと Process トレイト | lead（設計）→ implementer | T-0003 | lead-only |
| C | T-0012 調和振動子プロセスとスケジューラ最小版 | implementer | T-0010 | lead-only |
| C | T-0013 Planck 放射と黒体テスト | implementer | T-0006 | lead-only |
| C | T-0014 検証ハーネスの骨格 | verifier | T-0008 | lead-only |
| D | T-0101〜T-0110 カード起草 §1, §30, §31 | card-writer | T-0001 | allowed |

### リード注記（2026-12-21、T-0002 完了時点）

並列作業で共有ファイルを触らずに済むよう、T-0002 で次を用意した。各タスクはこれを前提にする。

- **echo-core のモジュールは宣言済み。** `crates/echo-core/src/lib.rs` に `units` `spectral` `rng` `state` `process` `math` `frames` `scheduler` `terms` を宣言し、各 `mod.rs`（`process.rs`）はプレースホルダ。ワーカーは自分のモジュールのディレクトリだけを書き、`lib.rs` と `crates/echo-core/Cargo.toml` は変更しない（dev-dependencies に `rayon`, `trybuild` は追加済み）。
- **xtask はディスパッチ済み。** `xtask/src/main.rs` が `check` → `check::run`、`coverage` → `coverage::run` を呼ぶ。T-0008 は `xtask/src/check.rs`（と必要なら `xtask/src/check/`）、T-0009 は `xtask/src/coverage.rs` だけを書く。**xtask は外部 crate を使わず std のみ**で書く（`xtask/Cargo.toml` を両者が触らないため）。
- **用語 ID 定数**：`crates/echo-core/src/terms.rs` が `TermId` を定義し、`OUT_DIR/terms_generated.rs` を `include!` する。`build.rs` は空ファイルを生成するプレースホルダで、T-0009 が実装する。
- **依存の追加**：ルート `Cargo.toml` の `[workspace.dependencies]` にある crate（`rayon` `typenum` `serde` `serde_json` `toml` `thiserror` `sha2` `trybuild`）だけを使う。他が必要ならリードに報告する。
- **統合**：wave 00 では全タスクの main への統合をリードが行う（self-merge: allowed のタスクも worktree ブランチへのコミットまで）。カード起草タスク（D 列）は coverage 表を変更しない。統合時にリードが CARD に更新する。
- **check コマンド**：T-0008 統合までは `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace` を使う。

担当パスの追加・明確化：

| タスク | 追加・明確化した担当パス |
|---|---|
| T-0003 | `crates/echo-core/tests/ui/`（trybuild のケース）。次元は `typenum` の型レベル整数 7 個で表す（リード決定、echo-core の依存に追加済み） |
| T-0004 | `params/core/constants.toml` は 1 ファイルに全定数を置く |
| T-0007 | `crates/echo-core/tests/rng.rs` |
| T-0008 | `xtask/src/check.rs`（`main.rs` は変更しない） |
| T-0009 | `xtask/src/coverage.rs`, `crates/echo-core/build.rs`, `crates/echo-core/tests/terms.rs` |
| T-0011 | `crates/echo-core/tests/math.rs`, `crates/echo-core/tests/frames.rs` |

---

### T-0001: リポジトリ初期化
- 種類: chore　ワーカー: lead
- **目的**：git リポジトリを main ブランチで作り、計画文書一式を最初のコミットにする。
- **受け入れ条件**
  - [x] `git init -b main`、本計画の全ファイルをコミット（注：リポジトリ作成と計画の取り込みはユーザーの `77a89c7 Initial commit` / `f49406d Setup` で済んでいたため、`chore: import echo plan` という名前のコミットは作っていない）
  - [x] `.gitignore`（target/, *.exr の出力先, data のキャッシュ）
  - [x] 以後のコミット規則（AGENTS.md §0）を確認

### T-0002: ワークスペース骨格と ADR-0001 確定
- 種類: implement　ワーカー: lead
- **目的**：Cargo ワークスペースと空の crate 群（`docs/01` §11 の一覧＋xtask）を作り、ADR-0001 を承認状態にする。
- **担当パス**：`Cargo.toml`, `crates/*/Cargo.toml`, `crates/*/src/lib.rs`, `xtask/`, `docs/adr/`
- **受け入れ条件**
  - [x] `cargo build --workspace` が通る
  - [x] 各 crate の `lib.rs` に担当分野を doc コメントで記載
  - [x] ADR-0001 の状態を「承認」に更新（実機で GPU バックエンドの動作を確認した結果を追記）

### T-0003: 型付き単位
- 種類: implement　ワーカー: echo-implementer　用語ID: PH-01-047（特性スケール）、PH-01-040（次元解析）
- **担当パス**：`crates/echo-core/src/units/`, `crates/echo-core/tests/units.rs`
- **読むべき文書**：`AGENTS.md`、`docs/01_architecture.md` §2.1、`docs/adr/ADR-0001-tech-stack.md`
- **仕様**：SI 基本 7 次元のコンパイル時次元型。`Length`, `Time`, `Mass`, `Temperature`, `Energy`, `Power`, `Pressure`, `Velocity`, `SpectralRadiance`（W·sr⁻¹·m⁻²·nm⁻¹ は m⁻³ を含む点に注意し、nm 単位の扱いを doc に明記）等の別名。`f64` を基底とし、`f32` 版をジェネリックで持つ。四則演算で次元が正しく合成されること。
- **受け入れ条件**
  - [x] 異なる次元の加算がコンパイルエラーになることを `trybuild` で確認
  - [x] `Length / Time` が `Velocity` 型になる
  - [x] `cargo test -p echo-core units` が通る

### T-0004: 物理定数 TOML
- 種類: data　ワーカー: echo-implementer　用語ID: PH-01-039（物理定数）
- **担当パス**：`params/core/constants.toml`, `data/core/codata/README.md`
- **読むべき文書**：`AGENTS.md`、`docs/04_counterfactual_parameters.md` §4、`docs/10_data_policy.md`
- **仕様**：CODATA の **最新版** 推奨値で c, h, ħ, k_B, e, ε₀, μ₀, G, N_A, m_e, m_p, m_n, σ（Stefan–Boltzmann）, α を登録。各項目に label, unit, default, uncertainty, source（版と URL）, range, propagation, affects（空でよい）, keyframable, terms。
- **受け入れ条件**
  - [x] TOML が構文的に正しい（`python3 -c "import tomllib; ..."` などで確認）
  - [x] 全項目に出典の版が書かれている
  - [x] σ と (2π⁵k_B⁴)/(15h³c²) の値の整合をメモで確認（手計算結果を README に記載）

### T-0005: パラメータレジストリ
- 種類: implement　ワーカー: echo-implementer
- **担当パス**：`crates/echo-params/`
- **読むべき文書**：`AGENTS.md`、`docs/04_counterfactual_parameters.md` 全体
- **仕様**：`params/**/*.toml` を読み込み、ID → 型付き値の辞書を作る。上書き（シーン指定）と伝播モード（consistent/local/direct の枠組み。依存グラフの再計算は後のタスク）。全既定値のハッシュを計算する関数。非既定値の一覧を出す関数（再現メタデータ用）。
- **受け入れ条件**
  - [x] 既定値ゴールデンテスト：既定値ハッシュが `params/DEFAULTS.lock` と一致（lock ファイルも作る）
  - [x] 未知の ID・単位の不一致・範囲外を検出してエラー
  - [x] `cargo test -p echo-params` が通る

### T-0006: 分光型と CIE 等色関数
- 種類: implement　ワーカー: echo-implementer　用語ID: PH-08-038（分散）ほか基盤
- **担当パス**：`crates/echo-core/src/spectral/`, `data/color/cie/`
- **読むべき文書**：`AGENTS.md`、`docs/02_light_transport_and_observer.md` §2
- **仕様**：`SampledWavelengths<4>`（ヒーロー波長、360–830 nm の回転）、`SampledSpectrum<4>`、区分線形の `Spectrum`。CIE 1931 2° 等色関数（1 nm 刻み）を取得スクリプトで生成し、ライセンスをメタデータに記録。分光→XYZ 変換。
- **受け入れ条件**
  - [x] 等エネルギースペクトルの XYZ が文献値と一致（相対誤差 1e-4）
  - [x] ヒーロー波長の推定量が不偏であることをモンテカルロで確認

### T-0007: カウンタベース RNG
- 種類: implement　ワーカー: echo-implementer　用語ID: PH-30-037（決定論的再現性）
- **担当パス**：`crates/echo-core/src/rng/`
- **仕様**：Philox4x32-10。キー＝(シード, ストリーム ID)、カウンタ＝(画素, サンプル, 次元)。`f32`/`f64` 一様乱数。公開されている既知解テストベクトルとの一致。
- **受け入れ条件**
  - [x] 既知解テストベクトルと一致
  - [x] 並列（rayon）で生成しても結果が同一

### T-0008: xtask check
- 種類: implement　ワーカー: echo-implementer
- **担当パス**：`xtask/`
- **仕様**：`cargo xtask check` で fmt --check、clippy -D warnings、test --workspace、既定値ゴールデン（T-0005 後に有効化）、coverage 整合（T-0009 後に有効化）を順に実行。どこで失敗したか分かる出力。
- **受け入れ条件**
  - [x] 空のワークスペースで成功する
  - [x] わざと fmt を崩すと失敗する

### T-0009: coverage ツール
- 種類: implement　ワーカー: echo-implementer
- **担当パス**：`xtask/src/coverage.rs`, `crates/echo-core/build.rs`（用語 ID 定数の生成）
- **読むべき文書**：`coverage/README.md`
- **仕様**：`coverage/s*.md` の表を解析し、(1) 状態の集計（分野別・全体）、(2) ID の重複・欠番検査、(3) `crates/` 内の `PH-xx-yyy` 参照が表に存在するか、(4) 状態が IMPL 以上の ID がコード中に参照されているか、を検査。`echo-core` に `pub const PH_05_063: TermId` 形式の定数を生成。
- **受け入れ条件**
  - [x] 現在の表で合計 1378 用語、全 TODO と集計される
  - [x] 存在しない ID をコードに書くと失敗する

### T-0010: 状態ストアと Process トレイト
- 種類: implement　ワーカー: lead が設計（API を `docs/01` §3 に確定）→ echo-implementer が実装
- **担当パス**：`crates/echo-core/src/state/`, `crates/echo-core/src/process.rs`
- **受け入れ条件**
  - [x] フィールド登録（名前・単位・所有プロセス）、読み書き宣言違反の検出（デバッグビルド）
  - [x] 保存量の収支を StepReport で返せる

### T-0011: 数学・階層座標
- 種類: implement　ワーカー: echo-implementer
- **担当パス**：`crates/echo-core/src/math/`, `crates/echo-core/src/frames/`
- **仕様**：ベクトル・行列・四元数（f64/f32）、剛体変換、階層座標（親相対 f64）とカメラ相対 f32 への変換。
- **受け入れ条件**
  - [x] 1 AU 離れた位置で 1 mm の精度がカメラ相対変換後に保たれるテスト

### T-0012: 調和振動子プロセスとスケジューラ最小版
- 種類: implement　ワーカー: echo-implementer　用語ID: PH-03-016（調和振動）、PH-01-033（リウヴィルの定理）、PH-30-023（シンプレクティック積分）
- **担当パス**：`crates/echo-core/src/scheduler/`, `crates/echo-mech/src/oscillator.rs`, 各 tests
- **受け入れ条件**
  - [x] 解析解と周期・振幅が一致（10⁶ 周期でエネルギー誤差が有界）
  - [x] 相空間体積保存のテスト
  - [x] 異なる刻みの二つのプロセスがスケジューラ上で同期する

### T-0013: Planck 放射と黒体テスト
- 種類: implement　ワーカー: echo-implementer　用語ID: PH-08-059（黒体放射）、PH-06-004（熱放射）
- **担当パス**：`crates/echo-optmat/src/emission/planck.rs`, tests
- **受け入れ条件**
  - [x] 全波長積分 ×π が σT⁴ と相対誤差 1e-6 以内（T = 300, 1000, 5772 K）
  - [x] ウィーンの変位則のピーク位置
  - [x] 定数は `echo-params` から型付きで取得（反事実で h を変えると結果が変わることのテスト）

### T-0014: 検証ハーネスの骨格
- 種類: test　ワーカー: echo-verifier
- **担当パス**：`crates/echo-validate/`
- **仕様**：解析解比較（相対誤差・絶対誤差）、収束次数の推定、ゴールデン画像の比較（EXR 読込は後回し、まずは配列）、結果の JSON 出力。
- **受け入れ条件**
  - [x] T-0012 の振動子に対して収束次数 2（Störmer–Verlet）を推定できる

### T-0101〜T-0110: 現象カード起草（§1, §30, §31）
- 種類: card　ワーカー: echo-card-writer　self-merge: allowed
- **読むべき文書**：`AGENTS.md`、`templates/phenomenon_card.md`、`docs/03_physics_domains.md` §1/§30/§31、該当の `coverage/` 表
- **割り当て**（担当パスは `cards/s01/`, `cards/s30/`, `cards/s31/` の該当 ID のファイルと、coverage 表の該当行のみ）

| タスク | 範囲 |
|---|---|
| T-0101 | PH-01-001 〜 PH-01-010 |
| T-0102 | PH-01-011 〜 PH-01-020 |
| T-0103 | PH-01-021 〜 PH-01-030 |
| T-0104 | PH-01-031 〜 PH-01-040 |
| T-0105 | PH-01-041 〜 PH-01-047 |
| T-0106 | PH-30-001 〜 PH-30-010 |
| T-0107 | PH-30-011 〜 PH-30-020 |
| T-0108 | PH-30-021 〜 PH-30-030 |
| T-0109 | PH-30-031 〜 PH-30-040 |
| T-0110 | PH-31-001 〜 PH-31-018 |

- **受け入れ条件**
  - [x] 範囲内の全 ID にカード（まとめカード可）があり、テンプレートの全節が埋まっているか「要確認」と明記（リード検証：105 ID 全てカードあり。T-0107 の 10 枚に §13 欠落があり、リードが「該当なし」で補完）
  - [x] §1・§30・§31 は区分 C のため、「観測への経路」の代わりに「実現する機能とテスト」を書く
  - [x] coverage の該当行が CARD

---

## 振り返り（ウェーブ終了時にリードが記入）
- 完了 / 中断 / 差し戻し: **全 24 タスク完了**（A 2、B 6、C 6、D 10）。中断・差し戻しなし。main で `cargo xtask check`（fmt / clippy / test / 既定値ゴールデン / coverage）が全段緑。
  - T-0001・T-0002 はリード。B〜D は Haiku ワーカー 22 体（worktree・並列）。統合はすべてリードが rebase → check → fast-forward で実施。
  - 受け入れ条件からの逸脱（リード承認済み）: T-0007 の pixel を u32 に（counter 4 語を stream と共有するため）。T-0013 の積分上限を 1 m に（1 mm では 300 K の長波長裾が 5.7e-6 残る）。T-0012 のエネルギー誤差上限は Verlet の厳密離散解から (ωh)²/4 を採用。
- 学び:
  - **worktree の基点**：Agent の `isolation: worktree` は `origin/main`（未 push のため初期コミット）から作られる。初期の 16 体は各自 `git merge --ff-only main` で回避した。以降のカードには「最初に ff する」指示を入れた。origin へ push しておけば不要になる（push はユーザー判断）。
  - **共有ファイルの事前宣言が効いた**：`echo-core/src/lib.rs` のモジュール宣言、xtask のディスパッチ、`terms.rs` の include を先に置いたことで、並列 6 体の echo-core 作業で衝突ゼロ。衝突は `Cargo.lock` のみ（依存追加タスク間）で、統合スクリプトが main 側から再生成して自動解消。
  - **coverage の一括更新**：カード起草ワーカーに coverage を触らせず、統合時にカード冒頭の ID から更新する方式は衝突回避に有効。ただし本文の参照 ID を拾う誤りが 1 件（PH-01-032、即修正）。ID はカード冒頭（`## 1.` より前）からのみ取る。
  - 新しく作った `.claude/agents/` のワーカー定義はセッション開始時にしか読まれないため、今回は general-purpose（model: haiku）に定義ファイルを読ませて起動した。次セッションからは `subagent_type: echo-implementer` 等で直接起動できる。
  - 実装タスクは 2〜8 分、カード 10 枚で約 3〜4 分。カードは「要確認」（書誌・許容誤差・置き場所）が多く、承認（SPEC 化）にはリードのレビュー時間が要る。
- 次ウェーブの重点:
  1. **カードのレビューと承認（SPEC 化）**：§1・§30・§31 の 105 枚。ワーカーから上がった論点（新モジュール `numerics`/`boundary`/`contact` 等の置き場所、Langevin 熱浴の所属、検証は echo-core が関数・echo-validate がケース、という分担）をリードが ADR／docs で確定する。
  2. **P1 着手**（`docs/09_roadmap.md`）：光学ブリッジと光輸送・観測者の最小版。Planck・分光型・CIE が揃ったので、黒体光源 → 分光 → XYZ → センサーの最短経路を作る。§8・§20・§28 のカード起草を並行。
  3. 基盤の残り：Strang 分割、スケジューラの区間内時刻、`Budget` の残差閾値、frames の `Length` 型化（T-0011 は `_m` 付き f64）、`Spectrum` の値の型付け、params の `affects` 依存グラフ、GPU（WGSL）版 RNG と基準実装の一致テスト。
  4. 反事実の `range`（現在は既定値の 1/10〜10 倍の仮置き）を物理的根拠で見直す。

### coverage 集計（wave 00 終了時、`cargo xtask coverage`）

```
分野        用語数      TODO      CARD      SPEC      IMPL  VERIFIED      DEMO
s01        47         0        41         0         6         0         0
s03        59        58         0         0         1         0         0
s06        62        61         0         0         1         0         0
s08       119       118         0         0         1         0         0
s30        40         0        35         0         5         0         0
s31        18         0        18         0         0         0         0
合計       1378      1270        94         0        14         0         0
```

- IMPL（14）: PH-01-002, 006, 021, 033, 039, 040, PH-03-016, PH-06-004, PH-08-059, PH-30-014, 015, 023, 036, 037。PH-03-016・PH-06-004・PH-08-059 はカード未起草のまま実装が先行したため、次ウェーブでカードを起草する。
