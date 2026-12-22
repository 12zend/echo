# Wave 04 — コースティクス、現像段、導体、体積、GPU の第一歩（P1）

- 目標：
  1. UR-0001 の解消：光トレーシングによる経路空間の分割でコースティクスを出す（ADR-0004）。
  2. 現像段のホワイトバランス、導体（銅・金・銀）の光学定数データ、レンズカメラと導体の CLI 接続。
  3. 均質な参加媒質（吸収・散乱）の基準実装。
  4. GPU（wgpu/WGSL）の第一版：Philox 乱数の移植と CPU とのビット一致（conformance）。
  5. §6 カードの承認、§3（古典力学）のカード起草。
- 起動順：B 列・D 列を同時に → T-0040 と T-0042 の統合後に C 列（T-0043）。E 列（リード）は並行。

| 列 | タスク | 依存 |
|---|---|---|
| B | T-0040 光トレーサ（コースティクス、経路空間の分割） | — |
| B | T-0041 現像段のホワイトバランス（色順応） | — |
| B | T-0042 導体の光学定数データ（Cu, Au, Ag） | — |
| B | T-0044 均質な参加媒質 | — |
| B | T-0045 GPU：Philox の WGSL 移植と conformance | — |
| C | T-0043 CLI：光トレーサ・レンズカメラ・導体球の接続 | T-0040, T-0042 |
| D | T-0133〜T-0138 カード起草 §3 | — |
| E | T-0046 §6 カードの承認（リード） | — |

- リード：Claude Opus 5.6（2026-12-22 に Opus 5.5 から変更。以前のカード・報告にある「Opus 5.5」は当時の記録なので書き換えない）　ワーカー：Claude Haiku 5.5

### リード注記（2026-12-21）

- 共有ファイルは用意済み：`echo-light::volume`、`echo-light::gpu`（`gpu` feature、wgpu・pollster・bytemuck は optional 依存として追加済み）、`echo-optmat::metal`。`lib.rs`・`Cargo.toml` は変更しない（T-0043 は `crates/echo-cli/` を担当し、その `Cargo.toml` は変更してよい）。
- `cargo xtask check` は clippy と test を `--all-features` で実行する（GPU のテストは、アダプタが無い環境ではスキップして成功させること）。
- worktree：作業開始時に必ず `git merge --ff-only main`。coverage は変更しない。
- テストの比較対象は実装と独立な値。表値・データの出典が確認できなければ中断。物理定数・太陽の値は `params/` から読む（テストでも直書きしない。`OnceLock` でキャッシュする）。
- 並行タスク間：T-0040 と T-0044 はどちらも `echo-light` を触る。T-0040 は `integrator/`、T-0044 は `volume/` だけを変更し、互いの公開 API を前提にしない。

---

### T-0040: 光トレーサ（コースティクス、経路空間の分割）
- 用語ID: PH-08-051（コースティクス）、PH-08-085
- 担当パス: `crates/echo-light/src/integrator/`、`crates/echo-light/tests/caustics.rs`
- 読むべき文書: `docs/adr/ADR-0004-caustics-estimator.md`（必読、決定 1 の規則どおりに実装）、`reports/uncanny/UR-0001.md`、`crates/echo-light/src/integrator/` の既存実装（`sun.rs`, `path.rs`）、`crates/echo-observer/src/camera/` の薄レンズ（API を読むだけ。echo-light から echo-observer には依存できないので、光トレーサは「カメラへの接続」をトレイト `CameraConnector`（点 → センサー座標・重み）として定義し、テストでは同等の薄レンズ／ピンホールを自前で実装する）
- 仕様：ADR-0004 決定 1。太陽円盤から光線を出す（太陽方向の視半径内の方向を円盤上で一様サンプリング、出射位置はシーンの境界球を覆う円盤上で一様）。鏡面頂点（`is_delta`）を 1 回以上通った後の最初の拡散頂点でカメラに接続して画像に足し込む。パストレーサ側には「経路がちょうど E D S⁺ L（最初の頂点だけが非鏡面、その後は鏡面だけ）で太陽に当たった寄与を捨てる」規則を設定 1 つで入れる（ADR-0004 の 2026-12-22 改訂）（光トレーサ無効時は規則も無効）。
- 受け入れ条件:
  - [ ] 分割の不偏性：太陽の視半径を大きくした条件（例 α = 0.2 rad、単方向でも収束する）でガラス球と地面のシーンを描き、「単方向のみ」と「分割（パス＋光）」の画像の平均（領域ごと）が 5σ 以内で一致
  - [ ] 絶対値の独立な検査：平行光に近い太陽（小さい α）と、屈折率を空気と同じにした（曲げない）誘電体板ごしの拡散地面で、光トレーサ単独の結果が解析値 E·ρ/π と 5σ で一致
  - [ ] 実際の視半径（params から）で、ガラス球の影の中に地面の平均より明るい集光領域が 64 spp 相当の計算量で安定して現れる（複数シードで一致）
  - [ ] 光トレーサを無効にすると既存のテスト（furnace, spectral_furnace, sun_nee）が変更なしで通る
  - [ ] `cargo xtask check`

### T-0041: 現像段のホワイトバランス（色順応）
- 用語ID: PH-28-009（ホワイトバランス）
- 担当パス: `crates/echo-observer/src/output/`、`crates/echo-observer/tests/white_balance.rs`
- 仕様：XYZ 上の色順応変換（線形化 Bradford。行列は ICC.1:2022 附属書 E.3 式 (E.1)、p.99 をリードが紙面で確認済み：[[0.8951, 0.2664, −0.1614], [−0.7502, 1.7135, 0.0367], [0.0389, −0.0685, 1.0296]]。順応行列は式 (E.2)）。CAT16 は論文本文を確認できないため、この wave では実装しない（2026-12-22 リード判断、持ち越し）。順応元の白は (a) 指定した光源スペクトル（例：太陽 T0）の XYZ、(b) 画像の灰色仮定、のどちらか。順応先は D65。行列の値は出典の論文・規格で確認し、確認できなければ中断。ADR-0003 §4 に従い現像段としてプレビューにだけ適用し、メタデータに記録する。
- 受け入れ条件:
  - [ ] 順応元の白が順応先の白にちょうど写る（1e-10）
  - [ ] Bradford 行列が出典の値と掲載桁で一致し、逆行列との積が単位行列（1e-12）
  - [ ] 太陽（T0）の分光から計算した白で順応すると、灰色のランバート面のプレビューが無彩色（sRGB の 3 成分の差が 1/255 以内）
  - [ ] `cargo xtask check`

### T-0042: 導体の光学定数データ（Cu, Au, Ag）
- 用語ID: PH-08-078（フレネル反射）、PH-08-010（吸収）
- 担当パス: `crates/echo-optmat/src/metal/`、`crates/echo-optmat/tests/metal.rs`、`data/optics/metal/`
- 仕様：Johnson & Christy, Phys. Rev. B 6, 4370 (1972) の n, k（Cu, Au, Ag）。refractiveindex.info のデータページ（出典とライセンス表記を確認。CC0 など再配布可能であることを README に記録）から取得する `fetch.sh` と、取得したデータ（小さい CSV）。ライセンスが確認できなければ取り込まず中断。波長で線形補間する `MetalIor::load(name)`、`ior_at(λ: Length) -> ComplexIor`。
- 受け入れ条件:
  - [ ] データ点そのもの（表の 1 点）で補間値が一致（1e-12）
  - [ ] 垂直入射の反射率が、金で 450 nm 付近が 650 nm 付近より低い（金色の起源）こと、銀が可視全域で 0.9 以上であることを確認（データからの帰結のテスト）
  - [ ] `cargo xtask check`

### T-0044: 均質な参加媒質
- 用語ID: PH-08-093（ランベルト・ベールの法則）、PH-08-022（体積散乱）、PH-08-029（光学的厚さ）
- 担当パス: `crates/echo-light/src/volume/`、`crates/echo-light/tests/volume.rs`
- 仕様：均質媒質（分光の吸収係数 σ_a(λ)・散乱係数 σ_s(λ)、Henyey–Greenstein 位相関数（g））。透過率、自由行程のサンプリング（分光：ヒーロー波長でサンプリングし他の波長は比で重み付け、または分光マジョラントのデルタ追跡）、位相関数のサンプリング。この wave ではパストレーサに組み込まず、媒質単体の関数とテスト（組み込みは後続）。
- 受け入れ条件:
  - [ ] 透過率が exp(−σ_t d) と 1e-12
  - [ ] 自由行程サンプリングの平均が 1/σ_t（5σ）、分光の重み付けが不偏（各波長の透過率の MC 推定が解析値と 5σ）
  - [ ] HG 位相関数の正規化（数値積分 1e-6）、サンプリングの平均余弦が g（5σ）
  - [ ] 無限媒質・アルベド 1 で、ランダムウォークの粒子数が保存（吸収ゼロ）。アルベド ω の平均散乱回数が ω/(1−ω)（5σ）
  - [ ] `cargo xtask check`

### T-0045: GPU：Philox の WGSL 移植と conformance
- 用語ID: PH-30-037（決定論的再現性）
- 担当パス: `crates/echo-light/src/gpu/`、`crates/echo-light/tests/gpu_philox.rs`
- 読むべき文書: `docs/adr/ADR-0001-tech-stack.md`（実機確認の節：wgpu 31 のヘッドレス初期化の書き方）、`docs/05_performance.md`、`crates/echo-core/src/rng/`
- 仕様：Philox4x32-10 を WGSL のコンピュートシェーダで実装（u32 の 32×32→64 ビット乗算は WGSL に無いので、16 ビットに分けて上位・下位を計算）。`GpuContext::new() -> Option<Self>`（アダプタが無ければ None）、`philox_batch(counters, key) -> Vec<[u32;4]>`。
- 受け入れ条件:
  - [ ] GPU の出力が CPU（`echo_core::rng::philox4x32_10`）と 10⁶ カウンタでビット一致
  - [ ] Random123 の既知解 3 本が GPU でも一致
  - [ ] アダプタが無い環境ではテストがスキップして成功（`eprintln!` で理由を出す）
  - [ ] `cargo xtask check`（`--all-features` で clippy・test）

### T-0043: CLI：光トレーサ・レンズカメラ・導体球の接続
- 依存: T-0040, T-0042
- 担当パス: `crates/echo-cli/`、`scenes/first_light.echo.toml`
- 仕様：シーンに光トレーサの有効化、レンズカメラ（`echo_observer::lens_camera`、レンズ処方のパス）、銅の粗い球（T-0042）を追加。T-0040 の `CameraConnector` を echo-observer の薄レンズで実装。T-0041 のホワイトバランスは、統合済みなら太陽の白で適用し、未統合なら現状のまま。
- 受け入れ条件:
  - [ ] 既存の first_light テスト（DN の解析予測、ビット一致）が通る
  - [ ] 光トレーサ有効時に、ガラス球の影の中の集光領域の平均が地面の平均の 2 倍以上（64 spp）
  - [ ] `cargo xtask check`

### T-0133〜T-0138: 現象カード起草（§3 古典力学・運動・剛体）
- 読むべき文書: `AGENTS.md`、`templates/phenomenon_card.md`、`docs/adr/ADR-0002-foundation-placement.md` §1・§2・§6、`docs/adr/ADR-0003-optics-observer-conventions.md` §1、`docs/03_physics_domains.md` §3、`coverage/s03.md` の該当行
- 担当パス: `cards/s03/` の該当 ID のファイルのみ（PH-03-016 は承認済みのため変更しない）

| タスク | 範囲 |
|---|---|
| T-0133 | PH-03-001 〜 PH-03-010 |
| T-0134 | PH-03-011 〜 PH-03-020（016 を除く） |
| T-0135 | PH-03-021 〜 PH-03-030 |
| T-0136 | PH-03-031 〜 PH-03-040 |
| T-0137 | PH-03-041 〜 PH-03-050 |
| T-0138 | PH-03-051 〜 PH-03-059 |

- 受け入れ条件：全 ID にカード、13 節、定数は `params/` の ID、材料値は出典付きか「要確認」。

### T-0046: §6 カードの承認（リード）
- 受け入れ条件：数値行を「要確認」の有無に関わらず全件照合（wave 03 の学び）、SPEC 化、coverage 更新。
  - [x] 完了（数値行約 80 行を全件照合。誤り 3 件を修正：PH-06-024 の沸点 373.15 K「定義値」→ 373.12 K、PH-06-023 の凝固点の「定義値」表記、PH-06-003 の標準重力の既定値使用 → `env.planet.surface_gravity`。§6 の 61 用語を SPEC）

---

## 振り返り（ウェーブ終了時にリードが記入）
- 完了 / 中断 / 差し戻し:
- 学び:
- 次ウェーブの重点:
