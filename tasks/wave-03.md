# Wave 03 — 最初の画像（P1：光源 → 光輸送 → レンズ → センサー → RAW）

- 目標：
  1. BSDF をパストレーサにつなぎ、分光（ヒーロー波長、分散で単波長に縮退）で正しく動くことを白色炉・ガラス球で確かめる。
  2. 太陽（T0）を光源として次事象推定（NEE）で扱う。
  3. 逐次面レンズを通してカメラ光線を作る。
  4. **最初の画像**：太陽・地面・ガラス球のシーンを、光輸送 → 薄レンズ → センサー → RAW → sRGB プレビューまで通す（`echo-cli` のデモ）。
  5. 空気の屈折率（Ciddor 1996）、`ThinFilmCoated`、§6 のカード起草、§8 061〜119 の承認。
- 起動順：B 列・D 列（カード）を同時に起動 → T-0034 統合後に C 列（T-0038）→ T-0038 と T-0035 の統合後に E 列（T-0037）。F 列（リード）は並行。

| 列 | タスク | 依存 |
|---|---|---|
| B | T-0033 `ThinFilmCoated` BSDF | — |
| B | T-0034 パストレーサへの BSDF 接続（分光） | — |
| B | T-0035 レンズを通したカメラ光線 | — |
| B | T-0036 空気の屈折率（Ciddor 1996） | — |
| D | T-0127〜T-0132 カード起草 §6 | — |
| C | T-0038 太陽の次事象推定 | T-0034 |
| E | T-0037 最初の画像（`echo-cli` デモ） | T-0038, T-0035 |
| F | T-0039 §8 061〜119 のカード承認（リード） | — |

### リード注記（2026-12-21）

- **共有ファイルは用意済み**：echo-light が echo-optmat に依存。`echo-optmat::air`、`echo-observer::lens_camera` を宣言済み（プレースホルダ）。`lib.rs`・`Cargo.toml` は変更しない（T-0037 は `crates/echo-cli/` 全体を担当し、その `Cargo.toml` は変更してよい）。
- **worktree**：作業開始時に必ず `git merge --ff-only main`。coverage は変更しない。
- **テストの比較対象は実装と独立な値**。表値が入手できなければ中断して報告。
- **並行タスク間の API**：T-0033 は `Bsdf` に variant を追加する。T-0034 は `Bsdf` を `match` で網羅せず、`eval`/`sample`/`pdf` だけを使う。T-0033 は既存 variant と `eval`/`sample`/`pdf` のシグネチャを変えない。
- 確認コマンド：`cargo xtask check`。

---

### T-0033: `ThinFilmCoated` BSDF
- 用語ID: PH-08-052（薄膜干渉）
- 担当パス: `crates/echo-optmat/src/bsdf/`、`crates/echo-optmat/tests/bsdf_thinfilm.rs`
- 仕様（リード定義）：薄膜で被覆した **滑らかな** 界面。`ThinFilmCoated { ambient: f64, layers: Vec<Layer>, substrate: Complex64 }`。反射率・透過率をフレネル式の代わりに多層膜（`thinfilm`）の s・p 平均で与える。基板が導体（k > 0）なら透過なし。デルタ分布（`is_delta = true`）。偏光は平均（非偏光入射の近似）と doc に明記。
- 受け入れ条件:
  - [ ] 層が空のとき `SmoothDielectric`／`SmoothConductor` と同じ R・T（1e-12）
  - [ ] 四分の一波長 MgF₂ 膜で、反射の選択確率が多層膜の R と 5σ 以内（10⁵ サンプル）
  - [ ] 損失なしで反射＋透過の確率の和が 1（1e-12）
  - [ ] `cargo xtask check`

### T-0034: パストレーサへの BSDF 接続（分光）
- 用語ID: PH-08-085（相互反射）、PH-08-038（分散）、PH-08-086（カラーブリーディング）
- 担当パス: `crates/echo-light/src/integrator/`、`crates/echo-light/tests/spectral_furnace.rs`
- 読むべき文書: `docs/02_light_transport_and_observer.md` §2.2・§3.1・§3.8、`crates/echo-optmat/src/bsdf/mod.rs` の公開 API、`crates/echo-light/src/integrator/` の既存実装
- 仕様：材料を「波長 → `Bsdf`」の関数（`Fn(Length) -> Bsdf` 相当の構造体：分光アルベド、分光複素屈折率、粗さ）にする。ヒーロー波長の 4 波長それぞれで BSDF を評価する。**屈折率が波長に依存する屈折（分散）が起きた経路では、ヒーロー波長以外の 3 波長を打ち切り、ヒーロー波長の寄与を 4 倍（pdf を 1/4）にする**（Wilkie et al. 2014 §4）。サンプリングはヒーロー波長で行い、他の波長は同じ方向で評価して重み付け（スペクトル MIS は後続）。既存の白色炉テストはそのまま通ること。
- 受け入れ条件:
  - [ ] 分光の白色炉：アルベド ρ(λ)（区分線形で波長依存）の凸球で、各波長の値が ρ(λ)·L（XYZ に積分して 1e-3）
  - [ ] 分光の積分球：L(λ) = Lₑ(λ)/(1 − ρ(λ))（XYZ で 1e-3）。カラーブリーディング（色の付いた壁の多重反射で色が濃くなる）の閉形式
  - [ ] 滑らかな誘電体の球（分散あり、N-BK7）を一様環境に置いた白色炉：どの画素も L（エネルギー保存。1e-3）
  - [ ] 既存の `furnace.rs` が変更なしで通る
  - [ ] `cargo xtask check`

### T-0035: レンズを通したカメラ光線
- 用語ID: PH-08-047（焦点形成）、PH-08-049（ボケ）、PH-28-007（周辺減光）
- 担当パス: `crates/echo-observer/src/lens_camera/`、`crates/echo-observer/tests/lens_camera.rs`
- 読むべき文書: `crates/echo-observer/src/lens/`、`crates/echo-observer/src/camera/` の公開 API
- 仕様：センサー上の点と波長から、射出瞳（または最後の面）をサンプリングして逐次面レンズを **像側から物体側へ** 追跡し、物体空間の光線と重み（センサー面での cosθ と立体角の変換を含む、放射輝度 → 照度の重み）を返す。ケラレで失敗したら重み 0。フォーカスはレンズ全体の繰り出し量で調整し、物体距離から近軸で計算する関数を用意。
- 受け入れ条件:
  - [ ] 一様な放射輝度 L の物体空間で、軸上画素の照度が近軸 F 値によるカメラ方程式の厳密形（T-0026）と 2% 以内（単レンズの球面収差による射出瞳のずれを許容する理由をコメントに）
  - [ ] 軸外で照度が単調に減少（口径食＋cos⁴）
  - [ ] 焦点を合わせた点光源のスポットの RMS 半径が、焦点を外したときより小さく、近軸像点の近くにある
  - [ ] `cargo xtask check`

### T-0036: 空気の屈折率（Ciddor 1996）
- 用語ID: PH-08-119（屈折率の温度依存）、PH-08-008（屈折）
- 担当パス: `crates/echo-optmat/src/air/`、`crates/echo-optmat/tests/air.rs`、`data/optics/air/README.md`
- 仕様：Ciddor, "Refractive index of air: new equations for the visible and near infrared", Appl. Opt. 35, 1566–1573 (1996) の式（温度・圧力・湿度・CO₂ 濃度）。係数は論文または NIST の "Engineering Metrology Toolbox"（Refractive Index of Air Calculator、Ciddor 式の解説ページ）で確認し、URL を書く。確認できなければ中断して報告。
- 受け入れ条件:
  - [ ] 論文または NIST ページに載っている検算値（条件と n の組）と、掲載桁数で一致 — **未達**：NIST ページに検算表がなく、原典は有料で未入手。係数は NIST の式（A16〜A41）で確認済み。湿潤空気の A29 の記号は判読が暫定
  - [x] 15 °C、101 325 Pa、乾燥、589 nm で n ≈ 1.000277（ADR-0003 のカード修正値）と掲載桁で整合（実装値 1.000277152）
  - [ ] `cargo xtask check`

### T-0038: 太陽の次事象推定
- 依存: T-0034
- 用語ID: PH-08-087（影）、PH-08-059
- 担当パス: `crates/echo-light/src/integrator/`、`crates/echo-light/tests/sun_nee.rs`
- 仕様：環境に「方向光源の円盤」（太陽：方向、視半径、円盤の分光放射輝度 = `echo_optmat::emission::sun`）を追加し、円盤上の一様サンプリングで NEE。BSDF のサンプリングと MIS（パワーヒューリスティック、Veach 1997）で組み合わせる。影の光線で遮蔽を判定。
- 受け入れ条件:
  - [ ] 太陽に正対するランバート面（アルベド ρ）の放射輝度が ρ·E_sun/π（E_sun は円盤の積分照度、1e-3）
  - [ ] 遮蔽物の影の中で太陽の直接光が 0、半影の幅が視半径から幾何学的に決まる値と一致
  - [ ] NEE のみ・BSDF サンプリングのみ・MIS の三方式が統計的に一致（5σ）
  - [ ] `cargo xtask check`

### T-0037: 最初の画像（`echo-cli` デモ）
- 依存: T-0038、T-0035
- 担当パス: `crates/echo-cli/`（`Cargo.toml` を含む）、`scenes/first_light.echo.toml`
- 仕様：`echo-cli render <scene.toml> --out <dir>`。シーン：太陽（天頂角 40°、T0）、灰色のランバート地面（分光アルベド一定 0.18、「テスト用」と明記）、N-BK7 の滑らかなガラス球（半径 5 cm）と銅の粗い球（銅の n,k は出典付きで確認できなければ導体は省略）。カメラは薄レンズ（50 mm、F/8）と T-0035 のレンズのどちらかを選べる。センサーは T-0022（テスト用パラメータ）。出力：RAW（`u16` の PGM）、分光から XYZ を経た sRGB プレビュー（PPM）、再現メタデータ（JSON：シード、spp、パラメータの非既定値、モデルとティア、非物理入力の有無）。露出は「サニー16 則」（F/16 で 1/ISO 秒）を物理単位に直したものを既定とし、根拠をコメントに。
- 受け入れ条件:
  - [ ] 128×128・64 spp が 1 分以内に完了し、3 つの出力が書かれる
  - [ ] 同じシードで RAW がビット一致
  - [ ] 地面の平均画素値（RAW の DN）が、太陽照度・アルベド・カメラ方程式・センサーの変換利得から解析的に予測した値と 5% 以内（予測の計算をテストに書く）
  - [ ] ガラス球の下にコースティクス（地面の平均より明るい領域）が現れる（自動判定） — **未達（推定器の限界）**：64 spp では出ない。8192 spp でホタル主体の信号はあるが収束しない。単方向パストレーサでは鏡面を挟む太陽への経路を NEE でつなげないため。違和感レポート `reports/uncanny/UR-0001.md`。wave 04 で双方向／MNEE
  - [ ] `cargo xtask check`

### T-0127〜T-0132: 現象カード起草（§6 熱・統計物理・相転移）
- 読むべき文書: `AGENTS.md`、`templates/phenomenon_card.md`、`docs/adr/ADR-0002-foundation-placement.md` §2・§6、`docs/adr/ADR-0003-optics-observer-conventions.md` §1、`docs/03_physics_domains.md` §6、`coverage/s06.md` の該当行
- 担当パス: `cards/s06/` の該当 ID のファイルのみ（PH-06-004 は承認済みのため変更しない）

| タスク | 範囲 |
|---|---|
| T-0127 | PH-06-001 〜 PH-06-010（004 を除く） |
| T-0128 | PH-06-011 〜 PH-06-020 |
| T-0129 | PH-06-021 〜 PH-06-030 |
| T-0130 | PH-06-031 〜 PH-06-041 |
| T-0131 | PH-06-042 〜 PH-06-051 |
| T-0132 | PH-06-052 〜 PH-06-062 |

- 受け入れ条件: 全 ID にカード、13 節、定数は `params/` の ID で参照、材料値は出典付きか「要確認」。

### T-0039: §8 061〜119 のカード承認（リード）
- 受け入れ条件: 数値行の照合と修正、SPEC 化、coverage 更新。
  - [x] 完了（数値行を全件抽出し照合、誤りなし。抜き取りで PH-08-106 の内容を確認。カード 58 枚を SPEC（coverage 55 行。他の 4 用語は IMPL のまま）、coverage 更新）

---

## 振り返り（ウェーブ終了時にリードが記入）
- 完了 / 中断 / 差し戻し:
- 学び:
- 次ウェーブの重点:
