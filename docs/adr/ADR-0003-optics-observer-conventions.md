# ADR-0003: 光学・観測者分野（§8・§20・§28）のカードと実装の共通規約

- 状態：承認
- 日付：2026-12-21
- 関連：T-0030、T-0111〜T-0120、ADR-0002

## 背景

wave 01 で §8（001〜060）・§20・§28 のカードを起草した。ワーカーから、反事実パラメータ ID の命名がカードごとに `optics.*`・`optmat.*`・`observer.*`・`law.*` とばらつくこと、区分（P/C）の見直し、多重散乱の最低ティア、現像段（トーンマッピング・圧縮）の既定値、量子系の用語の範囲などの論点が上がった。承認の前に共通規約を決める。

## 決定

### 1. パラメータ ID の名前空間

`params/<dir>/*.toml` のディレクトリと ID の先頭を一致させる。

| 先頭 | ディレクトリ | 内容 | 例 |
|---|---|---|---|
| `const.` | `params/core/` | 物理定数 | `const.h` |
| `law.` | `params/laws/` | 物理法則の形を変える反事実（既定値は法則どおり） | `law.rayleigh.wavelength_exponent` |
| `astro.` | `params/astro/` | 天体の量 | `astro.sun.radius` |
| `optmat.` | `params/optmat/` | 光学ブリッジのモデル選択・倍率（既定 1 ＝ 現実） | `optmat.scatter.multiple.enabled` |
| `light.` | `params/light/` | 光輸送の反事実 | `light.global_spd_filter` |
| `observer.` | `params/observer/` | カメラ・センサー・眼の反事実 | `observer.sensor.qe_scale` |
| `sim.` | `params/sim/` | 数値手法の設定（ADR-0002 §3） | `sim.light.max_depth` |
| `thermo.` | `params/thermo/` | 熱・統計物理のモデル選択・倍率（既定 1 ＝ 現実）。2026-12-21 追加（T-0127〜T-0132 の論点） | `thermo.conductivity.scale` |
| `env.` | `params/env/` | 惑星・環境の量（重力加速度は惑星の質量と半径から導く。標準重力 g_n = 9.80665 m s⁻² は単位換算用の規約値で、物理の既定値には使わない） | `env.planet.surface_gravity` |
| `mech.` | `params/mech/` | 力学（剛体・接触・摩擦・振動）の倍率（既定 1 ＝ 現実）。2026-12-22 追加（T-0133〜T-0138 の論点）。反発係数は `mech.contact.restitution.scale`、摩擦は `mech.friction.{static,kinetic}.scale` に統一する。シーンが直接与える量（質量、ばね定数など）の倍率は、登録時に本当に必要かを見直す | `mech.friction.kinetic.scale` |
| `continuum.` | `params/continuum/` | 変形・破壊・粒状体・表面（§4）の倍率（既定 1 ＝ 現実）。2026-12-22 追加（T-0139〜T-0145 の論点）。カードで `mech.fracture.*`・`mech.consolidation.*`・`mech.granular.*`・`thermo.sintering.*` と提案されたものも、登録時にここへ入れる | `continuum.fracture.toughness.scale` |
| `atmos.` | `params/atmos/` | 大気・雲・気象の過程（§9）のモデル選択・倍率（既定 1 ＝ 現実）。2026-12-22 追加（T-0152〜T-0158 の論点）。惑星の大気の**状態と組成**（地表の気圧、CO₂ 濃度、平均アルベドなど）は `env.atmos.*`・`env.planet.*` に置き、`atmos.*` は過程の強さだけに使う。カードで `env.atmos.*_scale` と提案されたものは、登録時にここへ入れる | `atmos.collection.efficiency.scale` |
| `fluid.` | `params/fluid/` | 流体力学（§5）のモデル選択・倍率（既定 1 ＝ 現実）。2026-12-23 追加（wave 08） | `fluid.viscosity.scale` |
| `time.` | `params/time/` | 過程ごとの時間の流れ（docs/04 §2） | `time.process_rate.<process>` |
| `em.` | `params/em/` | 電磁気（§7）・プラズマ（§21、`em.plasma.*`）の過程の倍率（既定 1 ＝ 現実）。2026-12-23 追加（T-0170〜T-0172 の論点）。デバイ長さ、アルヴェーン速度など、ほかの量から決まる派生量の倍率は作らない | `em.plasma.ionization.rate.scale` |
| `chem.` | `params/chem/` | 化学反応・燃焼（§11）・電気化学と電池（§24、`chem.cell.*`・`chem.kinetics.*` など）の過程の倍率（既定 1 ＝ 現実）。2026-12-23 追加（T-0172 の論点）。物質の値は `data/materials/`、セル単位の測定値（OCV の表など）は `data/chem/` に置く。電気化学の符号は §24 のカードの規約（酸化電流が正、放電の電流が正、V = OCV + η_+ − η_− − I R）を共通とする | `chem.kinetics.exchange_current.scale` |
| `hydro.` | `params/hydro/` | 海洋・水圏・雪氷（§10）の過程の倍率（既定 1 ＝ 現実）。2026-12-23 追加（T-0180〜T-0183）。海流・潮汐・水深などの派生量の倍率は作らない。海水・雪・氷・土の値は `data/materials/` | `hydro.snowmelt.degree_day.scale` |
| `acoustics.` | `params/acoustics/` | 音響（§17）の過程の倍率（既定 1 ＝ 現実）。2026-12-23 追加（T-0184〜T-0188）。固有振動数・残響時間などの派生量の倍率は作らない。クーロン力・ローレンツ力など法則の形を変えるものは `law.` に置く | `acoustics.wall.absorption.scale` |
| `geo.` | `params/geo/` | 地球・地質・地形（§13）の過程の倍率（既定 1 ＝ 現実）。2026-12-23 追加（wave 14）。派生量の倍率は作らない。物質の値は `data/materials/` | `geo.erosion.stream_power.scale` |
| `complex.` | `params/complex/` | 複雑系（§19）の過程の倍率（既定 1 ＝ 現実）。2026-12-23 追加（wave 14）。派生量の倍率は作らない。物質の値は `data/materials/` | `complex.sync.coupling.scale` |
| `solid.` | `params/solid/` | 固体物理・半導体（§22）の過程の倍率（既定 1 ＝ 現実）。2026-12-23 追加（wave 14）。派生量の倍率は作らない。物質の値は `data/materials/` | `solid.band.gap.scale` |
| `soft.` | `params/soft/` | ソフトマター（§23）の過程の倍率（既定 1 ＝ 現実）。2026-12-23 追加（wave 14）。派生量の倍率は作らない。物質の値は `data/materials/` | `soft.lc.anchoring.strong` |
| `everyday.` | `params/everyday/` | 日常・調理（§27）の過程の倍率（既定 1 ＝ 現実）。2026-12-23 追加（wave 14）。派生量の倍率は作らない。物質の値は `data/materials/` | `everyday.fading.quantum_yield.scale` |

カードに書かれた `optics.*` などの仮 ID は、パラメータを登録するタスクでこの表に従って改名する。材料ごとの物性（屈折率、散乱係数）は ADR-0002 §2 どおり `data/` の材料データであり、パラメータにしない。

### 2. 区分の見直し

次の用語は現象ではなく概念・道具なので区分を C に変える（coverage 表を更新）。

| ID | 用語 | 理由 |
|---|---|---|
| PH-08-030 | 位相 | 波の状態量。干渉・回折・薄膜の計算で使う量で、単独で観測される現象ではない |
| PH-20-006 | 情報エントロピー | 解析ユーティリティ |
| PH-20-010 | ランダウアー原理 | 解析ユーティリティ（熱力学の下限の検査） |

### 3. 最低ティアの扱い

- 多重散乱（PH-08-021）：coverage の最低ティア T1 は「多重散乱を省略してよい」という意味ではない。**カメラ出力に使う経路では多重散乱を省略しない**（docs/02 §3.3）。T1 の単散乱近似は診断・LUT 生成専用とする。
- 実装は docs/03 のティア定義に従って `Process::tiers()` を宣言する（wave 01 で調和振動子を T1 → T2 に修正した）。

### 4. 現像段（非物理段）の既定値

- トーンマッピング（PH-28-013）、圧縮（PH-28-011）、ホワイトバランスの補正（PH-28-009 の現像側）、デモザイク・偽色（PH-28-010）は **現像段** であり、物理段（センサー面の分光放射照度、RAW）とは別に出力する。
- 制作出力（分光 EXR・RAW・ACES）では現像段を **適用しない**。プレビュー出力でのみ適用し、適用した処理をメタデータに記録する。機種固有の「現像の癖」の再現は、カメラプロファイルを明示的に選んだときだけ有効にする。

### 5. 量子系の用語の範囲

- 量子光学（PH-08-004）は、カメラに効く光子統計（ショットノイズ、ポアソン過程）と自然放出・誘導放出の現象論に限る。
- 量子測定・標準量子限界・量子非破壊測定・量子ゼノン効果・量子テレポーテーション（PH-20-005, 017〜020）は、カメラに映らないため `echo-micro` の診断デモ（チャネル D）として扱う。担当 crate は echo-micro。

### 6. まとめカード

- 関連の強い用語のまとめカード（収差 6 種、偏光 3 種、分散・群速度・位相速度、散乱の分類、屈折と全反射）は承認する。実装のテストは用語ごとに分ける（coverage の IMPL 判定は用語ごと）。

### 7. 規約の固定（実装で決めたもの）

| 項目 | 規約 | 決めたタスク |
|---|---|---|
| フレネル係数の符号 | Born & Wolf §1.5（p 偏光は r_p(0) = (n₂−n₁)/(n₂+n₁)） | T-0015 |
| 薄膜の複素屈折率 | Macleod（N = n − ik、傾斜アドミタンス） | T-0017 |
| Stokes の S3 の符号 | 受光者から見て右回りを正（Goldstein） | T-0019 |
| 反射の Mueller 基底 | (p, s) 基底で p を S1 | T-0019 |
| 円盤の周縁減光（太陽 T0） | 灰色大気の Eddington 近似 I(μ)/I(1) = (2+3μ)/5 | T-0028 |

フレネル（Born & Wolf）と薄膜（Macleod）の複素屈折率の符号規約は異なる。両者を接続する BSDF（T-0025）はエネルギー量（R, T）だけを受け渡し、振幅の位相を跨いで使わない。振幅を使う偏光 BSDF の規約は ADR-0005 で一本化した。

## 検討した代替案

- 反事実パラメータ ID をカードの仮名のまま登録する：命名がばらつき、`params/` のディレクトリと対応しなくなる。却下。
- 量子系の用語を §20 のまま echo-observer に置く：カメラに映らない機能が観測者 crate に入る。却下。

## 結果

- 良い点：パラメータの登録先が ID から機械的に決まる。物理段と現像段の境界が明確になり、制作出力が物理量のまま保たれる。
- 悪い点：カードの仮 ID の改名作業が後のタスクに残る。
- 今後の制約：新しい名前空間は、この表の更新（ADR）で追加する。
