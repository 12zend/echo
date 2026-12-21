# 04. 反事実パラメータ（「もしこうだったら」）

映像制作者が「もしこの挙動がこうだったら」を試すためのパラメータ体系。**既定値は全て現実と同じ** であり、既定のまま描けば現実の再現になる。

## 1. 基本規則

1. **既定値＝現実**。全パラメータは出典付きの現実の値を既定値に持つ（物理定数は CODATA 最新版、物性値はデータベース名と版）。
2. **既定値は凍結**。`params/` の既定値はゴールデンテストで固定し、変更にはリードの承認と ADR が必要。
3. **乖離は常に記録**。既定と異なるパラメータを使ったレンダーには、全ての非既定値・伝播モード・影響範囲を再現メタデータに書き、ビューアには「反事実」バッジを出す。
4. **物理モジュールに隠れた係数を置かない**。見た目の調整がしたくなったら、それは反事実パラメータとして公開する（既定値は現実＝効果なし）。

## 2. パラメータの種類

| 種類 | 内容 | 例 |
|---|---|---|
| 定数（const） | 物理定数 | `const.G`, `const.c`, `const.h`, `const.k_B`, `const.e` |
| 法則（law） | 法則の形の差し替え。列挙型で、既定は現実の形 | `law.gravity.exponent`（既定 2）、`law.friction.model`（既定 Coulomb） |
| 現象スイッチ（phenom） | 特定の現象の有効／無効・強さ | `phenom.rayleigh_scattering.enabled`、`phenom.cavitation.enabled` |
| 物性（mat） | 物質ごとの性質 | `mat.water.surface_tension`、`mat.water.ior` |
| 環境（env） | 恒星・惑星・大気の設定 | `env.star.effective_temperature`、`env.planet.surface_gravity`、`env.atmos.composition` |
| 光（light） | 全体的な光の性質 | `light.global_spd_filter`、`light.speed_override` |
| 時間（time） | 物理の時間の流れ | `time.process_rate.<process>`、`time.global_rate` |
| 観測者（observer） | カメラ・眼 | `observer.eye.cone_peaks`、`observer.sensor.qe_curve` |

## 3. 伝播モード

パラメータを変えたとき、その影響をどこまで波及させるかを選べる。これが「現実的にあり得ない挙動でも、筋の通った世界」を作る鍵である。

| モード | 意味 | 用途 |
|---|---|---|
| `consistent`（一貫） | 依存グラフに沿って全ての派生量を再計算する | 「もし重力が火星並みだったら、世界全体はどうなるか」 |
| `local`（局所） | 指定した領域・物体・プロセスだけに適用する | 「このコップの水だけ表面張力が 1/10」 |
| `direct`（直接） | 派生量を再計算せず、その値を使う箇所だけ差し替える | 演出的な単発の変更 |

### 依存グラフ

- パラメータ間の依存（例：`const.G` → 惑星の表面重力 → 大気のスケールハイト → 空の色の高さ分布、海の波の分散関係 ω² = gk、炎の浮力、液滴の形、歩行の力学）を `params/` の定義に宣言する。
- `consistent` モードで再計算できない派生量（例：測定データから作った物性テーブル）がある場合、ツールはそれを **警告として列挙** し、そのデータは既定のまま使われることを明示する。
- 事前計算（LUT、BSDF テーブル、サロゲートモデル）のキャッシュキーにはパラメータのハッシュを含め、変更時に自動で再生成する。

## 4. 定義形式（TOML）

各モジュールが自分のディレクトリにパラメータを定義する（並列開発での衝突を避けるため 1 ファイル 1 パラメータ群）。

```toml
# params/core/constants.toml
[const.G]
label       = "万有引力定数"
unit        = "m^3 kg^-1 s^-2"
default     = 6.67430e-11
source      = "CODATA 2018 recommended values (update to latest edition in T-0004)"
range       = [0.0, 1.0e-8]
propagation = ["consistent", "local", "direct"]
affects     = ["cosmos.*", "env.planet.surface_gravity", "fluid.buoyancy", "mech.weight"]
keyframable = true
terms       = ["PH-02-001", "PH-18-001"]

# params/optics/scattering.toml
[law.rayleigh.wavelength_exponent]
label       = "レイリー散乱の波長依存指数"
unit        = "1"
default     = 4.0
source      = "Rayleigh scattering theory (cross-section ∝ λ^-4)"
range       = [0.0, 8.0]
propagation = ["consistent", "direct"]
affects     = ["atmos.sky_lut", "optmat.molecular_scattering"]
keyframable = true
terms       = ["PH-08-013", "PH-08-024"]
```

コードからは型付きで読む：

```rust
let g = ctx.params().get::<GravitationalConstant>(ids::CONST_G); // 単位付き
```

## 5. 例：「光の色が全体的にこうだったら」

同じ「光が全体的に青っぽい世界」でも、物理的に異なる三つの解釈があり、それぞれ違う挙動を生む。echo はこれらを区別して提供する。

| 解釈 | パラメータ | 何が起こるか |
|---|---|---|
| 光源が違う | `env.star.effective_temperature = 9000 K`（または `light.global_spd_filter` を全放射源に適用） | 恒星が高温 → 青白い日光、空も夕焼けも変わる、植物の光合成量・地表の温度も（consistent なら）変わる。影の中と日向の色の関係は現実と同じ物理 |
| 媒質が違う | `env.atmos.composition` やエアロゾルの吸収スペクトルを変更 | 遠くほど色が付く、太陽の高さで色が変わる、近くの物体の色はあまり変わらない |
| 見る側が違う | `observer.eye.cone_peaks` や `observer.sensor.qe_curve` を変更 | 世界の物理は同じ。メタメリズムの破綻（同じに見えていた二色が違って見える）が起こる |

単純な画面全体の色補正（ポストのカラーグレーディング）とは異なり、どの解釈を選んだかで画像の中の **関係** が変わる。これが「レンダラーで世界を変える」ことの意味である。

## 6. 例：「もし重力がこうだったら」

| 設定 | 結果 |
|---|---|
| `env.planet.surface_gravity = 3.7 m/s²`、consistent | 物の落下が遅い、波長の長い波がゆっくり、炎が背高く揺らぎが遅い、液滴が大きく育ってから落ちる、大気が厚く（スケールハイトが伸び）空の色の高度分布が変わる、人の歩き方（姿勢制御）が変わる |
| 同じ値、local（シーン内の一つの部屋） | その部屋の中の物体・流体だけに適用。大気や空は現実のまま |
| `law.gravity.exponent = 2.1`、consistent | 惑星軌道が閉じなくなり歳差する。季節・潮汐・日食の周期がずれる |

## 7. 名前空間ごとの代表的なパラメータ（初期セット）

| パラメータ | 既定 | 備考 |
|---|---|---|
| `const.c` | 299 792 458 m/s | 変更すると相対論効果が日常速度で現れる（consistent）。光輸送は伝播時間を有効化 |
| `const.h`, `const.k_B` | CODATA | 黒体放射の色温度関係が変わる |
| `const.e`, `const.epsilon_0` | CODATA | 化学結合の変更は consistent では未対応（測定データ依存のため警告） |
| `law.gravity.exponent` | 2 | |
| `law.friction.model` | `coulomb` | `none`, `viscous`, `stribeck` |
| `law.rayleigh.wavelength_exponent` | 4 | |
| `law.blackbody.model` | `planck` | `rayleigh_jeans`（紫外破綻の世界）など教育的な選択肢 |
| `phenom.<id>.enabled` | true | 全現象に自動生成。「この現象がなかったら」 |
| `phenom.<id>.strength` | 1.0 | 対応可能な現象のみ |
| `mat.water.surface_tension` | 0.0728 N/m（20 ℃） | 温度依存の式の係数として持つ |
| `mat.water.density_anomaly.enabled` | true | false にすると氷が沈む世界 |
| `env.star.effective_temperature` | 5772 K | |
| `env.planet.axial_tilt` | 23.44° | 季節 |
| `env.planet.rotation_period` | 86 164 s | コリオリ力、昼夜 |
| `env.moon.mass` | 7.342×10²² kg | 潮汐、月食 |
| `light.global_spd_filter` | 恒等（1.0） | 全放射源のスペクトルに掛ける |
| `time.global_rate` | 1.0 | 物理の時間だけを速める・遅める（カメラの露光とは独立） |
| `observer.eye.cone_peaks` | L 560, M 530, S 420 nm 付近 | 色覚の反事実（4 色型など） |

（数値の正式な既定値と出典は T-0004 以降のタスクで `params/` に確定させる。本表は設計上の目安。）

## 8. 制作のための機能

- **キーフレーム**：`keyframable = true` のパラメータは時間変化させられる（重力が徐々に弱まる、光速が下がる）。急変は物理的な過渡応答を生む。
- **プリセット**：`presets/*.toml` に名前付きの組み合わせを置く（例：`mars_like_gravity`, `no_rayleigh_sky`, `red_dwarf_sun`, `slow_light`, `frictionless`, `tetrachromat_eye`）。
- **乖離スコア**：既定値からの差を影響の大きさで重み付けした指標を表示する。
- **比較レンダー**：同じシーンを既定と反事実で並べて描き、差分マップを出す。
- **ロック**：プロジェクト単位で「既定値のみ（現実モード）」にロックできる。

## 9. 時間反転などの特殊ケース

時間反転対称性のように、物理として一般には実行できない変更（不可逆過程があるため）は、パラメータではなく **再生機能**（キャッシュしたシミュレーションの逆再生）として提供し、物理ではないことを明示する。
