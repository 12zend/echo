# 液体・氷の光学定数（水、氷）— 出典とライセンス

実装: `crates/echo-optmat/src/transparent/`（`mod.rs`: `WaterOptics`, `IceOptics`, `OpticalConstants`、`table.rs`: `SpectralTable`、`WaterIor`）。テスト: `crates/echo-optmat/tests/transparent.rs`, `transparent_absorption.rs`, `transparent_comparison.rs`。
用語 ID: PH-08-038（分散）、PH-08-010（吸収）。

## ファイル

| ファイル | 内容 | 取得 |
|---|---|---|
| `water_r97.toml` | 液体水の屈折率 IAPWS R9-97（係数、範囲、出典） | 手入力（PDF 本文から） |
| `water_segelstein.csv` | 液体水の n, k（Segelstein 1981、298 K）。使うのは k だけ（380〜720 nm の外） | `fetch.sh` |
| `ice_warren2008.csv` | 氷 Ih の n, k（Warren & Brandt 2008、266.15 K） | `fetch.sh` |
| `fetch.sh` | 上の CSV を refractiveindex.info から取得し、sha256 を検証して変換 | — |

## 液体水の屈折率 IAPWS R9-97（`water_r97.toml`）

- 原典: IAPWS, "Release on the Refractive Index of Ordinary Water Substance as a Function of Wavelength, Temperature and Pressure", R9-97（1997 年 9 月、Erlangen）。
- 取得元: `https://iapws.org/technical-guidance/release/Rindex.download`（PDF 7 頁、SHA-256 `ef7c8107d200f250b6db1802b3b5ea994526e5b875ac5cb2c72ec78bc9a06ba3`）。ページ `https://iapws.org/relguide/Rindex.html` の掲載日は 2018-06-07。取得日 2026-12-22。
- 開発文献: P. Schiebener, J. Straub, J. M. H. Levelt Sengers, J. S. Gallagher, J. Phys. Chem. Ref. Data 19, 677 (1990)。
- ライセンス（PDF 1 頁）: "Publication in whole or in part is allowed in all countries provided that attribution is given to the International Association for the Properties of Water and Steam"。帰属表示を条件に公表が許可されている。取り込み可。
- 式: 無次元変数 T = T/273.15 K、ρ = ρ/1000 kg m⁻³、λ = λ/0.589 µm。`(n²−1)/(n²+2)·(1/ρ) = a0 + a1ρ + a2T + a3λ²T + a4/λ² + a5/(λ²−λUV²) + a6/(λ²−λIR²) + a7ρ²`。λUV = 0.229202、λIR = 5.432937 は無次元（λ* で割った値）。
- 有効範囲（規約 4 節）: −12〜500 °C、0〜1060 kg m⁻³、0.2〜1.1 µm。範囲外はエラー。

### 検算（規約の Table 3）

- Table 3 は密度を示さない（規約は IAPWS-95 の密度を前提とする）。そこで、各状態の密度を 0.589 µm の値から解き、他の 2 波長の値が掲載桁（最大 1e-6）で一致するかを確かめた。16 状態（0〜500 °C × 0.1, 1, 10, 100 MPa）× 2 波長、計 32 点の最大差は 9.2e-7。
- 解いた密度（kg m⁻³、参考）: 0 °C で 999.84（0.1 MPa）、1000.30（1 MPa）、1004.82（10 MPa）、100 °C で 0.59（0.1 MPa、蒸気）、958.8（1 MPa）。
- IAPWS-95 の密度の絶対値との照合は未実施（IAPWS-95 の表を取得できなかった）。

## 液体水の吸収 Segelstein (1981)（`water_segelstein.csv`）

- 文献: D. J. Segelstein, "The complex refractive index of water", Master thesis (1981), `http://hdl.handle.net/10355/11599`（YAML の REFERENCES より）。Hale & Querry (1973) の続きで、拡張した範囲のデータ（YAML の NOTE より）。
- 取得元: refractiveindex.info, `database/data/main/H2O/nk/Segelstein.yml`、commit `e6d15e364f70de1cad8a96a20f75689f2fba8b21`（金属と同じ版）。sha256 `27005e9b485366a02dde84e467a972595e0a4a98db36951ddcfeaf38dd9011b2`。
- 状態の確認（YAML の COMMENTS と CONDITIONS）: "Liquid water (H2O) at 25 °C (from Hale and Querry 1973)"、`temperature: 298`。**液体の水であることを確認済み**。
- ライセンス（YAML 先頭）: "this file is part of refractiveindex.info database" / "refractiveindex.info database is in the public domain" / "copyright and related rights waived via CC0 1.0"。取り込み可（CC0）。
- 範囲: 元データは 0.034 µm〜10 m。本ファイルは **0.2〜3 µm に絞った**（372 行）。可視域（0.38〜0.78 µm）を含む。
- 使い方: k だけを使う。n は IAPWS R9-97 を使う（CSV の n 列は参考として残す）。
- 吸収係数: α = 4πk/λ（`InverseLength`、1/m）。

### 可視域の既定値: Pope & Fry (1997)（2026-12-24、リード判断）

- 380〜720 nm の吸収係数は Pope & Fry (1997) の測定値 35 点（10 nm ごと）を `transparent/mod.rs` の定数として使う。範囲の外は Segelstein。
- 理由：下の比較のとおり Segelstein は青で 2〜8 倍大きく、深い水の色が青でなく水色になる。純水の吸収の測定として Pope & Fry が広く使われている。
- 扱い：論文の表の数値を、出典を付けた物理定数として手で書き写した（ファイルの再配布ではない）。値は OMLC の写しと照合した。OMLC のページにはライセンスの記述が無いので、ページのファイルそのものは取り込まない。

### 比較: Segelstein と Pope & Fry (1997)

- Pope & Fry 1997 の値は OMLC のデータページ（`https://omlc.org/spectra/water/data/pope97.txt`、単位 1/cm）から取り、同テストの中にだけ書いた。ライセンスの記述は無い（ページに無し）。
- 比較（Segelstein の α / Pope & Fry の α）:

| 波長 | Segelstein α (1/m) | Pope & Fry α (1/m) | 比 |
|---|---|---|---|
| 420 nm | 0.03751 | 0.00454 | 8.26 |
| 450 nm | 0.02255 | 0.00922 | 2.45 |
| 500 nm | 0.02320 | 0.02040 | 1.14 |
| 550 nm | 0.05623 | 0.05650 | 0.995 |
| 600 nm | 0.20299 | 0.22240 | 0.913 |
| 650 nm | 0.32327 | 0.34000 | 0.951 |
| 700 nm | 0.60502 | 0.62400 | 0.970 |

- 注意: 青（420〜450 nm）は Segelstein が大きい（8 倍と 2.4 倍）。Segelstein は 25 °C（298 K）。Pope & Fry の測定温度は、確認したページ（OMLC）からは読み取れなかった。温度差で青の大きな差を説明できるかは未確認。**青の値は既定値として使う前に要確認**。
- 緑〜赤（550〜700 nm）は 0.91〜1.00 の範囲で一致する（テストで ±10 % を確認）。

## 氷 Warren & Brandt (2008)（`ice_warren2008.csv`）

- 文献: S. G. Warren and R. E. Brandt, "Optical constants of ice from the ultraviolet to the microwave: A revised compilation", J. Geophys. Res. 113, D14220 (2008), doi:10.1029/2007JD009744。
- 取得元: refractiveindex.info, `database/data/main/H2O/nk/Warren-2008.yml`、同じ commit、sha256 `a8577eaa1fabb9245957397344ce23efb20dd4c57cd7f442710d2d2373e0bbd6`。
- 状態の確認: COMMENTS "Water ice (solid H2O) at -7 °C"、`temperature: 266.15`。**氷（固体）であることを確認済み**。
- ライセンス: YAML 先頭に CC0 1.0 の献辞（上と同じ文言）。
- 範囲: 元データは 0.044 µm〜2 m。本ファイルは **0.2〜3 µm に絞った**（189 行）。
- 使い方: n と k の両方を使う。n は線形、k は ln k の線形補間。

### 利用条件についての注意（リード判断）

- 元の配布先 `https://atmos.washington.edu/ice_optical_constants/` には、ライセンス・利用条件・再配布の記述が無い（引用依頼と NSF 助成の謝辞のみ）。
- 本ファイルの CC0 は refractiveindex.info データベースの献辞に基づく。元データの著者の条件は確認できていない。
- 取り込みの可否は、リードが判断してほしい。

## 補間と単位

- `n` は波長について線形補間する（ゆっくり変わる）。
- `k` は **ln k を波長について線形補間** する。k は可視域から近赤外で 1e-11〜1e-1 と桁が大きく変わるので、k 自体を線形補間すると、区間の大きい側の値に引きずられて、小さい k の区間で吸収を過大に見積もる。ln k の線形補間は、区間内で k がほぼ指数的に変わるとき（Beer 型の吸収）に自然で、データ点では元の値を再現する。
- 吸収係数 `alpha = 4 pi k / lambda`（`InverseLength`、1/m）。
- 範囲外（表の両端の外）はエラー（外挿しない）。端点の判定には相対 1e-12 の余裕を入れる（nm、µm、m の換算の丸め対策）。
- 検証: 元 YAML の行（Segelstein 2 点、Warren 4 点）で k が 1e-12 以内で一致。合成表で、対数線形の中点が幾何平均になることを確認（線形補間なら 5.0e-7、対数線形は 3.2e-8）。

## 1 m の水と氷を通った白色光の色

- 光源: 黒体 5772 K（太陽の実効温度）。Planck の式に SI の厳密値（h, c, k_B、BIPM 2019）を使う。D65 の表は使っていない。
- 色合わせ関数: CIE 1931 2°（`data/color/cie`）。
- 透過率: exp(−α L)、L = 1 m。
- 結果（色度 x, y）:
  - 白（無減衰）: (0.3266, 0.3358)
  - 水 1 m 通過後: (0.3075, 0.3330)。ずれ (−0.0191, −0.0028)。
  - 氷 1 m 通過後: (0.3120, 0.3311)。ずれ (−0.0145, −0.0048)。
- 白から 490 nm（青緑）の軌跡への方向との cos: 水 1.000、氷 0.985。どちらも x が減り、青緑の側へずれる。
- 検算: 独立に Python（CMF は同じ CSV、積分は台形則ではなく同じ 1 nm 和）で求めた色度は、Rust の値と 4 桁まで一致。

## 限界と未対応

- 水の吸収は 25 °C の表だけなので、温度依存は入らない（`WaterOptics::optical_constants_at` の温度は屈折率だけに効く。ドキュメントに明記）。
- 水の吸収の受け入れ条件（赤の減衰の確認）は、Segelstein の表で達成した（上の色度）。ただし青の値は Pope & Fry と食い違う。
- `SpectralSurface::Dielectric` は `Glass`（Sellmeier）しか受け付けない。`WaterOptics` と `IceOptics` を渡すには、T-0061 の統合後にリードが決める。`OpticalConstants`（屈折率と吸収係数）が共通の出力型。
