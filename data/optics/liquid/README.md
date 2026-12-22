# 液体・氷の光学定数（水）— 出典とライセンス

実装: `crates/echo-optmat/src/transparent/mod.rs`（`WaterIor::load`, `refractive_index`）。テスト: `crates/echo-optmat/tests/transparent.rs`。
用語 ID: PH-08-038（分散）。PH-08-010（吸収）は未実装（下記）。

## 取り込み済み

### 液体水の屈折率 IAPWS R9-97（`water_r97.toml`）

- 原典: IAPWS, "Release on the Refractive Index of Ordinary Water Substance as a Function of Wavelength, Temperature and Pressure", R9-97（1997 年 9 月、Erlangen）。
- 取得元: `https://iapws.org/technical-guidance/release/Rindex.download`（PDF 7 頁、SHA-256 `ef7c8107d200f250b6db1802b3b5ea994526e5b875ac5cb2c72ec78bc9a06ba3`）。ページ `https://iapws.org/relguide/Rindex.html` の掲載日は 2018-06-07。取得日 2026-12-22。
- 開発文献: P. Schiebener, J. Straub, J. M. H. Levelt Sengers, J. S. Gallagher, J. Phys. Chem. Ref. Data 19, 677 (1990)。
- ライセンス（PDF 1 頁の文言）: "Publication in whole or in part is allowed in all countries provided that attribution is given to the International Association for the Properties of Water and Steam"。全部または一部の公表は、IAPWS への帰属表示があれば全ての国で許可される。取り込み可（帰属を保つ）。
- 式: 規約の無次元変数 T = T/273.15 K、ρ = ρ/1000 kg m⁻³、λ = λ/0.589 µm で `(n²−1)/(n²+2)·(1/ρ) = a0 + a1ρ + a2T + a3λ²T + a4/λ² + a5/(λ²−λUV²) + a6/(λ²−λIR²) + a7ρ²`。λUV = 0.229202、λIR = 5.432937 は無次元（λ* で割った値）。
- 有効範囲（規約 4 節）: −12〜500 °C、0〜1060 kg m⁻³、0.2〜1.1 µm。1.9 µm までの外挿は規約で「確認済み」だが、本実装では採用しない。

#### 検算（規約の Table 3）

- Table 3 は密度を示さない（規約は IAPWS-95 の密度を前提とする）。そこで、各状態の密度を 0.589 µm の値から解き、他の 2 波長の値が掲載桁（1 単位の最後の桁、最大 1e-6）で一致するかを確かめた。16 状態（0〜500 °C × 0.1, 1, 10, 100 MPa）× 2 波長、計 32 点の最大差は 9.2e-7。
- 解いた密度（kg m⁻³、参考）: 0 °C で 999.84（0.1 MPa）、1000.30（1 MPa）、1004.82（10 MPa）、100 °C で 0.59（0.1 MPa、蒸気）、958.8（1 MPa）。
- 絶対値（IAPWS-95 の密度）との照合は未実施。IAPWS-95 の表を取得できなかった（NIST の表は PDF の文字層に数値が無く、WebBook は表を返さなかった）。

## 取り込まない項目（確認できなかったもの）

### 水の吸収係数（Pope & Fry 1997）— 未取り込み

- 文献: R. M. Pope and E. S. Fry, "Absorption spectrum (380–700 nm) of pure water. II. Integrating cavity measurements", Appl. Opt. 36, 8710–8723 (1997)。
- 確認: `https://omlc.org/spectra/water/abs/pope97.html`（波長 380〜700 nm、単位 m⁻¹）に、データのライセンスや再利用条件の記述は無かった。Optica の論文ページでも確認できなかった。
- 判断: ライセンス不明のため取り込まない（データ方針 §3-2）。赤の吸収によるずれの検証（T-0067 の 3 番目の受け入れ条件）は、吸収データが無いため未達。

### 氷の屈折率と吸収（Warren & Brandt 2008）— 未取り込み

- 文献: S. G. Warren and R. E. Brandt, "Optical constants of ice from the ultraviolet to the microwave: A revised compilation", J. Geophys. Res. 113, D14220 (2008), doi:10.1029/2007JD009744。
- 確認: `https://atmos.washington.edu/ice_optical_constants/` に ASCII 表（`IOP_2008_ASCIItable.dat`、44 nm〜2 m、列: 波長 µm、mre、mim）があるが、ライセンス・利用条件・再配布の記述は無い。引用依頼と NSF 助成の謝辞のみ。
- 判断: 再配布条件が確認できないため取り込まない。refractiveindex.info にも氷の項目は確認できなかった。氷の検証は未着手。

## 注意

- 水の屈折率は温度・密度・波長の関数である。単一の定数ではないので、`SpectralSurface::Dielectric`（`Glass`、Sellmeier）にそのまま入らない。統合にはリードの判断が必要（報告書参照）。
- 規約の表 3 の検算は、規約本文の数値（掲載桁）に基づく。密度の絶対値は未照合。
