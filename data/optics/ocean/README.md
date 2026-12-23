# 海面の光学（風で波立つ海）: 出典と状態

実装: `crates/echo-optmat/src/ocean/`。テスト: `crates/echo-optmat/tests/ocean.rs`、`tests/water_scattering.rs`。
用語 ID: coverage に「海面のきらめき」の行が無いため、未登録（card pending）。

## ファイル

| ファイル | 内容 | 状態 |
|---|---|---|
| `cox_munk_1954.toml` | 清浄な海面の平均二乗傾斜の回帰（1956 年の論文 p. 431） | 一次出典を確認（画像で桁を確認） |

## 清浄な海面の平均二乗傾斜（Cox & Munk 1956）

- 出典: C. Cox and W. Munk, "Slopes of the sea surface deduced from photographs of sun glitter",
  Bull. Scripps Inst. Oceanogr. 6(9), 401–488 (1956)、eScholarship qt1p202179。
  §9.1 "Mean square slopes"、p. 431。PDF の該当ページを画像にして桁を確認した。
- 式（W は海面上 41 ft = 12.5 m の風速、m/s）:
  - σc² = 0.003 + 1.92×10⁻³ W（±0.002, r = 0.956）、横風
  - σu² = 0.000 + 3.16×10⁻³ W（±0.004, r = 0.945）、風上
  - σc² + σu² = 0.003 + 5.12×10⁻³ W（±0.004, r = 0.986）、合計。**独立に当てはめた回帰**。
    成分の和（5.08×10⁻³）と一致しなくてよい。
- 油膜のある海面（slick）の式も同じページにある（データとしては置いたが、既定では使わない）。
- 1954 年の JOSA 論文（doi:10.1364/JOSA.44.000838）は未読（公開コピーが 503）。

### 限界（式の扱いとして明記）

- 風速の範囲は観測の範囲（およそ 0 から 14 m/s）。15 m/s は外挿。
- Wentz (1976, J. Geophys. Res. 81) は、この式が大きい傾斜の外挿に基づく粗い近似であり、
  分散は下限として評価されるべきだと述べている。ここでの値は近似であり、厳密な統計量ではない。
- 歪み（c21, c03）と尖り（c40, c22, c04）（§9.2、§9.3）は入れていない。モデルは上風・横風の分散だけで
  決まるガウス分布。

## Smith の遮蔽関数（Gaussian 傾斜）

- Heitz (2014), "Understanding the Masking-Shadowing Function in Microfacet-Based BRDFs", JCGT 3(2):
  Eq. (43) G1 = 1/(1+Λ)、Eq. (67) α = √2σ、Eq. (69) Λ(a) = (erf(a)−1)/2 + exp(−a²)/(2a√π)、
  a = cotθ/α。異方性は Eq. (80) の α_o = √(cos²φ α_x² + sin²φ α_y²)。
- 独立検証: 1 次元の傾斜積分 Λ(c) = (1/c)∫_c^∞ (s − c) p(s) ds から、Eq. (69) と一致することを確認（相対誤差 3e-11）。
- Smith の原典（IEEE Trans. AP 15, 668, 1967）は画像 PDF のみで OCR が無いため未確認。

## 純水の密度ゆらぎ散乱（Einstein–Smoluchowski、90°）

- 式: Zhang & Hu (2009), Optics Express 17, 1671, Eq. (2): β_d(90°) = (π²/(2λ⁴)) (ρ ∂n²/∂ρ)²_T · k T β_T · f(δ)。
  式の形は Optics Express 17, 5698 (2009) の図版（Eq. (2) の画像）でも確認した。
- パラメータ（Zhang & Hu 2009, Table 1、画像で確認）:
  - ρ(T), S = 0: ref. [21]（多項式、b0..b5）。20 °C で 998.2 kg m⁻³ を再現（テスト）。
  - β_T(T), S = 0: ref. [23]（Millero et al. 1980、bar⁻¹）。20 °C で約 4.6×10⁻¹⁰ Pa⁻¹（テストは 4.4–4.7 の範囲）。
  - ρ ∂n²/∂ρ: R9-97 の数値微分。Table 1 の Lorentz 型（ref. [3]）と 550 nm で 1.9 % 差（報告値）。
  - f(δ) = (6+6δ)/(6−7δ)、δ = 0.039: ref. [4]（Farinato & Rowell）。
  - k = 1.380649×10⁻²³ J K⁻¹（SI で定義値）。
- 結果（20 °C、純水、R9-97 の n）: β_d(90°) = 1.938×10⁻⁴ m⁻¹ sr⁻¹（450 nm）、8.31×10⁻⁵ m⁻¹ sr⁻¹（550 nm）。
- **未検証**: 公表の測定値（Morel 1974 など）との数値比較は未実施。Zhang & Hu (2009) は Morel の測定と約 1 % の一致を
  図で示しているが、数値の表は本文から取れなかった。
- 塩分の効果（濃度ゆらぎ、Eq. (4), (5)）は入れない（`not_modelled`）。

## 水の吸収（既存）

- `data/optics/liquid/` の Segelstein (1981) の k を使う（25 °C の表）。詳細は同 README。

## 未実装（中断して報告）

- 半無限の海の上向き放射（拡散反射率）: 単散乱アルベドには、β(90°) から全散乱係数 b への換算と
  散乱の角度形（位相関数）の出典が必要。今回の取得元（Zhang & Hu 2009）には換算式が無いため、ここで止めた。
- 白波（泡）の面積割合（出典未確認、`not_modelled`）。
- 生物由来の光学（クロロフィル等、`not_modelled`）。
