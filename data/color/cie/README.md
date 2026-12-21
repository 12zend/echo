# CIE 1931 2° 標準観測者 等色関数（data/color/cie）

`crates/echo-core/src/spectral/cie.rs` が `include_str!` で埋め込む等色関数の表。

## 出典

- 規格: CIE 018:2019 *The Basis of Physical Photometry*, Table 6 / ISO/CIE 11664-1:2019（CIE 1931 2° 標準観測者）
- 公式データセット: DOI 10.25039/CIE.DS.xvudnb9b
  - ページ: https://cie.co.at/datatable/cie-1931-colour-matching-functions-2-degree-observer
  - CSV: https://files.cie.co.at/Publications-datasets/CIE_xyz_1931_2deg.csv
  - メタデータ: https://files.cie.co.at/Publications-datasets/CIE_xyz_1931_2deg.csv_metadata.json
- 取得日: 2026-12-21
- 版: メタデータの `publicationYear` 2019

## ライセンス

メタデータの `rightsList` に **Creative Commons Attribution-ShareAlike 4.0 International（CC BY-SA 4.0）** と記載されている。
本リポジトリでは表をそのまま（加工せず）同梱し、上記の出典を明記する。
CC BY-SA のため、表を改変して再配布する場合は同じライセンスで公開する必要がある点に注意する。

## 形式と加工

- ファイル: `CIE_xyz_1931_2deg.csv`（ヘッダなし、471 行）
- 列: 波長 [nm], x̄(λ), ȳ(λ), z̄(λ)（無次元）
- 範囲 360–830 nm、刻み 1 nm。公式 CSV をバイト単位でそのまま保存している（加工なし）。
- sha256: `fa663e3535a7e0763a745993a1f0a192eb0275ac46ad2d1befd7626841e713c1`（メタデータの checksums と一致を確認済み）

## 検証値（テストで使用）

メタデータの `datatableInfo.validations`（sumOfColumns）に公式の列和が記載されている。

| 列 | 1 nm 刻みの総和 |
|---|---|
| λ | 280245 |
| x̄ | 106.865469489595 |
| ȳ | 106.8569171011719 |
| z̄ | 106.892251278636 |

`crates/echo-core/tests/spectral.rs` の等エネルギー積分テストは、この列和と照合する。

## 再取得

```sh
data/color/cie/fetch.sh
```

スクリプトは取得後に sha256 を表示し、期待値と異なれば失敗する。
