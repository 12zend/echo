# CODATA 物理定数（data/core/codata）

`params/core/constants.toml` の既定値の出典メモ。実データファイルは置かない（値は TOML に直接書く）。

## 出典

- 版: **CODATA 2022**（NIST, 2024 年公開）
- 推奨値表: https://physics.nist.gov/cuu/Constants/
- ASCII 表: https://physics.nist.gov/cuu/Constants/Table/allascii.txt（取得: 2026-12-21、ヘッダに「2022 CODATA adjustment」と明記）
- 2019 SI 定義値（c, h, e, k_B, N_A）: BIPM SI Brochure 9th edition (2019)

## ライセンス

NIST の数値データは米国政府の著作物としてパブリックドメイン扱い。出典（上記 URL と版）を明記して利用する。

## 取り込み内容

| ID | 値 | 不確かさ | 備考 |
|---|---|---|---|
| const.c | 299 792 458 m s^-1 | 0（厳密） | 2019 SI 定義値 |
| const.h | 6.626 070 15e-34 J s | 0（厳密） | 2019 SI 定義値 |
| const.hbar | 1.054 571 817 646 156e-34 J s | 0 | h/2π から導出 |
| const.e | 1.602 176 634e-19 C | 0（厳密） | 2019 SI 定義値 |
| const.k_B | 1.380 649e-23 J K^-1 | 0（厳密） | 2019 SI 定義値 |
| const.N_A | 6.022 140 76e23 mol^-1 | 0（厳密） | 2019 SI 定義値 |
| const.sigma_SB | 5.670 374 419 184e-8 W m^-2 K^-4 | 0 | 厳密値から導出 |
| const.epsilon_0 | 8.854 187 8188e-12 F m^-1 | 1.4e-21 | CODATA 2022 |
| const.mu_0 | 1.256 637 061 27e-6 N A^-2 | 2.0e-16 | CODATA 2022 |
| const.G | 6.674 30e-11 m^3 kg^-1 s^-2 | 1.5e-15 | CODATA 2022 |
| const.m_e | 9.109 383 7139e-31 kg | 2.8e-40 | CODATA 2022 |
| const.m_p | 1.672 621 925 95e-27 kg | 5.2e-37 | CODATA 2022 |
| const.m_n | 1.674 927 500 56e-27 kg | 8.5e-37 | CODATA 2022 |
| const.alpha | 7.297 352 5643e-3 | 1.1e-12 | CODATA 2022（α^-1 = 137.035 999 177(21)） |

## 数値検算

Python（倍精度）で次を計算し、CODATA 値との相対差を確認した。

1. **σ の導出式** σ = 2π⁵ k_B⁴ / (15 h³ c²)
   - 計算値: 5.670374419184e-8 W m^-2 K^-4
   - CODATA 2022 表示値 5.670 374 419...e-8 との相対差: 3.3e-11（表示桁の範囲内）
2. **ε₀ と μ₀ の整合** 1/(μ₀ c²) と ε₀ の相対差: -1.2e-12（ε₀ の相対不確かさ 1.6e-10 より十分小さい）
3. **α の整合** e² / (4π ε₀ ħ c) と CODATA α の相対差: 4.5e-12（α の相対不確かさ 1.5e-10 より十分小さい）

検算スクリプトは作業用の一時ファイルで、リポジトリには含めない。
