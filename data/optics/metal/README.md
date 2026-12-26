# 導体の光学定数（Au, Ag, Cu）— 出典とライセンス

実装: `crates/echo-optmat/src/metal/mod.rs`（`MetalIor::load`, `ior_at`）。テスト: `crates/echo-optmat/tests/metal.rs`。
用語 ID: PH-08-078（フレネル反射）、PH-08-010（吸収）。

## 出典

- 原典: P. B. Johnson and R. W. Christy, "Optical constants of the noble metals", *Physical Review B* 6, 4370–4379 (1972). DOI [10.1103/PhysRevB.6.4370](https://doi.org/10.1103/PhysRevB.6.4370)。室温。
- 取得元: refractiveindex.info データベース（M. N. Polyanskiy 編）。GitHub `polyanskiy/refractiveindex.info-database`、コミット `e6d15e364f70de1cad8a96a20f75689f2fba8b21` に固定。
  - ファイル: `database/data/main/{Au,Ag,Cu}/nk/Johnson.yml`
  - 取得日: 2026-12-21

## ライセンス（取得元で確認）

確認した箇所と文言（2026-12-21）:

- `https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/Au/nk/Johnson.yml`（Ag, Cu も同様）のヘッダ: `this file is part of refractiveindex.info database` / `refractiveindex.info database is in the public domain` / `copyright and related rights waived via CC0 1.0`。
- `https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/LICENSE`: `CC0 1.0 Universal`（本文は CC0 1.0 の全文）。
- `https://refractiveindex.info/` のフッタ（WebFetch による要約で確認）: `refractiveindex.info database: public domain via CC0 1.0`。
- `https://refractiveindex.info/about` は CC0 1.0 による再利用を許可し、引用は courtesy（義務ではない）として求めている旨を確認（WebSearch 要約による）。

結論: CC0 1.0 のため再配布・改変・商用利用が可能。取り込み可。原典の引用は学術的慣習として行う。

## 取り込み内容

- `fetch.sh` が上記 YAML を取得し、sha256 を検証してから CSV に変換する。
- `Au.csv`, `Ag.csv`, `Cu.csv`: 列 `wavelength_um,n,k`。49 行。波長は元データのまま µm、n と k は無次元。
- 変換: YAML の `DATA` 節の「波長 n k」行を抜き出した。加工はそれだけで、値の丸めはしていない。
- 読み込み側が波長を SI（m）に変換し、`n`・`k` の間を波長で線形補間する。
- 表の範囲: 0.1879–1.937 µm。範囲外は外挿せずエラーにする。

## 注意

- 元データは室温の測定値。温度依存と薄膜の形態（粒径・表面粗さ）の影響は含まれない。
- Johnson & Christy は金属薄膜の測定であり、論文の値は版や研究グループによって差がある。他の出典（例: Palik）との比較は未実施。

## 追加した金属と酸化膜（2026-12-24）

`fetch_more.sh` が同じデータベース・同じコミットから取得し、0.3–1.0 µm の行だけを残す。ライセンスは上と同じ CC0 1.0（各 YAML のヘッダで確認）。

| ファイル | 原典 | 使い道 |
|---|---|---|
| `Fe.csv`, `Ti.csv`, `Cr.csv` | Johnson & Christy, *Phys. Rev. B* 9, 5056–5070 (1974), DOI 10.1103/PhysRevB.9.5056 | 鋼・チタン・めっき |
| `Al.csv` | Rakić, *Appl. Opt.* 34, 4755–4767 (1995), DOI 10.1364/AO.34.004755 | ディスク・鏡 |
| `Hg.csv` | Inagaki ほか, *Phys. Rev. B* 23, 5246–5262 (1981), DOI 10.1103/PhysRevB.23.5246 | 水銀 |
| `Fe2O3.csv` | Querry, CRDC-CR-85034 (1985)、常光線 | 焼き戻し色の膜 |
| `TiO2.csv` | Siefke ほか, *Adv. Opt. Mater.* 4, 1780–1786 (2016), DOI 10.1002/adom.201600250、原子層堆積の膜 | 陽極酸化膜 |

鋼の代わりに純鉄の値を使う。陽極酸化膜は原子層堆積の膜と密度が少し違う（どちらも未検証の置き換え）。
