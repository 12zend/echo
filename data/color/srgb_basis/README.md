# sRGB → 反射率スペクトルの基底（T-0300）

- `CIE_std_illum_D65.csv`：CIE 標準イルミナント D65（300–830 nm、1 nm）。取得元 `https://files.cie.co.at/Publications-datasets/CIE_std_illum_D65.csv`、
  sha256 `e76f210bffff3d552ef7113025da5f325d5dfec200dd4b878b1a2f3a507032cb`。ライセンスは `data/color/cie/README.md` の CIE データセットと同じ扱い。
- `srgb_basis_5nm.csv`：`make_basis.py` の出力（波長 nm, r, g, b）。3 つの反射率の和は 1、各値は 0–1、D65 の下での色は sRGB の三原色。
  この条件の中で最も滑らかなもの（2 階差分の二乗和が最小）を選ぶ。考え方は Mallett & Yuksel (2019), EGSR による。値はこのリポジトリの CIE 表から計算した。

RGB からスペクトルは一意に決まらない。この基底は「同じ色になる滑らかな反射率の一つ」を与えるもので、測定値ではない。
