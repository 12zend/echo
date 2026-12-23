#!/usr/bin/env python3
"""NOAA CDR 太陽スペクトル（NNLSSI1 v3 基準スペクトル）を取得し、可視域の表と meta を作る。

出典（利用条件は本文で確認済み：「non-proprietary, publicly available, and no restrictions are
placed upon their use」、NOAA CDR Use Agreement, UseAgreement_01B-33.pdf）:
  - Coddington, O., Lean, J., Lindholm, C., Pilewskie, P. (2024). NOAA Climate Data Record (CDR)
    of Solar Spectral Irradiance (SSI), Version 3.0. NOAA National Centers for Environmental
    Information. doi:10.25921/esjz-1w61
  - 元ファイル: tsi-ssi_v03r00_reference-spectra_c20240830.txt（ancillary-data）
  - 文書: CDRP-ATBD-0612 Rev 3（2024-09-09）の Tref = 1361.2549 ± 0.272 W m-2 と Iref(λ)

使い方:
  python3 fetch_convert_nnlssi1.py [--cache-dir DIR]

元ファイル（約 15.5 MB）はリポジトリに置かない。既定のキャッシュは リポジトリの外
（~/.cache/echo/noaa-nnlssi1）。SHA-256 が一致しなければ終了コード 1 で止まる。
標準ライブラリのみを使う。出力は同じディレクトリの CSV と TOML。
証明書の検証で取得に失敗する Python 環境では、curl で同じ URL から取得し、キャッシュ名
（tsi-ssi_v03r00_reference-spectra_c20240830.txt）で同じディレクトリに置けばよい。SHA-256 は
スクリプトが照合する。

列の選択: 見出しの "BaselineModel" 列（2 列目）が Iref(λ)、すなわち静穏な太陽（quiet Sun）の
基準スペクトル（ATBD の定義どおり）。他の 4 列（Maunder・Gleissberg・Modern Minimum・次の極大）は使わない。

波長の基準: 見出しの値はビン中心。1 nm ビン（中心 k + 0.5 nm、端 k と k + 1 nm）。
ATBD の "0.5 ± 0.5 nm" の表記と一致する。真空か空気かは本文に記載がなく未確認。

全域積分: 行 i の中心は i + 0.5 nm、ビン幅 1 nm とする。0.5〜100000 nm の範囲では印字値と
一致する。100000 nm 以降は印字値が 6 桁に丸められて重複するため（例: 100000.5 → "100000"、
100001.5 と 100002.5 がともに "100002"）、中心は行番号から作る。この扱いは meta に書く。
"""

import datetime
import hashlib
import math
import os
import sys
import urllib.request

RAW_URL = (
    "https://www.ncei.noaa.gov/data/solar-spectral-irradiance/access/standard-resolution/"
    "ancillary-data/tsi-ssi_v03r00_reference-spectra_c20240830.txt"
)
RAW_NAME = "tsi-ssi_v03r00_reference-spectra_c20240830.txt"
RAW_SHA256 = "4a38b3f2343a0271c49fa5678a4eb6d289ea840159cb84b30a6be5f44feacb85"
RAW_BYTES = 15536357
HEADER_LINE1 = "NNLSSI1 Reference Spectra in units of W/m2/nm"
HEADER_LINE2_PREFIX = "WAV (nm), BaselineModel,"
BASELINE_COL = 1  # BaselineModel = Iref(lambda), the quiet-Sun reference spectrum

# Tref（ATBD）。TSI 基準値 1361.2549 ± 0.272 W m-2（CDRP-ATBD-0612 Rev 3）
TSI_REF = 1361.2549
TSI_REF_SIGMA = 0.272

VIS_MIN_NM = 360
VIS_MAX_NM = 830

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(HERE, "noaa_nnlssi1_v03_quiet_sun_360_830nm_1nm.csv")
OUT_TOML = os.path.join(HERE, "noaa_nnlssi1_v03_quiet_sun_360_830nm_1nm.toml")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, RAW_NAME)
    if not (os.path.exists(path) and sha256_of(path) == RAW_SHA256):
        req = urllib.request.Request(RAW_URL, headers={"User-Agent": "echo-data-script"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(path + ".part", "wb") as out:
            out.write(resp.read())
        os.replace(path + ".part", path)
    digest = sha256_of(path)
    if digest != RAW_SHA256:
        sys.exit(f"SHA-256 mismatch: {digest} != {RAW_SHA256}")
    return path


def parse(path):
    """Return (lines_raw, wavelengths_printed, value_text, value_float) for all data rows."""
    with open(path, "r", encoding="ascii") as f:
        first = f.readline().rstrip("\n")
        second = f.readline().rstrip("\n")
        if first != HEADER_LINE1 or not second.startswith(HEADER_LINE2_PREFIX):
            sys.exit("unexpected header")
        printed, texts, values = [], [], []
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) != 6:
                sys.exit("unexpected column count")
            printed.append(parts[0])
            texts.append(parts[BASELINE_COL])
            values.append(float(parts[BASELINE_COL]))
    return printed, texts, values


def check_grid(printed):
    """Row i has centre i + 0.5 nm.

    Below 100000 nm the printed value equals the centre (max deviation returned, in nm).
    From 100000 nm on, the printed value is the centre rounded to 6 significant digits
    (the number of mismatching rows is returned as a negative count, see main()).
    """
    worst = 0.0
    rounded_mismatch = 0
    for i, s in enumerate(printed):
        centre = i + 0.5
        if i < 100000:
            worst = max(worst, abs(float(s) - centre))
        elif float(s) != float(f"{centre:.6g}"):
            rounded_mismatch += 1
    return worst, rounded_mismatch


def main():
    cache = os.path.expanduser(
        sys.argv[sys.argv.index("--cache-dir") + 1]
        if "--cache-dir" in sys.argv
        else "~/.cache/echo/noaa-nnlssi1"
    )
    raw = fetch(cache)
    printed, texts, values = parse(raw)
    n = len(values)
    assert n == 200000, n
    assert all(math.isfinite(v) and v >= 0.0 for v in values), "non-finite or negative value"

    # Full-range integral (Use Agreement, Technical Note: sum of irradiance x bin width)
    total = math.fsum(values) * 1.0  # width 1 nm everywhere in this file
    vis_rows = [(i, values[i]) for i in range(n) if VIS_MIN_NM <= i < VIS_MAX_NM]
    vis_total = math.fsum(v for _, v in vis_rows)
    uv_total = math.fsum(values[i] for i in range(0, VIS_MIN_NM))
    nir_total = math.fsum(values[i] for i in range(VIS_MAX_NM, 100000))
    tail_total = math.fsum(values[i] for i in range(100000, n))

    # Visible rows must be exactly 1 nm with the printed centres
    for i, _ in vis_rows:
        assert abs(float(printed[i]) - (i + 0.5)) < 1e-9, (i, printed[i])
    assert len(vis_rows) == VIS_MAX_NM - VIS_MIN_NM == 470

    # Write the CSV (raw text of the value column, no re-rounding)
    with open(OUT_CSV, "w", encoding="ascii", newline="\n") as f:
        f.write("# NOAA NNLSSI1 v3 quiet-Sun reference (BaselineModel = Iref), 1 nm bins\n")
        f.write("lambda_min_nm,lambda_center_nm,lambda_max_nm,irradiance_W_m2_nm\n")
        for i, _ in vis_rows:
            f.write(f"{i:.1f},{i + 0.5:.1f},{i + 1.0:.1f},{texts[i]}\n")
    csv_sha = sha256_of(OUT_CSV)

    worst_grid, rounded_mismatch = check_grid(printed)
    assert worst_grid < 1e-6, worst_grid
    diff = total - TSI_REF
    z = diff / TSI_REF_SIGMA

    today = datetime.date.today().isoformat()
    toml = f"""# NOAA CDR Solar Spectral Irradiance v3（NNLSSI1 基準スペクトル）の可視域の表（360〜830 nm、1 nm ビン）
#
# 生成：data/optics/solar/fetch_convert_nnlssi1.py（標準ライブラリのみ。取得日 {today}）。
# 元ファイルはコミットしない（約 15.5 MB）。SHA-256 で同一性を確認する。
#
# 出典（引用例）:
#   Acknowledgement: The Solar Spectral Irradiance (SSI) CDR used in this study was acquired from the
#   NOAA National Centers for Environmental Information (http://www.ncei.noaa.gov). This CDR was developed
#   by Judith Lean, Odele Coddington, and Chris Lindholm at the University of Colorado Boulder's Laboratory
#   for Atmospheric and Space Physics (LASP) through support from NASA's Solar Irradiance Science Team
#   program and from NOAA's CDR Program.
#   Data citation: Odele Coddington, Judith Lean, Chris Lindholm, the NASA Solar Irradiance Science Team
#   Program and NOAA CDR Program (2024): NOAA Climate Data Record (CDR) of Solar Spectral Irradiance (SSI),
#   Version 3.0. NOAA National Centers for Environmental Information. doi:10.25921/esjz-1w61
# 利用条件: NOAA CDR Use Agreement（UseAgreement_01B-33.pdf、本文で確認）:
#   「the CDR data sets are non-proprietary, publicly available, and no restrictions are placed upon their use」。
#   ソフトウェア（SourceCode）は対象外のため使わない。
# 元ファイル: https://www.ncei.noaa.gov/data/solar-spectral-irradiance/access/standard-resolution/ancillary-data/{RAW_NAME}
# 元ファイルの SHA-256: {RAW_SHA256}
# 元ファイルの大きさ: {RAW_BYTES} bytes（期待値）、行数 {n}

[source]
product = "NOAA CDR of Solar Spectral Irradiance, Version 3.0 (NNLSSI1 reference spectra)"
doi = "10.25921/esjz-1w61"
authors = "Coddington, Lean, Lindholm, Pilewskie (2024)"
raw_file = "{RAW_NAME}"
raw_sha256 = "{RAW_SHA256}"
raw_header_1 = "{HEADER_LINE1}"
raw_header_2 = "WAV (nm), BaselineModel, MaunderMinimum (1650-1700 avg), GleissbergSchwabeMaximum (Sept 1957), ModernMinimum (Apr 2009), NextPredictedGleissbergMaximum (2057)"
product_doc = "CDRP-ATBD-0612 Rev 3, TSI & SSI C-ATBD（2024-09-09）"

[columns]
used = "BaselineModel"
meaning = "Iref(lambda)、静穏な太陽（quiet Sun）の基準スペクトル。2019 年 12 月の太陽極小期（1〜7 Dec 2019）を TSIS-1 SIM で規格化。ATBD: 'The baseline reference quiet Sun SSI spectrum, Iref(lambda)'"
not_used = "MaunderMinimum, GleissbergSchwabeMaximum, ModernMinimum, NextPredictedGleissbergMaximum（それぞれ別の太陽活動期の基準スペクトル）"
units = "W m-2 nm-1 at 1 AU（ATBD: 'at a standard (invariant) distance of one Astronomical Unit'）"

[grid]
wavelength_meaning = "bin centre（ATBD: 'from 0.5 +/- 0.5 nm'、1 nm ビン）"
bin_width_nm = 1.0
visible_min_nm = {VIS_MIN_NM}
visible_max_nm = {VIS_MAX_NM}
visible_rows = {len(vis_rows)}
full_rows = {n}
full_grid_note = "0.5〜100000 nm の範囲で行 i の中心は i + 0.5 nm と一致（最大ずれ {worst_grid:.3g} nm）。100000 nm 以降は印字値が 6 桁に丸められて重複し、丸め規則と一致しない行は {rounded_mismatch} 行（中心は行番号から作る）。"
wavelength_medium = "未確認（真空か空気か、ATBD の本文に記載なし）。両者の差は 1 nm ビンより小さい（概算。要確認）。"

[tsi_check]
description = "全域（0.5〜200000 nm、1 nm ビン）の和 × 1 nm と、同じ製品の Tref を比べる。"
integral_W_m2 = {total:.6f}
tref_W_m2 = {TSI_REF}
tref_sigma_W_m2 = {TSI_REF_SIGMA}
difference_W_m2 = {diff:.6g}
difference_sigma = {z:.3g}
tolerance = "Tref の 1 sigma（0.272 W m-2）以内なら一致と判定する。"
pass = {str(abs(z) <= 1.0).lower()}

[band_integrals_W_m2]
uv_0p5_to_360nm = {uv_total:.6f}
visible_360_to_830nm = {vis_total:.6f}
nir_830_to_100000nm = {nir_total:.6f}
tail_100000_to_200000nm = {tail_total:.9f}

[output]
csv = "{os.path.basename(OUT_CSV)}"
csv_sha256 = "{csv_sha}"
csv_columns = "lambda_min_nm, lambda_center_nm, lambda_max_nm, irradiance_W_m2_nm（1 AU、ビン平均）"
"""
    with open(OUT_TOML, "w", encoding="utf-8", newline="\n") as f:
        f.write(toml)

    print(f"rows={n} visible_rows={len(vis_rows)} worst_grid_dev={worst_grid:.3g} rounded_mismatch={rounded_mismatch}")
    print(f"full integral (1 nm bins) = {total:.6f} W m-2")
    print(f"Tref = {TSI_REF} +/- {TSI_REF_SIGMA}; diff = {diff:.6g} W m-2 ({z:.3g} sigma)")
    print(f"visible 360-830 nm = {vis_total:.6f} W m-2")
    print(f"csv sha256 = {csv_sha}")


if __name__ == "__main__":
    main()
