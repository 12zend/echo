#!/usr/bin/env python3
"""USGS Spectral Library splib07a の選んだ試料の反射率を 10 nm 格子の CSV に変換する。

入力: fetch.sh が展開した ASCIIdata_splib07a/ ディレクトリ（引数 1）。
出力: 引数 2 の CSV（列: wavelength_nm, 試料 ID...）。空欄は元データに有効値が無い波長。

変換: 目標の各波長 λ について、元の格子の点のうち |λ_i − λ| ≤ h の有効値の算術平均をとる。
h は max(5 nm, 元の格子の局所間隔) とする（1 nm 格子では ±5 nm、約 5.8 nm の
Beckman 格子では ±5.8 nm、約 10 nm の AVIRIS 格子では ±10 nm）。
有効値: 元データの欠損値 −1.23e+34 と負の値を除く。

Source: USGS Spectral Library Version 7 (splib07a), Driscoll & Klein 2017, USGS DS 1035,
DOI 10.3133/ds1035。取得元 DOI 10.5066/F7RR1WDJ（ScienceBase）。
Only the Python standard library is used.
"""

import os
import sys

# 試料 ID, 章のディレクトリ, 元ファイル名（完全一致）, 格子（ASD | BECK | AVIRIS）
SAMPLES = [
    ("soil_playa_mud_2001", "ChapterS_SoilsAndMixtures", "splib07a_Stonewall_Playa_Dry_Mud_2001_ASDFRa_AREF.txt", "ASD"),
    ("sand_grand_isle_1_dry", "ChapterS_SoilsAndMixtures", "splib07a_Sand_GrndIsle1_no_oil_ASDFRa_AREF.txt", "ASD"),
    ("sand_del2_dry", "ChapterS_SoilsAndMixtures", "splib07a_Sand_DWO-3-DEL2ar1_no_oil_ASDFRa_AREF.txt", "ASD"),
    ("sand_del2_wet", "ChapterS_SoilsAndMixtures", "splib07a_Sand_DWO-3-DEL2ar2_wet_noOil_ASDFRa_AREF.txt", "ASD"),
    ("rock_basalt_fresh", "ChapterS_SoilsAndMixtures", "splib07a_Basalt_fresh_BR93-46B_BECKb_AREF.txt", "BECK"),
    ("rock_limestone", "ChapterS_SoilsAndMixtures", "splib07a_Limestone_CU02-11A_ASDFRa_AREF.txt", "ASD"),
    ("leaf_oak_fresh", "ChapterV_Vegetation", "splib07a_Oak_Oak-Leaf-1_fresh_ASDFRa_AREF.txt", "ASD"),
    ("leaf_maple", "ChapterV_Vegetation", "splib07a_Maple_Leaves_DW92-1_BECKa_AREF.txt", "BECK"),
    ("grass_lawn_green", "ChapterV_Vegetation", "splib07a_Lawn_Grass_GDS91_green_BECKa_AREF.txt", "BECK"),
    ("canopy_spruce_forest", "ChapterV_Vegetation", "splib07a_Espruce-Sfir_YNP-SF-1_forst_AVIRISb_RTGC.txt", "AVIRIS"),
    ("snow_melting_mSnw01a", "ChapterL_Liquids", "splib07a_Melting_snow_mSnw01a_ASDFRa_AREF.txt", "ASD"),
    ("ice_h2o_77K", "ChapterL_Liquids", "splib07a_H2O-Ice_GDS136_77K_BECKa_AREF.txt", "BECK"),
]

GRID_FILES = {
    "ASD": "splib07a_Wavelengths_ASD_0.35-2.5_microns_2151_ch.txt",
    "BECK": "splib07a_Wavelengths_BECK_Beckman_0.2-3.0_microns.txt",
    "AVIRIS": "splib07a_Wavelengths_AVIRIS_1996_0.37-2.5_microns.txt",
}

MISSING_THRESHOLD = -1.0e30  # the library's no-data value is -1.23e+34
TARGET_NM = [350 + 10 * i for i in range(216)]  # 350..2500 nm


def read_column(path):
    """Read a splib07a text column: one header line, then one value per line."""
    values = []
    with open(path, encoding="ascii") as fh:
        next(fh)  # header "splib07a Record=...: name"
        for line in fh:
            s = line.strip()
            if s:
                values.append(float(s))
    return values


def resample(wl_nm, vals):
    """Box-average the valid native points within h = max(5, local step) nm of each target."""
    pts = [(w, v) for w, v in zip(wl_nm, vals) if v > MISSING_THRESHOLD and v >= 0.0]
    if not pts:
        raise ValueError("no valid points")
    out = []
    for lam in TARGET_NM:
        near = min(range(len(wl_nm)), key=lambda i: abs(wl_nm[i] - lam))
        lo = max(near - 1, 0)
        hi = min(near + 1, len(wl_nm) - 1)
        step = (wl_nm[hi] - wl_nm[lo]) / (hi - lo) if hi > lo else 1.0
        h = max(5.0, abs(step))
        sel = [v for w, v in pts if abs(w - lam) <= h]
        out.append(sum(sel) / len(sel) if sel else None)
    return out


def main():
    raw_dir, out_path = sys.argv[1], sys.argv[2]
    grids = {key: read_column(os.path.join(raw_dir, fname)) for key, fname in GRID_FILES.items()}
    columns = []
    for sid, chapter, fname, grid in SAMPLES:
        vals = read_column(os.path.join(raw_dir, chapter, fname))
        wl = [x * 1000.0 for x in grids[grid]]  # micrometre -> nm
        if len(wl) != len(vals):
            raise SystemExit(f"grid length mismatch for {fname}: {len(wl)} vs {len(vals)}")
        columns.append((sid, resample(wl, vals)))
    with open(out_path, "w", encoding="ascii") as fh:
        fh.write("wavelength_nm," + ",".join(sid for sid, _ in columns) + "\n")
        for i, lam in enumerate(TARGET_NM):
            cells = []
            for _, col in columns:
                v = col[i]
                cells.append("" if v is None else f"{v:.4f}")
            fh.write(f"{lam}," + ",".join(cells) + "\n")
    print(f"wrote {out_path} ({len(TARGET_NM)} rows, {len(columns)} samples)")


if __name__ == "__main__":
    main()
