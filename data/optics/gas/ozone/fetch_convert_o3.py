#!/usr/bin/env python3
"""Fetch the Serdyuchenko–Gorshelev ozone absorption cross sections and reduce them to a CSV.

Source: Serdyuchenko, A., Gorshelev, V., Weber, M., Chehade, W., Burrows, J. P. (2014),
*Atmos. Meas. Tech.* 7, 625–636 (doi:10.5194/amt-7-625-2014); data: Zenodo record 5793207
(version 1.0, DOI 10.5281/zenodo.5793207), licence CC BY 4.0 (verified from the Zenodo record).

Steps (see meta.toml for the full description):
1. Download the file (or use a local copy given with --input).
2. Check MD5 and SHA-256 against the values in meta.toml.
3. Read vacuum wavelength (nm) and 11 columns (cm² molecule⁻¹). The raw order is
   293 K .. 193 K (file header); it is reversed here to 193 K .. 293 K.
4. For each integer wavelength λ in [380, 780] nm, average all samples with
   λ − 0.5 ≤ λ_sample < λ + 0.5 (the 0.01 nm grid gives exactly 100 samples per bin).
5. Convert cm² to m² (× 1e-4) and write CSV. Negative values are kept as measured.
   Clipping to zero happens in the Rust loader, and the count is reported here.

Only the Python standard library is used. Run from any directory:
    python3 fetch_convert_o3.py --work <empty scratch dir> [--input <local copy>]
The raw file (about 12.5 MB) is not committed.
"""

import argparse
import hashlib
import os
import sys
import urllib.request

RAW_URL = (
    "https://zenodo.org/api/records/5793207/files/"
    "SerdyuchenkoGorshelev5digits_latest.dat/content"
)
RAW_MD5 = "c2b00d277776d5388a66cdc463cd6b2e"
RAW_SHA256 = "b5001c303b8cd74e92b906e443f30b7141432d9f5ff2071e248351f77db51fdb"
TEMPERATURES_K = [193, 203, 213, 223, 233, 243, 253, 263, 273, 283, 293]
LAMBDA_MIN_NM = 380
LAMBDA_MAX_NM = 780
CM2_TO_M2 = 1e-4


def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse(path):
    """Yield (wavelength_nm as int in 0.01 nm units, [11 values in cm², 193 K .. 293 K]) for numeric rows."""
    with open(path, "r", encoding="ascii", errors="replace") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 12:
                continue
            try:
                values = [float(x) for x in parts]
            except ValueError:
                continue
            # The raw columns run from 293 K (column 2) down to 193 K (column 12).
            yield values[0], values[:0:-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="empty scratch directory for the raw download")
    ap.add_argument("--input", help="local copy of the raw .dat file (skips the download)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "o3_box1nm_380_780.csv"))
    args = ap.parse_args()

    raw = args.input
    if raw is None:
        os.makedirs(args.work, exist_ok=True)
        raw = os.path.join(args.work, "SerdyuchenkoGorshelev5digits_latest.dat")
        if not os.path.exists(raw):
            urllib.request.urlretrieve(RAW_URL, raw)

    md5 = digest(raw, "md5")
    sha = digest(raw, "sha256")
    if md5 != RAW_MD5 or sha != RAW_SHA256:
        print(f"checksum mismatch: md5={md5} sha256={sha}", file=sys.stderr)
        return 1

    sums = {}  # bin lambda (int nm) -> [sum per T], count
    counts = {}
    for lam_nm, vals in parse(raw):
        # Integer arithmetic on 0.01 nm units avoids float edge cases at bin borders.
        hundredths = round(lam_nm * 100)
        # Bin k covers [k − 0.5, k + 0.5) nm, i.e. k·100 − 50 ≤ h < k·100 + 50 in 0.01 nm units.
        lam_int = (hundredths + 50) // 100
        if not (LAMBDA_MIN_NM <= lam_int <= LAMBDA_MAX_NM):
            continue
        acc = sums.setdefault(lam_int, [0.0] * len(vals))
        for k, v in enumerate(vals):
            acc[k] += v
        counts[lam_int] = counts.get(lam_int, 0) + 1

    missing = [l for l in range(LAMBDA_MIN_NM, LAMBDA_MAX_NM + 1) if counts.get(l, 0) != 100]
    if missing:
        print(f"bins without 100 samples: {missing[:10]} ...", file=sys.stderr)
        return 1

    negative_bins = 0
    with open(args.out, "w", encoding="ascii") as out:
        out.write("# lambda_nm, sigma_m2 at 193,203,...,293 K (box average over 1 nm; negative values kept)\n")
        out.write("lambda_nm," + ",".join(f"sigma_{t}K_m2" for t in TEMPERATURES_K) + "\n")
        for lam_int in range(LAMBDA_MIN_NM, LAMBDA_MAX_NM + 1):
            row = [s / counts[lam_int] * CM2_TO_M2 for s in sums[lam_int]]
            negative_bins += sum(1 for v in row if v < 0.0)
            out.write(f"{lam_int}," + ",".join(f"{v:.6e}" for v in row) + "\n")

    print(f"wrote {args.out}")
    print(f"bins: {LAMBDA_MAX_NM - LAMBDA_MIN_NM + 1}, samples per bin: 100")
    print(f"negative bin averages (of {11 * (LAMBDA_MAX_NM - LAMBDA_MIN_NM + 1)}): {negative_bins}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
