#!/usr/bin/env bash
# CIE 1931 2° 標準観測者 等色関数を CIE 公式データセットから取得する。
#
# 出典: CIE 018:2019 Table 6 / ISO/CIE 11664-1:2019
#       DOI 10.25039/CIE.DS.xvudnb9b
#       https://cie.co.at/datatable/cie-1931-colour-matching-functions-2-degree-observer
# 期待する sha256 は同データセットのメタデータ（checksums 欄）の値。
set -euo pipefail

URL="https://files.cie.co.at/Publications-datasets/CIE_xyz_1931_2deg.csv"
EXPECTED_SHA256="fa663e3535a7e0763a745993a1f0a192eb0275ac46ad2d1befd7626841e713c1"

HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/CIE_xyz_1931_2deg.csv"
TMP="$(mktemp)"
trap 'rm -f "$TMP"' EXIT

curl --fail --silent --show-error --location --max-time 60 -o "$TMP" "$URL"

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "$TMP" | awk '{print $1}')"
else
  ACTUAL="$(shasum -a 256 "$TMP" | awk '{print $1}')"
fi

echo "sha256: $ACTUAL"
if [ "$ACTUAL" != "$EXPECTED_SHA256" ]; then
  echo "error: sha256 mismatch (expected $EXPECTED_SHA256)" >&2
  exit 1
fi

mv "$TMP" "$OUT"
trap - EXIT
echo "wrote $OUT"
