#!/usr/bin/env bash
# U.S. Standard Atmosphere 1976（NASA-TM-X-74335、NOAA-S/T 76-1562）の PDF を NASA NTRS から取得し、sha256 を検証する。
# 本文の表・式は PDF のスキャン画像で確認した（README.md の対応表）。PDF は 18 MB のためリポジトリには含めない。
# 取得先: https://ntrs.nasa.gov/citations/19770009539（米国政府の報告書）
#
# 使い方: data/atmos/us1976/fetch.sh [出力先ファイル]
#   既定の出力先は ${TMPDIR:-/tmp}/echo-data/us1976-tm-x-74335.pdf。
set -euo pipefail

URL="https://ntrs.nasa.gov/api/citations/19770009539/downloads/19770009539.pdf"
EXPECTED_SHA256="23eb6b68346d4abc6071fc598872d51c40cf8c613d1a5d1006c6261bcd09dcea"

OUT="${1:-${TMPDIR:-/tmp}/echo-data/us1976-tm-x-74335.pdf}"
mkdir -p "$(dirname "$OUT")"
curl -sSL -o "$OUT" "$URL"

ACTUAL=$(shasum -a 256 "$OUT" | awk '{print $1}')
if [ "$ACTUAL" != "$EXPECTED_SHA256" ]; then
  echo "sha256 mismatch: expected $EXPECTED_SHA256, got $ACTUAL" >&2
  exit 1
fi
echo "OK: $OUT ($ACTUAL)"
