#!/usr/bin/env bash
# 自然の表面（土・砂・岩・植生・雪・氷）の分光反射率を USGS Spectral Library Version 7 から取得し、
# 10 nm 格子の CSV（splib07a_natural_10nm.csv）に変換する。生データ（約 22 MB）は
# リポジトリに入れず、このスクリプトで取得して一時ディレクトリに展開する。
#
# 出典: Driscoll & Klein, "USGS Spectral Library Version 7", U.S. Geological Survey Data Series 1035
#       (2017), DOI 10.3133/ds1035。データ: ASCIIdata_splib07a.zip、ScienceBase DOI 10.5066/F7RR1WDJ
#       https://www.sciencebase.gov/catalog/item/5807a2a2e4b0841e59e3a18d（子項目 586e8c88e4b0f5ce109fccae）
# ライセンス: 米国地質調査所（USGS）の資料。DS 1035 本文は「大部分はパブリックドメイン」とし、
#       著作権のある部分は個別に明記する。詳細は README.md。
set -euo pipefail

URL="https://www.sciencebase.gov/catalog/file/get/586e8c88e4b0f5ce109fccae?f=__disk__a7%2F4f%2F91%2Fa74f913e0b7d1b8123ad059e52506a02b75a2832"
EXPECTED_SHA256="d232645740869a82aafcad5839448c50b1dc72965ce042d1374f29b7a798a91c"

HERE="$(cd "$(dirname "$0")" && pwd)"
TMPDIR_FETCH="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_FETCH"' EXIT

ZIP="$TMPDIR_FETCH/ASCIIdata_splib07a.zip"
curl --fail --silent --show-error --location --max-time 600 -o "$ZIP" "$URL"

if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "$ZIP" | awk '{print $1}')"
else
  actual="$(shasum -a 256 "$ZIP" | awk '{print $1}')"
fi
echo "ASCIIdata_splib07a.zip sha256: $actual"
if [ "$actual" != "$EXPECTED_SHA256" ]; then
  echo "error: sha256 mismatch (expected $EXPECTED_SHA256)" >&2
  exit 1
fi

unzip -q "$ZIP" -d "$TMPDIR_FETCH/raw"
python3 "$HERE/convert.py" "$TMPDIR_FETCH/raw/ASCIIdata_splib07a" "$HERE/splib07a_natural_10nm.csv"
