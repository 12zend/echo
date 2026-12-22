#!/bin/bash
# JPL Horizons から、T-0086 の初期値と照合点（地心の太陽・月）を取得する。
#
# 使い方: data/cosmos/horizons_fetch.sh <出力ディレクトリ>
# その後: python3 -I data/cosmos/horizons_parse.py <出力ディレクトリ> data/cosmos
#
# 問い合わせ条件（すべての取得で共通）：
#   API: https://ssd.jpl.nasa.gov/api/horizons.api（version 1.2）
#   EPHEM_TYPE=VECTORS、TIME_TYPE=TDB、REF_SYSTEM=ICRF、REF_PLANE=FRAME、
#   VEC_CORR=NONE（幾何学的、光行差・光路差なし）、OUT_UNITS=KM-S、VEC_TABLE=2。
#   初期値：CENTER='500@0'（太陽系重心）、TLIST=2451545.0（J2000.0 TDB）。
#   照合点：CENTER='500@399'（地球の中心）、TLIST は下の JD（TDB）。
#   天体の ID：太陽 10、水星 199、金星 299、地球 399、月 301、火星 499、
#              木星 599、土星 699、天王星 799、海王星 899（惑星の中心）。
set -euo pipefail

OUT="${1:?usage: horizons_fetch.sh <output-dir>}"
mkdir -p "$OUT"

query() {
  # $1: 天体の ID、$2: 中心、$3: TLIST（JD、カンマ区切り可）、$4: 出力ファイル名
  curl -s -m 120 -G "https://ssd.jpl.nasa.gov/api/horizons.api" \
    --data-urlencode "format=text" \
    --data-urlencode "COMMAND='$1'" \
    --data-urlencode "EPHEM_TYPE='VECTORS'" \
    --data-urlencode "CENTER='$2'" \
    --data-urlencode "TLIST='$3'" \
    --data-urlencode "TLIST_TYPE='JD'" \
    --data-urlencode "TIME_TYPE='TDB'" \
    --data-urlencode "REF_SYSTEM='ICRF'" \
    --data-urlencode "REF_PLANE='FRAME'" \
    --data-urlencode "VEC_CORR='NONE'" \
    --data-urlencode "OUT_UNITS='KM-S'" \
    --data-urlencode "VEC_TABLE='2'" \
    --data-urlencode "CSV_FORMAT='NO'" \
    -o "$OUT/$4"
}

for id in 10 199 299 399 301 499 599 699 799 899; do
  query "$id" '500@0' '2451545.0' "j2000_${id}.txt"
done

# 照合点（2001-01-01 から 2026-12-21 まで、TDB）。
CHECK_JD='2451910.5,2452791.5,2453809.5,2455013.5,2456210.5,2457073.5,2458243.5,2459458.5,2460324.5,2461119.5,2461265.2402083334,2461343.5,2461395.5'
for id in 10 301; do
  query "$id" '500@399' "$CHECK_JD" "geo_${id}.txt"
done
echo "fetched into $OUT"
