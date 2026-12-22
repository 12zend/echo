#!/usr/bin/env bash
# 水（液体）と氷の複素屈折率 n + ik を refractiveindex.info データベースから取得し、CSV に変換する。
#
# 液体水: Segelstein (1981) の学位論文 "The complex refractive index of water"（25 °C, 298 K）。
#   Hale & Querry (1973) の続きとして拡張されたデータ。本リポジトリでは k（吸収）だけを使う。
#   屈折率は IAPWS R9-97（water_r97.toml）を使う。CSV の n 列は参考として残す。
# 氷: Warren & Brandt (2008), J. Geophys. Res. 113, D14220, doi:10.1029/2007JD009744（266.15 K）。
#   n と k の両方を使う。
#
# 取得元: refractiveindex.info database（M. N. Polyanskiy）
#   https://github.com/polyanskiy/refractiveindex.info-database
#   commit e6d15e364f70de1cad8a96a20f75689f2fba8b21 に固定（金属と同じ版）
# ライセンス: CC0 1.0 Universal（パブリックドメイン献辞）。
#   根拠: 各 YAML のヘッダ "copyright and related rights waived via CC0 1.0"、
#   同リポジトリの LICENSE（CC0 1.0 Universal）、https://refractiveindex.info のフッタ。
#   Warren-2008 の元データ（Warren & Brandt）の利用条件は、取得元の YAML と
#   atmos.washington.edu のページに明記が無い。README を参照。
#
# 加工: 波長 0.2〜3 µm の行だけを残す（元データは 10 m 程度まで入る。可視域と近赤外を含む範囲）。
#   値の丸めはしない。波長は元データのまま µm。
#
# 出力: water_segelstein.csv, ice_warren2008.csv（列: wavelength_um, n, k）。
set -euo pipefail

COMMIT="e6d15e364f70de1cad8a96a20f75689f2fba8b21"
BASE="https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/$COMMIT/database/data/main/H2O/nk"

# 取得ファイルの sha256（上記コミットで検証済み）
EXPECTED_SHA256_Segelstein="27005e9b485366a02dde84e467a972595e0a4a98db36951ddcfeaf38dd9011b2"
EXPECTED_SHA256_Warren="a8577eaa1fabb9245957397344ce23efb20dd4c57cd7f442710d2d2373e0bbd6"

LAMBDA_MIN_UM="0.2"
LAMBDA_MAX_UM="3.0"

HERE="$(cd "$(dirname "$0")" && pwd)"
TMPDIR_FETCH="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_FETCH"' EXIT

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

# fetch_one <remote-name> <expected-sha-var> <out-name> <header-comment> <temperature-line>
fetch_one() {
  local remote="$1" expected_var="$2" out_name="$3" note="$4" temp_line="$5"
  local yml="$TMPDIR_FETCH/$remote.yml"
  curl --fail --silent --show-error --location --max-time 60 \
    -o "$yml" "$BASE/$remote.yml"

  local expected="${!expected_var}"
  local actual
  actual="$(sha256_of "$yml")"
  echo "$remote sha256: $actual"
  if [ "$actual" != "$expected" ]; then
    echo "error: sha256 mismatch for $remote (expected $expected)" >&2
    exit 1
  fi

  # DATA ブロックの「波長(µm) n k」の行だけを抜き出し、0.2〜3 µm に絞る。
  local out="$HERE/$out_name"
  {
    echo "# source: $note"
    echo "# remote: $remote.yml at commit $COMMIT, sha256 $actual"
    echo "# $temp_line"
    echo "# range kept: ${LAMBDA_MIN_UM}-${LAMBDA_MAX_UM} um (from the full table)"
    echo "wavelength_um,n,k"
    awk -v lo="$LAMBDA_MIN_UM" -v hi="$LAMBDA_MAX_UM" '
      /^[[:space:]]+[0-9.eE+-]+[[:space:]]+[0-9.eE+-]+[[:space:]]+[0-9.eE+-]+[[:space:]]*$/ {
        if ($1 + 0 >= lo + 0 && $1 + 0 <= hi + 0) printf "%s,%s,%s\n", $1, $2, $3
      }' "$yml"
  } > "$out"
  echo "wrote $out ($(($(wc -l < "$out") - 5)) rows)"
}

fetch_one "Segelstein" "EXPECTED_SHA256_Segelstein" "water_segelstein.csv" \
  "Segelstein (1981), liquid water; refractiveindex.info H2O/Segelstein (CC0 1.0)" \
  "temperature: 298 K (CONDITIONS of the YAML)"

fetch_one "Warren-2008" "EXPECTED_SHA256_Warren" "ice_warren2008.csv" \
  "Warren & Brandt (2008), ice Ih; refractiveindex.info H2O/Warren-2008 (CC0 1.0)" \
  "temperature: 266.15 K (CONDITIONS of the YAML)"
