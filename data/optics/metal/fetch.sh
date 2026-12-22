#!/usr/bin/env bash
# 導体（Au, Ag, Cu）の複素屈折率 n + ik を refractiveindex.info データベースから取得し、CSV に変換する。
#
# 出典: P. B. Johnson and R. W. Christy, "Optical constants of the noble metals",
#       Phys. Rev. B 6, 4370–4379 (1972), DOI 10.1103/PhysRevB.6.4370（室温）
# 取得元: refractiveindex.info database（M. N. Polyanskiy）
#       https://github.com/polyanskiy/refractiveindex.info-database
#       commit e6d15e364f70de1cad8a96a20f75689f2fba8b21 に固定
# ライセンス: CC0 1.0 Universal（パブリックドメイン献辞）。
#       根拠: 各 YAML のヘッダ「copyright and related rights waived via CC0 1.0」、
#       同リポジトリの LICENSE（CC0 1.0 Universal）、https://refractiveindex.info のフッタ。
#
# 出力: Au.csv, Ag.csv, Cu.csv（列: wavelength_um, n, k）。波長は元データのまま µm。
# 読み込み側（echo-optmat::metal）が SI（m）へ変換する。
set -euo pipefail

COMMIT="e6d15e364f70de1cad8a96a20f75689f2fba8b21"
BASE="https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/$COMMIT/database/data/main"

# 取得ファイル: 元の YAML の sha256（上記コミットで検証済み）
EXPECTED_SHA256_Au="9f4bdab6bd49f7c6a1c48b5fb5482c7448caf4b6de39594a34ecd66dcf592774"
EXPECTED_SHA256_Ag="8c79d5e2529e4d3a51e1502b42f2e96e63b3cb49e1036c66b86eb9dbdd0c65a5"
EXPECTED_SHA256_Cu="265ef243207866361daff0544b5d11fe7142bb2ec79681913546d4334f81a009"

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

for metal in Au Ag Cu; do
  yml="$TMPDIR_FETCH/$metal.yml"
  curl --fail --silent --show-error --location --max-time 60 \
    -o "$yml" "$BASE/$metal/nk/Johnson.yml"

  expected_var="EXPECTED_SHA256_$metal"
  expected="${!expected_var}"
  actual="$(sha256_of "$yml")"
  echo "$metal sha256: $actual"
  if [ "$actual" != "$expected" ]; then
    echo "error: sha256 mismatch for $metal (expected $expected)" >&2
    exit 1
  fi

  # DATA ブロックの「波長(µm) n k」の行だけを抜き出す。
  out="$HERE/$metal.csv"
  {
    echo "wavelength_um,n,k"
    awk '/^[[:space:]]+[0-9.eE+-]+[[:space:]]+[0-9.eE+-]+[[:space:]]+[0-9.eE+-]+[[:space:]]*$/ {
           printf "%s,%s,%s\n", $1, $2, $3
         }' "$yml"
  } > "$out"
  echo "wrote $out ($(($(wc -l < "$out") - 1)) rows)"
done
