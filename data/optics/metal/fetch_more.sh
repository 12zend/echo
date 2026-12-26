#!/usr/bin/env bash
# 鉄・チタン・クロム・アルミニウム・水銀と、金属の上にできる酸化膜の複素屈折率 n + ik を
# refractiveindex.info データベース（CC0 1.0）から取得し、CSV に変換する。
#
# 出典:
#   Fe, Ti, Cr: P. B. Johnson and R. W. Christy, Phys. Rev. B 9, 5056–5070 (1974), DOI 10.1103/PhysRevB.9.5056
#   Al:         A. D. Rakić, Appl. Opt. 34, 4755–4767 (1995), DOI 10.1364/AO.34.004755
#   Hg:         T. Inagaki, E. T. Arakawa, M. W. Williams, Phys. Rev. B 23, 5246–5262 (1981), DOI 10.1103/PhysRevB.23.5246
#   Fe2O3:      M. R. Querry, Contractor Report CRDC-CR-85034 (1985)、赤鉄鉱の常光線
#   TiO2:       T. Siefke et al., Adv. Opt. Mater. 4, 1780–1786 (2016), DOI 10.1002/adom.201600250、非晶質の薄膜
# コミットとライセンスの根拠は fetch.sh と同じ。
#
# 出力: <名前>.csv（列: wavelength_um, n, k）。可視域の前後だけを残す（0.3–1.0 µm）。
set -euo pipefail
COMMIT="e6d15e364f70de1cad8a96a20f75689f2fba8b21"
BASE="https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/$COMMIT/database/data/main"
HERE="$(cd "$(dirname "$0")" && pwd)"
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

while read -r name path sha; do
  curl -fsSL --max-time 60 -o "$T/$name.yml" "$BASE/$path.yml"
  actual="$(shasum -a 256 "$T/$name.yml" | awk '{print $1}')"
  if [ "$actual" != "$sha" ]; then
    echo "error: sha256 mismatch for $name: $actual (expected $sha)" >&2
    exit 1
  fi
  {
    echo "wavelength_um,n,k"
    awk 'NF == 3 && $1 ~ /^[0-9.eE+-]+$/ && $2 ~ /^[0-9.eE+-]+$/ && $1 >= 0.3 && $1 <= 1.0 {
           printf "%s,%s,%s\n", $1, $2, $3 }' "$T/$name.yml"
  } > "$HERE/$name.csv"
  echo "wrote $name.csv ($(($(wc -l < "$HERE/$name.csv") - 1)) rows)"
done <<'LIST'
Fe Fe/nk/Johnson 8d774beaac808662370242790c18b9998a9856ba850d9f35c45f6db3da31a7cd
Ti Ti/nk/Johnson 99f8599b60e1dcd056ac6c18cd0c7fb401fd8218bfeaeba2be8c250580305328
Cr Cr/nk/Johnson 756f5c6be6c19c46dc3fb1580db069aafef1bb3b914293e141d7fc4b738ee5e4
Al Al/nk/Rakic e93b31fe821551836e5b000949c67c633b8a1ca1f2c5549f4db0f1c03b24844d
Hg Hg/nk/Inagaki be585b9a15d93bc5b94ceb363ceb6540099c7a37ac5a51ac6b3e9c0c6cbb2c54
Fe2O3 Fe2O3/nk/Querry-o 6952dc0d38a812d3b8d2cd200c8ab69096d8a25c05becc543a6603e3310bace7
TiO2 TiO2/nk/Siefke 9b03947949e54cd98f58a989bd031a5fddb1a36a9d9f7fd64d5ff2bd68c2885c
LIST
