#!/usr/bin/env bash
# Fetch the L6 reference photographs into target/reference_photos/ and verify SHA-256.
# The photographs themselves are NOT committed. Each entry's licence and page were checked
# by hand; the evidence is in data/reference_photos/<id>.toml.
#
# Usage: data/reference_photos/fetch.sh [dest_dir]
# Terms: PH-30-015

set -euo pipefail

DEST="${1:-target/reference_photos}"
mkdir -p "$DEST"
UA="reference-fetch/0.1 (generic client)"

# id|file name|source URL|SHA-256
ENTRIES=(
  "earth_apollo17|earth_apollo17_3000.jpg|https://upload.wikimedia.org/wikipedia/commons/9/97/The_Earth_seen_from_Apollo_17.jpg|51049ed4e34514880bfbe39d34e2dd2c56e31f55919e7f4f0b34ef1698cb9f50"
  "earth_bluemarble2002|earth_bluemarble2002_1280.jpg|https://upload.wikimedia.org/wikipedia/commons/thumb/5/51/Blue_Marble_2002.jpg/1280px-Blue_Marble_2002.jpg|ed48d6b8214261080a24d2760200dfe3cac60fb5b25e09de54fa1362e3265419"
  "moon_eso_crescent|moon_crescent_earthshine_eso.jpg|https://upload.wikimedia.org/wikipedia/commons/4/48/The_crescent_Moon_and_earthshine.jpg|4c45047e461315378a6238122adcfc20b70ac56034178160edc292e9d1242646"
  "moon_taiwan_earthshine|moon_earthshine_taiwan.jpg|https://upload.wikimedia.org/wikipedia/commons/d/dc/Earthshine_Moon.jpg|256881fbf8fc6fdb6415553b329363c30d9744577d0658b709c7babbfba39477"
  "sky_sunset_patil|sky_sunset_patil.jpg|https://pd.w.org/2025/02/94667bc2df7b6c250.12132884.jpg|6901ad63a7f0fb5aca440bb46fa957d08d27c87e203c5b2ec1a5cb6f4fea6d51"
  "sky_blue_aryal|sky_blue_aryal.jpeg|https://pd.w.org/2026/01/77569607627a4c4d2.11531001-rotated.jpeg|1c88c910b789b81a105cd2555f3d27628ecad0ba27590d70913d2c6b56cb8499"
  "glass_hollos_20201128|glass_sun_hollos_20201128.jpg|https://exstrom.com/doc/image/mpod/20201128_1.jpg|3031303d081f1b44ffa619207b27e6438d7b6326cdb2eb005a65e51d99de13fe"
  "glass_hollos_20201130|glass_sun_hollos_20201130.jpg|https://exstrom.com/doc/image/mpod/20201130_1.jpg|9e9cc2b87f66592fded16d4c6d0b24a2503f39644954561514604434d28a29f7"
  "moon_fullmoon_revera|fullmoon_revera.jpg|https://upload.wikimedia.org/wikipedia/commons/e/e1/FullMoon2010.jpg|c68a2ddc380e437bf54982a8bd178f3076b0f509d204c79829b04dfc73f1f90e"
)

for entry in "${ENTRIES[@]}"; do
  IFS='|' read -r id name url sha <<< "$entry"
  path="$DEST/$name"
  if [[ ! -f "$path" ]]; then
    curl -sSL -A "$UA" -o "$path" "$url"
  fi
  got=$(shasum -a 256 "$path" | awk '{print $1}')
  if [[ "$got" != "$sha" ]]; then
    echo "SHA-256 mismatch for $id ($name): got $got" >&2
    rm -f "$path"
    exit 1
  fi
  echo "ok $id $name"
done
