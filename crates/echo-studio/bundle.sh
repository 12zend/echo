#!/usr/bin/env bash
# macOS アプリ（echo studio.app）を作る。使い方: crates/echo-studio/bundle.sh [出力先ディレクトリ]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/target}"
APP="$OUT/echo studio.app"
cd "$ROOT"
cargo build --release -p echo-studio
mkdir -p "$APP/Contents/MacOS"
cp "${CARGO_TARGET_DIR:-$ROOT/target}/release/echo-studio" "$APP/Contents/MacOS/echo-studio"
cat > "$APP/Contents/Info.plist" <<'P'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>echo studio</string>
<key>CFBundleIdentifier</key><string>local.echo.studio</string>
<key>CFBundleExecutable</key><string>echo-studio</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.1</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
P
codesign --force --sign - "$APP" >/dev/null 2>&1 || true
echo "$APP"
