#!/usr/bin/env bash
# macOS アプリ（echo-ide.app）を作る。使い方: crates/echo-ide/bundle.sh [出力先ディレクトリ]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-$ROOT/target}"
APP="$OUT/echo-ide.app"
cd "$ROOT"
cargo build --release -p echo-ide
mkdir -p "$APP/Contents/MacOS"
cp "${CARGO_TARGET_DIR:-$ROOT/target}/release/echo-ide" "$APP/Contents/MacOS/echo-ide"
cat > "$APP/Contents/Info.plist" <<'P'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>echo-ide</string>
<key>CFBundleIdentifier</key><string>local.echo.ide</string>
<key>CFBundleExecutable</key><string>echo-ide</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.1</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
P
codesign --force --sign - "$APP" >/dev/null 2>&1 || true
echo "$APP"
