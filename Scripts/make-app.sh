#!/bin/zsh
# Builds Neural Cloth Studio.app (release) into ./build/ from the SwiftPM product.
set -euo pipefail
cd "${0:A:h}/.."
swift build -c release --product NeuralClothStudio
swift build -c release --product neural-cloth
BIN=$(swift build -c release --show-bin-path)
APP=build/"Neural Cloth Studio.app"
rm -rf "$APP"; mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/NeuralClothStudio" "$APP/Contents/MacOS/Neural Cloth Studio"
cp "$BIN/neural-cloth" build/neural-cloth
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Neural Cloth Studio</string>
  <key>CFBundleDisplayName</key><string>Neural Cloth Studio</string>
  <key>CFBundleIdentifier</key><string>io.github.neuralclothstudio</string>
  <key>CFBundleExecutable</key><string>Neural Cloth Studio</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>27.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
</dict></plist>
PLIST
codesign --force --sign - "$APP" >/dev/null
echo "built $APP and build/neural-cloth"
