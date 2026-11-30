#!/bin/zsh
# Builds Neural Cloth Studio.app (release) into ./build/ from the SwiftPM product.
set -euo pipefail
cd "${0:A:h}/.."
swift build -c release ${JOBS:+--jobs=$JOBS} --product NeuralClothStudio
swift build -c release ${JOBS:+--jobs=$JOBS} --product neural-cloth
BIN=$(swift build -c release --show-bin-path)
APP=build/"Neural Cloth Studio.app"
rm -rf "$APP"; mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/NeuralClothStudio" "$APP/Contents/MacOS/Neural Cloth Studio"
cp "$BIN/neural-cloth" build/neural-cloth
cp Sources/NeuralClothStudio/Resources/* docs/BRING_YOUR_OWN_GARMENT.md "$APP/Contents/Resources/"
# UI sound cues (Resources/Sounds/<cue>.caf or .wav); none yet is fine, the cues are then silent.
mkdir -p "$APP/Contents/Resources/Sounds"
sounds=(Resources/Sounds/*.(caf|wav)(N))
(( ${#sounds} )) && cp $sounds "$APP/Contents/Resources/Sounds/"
# Liquid Glass app icon: Icon Composer document -> asset catalog (layered icon) + Finder .icns.
xcrun actool Resources/NeuralClothStudio.icon --compile "$APP/Contents/Resources" --platform macosx \
  --minimum-deployment-target 27.0 --app-icon NeuralClothStudio --target-device mac \
  --output-partial-info-plist build/icon-partial.plist >/dev/null
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Neural Cloth Studio</string>
  <key>CFBundleDisplayName</key><string>Neural Cloth Studio</string>
  <key>CFBundleIdentifier</key><string>io.github.theisegoria.neuralclothstudio</string>
  <key>CFBundleIconName</key><string>NeuralClothStudio</string>
  <key>CFBundleIconFile</key><string>NeuralClothStudio</string>
  <key>CFBundleExecutable</key><string>Neural Cloth Studio</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>27.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
</dict></plist>
PLIST
codesign --force --sign - "$APP" >/dev/null
echo "built $APP and build/neural-cloth"
