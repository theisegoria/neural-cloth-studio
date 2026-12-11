#!/bin/zsh
# Builds Neural Cloth Studio.app (release) into ./build/ from the SwiftPM product.
set -euo pipefail
cd "${0:A:h}/.."
swift build -c release ${JOBS:+--jobs=$JOBS} --product NeuralClothStudio
swift build -c release ${JOBS:+--jobs=$JOBS} --product neural-cloth
BIN=$(swift build -c release --show-bin-path)
VERSION=$(awk '/^[[:space:]]*MARKETING_VERSION:[[:space:]]/ { print $2; exit }' project.yml)
[[ -n "$VERSION" ]] || { print -u2 "No MARKETING_VERSION in project.yml"; exit 1; }
APP=build/"Neural Cloth Studio.app"
rm -rf "$APP"; mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/NeuralClothStudio" "$APP/Contents/MacOS/Neural Cloth Studio"
cp "$BIN/neural-cloth" build/neural-cloth
RESOURCES="$APP/Contents/Resources"
for resource in Sources/NeuralClothStudio/Resources/*; do
  [[ "$resource" == *.xcstrings ]] || cp -R "$resource" "$RESOURCES/"
done
xcrun xcstringstool compile Sources/NeuralClothStudio/Resources/Localizable.xcstrings --output-directory "$RESOURCES"
cp docs/BRING_YOUR_OWN_GARMENT.md "$RESOURCES/"
# UI sound cues (Resources/Sounds/<cue>.caf or .wav); none yet is fine, the cues are then silent.
mkdir -p "$APP/Contents/Resources/Sounds"
sounds=(Resources/Sounds/*.(caf|wav)(N))
(( ${#sounds} )) && cp $sounds "$APP/Contents/Resources/Sounds/"
# Liquid Glass app icon: Icon Composer document -> asset catalog (layered icon) + Finder .icns.
xcrun actool Resources/NeuralClothStudio.icon --compile "$APP/Contents/Resources" --platform macosx \
  --minimum-deployment-target 27.0 --app-icon NeuralClothStudio --target-device mac \
  --output-partial-info-plist build/icon-partial.plist >/dev/null
# XcodeGen keeps these document and type declarations in sync with project.yml.
PLIST="$APP/Contents/Info.plist"
cp Support/Info.plist "$PLIST"
plutil -replace CFBundleDevelopmentRegion -string en "$PLIST"
plutil -replace CFBundleExecutable -string "Neural Cloth Studio" "$PLIST"
plutil -replace CFBundleIdentifier -string io.github.theisegoria.neuralclothstudio "$PLIST"
plutil -replace CFBundleName -string "Neural Cloth Studio" "$PLIST"
plutil -replace CFBundleShortVersionString -string "$VERSION" "$PLIST"
plutil -replace CFBundleVersion -string 1 "$PLIST"
plutil -replace CFBundleIconName -string NeuralClothStudio "$PLIST"
plutil -replace CFBundleIconFile -string NeuralClothStudio "$PLIST"
plutil -replace LSMinimumSystemVersion -string 27.0 "$PLIST"
codesign --force --sign - "$APP" >/dev/null
echo "built $APP and build/neural-cloth"
