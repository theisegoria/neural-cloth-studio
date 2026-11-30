#!/bin/zsh
# Builds a release of Neural Cloth Studio: the app and the neural-cloth CLI, signed with a
# Developer ID and the hardened runtime, in a DMG with the samples, plus a SHA-256 file.
#   Scripts/release.sh "Developer ID Application: Your Name (TEAMID)" [--notary-profile NAME]
# With --notary-profile (a `xcrun notarytool store-credentials` profile) the DMG is notarized
# and stapled; without it the build is signed only and opens with right-click > Open.
set -euo pipefail
cd "${0:A:h}/.."
IDENTITY="${1:?usage: Scripts/release.sh \"Developer ID Application: NAME (TEAMID)\" [--notary-profile NAME]}"
PROFILE=""; [[ "${2:-}" == "--notary-profile" ]] && PROFILE="${3:?profile name}"
TEAM=$(print -r -- "$IDENTITY" | sed -nE 's/.*\(([A-Z0-9]{10})\)$/\1/p')
VERSION=$(sed -nE 's/^ *MARKETING_VERSION: *([0-9.]+).*/\1/p' project.yml | head -1)
OUT=build/release; STAGE="$OUT/stage"; NAME="NeuralClothStudio-$VERSION-macOS"
rm -rf "$OUT"; mkdir -p "$STAGE"

xcodegen generate --quiet
xcodebuild -project "Neural Cloth Studio.xcodeproj" -scheme "Neural Cloth Studio" -configuration Release \
  -derivedDataPath build/ReleaseDerivedData -destination 'generic/platform=macOS' \
  CODE_SIGN_IDENTITY="$IDENTITY" DEVELOPMENT_TEAM="$TEAM" OTHER_CODE_SIGN_FLAGS=--timestamp build > "$OUT/build.log" 2>&1 \
  || { tail -40 "$OUT/build.log"; exit 1; }
PRODUCTS=build/ReleaseDerivedData/Build/Products/Release
ditto "$PRODUCTS/Neural Cloth Studio.app" "$STAGE/Neural Cloth Studio.app"
mkdir -p "$STAGE/Command Line Tool" "$STAGE/Samples"
ditto "$PRODUCTS/neural-cloth" "$STAGE/Command Line Tool/neural-cloth"
cp Samples/Shirt.glb Samples/make_sample_shirt.py "$STAGE/Samples/"
cp LICENSE "$STAGE/LICENSE.txt"
cp NOTICE "$STAGE/NOTICE.txt"
ln -s /Applications "$STAGE/Applications"

for target in "$STAGE/Neural Cloth Studio.app" "$STAGE/Command Line Tool/neural-cloth"; do
  codesign --verify --strict --verbose=2 "$target"
  details=$(codesign -dv --verbose=4 "$target" 2>&1)
  [[ "$details" == *"(runtime)"* ]] || { echo "no hardened runtime: $target" >&2; exit 1; }
  [[ "$details" == *"Authority=Developer ID Application"* ]] || { echo "not Developer ID signed: $target" >&2; exit 1; }
done
[[ $(lipo -archs "$STAGE/Neural Cloth Studio.app/Contents/MacOS/Neural Cloth Studio") == arm64 ]]

hdiutil create -volname "Neural Cloth Studio $VERSION" -srcfolder "$STAGE" -format UDZO -ov "$OUT/$NAME.dmg" > /dev/null
codesign --timestamp --sign "$IDENTITY" "$OUT/$NAME.dmg"
if [[ -n "$PROFILE" ]]; then
  xcrun notarytool submit "$OUT/$NAME.dmg" --keychain-profile "$PROFILE" --wait
  xcrun stapler staple "$OUT/$NAME.dmg"
fi
(cd "$OUT" && shasum -a 256 "$NAME.dmg" > "$NAME.dmg.sha256")
rm -rf "$STAGE"
echo "built $OUT/$NAME.dmg ($([[ -n "$PROFILE" ]] && echo notarized || echo "signed, not notarized"))"
