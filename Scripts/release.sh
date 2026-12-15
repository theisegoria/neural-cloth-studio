#!/bin/zsh
# Release Neural Cloth Studio through Xcode: archive the "Neural Cloth Studio" scheme, export a Developer ID
# build that Xcode uploads for notarization with the Apple ID signed in to Xcode (Settings > Accounts), then
# export the notarized, stapled app (the neural-cloth CLI is inside it, Contents/MacOS/neural-cloth) and
# package it in a DMG with the samples, plus a SHA-256 file. Signing is automatic for team Q73Q75XA2B;
# no certificate name or notary credentials appear here.
#   Scripts/release.sh [--signed-only]
# --signed-only exports the Developer ID build locally without notarization (first launch: System Settings > Privacy & Security > Open Anyway).
set -euo pipefail
cd "${0:A:h}/.."
TEAM=Q73Q75XA2B
SIGNED_ONLY=0; [[ "${1:-}" == "--signed-only" ]] && SIGNED_ONLY=1
DESTINATION_KIND=upload; (( SIGNED_ONLY )) && DESTINATION_KIND=export
VERSION=$(sed -nE 's/^ *MARKETING_VERSION: *([0-9.]+).*/\1/p' project.yml | head -1)
OUT=build/release; STAGE="$OUT/stage"; NAME="NeuralClothStudio-$VERSION-macOS"
ARCHIVE="$OUT/Neural Cloth Studio.xcarchive"
# Exercise both SwiftPM test targets, including the Metal tests, before submitting anything.
[[ $(df -Pk . | awk 'END { print $4 }') -ge 39062500 ]] || { echo "Release requires 40 GB free." >&2; exit 1; }
mkdir -p build
swift build --product neural-cloth
swift test --no-parallel >build/cloth-release-tests.log 2>&1 || { tail -40 build/cloth-release-tests.log; exit 1; }
grep -Eq 'Test run with [1-9][0-9]* tests .*passed' build/cloth-release-tests.log || { echo "Missing Swift Testing results." >&2; exit 1; }
# The developer-only timing benchmark requires a separately supplied project.
if grep -E '(Test|Suite) .* skipped' build/cloth-release-tests.log | grep -vF 'trainingInputTiming' >/dev/null; then
  echo "Review skipped release tests in build/cloth-release-tests.log" >&2
  exit 1
fi
if [[ -e "$OUT" ]]; then
  OUT="$(mktemp -d build/release.XXXXXXXX)"
  STAGE="$OUT/stage"
  ARCHIVE="$OUT/Neural Cloth Studio.xcarchive"
fi
mkdir -p "$STAGE"

xcodegen generate --quiet
xcodebuild -project "Neural Cloth Studio.xcodeproj" -scheme "Neural Cloth Studio" -configuration Release \
  -derivedDataPath build/ReleaseDerivedData -destination 'generic/platform=macOS' \
  -archivePath "$ARCHIVE" -allowProvisioningUpdates archive > "$OUT/archive.log" 2>&1 \
  || { tail -40 "$OUT/archive.log"; exit 1; }

cat > "$OUT/ExportOptions.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>method</key><string>developer-id</string>
  <key>destination</key><string>$DESTINATION_KIND</string>
  <key>signingStyle</key><string>automatic</string>
  <key>teamID</key><string>$TEAM</string>
</dict></plist>
PLIST
xcodebuild -exportArchive -archivePath "$ARCHIVE" -exportOptionsPlist "$OUT/ExportOptions.plist" \
  -exportPath "$OUT/upload" -allowProvisioningUpdates > "$OUT/export-upload.log" 2>&1 \
  || { tail -40 "$OUT/export-upload.log"; exit 1; }
if (( SIGNED_ONLY )); then
APP="$OUT/upload/Neural Cloth Studio.app"
else
echo "Uploaded for notarization; waiting for Apple."
for attempt in {1..90}; do
  xcodebuild -exportNotarizedApp -archivePath "$ARCHIVE" -exportPath "$OUT/notarized" > "$OUT/export-notarized.log" 2>&1 && break
  (( attempt == 90 )) && { tail -40 "$OUT/export-notarized.log"; print -u2 "Notarization did not finish in 45 minutes."; exit 1; }
  sleep 30
done
APP="$OUT/notarized/Neural Cloth Studio.app"
fi

for target in "$APP" "$APP/Contents/MacOS/neural-cloth"; do
  codesign --verify --strict --verbose=2 "$target"
  details=$(codesign -dv --verbose=4 "$target" 2>&1)
  [[ "$details" == *"(runtime)"* ]] || { echo "no hardened runtime: $target" >&2; exit 1; }
  [[ "$details" == *"Authority=Developer ID Application"* ]] || { echo "not Developer ID signed: $target" >&2; exit 1; }
done
if (( ! SIGNED_ONLY )); then
xcrun stapler validate "$APP"
spctl --assess --type execute --verbose=4 "$APP" 2>&1 | grep -q 'Notarized Developer ID' \
  || { echo "Gatekeeper does not accept the app as notarized" >&2; exit 1; }
fi
[[ $(lipo -archs "$APP/Contents/MacOS/Neural Cloth Studio") == arm64 ]]
"$APP/Contents/MacOS/neural-cloth" --help > /dev/null 2>&1 || "$APP/Contents/MacOS/neural-cloth" > /dev/null 2>&1 || true

ditto "$APP" "$STAGE/Neural Cloth Studio.app"
mkdir -p "$STAGE/Samples"
cp Samples/Shirt.glb Samples/make_sample_shirt.py "$STAGE/Samples/"
cp LICENSE "$STAGE/LICENSE.txt"
cp NOTICE "$STAGE/NOTICE.txt"
(( SIGNED_ONLY )) && cat > "$STAGE/First Launch.txt" <<'TXT'
This build is signed with a Developer ID but not notarized, so macOS blocks the first launch: open the app once, then choose System Settings > Privacy & Security > Open Anyway (one time only).
TXT
cat > "$STAGE/Command Line Tool.txt" <<'TXT'
The neural-cloth command-line tool is inside the app, signed with it:

  /Applications/Neural Cloth Studio.app/Contents/MacOS/neural-cloth

To call it as `neural-cloth`, link it onto your PATH once:

  ln -s "/Applications/Neural Cloth Studio.app/Contents/MacOS/neural-cloth" /usr/local/bin/neural-cloth
TXT
ln -s /Applications "$STAGE/Applications"
hdiutil create -volname "Neural Cloth Studio $VERSION" -srcfolder "$STAGE" -format UDZO -ov "$OUT/$NAME.dmg" > /dev/null
(cd "$OUT" && shasum -a 256 "$NAME.dmg" > "$NAME.dmg.sha256")
rm -rf "$STAGE"
echo "built $OUT/$NAME.dmg (Developer ID, $( (( SIGNED_ONLY )) && echo "signed only, not notarized" || echo "notarized and stapled app"))"
