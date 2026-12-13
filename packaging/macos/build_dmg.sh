#!/usr/bin/env bash
# Crée l'image disque .dmg (glisser l'app dans Applications).
#   packaging/macos/build_dmg.sh "<dist/Lidar Façades.app>" <version> <dossier_sortie>
set -euo pipefail
APP=$1
VERSION=${2#v}
OUT=$3
ARCH=$(uname -m)
mkdir -p "$OUT"
STAGE=$(mktemp -d)
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
# Signature ad hoc : évite le message « application endommagée » sur Apple Silicon.
codesign --force --deep --sign - "$STAGE/$(basename "$APP")"
hdiutil create -volname "Lidar Façades" -srcfolder "$STAGE" -ov -format UDZO \
  "$OUT/LidarFacades-${VERSION}-macOS-${ARCH}.dmg"
rm -rf "$STAGE"
ls -lh "$OUT"
