#!/usr/bin/env bash
# Construit le paquet .deb et l'AppImage à partir du dossier gelé par PyInstaller.
#   packaging/linux/build_linux.sh <dist/LidarFacades> <version> <dossier_sortie>
set -euo pipefail

SRC=$(realpath "$1")
VERSION=${2#v}
OUT=$(realpath -m "$3")
HERE=$(cd "$(dirname "$0")" && pwd)
ICONS="$HERE/../icons"
ARCH_DEB=amd64
ARCH_AI=x86_64
WORK=$(mktemp -d)
mkdir -p "$OUT"

install_icons() {  # $1 = racine share/
  for s in 16 32 48 64 128 256 512; do
    install -Dm644 "$ICONS/lidar-facades-$s.png" "$1/icons/hicolor/${s}x${s}/apps/lidar-facades.png"
  done
}

# ---------- .deb : /opt/lidar-facades + lanceur + menu ----------
DEB="$WORK/deb"
mkdir -p "$DEB/opt" "$DEB/usr/bin" "$DEB/DEBIAN"
cp -a "$SRC" "$DEB/opt/lidar-facades"
ln -s /opt/lidar-facades/LidarFacades "$DEB/usr/bin/lidar-facades"
install -Dm644 "$HERE/lidar-facades.desktop" "$DEB/usr/share/applications/lidar-facades.desktop"
install -Dm644 "$HERE/lidar-facades.xml" "$DEB/usr/share/mime/packages/lidar-facades.xml"
install_icons "$DEB/usr/share"
SIZE=$(du -sk "$DEB" | cut -f1)
cat > "$DEB/DEBIAN/control" <<CTRL
Package: lidar-facades
Version: $VERSION
Section: graphics
Priority: optional
Architecture: $ARCH_DEB
Installed-Size: $SIZE
Depends: libgl1, libegl1, libxkbcommon-x11-0, libxcb-cursor0, libfontconfig1, libdbus-1-3
Maintainer: Edit-Laz-lab <jeanmarie-prevost@users.noreply.github.com>
Homepage: https://github.com/jeanmarie-prevost/Edit-Laz-lab
Description: Lidar Façades - nuages LAS/LAZ, coupes et digitalisation de façades
 Lecture de nuages LiDAR LAS/LAZ, navigation 3D, coupes horizontales et
 verticales, détection des façades et digitalisation 2D vers DXF et GeoJSON.
CTRL
cat > "$DEB/DEBIAN/postinst" <<'POST'
#!/bin/sh
set -e
command -v update-desktop-database >/dev/null && update-desktop-database -q /usr/share/applications || true
command -v update-mime-database >/dev/null && update-mime-database /usr/share/mime || true
command -v gtk-update-icon-cache >/dev/null && gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
POST
cp "$DEB/DEBIAN/postinst" "$DEB/DEBIAN/postrm"
chmod 755 "$DEB/DEBIAN/postinst" "$DEB/DEBIAN/postrm"
fakeroot dpkg-deb --build -Zxz "$DEB" "$OUT/lidar-facades_${VERSION}_${ARCH_DEB}.deb" 2>/dev/null \
  || dpkg-deb --root-owner-group --build -Zxz "$DEB" "$OUT/lidar-facades_${VERSION}_${ARCH_DEB}.deb"

# ---------- AppImage ----------
APP="$WORK/LidarFacades.AppDir"
mkdir -p "$APP/usr"
cp -a "$SRC" "$APP/usr/lib-lidar-facades"
install -Dm644 "$HERE/lidar-facades.desktop" "$APP/usr/share/applications/lidar-facades.desktop"
install_icons "$APP/usr/share"
cp "$HERE/lidar-facades.desktop" "$APP/lidar-facades.desktop"
cp "$ICONS/lidar-facades-256.png" "$APP/lidar-facades.png"
cp "$ICONS/lidar-facades-256.png" "$APP/.DirIcon"
cat > "$APP/AppRun" <<'RUN'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/lib-lidar-facades/LidarFacades" "$@"
RUN
chmod 755 "$APP/AppRun"
TOOL="$WORK/appimagetool"
curl -fsSL -o "$TOOL" \
  "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
chmod +x "$TOOL"
ARCH=$ARCH_AI APPIMAGE_EXTRACT_AND_RUN=1 "$TOOL" --no-appstream "$APP" \
  "$OUT/LidarFacades-${VERSION}-${ARCH_AI}.AppImage"

rm -rf "$WORK"
ls -lh "$OUT"
