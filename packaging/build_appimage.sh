#!/usr/bin/env bash
set -euo pipefail

VERSION="${VERSION:-1.0.0}"
mkdir -p release_out
rm -rf AppDir
mkdir -p AppDir/usr/bin

cp -a dist/RingtoneHapticGenerator/. AppDir/usr/bin/
cp assets/icon.png AppDir/ringtone-haptic-generator.png

cat << 'EOF' > AppDir/ringtone-haptic-generator.desktop
[Desktop Entry]
Name=Ringtone Haptic Generator
Comment=Generate Android LRA Haptic Ringtones
Exec=RingtoneHapticGenerator
Icon=ringtone-haptic-generator
Terminal=false
Type=Application
Categories=AudioVideo;Audio;
EOF

cat << 'EOF' > AppDir/AppRun
#!/bin/sh
HERE="$(dirname "$(readlink -f "${0}")")"
exec "${HERE}/usr/bin/RingtoneHapticGenerator" "$@"
EOF
chmod +x AppDir/AppRun

curl -fSL -o appimagetool.AppImage \
  "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
chmod +x appimagetool.AppImage

APPIMAGE_EXTRACT_AND_RUN=1 ARCH=x86_64 ./appimagetool.AppImage \
  AppDir "release_out/RingtoneHapticGenerator-${VERSION}-x86_64.AppImage"