#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="0.1.3"
RELEASE="1"
RPM_TOP="/tmp/utakiri-rpmbuild"
OUT_RPM="$ROOT_DIR/releases/Utakiri-x86_64.rpm"

cd "$ROOT_DIR"
cargo build --release
mkdir -p "$ROOT_DIR/releases"

rm -rf "$RPM_TOP"
mkdir -p "$RPM_TOP"/{BUILD,BUILDROOT,RPMS,SOURCES,SPECS,SRPMS}

cat > "$RPM_TOP/SPECS/utakiri.spec" <<EOF
%global debug_package %{nil}
%global __requires_exclude ^libwebgpu_dawn\\.so.*$

Name:           utakiri
Version:        ${VERSION}
Release:        ${RELEASE}
Summary:        Local AI singing stream song splitter, lyric identifier, and chapter exporter
License:        MIT
URL:            https://github.com/MarioAlabi/Utakiri
Requires:       /usr/bin/ffmpeg
Requires:       /usr/bin/ffplay
Requires:       /usr/bin/ffprobe
Recommends:     yt-dlp

%description
Utakiri separates songs from live singing streams locally using YAMNet, Silero VAD,
and Whisper (Vulkan/CPU), identifies live covers via Genius, LRCLIB, iTunes, and optional Ollama,
and exports individual clips or a single Singing Cut with YouTube chapters.

%install
rm -rf %{buildroot}
install -Dm755 "${ROOT_DIR}/target/release/utakiri" "%{buildroot}/usr/libexec/utakiri-bin"
mkdir -p "%{buildroot}/usr/lib64/utakiri"
find "${ROOT_DIR}/target/release" -maxdepth 1 \( -name "libonnxruntime*.so*" -o -name "libwebgpu_dawn.so*" \) -exec cp -L {} "%{buildroot}/usr/lib64/utakiri/" \;
mkdir -p "%{buildroot}/usr/bin"
cat > "%{buildroot}/usr/bin/utakiri" <<'WRAPPER'
#!/usr/bin/env bash
export LD_LIBRARY_PATH="/usr/lib64/utakiri:\${LD_LIBRARY_PATH:-}"
exec /usr/libexec/utakiri-bin "\$@"
WRAPPER
chmod 755 "%{buildroot}/usr/bin/utakiri"
install -Dm644 "${ROOT_DIR}/packaging/utakiri.desktop" "%{buildroot}/usr/share/applications/utakiri.desktop"
install -Dm644 "${ROOT_DIR}/packaging/utakiri.png" "%{buildroot}/usr/share/icons/hicolor/512x512/apps/utakiri.png"
install -Dm644 "${ROOT_DIR}/packaging/utakiri-256.png" "%{buildroot}/usr/share/icons/hicolor/256x256/apps/utakiri.png"
install -Dm644 "${ROOT_DIR}/packaging/utakiri-128.png" "%{buildroot}/usr/share/icons/hicolor/128x128/apps/utakiri.png"

%files
/usr/bin/utakiri
/usr/libexec/utakiri-bin
/usr/lib64/utakiri
/usr/share/applications/utakiri.desktop
/usr/share/icons/hicolor/512x512/apps/utakiri.png
/usr/share/icons/hicolor/256x256/apps/utakiri.png
/usr/share/icons/hicolor/128x128/apps/utakiri.png
EOF

rpmbuild -bb --define "_topdir $RPM_TOP" --target x86_64 "$RPM_TOP/SPECS/utakiri.spec"
BUILT_RPM="$(find "$RPM_TOP/RPMS" -name '*.rpm' | head -n 1)"
cp -f "$BUILT_RPM" "$OUT_RPM"
rm -rf "$RPM_TOP"
echo "RPM creado en: $OUT_RPM"
