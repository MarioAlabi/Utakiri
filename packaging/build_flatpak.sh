#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_ID="io.github.marioalabi.Utakiri"
RUNTIME_VER="25.08"
BUILD_DIR="$ROOT_DIR/flatpak-build"
REPO_DIR="$ROOT_DIR/flatpak-repo"
OUT_BUNDLE="$ROOT_DIR/releases/Utakiri-x86_64.flatpak"

cd "$ROOT_DIR"
cargo build --release
mkdir -p "$ROOT_DIR/releases"

rm -rf "$BUILD_DIR" "$REPO_DIR"
flatpak build-init "$BUILD_DIR" "$APP_ID" org.freedesktop.Sdk org.freedesktop.Platform "$RUNTIME_VER"

install -Dm755 "$ROOT_DIR/target/release/utakiri" "$BUILD_DIR/files/bin/utakiri-bin"
mkdir -p "$BUILD_DIR/files/lib"
find "$ROOT_DIR/target/release" -maxdepth 1 \( -name "libonnxruntime*.so*" -o -name "libwebgpu_dawn.so*" \) -exec cp -L {} "$BUILD_DIR/files/lib/" \;

cat > "$BUILD_DIR/files/bin/utakiri" <<'EOF'
#!/usr/bin/env bash
export LD_LIBRARY_PATH="/app/lib:${LD_LIBRARY_PATH:-}"
exec /app/bin/utakiri-bin "$@"
EOF
chmod +x "$BUILD_DIR/files/bin/utakiri"

install -Dm644 "$ROOT_DIR/packaging/utakiri.desktop" "$BUILD_DIR/files/share/applications/${APP_ID}.desktop"
install -Dm644 "$ROOT_DIR/packaging/utakiri.png" "$BUILD_DIR/files/share/icons/hicolor/512x512/apps/${APP_ID}.png"
install -Dm644 "$ROOT_DIR/packaging/utakiri-256.png" "$BUILD_DIR/files/share/icons/hicolor/256x256/apps/${APP_ID}.png"
install -Dm644 "$ROOT_DIR/packaging/utakiri-128.png" "$BUILD_DIR/files/share/icons/hicolor/128x128/apps/${APP_ID}.png"

sed -i "s/^Icon=.*/Icon=${APP_ID}/" "$BUILD_DIR/files/share/applications/${APP_ID}.desktop"
sed -i "s/^Exec=.*/Exec=utakiri/" "$BUILD_DIR/files/share/applications/${APP_ID}.desktop"

flatpak build-finish "$BUILD_DIR" \
  --command=utakiri \
  --share=ipc \
  --share=network \
  --socket=x11 \
  --socket=wayland \
  --socket=pulseaudio \
  --talk-name=org.freedesktop.secrets \
  --device=dri \
  --filesystem=home \
  --filesystem=xdg-videos \
  --filesystem=xdg-download \
  --filesystem=xdg-music

flatpak build-export "$REPO_DIR" "$BUILD_DIR"
flatpak build-bundle "$REPO_DIR" "$OUT_BUNDLE" "$APP_ID"

rm -rf "$BUILD_DIR" "$REPO_DIR"
echo "Flatpak bundle creado en: $OUT_BUNDLE"
