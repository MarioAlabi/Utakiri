#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="$ROOT_DIR/AppDir"
OUT_IMAGE="$ROOT_DIR/releases/Utakiri-x86_64.AppImage"
TOOL="${APPIMAGETOOL:-/tmp/appimagetool-x86_64.AppImage}"

if [ ! -x "$TOOL" ]; then
  echo "Descargando appimagetool en $TOOL..."
  curl -fsSL -o "$TOOL" \
    "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
  chmod +x "$TOOL"
fi

cd "$ROOT_DIR"
cargo build --release
mkdir -p "$ROOT_DIR/releases"

rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/usr/bin" "$APP_DIR/usr/lib"

cp "$ROOT_DIR/target/release/utakiri" "$APP_DIR/usr/bin/utakiri"
# Copy ONNX Runtime & WebGPU Dawn shared libraries bundled by ort (dereference symlinks)
find "$ROOT_DIR/target/release" -maxdepth 1 \( -name "libonnxruntime*.so*" -o -name "libwebgpu_dawn.so*" \) -exec cp -L {} "$APP_DIR/usr/lib/" \;

cp "$ROOT_DIR/packaging/utakiri.desktop" "$APP_DIR/utakiri.desktop"
cp "$ROOT_DIR/packaging/utakiri.png" "$APP_DIR/utakiri.png"
cp "$ROOT_DIR/packaging/utakiri.png" "$APP_DIR/.DirIcon"

cat > "$APP_DIR/AppRun" <<'EOF'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "${0}")")"
export LD_LIBRARY_PATH="$HERE/usr/lib:${LD_LIBRARY_PATH:-}"
exec "$HERE/usr/bin/utakiri" "$@"
EOF
chmod +x "$APP_DIR/AppRun"

ARCH=x86_64 "$TOOL" --appimage-extract-and-run "$APP_DIR" "$OUT_IMAGE"
chmod +x "$OUT_IMAGE"
echo "AppImage creado en: $OUT_IMAGE"
