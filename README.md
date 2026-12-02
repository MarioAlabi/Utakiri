# Utakiri (歌切り) · by Malabi

Herramienta ligera en **Rust** con IA local para separar automáticamente las canciones de directos (*singing streams / karaoke VODs*), identificar qué canción está cantando en vivo mediante transcripción de letra + búsqueda inteligente, y exportar clips individuales o un único video con capítulos de YouTube.

## Características principales
- **100% Rust nativo (`eframe`/`egui` + `ort` + `whisper-rs`):** binario ligero, interfaz oscura estilo estudio con soporte para fuentes japonesas y coreanas.
- **Segmentación automática de canto vs. charla:** usa **YAMNet** (ONNX) + refinamiento de bordes con **Silero VAD** (ONNX), división automática de bloques largos y botón **Dividir aquí** en el cabezal del reproductor.
- **Identificación de covers en vivo (multi-idioma):**
  - Transcribe con **Whisper (`whisper.cpp` Vulkan GPU por defecto, compatible con AMD / Intel / NVIDIA, con fallback automático a CPU)** en tiers `Base`, `Small` o `Large-v3-Turbo`, soportando cambio de idioma (**JA / KO / EN / ES** o detección automática).
  - Limpieza automática de conteos/alucinaciones en inglés cuando domina texto japonés/coreano y segunda ventana de refuerzo para desempatar canciones del mismo artista.
  - Aislamiento vocal opcional (**Kim Vocal 2** MDX-Net ONNX) cuando la pista karaoke tapa la voz.
  - Búsqueda de letras en **Genius** + verificación cruzada de letra completa en **LRCLIB** + normalización en **iTunes**, caché local (`repertoire.json`) y refinamiento opcional con **Ollama** local.
- **Vista previa de video integrada:** reproductor ligero con controles de velocidad (`-4x`, `-2x`, `-1x`, `1x`, `2x`, `4x`) y scrub por fotograma.
- **Gestor de modelos integrado:** descarga los modelos directamente dentro de la app hacia el directorio de datos local (`$XDG_DATA_HOME/utakiri/models/` en Linux o `%LOCALAPPDATA%\utakiri\models\` en Windows).
- **Exportación flexible:**
  - Clips de video individuales (`.mp4`/`.mkv`, copia rápida `-c copy` o re-encode preciso) y presets de nombres (`Título - Artista`, `Título - Cover de <Cantante>`, `Personalizado`).
  - Pistas de audio individuales con metadatos (`.m4a`, `.flac`, `.mp3`).
  - Un solo video **Singing Cut** (sin charlas) con capítulos incrustados + archivo de capítulos para YouTube.
- **Interfaz bilingüe:** Español / Inglés.

## Requisitos en runtime
- `ffmpeg`, `ffprobe`, `ffplay` accesibles en `PATH` (en el paquete **Flatpak** ya vienen incluidos dentro del runtime `org.freedesktop.Platform 25.08`).
- `yt-dlp` (opcional, si quieres pegar URLs de YouTube/Twitch directamente).
- Drivers **Vulkan** actualizados (opcional; si no hay GPU Vulkan compatible, Whisper cambia automáticamente a CPU).

## Descargas e instalación (`Releases`)
Las compilaciones listas para instalar se publican en el apartado **[Releases](../../releases)** de GitHub:

- **Linux (AppImage):** descarga `Utakiri-x86_64.AppImage`, dale permisos de ejecución (`chmod +x Utakiri-x86_64.AppImage`) y ejecútalo.
- **Linux (Flatpak):** descarga `Utakiri-x86_64.flatpak` e instálalo con:
  ```bash
  flatpak install --user Utakiri-x86_64.flatpak
  flatpak run io.github.marioalabi.Utakiri
  ```
- **Windows (`Utakiri-x86_64.exe`):** compilado automáticamente mediante GitHub Actions.
  > **Nota:** la versión `.exe` de Windows **no está testeada en Windows** todavía. Requiere tener `ffmpeg.exe`, `ffprobe.exe` y `ffplay.exe` en el `PATH` del sistema (o en la misma carpeta del ejecutable).

## Compilar y empaquetar desde código fuente
```bash
cargo run --release
```

En Linux (Fedora/Ubuntu con `glslc`, `clang-devel` / `libclang-dev` y `flatpak` + SDK `25.08`), los instaladores se generan en `releases/`:
```bash
chmod +x packaging/build_appimage.sh packaging/build_flatpak.sh
./packaging/build_appimage.sh
./packaging/build_flatpak.sh
```
