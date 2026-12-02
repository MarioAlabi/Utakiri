# Utakiri CLI — Automatización para Scripts e IA (`v0.1.1`)

`utakiri cli` permite ejecutar todo el motor de **Utakiri** sin ventana gráfica (detección YAMNet + Silero VAD, transcripción Whisper Vulkan/CPU, identificación Genius/LRCLIB/iTunes/Ollama y exportación con FFmpeg).

Está pensado para dos usos principales:
1. **Scripts desatendidos (Bash/cron):** descargar/procesar un directo entero y generar clips o *Singing Cut* de golpe.
2. **Automatización asistida por IA (agentes CLI):** separar el análisis en un JSON (`analyze`), revisar o corregir títulos/bloques silenciados con el agente, y exportar después sin re-transcribir (`export`).

---

## Convenciones clave para automatización
- **Separación `stdout` / `stderr`:** el progreso (`[detect ...]`, `[identify ...]`, `[export ...]`) siempre va a **`stderr`**. Cuando pasas `--json`, **`stdout` contiene exclusivamente JSON válido**, listo para tuberías (`jq`) o lectura directa de agentes.
- **Códigos de salida:**
  - `0`: Éxito.
  - `1`: Error de ejecución (archivo inexistente, falta modelo, error de `ffmpeg` / `yt-dlp` / red).
  - `2`: Argumentos inválidos o faltantes.
- **Flatpak:** si instalaste Utakiri por Flatpak, antepón `flatpak run io.github.marioalabi.Utakiri`:
  ```bash
  flatpak run io.github.marioalabi.Utakiri cli analyze /ruta/directo.mp4 --manifest scan.json
  ```

---

## Comandos

### 1. `utakiri cli models` — Comprobar o descargar modelos
```bash
# Listar modelos instalados (humano o JSON)
utakiri cli models list
utakiri cli models list --json

# Descargar el set recomendado (yamnet + silero-vad + whisper-small)
utakiri cli models download recommended

# Descargar un modelo específico (base | small | large-v3-turbo | yamnet | silero-vad | kim-vocal-2)
utakiri cli models download whisper-large-v3-turbo
```

---

### 2. `utakiri cli analyze` — Detectar e identificar canciones hacia un JSON
Analiza un archivo local o una URL de YouTube/Twitch (`yt-dlp`), detecta bloques musicales y los identifica con Whisper + Genius/LRCLIB/iTunes.

```bash
utakiri cli analyze "https://www.twitch.tv/videos/123456789" \
  --model large-v3-turbo \
  --lang auto \
  --manifest scan.json
```

Si quieres capturar el JSON directo por `stdout` para un script/IA:
```bash
utakiri cli analyze directo.mp4 --json --quiet > scan.json
```

O solo detectar timestamps sin correr Whisper (`--detect-only`):
```bash
utakiri cli analyze directo.mp4 --detect-only --manifest bloques.json
```

#### Flags de detección e identificación (`analyze` y `run`)
| Flag | Descripción | Valor por defecto |
|---|---|---|
| `--manifest <PATH>` | Guarda el manifiesto JSON en disco | *(opcional)* |
| `--detect-only` | Solo segmenta (YAMNet/VAD), sin Whisper ni búsqueda online | `false` |
| `--model <TIER>` | `base`, `small` o `large-v3-turbo` | según `settings.json` (`small`) |
| `--lang <CODE>` | `auto`, `ja`, `ko`, `en` o `es` | `auto` |
| `--threshold <FLOAT>` | Umbral de música `0.05..0.95` | `0.35` |
| `--min-secs <SECS>` | Duración mínima por canción | `45` |
| `--max-gap <SECS>` | Pausa máxima para unir estrofas de la misma canción | `14` |
| `--padding <SECS>` | Margen extra antes/después de cada corte | `1.5` |
| `--offset <SECS>` | Segundo de entrada para la primera ventana de Whisper | `20` |
| `--isolate-vocals` | Activa separación vocal `Kim Vocal 2` antes de Whisper | `false` |
| `--offline` | Desactiva búsqueda online (usa solo `repertoire.json` / Ollama) | `false` |
| `--translate-titles` / `--no-translate-titles` | Prefiere títulos en inglés/romaji (`Rolling Girl (ローリンガール)`) vía Genius / iTunes US / Ollama / fallback | activado |
| `--ollama` | Activa refinador local Ollama (`127.0.0.1:11434`) | `false` |
| `--ollama-model <NAME>` | Modelo de Ollama (implica `--ollama`) | `qwen2.5:14b` |

---

### 3. `utakiri cli export` — Exportar clips/audio/cut desde el manifiesto
Lee un JSON generado por `analyze` (intacto o ya corregido por un script/IA) y exporta sin volver a ejecutar los modelos de IA.

```bash
utakiri cli export --manifest scan.json \
  --out ./salida \
  --mode clips \
  --naming title-cover \
  --singer "Miku" \
  --date 2026-12-02 \
  --json
```

#### Flags de exportación (`export` y `run`)
| Flag | Descripción | Valor por defecto |
|---|---|---|
| `-o, --out <DIR>` | Carpeta de salida | `~/Videos/Utakiri` |
| `--mode <MODE>` | `clips`, `audio`, `singing-cut` o `chapters` | `clips` |
| `--format <FMT>` | Formato de audio (`m4a`, `flac`, `mp3`) cuando `--mode audio` | `m4a` |
| `--naming <STYLE>` | `title-artist`, `title-cover`, `title-artist-cover`, `title` | `title-artist` |
| `--singer <NAME>` | Nombre del cantante/streamer para etiquetas `Cover de ...` | `""` |
| `--date <YYYY-MM-DD>` | Fecha del directo (si se omite, intenta deducirla del nombre) | auto |
| `--name <STEM>` | Nombre base personalizado para `Singing Cut` y `_chapters.txt` | nombre del VOD |
| `--reencode` | Re-codifica H.264/AAC con cortes exactos al frame | `false` |
| `--copy` | Fuerza corte rápido sin re-codificar (`-c copy`) | `true` |
| `--rotate <DEG>` | Rota el video (`0`, `90`, `180`, `270`, ideal para directos verticales/TikTok) | `0` |
| `--no-intro` | Omite el capítulo `00:00 Intro / Chat` | incluir |
| `--no-chapters` | No genera archivo `*_chapters.txt` | generar |
| `--ui-lang <es\|en>` | Idioma de etiquetas (`Cover de` vs `Cover by`) | `es` |

---

### 4. `utakiri cli run` — Todo en un solo paso (Bash / cron)
Ejecuta `analyze` + `export` de una sola vez:

```bash
utakiri cli run ~/Videos/directo_2026-12-02.mp4 \
  --model large-v3-turbo \
  --mode singing-cut \
  --naming title-cover \
  --singer "Malabi" \
  --manifest ~/Videos/Utakiri/scan.json \
  --out ~/Videos/Utakiri/Directo
```

---

## Estructura del Manifiesto JSON (`schema_version = 1`)
Ejemplo resumido de lo que produce `analyze`:

```json
{
  "schema_version": 1,
  "utakiri_version": "0.1.1",
  "media": {
    "path": "/home/usuario/Videos/directo.mp4",
    "file_name": "directo.mp4",
    "duration_secs": 5420.5,
    "has_video": true,
    "video_codec": "h264",
    "width": 1920,
    "height": 1080
  },
  "segments": [
    {
      "id": 1,
      "start_secs": 75.2,
      "end_secs": 284.8,
      "enabled": true,
      "title": "COQUETA",
      "artist": "Fuerza Regida & Grupo Frontera",
      "detected_lang": "ES",
      "music_confidence": 0.91,
      "id_confidence": 0.94,
      "id_status": "Matched",
      "transcript": "...",
      "candidates": [
        {
          "title": "COQUETA",
          "artist": "Fuerza Regida & Grupo Frontera",
          "album": null,
          "score": 0.94,
          "source": "Genius + LRCLIB + iTunes",
          "snippet": "..."
        }
      ]
    }
  ]
}
```

---

## Receta recomendada para Agentes de IA
Si le pides a una IA (como Antigravity, Claude Code o un script LLM) que saque los clips por ti:

1. **Analizar primero:**
   ```bash
   utakiri cli analyze "$VIDEO" --model large-v3-turbo --manifest /tmp/scan.json --json > /tmp/scan_summary.json
   ```
2. **Revisar y depurar `/tmp/scan.json`:**
   - Leer `segments[].transcript`, `id_status`, `id_confidence` y `candidates`.
   - Si un bloque tiene `id_status == "LowConfidence"` o `"Unidentified"` pero en `transcript` se lee claramente la letra (o si un segmento quedó muteado por DMCA de Twitch), la IA puede editar `title`/`artist` directamente o poner `"enabled": false` en `/tmp/scan.json`.
   - Si dos canciones quedaron fusionadas o un borde necesita recorte, ajustar `start_secs`/`end_secs` o duplicar el elemento en `segments`.
3. **Exportar con el manifiesto corregido:**
   ```bash
   utakiri cli export --manifest /tmp/scan.json --out ./clips --mode clips --naming title-cover --singer "Nombre" --json
   ```
   El JSON de salida devuelve `exported_files` y `chapters` listos para copiar a la descripción de YouTube.
