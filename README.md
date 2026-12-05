# howard-prebuilt

Prebuilt files for the Howard 0.6B Voice Clone Colab bot — the swap that
replaces VoxCPM with Howard 0.6B (Burmese TTS + voice cloning) inside the
Voice Clone Run Telegram Bot. Public repo: the notebook downloads everything
from here, so a run is token + Run only.

## Files

| File | What it is |
|---|---|
| `bot_core.abi3.so` | The bot engine (Cython, abi3). Put it in Colab `/content` as `bot_core.abi3.so`, replacing the old file. See `cell2_github.py`. |
| `bot_core.pyx` | The engine source (for reference / rebuilding). |
| `qwen-tts-cpu` | Prebuilt qwen-tts binary, portable CPU build (GGML_NATIVE=OFF). CPU-only sessions download it instead of compiling. |
| `qwen-tts-cuda` | Prebuilt qwen-tts binary, CUDA build (T4). GPU sessions download it instead of compiling. It appears here after the first GPU build: the bot saves it automatically when the notebook has a `GITHUB_TOKEN` Colab Secret (admin only, one time). |
| `cell2_github.py` | Colab cell that downloads the .so from this repo. |

## How a session works

1. The notebook downloads `bot_core.abi3.so` from this repo (Cell 2).
2. On the first Generate, the bot downloads the prebuilt qwen-tts binary
   from this repo (CUDA on GPU runtimes, CPU otherwise) — no compile.
   If no prebuilt binary is available (e.g. `qwen-tts-cuda` not uploaded
   yet), it compiles qwentts.cpp from the **official** source repo
   (ServeurpersoCom/qwentts.cpp) once, then reuses it for the session.
3. The voice models (Howard-0.6B GGUFs, ~1.3 GB) download fresh from
   Hugging Face (`aungzaythant/Howard-0.6B`) every session — never stored
   here, never on Drive.

## Source vs binary

- The qwen-tts **source** comes from the official repo
  (ServeurpersoCom/qwentts.cpp) — this repo only hosts the **prebuilt
  binaries** and the bot engine, so sessions skip the compile.
- Voice samples are 10–30 s (admin unlimited); the user types the exact
  transcript of their sample — no auto-transcription.
