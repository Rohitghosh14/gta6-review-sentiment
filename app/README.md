# Review Reader App (`app/`)

Thin FastAPI backend adapter + React/Vite TypeScript web app for the GTA VI Metacritic sentiment models.

---

## Prerequisites (Windows)

- **Python & uv:** [uv](https://docs.astral.sh/uv/) managing Python 3.13+ (`uv --version`)
- **Node.js & npm:** Node.js `>= 20` (`node --version`, verified on `v24.20.0`)
- **FFmpeg (only needed to rebuild the demo video):** `winget install --id Gyan.FFmpeg -e` (`ffmpeg -version`)
- **Trained model artifacts (gitignored):** `models/` at the repository root containing:
  - `models/baseline_lr.joblib`
  - `models/finetune_128/` (`config.json`, weights, tokenizer)
  - `models/finetune_all_128/` (`config.json`, weights, tokenizer)

> Optional CUDA GPU: fine-tuned DistilBERT checkpoints use CUDA (`torch.amp.autocast('cuda', float16)`) if an NVIDIA GPU has enough free VRAM, and automatically fall back to CPU if VRAM is full or CUDA is absent.

---

## Setup (Windows PowerShell)

From the repository root:

```powershell
# 1. Install Python base + app dependencies without altering existing ML pins
uv sync --group app

# 2. Install frontend npm dependencies
npm --prefix app/frontend ci
```

Optional environment variables (see `app/.env.example`): copy variables you want into a local `.env` at the repository root (never commit `.env`):
- `GEMINI_API_KEY`: required only for rebuilding the Gemini TTS demo audio
- `ALLOWED_ORIGIN`: optional extra CORS origin alongside `http://localhost:5173`
- `RATE_LIMIT_PER_MIN`: per-IP limit for `POST /predict` (default `120`)
- `FORCE_CPU`: set `1` to force transformer inference onto CPU

---

## Run the App

### Option A: One script (`app/start.ps1`)

Starts FastAPI (`http://127.0.0.1:8000`) and Vite (`http://localhost:5173`), waits for `/health`, and stops both cleanly on `Ctrl+C`:

```powershell
powershell -ExecutionPolicy Bypass -File .\app\start.ps1
```

Pass `-OpenBrowser` to open `http://localhost:5173` automatically.

### Option B: Two terminals (manual)

Terminal 1 (backend):

```powershell
uv run --group app uvicorn app.api.main:app --port 8000
```

Terminal 2 (frontend):

```powershell
npm --prefix app/frontend run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` directly to `http://127.0.0.1:8000`.

### Production preview build

```powershell
npm --prefix app/frontend run build
npm --prefix app/frontend run preview
```

Preview serves `app/frontend/dist/` on `http://127.0.0.1:4173` and also proxies `/api/*` to `http://127.0.0.1:8000`.

---

## Ports

| Service | Default URL | Notes |
|---|---|---|
| Frontend (`vite dev`) | `http://localhost:5173` | Allowed default CORS origin |
| Frontend (`vite preview`) | `http://127.0.0.1:4173` | Built static bundle preview |
| Backend (`uvicorn`) | `http://127.0.0.1:8000` | `GET /health`, `GET /models`, `POST /predict` |

---

## Stopping Other GPU Programs (6 GB VRAM)

If you have a 6 GB GPU (such as an RTX 4050 Laptop GPU) and run Ollama, LM Studio, games, or browsers with heavy hardware acceleration, free VRAM before testing DistilBERT on CUDA:

```powershell
# Stop Ollama if running
Get-Process ollama* -ErrorAction SilentlyContinue | Stop-Process -Force

# Check NVIDIA GPU memory usage
nvidia-smi
```

Or run on CPU without touching GPU memory:

```powershell
$env:FORCE_CPU = '1'
uv run --group app uvicorn app.api.main:app --port 8000
```

---

## Troubleshooting

1. **Model missing (`503` or `"missing"` in `/health`):**
   Confirm `models/baseline_lr.joblib`, `models/finetune_128/`, and `models/finetune_all_128/` exist under the repo root. Data and models are gitignored; train or copy them first (see root `README.md`).
2. **Port `8000` or `5173` already busy:**
   Find and stop the owning process in PowerShell:
   ```powershell
   Get-NetTCPConnection -LocalPort 8000,5173 -State Listen | Select-Object LocalPort, OwningProcess
   Stop-Process -Id <PID> -Force
   ```
3. **CUDA Out of Memory:**
   The API automatically frees cached CUDA memory, reloads that model onto CPU, adds a `"GPU out of memory; fell back to CPU inference."` warning, and completes the prediction. Close other GPU apps or set `$env:FORCE_CPU = '1'` and restart uvicorn.
4. **Backend offline banner in the UI:**
   Start the backend (`uv run --group app uvicorn app.api.main:app --port 8000`) and retry.

---

## Tests & Verification

```powershell
# Backend + model parity tests (use app/.pytest_cache so root stays clean)
uv run --group app pytest app/tests -v -o cache_dir=app/.pytest_cache --tb=short

# Frontend TypeScript check + production build
npm --prefix app/frontend run build
```

---

## Rebuild the Demo Video (Local Only)

`docs/demo/demo.mp4` and `docs/demo/poster.jpg` are gitignored to keep official artwork out of the repository. Generating them locally requires `GEMINI_API_KEY` in `.env` (for Gemini TTS voice-over), Playwright Chrome, and `ffmpeg`:

```powershell
# 1. Generate female Gemini TTS audio from docs/demo/voiceover.md and record timed 1920x1080 UI walkthrough
uv run --group app python app/scripts/generate_tts.py
node app/scripts/record_demo.mjs

# 2. Assemble H.264/AAC -16 LUFS MP4, demo.srt, and poster.jpg into docs/demo/
uv run --group app python app/scripts/build_demo_video.py
```

---

## Adding Official Artwork Locally (Optional)

Promotional artwork is kept out of git (`app/frontend/src/assets/source/` and `app/frontend/src/assets/optimized/` are gitignored). Without local images, the app automatically renders an inline CSS/SVG Vice-Dusk gradient backdrop with zero broken `<img>` elements or layout shift.

To enable the responsive WebP/AVIF backdrops locally:

1. Copy the three original `3840x2160` source JPEGs into `app/frontend/src/assets/source/`:
   - `Jason_and_Lucia_Robbery_landscape.jpg` (hero backdrop)
   - `grand-theft-auto-vi-3840x2160-27824.jpg` (held-out results backdrop)
   - `lucia-caminos-party-3840x2160-27159.jpg` (limitations backdrop)
2. Generate responsive `640` / `1280` / `1920` WebP & AVIF assets and rebuild the frontend:
   ```powershell
   uv run --group app python app/scripts/optimize_images.py
   npm --prefix app/frontend run build
   ```

Vite automatically picks up any generated files inside `app/frontend/src/assets/optimized/` on the next `dev`, `build`, or `preview` run.
