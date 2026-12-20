# Protected Files Check

- **Start commit (`main`):** `783b49b6b97df811e608016c62b4fcca3abbb2d7`
- **Working branch:** `feat/frontend`
- **Protected paths:** `src/`, `notebooks/`, `models/`, `data/`, `reports/`, `NOTES.md`, and existing file contents outside allowed exceptions.
- **Allowed edits:**
  1. New files under `app/` and `docs/demo/`
  2. `pyproject.toml` and `uv.lock` (only via `uv add --group app ...`)
  3. `.gitignore` (append-only)
  4. Root `README.md` (only adding `## In 2 minutes` at the top)

---

## Check 1 — End of Phase 1

Command: `git diff --name-status 783b49b6b97df811e608016c62b4fcca3abbb2d7`

```text
M	.gitignore
```

Untracked / pending commit under `app/`:
- `app/TOOLS_LOG.md`
- `app/PROTECTED_CHECK.md`
- `app/frontend/src/assets/source/` (gitignored, untracked on purpose, verified 3 x `3840x2160` JPEGs)

Verdict: **PASS** — zero protected files touched.

---

## Check 2 — End of Phase 2

Command: `git diff --name-status 783b49b6b97df811e608016c62b4fcca3abbb2d7`

- Modified: `.gitignore` (appended `app/frontend/src/assets/source/`, `app/frontend/node_modules/`, `app/frontend/dist/`, `app/.hallmark/`, `app/.playwright-cli/`)
- Added: files exclusively under `app/` (`app/TOOLS_LOG.md`, `app/PROTECTED_CHECK.md`, `app/scripts/`, `app/frontend/`)

Verdict: **PASS** — zero protected files touched.

---

## Check 3 — End of Merged Phase 2 & Phase 3

Command: `git diff --name-status 783b49b6b97df811e608016c62b4fcca3abbb2d7`

- Modified outside `app/`: `.gitignore` (append-only, adding `app/.pytest_cache/`), `pyproject.toml`, `uv.lock` (only `--group app` dependencies added; `[project]` dependencies untouched).
- Added/modified inside `app/`: `app/__init__.py`, `app/api/`, `app/tests/`, `app/frontend/` (merged Option B hero + Option A side-by-side layout), `app/scripts/verify_phase2.mjs`, `app/TOOLS_LOG.md`, `app/PROTECTED_CHECK.md`.
- Protected paths (`src/`, `notebooks/`, `models/`, `data/`, `reports/`, `NOTES.md`, root `README.md`): zero files modified or removed.

Verdict: **PASS** — zero protected files touched.

---

## Check 4 — End of Phase 4, QA Passes 1-3, & Cold Clone Check

Command: `git diff --name-status 783b49b6b97df811e608016c62b4fcca3abbb2d7`

- Modified outside `app/`: `.gitignore` (append-only), `pyproject.toml`, `uv.lock` (only `--group app` pinned deps).
- Added/modified exclusively under `app/`: `app/.env.example`, `app/README.md`, `app/start.ps1`, `app/QA_CHECKLIST.md`, `app/FINAL_AUDIT.md`, `app/TOOLS_LOG.md`, `app/PROTECTED_CHECK.md`, `app/api/`, `app/tests/`, `app/scripts/`, `app/frontend/` (tracked `src/content/samples.ts`, components, optimized images, `public/robots.txt`).
- Protected paths (`src/`, `notebooks/`, `models/`, `data/`, `reports/`, `NOTES.md`, root `README.md`): zero files modified or removed.

Verdict: **PASS** — zero protected files touched.

---

## Check 5 — End of Phase 6 (Final Deliverables)

Command: `git diff --name-status 783b49b6b97df811e608016c62b4fcca3abbb2d7`

- Modified outside `app/` and `docs/demo/`:
  - `.gitignore` (append-only)
  - `README.md` (allowed top `## In 2 minutes` insertion only, `+16/-0` lines; existing data/results/sections unchanged)
  - `pyproject.toml`, `uv.lock` (only `--group app` pinned deps)
- Added under `app/` and `docs/demo/`: Phase 1-5 app/tests/docs/scripts, Phase 6 scripts (`app/scripts/generate_tts.py`, `app/scripts/record_demo.mjs`, `app/scripts/build_demo_video.py`), and `docs/demo/` (`voiceover.md`, `demo.srt`, `demo.mp4`, `poster.jpg`).
- Untracked / excluded by design: `app/design/screenshots/` (left uncommitted intentionally per user instruction) and gitignored secrets/caches (`.env`, `app/frontend/src/assets/source/`, `node_modules/`, `dist/`).
- Protected paths (`src/`, `notebooks/`, `models/`, `data/`, `reports/`, `NOTES.md`): zero files modified or removed.

Verdict: **PASS** — only allowed edits present across the entire branch diff.

---

## Check 6 — End of Pass 5 (Artwork Removed From Git, CSS/SVG Fallbacks, & UX/Startup Fixes)

Command: `git diff --name-status 783b49b6b97df811e608016c62b4fcca3abbb2d7` and `git ls-files "*.avif" "*.webp" "*.png" "*.jpg" "*.jpeg" "*.mp4"`

- Tracked official artwork / video / screenshot count in git index: **`0`** (`app/frontend/src/assets/optimized/`, `docs/demo/demo.mp4`, `docs/demo/poster.jpg` removed via `git rm --cached` while kept intact on disk; `app/design/screenshots/` remains uncommitted).
- `.gitignore` appended with `app/frontend/src/assets/optimized/`, `app/design/screenshots/`, `docs/demo/demo.mp4`, `docs/demo/poster.jpg`.
- `README.md` top `## In 2 minutes` updated to `"Demo video: link to be added"` (no repo video/poster image claim).
- `app/README.md` documents local artwork placement & optimization (`optimize_images.py`).
- Protected paths (`src/`, `notebooks/`, `models/`, `data/`, `reports/`, `NOTES.md`): zero files modified or removed.

Verdict: **PASS** — zero official artwork or protected-file changes in git.

