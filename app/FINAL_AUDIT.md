# Final QA & Cold-Check Audit (`app/FINAL_AUDIT.md`)

**Branch:** `feat/frontend` (started from `main` at `783b49b6b97df811e608016c62b4fcca3abbb2d7`, never pushed/merged)  
**Total QA Cycles Executed:** **5 complete browser QA passes** (`Pass 1` -> `Pass 2` -> `Pass 3` -> `Pass 4` -> `Pass 5`) **+ Dual Cold Clone Verification** (`cold_without_art` with CSS/SVG Vice-Dusk fallbacks + `cold_with_art` after local `optimize_images.py` generation).  
**Final Result:** **ALL CHECKS PASS (0 FAIL)** across backend unit/parity tests, browser E2E, visual layout, WCAG contrast, Lighthouse mobile performance, Hallmark anti-slop lint, security review, protected-files diff, `app/start.ps1`, and fresh-clone setup.

---

## 1. Bugs Found and Fixed Across Passes

| Pass | Bug / Failure | Fix Applied | Commit |
|---|---|---|---|
| **Pre-Phase-4 / Phase 3** | `Starlette BaseHTTPMiddleware` deadlocked FastAPI `TestClient` on `await request.body()`; `model.to(torch.float16)` caused `0.002378 > 1e-3` DistilBERT probability drift vs direct fp32 inference | Replaced with pure ASGI `MaxBodySizeMiddleware` (`32 KB` limit); switched CUDA inference to `torch.amp.autocast("cuda", dtype=torch.float16)` (max parity diff cut to `0.00051297` EN / `0.00053430` Multi) | `1ed8ce1` |
| **Pass 1** | `langdetect` misclassified the 39-char English sample `"Masterpiece. Best open world ever made."` as Dutch (`nl`), triggering a false non-English warning | Added short-ASCII guard in `_detect_language` (`len < 40` pure-ASCII non-`en` -> `"unknown"`) and added regression assertion `warnings == []` in `test_api.py` | `1fb55ee` |
| **Pass 1** | `AnalyserTool.tsx` locked `modelStatuses` to `'missing'` client-side after a `503` response, preventing retries until page reload | Kept `/health` status informational and let user retry `POST /predict` freely without sticky client blocking | `1fb55ee` |
| **Pass 1** | Uncapped `tokenizer(cleaned_text, truncation=False)` emitted `transformers` `717 > 512` token indexing warnings on 5,000-char reviews | Changed truncation probe to `truncation=True, max_length=MAX_TRANSFORMER_TOKENS + 1` (`129`) | `1fb55ee` |
| **Pass 1** | `sloplint --render` flagged `FAIL 58` (`170 words` across `#limits` + `footer`), `REFLEX 59` (49px footer gap), `REFLEX 39b` (`28px` Clear button), and async `CLS=0.093` | Set section/footer spacing to `128px`, expanded `.btn-ghost` target to `44px`, set `.tool-output-col` desktop `min-height: 440px`, trimmed `LIMITATION_ITEMS` | `1fb55ee` |
| **Pass 2** | `initial_load_cls: 0.0929` from `font-display: swap` fallback Arial -> condensed `Big Shoulders Display` plus `GSAPSplitText` DOM rewrite on mount | Created `src/styles/fonts.css` with `font-display: optional` for local WOFF2s, replaced `GSAPSplitText` with pre-split JSX word spans, lazy-loaded `ThinkingOrb` | `bbc4e9c` |
| **Pass 2** | `sloplint --render` flagged `FAIL 58` on `#results` (`107` words) and `#how-it-works` (`98` words); Lighthouse mobile scored `Performance 87 / BP 96 / SEO 91` | Trimmed summary copy in `ResultsSection` & `PipelineSection` (`0 FAIL`, `93` words max), added `public/robots.txt`, booted FastAPI inside `run_lighthouse.mjs` -> Lighthouse hit **`97 / 100 / 100 / 100`** | `bbc4e9c` / `552ec9f` |
| **Cold Clone** | Fresh `git clone` failed `tsc` (`TS2307: Cannot find module '../data/samples'`) because unanchored `data/` in root `.gitignore` silently ignored `app/frontend/src/data/` | Moved file to tracked `app/frontend/src/content/samples.ts`, removed `src/data/`, audited `git status --ignored`, and re-verified full Cold Clone build + tests (`14 passed`, `30/30` browser QA, `start.ps1 OK`) | `f2a4e42` |
| **Pass 4 (Live 3-Model Capture)** | GSAP `clearProps: 'transform'` on `.prob-fill` deleted React's inline `scaleX(prob)` after 320 ms, snapping probability bars to `100%` width once the animation completed | Moved equilibrium fraction to inline `width: \`${(prob * 100).toFixed(2)}%\`` with compositor-only `transform` CSS + GSAP `scaleX: 0 -> 1`; re-verified `30/30` browser QA (`sloplint: 0 FAIL`) and live screenshots across all 3 models | `8188206` |
| **Pass 5 (No-Artwork Mode & UX Fixes)** | Static `assets/optimized/` imports failed builds without images; verdict showed `(unknown)` language; cold backend startup imported `torch`/`transformers` (`21s`), delaying TF-IDF and silent-loading DistilBERT | Added Vite `import.meta.glob` loader (`content/media.ts`) + inline CSS/SVG Vice-Dusk `ArtworkBackdrop`; hid `"(unknown)"` language; lazy-imported `torch`/`transformers`, preloaded `tfidf` in FastAPI `lifespan`, added `"Loading model"` note on first cold request; extended cold startup wait in `start.ps1` / `qa_browser.mjs` | Current commit |

---

## 2. Final Verification Ledger (`Pass 3` & `Cold Clone`)

| Check Category | Exact Verification Result | Evidence |
|---|---|---|
| Backend Unit & Security Suite | **15 passed in 167.44s** (Pass 5, including `test_startup_lifespan_preloads_tfidf`) | `task-1377.log` |
| 20-Review Direct Model Parity | `20/20` exact labels across all 3 models; max `|api - direct|`: `tfidf = 0.00000000` (`<= 1e-6`), `distilbert_en = 0.00051297` (`<= 1e-3`), `distilbert_multi = 0.00053430` (`<= 1e-3`) | `task-636.log`, [test_api.py](file:///c:/Users/rohit/ML_all/practice_task/gta-VI-review-intelligence/gta-review-intelligence/app/tests/test_api.py) |
| Browser E2E, States & XSS | **31/31 PASSED** (`qa_browser.mjs pass5_with_art`): TF-IDF startup preloaded, hidden `(unknown)` language, cold DistilBERT `"Loading model"` note, 4 chips, 3 models, 2 platforms, `Ctrl+Enter`, XSS safe, double-click = 1 POST, mid-request abort, 503/offline banners | `task-1405.log` |
| Responsive & Visual Integrity | `0px` horizontal overflow across `360..1920` px; `initial CLS=0.0`, interactive `CLS=0.0002`; all 3 `<picture>` image sets loaded cleanly (`hero-640.avif = 24.0 KB`), and CSS/SVG Vice-Dusk fallback active when `optimized/` absent | `task-1405.log` |
| Contrast over Imagery (`>= 4.5:1`) | Chrome + Pillow pixel measurement (`pass5_with_art`): `hero_h1 min=11.41:1`, `hero_lede min=15.07:1`, `results_summary min=13.84:1`, `limits_body min=9.47:1`, primary CTA `16.55:1` | `task-1405.log` |
| Hallmark `sloplint --render` | **`0 FAIL, 2 REFLEX, 2 WARN`** across all 9 source files + live URL | `task-1405.log` |
| Lighthouse Mobile | **`Performance: 97, Accessibility: 100, Best Practices: 100, SEO: 100`** | `task-890.log` |
| `app/start.ps1` Cold Boot | Fresh-clone launch verified `health=ok` (`:8000`) & `frontend=200` (`:5173`) | `task-948.log` |
| Security & Protected Paths | `security-audit-skill` clean (`.env` ignored, `app/.env.example`, 32 KB limit, rate limiter, no logged text, strict CORS); `0` official artwork/video files in git; zero files changed in `src/`, `notebooks/`, `models/`, `data/`, `reports/`, `NOTES.md` | [PROTECTED_CHECK.md](file:///c:/Users/rohit/ML_all/practice_task/gta-VI-review-intelligence/gta-review-intelligence/app/PROTECTED_CHECK.md) |

---

## 3. Honest Remaining Limitations

1. **Trained models are local and gitignored:** `models/` (~500+ MB) is intentionally not tracked in git. Any fresh machine cloning this branch must place `baseline_lr.joblib`, `finetune_128/`, and `finetune_all_128/` inside `models/` (without them, `/health` reports `degraded` and `/predict` returns HTTP `503`).
2. **Mixed-class ceiling reflects label boundaries:** On the held-out English test set (7,824 reviews), Mixed F1 stays low (`0.352` TF-IDF, `0.366` DistilBERT) because Metacritic scores `3 vs 4` and `6 vs 7` share noisy human phrasing borders.
3. **Word signal highlights apply only to TF-IDF:** The `"Why (top words)"` chips (`SignalContribution`) come directly from linear TF-IDF x Logistic Regression coefficients and return `null` when DistilBERT is active.
4. **Windows sandbox vs outside tools:** Running Vite dev/preview or Playwright browser QA runs on localhost; external package installs and browser automation run outside restricted filesystem sandboxes cleanly.
