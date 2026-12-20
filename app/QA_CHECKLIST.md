# QA Checklist

Every check in Section 8 was run cleanly from the top across **three full passes** (and will be re-run in a cold clone after committing docs).

| ID | Check | How it was verified | Result | Evidence | Pass |
|---|---|---|---|---|---|
| BE-01 | All backend pytest tests pass | `pytest app/tests -v -o cache_dir=app/.pytest_cache --tb=short` (`14 passed in 23.87s`) | PASS | `task-898.log` / [test_api.py](file:///c:/Users/rohit/ML_all/practice_task/gta-VI-review-intelligence/gta-review-intelligence/app/tests/test_api.py) | 3 |
| BE-02 | 20-review parity test vs direct models (`tfidf <= 1e-6`, `distilbert_* <= 1e-3`) | Direct scikit-learn & HF comparison in `test_parity_20_reviews_against_direct_models` (`tfidf: 0.00000000`, `distilbert_en: 0.00051297`, `distilbert_multi: 0.00053430`) | PASS | `task-636.log` & `task-898.log` | 3 |
| BE-03 | Invalid inputs return clean 422s | 7 parameterized cases (`""`, whitespace, URL-only, 5001/6000 chars, bad model, bad platform) | PASS | `task-898.log` | 3 |
| BE-04 | Missing model returns 503 and degraded `/health` without crashing | `test_missing_model_returns_503_and_degraded_health` with empty `models_dir` | PASS | `task-898.log` | 3 |
| BE-05 | GPU-unavailable CPU fallback & OOM recovery work | `test_cpu_fallback_and_oom_recovery` (`force_cpu=True` + `OomOnceWrapper`) | PASS | `task-898.log` | 3 |
| BE-06 | Lazy loading on first use & fast steady-state latency | `test_health_lazy_loading_and_models_endpoint` (`available` -> `loaded`) + latency `< 2500 ms` | PASS | `task-898.log` | 3 |
| BE-07 | 50 requests do not leak memory | `test_50_requests_memory_stability` (`tracemalloc` delta `< 5 MB` over 50 requests) | PASS | `task-898.log` | 3 |
| BE-08 | Review text is never logged | `test_security_cors_size_cap_rate_limit_and_no_text_logging` (`caplog` sentinel absent) | PASS | `task-898.log` | 3 |
| BE-09 | CORS blocks non-local origins & caps size / rate limit | `localhost:5173` allowed, `https://evil.example` blocked, `> 32 KB` -> `413`, rate -> `429` | PASS | `task-898.log` | 3 |
| FE-01 | Every sample chip works cleanly (without false `nl` warning on English `Masterpiece...`) | Playwright E2E clicking all 4 chips (`qa_browser.mjs pass3`) | PASS | `task-886.log` (`30/30 PASSED`) | 3 |
| FE-02 | All 3 models work live via API | Live `tfidf`, `distilbert_en`, and `distilbert_multi` `/predict` checks in Chromium | PASS | `task-886.log` | 3 |
| FE-03 | Both platforms (`PS5`, `Xbox Series X`) work | Switched tab to `Xbox Series X` and ran live `distilbert_en` prediction | PASS | `task-886.log` | 3 |
| FE-04 | `Ctrl+Enter` shortcut works | `textarea.press('Control+Enter')` in Playwright | PASS | `task-886.log` | 3 |
| FE-05 | Character counter & 5,000-char limit work | 5,000-char paste -> `5000 / 5,000` + `128 tokens` truncation warning | PASS | `task-886.log` | 3 |
| FE-06 | Empty / whitespace-only & Clear handled cleanly | Whitespace -> `Check review input` validation panel; Clear -> `Ready to analyse` empty panel | PASS | `task-886.log` | 3 |
| FE-07 | Unicode, emoji, Arabic, Spanish, Portuguese, HTML/XSS `<script>` rendered safely | `<script>window.__xssFired=true</script><img onerror=...>` + emoji + Arabic -> `__xssFired=false` | PASS | `task-886.log` | 3 |
| FE-08 | Double-click on Analyse sends only 1 request | `analyseBtn.dblclick()` under delayed mock verified `POST count = 1` | PASS | `task-886.log` | 3 |
| FE-09 | Backend offline shows clear message with start command | Aborted `/api/predict` rendered `Backend API is offline` + `uv run --group app uvicorn app.api.main:app --port 8000` | PASS | `task-886.log` | 3 |
| FE-10 | Slow response shows active `ThinkingOrb`, then result | `ThinkingOrb` (`role="img"`, `aria-label="Analysing review"`) verified active during delayed response | PASS | `task-886.log` | 3 |
| FE-11 | Switching model mid-request aborts stale response | Switched model via radio at `150ms` during `700ms` delay -> stale `90.0%` payload rejected | PASS | `task-886.log` | 3 |
| FE-12 | Model missing (`503`) displays clear error panel | Mocked `503` -> `Model weights missing` panel cleanly displayed; retries remain unlocked | PASS | `task-886.log` | 3 |
| VR-01 | Responsive Playwright sweep at 360, 390, 768, 1024, 1440, 1920 px (`overflowX = 0`) | Automated sweep + visual review of `qa-360-full.png`, `qa-1440-analyser.png`, `qa-1440-results.png`, `qa-1440-full.png` | PASS | `task-886.log` & `qa/pass3/` | 3 |
| VR-02 | No overlap, no clipped text, images crisp & sharp (`naturalWidth > 0`) | Visual inspection + `images_loaded_and_lazy` (`imgs=3`) | PASS | `task-886.log` & `qa/pass3/` | 3 |
| VR-03 | Zero layout shift (`initial CLS=0`, interactive `CLS=0.0001`) | Chromium `PerformanceObserver('layout-shift')` after `font-display: optional` fix | PASS | `task-886.log` | 3 |
| A11-01 | Contrast `>= 4.5:1` over every hero, results, and limits backdrop image | Chrome PNG capture + Pillow luminance (`min 11.41:1` H1, `15.07:1` lede, `13.84:1` results, `9.47:1` limits) | PASS | `task-886.log` | 3 |
| A11-02 | Keyboard navigation & visible focus rings (`Tab`, `ArrowRight`/`ArrowDown`/`ArrowUp`) | Verified `role="tab"` + visible radio markers (`<input type="radio">`) + `:focus-visible` outline | PASS | `task-886.log` & [base.css](file:///c:/Users/rohit/ML_all/practice_task/gta-VI-review-intelligence/gta-review-intelligence/app/frontend/src/styles/base.css) | 3 |
| A11-03 | Live announcements, reduced motion, alt text, non-colour cues | `aria-live="polite"`, `prefers-reduced-motion: reduce` verified, distinct SVG glyphs (X / diamond / check) | PASS | `task-886.log` | 3 |
| PF-01 | Lighthouse Mobile >= 90 Perf, 100 A11y, >= 95 Best Practices | `run_lighthouse.mjs pass3` (`Performance 97`, `Accessibility 100`, `Best Practices 100`, `SEO 100`) | PASS | `task-890.log` & `qa/pass3/lighthouse-mobile.json` | 3 |
| PF-02 | Mobile hero `< 250 KB`, WOFF2 fonts subsetted, 0 external/failed requests | `hero-640.avif = 24.0 KB`, latin-only WOFF2 (`14-24 KB`), `extReq=0`, `consoleErr=0`, `failedHttp=0` | PASS | `task-886.log` | 3 |
| DS-01 | Hallmark `sloplint --render` (`0 FAIL`) | `sloplint: 0 FAIL, 2 REFLEX, 4 WARN` across all 8 files + running URL | PASS | `task-886.log` | 3 |
| DS-02 | Section 6 "do not" design audit (no glow/blobs, no glassmorphism 3-col cards, no emoji/stock/Inter, no hype, no parallax/drop shadow, no fake numbers) | Manual & source inspection across all components + tokens | PASS | Verified in `qa-1440-full.png` & [samples.ts](file:///c:/Users/rohit/ML_all/practice_task/gta-VI-review-intelligence/gta-review-intelligence/app/frontend/src/content/samples.ts) | 3 |
| DS-03 | Zero lorem ipsum / placeholder copy & all metrics match root `README.md` | Verified `0.820/0.703/0.352`, `0.803/0.701/0.366`, all-lang `0.693/0.704`, Spanish `0.626 to 0.687 (+0.061; bootstrap range +0.028 to +0.097)` | PASS | [ResultsSection.tsx](file:///c:/Users/rohit/ML_all/practice_task/gta-VI-review-intelligence/gta-review-intelligence/app/frontend/src/components/ResultsSection.tsx) | 3 |
| SEC-01 | `security-audit-skill` focused review of `app/` | Audited trust boundaries: `32 KB` body cap (`413`), rate limit (`429`), strict CORS, zero `dangerouslySetInnerHTML`, no logged text, fixed `MODEL_PATH`, `.env` ignored, `app/.env.example` added | PASS | [TOOLS_LOG.md](file:///c:/Users/rohit/ML_all/practice_task/gta-VI-review-intelligence/gta-review-intelligence/app/TOOLS_LOG.md) | 3 |
| PR-01 | Protected files check (`git diff --name-status 783b49b6...`) | Only `.gitignore`, `pyproject.toml`, `uv.lock`, and `app/` files touched | PASS | `task-898.log` & [PROTECTED_CHECK.md](file:///c:/Users/rohit/ML_all/practice_task/gta-VI-review-intelligence/gta-review-intelligence/app/PROTECTED_CHECK.md) | 3 |

---

## Pass Summaries

### Pass 1 (`task-757`, `task-778`, `task-784`) — `26/29` passed
- **Failures found:**
  1. `langdetect` misclassified the 39-character English sample `"Masterpiece. Best open world ever made."` as Dutch (`nl`), emitting a false non-English warning.
  2. `AnalyserTool.tsx` permanently cached `missing` inside `modelStatuses` when `/predict` returned `503`, blocking retries without reload (surfaced when `backend_offline_ui` followed `missing_model_503_ui`).
  3. `qa_browser.mjs` 5,000-character test string only measured `3,779` chars (`Array(180)` instead of `Array(300)`), and expected fault-injection tests (`503` / aborted fetch) polluted `consoleErr` / `failedHttp` counts.
  4. `sloplint --render` flagged `FAIL 58` (`170 words` at `y=3700` across `#limits` + `footer`), `REFLEX 59` (`gaps: 129, 97, 128, 130, 49`), and `REFLEX 39b` (`button.btn-ghost 28px`).
  5. Transformer length check logged a `transformers` indexing warning on `717 > 512` tokens (`truncation=False`).
  6. `CLS=0.093` across async loading & interactions.
- **Fixes applied & committed (`1fb55ee`):** Guarded short ASCII `len < 40` in `_detect_language`, capped length probe at `MAX_TRANSFORMER_TOKENS + 1`, removed sticky `503` lock in `AnalyserTool.tsx`, trimmed `LIMITATION_ITEMS`, increased section/footer gaps to `128px`, gave `.btn-ghost` a `44px` hit target, set `min-height: 440px` on desktop `.tool-output-col`.

### Pass 2 (`task-807`, `task-821`, `task-825`) — `14/14 pytest`, `28/30 browser`, Lighthouse `87/100/96/91`
- **Failures found:**
  1. `sloplint --render` flagged `FAIL 58` (`107 words` on screen from `y=1350`, and `98 words` at `y=2950` in an intermediate build).
  2. `initial_load_cls: 0.0929` caused by `font-display: swap` swapping wide system fallback Arial -> condensed `Big Shoulders Display` plus `GSAPSplitText` DOM rewrite on mount.
  3. Lighthouse mobile scored `Performance 87` (TBT `0.67`, LCP `0.88`), `Best Practices 96` (Vite proxy error when FastAPI wasn't launched in Lighthouse runner), `SEO 91` (no `robots.txt`).
- **Fixes applied & committed (`bbc4e9c` + `PipelineSection` trim):** Switched to `src/styles/fonts.css` loading latin `.woff2` files directly with `font-display: optional`, replaced `GSAPSplitText` DOM rewriting with lightweight JSX word spans without blocking LCP `opacity`, lazy-loaded `ThinkingOrb`, trimmed `ResultsSection` and `PipelineSection` copy below `93` words per fold, added `public/robots.txt`, created `app/.env.example`, and booted FastAPI `:8000` inside `run_lighthouse.mjs`.

### Pass 3 (`task-886`, `task-890`, `task-898`) — **`0 FAIL` everywhere**
- Backend `pytest`: **`14 passed in 23.87s`** (including 20-review parity).
- Browser QA (`qa_browser.mjs pass3`): **`30/30 PASSED`** (`initial CLS=0`, `sloplint: 0 FAIL`, all contrasts `9.47:1..15.65:1`, `0px` overflow across 360-1920px, `consoleErr=0`, `extReq=0`).
- Lighthouse Mobile (`run_lighthouse.mjs pass3`): **`Performance 97, Accessibility 100, Best Practices 100, SEO 100`**.
- Security audit & Protected files check: **PASS** (zero protected paths touched).

### Cold Clone Check (`task-917`, `task-938`, `task-948`) — **PASS after catching & fixing `.gitignore` `data/` bug**
- **Bug caught on initial clone (`task-917`):** Root `.gitignore` rule `data/` ignored `app/frontend/src/data/samples.ts`, causing `tsc` (`TS2307`) to fail in a fresh `git clone`.
- **Fix applied & committed (`f2a4e42`):** Moved `samples.ts` to tracked `app/frontend/src/content/samples.ts`, removed `src/data/`, and verified `git status --ignored` across `app/`.
- **Re-verified clean fresh clone (`feat/frontend` @ `f2a4e42`):** `uv sync --group app` -> `npm --prefix app/frontend ci` -> `npm --prefix app/frontend run build` (`1.15s`) -> `pytest app/tests` (**`14 passed in 275.06s`**) -> `qa_browser.mjs cold_clone` (**`30/30 PASSED`**, `0 FAIL` sloplint, `initial CLS=0`) -> `app/start.ps1` (**`health=ok, frontend=200`**).
