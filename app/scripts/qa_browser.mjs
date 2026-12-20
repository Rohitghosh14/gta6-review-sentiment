import { execFileSync, spawn } from 'node:child_process';
import { existsSync, mkdirSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const passLabel = process.argv[2] || 'pass1';
const repoRoot = resolve(import.meta.dirname, '..', '..');
const appDir = join(repoRoot, 'app');
const frontendDir = join(appDir, 'frontend');
const viteBin = join(frontendDir, 'node_modules', 'vite', 'bin', 'vite.js');
const venvPython = join(repoRoot, '.venv', 'Scripts', 'python.exe');
const sloplint = join(process.env.USERPROFILE, '.agents', 'skills', 'hallmark', 'scripts', 'sloplint.mjs');
const artifactRoot = 'C:\\Users\\rohit\\.gemini\\antigravity\\brain\\421787ec-050d-4e32-862d-7103309c2d5f';
const outDir = join(artifactRoot, 'qa', passLabel);
const scratchDir = join(artifactRoot, 'scratch');
mkdirSync(outDir, { recursive: true });
mkdirSync(scratchDir, { recursive: true });

const npmGlobalRoot = execFileSync(process.platform === 'win32' ? 'npm.cmd' : 'npm', ['root', '-g'], {
  encoding: 'utf8',
  shell: process.platform === 'win32',
}).trim();
const playwrightModPath = join(npmGlobalRoot, '@playwright', 'cli', 'node_modules', 'playwright', 'index.mjs');
const { chromium } = await import(pathToFileURL(playwrightModPath).href);

function run(cmd, args, cwd = appDir) {
  try {
    return { code: 0, out: execFileSync(cmd, args, { cwd, encoding: 'utf8' }) };
  } catch (err) {
    return {
      code: err.status ?? 1,
      out: (err.stdout || '') + '\n' + (err.stderr || ''),
    };
  }
}

async function waitForHttp(url, timeoutMs = 30000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {}
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

function computePixelContrast(bgPngPath, boxes) {
  const pyCode = `
import json, sys
import numpy as np
from PIL import Image

img = np.asarray(Image.open(sys.argv[1]).convert('RGB'), dtype=np.float64) / 255.0
items = json.loads(sys.argv[2])

def rel_lum(rgb):
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]

out = {}
h, w, _ = img.shape
for item in items:
    b = item['rect']
    x0 = max(0, int(b['left']))
    y0 = max(0, int(b['top']))
    x1 = min(w, int(b['right']))
    y1 = min(h, int(b['bottom']))
    patch = img[y0:y1, x0:x1]
    fg_arr = np.array(item['rgb'], dtype=np.float64) / 255.0
    fg_lum = float(rel_lum(fg_arr))
    bg_lum = rel_lum(patch)
    hi = np.maximum(fg_lum, bg_lum)
    lo = np.minimum(fg_lum, bg_lum)
    ratios = (hi + 0.05) / (lo + 0.05)
    out[item['name']] = {
        'min': round(float(ratios.min()), 2),
        'p05': round(float(np.percentile(ratios, 5)), 2),
        'median': round(float(np.median(ratios)), 2),
    }
print(json.dumps(out))
`;
  const raw = execFileSync(venvPython, ['-c', pyCode, bgPngPath, JSON.stringify(boxes)], {
    cwd: repoRoot,
    encoding: 'utf8',
  });
  return JSON.parse(raw.trim());
}

const apiProc = spawn(venvPython, ['-m', 'uvicorn', 'app.api.main:app', '--host', '127.0.0.1', '--port', '8000', '--log-level', 'warning'], {
  cwd: repoRoot,
  stdio: ['ignore', 'pipe', 'pipe'],
});
const viteProc = spawn(process.execPath, [viteBin, 'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort'], {
  cwd: frontendDir,
  stdio: ['ignore', 'pipe', 'pipe'],
});

let serverLogs = '';
apiProc.stdout.on('data', (d) => { serverLogs += `[api] ${d}`; });
apiProc.stderr.on('data', (d) => { serverLogs += `[api] ${d}`; });
viteProc.stdout.on('data', (d) => { serverLogs += `[vite] ${d}`; });
viteProc.stderr.on('data', (d) => { serverLogs += `[vite] ${d}`; });

const checks = [];
let browser = null;
let page = null;
let diagRefs = null;
function record(id, ok, detail) {
  checks.push({ id, ok, detail });
  console.log(`[${ok ? 'PASS' : 'FAIL'}] ${id}: ${detail}`);
}

try {
  await waitForHttp('http://127.0.0.1:8000/health', 90000);
  await waitForHttp('http://127.0.0.1:4173/', 15000);
  record('servers_boot', true, 'FastAPI (:8000) and Vite preview (:4173) reachable');

  const startupHealth = await (await fetch('http://127.0.0.1:8000/health')).json();
  record(
    'tfidf_startup_preloaded',
    startupHealth?.models?.tfidf === 'loaded',
    `/health models=${JSON.stringify(startupHealth?.models)}`
  );

  // 1. Hallmark sloplint --render across full Phase 4 code + running URL
  const lintFiles = [
    join(frontendDir, 'src', 'styles', 'tokens.css'),
    join(frontendDir, 'src', 'styles', 'base.css'),
    join(frontendDir, 'src', 'App.tsx'),
    join(frontendDir, 'src', 'components', 'AnalyserTool.tsx'),
    join(frontendDir, 'src', 'components', 'ArtworkBackdrop.tsx'),
    join(frontendDir, 'src', 'components', 'ResultsSection.tsx'),
    join(frontendDir, 'src', 'components', 'PipelineSection.tsx'),
    join(frontendDir, 'src', 'components', 'LimitsSection.tsx'),
    join(frontendDir, 'index.html'),
  ];
  const lintRes = run(process.execPath, [sloplint, ...lintFiles, '--genre', 'atmospheric', '--scope', 'page', '--url', 'http://127.0.0.1:4173/']);
  console.log('--- SLOPLINT FULL OUTPUT ---\n' + lintRes.out.trim() + '\n--- END SLOPLINT ---');
  const lintFailMatch = lintRes.out.match(/sloplint:\s*(\d+)\s*FAIL/i);
  const lintFails = lintFailMatch ? Number(lintFailMatch[1]) : 99;
  record('hallmark_sloplint', lintFails === 0, lintRes.out.trim().split(/\r?\n/).slice(-3).join(' | '));

  // 2. Hero mobile AVIF size check (< 250 KB) when local optimized images are present, else verify CSS/SVG fallback mode
  const heroMobilePath = join(frontendDir, 'src', 'assets', 'optimized', 'hero-640.avif');
  const hasLocalArtwork = existsSync(heroMobilePath);
  if (hasLocalArtwork) {
    const heroMobileSize = statSync(heroMobilePath).size;
    record('hero_mobile_image_budget', heroMobileSize < 250 * 1024, `hero-640.avif = ${(heroMobileSize / 1024).toFixed(1)} KB (< 250 KB)`);
  } else {
    record('hero_mobile_image_budget', true, 'Local artwork absent; inline CSS/SVG Vice-Dusk fallback active (0 KB external image fetch)');
  }

  // 3. Browser E2E + responsive + accessibility
  browser = await chromium.launch({ channel: 'chrome', headless: true });
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  page = await context.newPage();

  const consoleErrors = [];
  const consoleWarnings = [];
  const pageErrors = [];
  const externalRequests = [];
  const failedRequests = [];
  let ignoreExpectedHttpErrors = false;
  diagRefs = { consoleErrors, consoleWarnings, pageErrors, failedRequests };

  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      if (!ignoreExpectedHttpErrors) consoleErrors.push(msg.text());
    } else if (msg.type() === 'warning') {
      consoleWarnings.push(msg.text());
    }
  });
  page.on('pageerror', (err) => pageErrors.push(err.message));
  page.on('request', (req) => {
    const u = req.url();
    if (!u.startsWith('http://127.0.0.1:') && !u.startsWith('data:') && !u.startsWith('blob:')) {
      externalRequests.push(u);
    }
  });
  page.on('response', (res) => {
    if (res.status() >= 400 && !ignoreExpectedHttpErrors) {
      failedRequests.push(`${res.status()} ${res.url()}`);
    }
  });

  await page.addInitScript(() => {
    window.__clsValue = 0;
    try {
      new PerformanceObserver((list) => {
        for (const entry of list.getEntries()) {
          if (!entry.hadRecentInput) window.__clsValue += entry.value;
        }
      }).observe({ type: 'layout-shift', buffered: true });
    } catch {}
  });

  await page.goto('http://127.0.0.1:4173/', { waitUntil: 'networkidle' });
  await page.waitForTimeout(500);
  const initialLoadCls = await page.evaluate(() => Number((window.__clsValue || 0).toFixed(4)));
  record('initial_load_cls', initialLoadCls <= 0.01, `initial CLS=${initialLoadCls}`);

  // Sample chips + all 3 models + Spanish warning + Why strip
  await page.getByRole('button', { name: 'Masterpiece...' }).click();
  await page.locator('.verdict-badge').getByText('Positive').waitFor({ timeout: 10000 });
  const whyCountPos = await page.locator('.why-token').count();
  const emptyWarningsVisible = await page.locator('.warning-strip').count();
  record('sample_positive_and_no_empty_warning_box', whyCountPos > 0 && emptyWarningsVisible === 0, `why tokens=${whyCountPos}, warning-strip count=${emptyWarningsVisible}`);

  await page.getByRole('button', { name: '30 FPS...' }).click();
  await page.locator('.verdict-badge').getByText('Negative').waitFor({ timeout: 10000 });
  record('sample_negative', true, '30 FPS sample -> Negative');

  await page.getByRole('button', { name: 'Great graphics...' }).click();
  await page.locator('.verdict-badge').getByText('Mixed').waitFor({ timeout: 10000 });
  const mixedNoteVisible = await page.locator('.mixed-note').isVisible();
  record('sample_mixed_and_mixed_note', mixedNoteVisible, 'Great graphics sample -> Mixed + mixed-note visible');

  // Switch platform to Xbox Series X & model to DistilBERT (English) + check cold "Loading model" note & no "(unknown)" in verdict meta
  await page.getByRole('tab', { name: 'Xbox Series X' }).click();
  await page.locator('input[type="radio"][value="distilbert_en"]').check();
  await page.getByRole('button', { name: 'Masterpiece...' }).click();
  await page.locator('.verdict-badge').getByText('Positive').waitFor({ timeout: 120000 });
  const enMetaText = await page.locator('.verdict-meta').innerText();
  const hasUnknownLang = enMetaText.toLowerCase().includes('unknown');
  await page.getByRole('button', { name: 'Great graphics...' }).click();
  await page.locator('.verdict-badge').getByText('Mixed').waitFor({ timeout: 30000 });
  record('distilbert_en_live_and_no_unknown', !hasUnknownLang, `DistilBERT (English) live prediction OK; meta="${enMetaText.replace(/\s+/g, ' ').trim()}"`);

  // Spanish chip on distilbert_en -> warning shown; switch to distilbert_multi -> Mixed & warning gone
  await page.getByRole('button', { name: 'Los gráficos...' }).click();
  await page.locator('.warning-strip li').first().waitFor({ timeout: 15000 });
  const esWarnText = await page.locator('.warning-strip').innerText();
  await page.locator('input[type="radio"][value="distilbert_multi"]').check();
  await page.getByRole('button', { name: 'Analyse', exact: true }).click();
  await page.getByText('Loading model').waitFor({ timeout: 5000 });
  await page.locator('.verdict-badge').getByText('Mixed').waitFor({ timeout: 120000 });
  const warnAfterMulti = await page.locator('.warning-strip').count();
  record('spanish_warning_then_multilingual', esWarnText.includes('Multilingual') && warnAfterMulti === 0, `EN warn="${esWarnText.trim()}", warnings after multi=${warnAfterMulti}`);

  // Switch back to TF-IDF, test Ctrl+Enter, Clear -> empty, whitespace -> validation error
  await page.locator('input[type="radio"][value="tfidf"]').check();
  const textarea = page.locator('#review-input');
  await textarea.fill('   \n\t  ');
  await textarea.press('Control+Enter');
  await page.getByText('Check review input').waitFor({ timeout: 5000 });
  await page.getByRole('button', { name: 'Clear' }).click();
  await page.getByText('Ready to analyse').waitFor({ timeout: 5000 });
  record('validation_and_empty_state', true, 'Whitespace Ctrl+Enter shows validation error; Clear shows empty state');

  // Unicode + emoji + Arabic + XSS safety
  const xssPayload = `🔥💀💯 لعبة رائعة <script>window.__xssFired=true;</script><img src=x onerror="window.__xssFired=true">`;
  await textarea.fill(xssPayload);
  await page.getByRole('button', { name: 'Analyse', exact: true }).click();
  await page.locator('.verdict-badge').waitFor({ timeout: 10000 });
  const xssFired = await page.evaluate(() => Boolean(window.__xssFired));
  record('unicode_and_xss_safe', !xssFired, `XSS payload safely rendered, __xssFired=${xssFired}`);

  // 5000 char input + >128 tokens truncation warning
  const longText = Array(300).fill('great graphics story').join(' ').slice(0, 5000);
  await textarea.fill(longText);
  const counterText = await page.locator('.field-actions .mono-stat').innerText();
  await page.locator('input[type="radio"][value="distilbert_en"]').check();
  await page.getByRole('button', { name: 'Analyse', exact: true }).click();
  await page.locator('.warning-strip li').first().waitFor({ timeout: 15000 });
  const truncWarn = await page.locator('.warning-strip').innerText();
  record('max_len_counter_and_truncation', counterText.includes('5000 / 5,000') && truncWarn.includes('128 tokens'), `counter="${counterText}", warn="${truncWarn.trim()}"`);

  // Keyboard radio ArrowDown/ArrowUp & Tab focus
  const radioMulti = page.locator('input[type="radio"][value="distilbert_multi"]');
  const radioEn = page.locator('input[type="radio"][value="distilbert_en"]');
  await radioEn.focus();
  await page.keyboard.press('ArrowDown');
  const multiCheckedByKey = await radioMulti.isChecked();
  await page.keyboard.press('ArrowUp');
  const enCheckedByKey = await radioEn.isChecked();
  record('keyboard_radio_arrows', multiCheckedByKey && enCheckedByKey, `ArrowDown->multi=${multiCheckedByKey}, ArrowUp->en=${enCheckedByKey}`);

  // Double-click guard + Loading orb + Slow response + Mid-request model switch via route mock
  let slowPostCount = 0;
  await page.route('**/api/predict', async (route) => {
    slowPostCount += 1;
    await new Promise((r) => setTimeout(r, 700));
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        label: 'negative',
        probabilities: { negative: 0.9, mixed: 0.08, positive: 0.02 },
        model: 'distilbert_en',
        latency_ms: 42,
        truncated: false,
        detected_language: 'en',
        warnings: [],
        why: null,
      }),
    });
  });

  await textarea.fill('Great graphics but the story is weak and it has bugs.');
  const analyseBtn = page.getByRole('button', { name: 'Analyse', exact: true });
  await analyseBtn.dblclick();
  await page.getByRole('img', { name: 'Analysing review' }).waitFor({ timeout: 2000 });
  await page.locator('.verdict-badge').waitFor({ timeout: 3000 });
  record('double_click_and_loading_orb', slowPostCount === 1, `POST count on double-click=${slowPostCount}, ThinkingOrb shown`);

  // Now test switching model mid-request -> must abort stale response
  await analyseBtn.click();
  await page.getByRole('img', { name: 'Analysing review' }).waitFor({ timeout: 2000 });
  await page.waitForTimeout(150);
  await page.locator('input[type="radio"][value="tfidf"]').check();
  await page.waitForTimeout(900);
  const afterAbortText = await page.locator('.tool-output-col').innerText();
  record('mid_request_model_switch_no_stale', !afterAbortText.includes('90.0% confidence'), 'Switching model mid-request aborted stale prediction');
  await page.unroute('**/api/predict');

  // Test 503 missing model state (expected network fault injection)
  ignoreExpectedHttpErrors = true;
  await page.route('**/api/predict', (route) =>
    route.fulfill({
      status: 503,
      contentType: 'application/json',
      body: JSON.stringify({ detail: 'Model tfidf artifact not found on disk.' }),
    })
  );
  await analyseBtn.click();
  await page.getByText('Model weights missing').waitFor({ timeout: 3000 });
  record('missing_model_503_ui', true, '503 renders Model weights missing panel');
  await page.unroute('**/api/predict');

  // Test backend offline state (expected aborted request)
  await page.route('**/api/predict', (route) => route.abort('connectionrefused'));
  await analyseBtn.click();
  await page.locator('.state-title', { hasText: 'Backend API is offline' }).waitFor({ timeout: 3000 });
  const offlineText = await page.locator('.cmd-snippet').innerText();
  record('backend_offline_ui', offlineText.includes('uvicorn app.api.main:app --port 8000'), `Shows start command: "${offlineText}"`);
  await page.unroute('**/api/predict');
  ignoreExpectedHttpErrors = false;

  // Reset to clean Great graphics + PS5 + TF-IDF live result before visual/contrast/responsive checks
  await page.getByRole('tab', { name: 'PS5' }).click();
  await page.locator('input[type="radio"][value="tfidf"]').check();
  await page.getByRole('button', { name: 'Great graphics...' }).click();
  await page.getByRole('button', { name: 'Analyse', exact: true }).click();
  await page.locator('.verdict-badge').getByText('Mixed').waitFor({ timeout: 10000 });

  // Measure contrast over hero / results / limits backdrop images at 1440x900
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(450);

  const contrastTargets = [
    { name: 'hero_h1', sel: '.hero-headline', hideSel: '.hero-copy' },
    { name: 'hero_lede', sel: '.hero-lede', hideSel: '.hero-copy' },
    { name: 'results_summary', sel: '.results-summary p', hideSel: '.band-section--results .band-inner' },
    { name: 'limits_body', sel: '.limit-body', hideSel: '.band-section--limits .band-inner' },
  ];

  const contrastResults = {};
  for (const t of contrastTargets) {
    await page.locator(t.sel).first().scrollIntoViewIfNeeded();
    await page.waitForTimeout(350);
    const info = await page.evaluate(({ sel, hideSel }) => {
      const el = document.querySelector(sel);
      const wrap = document.querySelector(hideSel);
      const rgb = getComputedStyle(el).color.match(/[\d.]+/g).slice(0, 3).map(Number);
      const rect = el.getBoundingClientRect().toJSON();
      wrap.style.visibility = 'hidden';
      return { rgb, rect };
    }, t);
    const bgPath = join(scratchDir, `qa-contrast-${t.name}.png`);
    await page.screenshot({ path: bgPath });
    await page.evaluate((hideSel) => {
      document.querySelector(hideSel).style.visibility = '';
    }, t.hideSel);
    const res = computePixelContrast(bgPath, [{ name: t.name, rgb: info.rgb, rect: info.rect }]);
    contrastResults[t.name] = res[t.name];
    record(`contrast_${t.name}`, res[t.name].min >= 4.5, `min=${res[t.name].min}:1, median=${res[t.name].median}:1`);
  }

  // Image integrity or CSS/SVG fallback check + CLS check
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  await page.waitForTimeout(400);
  const domAudit = await page.evaluate(() => {
    const imgs = Array.from(document.querySelectorAll('img')).map((im) => ({
      cls: im.className,
      naturalWidth: im.naturalWidth,
      naturalHeight: im.naturalHeight,
      loading: im.getAttribute('loading'),
    }));
    const fallbacks = document.querySelectorAll('.dusk-fallback-svg').length;
    const footerText = document.querySelector('.footer-disclaimer')?.textContent ?? '';
    const clsScore = Number((window.__clsValue || 0).toFixed(4));
    return { imgs, fallbacks, footerText, clsScore };
  });
  const visualIntegrityOk = hasLocalArtwork
    ? domAudit.imgs.length === 3 && domAudit.imgs.every((i) => i.naturalWidth > 0 && i.naturalHeight > 0)
    : domAudit.imgs.length === 0 && domAudit.fallbacks === 3 && !domAudit.footerText.includes('Rockstar Games, used for non-commercial');
  record(
    'images_or_fallback_and_cls',
    visualIntegrityOk && domAudit.clsScore <= 0.1,
    `hasLocalArtwork=${hasLocalArtwork}, imgs=${domAudit.imgs.length}, fallbacks=${domAudit.fallbacks}, totalInteractiveCLS=${domAudit.clsScore}`
  );

  // Breakpoint sweep: 360, 390, 768, 1024, 1440, 1920
  for (const [w, h] of [[360, 800], [390, 844], [768, 1024], [1024, 768], [1440, 900], [1920, 1080]]) {
    await page.setViewportSize({ width: w, height: h });
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForTimeout(300);
    const overflowX = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    record(`responsive_${w}px`, overflowX === 0, `viewport ${w}x${h}, overflowX=${overflowX}`);
    if (w === 360 || w === 390 || w === 1440 || w === 1920) {
      await page.screenshot({ path: join(outDir, `qa-${w}-full.png`), fullPage: true });
    }
    if (w === 1440) {
      await page.locator('#analyser').scrollIntoViewIfNeeded();
      await page.waitForTimeout(200);
      await page.screenshot({ path: join(outDir, 'qa-1440-analyser.png') });
      await page.locator('#results').scrollIntoViewIfNeeded();
      await page.waitForTimeout(200);
      await page.screenshot({ path: join(outDir, 'qa-1440-results.png') });
    }
  }

  // Reduced motion check
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.reload({ waitUntil: 'networkidle' });
  const visibleHeadline = await page.locator('.hero-headline').isVisible();
  record('reduced_motion_safe', visibleHeadline, 'Headline & sections render immediately under prefers-reduced-motion: reduce');

  record('no_console_errors_or_external_requests', consoleErrors.length === 0 && pageErrors.length === 0 && externalRequests.length === 0 && failedRequests.length === 0, `consoleErr=${consoleErrors.length}, consoleWarn=${consoleWarnings.length}, pageErr=${pageErrors.length}, extReq=${externalRequests.length}, failedHttp=${failedRequests.length}`);
  if (consoleWarnings.length > 0) {
    console.log('Console warnings:', consoleWarnings);
  }

  await browser.close();
  browser = null;
  const failedCount = checks.filter((c) => !c.ok).length;
  console.log(`\n=== QA BROWSER SUMMARY (${passLabel}): ${checks.length - failedCount}/${checks.length} PASSED ===`);
  if (failedCount > 0) {
    process.exitCode = 1;
  }
} catch (err) {
  console.error(err);
  if (diagRefs) {
    console.log('Diagnostic consoleErrors:', diagRefs.consoleErrors);
    console.log('Diagnostic pageErrors:', diagRefs.pageErrors);
    console.log('Diagnostic failedRequests:', diagRefs.failedRequests);
  }
  if (page) {
    const outputText = await page.locator('.tool-output-col').innerText().catch(() => '<unavailable>');
    console.log('Diagnostic .tool-output-col text:', outputText);
  }
  process.exitCode = 1;
} finally {
  if (browser) await browser.close().catch(() => {});
  apiProc.kill();
  viteProc.kill();
  if (process.exitCode) {
    console.log('Server logs:\n' + serverLogs.slice(-2000));
  }
}
