import { execFileSync, spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const repoRoot = resolve(import.meta.dirname, '..', '..');
const frontendDir = join(repoRoot, 'app', 'frontend');
const viteBin = join(frontendDir, 'node_modules', 'vite', 'bin', 'vite.js');
const venvPython = join(repoRoot, '.venv', 'Scripts', 'python.exe');
const scratchRoot = 'C:\\Users\\rohit\\.gemini\\antigravity\\brain\\421787ec-050d-4e32-862d-7103309c2d5f\\scratch';
const audioDir = join(scratchRoot, 'demo_audio');
const videoDir = join(scratchRoot, 'demo_video');

if (existsSync(videoDir)) {
  rmSync(videoDir, { recursive: true, force: true });
}
mkdirSync(videoDir, { recursive: true });

const segmentsMeta = JSON.parse(readFileSync(join(audioDir, 'segments_meta.json'), 'utf8'));
const segById = Object.fromEntries(segmentsMeta.map((s) => [s.id, s]));

const npmGlobalRoot = execFileSync(process.platform === 'win32' ? 'npm.cmd' : 'npm', ['root', '-g'], {
  encoding: 'utf8',
  shell: process.platform === 'win32',
}).trim();
const { chromium } = await import(
  pathToFileURL(join(npmGlobalRoot, '@playwright', 'cli', 'node_modules', 'playwright', 'index.mjs')).href
);

async function waitForHttp(url, timeoutMs = 60000) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {}
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

const apiProc = spawn(
  venvPython,
  ['-m', 'uvicorn', 'app.api.main:app', '--host', '127.0.0.1', '--port', '8000', '--log-level', 'warning'],
  { cwd: repoRoot, stdio: ['ignore', 'pipe', 'pipe'] }
);
const viteProc = spawn(
  process.execPath,
  [viteBin, 'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort'],
  { cwd: frontendDir, stdio: ['ignore', 'pipe', 'pipe'] }
);

let browser = null;

try {
  await waitForHttp('http://127.0.0.1:8000/health', 60000);
  await waitForHttp('http://127.0.0.1:4173/', 15000);

  // Pre-warm lazy TF-IDF model before video recording starts cleanly
  await fetch('http://127.0.0.1:8000/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text: 'Great graphics but the story is weak and it has bugs.',
      platform: 'playstation-5',
      model: 'tfidf',
    }),
  });

  browser = await chromium.launch({ channel: 'chrome', headless: true });
  const context = await browser.newContext({
    viewport: { width: 1920, height: 1080 },
    deviceScaleFactor: 1,
    recordVideo: {
      dir: videoDir,
      size: { width: 1920, height: 1080 },
    },
  });

  const page = await context.newPage();

  // Subtle demo-only cursor spotlight and gentle focal zoom helper
  await page.addInitScript(() => {
    window.addEventListener('DOMContentLoaded', () => {
      const style = document.createElement('style');
      style.textContent = `
        #demo-cursor {
          position: fixed;
          top: -60px;
          left: -60px;
          width: 28px;
          height: 28px;
          margin-left: -14px;
          margin-top: -14px;
          border-radius: 9999px;
          border: 2px solid #f4edf5;
          background: rgba(244, 237, 245, 0.14);
          box-shadow: 0 0 0 6px rgba(244, 237, 245, 0.08);
          pointer-events: none;
          z-index: 99999;
          transition: transform 140ms ease-out;
        }
        #demo-cursor.is-click {
          transform: scale(0.76);
          background: rgba(244, 237, 245, 0.34);
        }
        main, header.topbar, footer.site-footer {
          transition: transform 520ms cubic-bezier(0.22, 1, 0.36, 1);
          transform-origin: center center;
        }
      `;
      document.head.appendChild(style);
      const cursor = document.createElement('div');
      cursor.id = 'demo-cursor';
      document.body.appendChild(cursor);
      window.__moveDemoCursor = (x, y) => {
        cursor.style.left = `${x}px`;
        cursor.style.top = `${y}px`;
      };
      window.__pulseDemoCursor = () => {
        cursor.classList.add('is-click');
        setTimeout(() => cursor.classList.remove('is-click'), 180);
      };
      window.__setDemoZoom = (scale, ox = '50%', oy = '50%') => {
        const main = document.querySelector('main');
        if (!main) return;
        main.style.transformOrigin = `${ox} ${oy}`;
        main.style.transform = scale === 1 ? '' : `scale(${scale})`;
      };
    });
  });

  const recStart = Date.now();
  const timeline = [];
  const elapsedSec = () => Number(((Date.now() - recStart) / 1000).toFixed(3));

  async function glideToLocator(locator) {
    const box = await locator.boundingBox();
    if (!box) return;
    const tx = box.x + box.width * 0.5;
    const ty = box.y + box.height * 0.5;
    await page.evaluate(
      ({ tx, ty }) => {
        window.__moveDemoCursor?.(tx, ty);
      },
      { tx, ty }
    );
    await page.mouse.move(tx, ty, { steps: 14 });
    await page.waitForTimeout(180);
  }

  async function clickWithCursor(locator) {
    await glideToLocator(locator);
    await page.evaluate(() => window.__pulseDemoCursor?.());
    await locator.click();
    await page.waitForTimeout(160);
  }

  async function smoothScrollTo(selector, block = 'start') {
    await page.evaluate(
      ({ sel, blk }) => {
        document.querySelector(sel)?.scrollIntoView({ behavior: 'smooth', block: blk });
      },
      { sel: selector, blk: block }
    );
    await page.waitForTimeout(650);
  }

  async function waitUntilTotal(targetSec) {
    const remMs = Math.round(targetSec * 1000 - (Date.now() - recStart));
    if (remMs > 0) await page.waitForTimeout(remMs);
  }

  await page.goto('http://127.0.0.1:4173/', { waitUntil: 'networkidle' });
  await page.waitForTimeout(300);

  let cursorTargetSec = 0.0;

  // Segment 1: Hero & Data Overview
  const seg1Start = elapsedSec();
  cursorTargetSec = seg1Start + segById.seg1.duration_s + 0.2;
  await glideToLocator(page.getByRole('link', { name: 'Open the analyser' }));
  await waitUntilTotal(cursorTargetSec);
  timeline.push({ id: 'seg1', audio_start_s: seg1Start, audio_dur_s: segById.seg1.duration_s });

  // Segment 2: Results & Spanish Gain Highlight
  const seg2Start = elapsedSec();
  cursorTargetSec = seg2Start + segById.seg2.duration_s + 0.2;
  await smoothScrollTo('#results', 'start');
  await page.waitForTimeout(2400);
  await glideToLocator(page.locator('.row-highlight'));
  await page.evaluate(() => window.__setDemoZoom?.(1.045, '72%', '62%'));
  await waitUntilTotal(seg2Start + segById.seg2.duration_s - 0.5);
  await page.evaluate(() => window.__setDemoZoom?.(1));
  await waitUntilTotal(cursorTargetSec);
  timeline.push({ id: 'seg2', audio_start_s: seg2Start, audio_dur_s: segById.seg2.duration_s });

  // Segment 3: Live Analyser Walkthrough (longest central section)
  const seg3Start = elapsedSec();
  cursorTargetSec = seg3Start + segById.seg3.duration_s + 0.2;
  await smoothScrollTo('#analyser', 'start');
  await clickWithCursor(page.getByRole('button', { name: 'Great graphics...' }));
  await page.locator('.verdict-badge').getByText('Mixed').waitFor({ timeout: 10000 });
  await clickWithCursor(page.getByRole('tab', { name: 'Xbox Series X' }));
  await clickWithCursor(page.getByRole('tab', { name: 'PS5' }));
  await clickWithCursor(page.getByRole('button', { name: 'Analyse', exact: true }));
  await page.locator('.why-token').first().waitFor({ timeout: 10000 });
  await page.evaluate(() => window.__setDemoZoom?.(1.04, '75%', '48%'));
  await glideToLocator(page.locator('.why-strip'));
  await page.waitForTimeout(2400);
  await page.evaluate(() => window.__setDemoZoom?.(1));

  // Switch to DistilBERT (English) and run
  await clickWithCursor(page.locator('label.model-option', { hasText: 'DistilBERT (English)' }));
  await clickWithCursor(page.getByRole('button', { name: 'Analyse', exact: true }));
  await page.locator('.verdict-badge').getByText('Mixed').waitFor({ timeout: 30000 });
  await page.waitForTimeout(1600);

  // Pick Spanish sample -> observe warning -> switch to Multilingual -> watch orb & clear warning
  await clickWithCursor(page.getByRole('button', { name: 'Los gráficos...' }));
  await page.locator('.warning-strip li').first().waitFor({ timeout: 15000 });
  await glideToLocator(page.locator('.warning-strip'));
  await page.waitForTimeout(1800);

  await clickWithCursor(page.locator('label.model-option', { hasText: 'DistilBERT (Multilingual)' }));
  await clickWithCursor(page.getByRole('button', { name: 'Analyse', exact: true }));
  await page.locator('.verdict-badge').getByText('Mixed').waitFor({ timeout: 30000 });
  await page.evaluate(() => window.__setDemoZoom?.(1.04, '75%', '44%'));
  await glideToLocator(page.locator('.verdict-badge'));
  await waitUntilTotal(seg3Start + segById.seg3.duration_s - 0.5);
  await page.evaluate(() => window.__setDemoZoom?.(1));
  await waitUntilTotal(cursorTargetSec);
  timeline.push({ id: 'seg3', audio_start_s: seg3Start, audio_dur_s: segById.seg3.duration_s });

  // Segment 4: How It Works & Limits
  const seg4Start = elapsedSec();
  cursorTargetSec = seg4Start + segById.seg4.duration_s + 0.2;
  await smoothScrollTo('#how-it-works', 'start');
  await page.waitForTimeout(3500);
  await smoothScrollTo('#limits', 'start');
  await glideToLocator(page.locator('.limit-row').first());
  await waitUntilTotal(cursorTargetSec);
  timeline.push({ id: 'seg4', audio_start_s: seg4Start, audio_dur_s: segById.seg4.duration_s });

  // Segment 5: Footer & Run Instructions
  const seg5Start = elapsedSec();
  cursorTargetSec = seg5Start + segById.seg5.duration_s + 0.3;
  await smoothScrollTo('footer.site-footer', 'end');
  await glideToLocator(page.getByRole('link', { name: 'Source on GitHub' }));
  await waitUntilTotal(cursorTargetSec);
  timeline.push({ id: 'seg5', audio_start_s: seg5Start, audio_dur_s: segById.seg5.duration_s });

  const totalSec = elapsedSec();
  const videoPath = await page.video().path();
  await context.close();
  await browser.close();
  browser = null;

  const manifest = {
    raw_video_path: videoPath,
    total_duration_s: totalSec,
    timeline,
    segments: segmentsMeta,
  };
  const manifestPath = join(videoDir, 'recording_manifest.json');
  writeFileSync(manifestPath, JSON.stringify(manifest, null, 2), 'utf8');
  console.log(`Recorded ${totalSec}s demo walkthrough -> ${videoPath}`);
  console.log(`Manifest saved -> ${manifestPath}`);
} finally {
  if (browser) await browser.close().catch(() => {});
  apiProc.kill();
  viteProc.kill();
}
