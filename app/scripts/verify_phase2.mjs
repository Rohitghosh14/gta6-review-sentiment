import { spawn, execFileSync } from 'node:child_process';
import { mkdirSync } from 'node:fs';
import { join, resolve } from 'node:path';

const repoRoot = resolve(import.meta.dirname, '..', '..');
const appDir = join(repoRoot, 'app');
const frontendDir = join(appDir, 'frontend');
const viteBin = join(frontendDir, 'node_modules', 'vite', 'bin', 'vite.js');
const sloplint = join(process.env.USERPROFILE, '.agents', 'skills', 'hallmark', 'scripts', 'sloplint.mjs');
const artifactRoot = 'C:\\Users\\rohit\\.gemini\\antigravity\\brain\\421787ec-050d-4e32-862d-7103309c2d5f';
const outDir = join(artifactRoot, 'phase2');
const scratchDir = join(artifactRoot, 'scratch');
mkdirSync(outDir, { recursive: true });
mkdirSync(scratchDir, { recursive: true });

const npmGlobalRoot = execFileSync(process.platform === 'win32' ? 'npm.cmd' : 'npm', ['root', '-g'], {
  encoding: 'utf8',
  shell: process.platform === 'win32',
}).trim();
const pwCliJs = join(npmGlobalRoot, '@playwright', 'cli', 'playwright-cli.js');
const venvPython = join(repoRoot, '.venv', 'Scripts', 'python.exe');

const server = spawn(process.execPath, [viteBin, 'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort'], {
  cwd: frontendDir,
  stdio: ['ignore', 'pipe', 'pipe'],
});
let logs = '';
server.stdout.on('data', (d) => { logs += d.toString(); });
server.stderr.on('data', (d) => { logs += d.toString(); });

async function waitForServer(url) {
  for (let i = 0; i < 40; i++) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {}
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Server did not respond at ${url}\nLogs:\n${logs}`);
}

function run(cmd, args, cwd = appDir) {
  try {
    return execFileSync(cmd, args, { cwd, encoding: 'utf8' });
  } catch (err) {
    return (err.stdout || '') + '\n' + (err.stderr || '') + `\n[exit ${err.status}]`;
  }
}

function extractEvalJson(raw) {
  const m = raw.match(/### Result\s*\r?\n([\s\S]*?)(?:\r?\n### |\s*$)/);
  if (!m) {
    throw new Error(`Could not parse playwright-cli eval result:\n${raw}`);
  }
  return JSON.parse(m[1].trim());
}

function computePixelContrast(bgPngPath, metrics) {
  const pyCode = `
import json, sys
import numpy as np
from PIL import Image

img = np.asarray(Image.open(sys.argv[1]).convert('RGB'), dtype=np.float64) / 255.0
meta = json.loads(sys.argv[2])
dpr = float(meta.get('dpr') or 1.0)

def rel_lum(rgb):
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]

def check_box(box, fg_rgb):
    h, w, _ = img.shape
    x0 = max(0, int(box['left'] * dpr))
    y0 = max(0, int(box['top'] * dpr))
    x1 = min(w, int((box['right']) * dpr))
    y1 = min(h, int((box['bottom']) * dpr))
    patch = img[y0:y1, x0:x1]
    fg_arr = np.array(fg_rgb, dtype=np.float64) / 255.0
    fg_lum = float(rel_lum(fg_arr))
    bg_lum = rel_lum(patch)
    hi = np.maximum(fg_lum, bg_lum)
    lo = np.minimum(fg_lum, bg_lum)
    ratios = (hi + 0.05) / (lo + 0.05)
    return {
        'pixels': int(ratios.size),
        'min': round(float(ratios.min()), 2),
        'p05': round(float(np.percentile(ratios, 5)), 2),
        'median': round(float(np.median(ratios)), 2),
    }

out = {
    'h1': check_box(meta['h1Rect'], meta['h1Rgb']),
    'lede': check_box(meta['ledeRect'], meta['ledeRgb']),
    'btn': round(float(meta['btnContrast']), 2),
    'toolHeight': meta['toolHeight'],
    'submitBottomWithinAnalyser': meta['submitBottomWithinAnalyser'],
    'resultBottomWithinAnalyser': meta['resultBottomWithinAnalyser'],
    'maxModelRightDelta': meta['maxModelRightDelta'],
    'docOverflowX': meta['docOverflowX'],
}
print(json.dumps(out))
`;
  const raw = execFileSync(venvPython, ['-c', pyCode, bgPngPath, JSON.stringify(metrics)], {
    cwd: repoRoot,
    encoding: 'utf8',
  });
  return JSON.parse(raw.trim());
}

async function measureHeroContrast(pw, label) {
  const script = `() => {
    const h1 = document.querySelector('.hero-headline');
    const lede = document.querySelector('.hero-lede');
    const btn = document.querySelector('.btn-primary');
    const copy = document.querySelector('.hero-copy');
    const parseRgb = (s) => s.match(/[\\d.]+/g).slice(0, 3).map(Number);
    const lin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    const lum = (rgb) => {
      const s = rgb.map((v) => v / 255);
      return 0.2126 * lin(s[0]) + 0.7152 * lin(s[1]) + 0.0722 * lin(s[2]);
    };
    const cr = (a, b) => (Math.max(lum(a), lum(b)) + 0.05) / (Math.min(lum(a), lum(b)) + 0.05);
    const btnFg = parseRgb(getComputedStyle(btn).color);
    const btnBg = parseRgb(getComputedStyle(btn).backgroundColor);
    const h1Rgb = parseRgb(getComputedStyle(h1).color);
    const ledeRgb = parseRgb(getComputedStyle(lede).color);
    const maxModelRightDelta = Math.max(
      ...Array.from(document.querySelectorAll('.model-option')).map((el) =>
        Math.round(el.getBoundingClientRect().right - document.documentElement.clientWidth)
      )
    );
    const metrics = {
      dpr: window.devicePixelRatio || 1,
      h1Rect: h1.getBoundingClientRect().toJSON(),
      ledeRect: lede.getBoundingClientRect().toJSON(),
      h1Rgb,
      ledeRgb,
      btnContrast: cr(btnFg, btnBg),
      toolHeight: Math.round(document.querySelector('#analyser').getBoundingClientRect().height),
      submitBottomWithinAnalyser: Math.round(
        document.querySelector('#analyser .submit-bar').getBoundingClientRect().bottom -
        document.querySelector('#analyser').getBoundingClientRect().top
      ),
      resultBottomWithinAnalyser: Math.round(
        document.querySelector('#analyser .tool-output-col').getBoundingClientRect().bottom -
        document.querySelector('#analyser').getBoundingClientRect().top
      ),
      maxModelRightDelta,
      docOverflowX: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    };
    copy.style.visibility = 'hidden';
    return metrics;
  }`;
  const metricsRaw = pw(['eval', script]);
  const metrics = extractEvalJson(metricsRaw);
  const bgPngPath = join(scratchDir, `hero-bg-${label}.png`);
  pw(['screenshot', `--filename=${bgPngPath}`]);
  pw(['eval', "() => { document.querySelector('.hero-copy').style.visibility = ''; return true; }"]);
  await new Promise((r) => setTimeout(r, 150));
  const summary = computePixelContrast(bgPngPath, metrics);
  console.log(`=== CONTRAST & METRICS (${label}) ===`);
  console.log(JSON.stringify(summary, null, 2));
  return summary;
}

try {
  await waitForServer('http://127.0.0.1:4173/');
  const files = [
    join(frontendDir, 'src', 'styles', 'tokens.css'),
    join(frontendDir, 'src', 'styles', 'base.css'),
    join(frontendDir, 'src', 'App.tsx'),
    join(frontendDir, 'index.html'),
  ];

  console.log('=== SLOPLINT MERGED DESIGN ===');
  const sloplintOut = run(process.execPath, [sloplint, ...files, '--genre', 'atmospheric', '--scope', 'page', '--url', 'http://127.0.0.1:4173/']);
  console.log(sloplintOut);

  console.log('=== PLAYWRIGHT SCREENSHOTS ===');
  const pw = (args) => run(process.execPath, [pwCliJs, ...args], appDir);
  console.log(pw(['open', 'http://127.0.0.1:4173/', '--browser', 'chrome']));

  pw(['resize', '1440', '900']);
  await new Promise((r) => setTimeout(r, 700));
  console.log(pw(['screenshot', `--filename=${join(outDir, 'merged-1440-hero.png')}`]));
  console.log(pw(['screenshot', '--full-page', `--filename=${join(outDir, 'merged-1440-full.png')}`]));
  const c1440 = await measureHeroContrast(pw, '1440x900');

  pw(['eval', "() => { document.querySelector('#analyser').scrollIntoView({ behavior: 'instant' }); return true; }"]);
  await new Promise((r) => setTimeout(r, 300));
  console.log(pw(['screenshot', `--filename=${join(outDir, 'merged-1440-tool.png')}`]));

  pw(['resize', '390', '844']);
  pw(['eval', '() => { window.scrollTo(0, 0); return true; }']);
  await new Promise((r) => setTimeout(r, 500));
  console.log(pw(['screenshot', `--filename=${join(outDir, 'merged-390-hero.png')}`]));
  console.log(pw(['screenshot', '--full-page', `--filename=${join(outDir, 'merged-390-full.png')}`]));
  const c390 = await measureHeroContrast(pw, '390x844');
  console.log(pw(['close']));

  for (const [label, c] of [['1440x900', c1440], ['390x844', c390]]) {
    if (c.h1.min < 4.5 || c.lede.min < 4.5 || c.btn < 4.5) {
      throw new Error(`Contrast below 4.5:1 at ${label}: ${JSON.stringify(c)}`);
    }
    if (c.docOverflowX > 0 || c.maxModelRightDelta > 0) {
      throw new Error(`Horizontal overflow at ${label}: ${JSON.stringify(c)}`);
    }
  }
  if (c1440.submitBottomWithinAnalyser > 890 || c1440.resultBottomWithinAnalyser > 890) {
    throw new Error(`1440x900 tool workbench exceeds single-viewport height: ${JSON.stringify(c1440)}`);
  }
} finally {
  server.kill();
}
