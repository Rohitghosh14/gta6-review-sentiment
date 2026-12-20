import { execFileSync, spawn } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const passLabel = process.argv[2] || 'pass2';
const repoRoot = resolve(import.meta.dirname, '..', '..');
const frontendDir = join(repoRoot, 'app', 'frontend');
const viteBin = join(frontendDir, 'node_modules', 'vite', 'bin', 'vite.js');
const venvPython = join(repoRoot, '.venv', 'Scripts', 'python.exe');
const artifactRoot = 'C:\\Users\\rohit\\.gemini\\antigravity\\brain\\421787ec-050d-4e32-862d-7103309c2d5f';
const outDir = join(artifactRoot, 'qa', passLabel);
mkdirSync(outDir, { recursive: true });
const reportPath = join(outDir, 'lighthouse-mobile.json');

const npmGlobalRoot = execFileSync(process.platform === 'win32' ? 'npm.cmd' : 'npm', ['root', '-g'], {
  encoding: 'utf8',
  shell: process.platform === 'win32',
}).trim();
const lhCli = join(npmGlobalRoot, 'lighthouse', 'cli', 'index.js');
const { chromium } = await import(pathToFileURL(join(npmGlobalRoot, '@playwright', 'cli', 'node_modules', 'playwright', 'index.mjs')).href);

const chromeCandidates = [
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
  chromium.executablePath(),
];
const chromePath = chromeCandidates.find((p) => p && existsSync(p));
if (!chromePath) {
  throw new Error('Could not locate Chrome executable for Lighthouse');
}

const apiProc = spawn(venvPython, ['-m', 'uvicorn', 'app.api.main:app', '--host', '127.0.0.1', '--port', '8000', '--log-level', 'warning'], {
  cwd: repoRoot,
  stdio: ['ignore', 'pipe', 'pipe'],
});
const server = spawn(process.execPath, [viteBin, 'preview', '--host', '127.0.0.1', '--port', '4173', '--strictPort'], {
  cwd: frontendDir,
  stdio: ['ignore', 'pipe', 'pipe'],
});

async function waitForHttp(url) {
  for (let i = 0; i < 240; i++) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {}
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Server unavailable: ${url}`);
}

try {
  await waitForHttp('http://127.0.0.1:8000/health');
  await waitForHttp('http://127.0.0.1:4173/');
  execFileSync(
    process.execPath,
    [
      lhCli,
      'http://127.0.0.1:4173/',
      '--output=json',
      `--output-path=${reportPath}`,
      '--only-categories=performance,accessibility,best-practices,seo',
      '--chrome-flags=--headless=new --no-sandbox',
      '--quiet',
    ],
    {
      cwd: repoRoot,
      encoding: 'utf8',
      env: { ...process.env, CHROME_PATH: chromePath },
    }
  );
  const data = JSON.parse(readFileSync(reportPath, 'utf8'));
  const cats = data.categories;
  const scores = {
    performance: Math.round((cats.performance?.score ?? 0) * 100),
    accessibility: Math.round((cats.accessibility?.score ?? 0) * 100),
    bestPractices: Math.round((cats['best-practices']?.score ?? 0) * 100),
    seo: Math.round((cats.seo?.score ?? 0) * 100),
  };
  console.log('LIGHTHOUSE MOBILE SCORES:', JSON.stringify(scores));
  for (const [k, v] of Object.entries(cats)) {
    const failedAudits = Object.values(data.audits).filter(
      (a) => v.auditRefs.some((r) => r.id === a.id && r.weight > 0) && a.score !== null && a.score < 0.9
    );
    if (failedAudits.length > 0) {
      console.log(`Lighthouse ${k} findings:`, failedAudits.map((a) => `${a.id} (${a.score}): ${a.title}`));
    }
  }
} finally {
  apiProc.kill();
  server.kill();
}
