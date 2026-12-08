import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import path from 'node:path';
import { setTimeout as pause } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const chromePath = process.argv[2] ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const suite = process.argv[3] ?? 'latex_delimiters';
assert.match(suite, /^[a-z0-9_]+$/);
const output = path.join(root, 'data', 'eval', suite);
const plainOnly = process.argv[4] === '--plain-text';
const allFixtures = JSON.parse(await readFile(path.join(output, 'browser_fixtures.json'), 'utf8'));
const fixtures = plainOnly ? allFixtures.filter(row => row.expectedFractions && !/\\[\[(]|\$/.test(row.response.answer))
  : allFixtures;
assert.ok(fixtures.length, 'No matching browser fixtures.');
const mathJaxCdn = 'https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js';
const mathJaxAssets = process.env.MATHRAG_EVAL_MATHJAX_ASSETS;
const appHtml = await readFile(path.join(root, 'app', 'index.html'), 'utf8');
const html = mathJaxAssets ? appHtml.replace(mathJaxCdn, '/mathjax/tex-mml-chtml.js') : appHtml;
const cache = path.resolve(root, '.cache');
await mkdir(cache, { recursive: true });
const profile = await mkdtemp(path.join(cache, 'latex-browser-'));
let fixture;
const server = createServer(async (req, res) => {
  const asset = req.url?.match(/^\/mathjax\/(tex-mml-chtml\.js|output\/chtml\/fonts\/woff-v2\/[\w.-]+\.woff)$/);
  if (mathJaxAssets && asset) {
    const content = await readFile(path.join(mathJaxAssets, asset[1])).catch(() => null);
    if (content) {
      res.writeHead(200, { 'Content-Type': asset[1].endsWith('.woff') ? 'font/woff' : 'text/javascript' }).end(content);
    } else {
      res.writeHead(404).end();
    }
    return;
  }
  if (req.url === '/api/chat' && req.method === 'POST') {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    if (body.query !== fixture.query || body.teaching !== 'stepwise') {
      res.writeHead(400, { 'Content-Type': 'application/json' }).end('{"detail":"Unexpected replay request"}');
      return;
    }
    res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(fixture.response));
    return;
  }
  if (req.url === '/') {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }).end(html);
    return;
  }
  res.writeHead(404).end();
});
server.listen(0, '127.0.0.1');
await once(server, 'listening');
const chrome = spawn(chromePath, [
  '--headless=new', '--disable-gpu', '--no-first-run', '--remote-debugging-port=0',
  '--window-size=1440,1200', '--user-data-dir=' + profile, 'about:blank',
], { windowsHide: true, stdio: 'ignore' });

async function waitFor(message, check, timeout = 25000) {
  const deadline = Date.now() + timeout;
  do {
    const value = await check();
    if (value) return value;
    await pause(100);
  } while (Date.now() < deadline);
  throw new Error(message);
}

const pending = new Map();
let sequence = 0;
let socket;

function send(method, params = {}) {
  const id = ++sequence;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params }));
  });
}

async function evaluate(expression) {
  const { result, exceptionDetails } = await send('Runtime.evaluate', {
    expression, awaitPromise: true, returnByValue: true,
  });
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
  return result.value;
}

function fractionValues(tex) {
  const values = [...tex.matchAll(/\\(?:frac|dfrac|tfrac)\s*(?:\{(\d+)\}|(\d))\s*(?:\{(\d+)\}|(\d))/g)]
    .map(match => (match[1] ?? match[2]) + '/' + (match[3] ?? match[4]));
  values.push(...[...tex.matchAll(/\b(\d+)\s*\/\s*(\d+)\b/g)].map(match => match[1] + '/' + match[2]));
  return values;
}

try {
  const discovery = await waitFor('Chrome did not expose a debugging port.', async () => {
    if (chrome.exitCode !== null) throw new Error('Chrome exited with ' + chrome.exitCode);
    return (await readFile(path.join(profile, 'DevToolsActivePort'), 'utf8').catch(() => '')).split('\n')[0];
  });
  const debugUrl = 'http://127.0.0.1:' + discovery;
  const targets = await (await fetch(debugUrl + '/json/list')).json();
  socket = new WebSocket(targets.find(target => target.type === 'page').webSocketDebuggerUrl);
  await once(socket, 'open');
  socket.addEventListener('message', ({ data }) => {
    const { id, result, error } = JSON.parse(data);
    const call = pending.get(id);
    if (!call) return;
    pending.delete(id);
    if (error) call.reject(new Error(error.message));
    else call.resolve(result);
  });
  await send('Page.navigate', { url: 'http://127.0.0.1:' + server.address().port + '/' });
  await waitFor('The app did not load its send function.', () => evaluate('typeof send === "function"'));
  const version = plainOnly ? null : await waitFor('The app did not load its MathJax renderer.', () =>
    evaluate('typeof MathJax !== "undefined" && MathJax.startup?.document && MathJax.version'));
  const results = [];
  for (fixture of fixtures) {
    try {
      await evaluate('document.getElementById("clearBtn").click();' +
        'document.getElementById("mode").value = "explain";document.getElementById("teaching").value = "stepwise";' +
        'document.getElementById("input").value = ' + JSON.stringify(fixture.query) + '; send()');
      const observed = await waitFor('No typeset math in ' + fixture.id, () => evaluate(
        '(' + (() => {
          const bubble = document.querySelector('.bot .bubble');
          const items = window.MathJax?.startup?.document?.getMathItemsWithin(bubble) ?? [];
          // Record plain-text answers without waiting for a MathJax item that cannot appear.
          if (!items.length && (!bubble.querySelector('.badge') || /\\[\[(]|\$/.test(bubble.textContent))) return null;
          return items.every(item => item.typesetRoot?.isConnected) ? {
            tex: items.map(item => item.math),
            rendered: bubble.querySelectorAll('mjx-container').length,
            errors: bubble.querySelectorAll('mjx-merror').length,
            bareCommandVisible: /\\(?:frac|dfrac|tfrac|binom|cdot|times|cap|mid|overrightarrow|overleftarrow|vec|triangle|Rightarrow|Leftrightarrow|begin|end)\b/.test(bubble.textContent),
            text: bubble.textContent,
            sidebar: document.getElementById('citations').textContent,
          } : null;
        }).toString() + ')()'));
      const fractions = [...new Set(observed.tex.flatMap(fractionValues))];
      const missing = (fixture.expectedFractions ?? []).filter(value => !fractions.includes(value));
      const missingText = (fixture.expectedText ?? []).filter(value => !observed.text.includes(value));
      const steps = new Map([...observed.text.matchAll(/第(\d+)步：(.*?)(?=第\d+步：|$)/gs)]
        .map(([, number, text]) => [Number(number), text]));
      const missingStepText = (fixture.expectedSteps ?? []).filter(({ number, text }) => !steps.get(number)?.includes(text));
      const mismatchedCitations = (fixture.expectedCitations ?? []).filter(({ number, ids }) => {
        const step = steps.get(number);
        if (step === undefined) return true;
        const displayedIds = [...step.matchAll(/\[证据\s*[:：]\s*([\w.-]+)\s*\]/g)].map(match => match[1]);
        return JSON.stringify(ids) !== JSON.stringify(displayedIds);
      });
      const plain = fractionValues(observed.text);
      const sameMath = fixture.expectedMath ? JSON.stringify(fixture.expectedMath) === JSON.stringify(observed.tex) : undefined;
      const missingMath = (fixture.expectedMathContains ?? []).filter(tex => !observed.tex.includes(tex));
      const unexpectedSidebar = (fixture.expectedSidebarExcludes ?? []).filter(text => observed.sidebar.includes(text));
      const rendered = observed.errors === 0 && !observed.bareCommandVisible
        && observed.rendered > 0 && observed.rendered === observed.tex.length;
      results.push({
        id: fixture.id, formulas: observed.rendered, fractions, math_errors: observed.errors,
        bare_command_visible: observed.bareCommandVisible, rendering_ok: rendered,
        missing_expected_fractions: missing, missing_expected_text: missingText,
        expected_fractions_in_plain_text: missing.filter(value => plain.includes(value)),
        ...(fixture.expectedSteps ? { missing_step_text: missingStepText } : {}),
        ...(fixture.expectedCitations ? { mismatched_citations: mismatchedCitations } : {}),
        ...(fixture.expectedMathContains ? { missing_expected_math: missingMath } : {}),
        ...(fixture.expectedSidebarExcludes ? { unexpected_sidebar_text: unexpectedSidebar } : {}),
        existing_formulas_preserved: sameMath,
        passed: rendered && missing.length === 0 && missingText.length === 0 && missingStepText.length === 0
          && mismatchedCitations.length === 0 && missingMath.length === 0 && unexpectedSidebar.length === 0
          && sameMath !== false,
      });
    } catch (error) {
      results.push({ id: fixture.id, passed: false, error: error.message });
    }
  }
  const evidence = plainOnly ? 'browser_plain_text.json' : 'browser_results.json';
  await writeFile(path.join(output, evidence), JSON.stringify({ mathjax: version, results }, null, 2) + '\n');
  console.log(JSON.stringify(results));
  const passed = row => plainOnly ? row.formulas === 0 && row.missing_expected_text.length === 0
    && row.expected_fractions_in_plain_text.length === row.missing_expected_fractions.length : row.passed;
  if (results.some(row => !passed(row))) process.exitCode = 1;
} finally {
  if (socket?.readyState === WebSocket.OPEN) {
    await Promise.race([send('Browser.close').catch(() => {}), pause(1500)]);
    socket.close();
  }
  if (chrome.exitCode === null && chrome.signalCode === null) {
    const done = once(chrome, 'exit');
    chrome.kill();
    await done;
  }
  server.close();
  const resolvedProfile = await realpath(profile);
  assert.equal(path.dirname(resolvedProfile), await realpath(cache));
  assert.ok(path.basename(resolvedProfile).startsWith('latex-browser-'));
  await rm(resolvedProfile, { recursive: true, force: true, maxRetries: 4, retryDelay: 250 });
}
