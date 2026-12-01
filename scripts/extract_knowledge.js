// 从 math-atlas 的 inline script 中提取知识点数组，输出 JSON
const fs = require('fs');
const path = require('path');

const htmlPath = path.join(__dirname, '..', 'data', 'raw', 'knowledge', 'math-atlas', 'index.html');
const outPath = path.join(__dirname, '..', 'data', 'processed', 'knowledge_raw.json');

const html = fs.readFileSync(htmlPath, 'utf8');
const script = html.match(/<script[^>]*>([\s\S]*?)<\/script>/)[1];

function findArrayStart(script, name) {
  const re = new RegExp('const\\s+' + name + '\\s*=\\s*\\[');
  const m = re.exec(script);
  if (!m) return -1;
  return m.index + m[0].length - 1; // 指向 '['
}

function extractBalanced(script, start) {
  let depth = 0;
  let i = start;
  for (; i < script.length; i++) {
    const c = script[i];
    if (c === '[') depth++;
    else if (c === ']') {
      depth--;
      if (depth === 0) {
        i++;
        break;
      }
    } else if (c === "'" || c === '"' || c === '`') {
      const q = c;
      i++;
      while (i < script.length && script[i] !== q) {
        if (script[i] === '\\') i++;
        i++;
      }
    }
  }
  return script.slice(start, i);
}

const names = ['juniorVolumes', 'seniorVolumes', 'juniorPoints', 'seniorPoints', 'bridges'];
const out = {};
for (const name of names) {
  const start = findArrayStart(script, name);
  if (start < 0) {
    out[name] = null;
    continue;
  }
  const arrText = extractBalanced(script, start);
  try {
    out[name] = eval('(' + arrText + ')');
  } catch (e) {
    out[name] = { error: String(e) };
  }
}

fs.writeFileSync(outPath, JSON.stringify(out, null, 1), 'utf8');
for (const k of Object.keys(out)) {
  const v = out[k];
  console.log(k + ': ' + (Array.isArray(v) ? v.length + ' items' : 'N/A'));
}
console.log('saved: ' + outPath);
