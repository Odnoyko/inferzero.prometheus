// node bench.mjs <mode-label> [--selftest]
// Sends the 80 tasks (30 JavaScript + 30 Rust problems with hidden tests, 20 logic questions) one by one to a running server and
// grades the answers. Env: PORT (8101), MODEL (the served alias, qwen4-iq2-inferzero), SEED (42), CAP_MIN (40), TAG (suffix of the
// results file), OUT (folder for results-<mode>.json, default ./results). --selftest checks the graders without a server.
// Needs node 20+ and rustc.
import fs from 'node:fs'; import path from 'node:path'; import os from 'node:os'; import { spawnSync } from 'node:child_process';
import { problems, logic } from './tasks.mjs'; import { rustSig, jsSig, rustTest } from './gen.mjs';
const mode = process.argv[2], selftest = process.argv.includes('--selftest'), CAP = (Number(process.env.CAP_MIN) || 40) * 60e3;
const API = `http://127.0.0.1:${process.env.PORT || 8101}/v1/chat/completions`, work = fs.mkdtempSync(path.join(os.tmpdir(), 'bench-'));
const SYS = 'You are a precise programmer and problem solver. Be concise.';
const ask = async (user) => { const t = Date.now(); const r = await fetch(API, { method: 'POST', headers: { 'content-type': 'application/json' }, signal: AbortSignal.timeout(240000),
  body: JSON.stringify({ model: process.env.MODEL || 'qwen4-iq2-inferzero', messages: [{ role: 'system', content: SYS }, { role: 'user', content: user }], max_tokens: 3000, temperature: 0.2, top_p: 0.9, seed: Number(process.env.SEED) || 42, enable_thinking: true, thinking_budget_tokens: 256 }) });
  const j = await r.json(); return { text: j.choices?.[0]?.message?.content ?? '', toks: j.usage?.completion_tokens ?? 0, sec: (Date.now() - t) / 1000 }; };
const block = (t, langs) => { const re = /```([a-zA-Z]*)\n([\s\S]*?)```/g; let m, best = null; while ((m = re.exec(t))) if (!best || langs.includes(m[1].toLowerCase()) || best.l === '') best = { l: m[1].toLowerCase(), c: m[2] }; return best ? best.c : null; };
const ex = p => p.cases.slice(0, 2).map((c, i) => `${p.name}(${c.map(v => JSON.stringify(v)).join(', ')}) = ${JSON.stringify(p.expected[i])}`).join('\n');
const gradeJs = (p, code) => { if (!code) return { ok: false, why: 'no code' };
  const f = path.join(work, 'sol.js'); fs.writeFileSync(f, code + `\n;{const __c=${JSON.stringify(p.cases)},__e=${JSON.stringify(p.expected)};let __p=0;for(let i=0;i<__c.length;i++){try{const r=${p.name}(...__c[i]);if(JSON.stringify(r)===JSON.stringify(__e[i]))__p++;}catch(e){}}console.log("@@RESULT@@"+__p+"/"+__c.length);}\n`);
  const r = spawnSync('node', [f], { encoding: 'utf8', timeout: 10000 }); const m = /@@RESULT@@(\d+)\/(\d+)/.exec(r.stdout || ''); return m ? { ok: m[1] === m[2], why: `${m[1]}/${m[2]}` } : { ok: false, why: 'run error: ' + ((r.stderr || r.error?.message || '').slice(0, 120)) }; };
const gradeRs = (p, code) => { if (!code) return { ok: false, why: 'no code' };
  code = code.replace(/\bfn\s+main\s*\(/g, '#[allow(dead_code)] fn _model_main('); const f = path.join(work, 'sol.rs');
  fs.writeFileSync(f, '#![allow(unused)]\n' + code + '\n' + rustTest(p));
  const c = spawnSync('rustc', ['--edition', '2021', '-O', '-o', path.join(work, 'sol'), f], { encoding: 'utf8', timeout: 90000 });
  if (c.status !== 0) return { ok: false, why: 'compile error: ' + (c.stderr.match(/error[^\n]*/) || [''])[0].slice(0, 120) };
  const r = spawnSync(path.join(work, 'sol'), [], { encoding: 'utf8', timeout: 10000 }); const m = /@@RESULT@@(\d+)\/(\d+)/.exec(r.stdout || ''); return m ? { ok: m[1] === m[2], why: `${m[1]}/${m[2]}` } : { ok: false, why: 'run error/timeout' }; };
const norm = s => s.toLowerCase().replace(/(?<![a-z])\s*(degrees?|minutes?|cents?|days?|handshakes?|sheep)\b/g, '').replace(/[\s$*`"'.]+/g, '').replace(/^yes.*/, 'yes');
const gradeLogic = (exp, text) => { const m = [...text.matchAll(/ANSWER:\s*(.+)/gi)].pop(); if (!m) return { ok: false, why: 'no ANSWER line' }; const a = norm(m[1]); return { ok: exp.includes(a), why: 'got ' + m[1].trim().slice(0, 40) }; };
const tasks = [];
logic.forEach(([q, a], i) => tasks.push({ id: `logic-${i + 1}`, cat: 'logic', prompt: `${q}\nThink briefly, then finish with one final line exactly of the form "ANSWER: <short answer>".`, grade: t => gradeLogic(a, t) }));
problems.forEach(p => { tasks.push({ id: `js-${p.name}`, cat: 'js', prompt: `Write a JavaScript function:\n${jsSig(p)}\n${p.desc}\nExamples:\n${ex(p)}\nReply with one \`\`\`js code block containing only the function (no tests, no console.log, no explanation).`, grade: t => gradeJs(p, block(t, ['js', 'javascript'])), ref: p });
  tasks.push({ id: `rs-${p.name}`, cat: 'rust', prompt: `Write a Rust function (standard library only):\n${rustSig(p)}\n${p.desc}\nExamples:\n${ex(p)}\nReply with one \`\`\`rust code block containing only the function and any helpers (no main, no tests, no explanation).`, grade: t => gradeRs(p, block(t, ['rust', 'rs'])), ref: p }); });
if (selftest) { let bad = 0; for (const t of tasks.filter(t => t.cat === 'js')) { const g = gradeJs(t.ref, t.ref.ref.toString().replace(/^[^(]*/, '').replace(/^/, `function ${t.ref.name}`).replace(/^function (\w+)\(([^)]*)\)\s*=>/, 'function $1($2) { return ($2.split(",")[0],0) }')); } 
  // JS self-test with real reference source
  for (const p of problems) { const src = `const ${p.name} = ${p.ref.toString()};`; const g = gradeJs(p, src); if (!g.ok) { bad++; console.log('JS ref FAIL', p.name, g.why); } }
  for (const p of problems) { const g = gradeRs(p, `${rustSig(p)} { unimplemented!() }`); console.log('rust stub', p.name, g.why); }
  console.log('selftest done, js failures', bad); process.exit(0); }
const t0 = Date.now(), out = [];
for (const t of tasks) { if (Date.now() - t0 > CAP) { out.push({ id: t.id, cat: t.cat, skipped: true }); continue; }
  let r; try { r = await ask(t.prompt); } catch (e) { out.push({ id: t.id, cat: t.cat, ok: false, why: 'request failed: ' + e.message }); console.log(t.id, 'FAIL request', e.message); continue; }
  const g = t.grade(r.text); out.push({ id: t.id, cat: t.cat, ok: g.ok, why: g.why, toks: r.toks, sec: r.sec, answer: r.text.slice(0, 1500) });
  console.log(`${((Date.now() - t0) / 60000).toFixed(1)}m ${t.id} ${g.ok ? 'PASS' : 'FAIL'} ${g.why} ${r.toks}tok ${r.sec.toFixed(1)}s`); }
const sum = {}; for (const c of ['logic', 'js', 'rust']) { const a = out.filter(o => o.cat === c); sum[c] = { pass: a.filter(o => o.ok).length, total: a.length, skipped: a.filter(o => o.skipped).length }; }
const done = out.filter(o => !o.skipped && o.toks); const res = { mode, minutes: (Date.now() - t0) / 60000, sum, toks: done.reduce((s, o) => s + o.toks, 0), genSec: done.reduce((s, o) => s + o.sec, 0), out };
const outDir = process.env.OUT || path.join(path.dirname(new URL(import.meta.url).pathname), 'results'); fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(path.join(outDir, `results-${mode}${process.env.TAG||""}.json`), JSON.stringify(res, null, 1)); console.log('SUMMARY', mode, JSON.stringify(sum), res.minutes.toFixed(1) + ' min'); fs.rmSync(work, { recursive: true, force: true });
