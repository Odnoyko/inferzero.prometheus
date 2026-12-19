// node speed.mjs [label]   Speed on a long prompt: prefill and generation tokens/s of a running server (PORT, MODEL as in bench.mjs).
// The prompt is built from a fixed text (about 6.5k tokens), so runs are comparable; each run starts with its own number, so the prompt cache cannot help; the answer is cut at 300 tokens.
// Prefill = prompt tokens / time to the first token; generation = tokens after the first / time they took. Three runs, median.
const PORT = process.env.PORT || 8101, MODEL = process.env.MODEL || 'qwen4-iq2-inferzero', label = process.argv[2] || '';
const para = 'The expert cache keeps the most used experts in video memory; the rest stream over PCIe when a token needs them. ';
let text = ''; for (let i = 0; i < 152; i++) text += `${i + 1}. ${para}Layer ${i % 40} routes to experts ${(i * 7) % 128} and ${(i * 13) % 128}.\n`;
const once = async (n) => {
  const t0 = performance.now(); const r = await fetch(`http://127.0.0.1:${PORT}/v1/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: MODEL, stream: true, stream_options: { include_usage: true }, max_tokens: 300, temperature: 0, enable_thinking: false,
      messages: [{ role: 'user', content: `Document ${n} (a different number each run: the prompt cache must not help).\n` + text + '\nSummarize the text above in three sentences.' }] }) });
  let first = 0, last = 0, usage = null, buf = '';
  for await (const ch of r.body) { buf += Buffer.from(ch).toString(); let i;
    while ((i = buf.indexOf('\n\n')) >= 0) { const ev = buf.slice(0, i); buf = buf.slice(i + 2);
      for (const l of ev.split('\n')) { if (!l.startsWith('data:') || l.includes('[DONE]')) continue; let d; try { d = JSON.parse(l.slice(5)); } catch { continue; }
        if (d.usage) usage = d.usage; const c = d.choices?.[0]?.delta; if (c && (c.content || c.reasoning_content)) { const t = performance.now(); if (!first) first = t; last = t; } } } }
  const pt = usage?.prompt_tokens || 0, ct = usage?.completion_tokens || 0;
  return { prefill: pt / ((first - t0) / 1000), gen: (ct - 1) / ((last - first) / 1000), pt, ct };
};
const runs = []; for (let n = 1; n <= 3; n++) runs.push(await once(n));
const med = (k) => runs.map((x) => x[k]).sort((a, b) => a - b)[1];
console.log(JSON.stringify({ label, prompt_tokens: runs[0].pt, prefill_tok_s: Math.round(med('prefill')), gen_tok_s: +med('gen').toFixed(1), runs }, null, 1));
