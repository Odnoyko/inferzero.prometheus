# `/v1/stack/*`: what the web UI asks the router for

The engine itself knows nothing about modes, statistics or benchmark results. The web UI asks a router in front of it
(the author's `inferzero-router`, which also starts the engine in Normal / Flash / Max). Anything that serves these
paths works; where they are missing the UI shows "not available" and the rest of it is unaffected.

| Request | Answer |
|---|---|
| `GET /v1/stack/mode` | `{model, title, loaded, mode: "normal"\|"flash"\|"max", modes: [...], last_tps, live: [{src, model, phase: "prefill"\|"decode", tokens, tps, seconds}], context: {used, max}}`; `live` lists every request running now, from any client |
| `POST /v1/stack/mode` `{mode}` | switches (restarts the model, about 25 s), same answer as GET |
| `GET /v1/stack/stats?days=N` | `{requests, chats, tokens, prompt_tokens, think_tokens, tps, by_mode, by_model, series: [{ts, tps, mode}], latest: [...]}` from a log with one JSON line per finished request: `{ts, model, mode, prompt, completion, think, key, src, tps, prefill_s}` |
| `GET /v1/stack/benchmarks` | the models and a summary of their results |
| `GET /v1/stack/benchmarks/<model>` | the model's benchmarks, per mode |
| `GET /v1/stack/benchmarks/<model>/<benchmark>` | one report: the latest run per mode, all runs, the raw file |
| `POST /v1/stack/benchmarks/import` `{model, data}` | adds the runs of a benchmark file |

A benchmark file (one per model and benchmark, `<model>/<benchmark>.json`):

```json
{"model": "qwen4-iq2-inferzero",
 "benchmark": {"id": "short-80", "title": "80 short tasks", "desc": "...", "kind": "score", "primary": true},
 "runs": [{"date": "2026-12-19", "mode": "flash", "engine": "c79d8ae4", "score": 77, "total": 80, "seconds": 267,
           "tps": 91.0, "accepted": 89.7, "limit": false,
           "items": [{"name": "Rust", "score": 27, "total": 30}], "series": [[minute, score], ...]}]}
```

`kind: "speed"` runs carry `prefill`, `gen` (tok/s) and `kl` instead of a score. The results of the Qwen4 tests in this
repository are in this format in `bench/quality/` terms; the UI's "Import results" takes such a file.
