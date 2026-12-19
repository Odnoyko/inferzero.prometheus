# Flash mode (Qwen4 35B-A3B on the A770)

**Normal** is the exact engine: its output is identical to the unpatched one. **Flash** turns on faster kernels that
change the answer a little. Both exist in the same binary; the mode is a set of environment variables.

| Mode | Environment |
|---|---|
| Normal | `ARC_HC_Q4_UP=0 ARC_HC_EXACT4=1 ARC_PRECISE_MT=1 ARC_IQ_DOWN=1 ARC_FULL_POOL=1 ARC_ATTN_PLAN=vb=1 ARC_HC_SG=1 ARC_PROMPT_LAYERS=1` |
| Flash | `ARC_FN_PRECISE=0 ARC_H8=1 ARC_HC_Q4_UP=1` (plus `ARC_IQ_DOWN=1 ARC_FULL_POOL=1 ARC_HC_SG=1 ARC_PROMPT_LAYERS=1`, which are exact) |
| Flash, closer to Normal | Flash with `ARC_HC_Q4_UP=0 ARC_HC_EXACT4=1` |

`ARC_GEMM_XW`, `ARC_XMX_FORCE`, `ARC_PRECISE_MT` and `ARC_ATTN_PLAN` made no difference to the logits on Qwen4
(bit-identical), so they are not part of the Flash definition.

## What it costs and what it gains

Engine run directly, one 6 465-token prompt, MTP with 4 drafts. KL is the difference of the next-token distribution from
Normal after the prompt (0 = identical); "first tokens equal" is how many of the first 120 generated tokens match
Normal's.

| Variant | KL | Prompt, tok/s | Generation, tok/s | First tokens equal |
|---|---|---|---|---|
| Normal | 0 | ~880 | ~78 | 120 of 120 |
| **Flash** | 0.022 | ~1 480 | ~94 | 1 of 120 |
| Flash, closer to Normal | 0.0055 | ~1 130 | ~89 | 14 of 120 |
| Flash with `ARC_FN_PRECISE=1` | 0.0135 | ~805 | ~70 | - |

`ARC_HC_Q4_UP=1` is where most of the difference comes from. After about a hundred tokens the two modes write different
text, which is normal for a changed numeric path; what matters is whether the answers are as good. That is tested on
hidden-test tasks (below). It is one to three runs per cell, mine, so read it as a hint, not a measurement of the model.

| Test | Normal | Flash |
|---|---|---|
| 80 short tasks (30 JavaScript, 30 Rust, 20 logic), [bench/quality](../bench/quality/README.md) | 77/80 | 77, 77, 76 (three seeds) |
| ColorUtils to Rust, 640 hidden cases, 30 minute limit | 640/640 in 19 min | 632/640, stuck from minute 9 until the limit |
| the same, Flash closer to Normal | - | 640/640 in 6.3 min |
| TimeTrackingService to Rust, 68 scenarios | (see the README) | 68/68 in 29 min through the router (OpenCode agent) |

Flash's failing ColorUtils functions were `hexToRgb` 38/40, `getContrastTextColor` 39, `saturate` 38,
`getContrastRatio` 39 and `mix` 38: edge cases of hex parsing and colour mixing, which a small numeric difference
can tip. If you work on code like that, use Normal or the closer variant.

Throughput in the 80-task runs (generation, average over all answers): Normal 75.9, Flash 87-93 tok/s.

## Turning it on

With the stack in `local-llm-stack` the model name decides: `qwen4-iq2-inferzero` is Normal,
`qwen4-iq2-inferzero-flash` is Flash and `-max` takes normal GPU priority without pauses. The web UI's Settings has a
switch for it; changing the mode restarts the model (about 25 s). Without the stack, start `bin/serverz` with the
environment above (`bench/quality/run.sh flash` does exactly that for the benchmark).
