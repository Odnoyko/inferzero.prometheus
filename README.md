# prometheus

A fork of [inferzero](https://github.com/rizagp/inferzero) (rizagp, Apache-2.0): a from-scratch local LLM inference
engine in C++ on Level Zero, loading GGUF files directly and serving an OpenAI-, Anthropic- and Ollama-compatible API.
prometheus keeps upstream's engine and adds a patch set for one machine: **an Intel Arc A770 16 GB** (Alchemist).
Upstream's own README, with its feature list and numbers, is kept in [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md).

## Hardware support: read this first

**I develop and test prometheus on my own hardware only, and that is all I support.**

| | |
|---|---|
| GPU | Intel Arc A770 16 GB (Alchemist, DG2-512, 32 Xe-cores), kernel driver `xe`, compute runtime 26.35.39758 |
| CPU / RAM | Ryzen 5 7500F, 31 GB |
| OS | Arch Linux (Omarchy), one GPU, one model loaded at a time |

- Every speed number, every default and every patch in this repository was measured on that machine, nowhere else.
- Upstream code for other hardware (Meteor Lake / Lunar Lake / Panther Lake iGPUs, Arc B-series, Windows, NPU,
  multi-GPU) is still in the tree, but **I have not built, run or tested it since forking**, and my patches may have
  broken it. I will not debug, fix or answer questions about it.
- **Support for any other hardware is on whoever wants to use this code**: fork it, port the patches, measure on your
  card. Pull requests are welcome, but I only review what I can run. If you are not on an A770, upstream inferzero is
  very likely the better starting point.

## Models and what they do now

All numbers are mine, from December 2026, one to three runs per cell, run-to-run spread about ±4 tok/s. They are
**not independent benchmarks**. "Generation" is the average during real agent work through OpenCode (not a synthetic
loop); "peak" is the best stretch. A dash means not measured. The Qwen4 prompt speeds come from a separate server
benchmark (65 536 context, 5 GiB expert cache), the Qwen3.5 4B one from a profiled `--bench-pp 2048` run. Model files
are linked to their Hugging Face repositories.

| Model (quantization) | GPU memory | Context | Generation avg / peak, tok/s | Prompt, tok/s | Optimizations on |
|---|---|---|---|---|---|
| **Qwen4 35B-A3B** (UD-IQ2_XXS, 23.4 GB, MoE; [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) | 13.4 GiB at load, 13.8 real | 122 880 | 53-54 default sampling, 62-65 at temperature 0.2 / 78-82 | 696 (5K prompt), 671 (17K prompt) | MTP drafter, 4 drafts; expert cache 6 GB (experts streamed from SSD); `ARC_IQ_DOWN`, `ARC_HC_EXACT4`, `ARC_PRECISE_MT`, `ARC_FULL_POOL`, `ARC_HC_SG`, `ARC_PROMPT_LAYERS`, `ARC_ATTN_PLAN` (all exact: output identical to the unpatched engine) |
| **Qwen3.5 4B** (Q4_K_M; [ggml-org](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF)) | 10.7 GB | 524 288 | 72 / 99 | about 5 000 (2K prompt, profiled run) | MTP sidecar drafter; `ARC_KV_V4R=1` (4-bit KV values); H8 + XMX prompt GEMMs |
| **Qwen3.5 9B** (Q4_K_M; [unsloth](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)) | 12.7 GB | 524 288 | 59 / 89 | - | MTP drafter; `ARC_KV_V4R=1` |
| **Gemma 4 E4B** (Q4_0; [ggml-org](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF)) | 11.5 GB | 131 072 | 57 / 100 | - | MTP drafter |
| **Inkling 2 Mini** (GSQ IQ3_S; [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)) | 14.0 GB | 131 072 | 25 / 41 | - | DSpark drafter (works only at temperature 0, otherwise decoding runs without drafts) |

Why `ARC_KV_V4R=1` matters on the two dense Qwen3.5 models: without it a 512K window pushes part of the weights into
system RAM and generation drops about three times (9B: 38 to 11.8 tok/s).

### A task, not just speed

A fixed test, porting one JavaScript service to Rust with 68 hidden scenarios (agent: OpenCode, normal priority):

| Model | Result | Time |
|---|---|---|
| Qwen4 35B-A3B | 68/68 in all five runs | 14 min to 1 h 47 min; the last two (temperature 0.2, clean folder) 18-21 min |
| Inkling 2 Mini | 68/68 | 2 h (hit the time limit) |
| Qwen3.5 9B / Qwen3.5 4B | 0/68 | limit / 55 min |
| Gemma 4 E4B | binary not built | 43 min |

One run per model for all but Qwen4; this is not a ranking.

## Where the time goes on the A770

Qwen4, 4096-token prompt, GPU time per kernel (base profile, 5.1 s, about 750 tok/s). The same card runs a dense 4B
prompt at about 5 000 tok/s, so MoE prompt processing is where this fork loses the most.

| Kernel | Share | Why |
|---|---|---|
| `moe_down` | 21 % | 9 % of the matrix peak; the expert weights were decoded about 8 times per tile. `ARC_IQ_DOWN=1` cuts it from 1080 to 443 ms (exact). |
| `hc_gemm_f32` | 19.5 % | f32 on the vector units, 3 TOPS. `ARC_HC_Q4_UP=1` removes it but changes results slightly (KL 0.004), so it is off. |
| `moe_gateup` | 14 % | runs on DP4a, not XMX. The engine's start-up check also picked DP4a over XMX (2.6 vs 4.6 ms on 512x17408x5120, seen in a Gemma 12B load log); not re-measured for Qwen4's experts. |
| `attention` | 12 % | scalar f32, 1 % of memory bandwidth, grows with context. Not optimized yet. |

Decode (generation) of Qwen4 has not been profiled per kernel. Its speed is set mostly by how many drafted tokens are
accepted (under 60 %: about 44 tok/s, over 85 %: about 71) and by misses in the 6 GB expert cache.

### Faster, but not enabled

These are in the tree as switches, **off by default** because they change the answer. Measured on the Qwen4 server
benchmark (generation / 5K prompt / 17K prompt, tok/s):

| Mode | Generation | 5K | 17K | KL vs exact | Same top token |
|---|---|---|---|---|---|
| Exact (our default) | 86.9 | 696 | 671 | 0 | 100 % |
| + `ARC_HC_Q4_UP=1` | 91.7 | 821 | 769 | 0.0043 | 97.7 % |
| Fast + H8 + HC | 102.9 | 1505 | 1583 | 0.0066 | 94.9 % |

Rejected: `ARC_H8_PRECISE=1` for Qwen4 (KL 0.0048, prompt 892 to 1138 tok/s, not accurate enough) and `ARC_Q8_XMX=1`
(exact, but twice as slow as DP4a on the shared-expert FFN).

## Build and run

```
./build.sh runz serverz            # needs g++ 13+; the GPU kernels are compiled at run time by Intel's driver
bin/serverz --model <file.gguf> --ctx 122880 --mtp --draft mtp --mtp-drafts 4 --expert-cache-gb 6
```

Install notes, switches and the HTTP API are in upstream's [docs/install.md](docs/install.md) and
[USAGE.md](USAGE.md); read them with the hardware limits above in mind.

- Data folder: `~/.prometheus` (kernel cache, packages, logs); `ARC_DATA_DIR` overrides it. Upstream's `~/.inferzero`
  is not read or moved.
- Environment variables are `PROMETHEUS_*`; the `ARC_*` switches and the `inferzero.*` keys inside GGUF packages are
  unchanged, so existing packages still load.
- Links to releases, issues and sponsorship in upstream docs point to upstream, not to this fork.

## Patches on top of upstream

Four patches, applied to upstream at `5dfa5353` (changelog in `git log a770-patches`): `ARC_140T_Q8` (Q8_0 matrices on
H8/XMX, off), the exact-result Qwen4 speedups for the A770 (above), `ARC_H8_PRECISE` (off, rejected) and `gemm_q8x`
(off). Then the rename. Nothing in this fork was benchmarked against a clean upstream build on any other machine.

## License

Apache-2.0, as upstream; see `LICENSE` and `NOTICE`. The models have their own licenses: check each repository.
