# inkling-ios: 26B MoE on-device LLM for iPhone (llama.cpp, GGUF, CPU only)

A 32s airplane-mode demo (3-turn chat, 19.7 tok/s average, 4.2 GB RAM, CPU only) is in [this X post](https://x.com/kev1nchang/status/2127389645881405585) and is not in the repo yet.

A 26.4B-parameter MoE (128 experts/layer, 24 blocks), a 1-pass top-4 distill of [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) (Apache-2.0), running fully on an iPhone 15 Pro with patched llama.cpp. CPU only, Metal off. Hot experts stay pinned in RAM. Cold experts stream from flash. Not Inkling 2 Mini.

**22.46 tok/s median · ~4.3 GB peak RAM · CPU only**

[Weights](https://huggingface.co/kevinexus/Inkling-2-FlashPin-26B-GGUF) · [Benchmarks](docs/benchmarks.md) · [Docs](docs/)

**Published v2 math bench** (iPhone 15 Pro, unplugged, `v35d` env): median **22.46 tok/s** decode (3 runs, 20.79-22.83) on a 66-token `p_math` prompt with 200 generated tokens; mixed prompts (127-token `v34_mix`, 200 generated tokens) median **20.86** (20.64-23.03). Warm prefill + first logit about **0.7s** (40-token warm second turn, not end-to-end TTFT). Peak RAM **4,315 MB**. Raw logs: [`eval/results/iphone15pro_v36_v2/`](eval/results/iphone15pro_v36_v2/).

**Quality** (v2, 80-item suite, Mac M4 Pro, CPU-only, not the phone): tool calling (BFCL) is 13/20 (65%) with CECAR off and 11/20 (55%) on the OPT route. No full-precision 3-pass reference has been measured for this model. Fine at short factual and code questions, weak at creative writing. A speed demo, not a full assistant yet. The 22.46 tok/s figure is the v35d route on the iPhone. The BFCL scores are the 80-item suite on a Mac, on two other routes. There is no published 80-item score for the exact v35d config.

> **v3 work in progress (2026-12-01):** candidate files, a 236-item Mac run of v2, and open problems are in [docs/V3.md](docs/V3.md). Open work is listed in [docs/HANDOFF.md](docs/HANDOFF.md). v2 remains the recommended file. The later v2 phone-route numbers there (19.6 tok/s math, 19.2 mix, 3.74 GB peak) are a different config from the headline: cache 2,700 MB / 36 pinned experts / CECAR bonus 1.0, one cool-phone run, decode after the first token (`tok1+`), log [`v41_cache_size_v2_vs_nobias.txt`](eval/results/v3_candidates/phone/v41_cache_size_v2_vs_nobias.txt). The 22.46 tok/s median and 4,315 MB peak remain the published `v35d` figures (cache 2,950 MB / 40 pinned / CECAR 0.35, median of three unplugged runs, mean of 200 decode tokens).

## Weights

Both GGUFs live at [`kevinexus/Inkling-2-FlashPin-26B-GGUF`](https://huggingface.co/kevinexus/Inkling-2-FlashPin-26B-GGUF) (Apache 2.0). Each file is `10,080,548,288` bytes (9.39 GiB) and keeps all 128/128 experts.

- **v2 (quality update, same layout):** `inkling2-26b-flashpin-v2-1p-hot40-q2k-i8mm.gguf`, SHA-256 `9b6b87fdb8fa01deb3b69ffbee6e59b98ecea65b1f3305d5fbb9db3d3bebc351`. This is the file behind the 22.46 tok/s median.
- **v1:** `inkling2-26b-flashpin-1p-hot40-q2k-i8mm.gguf`, SHA-256 `6d856056c0ff323711a487233dc5c63425f1896547803c38aac6c5f39d2acf09`. The v1 iPhone `v35` table in [docs/benchmarks.md](docs/benchmarks.md) was measured on this file.

## Speed and quality

iPhone 15 Pro speed for **v2** is measured (v36 logs linked above). Quality numbers in the 80-item table below were measured on a Mac (M4 Pro, CPU-only). A 236-item Mac run of v2 is in [docs/V3.md](docs/V3.md) and [`eval/results/v3_candidates/mac/`](eval/results/v3_candidates/mac/): on the 2,700 MB / 36 pin phone route, reasoning 44.2% / 120, BFCL 60.5% / 76, IFEval 47.5% / 40 (run 1); with routing off, BFCL 78.9% and IFEval 65.0%. The table below is still the 80-item subset, so it can be compared with the earlier v1 rows. `prepack=1` has not been run on v2.

| Model / arm | Route (cache / pin) | GSM8K-Hard | MATH-500 | Logic | GPQA | Reas (45) | BFCL | IFEval | 3-category mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 [`opt95_e045`](eval/results/quality_80item/opt95_e045.json) | OPT λ=0.95 (3000 / 32) | 11/15 | 3/10 | 2/10 | 2/10 | 18/45 (40.0%) | 15/20 | 7/15 | 53.9% |
| v2 [`v2_c000_e045`](eval/results/quality_80item/v2_c000_e045.json) | CECAR=0 (2950 / 40) | 12/15 | 4/10 | 5/10 | 2/10 | 23/45 (51.1%) | 13/20 | 8/15 | 56.5% |
| v2 [`v2_opt95_e045`](eval/results/quality_80item/v2_opt95_e045.json) | OPT λ=0.95 (2700 / 36, `v35a` route) | 11/15 | 4/10 | 4/10 | 1/10 | 20/45 (44.4%) | 11/20 | 10/15 | 55.4% |

**3-category mean** is the unweighted average of three category scores: reasoning (`Reas`, items correct / 45 across GSM8K-Hard 15 + MATH-500 10 + Logic 10 + GPQA 10), tool calling (BFCL, /20), and instruction following (IFEval, /15). It is not the unweighted mean of the six per-task percentages, and not items-correct / 80. Example: v2 CECAR-off is (51.1 + 65.0 + 53.3) / 3 = 56.47%, reported as 56.5%. MATH-500, Logic and GPQA are 10 items each. Raw predictions: [`eval/results/quality_80item/`](eval/results/quality_80item/). Full v2 iPhone `v36` rows, the v1 `v35` speed table, KV / vocab / thermal notes, and the targets board: [docs/benchmarks.md](docs/benchmarks.md).

## Known limits

- No full-precision 3-pass reference has been measured for this model.
- Published quality includes an 80-item suite and a later 236-item Mac run ([docs/V3.md](docs/V3.md)). Neither was run on the phone. In the 80-item table, MATH, Logic and GPQA are 10 items each.
- The 22.46 tok/s median and 4,315 MB peak are the v35d route on the iPhone. The 19.6 tok/s / 3.74 GB figures in [docs/V3.md](docs/V3.md) are the 2,700 / 36 phone route (see the v3 note above). The 13/20 and 11/20 BFCL scores are 80-item Mac runs on two other routes. There is no published 80-item or 236-item score for the exact v35d config.
- 10-minute continuous generation has not been measured. The longest published v2 decode is 285 tokens (19.26 tok/s, about 15 s of decode) in [`v36L`](eval/results/iphone15pro_v36_v2/v36L_v2_v35d_p_math_n1000_eos285.log); the longest published v1 decode is 400 tokens (18.36 tok/s, about 22 s) in the `v35f_mix` log.
- Speed at a filled 8K context is not measured. Every published v2 phone run allocates `-c 8192` with Q8 KV (those runs fit; peak about 4.3 GB), but the prompts were 66-127 tokens. A run pointed at 1,000 tokens ended at EOG after 285, at 19.26 tok/s, so that is not a sustained 1k-token figure either.
- This is not an App Store app. `ios/` is a CLI systems benchmark harness. Building and sideloading on a physical iPhone needs Xcode, a paid Apple Developer profile, the `com.apple.developer.kernel.increased-memory-limit` entitlement, and the patched llama.cpp in this repo (against `llama.cpp @ 8a97fa98` / `b12628`). Stock llama.cpp will not run this path.
- The on-screen demo UI in the 32s clip is [PR #2](https://github.com/kevindechang/inkling-ios/pull/2), which is not merged yet.

## How it works (short)

1. **1-pass, top-4 distill** of the varloop research model, with all 128 experts kept.
2. **Hot-40 pinning:** top-40 experts per layer stay in RAM; cold experts 40-127 stream from flash.
3. **Paired-`down` async overlap** and per-layer cache-aware routing (CECAR).
4. **Mixed Q2/Q4 GGUF** plus ARM64 `i8mm` kernels, CPU only, Metal off.

Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/V2.md`](docs/V2.md), [`docs/LOG.md`](docs/LOG.md).

## Quickstart (reproduce the v2 22.46 tok/s median)

Requires a physical iPhone, Xcode, a paid Apple Developer signing identity, and a provisioning profile with `com.apple.developer.kernel.increased-memory-limit`.

### 1. Download the v2 weights

```bash
huggingface-cli download kevinexus/Inkling-2-FlashPin-26B-GGUF \
  inkling2-26b-flashpin-v2-1p-hot40-q2k-i8mm.gguf --local-dir ./models

# expect 9b6b87fdb8fa01deb3b69ffbee6e59b98ecea65b1f3305d5fbb9db3d3bebc351
shasum -a 256 models/inkling2-26b-flashpin-v2-1p-hot40-q2k-i8mm.gguf
```

### 2. Patch `llama.cpp`

```bash
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
git -C third_party/llama.cpp checkout 8a97fa98ab1a454709bbf5ac979661feaeadec40
git -C third_party/llama.cpp apply ../../patches/llama.cpp-inkling-ios.patch
```

### 3. Build, sign, and run on iPhone 15 Pro

```bash
export IOS_UDID="<your-device-udid>"
export IOS_BUNDLE_ID="<your.bundle.id>"
export IOS_TEAM_ID="<your-team-id>"
export IOS_SIGN_IDENTITY="<your-signing-identity>"
export IOS_PROVISION_PROFILE="/path/to/profile.mobileprovision"

IOS_I8MM=1 REBUILD_LIBS=1 ./ios/build_ios.sh
./ios/phone.sh push models/inkling2-26b-flashpin-v2-1p-hot40-q2k-i8mm.gguf
./ios/phone.sh push eval/results/iphone15pro_v35/prompts/p_math.txt
./ios/phone.sh push eval/results/iphone15pro_v35/prompts/chat1t.txt

# v2, v35d env (published median 22.46 tok/s on p_math, 3 unplugged runs):
./ios/phone_env.sh v36d.log \
  '{"INKLING_ALLOW_ONE_PASS":"1","INKLING_GREEDY_SKIP_SOFTCAP":"1","GGML_SITU_FAST":"accel","GGML_MMID_CACHE_MB":"2950","GGML_MMID_PIN_N":"40","GGML_MMID_OVERLAP":"1","GGML_MMID_REPACK":"1","GGML_MMID_LRU":"1","GGML_MMID_IO_THREADS":"4","GGML_MMID_STATS":"1","GGML_MMID_CECAR_PREFILL":"1","GGML_MMID_CECAR_BONUS":"0.35","LLAMA_LM_HEAD_SHORTLIST":"off"}' \
  gen -m models/inkling2-26b-flashpin-v2-1p-hot40-q2k-i8mm.gguf \
  -ngl 0 -t 2 -tb 4 -ub 64 -passes 1 -k 4 -lm none -lzm on -c 8192 -ctk q8_0 -ctv q8_0 -n 200 \
  -f models/p_math.txt -wf models/chat1t.txt
```

The exact flags and the v1 `v35` commands (including `v35a` at 23.43 tok/s on the v1 file) are in [`eval/results/iphone15pro_v36_v2/README.md`](eval/results/iphone15pro_v36_v2/README.md) and [docs/benchmarks.md](docs/benchmarks.md). Optional lossless pre-repack: `tools/prerepack_exps --pack` (same file size, reversible with `--unpack`).

## Repository layout

- [`patches/llama.cpp-inkling-ios.patch`](patches/llama.cpp-inkling-ios.patch) — Clean diff against `llama.cpp @ 8a97fa98ab1a454709bbf5ac979661feaeadec40` (`b12628`)
- [`ios/`](ios/) — Minimal iOS CLI runner (`inkling_run.cpp`, `ios_main.mm`), build/sign/install (`build_ios.sh`), and `devicectl` helpers (`phone.sh`, `phone_env.sh`)
- [`quant/`](quant/) — KL sweeper (`kl_sweep.py`), DP allocator (`dp_allocate.py`), `i8mm` tensor upgrader (`repack_i8mm_gguf.py`), streaming BF16 mergers (`merge_run3_local.py`, `merge_wsd_local.py`), REAP tracer/pruner (`reap_trace.cpp`, `prune_gguf.py`), and quant recipes
- [`train/`](train/) — Stage 2 (`distill.py`), Stage 3 hard-pruned (`distill_pruned.py`), Working-Set Concentration (`distill_workingset.py`), local Mac router (`train_mac_routers.py`), and EAGLE-v3 (`train_mac_eagle_v3.py`, `export_eagle_bin.py`) scripts + architecture notes (`FACTS.md`)
- [`tools/`](tools/) — Reversible offline pre-repacker (`prerepack_exps.cpp`), per-layer CECAR optimizer (`optimize_cecar_layers.py`), EAGLE drafter (`eagle_draft.hpp`, `gen_mac_eagle.cpp`), router dump (`dump_fmrd_data.cpp`)
- [`eval/`](eval/) — Public suite specification (`suite_spec.json`), scoreboards (`results/summary.md`), iPhone 15 Pro `v35` (v1) and `v36` (v2) telemetry, raw 80-item quality JSONs (`results/quality_80item/`), and v3 candidate results (`results/v3_candidates/`)
- [`docs/benchmarks.md`](docs/benchmarks.md) — Full speed and quality tables, measurement notes, and the targets board
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System architecture and roofline analysis
- [`docs/LOG.md`](docs/LOG.md) — Chronological engineering log
- [`docs/V2.md`](docs/V2.md) — v2 QAT working-set distillation
- [`docs/V3.md`](docs/V3.md) — v3 candidates, 236-item Mac scores, and later phone-route speed
- [`docs/HANDOFF.md`](docs/HANDOFF.md) — v3 status and open work
- v2 code: [`train/distill_v2_sota.py`](train/distill_v2_sota.py), [`train/sm/`](train/sm/), [`train/hot_plan_40.json`](train/hot_plan_40.json), [`quant/merge_v2_local.py`](quant/merge_v2_local.py); v2 artifacts: [`eval/results/v2_training/`](eval/results/v2_training/), [`eval/results/mac_v1_vs_v2/`](eval/results/mac_v1_vs_v2/)
- [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES) — llama.cpp MIT license

## License

Apache 2.0 (matching [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)). See [`LICENSE`](LICENSE).

This repository includes a patch against llama.cpp (https://github.com/ggml-org/llama.cpp, commit 8a97fa98, tag b12628), which is MIT licensed, Copyright (c) 2023-2026 The ggml authors. The MIT license text is in [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES).
