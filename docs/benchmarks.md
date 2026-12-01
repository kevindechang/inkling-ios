# Benchmarks — inkling-ios (Inkling-2-FlashPin-26B)

Dense tables, route configs, KV / vocab / thermal notes, and raw-log links. The short landing page is [`README.md`](../README.md).

**Headline (v2, iPhone 15 Pro, unplugged, `v35d` env):** median **22.46 tok/s** decode (3 runs, 20.79-22.83) on a 66-token `p_math` prompt with 200 generated tokens; mixed prompts (127-token `v34_mix`, 200 generated tokens) median **20.86** (20.64-23.03). Peak RAM **4,315 MB**. CPU only. Raw logs: [`eval/results/iphone15pro_v36_v2/`](../eval/results/iphone15pro_v36_v2/).

**Quality (v2, 80-item suite, Mac M4 Pro, CPU-only, not the phone):** BFCL 13/20 (65%) with CECAR off and 11/20 (55%) on the OPT route. No full-precision 3-pass reference has been measured for this model. The 22.46 tok/s figure and the BFCL scores are not the same machine and not the same route.

## Scope and measurement notes

> **Explicit Scope & Lineage (Read Before Judging):**
> 1. **Base Model & Shape:** Derived from Apache-2.0 [`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) (the 26.4B variable-loop research sibling of Inkling 2, `inkling2_loop`, 24 blocks, 128 experts/layer) — **not** the fixed 3-pass Inkling 2 Mini checkpoint. Distilled and run at **1 loop pass, top-4 experts (`-passes 1 -k 4`)** with **zero experts pruned (`128/128` intact)**.
> 2. **Artifact Identity (`prepack=0` vs `prepack=1`):** Every quality eval and every `prepack=0` iPhone row (`v35a`–`v35d`, `v35_mix`, including the **`23.43 tok/s`** exact-head headline) runs directly on the **published byte-exact GGUF** (`SHA-256: 6d856056c0ff323711a487233dc5c63425f1896547803c38aac6c5f39d2acf09`). The `prepack=1` rows (`v35e`–`v35g`) run on the **logically equivalent, losslessly pre-repacked** layout generated deterministically from that file via `tools/prerepack_exps --pack` (same `10,080,548,288` byte size, mathematically identical weights, bit-reversible via `--unpack` back to `6d856056...2acf09`). All rows use `LLAMA_LM_HEAD_SHORTLIST=off` (exact `200,058`-token vocab) unless explicitly marked `LOSSY`.
> 3. **Timing Definition (`[warm_ttft]`):** In [`ios/inkling_run.cpp`](../ios/inkling_run.cpp), `[warm_ttft]` times `llama_decode` over the 40-token second-turn prompt up through computing the final prompt token's greedy logit (`llama_batch_get_one`), on an already-warm expert cache after `llama_memory_clear`. It does **not** include detokenization (~0.1 ms), app launch, or cold model load — so it is strictly **warm prompt-prefill / first-logit latency**, not cold end-to-end TTFT.
> 4. **Harness Requirements:** `ios/` builds `InklingBench`, a minimal **CLI systems benchmark harness** (not a consumer SwiftUI chat app). Building and sideloading on a physical iPhone requires an Apple Developer provisioning profile with the `com.apple.developer.kernel.increased-memory-limit` entitlement.
> 5. **Total Cloud Compute Spent:** `$58.60 / $60.00`. v1 used `$46.09` (AWS L40S for the KL sweep and Stage 2/3 distillation). The v2 QAT runs used `$12.51` (SageMaker `ml.g6e.4xlarge` Spot). All kernel, merge, evaluation and iPhone work was `$0` local.
> 6. **v1 vs v2:** The v1 iPhone speed table later on this page was measured on v1 (`6d856056...`). **v2 iPhone speed is measured:** see [v2 on iPhone 15 Pro](#v2-on-iphone-15-pro-v36-prepack0) and [`eval/results/iphone15pro_v36_v2/`](../eval/results/iphone15pro_v36_v2/). v2 quality numbers (the 80-item suite) were measured on a Mac (M4 Pro, CPU-only), not on the phone.


## v2 Quality Update

v2 retrains v1 with quantization-aware working-set distillation (`qat40pareto`, 220 steps, `$12.51`). The layout, size, Hot-40 order and runtime are identical to v1, and all `128/128` experts are intact. Full details, training curves and limitations are in [`V2.md`](V2.md).

Quality uses the same 80 item IDs and scorers as v1, effort `0.45`, uncapped thinking:

**3-category mean** is the unweighted average of three category scores: reasoning (`Reas`, items correct / 45 across GSM8K-Hard 15 + MATH-500 10 + Logic 10 + GPQA 10), tool calling (BFCL, /20), and instruction following (IFEval, /15). It is not the unweighted mean of the six per-task percentages, and not items-correct / 80. Example: v2 CECAR-off is (51.1 + 65.0 + 53.3) / 3 = 56.47%, reported as 56.5%.

| Model / arm | Route (cache / pin) | GSM8K-Hard | MATH-500 | Logic | GPQA | Reas (45) | BFCL | IFEval | 3-category mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 [`opt95_e045`](../eval/results/quality_80item/opt95_e045.json) | OPT λ=0.95 (3000 / 32) | 11/15 | 3/10 | 2/10 | 2/10 | 18/45 (40.0%) | 15/20 | 7/15 | 53.9% |
| v2 [`v2_c000_e045`](../eval/results/quality_80item/v2_c000_e045.json) | CECAR=0 (2950 / 40) | 12/15 | 4/10 | 5/10 | 2/10 | 23/45 (51.1%) | 13/20 | 8/15 | 56.5% |
| v2 [`v2_opt95_e045`](../eval/results/quality_80item/v2_opt95_e045.json) | OPT λ=0.95 (2700 / 36, `v35a` route) | 11/15 | 4/10 | 4/10 | 1/10 | 20/45 (44.4%) | 11/20 | 10/15 | 55.4% |

- **Small samples:** each of MATH-500, Logic and GPQA has only 10 items in this 80-item table. A 236-item Mac run of v2 is in [docs/V3.md](V3.md) (phone route: reasoning 44.2% / 120, BFCL 60.5% / 76, IFEval 47.5% / 40 run 1; routing off: BFCL 78.9%, IFEval 65.0%). Raw files: [`eval/results/v3_candidates/mac/`](../eval/results/v3_candidates/mac/).
- **Runtime speed (Mac, identical settings):** With OPT λ=0.95, v2 reads 11.3 / 11.9 expert slices per token on `p_math` / `v34_mix`, vs 10.8 / 13.1 for v1 ([logs](../eval/results/mac_v1_vs_v2/)). v2 therefore needs the same cache-aware routing as v1. Its trained router bias did **not** reduce runtime misses on its own.
- **Training finding:** Pushing the router below about 30% cold traffic raised tool/instruction KL about 3× (`0.17 → 0.49`). A bounded bias (62% → 37% cold) improved every distillation metric ([`V2.md` §2](V2.md#2-finding-the-working-set-pareto-cliff)).

### v2 on iPhone 15 Pro (`v36`, `prepack=0`)

The v2 GGUF was copied to an iPhone 15 Pro over USB and run with the already-installed `InklingBench` build (no rebuild), CPU-only, `-ngl 0 -t 2 -tb 4 -ub 64 -passes 1 -k 4 -c 8192 -ctk q8_0 -ctv q8_0`, exact `200K` head. Raw logs and the exact commands are in [`eval/results/iphone15pro_v36_v2/`](../eval/results/iphone15pro_v36_v2/).

**Headline: median of the three run-means for `v35d` on `p_math` is `22.46 tok/s`** (range `20.79–22.83`, 3 runs, 200 generated tokens, phone unplugged, thermal `nominal → nominal` on every run, peak RAM `4,315 MB`). This is the 1-pass top-4 distill on a CPU, not the 3-pass Inkling 2 Mini.

| Run (raw log) | Prompt / gen | Env | Cable | Thermal start → end | `[gen]` decode (med / mean ms) | Decode `tok/s` | Cold prefill (`prefill_s`) | `warm_ttft` (40t) | Peak / steady RAM | `[mmid]` hits / misses (whole run) |
|---|---|---|---|---|---|---:|---|---|---|---|
| [`v36a`](../eval/results/iphone15pro_v36_v2/v36a_v2_v35a_wired_fair.log) | `p_math` 66t / 200 | `v35a` (2700 / 36 / OPT λ=0.95) | wired | fair → fair | 51 / 53 | `18.76` | 4.69 s | 0.858 s | 4,062 / 3,950 MB | 40,801 / 5,494 |
| [`v36b`](../eval/results/iphone15pro_v36_v2/v36b_v2_v35a_unplugged.log) | `p_math` 66t / 200 | `v35a` | unplugged | nominal → nominal | 48 / 57 | `17.43` | 5.28 s | 0.921 s | 4,061 / 3,933 MB | 40,911 / 5,351 |
| [`v36c`](../eval/results/iphone15pro_v36_v2/v36c_v2_v35a_unplugged_repeat.log) | `p_math` 66t / 200 | `v35a` | unplugged | nominal → nominal | 49 / 53 | `18.77` | 4.65 s | 0.891 s | 4,061 / 3,937 MB | 40,911 / 5,351 |
| [`v36d1`](../eval/results/iphone15pro_v36_v2/v36d1_v2_v35d_p_math.log) | `p_math` 66t / 200 | `v35d` (2950 / 40 / CECAR 0.35) | unplugged | nominal → nominal | 41 / 44 | **`22.83`** | 4.32 s | 0.693 s | 4,315 / 4,195 MB | 41,299 / 4,155 |
| [`v36d2`](../eval/results/iphone15pro_v36_v2/v36d2_v2_v35d_p_math.log) | `p_math` 66t / 200 | `v35d` | unplugged | nominal → nominal | 42 / 45 | **`22.46`** | 4.37 s | 0.740 s | 4,315 / 4,195 MB | 41,299 / 4,155 |
| [`v36d3`](../eval/results/iphone15pro_v36_v2/v36d3_v2_v35d_p_math.log) | `p_math` 66t / 200 | `v35d` | unplugged | nominal → nominal | 44 / 48 | **`20.79`** | 4.50 s | 0.788 s | 4,315 / 4,187 MB | 41,299 / 4,155 |
| [`v36m1`](../eval/results/iphone15pro_v36_v2/v36m1_v2_v35d_mix.log) | `v34_mix` 127t / 200 | `v35d` | unplugged | nominal → nominal | 41 / 43 | `23.03` | 5.41 s | 0.655 s | 4,320 / 4,187 MB | 42,666 / 4,545 |
| [`v36m2`](../eval/results/iphone15pro_v36_v2/v36m2_v2_v35d_mix.log) | `v34_mix` 127t / 200 | `v35d` | unplugged | nominal → nominal | 43 / 48 | `20.64` | 6.15 s | 0.752 s | 4,319 / 4,217 MB | 42,666 / 4,545 |
| [`v36m3`](../eval/results/iphone15pro_v36_v2/v36m3_v2_v35d_mix.log) | `v34_mix` 127t / 200 | `v35d` | unplugged | nominal → nominal | 44 / 48 | `20.86` | 6.05 s | 0.689 s | 4,318 / 4,187 MB | 42,666 / 4,545 |
| [`v36L`](../eval/results/iphone15pro_v36_v2/v36L_v2_v35d_p_math_n1000_eos285.log) | `p_math` 66t / `-n 1000` (stopped at EOG after 285 tokens) | `v35d` | unplugged | nominal → nominal | 50 / 52 | `19.26` | 4.38 s | 0.790 s | 4,315 / 4,194 MB | 57,559 / 4,734 |

- **Mix prompt (`v34_mix`, 3 topics, `v35d`):** median of run-means `20.86 tok/s` (range `20.64–23.03`, 3 runs, 200 tokens). Run-to-run spread is larger than on `p_math`.
- **`-n 1000` on `p_math`:** the answer ended at EOG after `285` tokens, so this is **not** a 1,000-token measurement. Mean `19.26 tok/s` over those 285 tokens (`50 / 52 ms`).
- 10-minute continuous generation has not been measured. The longest published v2 decode is 285 tokens (19.26 tok/s, about 15 s of decode). The longest published v1 decode is 400 tokens (18.36 tok/s, about 22 s, `v35f_mix`).
- **`v35a` on v2 is slower than on v1:** `17.43–18.77 tok/s` (median of the three `v35a` runs `18.76`) versus `23.43` for v1 on the same config. `v35d` is the config to use with v2. GGUF headers of the v2 and v1 (`varloop-stage2-v1-run3-reap40-i8mm.gguf`) files show the same 704 tensors with identical types and shapes, so the difference is not layout. In the logs, v2 `v35a` has similar flash wait (`wait_ms` `170.0–232.1` vs `424.7` for v1 `v35a`) but higher per-token CPU time (`cpu_ms` mean `85–89` vs `67`).
- **TTFT, stated plainly:** `warm_ttft` is a 40-token Turn-2 prefill plus first logit after the cache and state are already warm: `0.655–0.790 s` on the `v35d` runs. A cold prompt is much slower: the 66-token `p_math` prefill took `4.32–4.50 s` and the 127-token mix prefill took `5.41–6.15 s` on `v35d` runs. The model load itself is not counted in either.
- **Speed at long context is not measured.** `-c 8192` is allocated, but all of these runs use prompts of 66–127 tokens and 200–285 generated tokens.
- **Not run on v2:** `prepack=1` (needs a separately repacked file) and any rebuild. One phone, one unit, one day; `v36b`/`v36c` and `v36d*` were run back to back, `v36a` on the cable.

---


A later v2 phone-route run (cache 2,700 MB / 36 pinned / CECAR bonus 1.0, cool phone, `tok1+` after the first token) is in [docs/V3.md](V3.md) section 3.3: 19.6 tok/s on `p_math`, 19.2 on the mix prompt, peak 3.74 GB. That is not a replacement of the 22.46 tok/s / 4,315 MB `v35d` figures in the table above. Log: [`v41_cache_size_v2_vs_nobias.txt`](../eval/results/v3_candidates/phone/v41_cache_size_v2_vs_nobias.txt).


## Flagship Results — v1 GGUF (`Inkling-2-FlashPin-26B`, `128/128` Experts, `8K Q8_0` KV)

The speed table in this section is **v1** (`6d856056...`). For the published v2 iPhone median of 22.46 tok/s, use [v2 on iPhone 15 Pro](#v2-on-iphone-15-pro-v36-prepack0).

All rows below measure **`Inkling-2-FlashPin-26B`** (`128/128` experts, exact `200K` head, `1-pass K=4`): `prepack=0` uses the published GGUF byte-for-byte (`6d856056...2acf09`); `prepack=1` uses its bit-reversible offline-repacked layout.

### 1. Real iPhone 15 Pro Speed, Context, Memory & Thermals (`v35`, v1 GGUF)

Flags on every row: `-m models/inkling2-26b-flashpin-1p-hot40-q2k-i8mm.gguf` (or `-prepack.gguf` when `Prepack=1`) `-ngl 0 -t 2 -tb 4 -ub 64 -passes 1 -k 4 -lm none -lzm on -c 8192 -ctk q8_0 -ctv q8_0`, `GGML_SITU_FAST=accel`, `GGML_MMID_OVERLAP=1`, `GGML_MMID_REPACK=1`, `GGML_MMID_LRU=1`, `GGML_MMID_IO_THREADS=4`, `GGML_MMID_CECAR_PREFILL=1`. `tok/s` is the end-to-end `[gen]` mean over every decode token including cold misses and token 0.

| Run (Raw Log) | Prompt / Gen | Cache / Pin / Route | Head | Prepack | Zero-Miss (`miss=0`) | Med / Mean | Sustained `tok/s` | Warm Prefill / 1st-Logit (40t) | Decode Hit% (`tok1+`) | Peak / Steady RAM | Thermal |
|---|---|---|---|:---:|---:|---:|---:|---:|---:|---:|---|
| **[`v35a`](../eval/results/iphone15pro_v35/v35a_c2700_p36_opt95_ub64.log)** | `p_math` (66t) / `200` | `2700 / 36 / OPT λ=0.95` | **exact** | `0` | `31 ms` (14) | `39 / 43 ms` | **`23.43`** | **`0.978 s`** (`40.9 t/s`) | `89.8%` (`95.3%`) | **`4,081 / 3,945 MB`** | `nominal → nominal` |
| **[`v35d`](../eval/results/iphone15pro_v35/v35d_c2950_p40_c035_ub64.log)** | `p_math` (66t) / `200` | `2950 / 40 / CECAR=0.35` | **exact** | `0` | `34 ms` (31) | `42 / 46 ms` | **`21.78`** | **`0.761 s`** (`52.6 t/s`) | `91.6%` (`97.4%`) | `4,334 / 4,187 MB` | `nominal → nominal` |
| [`v35c`](../eval/results/iphone15pro_v35/v35c_c2980_p41_opt110_ub64.log) | `p_math` (66t) / `200` | `2980 / 41 / OPT λ=1.10` | **exact** | `0` | `32 ms` (20) | `43 / 46 ms` | `21.58` | `0.899 s` (`44.5 t/s`) | `90.9%` (`96.5%`) | `4,364 / 4,225 MB` | `nominal → nominal` |
| [`v35b`](../eval/results/iphone15pro_v35/v35b_c2950_p40_opt95_ub64.log) | `p_math` (66t) / `200` | `2950 / 40 / OPT λ=0.95` | **exact** | `0` | `32 ms` (12) | `43 / 48 ms` | `20.78` | `0.992 s` (`40.3 t/s`) | `90.2%` (`95.7%`) | `4,334 / 4,187 MB` | `nominal → nominal` |
| **[`v35f`](../eval/results/iphone15pro_v35/v35f_sustained400.log)** | `p_math` (66t) / `375` *(EOG)* | `2700 / 36 / OPT λ=0.95` | **exact** | `1` | `34 ms` (14) | `43 / 47 ms` | **`21.20`** | `1.133 s` (`35.3 t/s`) | `92.0%` (`95.1%`) | `4,062 / 3,927 MB` | `nominal → nominal` |
| **[`v35f_mix`](../eval/results/iphone15pro_v35/v35f_sustained400_mix.log)** | `v34_mix` (127t, 3 topics) / `400` | `2700 / 36 / OPT λ=0.95` | **exact** | `1` | `36 ms` (3) | `52 / 54 ms` | **`18.36`** | `1.126 s` (`35.5 t/s`) | `88.4%` (`92.4%`) | `3,975 / 3,922 MB` | `nominal → nominal` |
| [`v35_mix`](../eval/results/iphone15pro_v35/v35_mix_c2700_p36_opt95_ub64.log) | `v34_mix` (127t, 3 topics) / `200` | `2700 / 36 / OPT λ=0.95` | **exact** | `0` | `34 ms` (3) | `55 / 57 ms` | `17.46` | `1.038 s` (`38.5 t/s`) | `85.5%` (`93.0%`) | `3,990 / 3,933 MB` | `nominal → nominal` |
| [`v35e`](../eval/results/iphone15pro_v35/v35e_prerepack_best.log) | `p_math` (66t) / `200` | `2700 / 36 / OPT λ=0.95` | **exact** | `1` | `30 ms` (7) | `41 / 45 ms` | `22.05` | `1.172 s` (`34.1 t/s`) | `89.2%` (`94.6%`) | `4,062 / 3,951 MB` | `nominal → nominal` |
| [`v35g`](../eval/results/iphone15pro_v35/v35g_prerepack_margin26.log) *(opt)* | `p_math` (66t) / `200` | `2700 / 36 / OPT λ=0.95` | *lossy margin (26,1)* | `1` | `26 ms` (7) | `37 / 42 ms` | `23.62` | `1.131 s` (`35.4 t/s`) | `89.2%` (`94.6%`) | `4,094 / 3,954 MB` | `nominal → nominal` |

- **What `v35` shows honestly:**
  - Switching `-ub 128 → -ub 64` halved the CPU compute buffer (`242.7 → 121.4 MiB`), keeping every single run below iOS's `~4,450 MB` memory-compressor cliff (`3,975–4,364 MB` peak, `nominal → nominal`).
  - On single-topic reasoning (`p_math`), sustained throughput is **`21.20–23.43 tok/s`** (`375`-tok natural completion to EOG / `200`-tok run). On the deliberately adversarial 3-topic domain-switching prompt (`v34_mix`: math + physics + Python in one turn), flash misses increase and sustained 400-tok throughput is **`18.36 tok/s`** (`+5.2%` over unpacked `17.46 tok/s`).
  - Offline pre-repacking (`GGML_MMID_PREREPACKED=1`) zeroes `repack_ms` (`437.8–906.9 ms → 0.0 ms` in decode, `800.8–1,780.4 ms → 0.0 ms` in prefill) and speeds up prefill (`5.17 → 4.14–4.50 s`) and miss-heavy mixed-domain decode (`17.46 → 18.36 tok/s`), while async `CECAR` cache-timing variance kept unpacked `v35a` slightly ahead on the 200-tok single-topic run (`23.43` vs `22.05 tok/s`).

### 2. Quality on the Published Unpacked v1 GGUF (`N=80` Deterministic Subset + `N=236` Baseline)

These 80-item rows are **v1**, measured on a Mac (not the phone). For v2 quality, use the table in [v2 Quality Update](#v2-quality-update): BFCL 13/20 (65%) with CECAR off and 11/20 (55%) on the OPT route. No full-precision 3-pass reference has been measured for this model.

All benchmarks use deterministic public code-scored datasets ([`eval/suite_spec.json`](../eval/suite_spec.json); coding and obscure trivia excluded). Because the 80-item dev suite has small per-task counts (`15` GSM8K-Hard, `10` MATH-500, `10` Logic, `10` GPQA Diamond, `20` BFCL, `15` IFEval), exact fractions are reported alongside percentages and **per-example predictions (`*_replies.jsonl`) + aggregate JSONs are committed in [`eval/results/quality_80item/`](../eval/results/quality_80item/)**. *(No full-precision 3-pass `K=8` reference has been measured for this model; an earlier revision of this table listed one in error.)*

| Routing Mode (`prepack=0` GGUF, `128/128` Experts) | Think Cap / Effort | `GSM8K-Hard` | `MATH-500` | `Logic` | `GPQA` | `BFCL` | `IFEval` | 3-category mean | Avg Think | Cache Hit (`3000 MB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: 1-pass `K=4` `stage2-v1 + run3` (`N=236`)* | *uncapped* | `83.3%` *(25/30)* | `60.0%` *(18/30)* | `20.0%` *(6/30)* | `16.7%` *(5/30)* | `85.5%` *(65/76)* | `52.5%` *(21/40)* | — | `~650` | `~85–90%` |
| [`c000_sc320`](../eval/results/quality_80item/c000_sc320.json) ([`replies`](../eval/results/quality_80item/c000_sc320_replies.jsonl)) (`CECAR=0`) | `cap=320`, `e=0.2` | `60.0%` *(9/15)* | `30.0%` *(3/10)* | `10.0%` *(1/10)* | `10.0%` *(1/10)* | **`80.0%`** *(16/20)* | **`66.7%`** *(10/15)* | **`59.3%`** | `245` | `75.3%` |
| [`opt95_e045`](../eval/results/quality_80item/opt95_e045.json) ([`replies`](../eval/results/quality_80item/opt95_e045_replies.jsonl)) (`OPT λ=0.95`, `v35a` route) | uncapped, `e=0.45` | **`73.3%`** *(11/15)* | `30.0%` *(3/10)* | `20.0%` *(2/10)* | `20.0%` *(2/10)* | **`75.0%`** *(15/20)* | `46.7%` *(7/15)* | **`53.9%`** | `761` | `90.6%` |
| [`opt95_e020`](../eval/results/quality_80item/opt95_e020.json) ([`replies`](../eval/results/quality_80item/opt95_e020_replies.jsonl)) (`OPT λ=0.95`, `v35a` route) | uncapped, `e=0.20` | **`80.0%`** *(12/15)* | **`40.0%`** *(4/10)* | `20.0%` *(2/10)* | `0.0%` *(0/10)* | `60.0%` *(12/20)* | **`60.0%`** *(9/15)* | **`53.3%`** | `774` | `91.8%` |
| [`opt85_sc320`](../eval/results/quality_80item/opt85_sc320.json) ([`replies`](../eval/results/quality_80item/opt85_sc320_replies.jsonl)) (`OPT λ=0.85`) | `cap=320`, `e=0.2` | `60.0%` *(9/15)* | `30.0%` *(3/10)* | `10.0%` *(1/10)* | `30.0%` *(3/10)* | `60.0%` *(12/20)* | `60.0%` *(9/15)* | `51.9%` | `250` | `90.2%` |
| [`opt95_sc320`](../eval/results/quality_80item/opt95_sc320.json) ([`replies`](../eval/results/quality_80item/opt95_sc320_replies.jsonl)) (`OPT λ=0.95`, concise) | `cap=320`, `e=0.2` | `73.3%` *(11/15)* | `30.0%` *(3/10)* | `10.0%` *(1/10)* | `30.0%` *(3/10)* | `60.0%` *(12/20)* | `46.7%` *(7/15)* | `48.9%` | `249` | **`92.2%`** |
| [`fmrd_v2_sc320`](../eval/results/quality_80item/fmrd_v2_sc320.json) ([`replies`](../eval/results/quality_80item/fmrd_v2_sc320_replies.jsonl)) (`CECAR=0`) | `cap=320`, `e=0.2` | `46.7%` *(7/15)* | `30.0%` *(3/10)* | `10.0%` *(1/10)* | `20.0%` *(2/10)* | `70.0%` *(14/20)* | `46.7%` *(7/15)* | `48.5%` | `262` | `84.2%` |

- **Honest Quality Assessment & Limitations:**
  - **Quality remains the biggest technical gap.** Moving from 3 loop passes (`K=8`, 53 GB BF16) to 1 pass (`K=4`, 9.39 GiB mixed `Q2_K`/`Q4_0`) leaves multi-step **`Logic` (`10–20%`, `N=10`)**, **`GPQA` (`0–30%`, `N=10`)**, and **`MATH-500` (`30–40%`, `N=10`)** weak and high-variance due to the small `N=10` subsets.
  - **Where quality holds up best (matched per-task):** `GSM8K-Hard` (`73.3–80.0%`; `83.3%` on the 1p `N=30` baseline), `BFCL` (`80.0%` at `CECAR=0`; `85.5%` on the 1p `N=76` baseline), and `IFEval` (`60.0–66.7%`; `52.5%` on the 1p `N=40` baseline).
  - **`CECAR` vs `BFCL` tradeoff:** Enabling `OPT λ=0.95` or `CECAR=0.35` cuts flash misses `~3×` (enabling `21–23.4 tok/s` on iPhone 15 Pro), but drops `BFCL` from `80% → 60–75%`. On short tool-calling turns (`20–50` output tokens), disabling `CECAR` recovers `80%` `BFCL` for `< 0.5 s` extra latency.
  - **Scoring reproducibility:** Our internal scoring wrapper is not mirrored in this repo, so we publish [`eval/suite_spec.json`](../eval/suite_spec.json), the aggregate JSONs, and all **480 raw per-example predictions (`*_replies.jsonl`)** with item IDs so third parties can inspect or re-score every output directly.

---

## Targets & Measured Results

The quality row below is the **v1** range (Mac, 80-item suite). For v2, use the 80-item table in [v2 Quality Update](#v2-quality-update): BFCL 13/20 (65%) with CECAR off and 11/20 (55%) on the OPT route, measured on a Mac. No full-precision 3-pass reference has been measured for this model. The 22.46 tok/s figure is the v35d route on the iPhone. The BFCL scores are on two other routes. There is no published 80-item score for the exact v35d config.

| Goal | Target | Verified Result (`Inkling-2-FlashPin-26B`, `128/128` Experts) | Status |
|---|---|---|---|
| **Decode speed (200–400-token runs)** | **`>= 20 tok/s`** (`<= 50 ms/tok` mean) | **`23.43 tok/s`** (`v35a`, 200t, `prepack=0`, exact head); **`21.78 tok/s`** (`v35d`, `CECAR=0.35`, `prepack=0`); **`21.20 tok/s`** (`v35f`, 375t EOG, `prepack=1`); **`18.36 tok/s`** (`v35f_mix`, 400t 3-topic switch, `prepack=1`); **v2 GGUF:** median `22.46 tok/s` (`v35d`, `p_math`, 3 runs), `20.86 tok/s` on the mix prompt (3 runs), `17.4–18.8 tok/s` with `v35a` | **Met on single-topic (`21.2–23.4 t/s`); `18.4 t/s` on 3-topic mix** |
| **Warm Prefill / 1st-Logit** | **`<= 2.0 s`** | **`0.761 s`** (`52.6 tok/s`, `v35d`, 40t Turn-2 prefill + final logit) / **`0.978 s`** (`40.9 tok/s`, `v35a`) *(excludes ~0.1 ms detokenize & cold load)* | **Met (`< 1.0 s` warm prefill/1st-logit)** |
| **Context window** | **`8K`** context fits in memory while decoding at `>= 20 tok/s` | **`8K` (`Q8_0` KV)** allocated and run within memory on every `v35` row (`3,922–4,364 MB` peak); prompts were `66–127` tokens, so speed at a full `8K` context is **not measured**; `16K` fit was also shown (`v29`) | **Fits in memory (`8K Q8_0` allocated on every `v35`/`v36` run); speed at full context not measured** |
| **Memory & Thermal** | **`<= 4.5 GB`** (`nominal`) | **`3,945–4,225 MB`** steady (`4,062–4,364 MB` peak, `-ub 64`), **`nominal → nominal`** on all 9 `v35` runs (iOS compressor cliff mapped at `~4,450 MB`) | **Met with `~100–400 MB` margin** |
| **Quality (v1 range)** | Reasoning / tool-use / writing intact | v1, Mac, N=80: `GSM8K 73–80%`, `BFCL 60–80%`, `IFEval 47–67%`, `MATH-500 30–40%`, `Logic 10–20%`, `GPQA 0–30%` (raw predictions published). v2 is BFCL 13/20 (CECAR off) and 11/20 (OPT), also on a Mac; see the note above. | **v1 was stronger on GSM8K/BFCL/IFEval; Logic/GPQA/MATH-500 remain the main gap** |
| **Concise thinking** | `~150–350` tok | `245–296` tok (`soft_cap=320`) / `351–381` tok (`cap=384`) vs `600–1,100` tok baseline | **Met (`-55–65%` think tokens)** |

---
