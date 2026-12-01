# Handoff: Inkling v3 work, 2026-12-01

For whoever continues this work. Results and tables are in `docs/V3.md`; this page is the state of the work and
what to do next.

## State

| Item | State |
|---|---|
| v2 | Released, unchanged, still the recommended file |
| v2 with the cold bias removed | Built, tested on Mac and phone, on Hugging Face under `candidates/` |
| Phase 1 (step 360) | Trained, built, tested on Mac and phone, on Hugging Face under `candidates/` |
| Phase 2 (step 200) | Trained. Checkpoint exists. The phone file is not built yet (the build machine ran out of disk and memory). No task scores, no phone numbers |
| Launch model for v3 | Not chosen. The owner chooses |

## What to do next, in order

1. Build the Phase 2 file: `quant/merge_v2_local.py --with-loop-gates`, base = the v1 GGUF. It needs about 10 GB
   of disk for the output and about 8 GiB of free memory for 40 minutes.
2. Test Phase 2 on the Mac at 1 pass and at 2 passes on the same 196 items as `p1_phone_route_n236` and
   `p1_phone_route_2pass_untrained_n196`. Keep it only if 1 pass is within about 1.5 points of Phase 1 and 2 passes
   beats the untrained 2-pass numbers (reasoning 56.7, tool calls 86.8). A wrong loop-gate mapping in the merge
   would show up as a bad 2-pass score, so this test also checks the merge tool.
3. Test Phase 2 on the phone: 200-token speed at 1 and 2 passes, four 600-token replies back to back, and the
   14-turn session (`eval/results/v3_candidates/phone/session14_prompts.txt`). Start from thermal "nominal".
4. Find the cause of the long-context slowdown. Measure ms per token at 300, 1,500, 3,000 and 6,000 tokens of
   context with the 8-bit and the 16-bit KV cache, with expert-cache misses logged, on the Mac first. Find out why
   the 16-bit KV run exits after the system prompt.
5. Build a tool-call test in the chat-template tool format, next to the plain-text format, and find out why the
   template path fails in the app.
6. Measure the candidates on emotional and social intelligence, creative writing, conversation and metacognition,
   and against a frontier model, with routing off.
7. One more general training run, only after 4 to 6: replace the canned one-line reasoning in the science, MMLU
   and FOLIO rows with real teacher answers; prefer teacher examples that are correct with short thinking; set
   `--layer-mse-skip-loop-1p`; use a lower learning rate than Phase 2 and a pass mix nearer 50/50; allow enough
   time for all planned steps (Phase 2 ran at about 100 s per step and was cut at step 200 of 240).
8. Test re-allocating bits between tensors at the same file size (more for the looped layers, routers and
   attention). Not started.

## Things that cost time and are easy to repeat

- The eval tool's `--effort` flag does not reach tool-call or instruction items (they use the "nothink" template at
  effort 0.0). A claim that effort made no difference was published and withdrawn for this reason.
- Keep the phone awake while a script waits for it to cool. A locked phone ends the app with exit code 0.
- The eval tool keeps one model server for a whole run, so with cache-aware routing on, scores depend on item
  order. Compare models with routing off.
- A model reload hides the long-context slowdown. Speed tests on short prompts overstate real chat speed.
- Phone tests must start from thermal "nominal". Cooling from "serious" takes more than 4 minutes. Copying a 10 GB
  file to the phone fails near 5.7 GB if the phone is short of space, with error 54 and no clearer message.
- The 2-pass graph needs batch 1 on a 48 GB GPU; batch 2 runs out of memory.
- The final checkpoint digest summed a whole expert tensor as 64-bit integers and ran out of GPU memory at the
  end of a job. It now sums one expert at a time.
- Shell note for the eval scripts: run them with bash. zsh does not split an unquoted variable into arguments.

## Reviews

Trainer and merge changes were read by the author of this handoff and by two outside model reviewers. One real
defect was found and fixed (the hidden-state loss had changed for runs that set no Phase 2 flags; it is now behind
`--layer-mse-skip-loop-1p`). One reviewer warning is still open: the merge tool adds small-tensor deltas onto the
base file, which is correct only if the base is the same v1 file the trainer started from. That was the case for
every build described here.

## Files

- `docs/V3.md`: results, findings, known problems.
- `eval/results/v3_candidates/mac/`: summaries and raw replies for every Mac run quoted in `docs/V3.md`.
- `eval/results/v3_candidates/training/`: eval curves and launch settings for Phase 1 and Phase 2.
- `eval/results/v3_candidates/phone/`: per-run and per-turn phone numbers, and the 14-turn prompt script.
- `train/distill_v2_sota.py`, `train/test_phase1_v2_sota.py`, `train/test_phase2_v2_sota.py`,
  `train/sm/`, `quant/merge_v2_local.py`: the code that produced the candidates.
