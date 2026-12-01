# v3 candidate results (2026-12-01)

Raw files behind `docs/V3.md`.

- `mac/`: one `*.json` summary and one `*_replies.jsonl` per run of the fast eval suite. File names give the model
  (`v2`, `v2nobias`, `p1`), the routing setting and the item count.
- `training/`: eval curves (`*_eval.jsonl`, one line per eval step) and the launch settings for Phase 1 and Phase 2.
- `phone/`: iPhone 15 Pro runs. `tok1+` lines are per-run decode statistics after the first token; `[turn]` lines
  are per-turn numbers from the 14-turn session; `system.thermal` lines give the state at the start and end.
