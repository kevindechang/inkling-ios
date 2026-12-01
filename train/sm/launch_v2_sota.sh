#!/bin/bash
# launch_v2_sota.sh <tag> <instance-type> <max-runtime-seconds> <hp-json> [s3-input-prefix]
# Submits the WSD-40 v2 QAT job. Local verification is `bash -n` only; do not run this to test.
# SPOT=1 -> managed spot, MaxWaitTimeInSeconds = MAXS + 3600. SPOT=0 -> on-demand.
set -euo pipefail
TAG=$1; ITYPE=$2; MAXS=$3; HP_JSON=$4
: "${SM_BUCKET:?set SM_BUCKET (S3 bucket for code/data/checkpoints)}"
: "${SM_ROLE_ARN:?set SM_ROLE_ARN (SageMaker execution role ARN)}"
S3_IN=${5:-s3://$SM_BUCKET/inkling/data/stage3/}
HERE=$(cd "$(dirname "$0")" && pwd)
TRAIN=$(dirname "$HERE")
ROOT=$(dirname "$TRAIN")
export AWS_PROFILE="${AWS_PROFILE:-default}"
S3_PROFILE="${S3_PROFILE:-$AWS_PROFILE}"
SM_PROFILE="${SM_PROFILE:-$AWS_PROFILE}"
BUCKET=$SM_BUCKET
REGION=${AWS_REGION:-us-east-1}
ROLE=$SM_ROLE_ARN
IMAGE=763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training@sha256:c73e4a578c264bda58cf46dd34c97a8b3e1316153fe389032c211a03315803e1
NAME="inkling-v2-$TAG"
SPOT="${SPOT:-0}"

HP=$(python3 - "$HP_JSON" "$BUCKET" "$TAG" <<'PY'
import json, math, sys

hp = json.loads(sys.argv[1])
bucket, tag = sys.argv[2], sys.argv[3]
if "kl-matrix-only" in hp and "smoke-mode" in hp:
    raise SystemExit("ERROR: kl-matrix-only cannot be combined with smoke-mode.")
if "warm-start-zero-cold-bias" in hp and "warm-start-from" not in hp:
    raise SystemExit("ERROR: warm-start-zero-cold-bias requires warm-start-from.")
if "warm-start-from" in hp:
    has_gguf = ("student-gguf-hf" in hp) or ("student-from-gguf" in hp)
    has_run3 = ("init-from-s3" in hp) or ("init-from" in hp)
    if has_gguf and not has_run3 and "no-gguf-includes-init-dense" not in hp:
        raise SystemExit(
            "ERROR: warm-start-from with student-gguf-hf/student-from-gguf requires init-from-s3 (or init-from) "
            "to subtract the run3 dense delta from the QAT GGUF base."
        )
    if "warm-start-expect-kl" not in hp and "kl-matrix-only" not in hp:
        raise SystemExit(
            "ERROR: warm-start-from requires warm-start-expect-kl for the step-0 reconstruction self-check."
        )

ce_src = str(hp.get("chat-ce-jsonl", "")).strip()
ce_frac = float(hp.get("chat-ce-frac", 0.0))
if not (0.0 <= ce_frac <= 1.0):
    raise SystemExit(f"ERROR: chat-ce-frac must be in [0, 1], got {ce_frac}")
if ce_frac > 0.0 and not ce_src:
    raise SystemExit("ERROR: chat-ce-frac > 0 requires chat-ce-jsonl")
if ce_src.startswith("hf:"):
    parts = [p.strip() for p in ce_src[3:].strip().split(":")]
    if len(parts) not in (2, 3) or not parts[0] or not parts[1]:
        raise SystemExit(f"ERROR: invalid hf chat-ce-jsonl spec {ce_src!r}; expected hf:<repo>:<split>[:<limit>]")
    if len(parts) == 3 and int(parts[2]) < 1:
        raise SystemExit(f"ERROR: hf chat-ce-jsonl limit must be >= 1, got {parts[2]!r}")

sim_layers = str(hp.get("sim-cecar-layers", "")).strip()
active_mix = []
if "sim-cecar-mix" in hp and str(hp["sim-cecar-mix"]).strip():
    if not sim_layers:
        raise SystemExit("ERROR: sim-cecar-mix requires sim-cecar-layers")
    if float(hp.get("sim-cecar-prob", 0.0)) > 0.0:
        raise SystemExit("ERROR: sim-cecar-mix cannot be combined with sim-cecar-prob > 0")
    raw_items = [item.strip() for item in str(hp["sim-cecar-mix"]).split(",")]
    if not raw_items or any(not item or item.count(":") != 1 for item in raw_items):
        raise SystemExit(f"ERROR: invalid sim-cecar-mix {hp['sim-cecar-mix']!r}")
    seen_scales = set()
    prob_sum = 0.0
    for item in raw_items:
        sc_s, pr_s = item.split(":", 1)
        sc, pr = float(sc_s.strip()), float(pr_s.strip())
        if (not math.isfinite(sc)) or sc < 0.0 or (not math.isfinite(pr)) or pr < 0.0:
            raise SystemExit(f"ERROR: invalid scale:prob in sim-cecar-mix: {item!r}")
        key = round(sc, 6)
        if key in seen_scales:
            raise SystemExit(f"ERROR: duplicate scale {sc} in sim-cecar-mix")
        seen_scales.add(key)
        prob_sum += pr
        if pr > 0.0:
            active_mix.append(sc)
    if prob_sum <= 0.0 or abs(prob_sum - 1.0) > 1e-3:
        raise SystemExit(f"ERROR: sim-cecar-mix probabilities must sum to 1.0, got {prob_sum:.6f}")

arch_spec = str(hp.get("archive-steps", "")).strip()
if arch_spec:
    arch_items = [x.strip() for x in arch_spec.split(",")]
    if any(not x for x in arch_items) or any(int(x) <= 0 for x in arch_items):
        raise SystemExit(f"ERROR: archive-steps must be comma-separated positive integers, got {arch_spec!r}")
    hp.setdefault("archive-s3-prefix", f"s3://{bucket}/inkling/ckpt/v2-{tag}/run/archives")
if "archive-s3-prefix" in hp:
    if not str(hp["archive-s3-prefix"]).startswith("s3://"):
        raise SystemExit("ERROR: archive-s3-prefix must start with s3://")
    if not arch_spec:
        raise SystemExit("ERROR: archive-s3-prefix requires archive-steps")

student_passes = int(hp.get("student-passes", 1))
teacher_passes = int(hp.get("teacher-passes", 3))
if student_passes < 1:
    raise SystemExit(f"ERROR: student-passes must be >= 1, got {student_passes}")
if teacher_passes < 1:
    raise SystemExit(f"ERROR: teacher-passes must be >= 1, got {teacher_passes}")

active_pass_mix = []
if "student-pass-mix" in hp and str(hp["student-pass-mix"]).strip():
    raw_p = [item.strip() for item in str(hp["student-pass-mix"]).split(",")]
    if not raw_p or any(not item or item.count(":") != 1 for item in raw_p):
        raise SystemExit(f"ERROR: invalid student-pass-mix {hp['student-pass-mix']!r}")
    seen_p = set()
    p_sum = 0.0
    for item in raw_p:
        ps_s, pr_s = item.split(":", 1)
        try:
            ps = int(ps_s.strip())
        except ValueError:
            raise SystemExit(f"ERROR: student-pass-mix pass count must be an integer, got {ps_s!r}")
        pr = float(pr_s.strip())
        if ps < 1 or (not math.isfinite(pr)) or pr < 0.0:
            raise SystemExit(f"ERROR: invalid passes:prob in student-pass-mix: {item!r}")
        if ps in seen_p:
            raise SystemExit(f"ERROR: duplicate pass count {ps} in student-pass-mix")
        seen_p.add(ps)
        p_sum += pr
        if pr > 0.0:
            active_pass_mix.append(ps)
    if p_sum <= 0.0 or abs(p_sum - 1.0) > 1e-3:
        raise SystemExit(f"ERROR: student-pass-mix probabilities must sum to 1.0, got {p_sum:.6f}")

if "train-loop-gates" in hp and "no-train-loop-gates" in hp:
    raise SystemExit("ERROR: cannot specify both train-loop-gates and no-train-loop-gates")
train_loop_gates = ("train-loop-gates" in hp) and ("no-train-loop-gates" not in hp)
if "loop-gate-lora-rank" in hp and int(hp["loop-gate-lora-rank"]) < 1:
    raise SystemExit(f"ERROR: loop-gate-lora-rank must be >= 1, got {hp['loop-gate-lora-rank']!r}")
if "loop-gate-lora-alpha" in hp:
    lga = float(hp["loop-gate-lora-alpha"])
    if (not math.isfinite(lga)) or lga <= 0.0:
        raise SystemExit(f"ERROR: loop-gate-lora-alpha must be finite and > 0, got {lga}")
if "loop-gate-lr" in hp:
    lglr = float(hp["loop-gate-lr"])
    if (not math.isfinite(lglr)) or lglr <= 0.0:
        raise SystemExit(f"ERROR: loop-gate-lr must be finite and > 0, got {lglr}")

if "eval-dual-passes" in hp and "no-eval-dual-passes" in hp:
    raise SystemExit("ERROR: cannot specify both eval-dual-passes and no-eval-dual-passes")
if "no-eval-dual-passes" in hp:
    dual_eval_on = False
elif "eval-dual-passes" in hp:
    dual_eval_on = True
elif active_pass_mix:
    dual_eval_on = any(ps > 1 for ps in active_pass_mix) or len(active_pass_mix) > 1
else:
    dual_eval_on = train_loop_gates or (student_passes > 1)

es_after = hp.get("early-stop-after")
es_pat = int(hp.get("early-stop-patience", 0))
es_max = hp.get("early-stop-max-unbiased-kl")
es_key = str(hp.get("early-stop-key", "eval_sim_cecar_kl")).strip()
es_unb_key = str(hp.get("early-stop-unbiased-key", "eval_kl")).strip()
es_aux_key = str(hp.get("early-stop-aux-key", "")).strip() if "early-stop-aux-key" in hp else ""
if not es_key:
    raise SystemExit("ERROR: early-stop-key must be non-empty")
if not es_unb_key:
    raise SystemExit("ERROR: early-stop-unbiased-key must be non-empty")
if es_after is not None and int(es_after) < 0:
    raise SystemExit("ERROR: early-stop-after must be >= 0")
if es_pat < 0:
    raise SystemExit("ERROR: early-stop-patience must be >= 0")
if es_max is not None and ((not math.isfinite(float(es_max))) or float(es_max) <= 0.0):
    raise SystemExit("ERROR: early-stop-max-unbiased-kl must be finite and > 0")
if es_pat > 0:
    if "sim_cecar" in es_key and not sim_layers:
        raise SystemExit("ERROR: early-stop-patience > 0 requires sim-cecar-layers")
    if es_key.startswith("eval_p2_") and not dual_eval_on:
        raise SystemExit("ERROR: early-stop-key watches 2-pass eval but dual-pass eval is disabled")
if es_max is not None:
    if "sim_cecar" in es_unb_key and not sim_layers:
        raise SystemExit("ERROR: early-stop-unbiased-key with sim_cecar requires sim-cecar-layers")
    if es_unb_key.startswith("eval_p2_") and not dual_eval_on:
        raise SystemExit("ERROR: early-stop-unbiased-key watches 2-pass eval but dual-pass eval is disabled")
if es_aux_key:
    if "sim_cecar" in es_aux_key and not sim_layers:
        raise SystemExit("ERROR: early-stop-aux-key with sim_cecar requires sim-cecar-layers")
    if es_aux_key.startswith("eval_p2_") and not dual_eval_on:
        raise SystemExit("ERROR: early-stop-aux-key watches 2-pass eval but dual-pass eval is disabled")
if es_after is not None and es_pat == 0 and es_max is None:
    raise SystemExit("ERROR: early-stop-after requires early-stop-patience > 0 or early-stop-max-unbiased-kl")

if "smoke-mode" in hp:
    if not sim_layers:
        raise SystemExit("ERROR: smoke-mode requires hyperparameter: sim-cecar-layers")
    if ce_src or ce_frac > 0.0:
        if not ce_src or not (0.0 < ce_frac < 1.0):
            raise SystemExit(f"ERROR: smoke-mode with chat CE requires chat-ce-jsonl and 0 < chat-ce-frac < 1, got frac={ce_frac}")
    if train_loop_gates:
        has_multi_pass = any(ps >= 2 for ps in active_pass_mix) if active_pass_mix else (student_passes >= 2)
        if not has_multi_pass:
            raise SystemExit("ERROR: smoke-mode with train-loop-gates requires >= 2 student passes")
    min_smoke_steps = max(2, len(active_mix), len(active_pass_mix))
    if int(hp.get("max-steps", 10)) < min_smoke_steps:
        raise SystemExit(f"ERROR: smoke-mode requires max-steps >= {min_smoke_steps}")

hp.update({
    "sagemaker_program": "sm_v2_entry.py",
    "sagemaker_submit_directory": f"s3://{bucket}/inkling/code/v2-{tag}/source.tar.gz",
})
out = {k: str(v) for k, v in hp.items()}
for k, v in out.items():
    if len(v) > 256:
        raise SystemExit(f"ERROR: SageMaker hyperparameter {k!r} exceeds 256 chars ({len(v)})")
print(json.dumps(out))
PY
)

TMP=$(mktemp -d)
mkdir -p "$TMP/src/llama.cpp"
cp "$TRAIN/distill_v2_sota.py" "$HERE/sm_v2_entry.py" "$ROOT/runs/reap/hot_plan_40.json" "$TMP/src/"
cp -R "$ROOT/llama.cpp/gguf-py" "$TMP/src/llama.cpp/gguf-py"
tar -C "$TMP/src" -czf "$TMP/source.tar.gz" .
aws s3 cp "$TMP/source.tar.gz" "s3://$BUCKET/inkling/code/v2-$TAG/source.tar.gz" \
  --region "$REGION" --only-show-errors --profile "$S3_PROFILE"
STOP="MaxRuntimeInSeconds=$MAXS"
CMD=(aws sagemaker create-training-job --region "$REGION" --profile "$SM_PROFILE" --training-job-name "$NAME")
if [[ "$SPOT" == "1" ]]; then
  CMD+=(--enable-managed-spot-training)
  STOP="MaxRuntimeInSeconds=$MAXS,MaxWaitTimeInSeconds=$((MAXS + 3600))"
fi
CMD+=(
  --algorithm-specification "TrainingImage=$IMAGE,TrainingInputMode=File" --role-arn "$ROLE"
  --input-data-config "[{\"ChannelName\":\"training\",\"DataSource\":{\"S3DataSource\":{\"S3DataType\":\"S3Prefix\",\"S3Uri\":\"$S3_IN\",\"S3DataDistributionType\":\"FullyReplicated\"}}}]"
  --resource-config "InstanceType=$ITYPE,InstanceCount=1,VolumeSizeInGB=150"
  --stopping-condition "$STOP"
  --output-data-config "S3OutputPath=s3://$BUCKET/inkling/out/"
  --checkpoint-config "S3Uri=s3://$BUCKET/inkling/ckpt/v2-$TAG/,LocalPath=/opt/ml/checkpoints"
  --hyper-parameters "$HP" --tags Key=project,Value=inkling-ios --query TrainingJobArn --output text
)
"${CMD[@]}"
rm -rf "$TMP"
