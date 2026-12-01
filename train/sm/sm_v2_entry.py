#!/usr/bin/env python3
"""SageMaker entry for distill_v2_sota.py (WSD-40 v2: clean-teacher, QAT-base student, 128/128 experts)."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

CKPT = Path("/opt/ml/checkpoints")
HERE = Path(__file__).resolve().parent
LOG = CKPT / "log.txt"
SNAPSHOT_S = 45
MAX_OOM_RETRIES = 2
FLAG = "__flag__"
LLAMA_CPP_DIR = "/opt/ml/code/llama.cpp"
STUDENT_GGUF = "/tmp/student_base.gguf"


def run(cmd: list[str], log) -> int:
    log.write(f"$ {' '.join(cmd)}\n")
    log.flush()
    return subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)


def write_snapshot() -> None:
    try:
        if LOG.is_file():
            tmp = CKPT / "log_snapshot.txt.tmp"
            shutil.copyfile(LOG, tmp)
            os.replace(tmp, CKPT / "log_snapshot.txt")
    except OSError:
        pass


def snapshot_log() -> None:
    while True:
        time.sleep(SNAPSHOT_S)
        write_snapshot()


def batch_of(args: list[str]) -> int:
    hits = [int(args[i + 1]) for i, a in enumerate(args[:-1]) if a == "--batch"]
    return hits[-1] if hits else 2


def halve_batch(args: list[str]) -> list[str]:
    def last(flag: str, default: int) -> int:
        hits = [int(args[i + 1]) for i, a in enumerate(args[:-1]) if a == flag]
        return hits[-1] if hits else default
    return args + ["--batch", str(max(1, last("--batch", 2) // 2)), "--grad-accum", str(last("--grad-accum", 4) * 2)]


def split_student_gguf(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise SystemExit(f"--student-gguf-hf wants repo_id:filename, got {spec!r}")
    repo, filename = spec.rsplit(":", 1)
    if not repo or not filename:
        raise SystemExit(f"--student-gguf-hf wants repo_id:filename, got {spec!r}")
    return repo, filename


def _last_val(args: list[str], flag: str) -> str | None:
    hits = [args[i + 1] for i, a in enumerate(args[:-1]) if a == flag]
    return hits[-1] if hits else None


def validate_entry_args(raw_args: list[str]) -> None:
    """Fail-fast validation of Phase 1/2 flags before pip install or model download."""
    has_flag = set(raw_args)
    if "--kl-matrix-only" in has_flag and "--smoke-mode" in has_flag:
        raise SystemExit("--kl-matrix-only cannot be combined with --smoke-mode")
    if "--train-loop-gates" in has_flag and "--no-train-loop-gates" in has_flag:
        raise SystemExit("cannot specify both --train-loop-gates and --no-train-loop-gates")
    if "--eval-dual-passes" in has_flag and "--no-eval-dual-passes" in has_flag:
        raise SystemExit("cannot specify both --eval-dual-passes and --no-eval-dual-passes")

    student_passes_s = _last_val(raw_args, "--student-passes")
    student_passes = int(student_passes_s) if student_passes_s is not None else 1
    if student_passes < 1:
        raise SystemExit(f"--student-passes must be >= 1, got {student_passes}")
    teacher_passes_s = _last_val(raw_args, "--teacher-passes")
    teacher_passes = int(teacher_passes_s) if teacher_passes_s is not None else 3
    if teacher_passes < 1:
        raise SystemExit(f"--teacher-passes must be >= 1, got {teacher_passes}")

    active_pass_mix: list[int] = []
    pass_mix_s = _last_val(raw_args, "--student-pass-mix")
    if pass_mix_s is not None and pass_mix_s.strip():
        items = [item.strip() for item in pass_mix_s.split(",")]
        if not items or any(not item or item.count(":") != 1 for item in items):
            raise SystemExit(f"invalid --student-pass-mix {pass_mix_s!r}")
        seen: set[int] = set()
        prob_sum = 0.0
        for item in items:
            p_s, pr_s = item.split(":", 1)
            try:
                ps = int(p_s.strip())
            except ValueError as err:
                raise SystemExit(f"--student-pass-mix pass count must be an integer, got {p_s!r}") from err
            pr = float(pr_s.strip())
            if ps < 1 or (not math.isfinite(pr)) or pr < 0.0:
                raise SystemExit(f"invalid passes:prob in --student-pass-mix: {item!r}")
            if ps in seen:
                raise SystemExit(f"duplicate pass count {ps} in --student-pass-mix")
            seen.add(ps)
            prob_sum += pr
            if pr > 0.0:
                active_pass_mix.append(ps)
        if prob_sum <= 0.0 or abs(prob_sum - 1.0) > 1e-3:
            raise SystemExit(f"--student-pass-mix probabilities must sum to 1.0, got {prob_sum:.6f}")

    lg_rank_s = _last_val(raw_args, "--loop-gate-lora-rank")
    if lg_rank_s is not None and int(lg_rank_s) < 1:
        raise SystemExit(f"--loop-gate-lora-rank must be >= 1, got {lg_rank_s!r}")
    lg_alpha_s = _last_val(raw_args, "--loop-gate-lora-alpha")
    if lg_alpha_s is not None:
        lga = float(lg_alpha_s)
        if (not math.isfinite(lga)) or lga <= 0.0:
            raise SystemExit(f"--loop-gate-lora-alpha must be finite and > 0, got {lga}")
    lg_lr_s = _last_val(raw_args, "--loop-gate-lr")
    if lg_lr_s is not None:
        lglr = float(lg_lr_s)
        if (not math.isfinite(lglr)) or lglr <= 0.0:
            raise SystemExit(f"--loop-gate-lr must be finite and > 0, got {lglr}")

    train_loop_gates = "--train-loop-gates" in has_flag
    if "--no-eval-dual-passes" in has_flag:
        dual_eval_on = False
    elif "--eval-dual-passes" in has_flag:
        dual_eval_on = True
    elif active_pass_mix:
        dual_eval_on = any(ps > 1 for ps in active_pass_mix) or len(active_pass_mix) > 1
    else:
        dual_eval_on = train_loop_gates or (student_passes > 1)

    sim_layers = (_last_val(raw_args, "--sim-cecar-layers") or "").strip()
    es_pat_s = _last_val(raw_args, "--early-stop-patience")
    es_pat = int(es_pat_s) if es_pat_s is not None else 0
    es_max_s = _last_val(raw_args, "--early-stop-max-unbiased-kl")
    es_key_raw = _last_val(raw_args, "--early-stop-key")
    es_unb_raw = _last_val(raw_args, "--early-stop-unbiased-key")
    es_key = ("eval_sim_cecar_kl" if es_key_raw is None else es_key_raw).strip()
    es_unb_key = ("eval_kl" if es_unb_raw is None else es_unb_raw).strip()
    es_aux_key = (_last_val(raw_args, "--early-stop-aux-key") or "").strip()
    if not es_key:
        raise SystemExit("--early-stop-key must be non-empty")
    if not es_unb_key:
        raise SystemExit("--early-stop-unbiased-key must be non-empty")
    if es_pat > 0:
        if "sim_cecar" in es_key and not sim_layers:
            raise SystemExit("--early-stop-patience > 0 requires --sim-cecar-layers")
        if es_key.startswith("eval_p2_") and not dual_eval_on:
            raise SystemExit("--early-stop-key watches 2-pass eval but dual-pass eval is disabled")
    if es_max_s is not None:
        if "sim_cecar" in es_unb_key and not sim_layers:
            raise SystemExit("--early-stop-unbiased-key with sim_cecar requires --sim-cecar-layers")
        if es_unb_key.startswith("eval_p2_") and not dual_eval_on:
            raise SystemExit("--early-stop-unbiased-key watches 2-pass eval but dual-pass eval is disabled")
    if es_aux_key:
        if "sim_cecar" in es_aux_key and not sim_layers:
            raise SystemExit("--early-stop-aux-key with sim_cecar requires --sim-cecar-layers")
        if es_aux_key.startswith("eval_p2_") and not dual_eval_on:
            raise SystemExit("--early-stop-aux-key watches 2-pass eval but dual-pass eval is disabled")

    if "--smoke-mode" in has_flag and train_loop_gates:
        has_multi_pass = any(ps >= 2 for ps in active_pass_mix) if active_pass_mix else (student_passes >= 2)
        if not has_multi_pass:
            raise SystemExit("--smoke-mode with --train-loop-gates requires >= 2 student passes")


def main() -> int:
    CKPT.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=snapshot_log, daemon=True).start()
    os.environ.setdefault("HF_HOME", "/opt/ml/hf")
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with open(LOG, "a", buffering=1) as log:
        try:
            raw_args = [a for a in sys.argv[1:] if a != FLAG]
            validate_entry_args(raw_args)
            run(["nvidia-smi"], log)
            run(["free", "-g"], log)
            run(["df", "-h", "/opt/ml", "/tmp"], log)
            if run([
                sys.executable, "-m", "pip", "install", "-q",
                "transformers==5.24.0", "datasets", "pyyaml", "sentencepiece", "tiktoken",
                "hf_transfer", "awscli", "huggingface_hub",
            ], log):
                log.write("pip install failed\n")
                return 1
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
            run([
                sys.executable, "-c",
                "import torch, transformers, datasets, huggingface_hub; "
                "print(torch.__version__, transformers.__version__, datasets.__version__, huggingface_hub.__version__)",
            ], log)
            clean_args: list[str] = []
            i = 0
            while i < len(raw_args):
                flag = raw_args[i]
                if flag == "--init-from-s3" and i + 1 < len(raw_args):
                    uri = raw_args[i + 1]
                    dst = "/tmp/init_ckpt.pt"
                    if not Path(dst).is_file():
                        if run(["aws", "s3", "cp", uri, dst, "--region", "us-east-1", "--only-show-errors"], log):
                            log.write(f"failed to download init ckpt {uri}\n")
                            return 1
                    clean_args += ["--init-from", dst]
                    i += 2
                elif flag == "--student-gguf-hf" and i + 1 < len(raw_args):
                    repo, filename = split_student_gguf(raw_args[i + 1])
                    if not Path(STUDENT_GGUF).is_file():
                        from huggingface_hub import hf_hub_download
                        t_dl = time.time()
                        log.write(f"downloading student GGUF {repo}:{filename}\n")
                        log.flush()
                        src = hf_hub_download(repo_id=repo, filename=filename)
                        if os.path.lexists(STUDENT_GGUF):
                            os.unlink(STUDENT_GGUF)
                        os.symlink(src, STUDENT_GGUF)
                        log.write(
                            f"student GGUF ready at {STUDENT_GGUF} -> {src} "
                            f"({Path(src).stat().st_size} bytes in {time.time() - t_dl:.1f}s)\n"
                        )
                    clean_args += [
                        "--student-from-gguf", STUDENT_GGUF,
                        "--llama-cpp-dir", LLAMA_CPP_DIR,
                    ]
                    i += 2
                else:
                    clean_args.append(flag)
                    i += 1
            args = [
                sys.executable, str(HERE / "distill_v2_sota.py"),
                "--hot-plan", str(HERE / "hot_plan_40.json"),
                "--out", str(CKPT / "run"),
                "--resume",
            ] + clean_args
            mark = LOG.stat().st_size
            code = run(args, log)
            log.write(f"distill_v2_sota.py exited {code}\n")
            for _ in range(MAX_OOM_RETRIES):
                with open(LOG, "rb") as f:
                    f.seek(mark)
                    attempt = f.read().decode(errors="replace").lower()
                if code == 0 or "out of memory" not in attempt or batch_of(args) <= 1:
                    break
                args = halve_batch(args)
                log.write(f"CUDA OOM: retrying with {' '.join(args[-4:])}\n")
                log.flush()
                mark = LOG.stat().st_size
                code = run(args, log)
                log.write(f"distill_v2_sota.py exited {code}\n")
            run(["nvidia-smi"], log)
            return code
        except SystemExit as err:
            log.write(f"ERROR: {err}\n")
            return int(err.code) if isinstance(err.code, int) else 1
        except Exception:
            log.write(traceback.format_exc())
            return 1
        finally:
            log.flush()
            write_snapshot()


if __name__ == "__main__":
    sys.exit(main())
