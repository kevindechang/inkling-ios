#!/usr/bin/env python3
"""Unit tests for Phase 1 changes in train/distill_v2_sota.py (CPU/MPS, no 26B weights)."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

TRAIN_DIR = Path(__file__).resolve().parent
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

import distill_v2_sota as m  # noqa: E402


def _make_tiny_student(seed: int = 42, device: str = "cpu"):
    args = m.parse_args(["--dry-run-tiny", "--seed", str(seed), "--device", device])
    model, _ = m.tiny_model(args)
    parts = m.get_parts(model)
    hot = [3, 1, 7, 0, 12, 9]
    hot_experts = [list(hot) for _ in range(len(parts.text.layers))]
    m.inject_ws_student(parts.text, parts.head_owner, hot_experts, args)
    model.to(device)
    m.set_resting_shape(parts, args.student_passes, args.student_topk)
    trainable = m.freeze_and_select(parts)
    if args.grad_ckpt:
        model.activation_checkpointing_enable({"use_reentrant": False})
    model.train()
    recorder = m.MultiLayerRecorder(parts.text.layers, [1, 3, 5])
    return args, parts, hot_experts, trainable, recorder


def _build_synthetic_v2_artifacts(td: Path, seed: int = 42):
    """Build synthetic QAT GGUF, run3 init, and trained v2 checkpoint at step 220."""
    args = m.parse_args(["--dry-run-tiny", "--seed", str(seed), "--device", "cpu"])
    model, _ = m.tiny_model(args)
    parts = m.get_parts(model)
    hot = [3, 1, 7, 0, 12, 9]
    hot_experts = [list(hot) for _ in range(len(parts.text.layers))]
    m.inject_ws_student(parts.text, parts.head_owner, hot_experts, args)
    model.to("cpu")
    m.set_resting_shape(parts, args.student_passes, args.student_topk)
    gguf_path, run3_init_path = m.write_synthetic_qat(parts, hot_experts, args, td)
    args.student_from_gguf = str(gguf_path)
    args.init_from = str(run3_init_path)
    args.gguf_experts_reordered = True
    m.load_student_qat_from_gguf(parts, hot_experts, args.student_from_gguf, args)
    trainable = m.freeze_and_select(parts)
    run3_blob = torch.load(run3_init_path, map_location="cpu", weights_only=False)
    m.apply_run3_init(parts, run3_blob, args)
    if args.grad_ckpt:
        model.activation_checkpointing_enable({"use_reentrant": False})
    model.train()
    recorder = m.MultiLayerRecorder(parts.text.layers, [1, 3, 5])
    opt, sched = m.build_optimizer(trainable, args)

    vocab = parts.text.config.unpadded_vocab_size
    packed_eval = [
        torch.tensor([next(m.random_blocks(vocab, args.seq_len, seed + 100 + s)) for _ in range(args.batch)], device="cpu")
        for s in range(2)
    ]
    for st in range(3):
        m.train_step(parts, itertools.repeat(packed_eval[0]), opt, sched, trainable, st, args, recorder)

    ev_v2 = m.evaluate(parts, packed_eval, [], args, recorder, [])
    with torch.no_grad(), m.shape(parts, args.student_passes, args.student_topk, lora=True):
        ref_logits = parts.full(input_ids=packed_eval[0], use_cache=False).logits.clone()

    v2_dir = td / "v2_pareto"
    m.save_ckpt(
        v2_dir, parts, trainable, hot_experts, opt, sched,
        {"step": 220, "seqs": 1760, "hours": 2.65}, args,
    )
    (v2_dir / "eval.jsonl").write_text(json.dumps({"step": 200, "eval_kl": ev_v2["eval_kl"]}) + "\n")
    return gguf_path, run3_init_path, v2_dir / "ckpt.pt", float(ev_v2["eval_kl"]), ref_logits, packed_eval


class TestPhase1CLI(unittest.TestCase):
    def test_defaults_preserve_existing_behaviour(self):
        args = m.parse_args([])
        self.assertIsNone(args.chat_ce_jsonl)
        self.assertEqual(args.chat_ce_frac, 0.0)
        self.assertIsNone(args.sim_cecar_layers)
        self.assertEqual(args.sim_cecar_prob, 0.0)
        self.assertIsNone(args.sim_cecar_mix)
        self.assertAlmostEqual(args.sim_cecar_cold_keep, 0.12)
        self.assertEqual(args.sim_cecar_pin_n, 36)
        self.assertFalse(args.repair_tool_rows)
        self.assertFalse(args.smoke_mode)
        self.assertIsNone(args.warm_start_from)
        self.assertIsNone(args.warm_start_expect_kl)
        self.assertAlmostEqual(args.warm_start_kl_tol, 0.03)
        self.assertFalse(args.warm_start_zero_cold_bias)
        self.assertIsNone(args.archive_steps)
        self.assertIsNone(args.archive_s3_prefix)
        self.assertIsNone(args.early_stop_after)
        self.assertEqual(args.early_stop_patience, 0)
        self.assertIsNone(args.early_stop_max_unbiased_kl)
        self.assertEqual(args.max_steps, 550)
        self.assertEqual(args.eval_every, 50)
        self.assertEqual(args.save_every, 50)
        self.assertEqual(args.out, "runs/distill_v2")
        self.assertAlmostEqual(args.cold_loss, 0.08)
        self.assertAlmostEqual(args.cold_bias_gamma, 0.005)
        self.assertAlmostEqual(args.cold_bias_min, -0.75)
        self.assertAlmostEqual(args.balance_gamma, 0.001)

    def test_cold_bias_zeroable_from_cli(self):
        args = m.parse_args([
            "--cold-loss", "0",
            "--cold-bias-gamma", "0",
            "--cold-bias-min", "0",
            "--balance-gamma", "0",
        ])
        self.assertEqual(args.cold_loss, 0.0)
        self.assertEqual(args.cold_bias_gamma, 0.0)
        self.assertEqual(args.cold_bias_min, 0.0)
        self.assertEqual(args.balance_gamma, 0.0)

    def test_cli_validation(self):
        for bad_argv in (
            ["--chat-ce-frac", "0.12"],
            ["--sim-cecar-prob", "0.7"],
            ["--chat-ce-frac", "1.5", "--chat-ce-jsonl", "x.jsonl"],
            ["--chat-ce-jsonl", "hf:bad", "--chat-ce-frac", "0.12"],
            ["--sim-cecar-cold-keep", "-0.1"],
            ["--sim-cecar-pin-n", "-1"],
            ["--sim-cecar-mix", "1.0:0.5,0.5:0.3,0.0:0.2"],
            ["--sim-cecar-layers", "0.2", "--sim-cecar-mix", "1.0:0.5,0.5:0.3,0.0:0.2", "--sim-cecar-prob", "0.7"],
            ["--sim-cecar-layers", "0.2", "--sim-cecar-mix", "1.0:0.5,0.5:0.2"],
            ["--sim-cecar-layers", "0.2", "--sim-cecar-mix", "-0.5:0.5,0.0:0.5"],
            ["--sim-cecar-layers", "0.2", "--sim-cecar-mix", "1.0:0.5,1.0:0.5"],
            ["--warm-start-expect-kl", "0.2644"],
            ["--warm-start-zero-cold-bias"],
            ["--warm-start-kl-tol", "-0.01"],
            ["--student-from-gguf", "v1.gguf", "--warm-start-from", "v2.pt"],
            ["--archive-steps", "0,60"],
            ["--archive-steps", "60,abc"],
            ["--archive-steps", "60,,120"],
            ["--archive-s3-prefix", "s3://bucket/prefix"],
            ["--archive-steps", "60", "--archive-s3-prefix", "/local/path"],
            ["--early-stop-after", "120"],
            ["--early-stop-after", "-1", "--early-stop-max-unbiased-kl", "0.285"],
            ["--early-stop-patience", "-1"],
            ["--early-stop-patience", "2"],
            ["--early-stop-max-unbiased-kl", "0"],
            ["--smoke-mode"],
            ["--smoke-mode", "--chat-ce-jsonl", "x.jsonl", "--chat-ce-frac", "0.12"],
            ["--smoke-mode", "--chat-ce-jsonl", "x.jsonl", "--chat-ce-frac", "0.12", "--sim-cecar-layers", "0.2", "--max-steps", "1"],
            ["--smoke-mode", "--sim-cecar-layers", "0.2", "--chat-ce-jsonl", "x.jsonl"],
            ["--smoke-mode", "--sim-cecar-layers", "0.2", "--chat-ce-jsonl", "x.jsonl", "--chat-ce-frac", "1.0"],
            ["--smoke-mode", "--sim-cecar-layers", "0.2", "--sim-cecar-mix", "1.0:0.5,0.5:0.3,0.0:0.2", "--max-steps", "2"],
        ):
            with self.assertRaises(SystemExit, msg=str(bad_argv)):
                m.parse_args(bad_argv)

        smoke = m.parse_args([
            "--smoke-mode",
            "--max-steps", "10",
            "--eval-every", "50",
            "--chat-ce-jsonl", "x.jsonl",
            "--chat-ce-frac", "0.12",
            "--sim-cecar-layers", "0.2",
        ])
        self.assertTrue(smoke.smoke_mode)
        self.assertEqual(smoke.max_steps, 10)
        self.assertEqual(smoke.eval_every, 10)

        # Chat CE is fully optional in smoke mode.
        smoke_no_ce = m.parse_args([
            "--smoke-mode",
            "--max-steps", "10",
            "--sim-cecar-layers", "0.2",
            "--sim-cecar-mix", "1.0:0.5,0.5:0.3,0.0:0.2",
        ])
        self.assertTrue(smoke_no_ce.smoke_mode)
        self.assertIsNone(smoke_no_ce.chat_ce_jsonl)
        self.assertEqual(smoke_no_ce.chat_ce_frac, 0.0)
        self.assertEqual(smoke_no_ce.sim_cecar_mix, "1.0:0.5,0.5:0.3,0.0:0.2")

        smoke_hf = m.parse_args([
            "--smoke-mode",
            "--max-steps", "10",
            "--sim-cecar-layers", "0.2",
            "--sim-cecar-mix", "1.0:0.5,0.5:0.3,0.0:0.2",
            "--chat-ce-jsonl", "hf:HuggingFaceH4/ultrachat_200k:train_sft:20000",
            "--chat-ce-frac", "0.12",
        ])
        self.assertEqual(smoke_hf.chat_ce_jsonl, "hf:HuggingFaceH4/ultrachat_200k:train_sft:20000")

    def test_parsers_sim_mix_archive_steps_hf_spec(self):
        mix = m.parse_sim_cecar_mix("1.0:0.5,0.5:0.3,0.0:0.2")
        self.assertEqual(len(mix), 3)
        self.assertAlmostEqual(mix[0][0], 1.0)
        self.assertAlmostEqual(mix[0][1], 0.5)
        self.assertAlmostEqual(mix[1][0], 0.5)
        self.assertAlmostEqual(mix[1][1], 0.3)
        self.assertAlmostEqual(mix[2][0], 0.0)
        self.assertAlmostEqual(mix[2][1], 0.2)
        self.assertIsNone(m.parse_sim_cecar_mix(None))
        self.assertIsNone(m.parse_sim_cecar_mix("  "))
        self.assertEqual(m._sim_scale_tag(0.0), "0p0")
        self.assertEqual(m._sim_scale_tag(0.5), "0p5")
        self.assertEqual(m._sim_scale_tag(1.0), "1p0")
        self.assertEqual(m._sim_scale_tag(0.25), "0p25")
        for bad_mix in ("1.0:0.5,,0.0:0.5", "1.0", "1.0:0.5,0.5:0.1", "-0.1:0.5,0.0:0.5", "1.0:0.5,1.0:0.5"):
            with self.assertRaises(ValueError, msg=bad_mix):
                m.parse_sim_cecar_mix(bad_mix)

        self.assertEqual(m.parse_archive_steps("360,60,120,240,180,60"), (60, 120, 180, 240, 360))
        self.assertEqual(m.parse_archive_steps(None), ())
        for bad_arch in ("0,60", "-5", "60,,120", "abc"):
            with self.assertRaises(ValueError, msg=bad_arch):
                m.parse_archive_steps(bad_arch)

        self.assertEqual(
            m.parse_chat_ce_hf_spec("hf:HuggingFaceH4/ultrachat_200k:train_sft"),
            ("HuggingFaceH4/ultrachat_200k", "train_sft", 20000),
        )
        self.assertEqual(
            m.parse_chat_ce_hf_spec("hf:HuggingFaceH4/ultrachat_200k:train_sft:5000"),
            ("HuggingFaceH4/ultrachat_200k", "train_sft", 5000),
        )
        for bad_hf in ("not_hf", "hf:onlyrepo", "hf:repo:split:0", "hf:repo:split:abc"):
            with self.assertRaises(ValueError, msg=bad_hf):
                m.parse_chat_ce_hf_spec(bad_hf)

    def test_parse_sim_cecar_layers(self):
        lam95 = "0.18,0.29,0.29,0.33,0.33,0.44,0.12,0.21,0.21,0.21,0.25,0.15,0.18,0.12,0.15,0.21,0.44,0.00,0.38,0.29,0.21,0.25,0.50,0.18"
        vals = m.parse_sim_cecar_layers(lam95, 24)
        self.assertEqual(len(vals), 24)
        self.assertAlmostEqual(vals[0], 0.18)
        self.assertAlmostEqual(vals[17], 0.0)
        self.assertAlmostEqual(vals[22], 0.50)
        self.assertIsNone(m.parse_sim_cecar_layers("", 24))
        self.assertIsNone(m.parse_sim_cecar_layers(None, 24))
        with self.assertRaises(ValueError):
            m.parse_sim_cecar_layers("0.1,0.2", 24)
        with self.assertRaises(ValueError):
            m.parse_sim_cecar_layers("0.1,-0.2,0.0,0.0,0.0,0.0", 6)

    def test_resolve_tokenizer_dir_honors_env(self):
        with mock.patch.dict(os.environ, {"INKLING_TOKENIZER_DIR": "/tmp/custom-inkling-tok"}):
            self.assertEqual(m.resolve_tokenizer_dir(), Path("/tmp/custom-inkling-tok"))
            self.assertEqual(m.resolve_tokenizer_dir(Path("/tmp/explicit-tok")), Path("/tmp/explicit-tok"))


class TestWarmStartV2(unittest.TestCase):
    def test_warm_start_reconstructs_exact_v2_student_and_restarts_schedule(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            gguf_path, run3_path, v2_ckpt, v2_kl, ref_logits, packed_eval = _build_synthetic_v2_artifacts(td, seed=42)

            # Direct reconstruction check: fresh model + QAT GGUF + run3 subtraction + warm-start matches v2 bit-exact.
            args = m.parse_args([
                "--dry-run-tiny", "--seed", "42", "--device", "cpu",
                "--student-from-gguf", str(gguf_path),
                "--init-from", str(run3_path),
                "--warm-start-from", str(v2_ckpt),
                "--warm-start-expect-kl", str(v2_kl),
            ])
            model, _ = m.tiny_model(args)
            parts = m.get_parts(model)
            hot = [3, 1, 7, 0, 12, 9]
            hot_experts = [list(hot) for _ in range(len(parts.text.layers))]
            m.inject_ws_student(parts.text, parts.head_owner, hot_experts, args)
            model.to("cpu")
            m.set_resting_shape(parts, args.student_passes, args.student_topk)
            m.load_student_qat_from_gguf(parts, hot_experts, str(gguf_path), args)
            trainable = m.freeze_and_select(parts)
            m.apply_run3_init(parts, torch.load(run3_path, map_location="cpu", weights_only=False), args)
            info = m.apply_warm_start(parts, trainable, hot_experts, torch.load(v2_ckpt, map_location="cpu", weights_only=False), args)
            self.assertEqual(info["source_step"], 220)
            with torch.no_grad(), m.shape(parts, args.student_passes, args.student_topk, lora=True):
                got_logits = parts.full(input_ids=packed_eval[0], use_cache=False).logits
            self.assertEqual(float((got_logits - ref_logits).abs().max().item()), 0.0)

            # End-to-end main() check: step counter restarts from 0 and executes max_steps=4 new updates.
            out2 = td / "phase1_out"
            with mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None):
                m.main([
                    "--dry-run-tiny", "--seed", "42", "--device", "cpu",
                    "--out", str(out2),
                    "--student-from-gguf", str(gguf_path),
                    "--init-from", str(run3_path),
                    "--warm-start-from", str(v2_ckpt),
                    "--warm-start-expect-kl", str(v2_kl),
                    "--warm-start-kl-tol", "0.001",
                    "--max-steps", "4",
                    "--eval-every", "4",
                    "--save-every", "4",
                ])
            st = json.loads((out2 / "state.json").read_text())
            self.assertEqual(st["step"], 4)
            self.assertEqual(st["seqs"], 8)
            eval_rows = [json.loads(line) for line in (out2 / "eval.jsonl").read_text().splitlines() if line.strip()]
            self.assertEqual([r["step"] for r in eval_rows], [0, 4])
            self.assertAlmostEqual(eval_rows[0]["eval_kl"], v2_kl, places=4)
            saved = torch.load(out2 / "ckpt.pt", map_location="cpu", weights_only=False)
            self.assertEqual(saved["state"]["step"], 4)
            self.assertEqual(saved["sched"]["last_epoch"], 4)
            self.assertEqual(saved["meta"]["warm_start_from"], str(v2_ckpt))

            # Preemption resume skips warm-start & step-0 self-check while still subtracting run3.
            with mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None):
                m.main([
                    "--dry-run-tiny", "--seed", "42", "--device", "cpu",
                    "--out", str(out2),
                    "--resume",
                    "--student-from-gguf", str(gguf_path),
                    "--init-from", str(run3_path),
                    "--warm-start-from", str(v2_ckpt),
                    "--warm-start-expect-kl", "999.0",
                    "--max-steps", "6",
                ])

    def test_warm_start_self_check_fails_loudly_before_any_optimizer_step(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            gguf_path, run3_path, v2_ckpt, v2_kl, _ref_logits, _packed_eval = _build_synthetic_v2_artifacts(td, seed=42)
            out2 = td / "fail_out"
            step_calls = 0
            orig_ts = m.train_step

            def _counting_ts(*a, **kw):
                nonlocal step_calls
                step_calls += 1
                return orig_ts(*a, **kw)

            with mock.patch.object(m, "train_step", _counting_ts), mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None):
                with self.assertRaises(RuntimeError) as ctx:
                    m.main([
                        "--dry-run-tiny", "--seed", "42", "--device", "cpu",
                        "--out", str(out2),
                        "--student-from-gguf", str(gguf_path),
                        "--init-from", str(run3_path),
                        "--warm-start-from", str(v2_ckpt),
                        "--warm-start-expect-kl", str(v2_kl + 1.5),
                        "--warm-start-kl-tol", "0.01",
                        "--max-steps", "4",
                    ])
            self.assertIn("before any optimizer step", str(ctx.exception))
            self.assertEqual(step_calls, 0)
            self.assertFalse((out2 / "ckpt.pt").exists())
            self.assertFalse((out2 / "eval.jsonl").exists())

    def test_refuses_v2_ckpt_directly_in_init_from_with_gguf(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            gguf_path, _run3_path, v2_ckpt, _v2_kl, _ref_logits, _packed_eval = _build_synthetic_v2_artifacts(td, seed=42)
            out2 = td / "bad_init"
            with self.assertRaises(SystemExit) as ctx:
                m.main([
                    "--dry-run-tiny", "--seed", "42", "--device", "cpu",
                    "--out", str(out2),
                    "--student-from-gguf", str(gguf_path),
                    "--init-from", str(v2_ckpt),
                    "--max-steps", "2",
                ])
            self.assertIn("warm-start-from", str(ctx.exception))

    def test_warm_start_scale_rescaling_and_expect_kl_resolution(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            gguf_path, run3_path, v2_ckpt, v2_kl, ref_logits, packed_eval = _build_synthetic_v2_artifacts(td, seed=42)
            v2_blob = torch.load(v2_ckpt, map_location="cpu", weights_only=False)

            # Precedence: CLI > ckpt.state > sibling eval.jsonl; error if none present.
            self.assertEqual(m.resolve_warm_start_expect_kl(str(v2_ckpt), v2_blob, 0.25), (0.25, "cli"))
            kl_from_file, src = m.resolve_warm_start_expect_kl(str(v2_ckpt), v2_blob, None)
            self.assertAlmostEqual(kl_from_file, v2_kl, places=4)
            self.assertTrue(src.endswith("eval.jsonl"))
            (v2_ckpt.parent / "eval.jsonl").unlink()
            with self.assertRaises(RuntimeError):
                m.resolve_warm_start_expect_kl(str(v2_ckpt), v2_blob, None)

            # Different lora_alpha / expert_lora_alpha rescales B so forward logits stay identical.
            args = m.parse_args(["--dry-run-tiny", "--seed", "42", "--device", "cpu"])
            args.lora_alpha = 16.0
            args.expert_lora_alpha = 4.0
            args.student_from_gguf = str(gguf_path)
            args.init_from = str(run3_path)
            model, _ = m.tiny_model(args)
            parts = m.get_parts(model)
            hot = [3, 1, 7, 0, 12, 9]
            hot_experts = [list(hot) for _ in range(len(parts.text.layers))]
            m.inject_ws_student(parts.text, parts.head_owner, hot_experts, args)
            model.to("cpu")
            m.set_resting_shape(parts, args.student_passes, args.student_topk)
            m.load_student_qat_from_gguf(parts, hot_experts, str(gguf_path), args)
            trainable = m.freeze_and_select(parts)
            m.apply_run3_init(parts, torch.load(run3_path, map_location="cpu", weights_only=False), args)
            m.apply_warm_start(parts, trainable, hot_experts, v2_blob, args)
            with torch.no_grad(), m.shape(parts, args.student_passes, args.student_topk, lora=True):
                got_logits = parts.full(input_ids=packed_eval[0], use_cache=False).logits
            self.assertLess(float((got_logits - ref_logits).abs().max().item()), 1e-5)


class TestGlaiveRepair(unittest.TestCase):
    def setUp(self):
        self.tok = m._TinyTokenizer()
        self.sys_add = (
            'SYSTEM: You are a helpful assistant with access to the following functions. Use them if required - '
            '{"name": "add", "description": "Add two numbers", "parameters": {"type": "object", '
            '"properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}}'
        )

    def test_opt_in_repair_vs_default_legacy(self):
        raw_chat = (
            'USER: 2+2?\n'
            'ASSISTANT: <functioncall> {"name": "add", "arguments": "{\\"a\\": 2, \\"b\\": 2}"} <|endoftext|>\n'
            'FUNCTION RESPONSE: {"r": 4}\n'
            'ASSISTANT: 4. <|endoftext|>'
        )
        _nat_def, prm_def = m.format_glaive_variants({"system": self.sys_add, "chat": raw_chat}, self.tok)
        self.assertIsNotNone(prm_def)
        self.assertIn("<functioncall>", prm_def["text"].lower())

        for chat in (
            'USER: 2+2?\nASSISTANT: <functioncall> {"name": "add", "arguments": {"a": 2, "b": 2}} </functioncall>\nFUNCTION RESPONSE: {"r": 4}\nASSISTANT: 4.',
            raw_chat,
            'USER: 2+2?\nASSISTANT: Checking now.\n<functioncall> {"name": "add", "arguments": {"a": 2, "b": 2}}\nFUNCTION RESPONSE: {"r": 4}\nASSISTANT: 4.',
        ):
            nat, prm = m.format_glaive_variants({"system": self.sys_add, "chat": chat}, self.tok, repair_tool_rows=True)
            self.assertIsNotNone(nat)
            self.assertIsNotNone(prm)
            self.assertIn("<tool_call>", prm["text"])
            self.assertIn("</tool_call>", prm["text"])
            self.assertNotIn("<functioncall>", prm["text"].lower())
            self.assertNotIn("<functioncall>", nat["text"].lower())
            self.assertNotIn("<|endoftext|>", prm["text"])
            self.assertTrue(m._tags_balanced(prm["text"]))
            self.assertTrue(m._tags_balanced(nat["text"]))

    def test_unparseable_call_and_orphan_tool_rows_dropped_when_enabled(self):
        cases = [
            'USER: 2+2?\nASSISTANT: <functioncall> {"name": "add", "arguments": "{\'a\': 2}"}\nFUNCTION RESPONSE: {"r": 4}\nASSISTANT: 4.',
            'USER: 2+2?\nASSISTANT: <functioncall> {"name": "add", "arguments": {"a": 2\nFUNCTION RESPONSE: {"r": 4}\nASSISTANT: 4.',
            'USER: 2+2?\nASSISTANT: Sure.\nFUNCTION RESPONSE: {"r": 4}\nASSISTANT: 4.',
            'USER: 2+2?\nFUNCTION RESPONSE: {"r": 4}\nASSISTANT: 4.',
            'USER: 2+2?\nASSISTANT: <tool_call>{"name": "add", "arguments": {"a": 2, "b": 2}}\nFUNCTION RESPONSE: {"r": 4}\nASSISTANT: 4.',
            'USER: 2+2?\nASSISTANT: <tool_call>{"name": "add", "arguments": {"a": 1, "b": 2}}</tool_call>\n<tool_call>BAD</tool_call>\nFUNCTION RESPONSE: {"r": 3}\nASSISTANT: 3.',
        ]
        for chat in cases:
            nat, prm = m.format_glaive_variants({"system": self.sys_add, "chat": chat}, self.tok, repair_tool_rows=True)
            self.assertIsNone(nat, chat)
            self.assertIsNone(prm, chat)

    def test_irrelevance_and_tag_balance_helper(self):
        row = {"system": self.sys_add, "chat": "USER: Say hi.\nASSISTANT: Hi there!"}
        _nat, prm = m.format_glaive_variants(row, self.tok, repair_tool_rows=True)
        self.assertIsNotNone(prm)
        self.assertTrue(m._tags_balanced(prm["text"]))
        self.assertFalse(m._tags_balanced("<tool_call>a<tool_call>b</tool_call></tool_call>"))
        self.assertFalse(m._tags_balanced("</tool_call><tool_call>a</tool_call>"))
        self.assertFalse(m._tags_balanced("<FUNCTIONCALL>a</FUNCTIONCALL>"))

    def test_real_tokenizer_verify_formats_if_present(self):
        tok_dir = m.resolve_tokenizer_dir()
        if not tok_dir.is_dir():
            self.skipTest(f"real tokenizer not found at {tok_dir}")
        m.verify_formats(tok_dir)


class TestChatCEAndSimCECAR(unittest.TestCase):
    def test_chat_ce_excludes_tool_conversations_and_assistant_tool_calls(self):
        tok = m._TinyTokenizer()
        tool_rows = [
            # Tool reply role -> drop whole conversation (never drop reply and keep later answer).
            {"messages": [
                {"role": "user", "content": "Revenue growth?"},
                {"role": "assistant", "content": '<tool_call>\n<function=kb_lookup>\n<parameter=query>rev</parameter>\n</function>\n</tool_call>'},
                {"role": "tool", "content": '{"rev": [10, 12]}'},
                {"role": "assistant", "content": "20%."},
            ]},
            # Role=tool without <tool_call> tags.
            {"messages": [
                {"role": "user", "content": "Check order"},
                {"role": "tool", "content": '{"status": "shipped"}'},
                {"role": "assistant", "content": "It shipped."},
            ]},
            # Assistant <tool_call> target with no system message and no role=tool (heal_v1 companion style).
            {"kind": "companion", "messages": [
                {"role": "user", "content": "What was revenue change?"},
                {"role": "assistant", "content": "<tool_call>\n<function=find_docs>\n<parameter=q>rev</parameter>\n</function>\n</tool_call>"},
            ]},
            # JSON <tool_call> + <tool_result> in user message.
            {"messages": [
                {"role": "user", "content": "When founded?"},
                {"role": "assistant", "content": '<tool_call>{"name": "kb_lookup", "arguments": {"query": "X"}}</tool_call>'},
                {"role": "user", "content": '<tool_result name="kb_lookup">{"year": 1995}</tool_result>'},
                {"role": "assistant", "content": "1995."},
            ]},
            # Tool-declaration system prompt even when assistant declines / asks clarification.
            {"messages": [
                {"role": "system", "content": 'Use a tool when it gets you something you can\'t know.\n<tools>\n{"name": "checkSSL"}\n</tools>'},
                {"role": "user", "content": "Check SSL"},
                {"role": "assistant", "content": "Please provide the URL."},
            ]},
            {"messages": [
                {"role": "system", "content": "Available tools:\n{\"name\": \"f\"}\nCall a tool by writing JSON."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "No tool needed."},
            ]},
            # Structured OpenAI tools / tool_calls fields.
            {"tools": [{"type": "function", "function": {"name": "f"}}], "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hi"},
            ]},
            {"messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": {}}}]},
            ]},
            # Pre-rendered text with tool invocation.
            {"text": f"<|message_user|>{m.CONTENT_TEXT}hi{m.END_MESSAGE}{m.MESSAGE_MODEL}f<|content_invoke_tool_json|>{{}}{m.END_MESSAGE}{m.END_SAMPLING}"},
        ]
        for row in tool_rows:
            self.assertIsNone(m.format_chat_ce_row(row, tok), f"expected drop for {row}")

    def test_chat_ce_never_supervises_thinking_segment(self):
        tok = m._TinyTokenizer()
        # Pre-rendered text with thinking segment or non-zero effort is rejected by format_chat_ce_row.
        think_text = (
            f"<|message_system|>{m.CONTENT_TEXT}Thinking effort level: 0.9{m.END_MESSAGE}"
            f"<|message_user|>{m.CONTENT_TEXT}2+2?{m.END_MESSAGE}"
            f"{m.MESSAGE_MODEL}{m.CONTENT_THINKING}let me think{m.END_MESSAGE}"
            f"{m.MESSAGE_MODEL}{m.CONTENT_TEXT}yo{m.END_MESSAGE}{m.END_SAMPLING}"
        )
        self.assertIsNone(m.format_chat_ce_row({"text": think_text}, tok))
        eff_nonzero_text = (
            f"<|message_system|>{m.CONTENT_TEXT}Thinking effort level: 0.45{m.END_MESSAGE}"
            f"<|message_user|>{m.CONTENT_TEXT}hi{m.END_MESSAGE}"
            f"{m.MESSAGE_MODEL}{m.CONTENT_TEXT}yo{m.END_MESSAGE}{m.END_SAMPLING}"
        )
        self.assertIsNone(m.format_chat_ce_row({"text": eff_nonzero_text}, tok))

        # Defense-in-depth: even if prepare_chat_ce is called directly with a thinking segment,
        # zero thinking tokens (and not <|content_thinking|>) are supervised.
        item = m.prepare_chat_ce(think_text, tok, 256)
        self.assertIsNotNone(item)
        ids, mask = item
        targets = [ids[p + 1] for p, flag in enumerate(mask) if flag]
        self.assertEqual(len(targets), 5)  # <|content_text|>, y, o, <|end_message|>, <|content_model_end_sampling|>
        self.assertNotIn(tok.SPECIAL[m.CONTENT_THINKING], targets)
        self.assertEqual(targets[0], tok.SPECIAL[m.CONTENT_TEXT])
        self.assertEqual(targets[-1], tok.SPECIAL[m.END_SAMPLING])

        # Thinking-only text yields None.
        think_only = (
            f"<|message_user|>{m.CONTENT_TEXT}hi{m.END_MESSAGE}"
            f"{m.MESSAGE_MODEL}{m.CONTENT_THINKING}only thoughts{m.END_MESSAGE}"
        )
        self.assertIsNone(m.prepare_chat_ce(think_only, tok, 256))

    def test_chat_ce_stream_logs_kept_dropped_and_fails_on_zero_rows(self):
        tok = m._TinyTokenizer()
        clean_row = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
        tool_row = {"messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": '<tool_call>{"name": "f", "arguments": {}}</tool_call>'},
            {"role": "tool", "content": "{}"},
            {"role": "assistant", "content": "a"},
        ]}
        think_row = {"text": f"{m.MESSAGE_MODEL}{m.CONTENT_THINKING}x{m.END_MESSAGE}{m.MESSAGE_MODEL}{m.CONTENT_TEXT}y{m.END_MESSAGE}"}

        with tempfile.TemporaryDirectory() as td:
            all_bad = Path(td) / "all_bad.jsonl"
            all_bad.write_text("\n".join(json.dumps(r) for r in (tool_row, think_row)) + "\n")
            with self.assertLogs("distill_v2", level="INFO") as cm:
                with self.assertRaises(RuntimeError):
                    m._stream_chat_ce_jsonl(str(all_bad), tok, 42)
            self.assertTrue(any("kept=0 dropped=2" in msg for msg in cm.output), cm.output)

            empty_file = Path(td) / "empty.jsonl"
            empty_file.write_text("")
            with self.assertRaises(RuntimeError):
                m._stream_chat_ce_jsonl(str(empty_file), tok, 42)

            mixed = Path(td) / "mixed.jsonl"
            mixed.write_text("\n".join(json.dumps(r) for r in (clean_row, tool_row, clean_row, think_row)) + "\n")
            kept, counts = m.load_chat_ce_rows(str(mixed), tok)
            self.assertEqual(len(kept), 2)
            self.assertEqual(counts, {
                "total": 4, "kept": 2, "dropped": 2,
                "dropped_tool": 1, "dropped_thinking": 1, "dropped_invalid": 0,
            })
            with self.assertLogs("distill_v2", level="INFO") as cm2:
                stream = m._stream_chat_ce_jsonl(str(mixed), tok, 42)
                first = next(stream)
            self.assertIn("Thinking effort level: 0", first["text"])
            self.assertTrue(any("total=4 kept=2 dropped=2" in msg for msg in cm2.output), cm2.output)

    def test_chat_ce_effort0_mask_and_no_teacher_forward(self):
        args, parts, _hot, trainable, recorder = _make_tiny_student(seed=7)
        tok = m._TinyTokenizer()
        row = {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "yo", "reasoning_content": "should be ignored", "thinking": "also ignored"},
                {"role": "user", "content": "ok"},
                {"role": "assistant", "content": "yes"},
            ]
        }
        fmt = m.format_chat_ce_row(row, tok)
        self.assertIsNotNone(fmt)
        self.assertIn("Thinking effort level: 0", fmt["text"])
        self.assertNotIn("<|content_thinking|>", fmt["text"])
        self.assertNotIn("should be ignored", fmt["text"])
        self.assertNotIn("also ignored", fmt["text"])

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ce.jsonl"
            p.write_text("\n".join(json.dumps(row) for _ in range(4)) + "\n")
            batch = next(m.chat_ce_batches(tok, m._stream_chat_ce_jsonl(str(p), tok, 7), 64, 2, tok.pad_token_id, args.device))
        self.assertTrue(batch.kl_off)
        self.assertEqual(int(batch.t_ids.numel()), 0)
        self.assertEqual(int(batch.s_mask.sum().item()), 22)

        zero_args = argparse.Namespace(**{
            **vars(args),
            "cold_loss": 0.0, "cold_bias_gamma": 0.0, "cold_bias_min": 0.0, "balance_gamma": 0.0,
        })
        opt, sched = m.build_optimizer(trainable, zero_args)
        orig_tf = m.teacher_forward
        calls = 0

        def _count_tf(*a, **kw):
            nonlocal calls
            calls += 1
            return orig_tf(*a, **kw)

        m.teacher_forward = _count_tf
        try:
            stats = m.train_step(parts, itertools.repeat(batch), opt, sched, trainable, 0, zero_args, recorder)
        finally:
            m.teacher_forward = orig_tf
        self.assertEqual(calls, 0)
        self.assertEqual(stats["batch_kind"], "chat_ce")
        self.assertIn("chat_ce", stats)
        self.assertNotIn("layer_mse", stats)
        self.assertNotIn("ro_kl", stats)
        self.assertNotIn("cold_mass", stats)
        self.assertTrue(math.isfinite(stats["loss"]) and stats["grad_norm"] > 0.0)
        for r in m.routers(parts):
            self.assertEqual(float(r.student_bias_delta.abs().max()), 0.0)

    def test_sim_cecar_pin_mask_separate_from_adapter_mapping_and_dual_eval(self):
        args, parts, hot_experts, trainable, recorder = _make_tiny_student(seed=11)
        n_lay = len(m.routers(parts))
        vocab = parts.text.config.unpadded_vocab_size
        packed_eval = [torch.tensor([next(m.random_blocks(vocab, 32, 100 + s)) for _ in range(2)], device=args.device) for s in range(2)]
        tok = m._TinyTokenizer()
        ro_text = (
            f"<|message_system|><|content_text|>0{m.END_MESSAGE}"
            f"<|message_user|><|content_text|>2{m.END_MESSAGE}"
            f"{m.MESSAGE_MODEL}<|content_text|>4{m.END_MESSAGE}"
        )
        ro_item = m.prepare_rollout(ro_text, True, False, tok, 32, "")
        ro_eval = [m.collate_rollouts([ro_item, ro_item], tok.pad_token_id, args.device)]

        ev_off = m.evaluate(parts, packed_eval, ro_eval, args, recorder, ro_eval)
        self.assertNotIn("eval_sim_cecar_kl", ev_off)
        self.assertEqual(set(ev_off), {"eval_kl", "eval_ro_kl", "eval_tool_if_kl", "eval_layer_mse", "eval_cold_pct", "eval_cold_per_tok"})

        r0 = m.routers(parts)[0]
        exp0 = parts.text.layers[0].mlp.experts
        h = torch.randn(2, 8, r0.hidden_dim, device=args.device)
        with torch.no_grad():
            _, _, idx_base = r0(h)

        # Pin 4 of the 6 hot experts: adapter mapping stays 6, pinned mask is hot[:4] = [3, 1, 7, 0].
        m.configure_sim_cecar(parts, ",".join(["20.0"] * n_lay), pin_n=4)
        self.assertEqual(int(r0.hot_mask.sum().item()), 6)
        self.assertEqual(len(exp0._g2l_py), 6)
        self.assertEqual(int(exp0.gu_lora_A.shape[0]), 6)
        self.assertEqual(int(r0._sim_pin_mask_cpu.sum().item()), 4)
        self.assertEqual(len(r0._sim_unpinned_idx_cpu), 12)
        for unpinned_hot in hot_experts[0][4:]:
            self.assertTrue(bool(r0.hot_mask[unpinned_hot].item()))
            self.assertFalse(bool(r0._sim_pin_mask_cpu[unpinned_hot].item()))
            self.assertIn(unpinned_hot, r0._sim_unpinned_idx_cpu.tolist())

        with torch.no_grad():
            with m.sim_cecar_context(parts, cold_keep=0.0, gen=torch.Generator().manual_seed(1), enabled=True):
                self.assertEqual(int(r0._sim_cached_f.sum().item()), 4)
                for unpinned_hot in hot_experts[0][4:]:
                    self.assertEqual(float(r0._sim_cached_f[unpinned_hot].item()), 0.0)
                logits_s, w_s, idx_s = r0(h)
                self.assertTrue(bool(r0._sim_pin_mask_cpu[idx_s.cpu()].all().item()))
                sc = r0.score_fn(logits_s)
                exp_w = sc.gather(1, idx_s)
                exp_w = exp_w / (exp_w.sum(dim=-1, keepdim=True) + 1e-20) * r0.routed_scaling_factor
                self.assertLess(float((w_s - exp_w).abs().max().item()), 1e-6)
            # cold_keep=1.0 adds identical bonus to every expert -> identical top-k set to unbiased routing.
            m.configure_sim_cecar(parts, ",".join(["0.25"] * n_lay), pin_n=4)
            with m.sim_cecar_context(parts, cold_keep=1.0, gen=torch.Generator().manual_seed(2), enabled=True):
                _, _, idx_all = r0(h)
                self.assertTrue(torch.equal(torch.sort(idx_all, dim=-1).values, torch.sort(idx_base, dim=-1).values))
            # Unpinned pool has 12 experts; cold_keep=0.25 -> 4 pinned + 3 ring = 7 cached.
            m.configure_sim_cecar(parts, ",".join(["20.0"] * n_lay), pin_n=4)
            with m.sim_cecar_context(parts, cold_keep=0.25, gen=torch.Generator().manual_seed(3), enabled=True):
                self.assertEqual(int(r0._sim_cached_f.sum().item()), 7)
            # pin_n=0 with cold_keep=0.0 gives zero bonus -> matches unbiased routing.
            m.configure_sim_cecar(parts, ",".join(["0.4"] * n_lay), pin_n=0)
            with m.sim_cecar_context(parts, cold_keep=0.0, gen=torch.Generator().manual_seed(4), enabled=True):
                self.assertEqual(int(r0._sim_cached_f.sum().item()), 0)
                _, _, idx_zero = r0(h)
                self.assertTrue(torch.equal(torch.sort(idx_zero, dim=-1).values, torch.sort(idx_base, dim=-1).values))
        self.assertFalse(m.LoRAState.sim_cecar)

        with self.assertRaises(ValueError):
            m.configure_sim_cecar(parts, ",".join(["0.4"] * n_lay), pin_n=17)

        with torch.no_grad(), m.shape(parts, args.teacher_passes, args.teacher_topk, lora=False):
            t_ref = parts.full(input_ids=packed_eval[0], use_cache=False).logits
        m.configure_sim_cecar(parts, ",".join(["0.4"] * n_lay), pin_n=4)
        with torch.no_grad(), m.sim_cecar_context(parts, cold_keep=0.12, gen=torch.Generator().manual_seed(4), enabled=True):
            with m.shape(parts, args.teacher_passes, args.teacher_topk, lora=False):
                t_sim = parts.full(input_ids=packed_eval[0], use_cache=False).logits
        self.assertEqual(float((t_ref - t_sim).abs().max().item()), 0.0)

        sim_args = argparse.Namespace(**{
            **vars(args),
            "cold_loss": 0.0, "cold_bias_gamma": 0.0, "balance_gamma": 0.0,
            "sim_cecar_layers": ",".join(["0.4"] * n_lay),
            "sim_cecar_prob": 1.0,
            "sim_cecar_cold_keep": 0.12,
            "sim_cecar_pin_n": 4,
        })
        m.configure_sim_cecar(parts, sim_args.sim_cecar_layers, pin_n=sim_args.sim_cecar_pin_n)
        ev_on = m.evaluate(parts, packed_eval, ro_eval, sim_args, recorder, ro_eval)
        self.assertEqual(ev_on["eval_kl"], ev_off["eval_kl"])
        self.assertEqual(ev_on["eval_ro_kl"], ev_off["eval_ro_kl"])
        self.assertEqual(ev_on["eval_tool_if_kl"], ev_off["eval_tool_if_kl"])
        for k in (
            "eval_sim_cecar_kl", "eval_sim_cecar_ro_kl", "eval_sim_cecar_tool_if_kl",
            "eval_sim_cecar_cold_pct", "eval_sim_cecar_cold_per_tok",
            "eval_sim_cecar_unpinned_pct", "eval_sim_cecar_unpinned_per_tok",
        ):
            self.assertIn(k, ev_on)
            self.assertTrue(math.isfinite(ev_on[k]))

        opt, sched = m.build_optimizer(trainable, sim_args)
        st = m.train_step(parts, itertools.repeat(packed_eval[0]), opt, sched, trainable, 0, sim_args, recorder)
        self.assertEqual(st["sim_cecar"], 1.0)
        self.assertTrue(math.isfinite(st["loss"]) and st["grad_norm"] > 0.0)


class TestSmokeMode(unittest.TestCase):
    def test_mixed_iter_smoke_mode_guarantees_ce_and_kl_in_first_3_steps(self):
        for seed in (0, 7, 42, 123):
            it = m.make_mixed_batch_iter(
                itertools.repeat("ord"), itertools.repeat("ro"), itertools.repeat("ce"),
                grad_accum=2, rollout_frac=0.50, chat_ce_frac=1e-6, seed=seed, smoke_mode=True,
            )
            steps = [[next(it) for _ in range(2)] for _ in range(10)]
            self.assertEqual(steps[0], ["ro", "ro"])
            self.assertEqual(steps[1], ["ce", "ce"])
            self.assertEqual(steps[2], ["ord", "ord"])

        # Non-smoke mode at seed=42 and frac=0.12 hits no CE in the first 10 steps (regression check).
        it_normal = m.make_mixed_batch_iter(
            itertools.repeat("ord"), itertools.repeat("ro"), itertools.repeat("ce"),
            grad_accum=1, rollout_frac=0.50, chat_ce_frac=0.12, seed=42, smoke_mode=False,
        )
        first10 = [next(it_normal) for _ in range(10)]
        self.assertNotIn("ce", first10)

    def test_smoke_mode_end_to_end_exercises_ce_kl_and_dual_eval_within_10_steps(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            ce_path = td / "ce.jsonl"
            clean_row = {"messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "yo"},
            ]}
            ce_path.write_text("\n".join(json.dumps(clean_row) for _ in range(4)) + "\n")
            out_dir = td / "smoke_out"
            step_logs: list[dict] = []
            orig_ts = m.train_step

            def _record_ts(*a, **kw):
                res = orig_ts(*a, **kw)
                step_logs.append(res)
                return res

            with mock.patch.object(m, "train_step", _record_ts), mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None):
                m.main([
                    "--dry-run-tiny",
                    "--smoke-mode",
                    "--seed", "42",
                    "--device", "cpu",
                    "--out", str(out_dir),
                    "--max-steps", "4",
                    "--eval-every", "50",
                    "--save-every", "50",
                    "--chat-ce-jsonl", str(ce_path),
                    "--chat-ce-frac", "0.12",
                    "--sim-cecar-layers", "0.2,0.2,0.2,0.2,0.2,0.2",
                    "--sim-cecar-prob", "0.7",
                    "--sim-cecar-cold-keep", "0.12",
                    "--sim-cecar-pin-n", "4",
                    "--cold-loss", "0",
                    "--cold-bias-gamma", "0",
                    "--balance-gamma", "0",
                ])

            self.assertEqual(len(step_logs), 4)
            self.assertEqual(step_logs[0]["batch_kind"], "rollout")
            self.assertEqual(step_logs[0]["sim_cecar"], 1.0)
            self.assertEqual(step_logs[1]["batch_kind"], "chat_ce")
            self.assertIn("chat_ce", step_logs[1])
            self.assertEqual(step_logs[2]["batch_kind"], "ordinary")
            self.assertEqual(step_logs[2]["sim_cecar"], 0.0)

            eval_rows = [json.loads(line) for line in (out_dir / "eval.jsonl").read_text().splitlines() if line.strip()]
            self.assertEqual([r["step"] for r in eval_rows], [0, 4])
            for row in eval_rows:
                self.assertIn("eval_kl", row)
                self.assertIn("eval_sim_cecar_kl", row)
                self.assertIn("eval_sim_cecar_unpinned_pct", row)
                self.assertTrue(math.isfinite(row["eval_kl"]) and math.isfinite(row["eval_sim_cecar_kl"]))

    def test_smoke_mode_optional_chat_ce_with_sim_cecar_mix(self):
        with tempfile.TemporaryDirectory() as td_str:
            out_dir = Path(td_str) / "smoke_no_ce"
            step_logs: list[dict] = []
            orig_ts = m.train_step

            def _record_ts(*a, **kw):
                res = orig_ts(*a, **kw)
                step_logs.append(res)
                return res

            with mock.patch.object(m, "train_step", _record_ts), mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None):
                with self.assertLogs("distill_v2", level="INFO") as cm:
                    m.main([
                        "--dry-run-tiny",
                        "--smoke-mode",
                        "--seed", "42",
                        "--device", "cpu",
                        "--out", str(out_dir),
                        "--max-steps", "4",
                        "--eval-every", "50",
                        "--save-every", "50",
                        "--sim-cecar-layers", "0.2,0.2,0.2,0.2,0.2,0.2",
                        "--sim-cecar-mix", "1.0:0.5,0.5:0.3,0.0:0.2",
                        "--sim-cecar-cold-keep", "0.12",
                        "--sim-cecar-pin-n", "4",
                        "--cold-loss", "0",
                        "--cold-bias-gamma", "0",
                        "--balance-gamma", "0",
                    ])

            self.assertEqual(len(step_logs), 4)
            self.assertEqual(step_logs[0]["batch_kind"], "rollout")
            self.assertEqual(step_logs[0]["sim_cecar_scales"], [1.0])
            self.assertEqual(step_logs[1]["batch_kind"], "ordinary")
            self.assertEqual(step_logs[1]["sim_cecar_scales"], [0.5])
            self.assertEqual(step_logs[2]["sim_cecar_scales"], [0.0])
            self.assertTrue(all(st["batch_kind"] != "chat_ce" for st in step_logs))
            self.assertTrue(any("SMOKE MODE PASSED" in line and "ce_enabled=False" in line for line in cm.output), cm.output)

            eval_rows = [json.loads(line) for line in (out_dir / "eval.jsonl").read_text().splitlines() if line.strip()]
            self.assertEqual([r["step"] for r in eval_rows], [0, 4])
            for row in eval_rows:
                for tag in ("0p0", "0p5", "1p0"):
                    self.assertIn(f"eval_sim_cecar_s{tag}_kl", row)
                    self.assertIn(f"eval_sim_cecar_s{tag}_tool_if_kl", row)
                    self.assertTrue(math.isfinite(row[f"eval_sim_cecar_s{tag}_kl"]))
                    self.assertTrue(math.isfinite(row[f"eval_sim_cecar_s{tag}_tool_if_kl"]))


class TestSimCecarMix(unittest.TestCase):
    def test_scale_application_teacher_invariance_and_multiscale_eval(self):
        args, parts, _hot, trainable, recorder = _make_tiny_student(seed=19)
        n_lay = len(m.routers(parts))
        vocab = parts.text.config.unpadded_vocab_size
        packed_eval = [
            torch.tensor([next(m.random_blocks(vocab, 32, 200 + s)) for _ in range(2)], device=args.device)
            for s in range(2)
        ]
        tok = m._TinyTokenizer()
        ro_text = (
            f"<|message_system|><|content_text|>0{m.END_MESSAGE}"
            f"<|message_user|><|content_text|>2{m.END_MESSAGE}"
            f"{m.MESSAGE_MODEL}<|content_text|>4{m.END_MESSAGE}"
        )
        ro_item = m.prepare_rollout(ro_text, True, False, tok, 32, "")
        ro_eval = [m.collate_rollouts([ro_item, ro_item], tok.pad_token_id, args.device)]

        layers_spec = ",".join(["0.4"] * n_lay)
        m.configure_sim_cecar(parts, layers_spec, pin_n=4)
        r0 = m.routers(parts)[0]
        h = torch.randn(2, 8, r0.hidden_dim, device=args.device)

        with torch.no_grad():
            _, _, idx_unb = r0(h)
            with m.sim_cecar_context(parts, cold_keep=0.12, gen=torch.Generator().manual_seed(5), enabled=True, scale=0.0):
                self.assertFalse(m.LoRAState.sim_cecar)
                _, _, idx_s0 = r0(h)
                self.assertTrue(torch.equal(torch.sort(idx_s0, dim=-1).values, torch.sort(idx_unb, dim=-1).values))
            with m.sim_cecar_context(parts, cold_keep=0.12, gen=torch.Generator().manual_seed(5), enabled=True, scale=0.5):
                self.assertTrue(m.LoRAState.sim_cecar)
                self.assertAlmostEqual(m.LoRAState.sim_cecar_scale, 0.5)
        self.assertFalse(m.LoRAState.sim_cecar)

        # Teacher logits are invariant under both 0.5x and 1.0x sim-cecar scales.
        with torch.no_grad(), m.shape(parts, args.teacher_passes, args.teacher_topk, lora=False):
            t_ref = parts.full(input_ids=packed_eval[0], use_cache=False).logits
        for sc in (0.5, 1.0):
            with torch.no_grad(), m.sim_cecar_context(parts, cold_keep=0.12, gen=torch.Generator().manual_seed(7), enabled=True, scale=sc):
                with m.shape(parts, args.teacher_passes, args.teacher_topk, lora=False):
                    t_sc = parts.full(input_ids=packed_eval[0], use_cache=False).logits
            self.assertEqual(float((t_ref - t_sc).abs().max().item()), 0.0)

        # grad_ckpt backward matches non-checkpointed backward at scale=0.5.
        mix_args = argparse.Namespace(**{
            **vars(args),
            "cold_loss": 0.0, "cold_bias_gamma": 0.0, "balance_gamma": 0.0,
            "sim_cecar_layers": layers_spec,
            "sim_cecar_prob": 0.0,
            "sim_cecar_mix": "1.0:0.5,0.5:0.3,0.0:0.2",
            "sim_cecar_cold_keep": 0.12,
            "sim_cecar_pin_n": 4,
        })
        opt, _sched = m.build_optimizer(trainable, mix_args)
        opt.zero_grad(set_to_none=True)
        with m.sim_cecar_context(parts, 0.12, gen=torch.Generator().manual_seed(29), enabled=True, scale=0.5):
            l_ck, st_ck = m.distill_loss(parts, packed_eval[0], mix_args, recorder, 0.0)
            l_ck.backward()
        self.assertAlmostEqual(st_ck["sim_cecar_scale"], 0.5)
        g_ck = {k: p.grad.detach().clone() for k, p in trainable.items() if p.grad is not None}
        parts.full.activation_checkpointing_disable()
        try:
            opt.zero_grad(set_to_none=True)
            with m.sim_cecar_context(parts, 0.12, gen=torch.Generator().manual_seed(29), enabled=True, scale=0.5):
                l_nck, _ = m.distill_loss(parts, packed_eval[0], mix_args, recorder, 0.0)
                l_nck.backward()
            g_nck = {k: p.grad.detach().clone() for k, p in trainable.items() if p.grad is not None}
        finally:
            if args.grad_ckpt:
                parts.full.activation_checkpointing_enable({"use_reentrant": False})
        self.assertLess(abs(float(l_ck.detach()) - float(l_nck.detach())), 1e-5)
        max_gdiff = max(float((g_ck[k] - g_nck[k]).abs().max()) for k in g_ck)
        self.assertLess(max_gdiff, 1e-4)

        # Multi-scale evaluate() matches unbiased at 0p0 and legacy single-scale at 1p0, plus reports 0p5.
        legacy_args = argparse.Namespace(**{**vars(mix_args), "sim_cecar_mix": None, "sim_cecar_prob": 1.0})
        ev_legacy = m.evaluate(parts, packed_eval, ro_eval, legacy_args, recorder, ro_eval)
        ev_mix = m.evaluate(parts, packed_eval, ro_eval, mix_args, recorder, ro_eval)
        self.assertEqual(ev_mix["eval_kl"], ev_legacy["eval_kl"])
        self.assertEqual(ev_mix["eval_sim_cecar_kl"], ev_legacy["eval_sim_cecar_kl"])
        self.assertEqual(ev_mix["eval_sim_cecar_tool_if_kl"], ev_legacy["eval_sim_cecar_tool_if_kl"])
        self.assertEqual(ev_mix["eval_sim_cecar_s0p0_kl"], ev_mix["eval_kl"])
        self.assertEqual(ev_mix["eval_sim_cecar_s0p0_tool_if_kl"], ev_mix["eval_tool_if_kl"])
        self.assertEqual(ev_mix["eval_sim_cecar_s1p0_kl"], ev_mix["eval_sim_cecar_kl"])
        self.assertEqual(ev_mix["eval_sim_cecar_s1p0_tool_if_kl"], ev_mix["eval_sim_cecar_tool_if_kl"])
        for tag in ("0p0", "0p5", "1p0"):
            for suffix in ("kl", "ro_kl", "tool_if_kl", "cold_pct", "cold_per_tok", "unpinned_pct", "unpinned_per_tok"):
                key = f"eval_sim_cecar_s{tag}_{suffix}"
                self.assertIn(key, ev_mix)
                self.assertTrue(math.isfinite(ev_mix[key]))

    def test_per_batch_mix_sampling_distribution_and_train_step(self):
        args, parts, _hot, trainable, recorder = _make_tiny_student(seed=23)
        n_lay = len(m.routers(parts))
        m.configure_sim_cecar(parts, ",".join(["0.35"] * n_lay), pin_n=4)
        mix_spec = "1.0:0.5,0.5:0.3,0.0:0.2"
        mix_args = argparse.Namespace(**{
            **vars(args),
            "grad_accum": 4,
            "cold_loss": 0.0, "cold_bias_gamma": 0.0, "balance_gamma": 0.0,
            "sim_cecar_layers": ",".join(["0.35"] * n_lay),
            "sim_cecar_prob": 0.0,
            "sim_cecar_mix": mix_spec,
            "sim_cecar_cold_keep": 0.12,
            "sim_cecar_pin_n": 4,
        })
        mix = m.parse_sim_cecar_mix(mix_spec)
        counts = {1.0: 0, 0.5: 0, 0.0: 0}
        n_draws = 600
        for _ in range(n_draws):
            sc = m._sample_sim_cecar_scale(parts, mix_args, mix=mix)
            counts[sc] += 1
        self.assertAlmostEqual(counts[1.0] / n_draws, 0.5, delta=0.08)
        self.assertAlmostEqual(counts[0.5] / n_draws, 0.3, delta=0.08)
        self.assertAlmostEqual(counts[0.0] / n_draws, 0.2, delta=0.08)

        vocab = parts.text.config.unpadded_vocab_size
        batch = torch.tensor([next(m.random_blocks(vocab, 32, 300)) for _ in range(2)], device=args.device)
        opt, sched = m.build_optimizer(trainable, mix_args)
        st = m.train_step(parts, itertools.repeat(batch), opt, sched, trainable, 0, mix_args, recorder)
        self.assertEqual(len(st["sim_cecar_scales"]), 4)
        self.assertTrue(set(st["sim_cecar_scales"]).issubset({0.0, 0.5, 1.0}))
        self.assertAlmostEqual(st["sim_cecar_scale"], sum(st["sim_cecar_scales"]) / 4.0, places=6)
        self.assertTrue(math.isfinite(st["loss"]) and st["grad_norm"] > 0.0)


class TestWarmStartZeroColdBias(unittest.TestCase):
    def _build_biased_v2_artifacts(self, td: Path, seed: int = 42):
        args = m.parse_args(["--dry-run-tiny", "--seed", str(seed), "--device", "cpu"])
        model, _ = m.tiny_model(args)
        parts = m.get_parts(model)
        hot = [3, 1, 7, 0, 12, 9]
        hot_experts = [list(hot) for _ in range(len(parts.text.layers))]
        m.inject_ws_student(parts.text, parts.head_owner, hot_experts, args)
        model.to("cpu")
        m.set_resting_shape(parts, args.student_passes, args.student_topk)
        gguf_path, run3_init_path = m.write_synthetic_qat(parts, hot_experts, args, td)
        args.student_from_gguf = str(gguf_path)
        args.init_from = str(run3_init_path)
        args.gguf_experts_reordered = True
        m.load_student_qat_from_gguf(parts, hot_experts, args.student_from_gguf, args)
        trainable = m.freeze_and_select(parts)
        m.apply_run3_init(parts, torch.load(run3_init_path, map_location="cpu", weights_only=False), args)
        opt, sched = m.build_optimizer(trainable, args)
        recorder = m.MultiLayerRecorder(parts.text.layers, [1, 3, 5])
        with torch.no_grad():
            for r in m.routers(parts):
                r.student_bias_delta[~r.hot_mask] = -0.25
                n_h = int(r.hot_mask.sum().item())
                r.student_bias_delta[r.hot_mask] = torch.linspace(-0.06, 0.06, n_h)
        hot_biases = [r.student_bias_delta[r.hot_mask].detach().clone() for r in m.routers(parts)]
        vocab = parts.text.config.unpadded_vocab_size
        packed_eval = [
            torch.tensor([next(m.random_blocks(vocab, args.seq_len, seed + 100 + s)) for _ in range(args.batch)], device="cpu")
            for s in range(2)
        ]
        ev_v2 = m.evaluate(parts, packed_eval, [], args, recorder, [])
        v2_dir = td / "v2_biased"
        m.save_ckpt(v2_dir, parts, trainable, hot_experts, opt, sched, {"step": 220, "seqs": 1760, "hours": 2.65}, args)
        return gguf_path, run3_init_path, v2_dir / "ckpt.pt", float(ev_v2["eval_kl"]), hot_biases

    def test_zero_cold_bias_runs_after_self_check_and_logs_pre_and_post(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            gguf_path, run3_path, v2_ckpt, v2_kl, hot_biases = self._build_biased_v2_artifacts(td, seed=42)

            # Wrong expected KL fails BEFORE zeroing and BEFORE any optimizer step.
            bad_out = td / "bad_zero"
            with mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None):
                with self.assertRaises(RuntimeError):
                    m.main([
                        "--dry-run-tiny", "--seed", "42", "--device", "cpu",
                        "--out", str(bad_out),
                        "--student-from-gguf", str(gguf_path),
                        "--init-from", str(run3_path),
                        "--warm-start-from", str(v2_ckpt),
                        "--warm-start-expect-kl", str(v2_kl + 1.0),
                        "--warm-start-kl-tol", "0.01",
                        "--warm-start-zero-cold-bias",
                        "--max-steps", "2",
                    ])
            self.assertFalse((bad_out / "eval.jsonl").exists())
            self.assertFalse((bad_out / "ckpt.pt").exists())

            # Valid warm-start verifies pre-zero KL, zeros ONLY cold bias, logs post-zero KL, and trains with cold bias=0.
            out_dir = td / "good_zero"
            with mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None):
                with self.assertLogs("distill_v2", level="INFO") as cm:
                    m.main([
                        "--dry-run-tiny", "--seed", "42", "--device", "cpu",
                        "--out", str(out_dir),
                        "--student-from-gguf", str(gguf_path),
                        "--init-from", str(run3_path),
                        "--warm-start-from", str(v2_ckpt),
                        "--warm-start-expect-kl", str(v2_kl),
                        "--warm-start-kl-tol", "0.001",
                        "--warm-start-zero-cold-bias",
                        "--cold-loss", "0",
                        "--cold-bias-gamma", "0",
                        "--cold-bias-min", "0",
                        "--balance-gamma", "0",
                        "--max-steps", "2",
                        "--eval-every", "2",
                        "--save-every", "2",
                    ])
            self.assertTrue(any("CHECK warm-start step-0 eval_kl=" in line for line in cm.output), cm.output)
            self.assertTrue(any("post-zero-cold-bias" in line for line in cm.output), cm.output)

            eval_rows = [json.loads(line) for line in (out_dir / "eval.jsonl").read_text().splitlines() if line.strip()]
            self.assertEqual(len(eval_rows), 3)
            self.assertEqual(eval_rows[0]["step"], 0)
            self.assertEqual(eval_rows[0]["warm_start_stage"], "pre_zero_cold_bias")
            self.assertAlmostEqual(eval_rows[0]["eval_kl"], v2_kl, places=4)
            self.assertEqual(eval_rows[1]["step"], 0)
            self.assertEqual(eval_rows[1]["warm_start_stage"], "post_zero_cold_bias")
            self.assertAlmostEqual(eval_rows[1]["cold_bias_mean_before"], -0.25, places=4)
            self.assertTrue(math.isfinite(eval_rows[1]["eval_kl"]))
            self.assertEqual(eval_rows[2]["step"], 2)

            saved = torch.load(out_dir / "ckpt.pt", map_location="cpu", weights_only=False)
            self.assertTrue(saved["meta"]["warm_start_zero_cold_bias"])
            hot_set = {3, 1, 7, 0, 12, 9}
            for i, hb in enumerate(hot_biases):
                bd = saved["bias_deltas"][f"blk.{i}.student_bias_delta"]
                hot_mask = torch.tensor([e in hot_set for e in range(len(bd))], dtype=torch.bool)
                self.assertEqual(float(bd[~hot_mask].abs().max().item()), 0.0)
                self.assertTrue(torch.allclose(bd[hot_mask], hb, atol=1e-6))


class TestArchiveStepsAndSpotResume(unittest.TestCase):
    def test_archive_steps_local_s3_and_spot_resume_survival(self):
        with tempfile.TemporaryDirectory() as td_str:
            out_dir = Path(td_str) / "arch_run"
            s3_calls: list[list[str]] = []

            def _fake_call(cmd):
                s3_calls.append(list(cmd))
                return 0

            with mock.patch.object(m.subprocess, "call", _fake_call), mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None):
                m.main([
                    "--dry-run-tiny", "--seed", "42", "--device", "cpu",
                    "--out", str(out_dir),
                    "--max-steps", "2",
                    "--eval-every", "2",
                    "--save-every", "50",
                    "--archive-steps", "2,4",
                    "--archive-s3-prefix", "s3://test-bucket/run/archives",
                ])

            arch2 = out_dir / "archives" / "step_0002" / "ckpt.pt"
            self.assertTrue(arch2.is_file())
            self.assertTrue((out_dir / "archives" / "step_0002" / "state.json").is_file())
            b2 = torch.load(arch2, map_location="cpu", weights_only=False)
            self.assertEqual(b2["state"]["step"], 2)
            k0 = next(iter(b2["trainable"]))
            w2 = b2["trainable"][k0].clone()
            self.assertTrue(any("s3://test-bucket/run/archives/step_0002/ckpt.pt" in c for c in s3_calls), s3_calls)

            # Resume across simulated Spot interruption to step 4; step 2 archive must remain immutable.
            s3_calls.clear()
            with mock.patch.object(m.subprocess, "call", _fake_call), mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None):
                m.main([
                    "--dry-run-tiny", "--seed", "42", "--device", "cpu",
                    "--out", str(out_dir),
                    "--resume",
                    "--max-steps", "4",
                    "--eval-every", "2",
                    "--save-every", "50",
                    "--archive-steps", "2,4",
                    "--archive-s3-prefix", "s3://test-bucket/run/archives",
                ])

            arch4 = out_dir / "archives" / "step_0004" / "ckpt.pt"
            self.assertTrue(arch2.is_file() and arch4.is_file())
            b2_after = torch.load(arch2, map_location="cpu", weights_only=False)
            b4 = torch.load(arch4, map_location="cpu", weights_only=False)
            broll = torch.load(out_dir / "ckpt.pt", map_location="cpu", weights_only=False)
            self.assertEqual(b2_after["state"]["step"], 2)
            self.assertTrue(torch.equal(b2_after["trainable"][k0], w2))
            self.assertEqual(b4["state"]["step"], 4)
            self.assertEqual(broll["state"]["step"], 4)
            self.assertFalse(torch.equal(b4["trainable"][k0], w2))
            self.assertTrue(torch.equal(broll["trainable"][k0], b4["trainable"][k0]))
            self.assertTrue(any("s3://test-bucket/run/archives/step_0004/ckpt.pt" in c for c in s3_calls), s3_calls)

            # Spot kill between save_ckpt and archive_ckpt: missing local archive at resumed step is recovered immediately.
            arch4.unlink()
            s3_calls.clear()
            with mock.patch.object(m.subprocess, "call", _fake_call), mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None):
                m.main([
                    "--dry-run-tiny", "--seed", "42", "--device", "cpu",
                    "--out", str(out_dir),
                    "--resume",
                    "--max-steps", "5",
                    "--eval-every", "5",
                    "--save-every", "50",
                    "--archive-steps", "2,4",
                    "--archive-s3-prefix", "s3://test-bucket/run/archives",
                ])
            self.assertTrue(arch4.is_file())
            self.assertEqual(torch.load(arch4, map_location="cpu", weights_only=False)["state"]["step"], 4)
            self.assertTrue(any("s3://test-bucket/run/archives/step_0004/ckpt.pt" in c for c in s3_calls), s3_calls)


class TestEarlyStopRule(unittest.TestCase):
    def test_early_stop_logic_stall_unbiased_cap_and_json_persistence(self):
        es_args = argparse.Namespace(
            early_stop_after=120, early_stop_patience=2, early_stop_max_unbiased_kl=0.285,
        )
        es = m.init_early_stop_state(
            {"eval_sim_cecar_kl": 0.30, "eval_sim_cecar_tool_if_kl": 0.25}, has_sim=True, has_tool_if=True,
        )
        # Strict JSON serialization check (no NaN / Infinity).
        self.assertEqual(json.loads(json.dumps(es, allow_nan=False)), es)

        # Before step 120: never stops even if stalled and unbiased KL exceeds cap.
        self.assertIsNone(
            m.update_early_stop(es, {"eval_kl": 0.35, "eval_sim_cecar_kl": 0.31, "eval_sim_cecar_tool_if_kl": 0.26}, 40, es_args)
        )
        self.assertEqual(es["stall_count"], 1)
        self.assertIsNone(
            m.update_early_stop(es, {"eval_kl": 0.36, "eval_sim_cecar_kl": 0.32, "eval_sim_cecar_tool_if_kl": 0.27}, 80, es_args)
        )
        self.assertEqual(es["stall_count"], 2)

        # At step 120: tool_if improves -> resets stall_count to 0, unbiased <= 0.285 -> continues.
        self.assertIsNone(
            m.update_early_stop(es, {"eval_kl": 0.27, "eval_sim_cecar_kl": 0.31, "eval_sim_cecar_tool_if_kl": 0.22}, 120, es_args)
        )
        self.assertEqual(es["stall_count"], 0)
        self.assertAlmostEqual(es["best_sim_tool_if_kl"], 0.22)

        # Step 160: both stall -> stall_count=1 (below patience=2).
        self.assertIsNone(
            m.update_early_stop(es, {"eval_kl": 0.27, "eval_sim_cecar_kl": 0.31, "eval_sim_cecar_tool_if_kl": 0.23}, 160, es_args)
        )
        self.assertEqual(es["stall_count"], 1)

        # Simulate Spot resume restoring es from state.json; step 200 stalls again -> stops cleanly.
        es_resumed = json.loads(json.dumps(es, allow_nan=False))
        reason = m.update_early_stop(
            es_resumed, {"eval_kl": 0.27, "eval_sim_cecar_kl": 0.32, "eval_sim_cecar_tool_if_kl": 0.24}, 200, es_args,
        )
        self.assertIsNotNone(reason)
        self.assertIn("stalled 2/2", reason)

        # Unbiased KL exceeding cap at step 120 stops even when sim-routing KLs improved.
        es2 = m.init_early_stop_state(
            {"eval_sim_cecar_kl": 0.30, "eval_sim_cecar_tool_if_kl": 0.25}, has_sim=True, has_tool_if=True,
        )
        cap_reason = m.update_early_stop(
            es2, {"eval_kl": 0.286, "eval_sim_cecar_kl": 0.20, "eval_sim_cecar_tool_if_kl": 0.15}, 120, es_args,
        )
        self.assertIsNotNone(cap_reason)
        self.assertIn("unbiased eval_kl=0.2860 > max=0.2850", cap_reason)

    def test_early_stop_end_to_end_saves_and_exits_cleanly(self):
        with tempfile.TemporaryDirectory() as td_str:
            out_dir = Path(td_str) / "early_stop_run"
            eval_seq = iter([
                {"eval_kl": 0.25, "eval_ro_kl": 0.14, "eval_tool_if_kl": 0.16, "eval_layer_mse": 0.20,
                 "eval_cold_pct": 30.0, "eval_cold_per_tok": 7.2,
                 "eval_sim_cecar_kl": 0.24, "eval_sim_cecar_ro_kl": 0.15, "eval_sim_cecar_tool_if_kl": 0.18,
                 "eval_sim_cecar_cold_pct": 20.0, "eval_sim_cecar_cold_per_tok": 4.8,
                 "eval_sim_cecar_unpinned_pct": 22.0, "eval_sim_cecar_unpinned_per_tok": 5.3},
                {"eval_kl": 0.25, "eval_ro_kl": 0.14, "eval_tool_if_kl": 0.16, "eval_layer_mse": 0.20,
                 "eval_cold_pct": 30.0, "eval_cold_per_tok": 7.2,
                 "eval_sim_cecar_kl": 0.25, "eval_sim_cecar_ro_kl": 0.16, "eval_sim_cecar_tool_if_kl": 0.19,
                 "eval_sim_cecar_cold_pct": 20.0, "eval_sim_cecar_cold_per_tok": 4.8,
                 "eval_sim_cecar_unpinned_pct": 22.0, "eval_sim_cecar_unpinned_per_tok": 5.3},
                {"eval_kl": 0.25, "eval_ro_kl": 0.14, "eval_tool_if_kl": 0.16, "eval_layer_mse": 0.20,
                 "eval_cold_pct": 30.0, "eval_cold_per_tok": 7.2,
                 "eval_sim_cecar_kl": 0.26, "eval_sim_cecar_ro_kl": 0.17, "eval_sim_cecar_tool_if_kl": 0.20,
                 "eval_sim_cecar_cold_pct": 20.0, "eval_sim_cecar_cold_per_tok": 4.8,
                 "eval_sim_cecar_unpinned_pct": 22.0, "eval_sim_cecar_unpinned_per_tok": 5.3},
            ])
            steps_run = 0
            orig_ts = m.train_step

            def _counting_ts(*a, **kw):
                nonlocal steps_run
                steps_run += 1
                return orig_ts(*a, **kw)

            with (
                mock.patch.object(m, "evaluate", lambda *a, **kw: next(eval_seq)),
                mock.patch.object(m, "train_step", _counting_ts),
                mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None),
            ):
                with self.assertLogs("distill_v2", level="INFO") as cm:
                    m.main([
                        "--dry-run-tiny", "--seed", "42", "--device", "cpu",
                        "--out", str(out_dir),
                        "--max-steps", "10",
                        "--eval-every", "2",
                        "--save-every", "50",
                        "--sim-cecar-layers", "0.2,0.2,0.2,0.2,0.2,0.2",
                        "--sim-cecar-mix", "1.0:0.5,0.5:0.3,0.0:0.2",
                        "--early-stop-after", "4",
                        "--early-stop-patience", "2",
                        "--early-stop-max-unbiased-kl", "0.285",
                    ])

            self.assertEqual(steps_run, 4)
            self.assertTrue(any("EARLY STOP at step 4:" in line for line in cm.output), cm.output)
            st = json.loads((out_dir / "state.json").read_text())
            self.assertEqual(st["step"], 4)
            self.assertIn("stalled 2/2", st["early_stop_reason"])
            saved = torch.load(out_dir / "ckpt.pt", map_location="cpu", weights_only=False)
            self.assertEqual(saved["state"]["step"], 4)


class TestPublicHFChatCE(unittest.TestCase):
    def test_public_hf_chat_ce_loader_filters_identity_code_tool_and_thinking(self):
        tok = m._TinyTokenizer()
        synthetic_rows = [
            {"messages": [{"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hi there!"}]},
            {"source": "tulu_hardcoded", "messages": [{"role": "user", "content": "Who are you?"}, {"role": "assistant", "content": "Tulu."}]},
            {"source": "evol_code", "messages": [{"role": "user", "content": "Sort a list"}, {"role": "assistant", "content": "sorted(x)"}]},
            {"messages": [{"role": "user", "content": "Write python code"}, {"role": "assistant", "content": "print(1)"}]},
            {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "As an AI language model, I can help."}]},
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": '<tool_call>{"name":"f","arguments":{}}</tool_call>'}]},
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": f"hi {m.CONTENT_THINKING}secret"}]},
        ]
        kept, counts = m.filter_public_chat_ce_rows(synthetic_rows, tok)
        self.assertEqual(len(kept), 1)
        self.assertEqual(counts, {
            "total": 7, "kept": 1, "dropped": 6,
            "dropped_tool": 1, "dropped_thinking": 1, "dropped_identity": 2,
            "dropped_code": 2, "dropped_invalid": 0,
        })
        self.assertIn("Thinking effort level: 0", kept[0]["text"])
        self.assertNotIn(m.CONTENT_THINKING, kept[0]["text"])

        with mock.patch.object(m, "load_dataset_retry", return_value=iter(synthetic_rows)):
            stream = m._stream_chat_ce_hf("hf:HuggingFaceH4/ultrachat_200k:train_sft:10", tok, 42)
            row = next(stream)
            self.assertIn("Hi there!", row["text"])
            self.assertIn("Thinking effort level: 0", row["text"])


if __name__ == "__main__":
    unittest.main()
