#!/usr/bin/env python3
"""Unit tests for Phase 2 (1-pass / 2-pass joint training) in distill_v2_sota.py, sm_v2_entry.py, and merge_v2_local.py."""
from __future__ import annotations

import argparse
import io
import itertools
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import torch

TRAIN_DIR = Path(__file__).resolve().parent
ROOT_DIR = TRAIN_DIR.parent
SM_DIR = TRAIN_DIR / "sm"
TOOLS_DIR = ROOT_DIR / "quant"
for _p in (str(TRAIN_DIR), str(SM_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import distill_v2_sota as m  # noqa: E402
import merge_v2_local as mv2  # noqa: E402
import sm_v2_entry as sm_entry  # noqa: E402


def _make_2block_loop_model(seed: int = 42):
    """6-layer tiny model with n_layers_per_attn_res_block=1 so loop core [2,4) has 2 blocks (2 keys in message_input)."""
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    cfg = Inkling2LoopTextConfig(
        vocab_size=320, unpadded_vocab_size=300, hidden_size=64, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=16, d_rel=4, rel_extent=32, log_scaling_n_floor=16,
        layer_types=["hybrid_sliding", "hybrid_sliding", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
        n_layers_per_attn_res_block=1, moe_intermediate_size=32, n_routed_experts=16, num_experts_per_tok=8,
        loop_layer_index_start=2, loop_layer_index_end=4, loop_num_passes=3, loop_gate_rank=8,
        eos_token_id=299, pad_token_id=298,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(seed)
    model = Inkling2LoopForCausalLM(cfg)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("query") or n.endswith("e_score_correction_bias"):
                p.normal_(0, 0.5)
        model.lm_head.weight.normal_(0, 0.5)
    return model.float()


def _make_phase2_student(extra_argv: list[str] | None = None, seed: int = 42, two_block_loop: bool = False):
    argv = ["--dry-run-tiny", "--seed", str(seed), "--device", "cpu"] + list(extra_argv or [])
    args = m.parse_args(argv)
    model = _make_2block_loop_model(seed) if two_block_loop else m.tiny_model(args)[0]
    parts = m.get_parts(model)
    hot = [3, 1, 7, 0, 12, 9]
    hot_experts = [list(hot) for _ in range(len(parts.text.layers))]
    m.inject_ws_student(parts.text, parts.head_owner, hot_experts, args)
    model.to("cpu")
    m.set_resting_shape(parts, args.student_passes, args.student_topk)
    trainable = m.freeze_and_select(parts)
    if args.grad_ckpt:
        model.activation_checkpointing_enable({"use_reentrant": False})
    model.train()
    recorder = m.MultiLayerRecorder(parts.text.layers, [1, 3, 5])
    return args, parts, hot_experts, trainable, recorder


class TestPhase2CLI(unittest.TestCase):
    def test_phase2_defaults_preserve_phase1_behaviour(self):
        args = m.parse_args([])
        self.assertIsNone(args.student_pass_mix)
        self.assertFalse(args.train_loop_gates)
        self.assertEqual(args.loop_gate_lora_rank, 16)
        self.assertAlmostEqual(args.loop_gate_lora_alpha, 16.0)
        self.assertIsNone(args.loop_gate_lr)
        self.assertIsNone(args.eval_dual_passes)
        self.assertEqual(args.early_stop_key, "eval_sim_cecar_kl")
        self.assertIsNone(args.early_stop_aux_key)
        self.assertEqual(args.early_stop_unbiased_key, "eval_kl")
        self.assertFalse(args.kl_matrix_only)
        self.assertEqual(m._eval_pass_list(args), [1])

    def test_parse_student_pass_mix_and_cli_validation(self):
        mix = m.parse_student_pass_mix("2:0.65,1:0.35")
        self.assertEqual(len(mix), 2)
        self.assertEqual(mix[0][0], 2)
        self.assertAlmostEqual(mix[0][1], 0.65)
        self.assertEqual(mix[1][0], 1)
        self.assertAlmostEqual(mix[1][1], 0.35)
        self.assertIsNone(m.parse_student_pass_mix(None))
        self.assertIsNone(m.parse_student_pass_mix("   "))

        for bad_mix in (
            "2:0.65,,1:0.35",
            "2",
            "0:0.5,1:0.5",
            "1.5:0.5,1:0.5",
            "2:0.5,1:0.2",
            "2:-0.1,1:1.1",
            "2:0.5,2:0.5",
        ):
            with self.assertRaises(ValueError, msg=bad_mix):
                m.parse_student_pass_mix(bad_mix)

        for bad_argv in (
            ["--student-pass-mix", "2:0.5,1:0.2"],
            ["--student-pass-mix", "0:1.0"],
            ["--student-passes", "0"],
            ["--teacher-passes", "0"],
            ["--loop-gate-lora-rank", "0"],
            ["--loop-gate-lora-alpha", "0"],
            ["--loop-gate-lr", "-1e-5"],
            ["--kl-matrix-only", "--smoke-mode", "--sim-cecar-layers", "0.2"],
            ["--early-stop-key", ""],
            ["--early-stop-unbiased-key", ""],
            ["--early-stop-patience", "2", "--early-stop-key", "eval_p2_sim_cecar_kl", "--sim-cecar-layers", "0.2"],
            ["--early-stop-max-unbiased-kl", "0.3", "--early-stop-unbiased-key", "eval_p2_kl"],
            ["--smoke-mode", "--sim-cecar-layers", "0.2", "--train-loop-gates", "--student-passes", "1"],
            ["--smoke-mode", "--sim-cecar-layers", "0.2", "--train-loop-gates", "--student-pass-mix", "1:1.0"],
            ["--smoke-mode", "--sim-cecar-layers", "0.2", "--student-pass-mix", "2:0.65,1:0.35", "--max-steps", "1"],
        ):
            with self.assertRaises(SystemExit, msg=str(bad_argv)):
                m.parse_args(bad_argv)

        ok = m.parse_args([
            "--student-pass-mix", "2:0.65,1:0.35",
            "--train-loop-gates",
            "--sim-cecar-layers", "0.2",
            "--sim-cecar-mix", "1.0:0.5,0.5:0.3,0.0:0.2",
            "--early-stop-after", "120",
            "--early-stop-patience", "2",
            "--early-stop-key", "eval_p2_sim_cecar_kl",
            "--early-stop-unbiased-key", "eval_kl",
            "--early-stop-max-unbiased-kl", "0.285",
        ])
        self.assertTrue(ok.train_loop_gates)
        self.assertEqual(m._eval_pass_list(ok), [1, 2])
        self.assertEqual(ok.early_stop_key, "eval_p2_sim_cecar_kl")

        # Unbiased patience key works without --sim-cecar-layers.
        ok_unb = m.parse_args([
            "--student-pass-mix", "2:0.65,1:0.35",
            "--early-stop-patience", "2",
            "--early-stop-key", "eval_p2_kl",
        ])
        self.assertEqual(ok_unb.early_stop_key, "eval_p2_kl")

    def test_sm_entry_validate_args(self):
        sm_entry.validate_entry_args([
            "--student-pass-mix", "2:0.65,1:0.35",
            "--train-loop-gates",
            "--loop-gate-lora-rank", "16",
            "--loop-gate-lora-alpha", "16.0",
            "--sim-cecar-layers", "0.2",
            "--early-stop-patience", "2",
            "--early-stop-key", "eval_p2_sim_cecar_kl",
        ])
        sm_entry.validate_entry_args(["--kl-matrix-only"])
        for bad in (
            ["--kl-matrix-only", "--smoke-mode"],
            ["--student-pass-mix", "2:0.5,1:0.2"],
            ["--student-pass-mix", "1.5:1.0"],
            ["--loop-gate-lora-rank", "0"],
            ["--loop-gate-lora-alpha", "0"],
            ["--loop-gate-lr", "-1"],
            ["--train-loop-gates", "--no-train-loop-gates"],
            ["--eval-dual-passes", "--no-eval-dual-passes"],
            ["--early-stop-key", ""],
            ["--early-stop-patience", "2", "--early-stop-key", "eval_p2_sim_cecar_kl", "--sim-cecar-layers", "0.2"],
            ["--smoke-mode", "--train-loop-gates", "--student-passes", "1"],
        ):
            with self.assertRaises(SystemExit, msg=str(bad)):
                sm_entry.validate_entry_args(bad)


class TestStudentPassMix(unittest.TestCase):
    def test_seeded_pass_sampling_and_composition_with_sim_cecar_mix(self):
        args, parts, _hot, trainable, recorder = _make_phase2_student(
            ["--student-pass-mix", "2:0.65,1:0.35", "--train-loop-gates"], seed=17,
        )
        n_lay = len(m.routers(parts))
        m.configure_sim_cecar(parts, ",".join(["0.35"] * n_lay), pin_n=4)
        args.sim_cecar_layers = ",".join(["0.35"] * n_lay)
        args.sim_cecar_mix = "1.0:0.5,0.5:0.3,0.0:0.2"
        args.grad_accum = 8
        args.cold_loss = 0.0
        args.cold_bias_gamma = 0.0
        args.balance_gamma = 0.0

        # Distribution & reproducibility check.
        mix = m.parse_student_pass_mix(args.student_pass_mix)
        draws1 = [m._sample_student_passes(parts, args, mix=mix) for _ in range(500)]
        p2_frac = sum(1 for p in draws1 if p == 2) / len(draws1)
        self.assertAlmostEqual(p2_frac, 0.65, delta=0.08)
        delattr(parts.text, "_student_pass_gen")
        draws2 = [m._sample_student_passes(parts, args, mix=mix) for _ in range(500)]
        self.assertEqual(draws1, draws2)

        # Single teacher forward per microbatch at teacher_passes=3, teacher_topk=8; composes with sim-cecar-mix.
        vocab = parts.text.config.unpadded_vocab_size
        batch = torch.tensor([next(m.random_blocks(vocab, 32, 501)) for _ in range(1)], device="cpu")
        opt, sched = m.build_optimizer(trainable, args)

        tf_shapes: list[tuple[int, int]] = []
        orig_tf = m.teacher_forward

        def _spy_tf(p_arg, ids_arg, a_arg, rec_arg, attention_mask=None):
            tf_shapes.append((a_arg.teacher_passes, a_arg.teacher_topk))
            return orig_tf(p_arg, ids_arg, a_arg, rec_arg, attention_mask=attention_mask)

        with mock.patch.object(m, "teacher_forward", _spy_tf):
            st = m.train_step(parts, itertools.repeat(batch), opt, sched, trainable, 0, args, recorder)

        self.assertEqual(len(tf_shapes), 8)
        self.assertTrue(all(x == (3, 8) for x in tf_shapes))
        self.assertIn("student_passes", st)
        self.assertEqual(len(st["student_passes"]), 8)
        self.assertTrue(set(st["student_passes"]).issubset({1, 2}))
        self.assertIn("sim_cecar_scales", st)
        self.assertEqual(len(st["sim_cecar_scales"]), 8)
        self.assertTrue(set(st["sim_cecar_scales"]).issubset({0.0, 0.5, 1.0}))
        self.assertTrue(math.isfinite(st["loss"]) and st["grad_norm"] > 0.0)
        self.assertGreater(st["loop_gate_grad_norm"], 0.0)


class TestLoopGatesAndWarmStart(unittest.TestCase):
    def test_loop_gates_gradients_teacher_invariance_and_ckpt_resume(self):
        args, parts, hot_experts, trainable, recorder = _make_phase2_student(
            ["--train-loop-gates", "--student-passes", "2"], seed=31, two_block_loop=True,
        )
        # 2 loop layers * 4 gates * 3 projs * 2 (A/B) = 48 LoRA tensors + 1 message_input.student_delta.
        lg_lora_keys = sorted(k for k in trainable if m._is_loop_gate_lora_name(k))
        msg_q_keys = sorted(k for k in trainable if m._is_loop_msg_query_delta_name(k))
        self.assertEqual(len(lg_lora_keys), 2 * 4 * 3 * 2)
        self.assertEqual(len(msg_q_keys), 1)
        self.assertEqual(tuple(trainable[msg_q_keys[0]].shape), (2, 4, 64))

        opt, sched = m.build_optimizer(trainable, args)
        self.assertEqual(len(opt.param_groups), 6)
        self.assertIn("loop_gate", [g["name"] for g in opt.param_groups])

        vocab = parts.text.config.unpadded_vocab_size
        ids = torch.tensor([next(m.random_blocks(vocab, 32, 601)) for _ in range(2)], device="cpu")

        # Teacher invariance vs 2p student sensitivity (and 1p student invariance).
        with torch.no_grad(), m.shape(parts, 3, args.teacher_topk, lora=False):
            t_before = parts.full(input_ids=ids, use_cache=False).logits
        with torch.no_grad(), m.shape(parts, 1, args.student_topk, lora=True):
            s1_before = parts.full(input_ids=ids, use_cache=False).logits
        with torch.no_grad(), m.shape(parts, 2, args.student_topk, lora=True):
            s2_before = parts.full(input_ids=ids, use_cache=False).logits

        with torch.no_grad():
            for k in lg_lora_keys:
                if k.endswith(".lora_B"):
                    trainable[k].fill_(0.15)
            trainable[msg_q_keys[0]].fill_(0.25)

        with torch.no_grad(), m.shape(parts, 3, args.teacher_topk, lora=False):
            t_after = parts.full(input_ids=ids, use_cache=False).logits
        with torch.no_grad(), m.shape(parts, 1, args.student_topk, lora=True):
            s1_after = parts.full(input_ids=ids, use_cache=False).logits
        with torch.no_grad(), m.shape(parts, 2, args.student_topk, lora=True):
            s2_after = parts.full(input_ids=ids, use_cache=False).logits

        self.assertEqual(float((t_before - t_after).abs().max().item()), 0.0)
        self.assertEqual(float((s1_before - s1_after).abs().max().item()), 0.0)
        self.assertGreater(float((s2_before - s2_after).abs().max().item()), 0.0)

        # Reset to zero delta and check non-zero gradients on BOTH loop-gate LoRAs AND message_input.student_delta.
        with torch.no_grad():
            for k in lg_lora_keys:
                if k.endswith(".lora_B"):
                    trainable[k].zero_()
            trainable[msg_q_keys[0]].zero_()
        opt.zero_grad(set_to_none=True)
        loss, _ = m.distill_loss(parts, ids, args, recorder, 0.0, student_passes=2)
        loss.backward()
        for k in lg_lora_keys:
            if k.endswith(".lora_B"):
                self.assertIsNotNone(trainable[k].grad, k)
                self.assertGreater(float(trainable[k].grad.norm().item()), 0.0, k)
        msg_grad = trainable[msg_q_keys[0]].grad
        self.assertIsNotNone(msg_grad)
        self.assertGreater(float(msg_grad.norm().item()), 0.0)

        # Save + resume preserves loop-gate LoRAs and message_input.student_delta bit-exact.
        opt.step()
        sched.step()
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            m.save_ckpt(td, parts, trainable, hot_experts, opt, sched, {"step": 5, "seqs": 10, "hours": 0.1}, args)
            saved_blob = torch.load(td / "ckpt.pt", map_location="cpu", weights_only=False)
            self.assertTrue(saved_blob["meta"]["train_loop_gates"])
            self.assertEqual(saved_blob["meta"]["loop_gate_lora_rank"], args.loop_gate_lora_rank)
            snap = {k: trainable[k].detach().clone() for k in lg_lora_keys + msg_q_keys}
            with torch.no_grad():
                for k in snap:
                    trainable[k].add_(1.23)
            st = m.load_ckpt(td, parts, trainable, opt, sched)
            self.assertEqual(st["step"], 5)
            for k, val in snap.items():
                self.assertTrue(torch.equal(trainable[k], val), k)

    def test_warm_start_from_phase1_ckpt_accepts_missing_loop_gates_and_strictly_validates(self):
        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            # Build a Phase 1 checkpoint (NO loop-gate params).
            p1_args, p1_parts, hot_experts, p1_train, p1_rec = _make_phase2_student([], seed=42)
            p1_opt, p1_sched = m.build_optimizer(p1_train, p1_args)
            vocab = p1_parts.text.config.unpadded_vocab_size
            batch = torch.tensor([next(m.random_blocks(vocab, 32, 701)) for _ in range(2)], device="cpu")
            for st in range(2):
                m.train_step(p1_parts, itertools.repeat(batch), p1_opt, p1_sched, p1_train, st, p1_args, p1_rec)
            with torch.no_grad(), m.shape(p1_parts, 1, p1_args.student_topk, lora=True):
                ref_p1_logits = p1_parts.full(input_ids=batch, use_cache=False).logits.clone()
            with torch.no_grad(), m.shape(p1_parts, 2, p1_args.student_topk, lora=True):
                ref_p2_logits = p1_parts.full(input_ids=batch, use_cache=False).logits.clone()
            p1_dir = td / "p1"
            m.save_ckpt(p1_dir, p1_parts, p1_train, hot_experts, p1_opt, p1_sched, {"step": 100, "seqs": 200, "hours": 1.0}, p1_args)
            p1_blob = torch.load(p1_dir / "ckpt.pt", map_location="cpu", weights_only=False)

            # Warm-start Phase 2 model (WITH --train-loop-gates) from Phase 1 ckpt: zero-delta init & exact logits.
            p2_args, p2_parts, _, p2_train, _ = _make_phase2_student(["--train-loop-gates"], seed=42)
            with torch.no_grad():
                for k, p in p2_train.items():
                    if m._is_loop_gate_param_name(k):
                        p.fill_(0.5)  # dirty before warm start to prove zero-delta init clears lora_B & student_delta
            info = m.apply_warm_start(p2_parts, p2_train, hot_experts, p1_blob, p2_args)
            self.assertTrue(info["zero_init_loop_gates"])
            self.assertEqual(info["n_loop_gate_zero_init"], 49)
            for k, p in p2_train.items():
                if m._is_loop_gate_lora_name(k) and k.endswith(".lora_B"):
                    self.assertEqual(float(p.abs().max().item()), 0.0)
                elif m._is_loop_msg_query_delta_name(k):
                    self.assertEqual(float(p.abs().max().item()), 0.0)
            with torch.no_grad(), m.shape(p2_parts, 1, p2_args.student_topk, lora=True):
                got_p1 = p2_parts.full(input_ids=batch, use_cache=False).logits
            with torch.no_grad(), m.shape(p2_parts, 2, p2_args.student_topk, lora=True):
                got_p2 = p2_parts.full(input_ids=batch, use_cache=False).logits
            self.assertEqual(float((got_p1 - ref_p1_logits).abs().max().item()), 0.0)
            self.assertEqual(float((got_p2 - ref_p2_logits).abs().max().item()), 0.0)

            # Strict validation still rejects missing non-loop key, extra key, and partial loop-gate keys.
            bad_missing = {**p1_blob, "trainable": dict(p1_blob["trainable"])}
            bad_missing["trainable"].pop(next(iter(bad_missing["trainable"])))
            with self.assertRaises(ValueError):
                m.apply_warm_start(p2_parts, p2_train, hot_experts, bad_missing, p2_args)

            bad_extra = {**p1_blob, "trainable": {**p1_blob["trainable"], "bogus.lora_A": torch.zeros(1)}}
            with self.assertRaises(ValueError):
                m.apply_warm_start(p2_parts, p2_train, hot_experts, bad_extra, p2_args)

            first_lg_key = next(k for k in p2_train if m._is_loop_gate_lora_name(k))
            bad_partial = {**p1_blob, "trainable": {**p1_blob["trainable"], first_lg_key: torch.zeros_like(p2_train[first_lg_key])}}
            with self.assertRaises(ValueError):
                m.apply_warm_start(p2_parts, p2_train, hot_experts, bad_partial, p2_args)

            # Warm-start Phase 2 -> Phase 2 with changed loop_gate_lora_alpha rescales loop-gate lora_B cleanly.
            with torch.no_grad():
                for k, p in p2_train.items():
                    if m._is_loop_gate_lora_name(k):
                        p.normal_(0, 0.1)
                    elif m._is_loop_msg_query_delta_name(k):
                        p.normal_(0, 0.1)
            with torch.no_grad(), m.shape(p2_parts, 2, p2_args.student_topk, lora=True):
                ref_p2_trained = p2_parts.full(input_ids=batch, use_cache=False).logits.clone()
            p2_opt, p2_sched = m.build_optimizer(p2_train, p2_args)
            p2_dir = td / "p2"
            m.save_ckpt(p2_dir, p2_parts, p2_train, hot_experts, p2_opt, p2_sched, {"step": 10, "seqs": 20, "hours": 0.2}, p2_args)
            p2_blob = torch.load(p2_dir / "ckpt.pt", map_location="cpu", weights_only=False)

            p2b_args = m.parse_args(["--dry-run-tiny", "--seed", "42", "--device", "cpu", "--train-loop-gates"])
            p2b_args.loop_gate_lora_alpha = 16.0  # different from p2_args's 8.0
            model_b, _ = m.tiny_model(p2b_args)
            parts_b = m.get_parts(model_b)
            m.inject_ws_student(parts_b.text, parts_b.head_owner, hot_experts, p2b_args)
            model_b.to("cpu")
            m.set_resting_shape(parts_b, p2b_args.student_passes, p2b_args.student_topk)
            train_b = m.freeze_and_select(parts_b)
            info_b = m.apply_warm_start(parts_b, train_b, hot_experts, p2_blob, p2b_args)
            self.assertFalse(info_b["zero_init_loop_gates"])
            with torch.no_grad(), m.shape(parts_b, 2, p2b_args.student_topk, lora=True):
                got_p2_b = parts_b.full(input_ids=batch, use_cache=False).logits
            self.assertLess(float((got_p2_b - ref_p2_trained).abs().max().item()), 1e-5)


class TestLoopMessageCheckpointing(unittest.TestCase):
    def test_message_input_checkpointed_matches_uncheckpointed_and_drops_live_messages(self):
        args, parts, _hot, trainable, recorder = _make_phase2_student(
            ["--train-loop-gates", "--student-passes", "2"], seed=55, two_block_loop=True,
        )
        vocab = parts.text.config.unpadded_vocab_size
        ids = torch.tensor([next(m.random_blocks(vocab, 32, 801)) for _ in range(2)], device="cpu")
        opt, _ = m.build_optimizer(trainable, args)

        # Direct call outside text.forward still returns a normal tensor.
        prev_b = torch.randn(2, 32, 1, 64)
        prev_h = torch.randn(2, 32, 64)
        direct_msg = parts.text.message_input(prev_b, prev_h, 0)
        self.assertIsInstance(direct_msg, torch.Tensor)
        self.assertEqual(tuple(direct_msg.shape), (2, 32, 4, 64))

        # With grad_ckpt=True, no [2, 32, 4, 64] FP32 messages tensor is saved in autograd graph.
        saved_ckpt: list[tuple[tuple[int, ...], torch.dtype]] = []

        def _pack_ckpt(t):
            saved_ckpt.append((tuple(t.shape), t.dtype))
            return t

        opt.zero_grad(set_to_none=True)
        with torch.autograd.graph.saved_tensors_hooks(_pack_ckpt, lambda t: t):
            loss_ck, _ = m.distill_loss(parts, ids, args, recorder, 0.0, student_passes=2)
        # A block-state stack with 4 entries has the same shape as a messages tensor in this tiny model, so exactly one
        # such tensor is expected. The two pass-2 messages must not be saved (the eager path saves 3 of this shape).
        self.assertEqual(saved_ckpt.count(((2, 32, 4, 64), torch.float32)), 1)
        loss_ck.backward()
        g_ck = {k: p.grad.detach().clone() for k, p in trainable.items() if p.grad is not None}

        # With grad_ckpt=False, [2, 32, 4, 64] FP32 messages IS saved, and grads match grad_ckpt=True.
        parts.full.activation_checkpointing_disable()
        saved_nock: list[tuple[tuple[int, ...], torch.dtype]] = []

        def _pack_nock(t):
            saved_nock.append((tuple(t.shape), t.dtype))
            return t

        try:
            opt.zero_grad(set_to_none=True)
            with torch.autograd.graph.saved_tensors_hooks(_pack_nock, lambda t: t):
                loss_nck, _ = m.distill_loss(parts, ids, args, recorder, 0.0, student_passes=2)
            self.assertIn(((2, 32, 4, 64), torch.float32), saved_nock)
            loss_nck.backward()
            g_nck = {k: p.grad.detach().clone() for k, p in trainable.items() if p.grad is not None}
        finally:
            parts.full.activation_checkpointing_enable({"use_reentrant": False})

        self.assertLess(abs(float(loss_ck.detach()) - float(loss_nck.detach())), 1e-5)
        self.assertEqual(set(g_ck), set(g_nck))
        max_gdiff = max(float((g_ck[k] - g_nck[k]).abs().max().item()) for k in g_ck)
        self.assertLess(max_gdiff, 1e-4)
        # Specifically confirm message_input.student_delta and loop-gate LoRAs got matching non-zero grads.
        msg_key = next(k for k in g_ck if m._is_loop_msg_query_delta_name(k))
        self.assertGreater(float(g_ck[msg_key].norm().item()), 0.0)


class TestDualPassEvalAndFixes(unittest.TestCase):
    def test_dual_eval_shares_one_teacher_fixes_layer_mse_and_visit_cold_per_tok(self):
        args, parts, _hot, _trainable, recorder = _make_phase2_student(
            ["--student-pass-mix", "2:0.65,1:0.35"], seed=61,
        )
        n_lay = len(m.routers(parts))
        layers_spec = ",".join(["0.35"] * n_lay)
        m.configure_sim_cecar(parts, layers_spec, pin_n=4)
        args.sim_cecar_layers = layers_spec
        args.sim_cecar_mix = "1.0:0.5,0.5:0.3,0.0:0.2"

        vocab = parts.text.config.unpadded_vocab_size
        packed_eval = [torch.tensor([next(m.random_blocks(vocab, 32, 900 + s)) for _ in range(2)], device="cpu") for s in range(2)]
        tok = m._TinyTokenizer()
        ro_text = (
            f"<|message_system|><|content_text|>0{m.END_MESSAGE}"
            f"<|message_user|><|content_text|>2{m.END_MESSAGE}"
            f"{m.MESSAGE_MODEL}<|content_text|>4{m.END_MESSAGE}"
        )
        ro_item = m.prepare_rollout(ro_text, True, False, tok, 32, "")
        ro_eval = [m.collate_rollouts([ro_item, ro_item], tok.pad_token_id, "cpu")]
        tool_if_eval = [m.collate_rollouts([ro_item, ro_item], tok.pad_token_id, "cpu")]

        tf_calls = 0
        orig_tf = m.teacher_forward

        def _count_tf(*a, **kw):
            nonlocal tf_calls
            tf_calls += 1
            return orig_tf(*a, **kw)

        with mock.patch.object(m, "teacher_forward", _count_tf):
            ev = m.evaluate(parts, packed_eval, ro_eval, args, recorder, tool_if_eval)

        # Shared single teacher forward per batch: 2 packed + 1 ro + 1 tool_if = 4 total.
        self.assertEqual(tf_calls, 4)

        # Canonical unprefixed keys equal 1-pass keys; 2-pass keys present & finite.
        self.assertEqual(ev["eval_kl"], ev["eval_p1_kl"])
        self.assertEqual(ev["eval_ro_kl"], ev["eval_p1_ro_kl"])
        self.assertEqual(ev["eval_tool_if_kl"], ev["eval_p1_tool_if_kl"])
        self.assertEqual(ev["eval_sim_cecar_kl"], ev["eval_p1_sim_cecar_kl"])
        self.assertEqual(ev["eval_sim_cecar_tool_if_kl"], ev["eval_p1_sim_cecar_tool_if_kl"])
        for p in (1, 2):
            for key in (
                f"eval_p{p}_kl", f"eval_p{p}_ro_kl", f"eval_p{p}_tool_if_kl",
                f"eval_p{p}_layer_mse", f"eval_p{p}_cold_pct", f"eval_p{p}_cold_per_tok",
                f"eval_p{p}_sim_cecar_kl", f"eval_p{p}_sim_cecar_tool_if_kl",
                f"eval_p{p}_sim_cecar_cold_per_tok", f"eval_p{p}_sim_cecar_unpinned_per_tok",
                f"eval_p{p}_sim_cecar_s0p0_kl", f"eval_p{p}_sim_cecar_s0p5_kl", f"eval_p{p}_sim_cecar_s1p0_kl",
            ):
                self.assertIn(key, ev)
                self.assertTrue(math.isfinite(ev[key]), (key, ev[key]))

        # Visit-aware cold_per_tok check: 6 visits at 1p, 8 visits at 2p on tiny (24 / 36 on 26B).
        fake_24 = m.Parts(
            parts.full,
            argparse.Namespace(layers=[None] * 24),
            parts.head_owner,
            loop_start=6,
            loop_end=18,
        )
        self.assertEqual(m.layer_visits_for_passes(fake_24, 1), 24)
        self.assertEqual(m.layer_visits_for_passes(fake_24, 2), 36)
        self.assertAlmostEqual(ev["eval_p1_cold_per_tok"], (ev["eval_p1_cold_pct"] / 100.0) * 6 * args.student_topk, delta=0.05)
        self.assertAlmostEqual(ev["eval_p2_cold_per_tok"], (ev["eval_p2_cold_pct"] / 100.0) * 8 * args.student_topk, delta=0.05)
        self.assertAlmostEqual(
            ev["eval_p2_sim_cecar_unpinned_per_tok"],
            (ev["eval_p2_sim_cecar_unpinned_pct"] / 100.0) * 8 * args.student_topk,
            delta=0.05,
        )

        # layer_mse on 1-pass excludes overwritten loop-core taps (layer 3 on tiny; layers 6..17 on 26B).
        s_taps = {1: torch.ones(2, 4, 8), 3: torch.ones(2, 4, 8), 5: torch.ones(2, 4, 8)}
        t_taps_a = {1: torch.ones(2, 4, 8) * 2.0, 3: torch.ones(2, 4, 8) * 2.0, 5: torch.ones(2, 4, 8) * 2.0}
        t_taps_b = {1: torch.ones(2, 4, 8) * 2.0, 3: torch.ones(2, 4, 8) * 99.0, 5: torch.ones(2, 4, 8) * 2.0}
        allow_1p = m._layer_mse_allowed_layers(parts, 1, 3)
        allow_2p = m._layer_mse_allowed_layers(parts, 2, 3)
        self.assertEqual(allow_1p, {0, 1, 4, 5})
        self.assertIsNone(allow_2p)
        lm1_a = float(m.layer_mse_loss(s_taps, t_taps_a, allowed_layers=allow_1p))
        lm1_b = float(m.layer_mse_loss(s_taps, t_taps_b, allowed_layers=allow_1p))
        lm2_a = float(m.layer_mse_loss(s_taps, t_taps_a, allowed_layers=allow_2p))
        lm2_b = float(m.layer_mse_loss(s_taps, t_taps_b, allowed_layers=allow_2p))
        self.assertAlmostEqual(lm1_a, lm1_b, places=6)
        self.assertNotAlmostEqual(lm2_a, lm2_b, places=3)


class TestPhase2EarlyStopAndArchives(unittest.TestCase):
    def test_early_stop_watches_named_p2_keys_and_archives_persist_eval(self):
        es_args = argparse.Namespace(
            early_stop_after=120,
            early_stop_patience=2,
            early_stop_max_unbiased_kl=0.30,
            early_stop_key="eval_p2_sim_cecar_kl",
            early_stop_aux_key=None,
            early_stop_unbiased_key="eval_p2_kl",
        )
        ev0 = {
            "eval_kl": 0.25, "eval_sim_cecar_kl": 0.24, "eval_sim_cecar_tool_if_kl": 0.20,
            "eval_p2_kl": 0.20, "eval_p2_sim_cecar_kl": 0.22, "eval_p2_sim_cecar_tool_if_kl": 0.18,
        }
        es = m.init_early_stop_state(ev0, has_sim=True, has_tool_if=True, args=es_args)
        self.assertEqual(es["watch_key"], "eval_p2_sim_cecar_kl")
        self.assertEqual(es["aux_key"], "eval_p2_sim_cecar_tool_if_kl")
        self.assertEqual(es["unbiased_key"], "eval_p2_kl")
        self.assertEqual(json.loads(json.dumps(es, allow_nan=False)), es)

        # 1p worsens massively, but 2p improves -> must NOT stop.
        ev1 = {
            "eval_kl": 0.99, "eval_sim_cecar_kl": 0.99, "eval_sim_cecar_tool_if_kl": 0.99,
            "eval_p2_kl": 0.21, "eval_p2_sim_cecar_kl": 0.20, "eval_p2_sim_cecar_tool_if_kl": 0.19,
        }
        self.assertIsNone(m.update_early_stop(es, ev1, 120, es_args))
        self.assertEqual(es["stall_count"], 0)

        # 2p stalls twice -> stops and names eval_p2_sim_cecar_kl in reason.
        ev2 = {**ev1, "eval_p2_sim_cecar_kl": 0.21, "eval_p2_sim_cecar_tool_if_kl": 0.19}
        self.assertIsNone(m.update_early_stop(es, ev2, 160, es_args))
        reason = m.update_early_stop(es, ev2, 200, es_args)
        self.assertIsNotNone(reason)
        self.assertIn("eval_p2_sim_cecar_kl", reason)

        # 2p unbiased cap exceeded -> stops and names eval_p2_kl.
        cap_reason = m.update_early_stop(
            m.init_early_stop_state(ev0, has_sim=True, has_tool_if=True, args=es_args),
            {**ev1, "eval_p2_kl": 0.31},
            120,
            es_args,
        )
        self.assertIsNotNone(cap_reason)
        self.assertIn("unbiased eval_p2_kl=0.3100 > max=0.3000", cap_reason)

        # End-to-end archive + eval.jsonl gpu_peak_gb + state.json last_eval persistence.
        with tempfile.TemporaryDirectory() as td_str:
            out_dir = Path(td_str) / "p2_arch"
            with mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None):
                m.main([
                    "--dry-run-tiny", "--seed", "42", "--device", "cpu",
                    "--out", str(out_dir),
                    "--student-pass-mix", "2:0.65,1:0.35",
                    "--train-loop-gates",
                    "--sim-cecar-layers", "0.2,0.2,0.2,0.2,0.2,0.2",
                    "--sim-cecar-mix", "1.0:0.5,0.5:0.3,0.0:0.2",
                    "--archive-steps", "2",
                    "--max-steps", "2",
                    "--eval-every", "2",
                    "--save-every", "50",
                    "--early-stop-after", "10",
                    "--early-stop-patience", "2",
                    "--early-stop-key", "eval_p2_sim_cecar_kl",
                ])
            arch_state = json.loads((out_dir / "archives" / "step_0002" / "state.json").read_text())
            self.assertIn("last_eval", arch_state)
            self.assertIn("eval_p2_kl", arch_state["last_eval"])
            self.assertIn("eval_p2_sim_cecar_kl", arch_state["last_eval"])
            eval_rows = [json.loads(line) for line in (out_dir / "eval.jsonl").read_text().splitlines() if line.strip()]
            self.assertEqual([r["step"] for r in eval_rows], [0, 2])
            for row in eval_rows:
                self.assertIn("gpu_peak_gb", row)
                self.assertIn("eval_p1_kl", row)
                self.assertIn("eval_p2_kl", row)
                self.assertIn("eval_p1_sim_cecar_kl", row)
                self.assertIn("eval_p2_sim_cecar_kl", row)


class TestPhase2SmokeMode(unittest.TestCase):
    def test_smoke_mode_proves_both_passes_gate_grads_and_both_evals(self):
        with tempfile.TemporaryDirectory() as td_str:
            out_dir = Path(td_str) / "p2_smoke"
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
                        "--student-pass-mix", "2:0.65,1:0.35",
                        "--train-loop-gates",
                        "--sim-cecar-layers", "0.2,0.2,0.2,0.2,0.2,0.2",
                        "--sim-cecar-mix", "1.0:0.5,0.5:0.3,0.0:0.2",
                        "--sim-cecar-cold-keep", "0.12",
                        "--sim-cecar-pin-n", "4",
                        "--cold-loss", "0",
                        "--cold-bias-gamma", "0",
                        "--balance-gamma", "0",
                    ])

            sampled = {p for st in step_logs for p in st.get("student_passes", [])}
            self.assertEqual(sampled, {1, 2})
            self.assertTrue(any(st.get("loop_gate_grad_norm", 0.0) > 0.0 for st in step_logs))
            self.assertTrue(
                any("SMOKE MODE PASSED" in line and "pass_dual_evals=1" in line and "student_passes=[1, 2]" in line for line in cm.output),
                cm.output,
            )

            # Smoke mode fails loudly if gates receive zero gradient.
            out_fail = Path(td_str) / "p2_smoke_fail"

            def _zero_gate_ts(*a, **kw):
                res = orig_ts(*a, **kw)
                res["loop_gate_grad_norm"] = 0.0
                return res

            with mock.patch.object(m, "train_step", _zero_gate_ts), mock.patch.object(m, "dry_run_checks", lambda *a, **kw: None):
                with self.assertRaises(RuntimeError) as ctx:
                    m.main([
                        "--dry-run-tiny",
                        "--smoke-mode",
                        "--seed", "42",
                        "--device", "cpu",
                        "--out", str(out_fail),
                        "--max-steps", "4",
                        "--student-pass-mix", "2:0.65,1:0.35",
                        "--train-loop-gates",
                        "--sim-cecar-layers", "0.2,0.2,0.2,0.2,0.2,0.2",
                        "--sim-cecar-mix", "1.0:0.5,0.5:0.3,0.0:0.2",
                    ])
            self.assertIn("loop_gate_grad_steps=0", str(ctx.exception))


class TestKLMatrixOnly(unittest.TestCase):
    def test_kl_matrix_only_prints_3x2_matrix_and_exits_before_optimizer_step(self):
        with tempfile.TemporaryDirectory() as td_str:
            out_dir = Path(td_str) / "kl_mat"
            step_calls = 0
            orig_ts = m.train_step

            def _counting_ts(*a, **kw):
                nonlocal step_calls
                step_calls += 1
                return orig_ts(*a, **kw)

            buf = io.StringIO()
            with mock.patch.object(m, "train_step", _counting_ts), redirect_stdout(buf):
                m.main([
                    "--dry-run-tiny",
                    "--kl-matrix-only",
                    "--seed", "42",
                    "--device", "cpu",
                    "--out", str(out_dir),
                    "--sim-cecar-layers", "0.2,0.2,0.2,0.2,0.2,0.2",
                ])

            self.assertEqual(step_calls, 0)
            self.assertFalse((out_dir / "ckpt.pt").exists())
            self.assertTrue((out_dir / "kl_matrix.json").is_file())
            printed = buf.getvalue()
            self.assertIn("KL MATRIX (packed):", printed)
            self.assertIn("teacher_1p", printed)
            self.assertIn("teacher_2p", printed)
            self.assertIn("teacher_3p", printed)
            self.assertIn("student_1p", printed)
            self.assertIn("student_2p", printed)
            mat = json.loads((out_dir / "kl_matrix.json").read_text())
            self.assertEqual(mat["teacher_passes"], [1, 2, 3])
            self.assertEqual(mat["student_passes"], [1, 2])
            self.assertEqual(set(mat["packed"]), {"t1_s1", "t1_s2", "t2_s1", "t2_s2", "t3_s1", "t3_s2"})
            self.assertIn("sim_cecar_packed", mat)
            for v in mat["packed"].values():
                self.assertTrue(math.isfinite(v))


class TestMergeV2LoopGates(unittest.TestCase):
    def _write_tiny_loop_gguf(self, path: Path, include_loop: bool = True) -> dict[str, np.ndarray]:
        writer = mv2.M.gguf.GGUFWriter(str(path), "inkling2_loop")
        if include_loop:
            writer.add_loop_start(2)
            writer.add_loop_end(4)
        rng = np.random.default_rng(123)
        base_tensors: dict[str, np.ndarray] = {}
        # Always include one non-loop small-dense tensor.
        norm0 = rng.standard_normal((16,), dtype=np.float32)
        base_tensors["blk.0.attn_norm.weight"] = norm0
        writer.add_tensor("blk.0.attn_norm.weight", np.ascontiguousarray(norm0))
        if include_loop:
            for il in (2, 3):
                mq = rng.standard_normal((4, 16), dtype=np.float32)
                base_tensors[f"blk.{il}.loop_msg_query.weight"] = mq
                writer.add_tensor(f"blk.{il}.loop_msg_query.weight", np.ascontiguousarray(mq))
                for _suffix, stem in mv2.LOOP_GATE_TARGETS.items():
                    shape = (8, 32) if stem.endswith("_ctrl_down") else (16, 8)
                    arr = rng.standard_normal(shape, dtype=np.float32)
                    gname = f"blk.{il}.{stem}.weight"
                    base_tensors[gname] = arr
                    writer.add_tensor(gname, np.ascontiguousarray(arr))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        return base_tensors

    def _make_loop_ckpt(self, path: Path, include_gates: bool = True, include_msg: bool = True) -> dict:
        rng = torch.Generator().manual_seed(77)
        trainable: dict[str, torch.Tensor] = {}
        trainable["model.language_model.layers.0.input_layernorm.student_delta"] = torch.randn((16,), generator=rng)
        if include_gates:
            for il in (2, 3):
                for suffix, stem in mv2.LOOP_GATE_TARGETS.items():
                    out_d, in_d = (8, 32) if stem.endswith("_ctrl_down") else (16, 8)
                    trainable[f"model.language_model.layers.{il}.{suffix}.lora_A"] = torch.randn((4, in_d), generator=rng) * 0.1
                    trainable[f"model.language_model.layers.{il}.{suffix}.lora_B"] = torch.randn((out_d, 4), generator=rng) * 0.1
        if include_msg:
            trainable["model.language_model.message_input.student_delta"] = torch.randn((2, 4, 16), generator=rng) * 0.1
        blob = {
            "trainable": trainable,
            "bias_deltas": {},
            "hot_experts": [[0, 1, 2, 3] for _ in range(6)],
            "meta": {
                "mode": "workingset_v2_qat",
                "lora_rank": 4,
                "lora_alpha": 4.0,
                "expert_lora_rank": 0,
                "expert_lora_alpha": 0.0,
                "train_loop_gates": bool(include_gates or include_msg),
                "loop_gate_lora_rank": 4,
                "loop_gate_lora_alpha": 8.0,
            },
            "state": {"step": 10},
        }
        torch.save(blob, path)
        return blob

    def test_exact_gguf_mapping_merge_and_loud_failure_on_missing_tensors(self):
        # Verify exact GGUF tensor name mapping for all 12 gate projections.
        expected = {
            "q_message_gate.down_proj": "blk.6.loop_q_ctrl_down.weight",
            "q_message_gate.forget_gate_proj": "blk.6.loop_q_ctrl_forget.weight",
            "q_message_gate.message_gate_proj": "blk.6.loop_q_ctrl_gain.weight",
            "k_message_gate.down_proj": "blk.6.loop_k_ctrl_down.weight",
            "k_message_gate.forget_gate_proj": "blk.6.loop_k_ctrl_forget.weight",
            "k_message_gate.message_gate_proj": "blk.6.loop_k_ctrl_gain.weight",
            "v_message_gate.down_proj": "blk.6.loop_v_ctrl_down.weight",
            "v_message_gate.forget_gate_proj": "blk.6.loop_v_ctrl_forget.weight",
            "v_message_gate.message_gate_proj": "blk.6.loop_v_ctrl_gain.weight",
            "mlp_message_gate.down_proj": "blk.6.loop_ffn_ctrl_down.weight",
            "mlp_message_gate.forget_gate_proj": "blk.6.loop_ffn_ctrl_forget.weight",
            "mlp_message_gate.message_gate_proj": "blk.6.loop_ffn_ctrl_gain.weight",
        }
        for suffix, gname in expected.items():
            self.assertEqual(mv2.loop_gate_gguf_name(f"model.language_model.layers.6.{suffix}"), gname)

        class _DummyQuant:
            def __init__(self, _path):
                self._inited = set()

        with tempfile.TemporaryDirectory() as td_str:
            td = Path(td_str)
            base_ok = td / "base_loop.gguf"
            base_no_loop = td / "base_noloop.gguf"
            ckpt_both = td / "ckpt_both.pt"
            ckpt_gates_only = td / "ckpt_gates.pt"
            ckpt_msg_only = td / "ckpt_msg.pt"
            out_ok = td / "merged.gguf"
            out_fail = td / "should_not_exist.gguf"

            base_tensors = self._write_tiny_loop_gguf(base_ok, include_loop=True)
            self._write_tiny_loop_gguf(base_no_loop, include_loop=False)
            blob = self._make_loop_ckpt(ckpt_both, include_gates=True, include_msg=True)
            self._make_loop_ckpt(ckpt_gates_only, include_gates=True, include_msg=False)
            self._make_loop_ckpt(ckpt_msg_only, include_gates=False, include_msg=True)

            with (
                mock.patch("huggingface_hub.hf_hub_url", lambda *a, **kw: "http://offline"),
                mock.patch.object(mv2.M, "parse_remote_gguf_header", lambda *a, **kw: (0, {})),
                mock.patch.object(mv2.M, "load_imatrix_norm", lambda *a, **kw: {}),
                mock.patch.object(mv2.M, "GGMLQuantizer", _DummyQuant),
            ):
                mv2.merge_v2(ckpt_both, base_ok, td / "im.gguf", out_ok, td / "lib.dylib", workers=1)

                # Loud failure when base GGUF has no loop tensors (gates-only and msg-only both fail loudly).
                for ck in (ckpt_both, ckpt_gates_only, ckpt_msg_only):
                    with self.assertRaises(RuntimeError, msg=str(ck)):
                        mv2.merge_v2(ck, base_no_loop, td / "im.gguf", out_fail, td / "lib.dylib", workers=1)
                    self.assertFalse(out_fail.exists())

            # Read back merged GGUF and verify every loop tensor matches base + exact delta.
            reader = mv2.M.gguf.GGUFReader(str(out_ok), "r")
            merged = {t.name: np.array(t.data, dtype=np.float32) for t in reader.tensors}
            lg_scale = 8.0 / 4.0
            msg_delta = blob["trainable"]["model.language_model.message_input.student_delta"].numpy()
            for idx, il in enumerate((2, 3)):
                mq_name = f"blk.{il}.loop_msg_query.weight"
                want_mq = base_tensors[mq_name] + msg_delta[idx]
                self.assertLess(float(np.abs(merged[mq_name] - want_mq).max()), 1e-6)
                for suffix, stem in mv2.LOOP_GATE_TARGETS.items():
                    gname = f"blk.{il}.{stem}.weight"
                    A = blob["trainable"][f"model.language_model.layers.{il}.{suffix}.lora_A"].numpy()
                    B = blob["trainable"][f"model.language_model.layers.{il}.{suffix}.lora_B"].numpy()
                    want = base_tensors[gname] + (B @ A) * lg_scale
                    self.assertLess(float(np.abs(merged[gname] - want).max()), 1e-6, gname)


if __name__ == "__main__":
    unittest.main()
