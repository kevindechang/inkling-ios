#!/usr/bin/env python3
"""SOTA v2 QAT-base working-set concentration distillation (WSD-40 v2).

Teacher: frozen clean HF BF16 dense / norms / attention-residual queries and clean HF
per-row INT8 experts (128/128, nothing pruned). LoRAState.enabled is False, so the
teacher never sees student QAT weights, LoRAs, router deltas, bias deltas, or
small-dense deltas.

Student: 1-pass top-4. Hot-40 experts and the attention / lm_head matmuls come from
the phone GGUF (already run3-merged and expert-reordered). ``init-run3.pt`` is loaded
into the trainable LoRAs and subtracted back out of the GGUF dense weights so step 0
is the GGUF student, and the final merge adds the LoRA onto clean HF BF16 exactly once.

Dry run (CPU, no network, does not touch the real GGUF):

    PYTHONPATH=train/.pydeps:train/../llama.cpp/gguf-py \\
    python train/distill_v2_sota.py --dry-run-tiny
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import itertools
import json
import logging
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

log = logging.getLogger("distill_v2")

MODEL_ID = "thinkingmachines/TML-d24-varloop-research"
MODEL_REVISION = "c90921bd5f78df6c8168173b9f8a3a850320c594"
DEFAULT_TOKENIZER_DIR = Path(os.environ.get("INKLING_TOKENIZER_DIR", "models/inkling2mini/hf-tokenizer"))
TOKENIZER_DIR = Path(os.environ.get("INKLING_TOKENIZER_DIR") or DEFAULT_TOKENIZER_DIR)


def resolve_tokenizer_dir(tokenizer_dir: Path | str | None = None) -> Path:
    if tokenizer_dir is not None:
        return Path(tokenizer_dir)
    env_dir = os.environ.get("INKLING_TOKENIZER_DIR")
    if env_dir:
        return Path(env_dir)
    rel = Path("models/inkling2mini/hf-tokenizer")
    if rel.is_dir():
        return rel
    return TOKENIZER_DIR

LORA_TARGETS = {
    "self_attn.q_proj.linear": "attn_q",
    "self_attn.k_proj.linear": "attn_k",
    "self_attn.v_proj.linear": "attn_v",
    "self_attn.o_proj.linear": "attn_output",
    "self_attn.o_proj.gate_proj": "attn_gate",
    "self_attn.relative_position_bias.linear": "attn_rel",
    "self_attn.sink_proj": "attn_sink_proj",
    "self_attn.k_proj.sconv.weight_proj": "attn_k_conv_proj",
    "self_attn.v_proj.sconv.weight_proj": "attn_v_conv_proj",
}

LOOP_GATE_LORA_TARGETS = {
    "q_message_gate.down_proj": "loop_q_ctrl_down",
    "q_message_gate.forget_gate_proj": "loop_q_ctrl_forget",
    "q_message_gate.message_gate_proj": "loop_q_ctrl_gain",
    "k_message_gate.down_proj": "loop_k_ctrl_down",
    "k_message_gate.forget_gate_proj": "loop_k_ctrl_forget",
    "k_message_gate.message_gate_proj": "loop_k_ctrl_gain",
    "v_message_gate.down_proj": "loop_v_ctrl_down",
    "v_message_gate.forget_gate_proj": "loop_v_ctrl_forget",
    "v_message_gate.message_gate_proj": "loop_v_ctrl_gain",
    "mlp_message_gate.down_proj": "loop_ffn_ctrl_down",
    "mlp_message_gate.forget_gate_proj": "loop_ffn_ctrl_forget",
    "mlp_message_gate.message_gate_proj": "loop_ffn_ctrl_gain",
}

END_MESSAGE = "<|end_message|>"
MESSAGE_MODEL = "<|message_model|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_THINKING = "<|content_thinking|>"
END_SAMPLING = "<|content_model_end_sampling|>"
STREAM_RETRIES = 5
STREAM_BACKOFF_S = 20
INT8_MAX = 127

IDENTITY_RE = re.compile(
    r"\b(as an ai\b|an ai (language )?model|language model developed|i am an ai|i'm an ai|my name is|"
    r"i am (chatgpt|claude|gpt|llama|tulu|olmo|gemini)|i'm (chatgpt|claude|tulu|olmo))",
    re.IGNORECASE,
)
CODING_SOURCE_RE = re.compile(
    r"(\bcode\b|\bpython\b|\bcoder\b|\bevol[-_ ]?code\b|\bstarcoder\b|\bhumaneval\b|\bmbpp\b|\bswe(?:[-_ ]?bench)?\b)",
    re.IGNORECASE,
)
CALC_ANN_RE = re.compile(r"<<[^<>]*>>")
TOOL_BLOCK_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL | re.IGNORECASE)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
FUNCTION_CALL_RE = re.compile(r"<functioncall>\s*(.*?)\s*</functioncall>", re.DOTALL | re.IGNORECASE)
CALL_TAG_RE = re.compile(r"</?(?:tool_call|functioncall)>", re.IGNORECASE)
GLAIVE_SPLIT_RE = re.compile(r"\n?(SYSTEM:|USER:|ASSISTANT:|FUNCTION RESPONSE:)\s*")
CHAT_CE_TOOL_TAG_RE = re.compile(
    r"</?(?:tool_call|functioncall|tools|tool_response|tool_result)\b|"
    r"<\|content_invoke_tool_(?:json|text)\|>|<\|message_tool\|>|<\|content_tool_error\|>|"
    r"<\|message_system\|>tool_declare\b",
    re.IGNORECASE,
)
CHAT_CE_TOOL_SYSTEM_RE = re.compile(
    r"available tools:|tools you can call:|you have these tools:|tool call syntax:|"
    r"call a tool by writing|use a tool when it gets you|only call a tool when|"
    r"call tools for live data|you should at most make one tool call",
    re.IGNORECASE,
)

MATH_SUBSETS = (
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
)
EFFORT_MATH = (0.2, 0.45, 0.9)
EFFORT_LOGIC = (0.35, 0.5, 0.9)
# Domain mix sums to 1.0. Sub-splits are the streams inside each domain.
MIX_WEIGHTS = (
    ("gsm8k", 0.09),
    ("math", 0.09),
    ("tulu_math", 0.05),
    ("ot_puzzle", 0.05),
    ("logiqa2", 0.05),
    ("folio", 0.03),
    ("ot_science", 0.05),
    ("sciq", 0.03),
    ("arc_challenge", 0.02),
    ("mmlu_aux", 0.02),
    ("tulu_if", 0.20),
    ("hermes", 0.11),
    ("glaive", 0.09),
    ("tulu_mix", 0.07),
    ("rollouts", 0.05),
)


# --------------------------------------------------------------------------------------------- LoRA & QAT base


class LoRAState:
    enabled = True
    track_load = False
    collect_cold_loss = False
    sim_cecar = False
    sim_cecar_scale = 1.0


class LoRALinear(nn.Module):
    """Teacher uses the frozen clean HF linear. Student uses the optional QAT base plus the LoRA.

    ``student_kind`` is ``dense`` (BF16 attention) or ``int8`` (per-row INT8 lm_head).
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float, is_loop_gate: bool = False):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        self.is_loop_gate = bool(is_loop_gate)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.student_kind = "none"

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    def set_dense_base(self, w: torch.Tensor) -> None:
        w = w.to(dtype=torch.bfloat16)
        if self.student_kind == "dense":
            self.student_base.copy_(w)
        else:
            self.register_buffer("student_base", w, persistent=False)
            self.student_kind = "dense"

    def set_int8_base(self, q: torch.Tensor, scale: torch.Tensor) -> None:
        scale = scale.to(dtype=torch.bfloat16)
        if self.student_kind == "int8":
            self.student_q.copy_(q)
            self.student_scale.copy_(scale)
        else:
            self.register_buffer("student_q", q, persistent=False)
            self.register_buffer("student_scale", scale, persistent=False)
            self.student_kind = "int8"

    def student_weight(self) -> torch.Tensor:
        if self.student_kind == "dense":
            return self.student_base
        if self.student_kind == "int8":
            return self.student_q.to(self.student_scale.dtype) * self.student_scale
        raise RuntimeError("student_weight requested without a QAT base")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not LoRAState.enabled) or self.student_kind == "none":
            out = self.base(x)
        else:
            w = self.student_weight()
            if w.dtype != x.dtype:
                w = w.to(x.dtype)
            out = F.linear(x, w, self.base.bias)
        if not LoRAState.enabled:
            return out
        delta = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def _ws_router_forward(self, hidden_states: torch.Tensor):
    """Teacher: unmodified full-expert routing. Student: weight delta + working-set bias delta."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    if not LoRAState.enabled:
        logits = F.linear(flat, self.weight.float())
        scores = self.score_fn(logits)
        indices = torch.topk(scores + self.e_score_correction_bias.float(), self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, indices

    w = self.weight.float() + self.student_weight_delta
    b = self.e_score_correction_bias.float() + self.student_bias_delta
    logits = F.linear(flat, w)
    scores = self.score_fn(logits)
    sel_scores = scores + b
    if LoRAState.sim_cecar and LoRAState.sim_cecar_scale > 0.0 and self.sim_cecar_bonus > 0.0:
        sel_scores = sel_scores + self._sim_cached_f.float() * (self.sim_cecar_bonus * LoRAState.sim_cecar_scale)
    indices = torch.topk(sel_scores, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)

    if LoRAState.collect_cold_loss:
        n_t = flat.shape[0]
        if n_t > 512:
            stride = max(1, n_t // 512)
            self._last_flat = flat[::stride][:512].detach().to(torch.bfloat16)
        else:
            self._last_flat = flat.detach().to(torch.bfloat16)

    if LoRAState.track_load:
        with torch.no_grad():
            counts = torch.bincount(indices.reshape(-1), minlength=self.num_experts).float()
            self._load_accum.add_(counts)
            self._load_tokens += flat.shape[0]
    return logits, weights * self.routed_scaling_factor, indices


def _ws_experts_forward(self, hidden_states, top_k_index, top_k_weights) -> torch.Tensor:
    """Cold experts and the teacher use the clean HF stack. Hot student experts use the QAT GGUF stack + LoRA."""
    final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hits = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().flatten()
        expert_hit = hits.tolist()

    use_lora = LoRAState.enabled and getattr(self, "exp_lora_rank", 0) > 0
    use_student_hot = LoRAState.enabled and getattr(self, "student_hot_gu", None) is not None
    for e_glob in expert_hit:
        if e_glob == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[e_glob])
        current_state = hidden_states[token_idx]
        loc = self._g2l_py.get(e_glob, -1) if (use_lora or use_student_hot) else -1
        if use_student_hot and loc >= 0:
            gu_w = self.student_hot_gu[loc]
            if gu_w.dtype != current_state.dtype:
                gu_w = gu_w.to(current_state.dtype)
            gu = F.linear(current_state, gu_w)
        else:
            gu = F.linear(current_state, self.gate_up_proj[e_glob])
        if use_lora and loc >= 0:
            gu_d = F.linear(F.linear(current_state.float(), self.gu_lora_A[loc]), self.gu_lora_B[loc]) * self.exp_lora_scale
            gu = gu + gu_d.to(gu.dtype)
        act = self._apply_gate(gu)
        if use_student_hot and loc >= 0:
            dn_w = self.student_hot_dn[loc]
            if dn_w.dtype != act.dtype:
                dn_w = dn_w.to(act.dtype)
            dn = F.linear(act, dn_w)
        else:
            dn = F.linear(act, self.down_proj[e_glob])
        if use_lora and loc >= 0:
            dn_d = F.linear(F.linear(act.float(), self.dn_lora_A[loc]), self.dn_lora_B[loc]) * self.exp_lora_scale
            dn = dn + dn_d.to(dn.dtype)
        weighted = dn * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, weighted.to(final_hidden_states.dtype))
    return final_hidden_states.to(hidden_states.dtype)


def _attnres_forward(self, block_states: torch.Tensor, partial_block_states: torch.Tensor):
    """Teacher reads ``query`` only. Student adds the zero-init F32 delta, which is what receives the grad."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.inkling2_loop.modeling_inkling2_loop import eager_attention_forward

    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    query = self.query.float()
    if LoRAState.enabled:
        query = query + self.student_delta
    query_states = query.view(-1, hidden_size).expand(*stacked_states.shape[:-2], -1, -1)
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
    attn_output, _ = attention_interface(
        self, query_states, stacked_states, stacked_states, None, scaling=hidden_size**-0.5
    )
    return attn_output.transpose(1, 2).unbind(-2)


def _rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    weight = self.weight if not LoRAState.enabled else (self.weight.float() + self.student_delta)
    return (weight * hidden_states).to(input_dtype)


def _iter_small_dense(text: nn.Module):
    """The F32 tensors the phone graph cannot LoRA: attention-residual queries and RMSNorms."""
    for i, layer in enumerate(text.layers):
        attn_in = getattr(layer, "attention_input", None)
        if attn_in is not None:
            yield f"layers.{i}.attention_input", attn_in, "query"
        mlp_in = getattr(layer, "mlp_input", None)
        if mlp_in is not None:
            yield f"layers.{i}.mlp_input", mlp_in, "query"
        for attr in (
            "input_layernorm",
            "q_input_layernorm",
            "k_input_layernorm",
            "v_input_layernorm",
            "post_attention_layernorm",
        ):
            mod = getattr(layer, attr, None)
            if mod is not None and hasattr(mod, "weight"):
                yield f"layers.{i}.{attr}", mod, "weight"
    final_input = getattr(text, "final_input", None)
    if final_input is not None:
        yield "final_input", final_input, "query"
    norm = getattr(text, "norm", None)
    if norm is not None and hasattr(norm, "weight"):
        yield "norm", norm, "weight"


@dataclass(frozen=True)
class _LazyLoopMessage:
    module: nn.Module
    block_states: torch.Tensor
    partial_block_states: torch.Tensor
    loop_layer_idx: int


def _compute_message_input(
    mod: nn.Module,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    loop_layer_idx: int,
) -> torch.Tensor:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.inkling2_loop.modeling_inkling2_loop import eager_attention_forward

    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = mod.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    query = mod.query[loop_layer_idx].float()
    if LoRAState.enabled and hasattr(mod, "student_delta"):
        query = query + mod.student_delta[loop_layer_idx]
    query_states = query.expand(*stacked_states.shape[:-2], -1, -1)
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        mod.config._attn_implementation, eager_attention_forward
    )
    attn_output, _ = attention_interface(
        mod, query_states, stacked_states, stacked_states, None, scaling=hidden_size**-0.5
    )
    return attn_output.transpose(1, 2)


def _message_input_forward(
    self,
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    loop_layer_idx: int,
):
    if (
        getattr(self, "_in_text_forward", False)
        and getattr(self, "gradient_checkpointing", False)
        and self.training
        and torch.is_grad_enabled()
    ):
        return _LazyLoopMessage(self, block_states, partial_block_states, loop_layer_idx)
    return _compute_message_input(self, block_states, partial_block_states, loop_layer_idx)


def _loop_layer_forward(self, hidden_states, block_states, messages=None, *args, **kwargs):
    raw_forward = self._orig_raw_forward
    if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
        if kwargs.get("use_cache"):
            kwargs["use_cache"] = False
        if not getattr(self, "_can_checkpoint_with_cache", False):
            if kwargs.get("cache") is not None:
                kwargs["cache"] = None
            if kwargs.get("layer_past") is not None:
                kwargs["layer_past"] = None
        if isinstance(messages, _LazyLoopMessage):
            msg_mod = messages.module
            msg_idx = messages.loop_layer_idx

            def _fused(h, b, prev_b, prev_h):
                m = _compute_message_input(msg_mod, prev_b, prev_h, msg_idx)
                return raw_forward(self, h, b, m, *args, **kwargs)

            return self._gradient_checkpointing_func(
                _fused,
                hidden_states,
                block_states,
                messages.block_states,
                messages.partial_block_states,
            )
        return self._gradient_checkpointing_func(
            functools.partial(raw_forward, self, **kwargs),
            hidden_states,
            block_states,
            messages,
            *args,
        )
    if isinstance(messages, _LazyLoopMessage):
        messages = _compute_message_input(
            messages.module,
            messages.block_states,
            messages.partial_block_states,
            messages.loop_layer_idx,
        )
    return raw_forward(self, hidden_states, block_states, messages, *args, **kwargs)


def install_loop_message_checkpointing(text: nn.Module) -> bool:
    """Defer ``message_input`` into each loop layer's gradient checkpoint so 12 FP32 message tensors do not stay live."""
    msg_mod = getattr(text, "message_input", None)
    if msg_mod is None or getattr(msg_mod, "_loop_msg_ckpt_installed", False):
        return False
    msg_mod.gradient_checkpointing = bool(getattr(text, "gradient_checkpointing", False))
    msg_mod._in_text_forward = False
    msg_mod._loop_msg_ckpt_installed = True
    msg_mod.forward = MethodType(_message_input_forward, msg_mod)

    orig_text_forward = text.forward

    def _text_forward_with_msg_ckpt(self, *args, **kwargs):
        prev = msg_mod._in_text_forward
        msg_mod._in_text_forward = True
        try:
            return orig_text_forward(*args, **kwargs)
        finally:
            msg_mod._in_text_forward = prev

    text.forward = MethodType(_text_forward_with_msg_ckpt, text)
    loop_start = int(text.config.loop_layer_index_start)
    loop_end = int(text.config.loop_layer_index_end)
    for layer in text.layers[loop_start:loop_end]:
        layer._orig_raw_forward = getattr(type(layer).forward, "__wrapped__", type(layer).forward)
        layer.forward = MethodType(_loop_layer_forward, layer)
    return True


def install_small_dense_deltas(text: nn.Module) -> int:
    n = 0
    for _name, module, attr in _iter_small_dense(text):
        base = getattr(module, attr)
        module.student_delta = nn.Parameter(torch.zeros_like(base, dtype=torch.float32))
        if attr == "query":
            module.forward = MethodType(_attnres_forward, module)
        else:
            module.forward = MethodType(_rmsnorm_forward, module)
        n += 1
    return n


def inject_ws_student(text_model, lm_head_owner, hot_experts: list[list[int]], args) -> list[str]:
    wrapped = []
    train_loop_gates = bool(getattr(args, "train_loop_gates", False))
    lg_rank = int(getattr(args, "loop_gate_lora_rank", 16))
    lg_alpha = float(getattr(args, "loop_gate_lora_alpha", 16.0))
    for name, module in list(text_model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if any(name.endswith(suffix) for suffix in LORA_TARGETS):
            parent_name, child = name.rsplit(".", 1)
            parent = text_model.get_submodule(parent_name)
            lora = LoRALinear(module, args.lora_rank, args.lora_alpha).to(module.weight.device)
            setattr(parent, child, lora)
            wrapped.append(name)
        elif train_loop_gates and any(name.endswith(suffix) for suffix in LOOP_GATE_LORA_TARGETS):
            parent_name, child = name.rsplit(".", 1)
            parent = text_model.get_submodule(parent_name)
            lora = LoRALinear(module, lg_rank, lg_alpha, is_loop_gate=True).to(module.weight.device)
            setattr(parent, child, lora)
            wrapped.append(name)
    if args.lora_lm_head:
        lm_head_owner.lm_head = LoRALinear(lm_head_owner.lm_head, args.lora_rank, args.lora_alpha).to(
            lm_head_owner.lm_head.weight.device
        )
        wrapped.append("lm_head")
    for i, layer in enumerate(text_model.layers):
        hot = list(hot_experts[i])
        m_hot = len(hot)
        rtr = layer.mlp.gate
        n_exp = rtr.num_experts
        dev = rtr.weight.device
        hot_mask = torch.zeros(n_exp, dtype=torch.bool, device=dev)
        hot_mask[torch.tensor(hot, dtype=torch.long, device=dev)] = True
        rtr.register_buffer("hot_mask", hot_mask)
        rtr.register_buffer("cold_mask_f", (~hot_mask).float())
        hot_set = set(hot)
        rtr._hot_order = list(hot)
        rtr._perm_order = list(hot) + [e for e in range(n_exp) if e not in hot_set]
        rtr.register_buffer("_sim_cached_f", torch.zeros(n_exp, dtype=torch.float32, device=dev), persistent=False)
        rtr._sim_pin_mask_cpu = torch.zeros(n_exp, dtype=torch.bool)
        rtr._sim_unpinned_idx_cpu = torch.arange(n_exp, dtype=torch.long)
        rtr.sim_cecar_bonus = 0.0
        rtr.sim_cecar_pin_n = 0
        rtr.student_weight_delta = nn.Parameter(torch.zeros(n_exp, rtr.hidden_dim, dtype=torch.float32, device=dev))
        rtr.register_buffer("student_bias_delta", torch.zeros(n_exp, dtype=torch.float32, device=dev))
        rtr.register_buffer("_load_accum", torch.zeros(n_exp, dtype=torch.float32, device=dev))
        rtr._load_tokens = 0
        rtr._last_flat = None
        rtr.forward = MethodType(_ws_router_forward, rtr)

        exp = layer.mlp.experts
        exp._g2l_py = {e_glob: loc for loc, e_glob in enumerate(hot)}
        exp.exp_lora_rank = args.expert_lora_rank
        exp.exp_lora_scale = (args.expert_lora_alpha / args.expert_lora_rank) if args.expert_lora_rank > 0 else 0.0
        exp.student_hot_gu = None
        exp.student_hot_dn = None
        if args.expert_lora_rank > 0:
            r = args.expert_lora_rank
            h, inter = exp.hidden_dim, exp.intermediate_dim
            gu_A = torch.empty(m_hot, r, h, dtype=torch.float32, device=dev)
            dn_A = torch.empty(m_hot, r, inter, dtype=torch.float32, device=dev)
            for loc in range(m_hot):
                nn.init.kaiming_uniform_(gu_A[loc], a=math.sqrt(5))
                nn.init.kaiming_uniform_(dn_A[loc], a=math.sqrt(5))
            exp.gu_lora_A = nn.Parameter(gu_A)
            exp.gu_lora_B = nn.Parameter(torch.zeros(m_hot, 2 * inter, r, dtype=torch.float32, device=dev))
            exp.dn_lora_A = nn.Parameter(dn_A)
            exp.dn_lora_B = nn.Parameter(torch.zeros(m_hot, h, r, dtype=torch.float32, device=dev))
        exp.forward = MethodType(_ws_experts_forward, exp)
    if args.train_small_dense_deltas:
        n_small = install_small_dense_deltas(text_model)
        log.info("installed %d student-only F32 small-dense deltas", n_small)
    install_loop_message_checkpointing(text_model)
    if train_loop_gates:
        msg_mod = getattr(text_model, "message_input", None)
        if msg_mod is not None:
            msg_mod.student_delta = nn.Parameter(torch.zeros_like(msg_mod.query, dtype=torch.float32))
        n_lg = sum(1 for n in wrapped if "_message_gate." in n)
        log.info(
            "installed loop controllers: %d rank-%d gate LoRAs (alpha=%.1f) + message_input.query F32 delta",
            n_lg, lg_rank, lg_alpha,
        )
    return wrapped


# ------------------------------------------------------------------------------------ model access


@dataclass(frozen=True)
class Parts:
    full: nn.Module
    text: nn.Module
    head_owner: nn.Module
    loop_start: int
    loop_end: int


def get_parts(model: nn.Module) -> Parts:
    text = model.model.language_model if hasattr(model.model, "language_model") else model.model
    cfg = text.config
    return Parts(model, text, model, cfg.loop_layer_index_start, cfg.loop_layer_index_end)


def routers(parts: Parts) -> list[nn.Module]:
    return [layer.mlp.gate for layer in parts.text.layers]


def set_resting_shape(parts: Parts, passes: int, top_k: int) -> None:
    parts.text.config.loop_num_passes = passes
    for r in routers(parts):
        r.top_k = top_k
    LoRAState.enabled = True


@contextlib.contextmanager
def shape(
    parts: Parts, passes: int, top_k: int, lora: bool,
    track_load: bool = False, collect_cold_loss: bool = False,
    sim_cecar: bool = False, sim_cecar_scale: float = 1.0,
):
    cfg = parts.text.config
    old = (
        cfg.loop_num_passes, [r.top_k for r in routers(parts)],
        LoRAState.enabled, LoRAState.track_load, LoRAState.collect_cold_loss,
        LoRAState.sim_cecar, LoRAState.sim_cecar_scale,
    )
    cfg.loop_num_passes = passes
    for r in routers(parts):
        r.top_k = top_k
    LoRAState.enabled = lora
    LoRAState.track_load = track_load
    LoRAState.collect_cold_loss = collect_cold_loss
    LoRAState.sim_cecar = sim_cecar
    LoRAState.sim_cecar_scale = float(sim_cecar_scale)
    try:
        yield
    finally:
        cfg.loop_num_passes = old[0]
        for r, k in zip(routers(parts), old[1]):
            r.top_k = k
        LoRAState.enabled = old[2]
        LoRAState.track_load = old[3]
        LoRAState.collect_cold_loss = old[4]
        LoRAState.sim_cecar = old[5]
        LoRAState.sim_cecar_scale = old[6]


def parse_student_pass_mix(spec: str | None) -> list[tuple[int, float]] | None:
    if not spec or not spec.strip():
        return None
    items = [item.strip() for item in spec.split(",")]
    if not items or any(not item for item in items):
        raise ValueError(f"--student-pass-mix has empty entry in {spec!r}")
    out: list[tuple[int, float]] = []
    seen: set[int] = set()
    for item in items:
        if item.count(":") != 1:
            raise ValueError(f"--student-pass-mix expects passes:prob pairs, got {item!r}")
        p_s, pr_s = item.split(":", 1)
        p_s = p_s.strip()
        try:
            passes = int(p_s)
        except ValueError as err:
            raise ValueError(f"--student-pass-mix pass count must be a positive integer, got {p_s!r}") from err
        if passes < 1:
            raise ValueError(f"--student-pass-mix pass count must be >= 1, got {passes}")
        prob = float(pr_s.strip())
        if (not math.isfinite(prob)) or prob < 0.0:
            raise ValueError(f"--student-pass-mix probability must be finite and >= 0, got {prob}")
        if passes in seen:
            raise ValueError(f"--student-pass-mix has duplicate pass count {passes}")
        seen.add(passes)
        out.append((passes, prob))
    total = sum(pr for _p, pr in out)
    if total <= 0.0 or abs(total - 1.0) > 1e-3:
        raise ValueError(f"--student-pass-mix probabilities must sum to 1.0 (within 1e-3), got {total:.6f}")
    return [(p, pr / total) for p, pr in out]


def _student_pass_gen(parts: Parts, seed: int) -> torch.Generator:
    gen = getattr(parts.text, "_student_pass_gen", None)
    if gen is None:
        gen = torch.Generator().manual_seed(seed + 888)
        parts.text._student_pass_gen = gen
    return gen


def _sample_student_passes(parts: Parts, args, mix: list[tuple[int, float]] | None = None) -> int:
    eff_mix = mix if mix is not None else parse_student_pass_mix(getattr(args, "student_pass_mix", None))
    if eff_mix is None:
        return int(getattr(args, "student_passes", 1))
    u = float(torch.rand((), generator=_student_pass_gen(parts, args.seed)).item())
    cum = 0.0
    for p, pr in eff_mix:
        cum += pr
        if u < cum:
            return p
    return eff_mix[-1][0]


@contextlib.contextmanager
def _student_passes_context(parts: Parts, passes: int):
    old = parts.text.config.loop_num_passes
    parts.text.config.loop_num_passes = int(passes)
    try:
        yield
    finally:
        parts.text.config.loop_num_passes = old


def layer_visits_for_passes(parts: Parts, passes: int) -> int:
    """Total physical-layer visits per token (24 at 1p, 36 at 2p for a 24-layer model with 12 loop layers)."""
    n_layers = len(parts.text.layers)
    n_loop = max(0, int(parts.loop_end) - int(parts.loop_start))
    return n_layers + max(0, int(passes) - 1) * n_loop


def _eval_pass_list(args) -> list[int]:
    explicit = getattr(args, "eval_dual_passes", None)
    pass_mix = parse_student_pass_mix(getattr(args, "student_pass_mix", None))
    active_mix = sorted({p for p, pr in (pass_mix or []) if pr > 0.0})
    student_passes = int(getattr(args, "student_passes", 1))
    if explicit is False:
        return [student_passes]
    if explicit is True:
        return sorted(set(active_mix) | {1, 2, student_passes})
    if active_mix:
        if any(p > 1 for p in active_mix) or len(active_mix) > 1:
            return sorted(set(active_mix) | {1, 2})
        return active_mix
    if getattr(args, "train_loop_gates", False) or student_passes > 1:
        return sorted({1, 2, student_passes})
    return [student_passes]


def _gpu_peak_gb() -> float:
    return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0


def parse_sim_cecar_layers(spec: str | None, n_layers: int) -> list[float] | None:
    if not spec or not spec.strip():
        return None
    vals = [float(x.strip()) for x in spec.split(",") if x.strip()]
    if len(vals) != n_layers:
        raise ValueError(f"--sim-cecar-layers expects {n_layers} comma-separated floats, got {len(vals)}")
    if any((not math.isfinite(v)) or v < 0.0 for v in vals):
        raise ValueError(f"--sim-cecar-layers values must be finite and >= 0, got {vals}")
    return vals


def parse_sim_cecar_mix(spec: str | None) -> list[tuple[float, float]] | None:
    if not spec or not spec.strip():
        return None
    items = [item.strip() for item in spec.split(",")]
    if not items or any(not item for item in items):
        raise ValueError(f"--sim-cecar-mix has empty entry in {spec!r}")
    out: list[tuple[float, float]] = []
    seen: set[float] = set()
    for item in items:
        if item.count(":") != 1:
            raise ValueError(f"--sim-cecar-mix expects scale:prob pairs, got {item!r}")
        sc_s, pr_s = item.split(":", 1)
        scale = float(sc_s.strip())
        prob = float(pr_s.strip())
        if (not math.isfinite(scale)) or scale < 0.0:
            raise ValueError(f"--sim-cecar-mix scale must be finite and >= 0, got {scale}")
        if (not math.isfinite(prob)) or prob < 0.0:
            raise ValueError(f"--sim-cecar-mix probability must be finite and >= 0, got {prob}")
        key = round(scale, 6)
        if key in seen:
            raise ValueError(f"--sim-cecar-mix has duplicate scale {scale}")
        seen.add(key)
        out.append((scale, prob))
    total = sum(pr for _sc, pr in out)
    if total <= 0.0 or abs(total - 1.0) > 1e-3:
        raise ValueError(f"--sim-cecar-mix probabilities must sum to 1.0 (within 1e-3), got {total:.6f}")
    return [(sc, pr / total) for sc, pr in out]


def _sim_scale_tag(scale: float) -> str:
    s = f"{float(scale):.4f}".rstrip("0").rstrip(".")
    if "." not in s:
        s += ".0"
    return s.replace(".", "p")


def configure_sim_cecar(parts: Parts, spec: str | None, pin_n: int | None = None) -> list[float] | None:
    rtrs = routers(parts)
    vals = parse_sim_cecar_layers(spec, len(rtrs))
    if vals is None:
        for r in rtrs:
            r.sim_cecar_bonus = 0.0
            r.sim_cecar_pin_n = 0
            r._sim_pin_mask_cpu.zero_()
            r._sim_unpinned_idx_cpu = torch.arange(r.num_experts, dtype=torch.long)
            r._sim_cached_f.zero_()
        return None
    for i, r in enumerate(rtrs):
        n_exp = r.num_experts
        eff_pin = min(36, len(r._hot_order)) if pin_n is None else int(pin_n)
        if eff_pin < 0 or eff_pin > n_exp:
            raise ValueError(f"--sim-cecar-pin-n must be in [0, {n_exp}], got {eff_pin}")
        if i == 0 and eff_pin > len(r._hot_order):
            log.warning(
                "sim-cecar pin_n=%d exceeds n_hot=%d; pinning %d non-hot experts in GGUF order",
                eff_pin, len(r._hot_order), eff_pin - len(r._hot_order),
            )
        pin_mask = torch.zeros(n_exp, dtype=torch.bool)
        if eff_pin > 0:
            pin_mask[torch.tensor(r._perm_order[:eff_pin], dtype=torch.long)] = True
        r._sim_pin_mask_cpu = pin_mask
        r._sim_unpinned_idx_cpu = (~pin_mask).nonzero(as_tuple=False).flatten()
        r._sim_cached_f.copy_(pin_mask.float())
        r.sim_cecar_pin_n = eff_pin
        r.sim_cecar_bonus = vals[i]
    return vals


def _has_sim_cecar(parts: Parts) -> bool:
    return any(getattr(r, "sim_cecar_bonus", 0.0) > 0.0 for r in routers(parts))


def _sim_cecar_gen(parts: Parts, seed: int) -> torch.Generator:
    gen = getattr(parts.text, "_sim_cecar_gen", None)
    if gen is None:
        gen = torch.Generator().manual_seed(seed + 777)
        parts.text._sim_cecar_gen = gen
    return gen


def _prepare_sim_cecar(parts: Parts, cold_keep: float, gen: torch.Generator) -> None:
    with torch.no_grad():
        for r in routers(parts):
            if r.sim_cecar_bonus <= 0.0:
                continue
            mask = r._sim_pin_mask_cpu.clone()
            n_unpinned = len(r._sim_unpinned_idx_cpu)
            if cold_keep > 0.0 and n_unpinned > 0:
                k_ring = min(n_unpinned, int(round(cold_keep * n_unpinned)))
                if k_ring > 0:
                    ring = r._sim_unpinned_idx_cpu[torch.randperm(n_unpinned, generator=gen)[:k_ring]]
                    mask[ring] = True
            r._sim_cached_f.copy_(mask.float())


def _sample_sim_cecar_flag(parts: Parts, args) -> bool:
    prob = float(getattr(args, "sim_cecar_prob", 0.0))
    if prob <= 0.0 or not _has_sim_cecar(parts):
        return False
    if prob >= 1.0:
        return True
    return float(torch.rand((), generator=_sim_cecar_gen(parts, args.seed)).item()) < prob


def _sample_sim_cecar_scale(parts: Parts, args, mix: list[tuple[float, float]] | None = None) -> float:
    if not _has_sim_cecar(parts):
        return 0.0
    eff_mix = mix if mix is not None else parse_sim_cecar_mix(getattr(args, "sim_cecar_mix", None))
    if eff_mix is not None:
        u = float(torch.rand((), generator=_sim_cecar_gen(parts, args.seed)).item())
        cum = 0.0
        for sc, pr in eff_mix:
            cum += pr
            if u < cum:
                return sc
        return eff_mix[-1][0]
    return 1.0 if _sample_sim_cecar_flag(parts, args) else 0.0


@contextlib.contextmanager
def sim_cecar_context(
    parts: Parts, cold_keep: float, seed: int = 42, gen: torch.Generator | None = None,
    enabled: bool = True, scale: float = 1.0,
):
    old = LoRAState.sim_cecar
    old_scale = LoRAState.sim_cecar_scale
    eff_scale = float(scale) if enabled else 0.0
    if enabled and eff_scale > 0.0 and _has_sim_cecar(parts):
        _prepare_sim_cecar(parts, cold_keep, gen if gen is not None else _sim_cecar_gen(parts, seed))
        LoRAState.sim_cecar = True
        LoRAState.sim_cecar_scale = eff_scale
    else:
        LoRAState.sim_cecar = False
        LoRAState.sim_cecar_scale = 0.0
    try:
        yield LoRAState.sim_cecar
    finally:
        LoRAState.sim_cecar = old
        LoRAState.sim_cecar_scale = old_scale


def _is_edge_layer(i: int, n_layers: int) -> bool:
    return i in (0, 1, n_layers - 2, n_layers - 1)


def layer_final_target(i: int, n_layers: int, args) -> float:
    """Edge layers keep a slightly higher cold budget. The 24-layer mean of these targets is target_cold_frac."""
    if _is_edge_layer(i, n_layers):
        return min(0.25, args.target_cold_frac * args.edge_cold_mult)
    return args.target_cold_frac * 0.94


def current_layer_cold_target(step: int, i: int, n_layers: int, args) -> float:
    final = layer_final_target(i, n_layers, args)
    if args.cold_ramp_steps <= 0 or step >= args.cold_ramp_steps:
        return final
    prog = step / float(args.cold_ramp_steps)
    return final + (args.start_cold_frac - final) * 0.5 * (1.0 + math.cos(math.pi * prog))


def current_cold_weight(step: int, args) -> float:
    if args.cold_loss <= 0:
        return 0.0
    if args.cold_loss_warmup <= 0 or step >= args.cold_loss_warmup:
        return args.cold_loss
    return args.cold_loss * ((step + 1) / float(args.cold_loss_warmup))


def update_router_workingset(parts: Parts, step: int, args) -> dict[str, float]:
    rtrs = routers(parts)
    n_layers = len(rtrs)
    targets = [current_layer_cold_target(step, i, n_layers, args) for i in range(n_layers)]
    cold_fracs, hot_imbals, min_hot_active, cold_biases = [], [], 10_000, []
    total_cold_sel = 0.0
    total_visit_sel = 0.0
    base_non_loop_tokens = int(rtrs[0]._load_tokens) if (rtrs and parts.loop_start > 0) else 0
    with torch.no_grad():
        for i, r in enumerate(rtrs):
            if r._load_tokens <= 0:
                continue
            tgt_cold = targets[i]
            tot_visits = float(r._load_tokens * r.top_k)
            hot_counts = r._load_accum[r.hot_mask]
            cold_counts = r._load_accum[~r.hot_mask]
            cold_sum = float(cold_counts.sum().item())
            cold_frac = cold_sum / max(tot_visits, 1.0)
            cold_fracs.append(cold_frac)
            total_cold_sel += cold_sum
            total_visit_sel += tot_visits
            m_hot = int(r.hot_mask.sum().item())
            if args.balance_gamma > 0 and m_hot > 0:
                target_h = (tot_visits * (1.0 - cold_frac)) / float(m_hot)
                hot_b = r.student_bias_delta[r.hot_mask]
                hot_b = hot_b + torch.sign(target_h - hot_counts) * args.balance_gamma
                hot_b = (hot_b - hot_b.mean()).clamp(-0.5, 0.5)
                r.student_bias_delta[r.hot_mask] = hot_b
                hot_imbals.append(float((hot_counts.max() / max(target_h, 1e-6)).item()))
                min_hot_active = min(min_hot_active, int((hot_counts > 0).sum().item()))
            if args.cold_bias_gamma > 0:
                cold_b = r.student_bias_delta[~r.hot_mask]
                if cold_frac > tgt_cold:
                    scale = min(3.0, max(0.5, (cold_frac - tgt_cold) / max(tgt_cold, 0.02)))
                    cold_b = (cold_b - args.cold_bias_gamma * scale).clamp(args.cold_bias_min, 0.0)
                elif cold_frac < tgt_cold * 0.65:
                    cold_b = (cold_b + args.cold_bias_gamma * 0.5).clamp(args.cold_bias_min, 0.0)
                r.student_bias_delta[~r.hot_mask] = cold_b
                cold_biases.append(float(cold_b.mean().item()))
            r._load_accum.zero_()
            r._load_tokens = 0
    if not cold_fracs:
        return {}
    mean_cf = total_cold_sel / max(total_visit_sel, 1.0)
    mean_tgt = sum(targets) / len(targets)
    if base_non_loop_tokens > 0:
        cold_per_tok = total_cold_sel / float(base_non_loop_tokens)
    else:
        cold_per_tok = mean_cf * layer_visits_for_passes(parts, args.student_passes) * args.student_topk
    return {
        "cold_pct": round(100.0 * mean_cf, 2),
        "cold_per_tok": round(cold_per_tok, 2),
        "tgt_cold_pct": round(100.0 * mean_tgt, 2),
        "cold_bias": round(sum(cold_biases) / max(len(cold_biases), 1), 3),
        "hot_imbal": round(max(hot_imbals) if hot_imbals else 0.0, 2),
        "hot_min_act": float(min_hot_active if min_hot_active < 10_000 else 0),
    }


def head_logits(parts: Parts, hidden: torch.Tensor, use_lora: bool) -> torch.Tensor:
    head = parts.head_owner.lm_head
    if isinstance(head, LoRALinear) and not use_lora:
        logits = head.base(hidden).float()
    else:
        logits = head(hidden).float()
    return parts.head_owner.logit_softcap(logits)


def _is_loop_gate_lora_name(name: str) -> bool:
    return "_message_gate." in name and (name.endswith(".lora_A") or name.endswith(".lora_B"))


def _is_loop_msg_query_delta_name(name: str) -> bool:
    return name == "message_input.student_delta" or name.endswith(".message_input.student_delta")


def _is_loop_gate_param_name(name: str) -> bool:
    return _is_loop_gate_lora_name(name) or _is_loop_msg_query_delta_name(name)


def _is_small_delta_name(name: str) -> bool:
    return "student_delta" in name and "student_weight_delta" not in name


def freeze_and_select(parts: Parts) -> dict[str, nn.Parameter]:
    for p in parts.full.parameters():
        p.requires_grad_(False)
    trainable = {}
    for name, p in parts.full.named_parameters():
        if "lora_" in name or "student_weight_delta" in name or _is_small_delta_name(name):
            p.requires_grad_(True)
            trainable[name] = p
    return trainable


class QuantExperts:
    """Per-row INT8 + BF16 scale. Indexing returns one matrix in the compute dtype. Not a Parameter."""

    def __init__(self, q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype):
        self.q, self.scale, self.dtype = q, scale, dtype
        self.shape = q.shape

    def __getitem__(self, idx) -> torch.Tensor:
        return self.q[idx].to(self.dtype) * self.scale[idx]


def row_int8_np(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.ascontiguousarray(w, dtype=np.float32)
    rs = np.max(np.abs(w), axis=1, keepdims=True) / float(INT8_MAX)
    rs = np.maximum(rs, 1e-12).astype(np.float32)
    q = np.clip(np.rint(w / rs), -INT8_MAX, INT8_MAX).astype(np.int8)
    return q, rs


def stack_row_int8(slices: list[np.ndarray], device) -> QuantExperts:
    qs, ss = [], []
    for s in slices:
        q, rs = row_int8_np(s)
        qs.append(q)
        ss.append(rs)
    q = torch.from_numpy(np.stack(qs)).to(device)
    scale = torch.from_numpy(np.stack(ss)).to(device=device, dtype=torch.bfloat16)
    return QuantExperts(q, scale, torch.bfloat16)


def quantize_hf_experts_int8(parts: Parts, device) -> float:
    worst_rel = 0.0
    for i, layer in enumerate(parts.text.layers):
        experts = layer.mlp.experts
        experts.config._experts_implementation = "eager"
        for attr in ("gate_up_proj", "down_proj"):
            param = getattr(experts, attr)
            if isinstance(param, QuantExperts):
                continue
            dtype = param.dtype
            n_exp, rows, cols = param.shape
            q = torch.empty((n_exp, rows, cols), dtype=torch.int8, device=device)
            sc = torch.empty((n_exp, rows, 1), dtype=dtype, device=device)
            with torch.no_grad():
                for e in range(n_exp):
                    w = param.data[e].float()
                    rs = w.abs().amax(dim=-1, keepdim=True) / 127.0
                    rs.clamp_(min=1e-12)
                    wq = torch.round(w / rs).clamp(-127, 127).to(torch.int8)
                    if e == 0:
                        err = wq.float() * rs - w
                        rel = float(err.pow(2).mean().sqrt() / w.pow(2).mean().sqrt().clamp_min(1e-12))
                        worst_rel = max(worst_rel, rel)
                    q[e].copy_(wq, non_blocking=True)
                    sc[e].copy_(rs.to(dtype), non_blocking=True)
            del experts._parameters[attr]
            setattr(experts, attr, QuantExperts(q, sc, dtype))
        if (i + 1) % 6 == 0 or i == len(parts.text.layers) - 1:
            log.info("quantized HF experts up to layer %d to int8 on %s (worst rel rms %.4f)", i, device, worst_rel)
    return worst_rel


def expert_digest(parts: Parts) -> str:
    h = hashlib.sha256()
    for layer in parts.text.layers:
        for t in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj):
            if isinstance(t, QuantExperts):
                h.update(t.q[0].detach().cpu().numpy().tobytes()[:1 << 14])
                # Sum one expert at a time: a whole-tensor int64 sum needs ~5 GiB and ran out of GPU memory at job end.
                total = sum(int(t.q[i].sum(dtype=torch.int64)) for i in range(t.q.shape[0]))
                h.update(str(total).encode())
                continue
            h.update(t.detach().float().cpu().numpy().tobytes()[:1 << 14])
    return h.hexdigest()[:16]


def student_expert_gguf_index(loc: int, hot_row: list[int], reordered: bool) -> int:
    """Published hot-40 GGUFs already store hot experts in positions ``0 .. n_hot-1``."""
    return int(loc) if reordered else int(hot_row[loc])


def import_gguf(llama_cpp_dir: str):
    sys.path.insert(0, str(Path(llama_cpp_dir) / "gguf-py"))
    import gguf  # noqa: E402
    return gguf


def _dequant_array(data, qtype) -> np.ndarray:
    from gguf.quants import dequantize
    arr = np.ascontiguousarray(np.asarray(data))
    return np.ascontiguousarray(dequantize(arr, qtype).astype(np.float32))


def load_student_qat_from_gguf(parts: Parts, hot_experts: list[list[int]], gguf_path: str, args) -> None:
    """Hot expert slices + attention / lm_head QAT bases. Teacher HF weights are not written."""
    gguf = import_gguf(args.llama_cpp_dir)
    by_name = {t.name: t for t in gguf.GGUFReader(gguf_path).tensors}
    n_hot = len(hot_experts[0])
    n_hot_loaded = 0
    n_dense = 0
    for i, layer in enumerate(parts.text.layers):
        exp = layer.mlp.experts
        for stem, attr in (("ffn_gate_up_exps", "student_hot_gu"), ("ffn_down_exps", "student_hot_dn")):
            t = by_name[f"blk.{i}.{stem}.weight"]
            scale_t = by_name.get(f"blk.{i}.{stem}.scale")
            escale = np.asarray(scale_t.data, dtype=np.float32) if scale_t is not None else None
            slices = []
            for loc in range(n_hot):
                idx = student_expert_gguf_index(loc, hot_experts[i], args.gguf_experts_reordered)
                w = _dequant_array(t.data[idx], t.tensor_type)
                if escale is not None:
                    w = w * np.asarray(escale[idx], dtype=np.float32)
                slices.append(w)
            setattr(exp, attr, stack_row_int8(slices, args.device))
            n_hot_loaded += 1
        dev = next(layer.parameters()).device
        for suffix, stem in LORA_TARGETS.items():
            try:
                module = layer.get_submodule(suffix)
            except AttributeError:
                continue
            if not isinstance(module, LoRALinear):
                continue
            gname = f"blk.{i}.{stem}.weight"
            if gname not in by_name:
                continue
            t = by_name[gname]
            w = _dequant_array(t.data, t.tensor_type)
            if tuple(w.shape) != tuple(module.base.weight.shape):
                raise ValueError(f"{gname}: GGUF {w.shape} vs linear {tuple(module.base.weight.shape)}")
            # Keep the f32 GGUF value until run3 is subtracted, then drop it.
            module._gguf_f32 = torch.from_numpy(w.copy())
            module.set_dense_base(module._gguf_f32.to(device=dev))
            n_dense += 1
    head = parts.head_owner.lm_head
    if isinstance(head, LoRALinear) and "output.weight" in by_name:
        t = by_name["output.weight"]
        w = _dequant_array(t.data, t.tensor_type)[: head.base.out_features]
        if w.shape[1] != head.base.in_features:
            raise ValueError(f"output.weight GGUF {w.shape} vs lm_head in={head.base.in_features}")
        q, scale = row_int8_np(w)
        dev = head.lora_A.device
        head.set_int8_base(torch.from_numpy(q).to(dev), torch.from_numpy(scale).to(dev))
        n_dense += 1
    log.info(
        "student QAT base: %d hot expert stacks, %d dense tensors (experts reordered=%s)",
        n_hot_loaded, n_dense, args.gguf_experts_reordered,
    )


def _lora_pairs(trainable: dict) -> dict[str, dict[str, torch.Tensor]]:
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in trainable.items():
        if key.endswith(".lora_A"):
            pairs.setdefault(key[: -len(".lora_A")], {})["A"] = value
        elif key.endswith(".lora_B"):
            pairs.setdefault(key[: -len(".lora_B")], {})["B"] = value
    return pairs


def _meta_scale(meta: dict, alpha_key: str, rank_key: str, default: float = 1.0) -> float:
    if alpha_key in meta and rank_key in meta and float(meta[rank_key]) != 0.0:
        return float(meta[alpha_key]) / float(meta[rank_key])
    return default


def gguf_includes_run3_dense(args, blob: dict) -> bool:
    """run3-style checkpoints have no ``hot_experts``. The phone GGUF already contains that dense delta."""
    if not args.student_from_gguf or "hot_experts" in blob:
        return False
    if args.gguf_includes_init_dense is None:
        return True
    return bool(args.gguf_includes_init_dense)


def apply_run3_init(parts: Parts, blob: dict, args) -> dict:
    """Load attention LoRAs, convert router LoRAs to a full delta, and remove run3 from the QAT dense base.

    ``student_base = (W_gguf - B @ A * run3_scale).to(bf16)`` so step 0 reconstructs ``W_gguf`` and the
    later merge onto clean HF BF16 does not apply run3 twice. Router LoRAs become ``student_weight_delta``.
    """
    meta = blob.get("meta") or {}
    run3_scale = _meta_scale(meta, "lora_alpha", "lora_rank", 1.0)
    router_scale = _meta_scale(meta, "router_alpha", "router_rank", 1.0)
    pairs = _lora_pairs(blob["trainable"])
    mod_of = {module: name for name, module in parts.full.named_modules()}
    n_attn = 0
    max_diff = 0.0
    with torch.no_grad():
        for module in list(mod_of):
            if not isinstance(module, LoRALinear) or getattr(module, "is_loop_gate", False):
                continue
            full_name = mod_of[module]
            if full_name == "lm_head" or full_name.endswith(".lm_head"):
                continue
            pair = pairs.get(full_name)
            if not pair or "A" not in pair or "B" not in pair:
                continue
            A = pair["A"].detach().float()
            B = pair["B"].detach().float()
            if tuple(A.shape) != tuple(module.lora_A.shape) or tuple(B.shape) != tuple(module.lora_B.shape):
                raise ValueError(f"{full_name}: run3 LoRA {tuple(A.shape)}/{tuple(B.shape)} vs student {tuple(module.lora_A.shape)}/{tuple(module.lora_B.shape)}")
            # student_scale * B_loaded @ A == run3_scale * B @ A. When the student scale is 1 this is a copy.
            module.lora_A.copy_(A.to(device=module.lora_A.device))
            module.lora_B.copy_((B * (run3_scale / module.scale)).to(device=module.lora_B.device))
            if module.student_kind == "dense" and hasattr(module, "_gguf_f32"):
                delta = (B @ A) * run3_scale
                w_gguf_cpu = module._gguf_f32.detach().float().cpu()
                base = (w_gguf_cpu - delta.cpu()).to(device=module.student_base.device, dtype=torch.bfloat16)
                module.student_base.copy_(base)
                eff = (module.lora_B.float() @ module.lora_A.float()) * module.scale
                recon = module.student_base.float() + eff
                max_diff = max(max_diff, float((recon - w_gguf_cpu.to(recon.device)).abs().max()))
            n_attn += 1
        n_rtr = 0
        for router in routers(parts):
            rname = mod_of[router]
            pair = pairs.get(rname)
            if not pair or "A" not in pair or "B" not in pair:
                continue
            A = pair["A"].detach().float()
            B = pair["B"].detach().float()
            delta = (B @ A) * router_scale
            if tuple(delta.shape) != tuple(router.student_weight_delta.shape):
                raise ValueError(f"{rname}: router delta {tuple(delta.shape)} vs {tuple(router.student_weight_delta.shape)}")
            router.student_weight_delta.copy_(delta.to(device=router.student_weight_delta.device))
            n_rtr += 1
        for module in mod_of:
            if isinstance(module, LoRALinear) and hasattr(module, "_gguf_f32"):
                del module._gguf_f32
    log.info(
        "loaded %d attention LoRAs and converted %d router LoRAs (run3 dense scale %.4f, router scale %.4f, recon max|diff|=%.3g)",
        n_attn, n_rtr, run3_scale, router_scale, max_diff,
    )
    return {"recon": max_diff, "n_attn": n_attn, "n_rtr": n_rtr}


def copy_matching_trainable(parts: Parts, trainable: dict, blob: dict) -> None:
    with torch.no_grad():
        for key, value in blob.get("trainable", {}).items():
            if key in trainable and tuple(trainable[key].shape) == tuple(value.shape):
                trainable[key].copy_(value.to(device=trainable[key].device, dtype=trainable[key].dtype))
        for i, router in enumerate(routers(parts)):
            bk = f"blk.{i}.student_bias_delta"
            saved = blob.get("bias_deltas", {}).get(bk)
            if saved is not None and tuple(saved.shape) == tuple(router.student_bias_delta.shape):
                router.student_bias_delta.copy_(saved.to(router.student_bias_delta.device))


def _resolve_input_path(path_or_uri: str | None, tag: str) -> str | None:
    if not path_or_uri or str(path_or_uri).startswith("hf:") or not str(path_or_uri).startswith("s3://"):
        return path_or_uri
    uri = str(path_or_uri)
    suffix = Path(uri.split("?", 1)[0]).suffix or ".bin"
    digest = hashlib.sha256(uri.encode()).hexdigest()[:12]
    dst = Path("/tmp") / f"inkling_{tag}_{digest}{suffix}"
    if not dst.is_file():
        region = os.environ.get("AWS_REGION", "us-east-1")
        cmd = ["aws", "s3", "cp", uri, str(dst), "--region", region, "--only-show-errors"]
        log.info("downloading %s -> %s", uri, dst)
        rc = subprocess.call(cmd)
        if rc != 0 or not dst.is_file():
            raise RuntimeError(f"failed to download {uri} to {dst} (exit {rc})")
    return str(dst)


def resolve_warm_start_expect_kl(warm_start_path: str, blob: dict, cli_expect_kl: float | None) -> tuple[float, str]:
    if cli_expect_kl is not None:
        return float(cli_expect_kl), "cli"
    for container_name in ("state", "meta"):
        val = (blob.get(container_name) or {}).get("last_eval_kl")
        if val is not None:
            return float(val), f"ckpt.{container_name}.last_eval_kl"
    eval_jsonl = Path(warm_start_path).parent / "eval.jsonl"
    if eval_jsonl.is_file():
        last_kl = None
        for line in eval_jsonl.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "eval_kl" in rec:
                last_kl = float(rec["eval_kl"])
        if last_kl is not None:
            return last_kl, str(eval_jsonl)
    raise RuntimeError(
        f"--warm-start-from {warm_start_path} requires --warm-start-expect-kl "
        "(no sibling eval.jsonl or ckpt last_eval_kl found for the step-0 reconstruction self-check)"
    )


def apply_warm_start(parts: Parts, trainable: dict, hot_experts: list[list[int]], blob: dict, args) -> dict:
    """Load v2 WSD weights (trainable + bias_deltas) onto an already run3-subtracted student base.

    Strictly validates ``hot_experts``, all trainable keys/shapes, and all router bias deltas.
    Leaves optimizer, LR schedule, and step counter at 0 so ``--max-steps N`` trains N new steps.
    """
    if "hot_experts" not in blob:
        raise ValueError("--warm-start-from expects a v2 working-set checkpoint containing 'hot_experts'")
    if blob["hot_experts"] != hot_experts:
        raise ValueError("warm-start checkpoint hot_experts differs from --hot-plan")
    if args.student_from_gguf and args.gguf_includes_init_dense is not False:
        leftover = any(isinstance(m, LoRALinear) and hasattr(m, "_gguf_f32") for m in parts.full.modules())
        if leftover:
            raise RuntimeError(
                "warm-start refused: GGUF dense base was not run3-subtracted before loading v2 weights "
                "(pass the run3 checkpoint via --init-from)"
            )
    ckpt_trainable = blob.get("trainable")
    if not isinstance(ckpt_trainable, dict) or not ckpt_trainable:
        raise ValueError("warm-start checkpoint has no 'trainable' dict")
    missing = sorted(set(trainable) - set(ckpt_trainable))
    extra = sorted(set(ckpt_trainable) - set(trainable))
    expected_loop_keys = sorted(k for k in trainable if _is_loop_gate_param_name(k))
    missing_loop_keys = [k for k in missing if _is_loop_gate_param_name(k)]
    missing_non_loop = [k for k in missing if not _is_loop_gate_param_name(k)]
    zero_init_loop_gates = False
    if missing_non_loop or extra:
        raise ValueError(
            f"warm-start trainable key mismatch: missing={len(missing)} (first={missing[:3]}), "
            f"extra={len(extra)} (first={extra[:3]})"
        )
    if missing_loop_keys:
        if len(missing_loop_keys) != len(expected_loop_keys):
            raise ValueError(
                f"warm-start checkpoint has partial loop-gate keys: missing {len(missing_loop_keys)}/{len(expected_loop_keys)} "
                f"(first={missing_loop_keys[:3]})"
            )
        zero_init_loop_gates = True
    meta = blob.get("meta") or {}
    cur_lora_scale = args.lora_alpha / args.lora_rank
    ckpt_lora_scale = _meta_scale(meta, "lora_alpha", "lora_rank", cur_lora_scale)
    lora_b_mult = ckpt_lora_scale / cur_lora_scale
    cur_exp_scale = (args.expert_lora_alpha / args.expert_lora_rank) if args.expert_lora_rank > 0 else 1.0
    ckpt_exp_scale = _meta_scale(meta, "expert_lora_alpha", "expert_lora_rank", cur_exp_scale)
    exp_b_mult = ckpt_exp_scale / cur_exp_scale
    lg_rank = int(getattr(args, "loop_gate_lora_rank", 16))
    lg_alpha = float(getattr(args, "loop_gate_lora_alpha", 16.0))
    cur_lg_scale = (lg_alpha / lg_rank) if lg_rank > 0 else 1.0
    ckpt_lg_scale = _meta_scale(meta, "loop_gate_lora_alpha", "loop_gate_lora_rank", cur_lg_scale)
    lg_b_mult = ckpt_lg_scale / cur_lg_scale

    ckpt_bias = blob.get("bias_deltas") or {}
    with torch.no_grad():
        for key, param in trainable.items():
            if zero_init_loop_gates and _is_loop_gate_param_name(key):
                if key.endswith(".lora_B") or _is_loop_msg_query_delta_name(key):
                    param.zero_()
                continue
            val = ckpt_trainable[key]
            if tuple(param.shape) != tuple(val.shape):
                raise ValueError(f"warm-start shape mismatch {key}: ckpt {tuple(val.shape)} vs model {tuple(param.shape)}")
            if _is_loop_gate_lora_name(key) and key.endswith(".lora_B") and lg_b_mult != 1.0:
                param.copy_((val.float() * lg_b_mult).to(device=param.device, dtype=param.dtype))
            elif (not _is_loop_gate_lora_name(key)) and key.endswith(".lora_B") and lora_b_mult != 1.0:
                param.copy_((val.float() * lora_b_mult).to(device=param.device, dtype=param.dtype))
            elif (key.endswith(".gu_lora_B") or key.endswith(".dn_lora_B")) and exp_b_mult != 1.0:
                param.copy_((val.float() * exp_b_mult).to(device=param.device, dtype=param.dtype))
            else:
                param.copy_(val.to(device=param.device, dtype=param.dtype))
        for i, router in enumerate(routers(parts)):
            bk = f"blk.{i}.student_bias_delta"
            if bk not in ckpt_bias:
                raise ValueError(f"warm-start checkpoint missing {bk}")
            saved = ckpt_bias[bk]
            if tuple(saved.shape) != tuple(router.student_bias_delta.shape):
                raise ValueError(
                    f"warm-start bias shape mismatch {bk}: ckpt {tuple(saved.shape)} vs model {tuple(router.student_bias_delta.shape)}"
                )
            router.student_bias_delta.copy_(saved.to(device=router.student_bias_delta.device, dtype=router.student_bias_delta.dtype))

    src_step = int((blob.get("state") or {}).get("step", -1))
    if zero_init_loop_gates:
        log.info(
            "warm-start checkpoint has no loop-gate weights (%d params); initialized loop controllers to zero delta",
            len(missing_loop_keys),
        )
    log.info(
        "warm-started student from v2 ckpt (source step=%d, %d trainable tensors, %d bias deltas, "
        "lora_scale_mult=%.4f, exp_scale_mult=%.4f, lg_scale_mult=%.4f; step counter & LR schedule reset to 0)",
        src_step, len(trainable), len(routers(parts)), lora_b_mult, exp_b_mult, lg_b_mult,
    )
    return {
        "source_step": src_step,
        "n_trainable": len(trainable),
        "n_bias": len(routers(parts)),
        "zero_init_loop_gates": zero_init_loop_gates,
        "n_loop_gate_zero_init": len(missing_loop_keys),
    }


def verify_warm_start_eval(ev0: dict, expected_kl: float, tol: float, source: str) -> None:
    got = float(ev0["eval_kl"])
    diff = abs(got - expected_kl)
    log.info(
        "CHECK warm-start step-0 eval_kl=%.4f vs expected=%.4f (from %s, |diff|=%.4f, tol=%.4f)",
        got, expected_kl, source, diff, tol,
    )
    if (not math.isfinite(got)) or diff > tol:
        raise RuntimeError(
            f"Warm-start reconstruction self-check FAILED before any optimizer step: "
            f"step-0 eval_kl={got:.4f} vs expected={expected_kl:.4f} (from {source}, |diff|={diff:.4f} > tol={tol:.4f}). "
            "Refusing to train on a mismatched student."
        )


def zero_warm_start_cold_bias(parts: Parts) -> dict[str, float]:
    """Zero inherited cold-expert student_bias_delta (~hot_mask); teacher bias and hot balance stay untouched."""
    before_means, before_mins = [], []
    n_zeroed = 0
    with torch.no_grad():
        for r in routers(parts):
            cold = r.student_bias_delta[~r.hot_mask]
            if cold.numel() > 0:
                before_means.append(float(cold.mean().item()))
                before_mins.append(float(cold.min().item()))
                n_zeroed += int(cold.numel())
                r.student_bias_delta[~r.hot_mask] = 0.0
    mean_before = sum(before_means) / max(len(before_means), 1)
    min_before = min(before_mins) if before_mins else 0.0
    log.info(
        "zeroed warm-start cold exp_probs_b bias on %d cold slots across %d layers "
        "(cold_bias mean %.4f -> 0.0000, min %.4f -> 0.0000)",
        n_zeroed, len(routers(parts)), mean_before, min_before,
    )
    return {
        "cold_bias_zeroed_slots": float(n_zeroed),
        "cold_bias_mean_before": round(mean_before, 4),
        "cold_bias_min_before": round(min_before, 4),
    }


# ---------------------------------------------------------------------------------- forward + loss


class MultiLayerRecorder:
    def __init__(self, layers: nn.ModuleList, tap_indices: list[int]):
        self.tap_indices = [i for i in tap_indices if 0 <= i < len(layers)]
        self.values: dict[int, torch.Tensor] = {}
        self.active = False
        self.handles = []
        for idx in self.tap_indices:
            self.handles.append(layers[idx].register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, idx: int):
        def _hook(module, inputs, output):
            if self.active:
                self.values[idx] = output[0] if isinstance(output, tuple) else output
        return _hook

    def pop(self) -> dict[int, torch.Tensor]:
        out = dict(self.values)
        self.values.clear()
        return out


def chunked_kl_ce(parts, s_h, t_h, chunk, temp, with_reverse=False, targets=None):
    def one(s_part, t_part, tgt_part):
        with torch.no_grad():
            t_logp = F.log_softmax(head_logits(parts, t_part, use_lora=False) / temp, dim=-1)
        s_logits = head_logits(parts, s_part, use_lora=True)
        s_logp_t = F.log_softmax(s_logits / temp, dim=-1)
        forward = (t_logp.exp() * (t_logp - s_logp_t)).sum() * (temp * temp)
        reverse = ((s_logp_t.exp() * (s_logp_t - t_logp)).sum() * (temp * temp)) if with_reverse else forward.new_zeros(())
        if tgt_part is not None:
            s_logp1 = s_logp_t if temp == 1.0 else F.log_softmax(s_logits, dim=-1)
            ce = F.nll_loss(s_logp1, tgt_part, ignore_index=-100, reduction="sum")
        else:
            ce = forward.new_zeros(())
        return torch.stack([forward, reverse, ce])

    total = s_h.new_zeros((3,), dtype=torch.float32)
    n_tok = s_h.shape[0]
    n_ce = int((targets != -100).sum().item()) if targets is not None else 0
    for start in range(0, n_tok, chunk):
        s_part = s_h[start:start + chunk]
        t_part = t_h[start:start + chunk]
        tgt_part = targets[start:start + chunk] if targets is not None else None
        if tgt_part is not None:
            total = total + checkpoint(one, s_part, t_part, tgt_part, use_reentrant=False)
        else:
            total = total + checkpoint(lambda a, b: one(a, b, None), s_part, t_part, use_reentrant=False)
    fwd = total[0] / max(n_tok, 1)
    rev = total[1] / max(n_tok, 1)
    ce = total[2] / max(n_ce, 1) if n_ce > 0 else total[2] * 0.0
    return fwd, rev, ce


def chunked_ce(parts, s_h: torch.Tensor, targets: torch.Tensor, chunk: int) -> torch.Tensor:
    def one(s_part, tgt_part):
        s_logp = F.log_softmax(head_logits(parts, s_part, use_lora=True), dim=-1)
        return F.nll_loss(s_logp, tgt_part, ignore_index=-100, reduction="sum")

    total = s_h.new_zeros((), dtype=torch.float32)
    n_tok = s_h.shape[0]
    n_ce = int((targets != -100).sum().item())
    for start in range(0, n_tok, chunk):
        s_part = s_h[start:start + chunk]
        tgt_part = targets[start:start + chunk]
        total = total + checkpoint(one, s_part, tgt_part, use_reentrant=False)
    return total / max(n_ce, 1) if n_ce > 0 else total * 0.0


@dataclass(frozen=True)
class RolloutBatch:
    s_ids: torch.Tensor
    s_attn: torch.Tensor
    s_mask: torch.Tensor
    s_targets: torch.Tensor
    t_ids: torch.Tensor
    t_attn: torch.Tensor
    t_mask: torch.Tensor
    has_gold_ce: bool
    kl_off: bool = False


def teacher_forward(parts, ids, args, recorder, attention_mask=None):
    recorder.values.clear()
    recorder.active = True
    try:
        with torch.no_grad(), shape(parts, args.teacher_passes, args.teacher_topk, lora=False):
            out = parts.text(input_ids=ids, attention_mask=attention_mask, use_cache=False)
            taps = {k: v.detach() for k, v in recorder.pop().items()}
    finally:
        recorder.active = False
    return out.last_hidden_state.detach(), taps


def _layer_mse_allowed_layers(parts: Parts, student_passes: int, teacher_passes: int) -> set[int] | None:
    if int(student_passes) == 1 and int(teacher_passes) > 1:
        return {i for i in range(len(parts.text.layers)) if i < parts.loop_start or i >= parts.loop_end}
    return None


def layer_mse_loss(s_taps, t_taps, s_mask=None, t_mask=None, allowed_layers=None):
    terms = []
    for k in sorted(t_taps):
        if k not in s_taps:
            continue
        if allowed_layers is not None and k not in allowed_layers:
            continue
        sh = s_taps[k][s_mask].float() if s_mask is not None else s_taps[k].float()
        th = t_taps[k][t_mask].float() if t_mask is not None else t_taps[k].float()
        diff = (sh - th).pow(2).sum(-1)
        rel = (diff / th.pow(2).sum(-1).clamp_min(1e-6)).mean()
        terms.append(rel)
    if not terms:
        return None
    return sum(terms) / len(terms)


def pop_cold_loss(parts: Parts):
    terms = []
    for r in routers(parts):
        if r._last_flat is not None:
            flat = r._last_flat.float()
            r._last_flat = None
            logits = F.linear(flat, r.weight.float() + r.student_weight_delta)
            scores = r.score_fn(logits)
            cold_mass = (scores * r.cold_mask_f).sum(dim=-1)
            tot_mass = scores.sum(dim=-1).clamp_min(1e-6)
            terms.append((cold_mass / tot_mass).mean())
    if not terms:
        return None
    return sum(terms) / len(terms)


def distill_loss(parts, batch, args, recorder, cold_w: float, student_passes: int | None = None):
    collect_cold = cold_w > 0.0
    sim_active = _has_sim_cecar(parts)
    eff_passes = int(args.student_passes if student_passes is None else student_passes)
    # Opt-in: without the flag every tapped layer contributes, as in v2 and Phase 1 (reproducibility).
    skip_loop_1p = bool(getattr(args, "layer_mse_skip_loop_1p", False))
    allowed_mse = _layer_mse_allowed_layers(parts, eff_passes, args.teacher_passes) if skip_loop_1p else None
    if isinstance(batch, RolloutBatch) and batch.kl_off:
        LoRAState.track_load = True
        LoRAState.collect_cold_loss = collect_cold
        try:
            with _student_passes_context(parts, eff_passes):
                s_last = parts.text(input_ids=batch.s_ids, attention_mask=batch.s_attn, use_cache=False).last_hidden_state
            closs = pop_cold_loss(parts) if collect_cold else None
        finally:
            LoRAState.track_load = False
            LoRAState.collect_cold_loss = False
        s_h = s_last[batch.s_mask]
        tgts = batch.s_targets[batch.s_mask]
        ce = chunked_ce(parts, s_h, tgts, args.logit_chunk)
        loss = ce
        stats = {"chat_ce": float(ce.detach())}
        if closs is not None:
            loss = loss + cold_w * closs
            stats["cold_mass"] = float(closs.detach())
        if sim_active:
            stats["sim_cecar"] = 1.0 if LoRAState.sim_cecar else 0.0
            if getattr(args, "sim_cecar_mix", None):
                stats["sim_cecar_scale"] = float(LoRAState.sim_cecar_scale) if LoRAState.sim_cecar else 0.0
        return loss, stats
    if isinstance(batch, RolloutBatch):
        t_last, t_taps = teacher_forward(parts, batch.t_ids, args, recorder, attention_mask=batch.t_attn)
        recorder.values.clear()
        recorder.active = True
        LoRAState.track_load = True
        LoRAState.collect_cold_loss = collect_cold
        try:
            with _student_passes_context(parts, eff_passes):
                s_last = parts.text(input_ids=batch.s_ids, attention_mask=batch.s_attn, use_cache=False).last_hidden_state
            s_taps = recorder.pop()
            closs = pop_cold_loss(parts) if collect_cold else None
        finally:
            recorder.active = False
            LoRAState.track_load = False
            LoRAState.collect_cold_loss = False
        s_h, t_h = s_last[batch.s_mask], t_last[batch.t_mask]
        tgts = batch.s_targets[batch.s_mask] if (batch.has_gold_ce and args.sft_ce > 0) else None
        kl, rev, ce = chunked_kl_ce(
            parts, s_h, t_h, args.logit_chunk, args.kl_temp,
            with_reverse=(args.rollout_reverse_kl > 0), targets=tgts,
        )
        loss = args.rollout_forward_kl * kl + args.rollout_reverse_kl * rev
        stats = {"ro_kl": float(kl.detach()), "ro_rev_kl": float(rev.detach())}
        if tgts is not None:
            loss = loss + args.sft_ce * ce
            stats["sft_ce"] = float(ce.detach())
        if args.layer_mse > 0:
            lmse = layer_mse_loss(s_taps, t_taps, batch.s_mask, batch.t_mask, allowed_layers=allowed_mse)
            if lmse is not None:
                loss = loss + args.layer_mse * lmse
                stats["layer_mse"] = float(lmse.detach())
        if closs is not None:
            loss = loss + cold_w * closs
            stats["cold_mass"] = float(closs.detach())
        if sim_active:
            stats["sim_cecar"] = 1.0 if LoRAState.sim_cecar else 0.0
            if getattr(args, "sim_cecar_mix", None):
                stats["sim_cecar_scale"] = float(LoRAState.sim_cecar_scale) if LoRAState.sim_cecar else 0.0
        return loss, stats

    t_last, t_taps = teacher_forward(parts, batch, args, recorder)
    recorder.values.clear()
    recorder.active = True
    LoRAState.track_load = True
    LoRAState.collect_cold_loss = collect_cold
    try:
        with _student_passes_context(parts, eff_passes):
            s_last = parts.text(input_ids=batch, use_cache=False).last_hidden_state
        s_taps = recorder.pop()
        closs = pop_cold_loss(parts) if collect_cold else None
    finally:
        recorder.active = False
        LoRAState.track_load = False
        LoRAState.collect_cold_loss = False
    hdim = s_last.shape[-1]
    kl, rev, _ = chunked_kl_ce(
        parts, s_last.reshape(-1, hdim), t_last.reshape(-1, hdim),
        args.logit_chunk, args.kl_temp, with_reverse=(args.reverse_kl > 0), targets=None,
    )
    loss = kl + (args.reverse_kl * rev if args.reverse_kl > 0 else 0.0)
    stats = {"kl": float(kl.detach())}
    if args.reverse_kl > 0:
        stats["rev_kl"] = float(rev.detach())
    if args.layer_mse > 0:
        lmse = layer_mse_loss(s_taps, t_taps, allowed_layers=allowed_mse)
        if lmse is not None:
            loss = loss + args.layer_mse * lmse
            stats["layer_mse"] = float(lmse.detach())
    if closs is not None:
        loss = loss + cold_w * closs
        stats["cold_mass"] = float(closs.detach())
    if sim_active:
        stats["sim_cecar"] = 1.0 if LoRAState.sim_cecar else 0.0
        if getattr(args, "sim_cecar_mix", None):
            stats["sim_cecar_scale"] = float(LoRAState.sim_cecar_scale) if LoRAState.sim_cecar else 0.0
    return loss, stats


@torch.no_grad()
def _kl_batch(parts, s_h, t_h, args) -> float:
    kl, _, _ = chunked_kl_ce(parts, s_h, t_h, args.logit_chunk, 1.0)
    return float(kl)


def _eval_load_summary(cold_acc: list[float], tok_acc: list[int], visits: int, topk: int) -> tuple[float, float]:
    tot_tok = float(sum(tok_acc))
    mean_frac = (sum(cold_acc) / tot_tok) if tot_tok > 0.0 else 0.0
    return round(100.0 * mean_frac, 2), round(mean_frac * visits * topk, 2)


@torch.no_grad()
def evaluate(parts, packed_eval, ro_eval, args, recorder, tool_if_eval=None) -> dict:
    was_training = parts.full.training
    parts.full.eval()
    eval_passes = _eval_pass_list(args)
    rtrs = routers(parts)
    do_sim = _has_sim_cecar(parts)
    mix = parse_sim_cecar_mix(getattr(args, "sim_cecar_mix", None)) if do_sim else None
    if do_sim:
        if mix is not None:
            mix_scales = [sc for sc, _p in mix]
            pos_scales = sorted({sc for sc in mix_scales if sc > 0.0})
        else:
            mix_scales = []
            pos_scales = [1.0]
    else:
        mix_scales = []
        pos_scales = []

    kls = {p: [] for p in eval_passes}
    lmses = {p: [] for p in eval_passes}
    ro_kls = {p: [] for p in eval_passes}
    tool_kls = {p: [] for p in eval_passes}
    sim_kls = {p: {sc: [] for sc in pos_scales} for p in eval_passes}
    sim_ro_kls = {p: {sc: [] for sc in pos_scales} for p in eval_passes}
    sim_tool_kls = {p: {sc: [] for sc in pos_scales} for p in eval_passes}
    base_cold = {p: [0.0] * len(rtrs) for p in eval_passes}
    base_unpinned = {p: [0.0] * len(rtrs) for p in eval_passes}
    base_toks = {p: [0] * len(rtrs) for p in eval_passes}
    sim_cold = {p: {sc: [0.0] * len(rtrs) for sc in pos_scales} for p in eval_passes}
    sim_unpinned = {p: {sc: [0.0] * len(rtrs) for sc in pos_scales} for p in eval_passes}
    sim_toks = {p: {sc: [0] * len(rtrs) for sc in pos_scales} for p in eval_passes}
    eval_gens = {p: {sc: torch.Generator().manual_seed(args.seed + 999) for sc in pos_scales} for p in eval_passes}
    skip_loop_1p = bool(getattr(args, "layer_mse_skip_loop_1p", False))
    allowed_mse = {
        p: (_layer_mse_allowed_layers(parts, p, args.teacher_passes) if skip_loop_1p else None) for p in eval_passes
    }

    def _drain(cold_acc: list[float], tok_acc: list[int], unpinned_acc: list[float] | None = None) -> None:
        for idx, r in enumerate(rtrs):
            if r._load_tokens > 0:
                cold_acc[idx] += float(r._load_accum[~r.hot_mask].sum().item())
                if unpinned_acc is not None:
                    unp_mask = (~r._sim_pin_mask_cpu).to(r._load_accum.device)
                    unpinned_acc[idx] += float(r._load_accum[unp_mask].sum().item())
                tok_acc[idx] += int(r._load_tokens * r.top_k)
            r._load_accum.zero_()
            r._load_tokens = 0

    for r in rtrs:
        r._load_accum.zero_()
        r._load_tokens = 0
    try:
        for ids in packed_eval:
            t_last, t_taps = teacher_forward(parts, ids, args, recorder)
            for p in eval_passes:
                recorder.values.clear()
                recorder.active = True
                try:
                    with shape(parts, p, args.student_topk, lora=True, track_load=True, sim_cecar=False):
                        s_last = parts.text(input_ids=ids, use_cache=False).last_hidden_state
                        s_taps = recorder.pop()
                        hdim = s_last.shape[-1]
                        kls[p].append(_kl_batch(parts, s_last.reshape(-1, hdim), t_last.reshape(-1, hdim), args))
                        lm = layer_mse_loss(s_taps, t_taps, allowed_layers=allowed_mse[p])
                        if lm is not None:
                            lmses[p].append(float(lm))
                finally:
                    recorder.active = False
                _drain(base_cold[p], base_toks[p], base_unpinned[p] if do_sim else None)
                if do_sim:
                    for sc in pos_scales:
                        _prepare_sim_cecar(parts, args.sim_cecar_cold_keep, eval_gens[p][sc])
                        with shape(
                            parts, p, args.student_topk,
                            lora=True, track_load=True, sim_cecar=True, sim_cecar_scale=sc,
                        ):
                            s_sim = parts.text(input_ids=ids, use_cache=False).last_hidden_state
                            hdim = s_sim.shape[-1]
                            sim_kls[p][sc].append(_kl_batch(parts, s_sim.reshape(-1, hdim), t_last.reshape(-1, hdim), args))
                        _drain(sim_cold[p][sc], sim_toks[p][sc], sim_unpinned[p][sc])
        for rb in ro_eval:
            t_last, _ = teacher_forward(parts, rb.t_ids, args, recorder, attention_mask=rb.t_attn)
            for p in eval_passes:
                with shape(parts, p, args.student_topk, lora=True, track_load=True, sim_cecar=False):
                    s_last = parts.text(input_ids=rb.s_ids, attention_mask=rb.s_attn, use_cache=False).last_hidden_state
                    ro_kls[p].append(_kl_batch(parts, s_last[rb.s_mask], t_last[rb.t_mask], args))
                _drain(base_cold[p], base_toks[p], base_unpinned[p] if do_sim else None)
                if do_sim:
                    for sc in pos_scales:
                        _prepare_sim_cecar(parts, args.sim_cecar_cold_keep, eval_gens[p][sc])
                        with shape(
                            parts, p, args.student_topk,
                            lora=True, track_load=True, sim_cecar=True, sim_cecar_scale=sc,
                        ):
                            s_sim = parts.text(input_ids=rb.s_ids, attention_mask=rb.s_attn, use_cache=False).last_hidden_state
                            sim_ro_kls[p][sc].append(_kl_batch(parts, s_sim[rb.s_mask], t_last[rb.t_mask], args))
                        _drain(sim_cold[p][sc], sim_toks[p][sc], sim_unpinned[p][sc])
        for rb in tool_if_eval or []:
            t_last, _ = teacher_forward(parts, rb.t_ids, args, recorder, attention_mask=rb.t_attn)
            for p in eval_passes:
                with shape(parts, p, args.student_topk, lora=True, track_load=True, sim_cecar=False):
                    s_last = parts.text(input_ids=rb.s_ids, attention_mask=rb.s_attn, use_cache=False).last_hidden_state
                    tool_kls[p].append(_kl_batch(parts, s_last[rb.s_mask], t_last[rb.t_mask], args))
                _drain(base_cold[p], base_toks[p], base_unpinned[p] if do_sim else None)
                if do_sim:
                    for sc in pos_scales:
                        _prepare_sim_cecar(parts, args.sim_cecar_cold_keep, eval_gens[p][sc])
                        with shape(
                            parts, p, args.student_topk,
                            lora=True, track_load=True, sim_cecar=True, sim_cecar_scale=sc,
                        ):
                            s_sim = parts.text(input_ids=rb.s_ids, attention_mask=rb.s_attn, use_cache=False).last_hidden_state
                            sim_tool_kls[p][sc].append(_kl_batch(parts, s_sim[rb.s_mask], t_last[rb.t_mask], args))
                        _drain(sim_cold[p][sc], sim_toks[p][sc], sim_unpinned[p][sc])
    finally:
        parts.full.train(was_training)

    def _summarize_pass(p: int, prefix: str) -> dict[str, float]:
        visits = layer_visits_for_passes(parts, p)
        cold_pct, cold_per_tok = _eval_load_summary(base_cold[p], base_toks[p], visits, args.student_topk)
        res = {
            f"{prefix}kl": round(sum(kls[p]) / max(len(kls[p]), 1), 4),
            f"{prefix}ro_kl": round(sum(ro_kls[p]) / max(len(ro_kls[p]), 1), 4) if ro_kls[p] else 0.0,
            f"{prefix}tool_if_kl": round(sum(tool_kls[p]) / max(len(tool_kls[p]), 1), 4) if tool_kls[p] else 0.0,
            f"{prefix}layer_mse": round(sum(lmses[p]) / max(len(lmses[p]), 1), 4) if lmses[p] else 0.0,
            f"{prefix}cold_pct": cold_pct,
            f"{prefix}cold_per_tok": cold_per_tok,
        }
        if do_sim:
            unp_pct, unp_per_tok = _eval_load_summary(base_unpinned[p], base_toks[p], visits, args.student_topk)
            scale_metrics: dict[float, dict[str, float]] = {
                0.0: {
                    "kl": res[f"{prefix}kl"],
                    "ro_kl": res[f"{prefix}ro_kl"],
                    "tool_if_kl": res[f"{prefix}tool_if_kl"],
                    "cold_pct": res[f"{prefix}cold_pct"],
                    "cold_per_tok": res[f"{prefix}cold_per_tok"],
                    "unpinned_pct": unp_pct,
                    "unpinned_per_tok": unp_per_tok,
                }
            }
            for sc in pos_scales:
                sc_cold_pct, sc_cold_per_tok = _eval_load_summary(sim_cold[p][sc], sim_toks[p][sc], visits, args.student_topk)
                sc_unp_pct, sc_unp_per_tok = _eval_load_summary(sim_unpinned[p][sc], sim_toks[p][sc], visits, args.student_topk)
                scale_metrics[sc] = {
                    "kl": round(sum(sim_kls[p][sc]) / max(len(sim_kls[p][sc]), 1), 4),
                    "ro_kl": round(sum(sim_ro_kls[p][sc]) / max(len(sim_ro_kls[p][sc]), 1), 4) if sim_ro_kls[p][sc] else 0.0,
                    "tool_if_kl": round(sum(sim_tool_kls[p][sc]) / max(len(sim_tool_kls[p][sc]), 1), 4) if sim_tool_kls[p][sc] else 0.0,
                    "cold_pct": sc_cold_pct,
                    "cold_per_tok": sc_cold_per_tok,
                    "unpinned_pct": sc_unp_pct,
                    "unpinned_per_tok": sc_unp_per_tok,
                }
            primary = 1.0 if 1.0 in scale_metrics else (pos_scales[-1] if pos_scales else 0.0)
            pm = scale_metrics[primary]
            res.update({
                f"{prefix}sim_cecar_kl": pm["kl"],
                f"{prefix}sim_cecar_ro_kl": pm["ro_kl"],
                f"{prefix}sim_cecar_tool_if_kl": pm["tool_if_kl"],
                f"{prefix}sim_cecar_cold_pct": pm["cold_pct"],
                f"{prefix}sim_cecar_cold_per_tok": pm["cold_per_tok"],
                f"{prefix}sim_cecar_unpinned_pct": pm["unpinned_pct"],
                f"{prefix}sim_cecar_unpinned_per_tok": pm["unpinned_per_tok"],
            })
            if mix is not None:
                for sc in sorted(set(mix_scales) | {0.0}):
                    tag = _sim_scale_tag(sc)
                    sm = scale_metrics[sc]
                    res.update({
                        f"{prefix}sim_cecar_s{tag}_kl": sm["kl"],
                        f"{prefix}sim_cecar_s{tag}_ro_kl": sm["ro_kl"],
                        f"{prefix}sim_cecar_s{tag}_tool_if_kl": sm["tool_if_kl"],
                        f"{prefix}sim_cecar_s{tag}_cold_pct": sm["cold_pct"],
                        f"{prefix}sim_cecar_s{tag}_cold_per_tok": sm["cold_per_tok"],
                        f"{prefix}sim_cecar_s{tag}_unpinned_pct": sm["unpinned_pct"],
                        f"{prefix}sim_cecar_s{tag}_unpinned_per_tok": sm["unpinned_per_tok"],
                    })
        return res

    canonical_p = 1 if 1 in eval_passes else eval_passes[0]
    out = _summarize_pass(canonical_p, "eval_")
    if len(eval_passes) > 1:
        for p in eval_passes:
            out.update(_summarize_pass(p, f"eval_p{p}_"))
    return out


@torch.no_grad()
def evaluate_kl_matrix(
    parts,
    packed_eval,
    ro_eval,
    args,
    tool_if_eval=None,
    teacher_passes_list: tuple[int, ...] = (1, 2, 3),
    student_passes_list: tuple[int, ...] = (1, 2),
) -> dict:
    """Compute KL(teacher at 1,2,3 passes || student at 1,2 passes) on eval sequences."""
    was_training = parts.full.training
    parts.full.eval()
    do_sim = _has_sim_cecar(parts)
    t_passes = tuple(int(p) for p in teacher_passes_list)
    s_passes = tuple(int(p) for p in student_passes_list)
    splits = ("packed", "ro", "tool_if")
    acc = {sp: {(tp, sp_p): [] for tp in t_passes for sp_p in s_passes} for sp in splits}
    sim_acc = {sp: {(tp, sp_p): [] for tp in t_passes for sp_p in s_passes} for sp in splits} if do_sim else None
    sim_gens = {sp_p: torch.Generator().manual_seed(args.seed + 999) for sp_p in s_passes} if do_sim else {}

    def _run_split(split_name: str, batches, is_rollout: bool) -> None:
        for item in batches or []:
            t_hiddens: dict[int, torch.Tensor] = {}
            for tp in t_passes:
                with shape(parts, tp, args.teacher_topk, lora=False):
                    if is_rollout:
                        h = parts.text(input_ids=item.t_ids, attention_mask=item.t_attn, use_cache=False).last_hidden_state[item.t_mask]
                    else:
                        h = parts.text(input_ids=item, use_cache=False).last_hidden_state
                        h = h.reshape(-1, h.shape[-1])
                    t_hiddens[tp] = h.detach()
            for sp_p in s_passes:
                with shape(parts, sp_p, args.student_topk, lora=True, sim_cecar=False):
                    if is_rollout:
                        sh = parts.text(input_ids=item.s_ids, attention_mask=item.s_attn, use_cache=False).last_hidden_state[item.s_mask]
                    else:
                        sh = parts.text(input_ids=item, use_cache=False).last_hidden_state
                        sh = sh.reshape(-1, sh.shape[-1])
                    for tp in t_passes:
                        acc[split_name][(tp, sp_p)].append(_kl_batch(parts, sh, t_hiddens[tp], args))
                if do_sim and sim_acc is not None:
                    _prepare_sim_cecar(parts, args.sim_cecar_cold_keep, sim_gens[sp_p])
                    with shape(parts, sp_p, args.student_topk, lora=True, sim_cecar=True, sim_cecar_scale=1.0):
                        if is_rollout:
                            sh = parts.text(input_ids=item.s_ids, attention_mask=item.s_attn, use_cache=False).last_hidden_state[item.s_mask]
                        else:
                            sh = parts.text(input_ids=item, use_cache=False).last_hidden_state
                            sh = sh.reshape(-1, sh.shape[-1])
                        for tp in t_passes:
                            sim_acc[split_name][(tp, sp_p)].append(_kl_batch(parts, sh, t_hiddens[tp], args))

    try:
        _run_split("packed", packed_eval, is_rollout=False)
        _run_split("ro", ro_eval, is_rollout=True)
        _run_split("tool_if", tool_if_eval, is_rollout=True)
    finally:
        parts.full.train(was_training)

    def _pack_table(raw: dict[tuple[int, int], list[float]]) -> dict[str, float]:
        return {
            f"t{tp}_s{sp_p}": round(sum(vals) / max(len(vals), 1), 4)
            for (tp, sp_p), vals in raw.items()
            if vals
        }

    out: dict = {
        "teacher_passes": list(t_passes),
        "student_passes": list(s_passes),
        "packed": _pack_table(acc["packed"]),
    }
    if ro_eval:
        out["ro"] = _pack_table(acc["ro"])
    if tool_if_eval:
        out["tool_if"] = _pack_table(acc["tool_if"])
    if do_sim and sim_acc is not None:
        out["sim_cecar_packed"] = _pack_table(sim_acc["packed"])
        if ro_eval:
            out["sim_cecar_ro"] = _pack_table(sim_acc["ro"])
        if tool_if_eval:
            out["sim_cecar_tool_if"] = _pack_table(sim_acc["tool_if"])
    return out


def format_kl_matrix(matrix: dict) -> str:
    t_passes = matrix.get("teacher_passes", [1, 2, 3])
    s_passes = matrix.get("student_passes", [1, 2])
    lines: list[str] = []
    for split in ("packed", "ro", "tool_if", "sim_cecar_packed", "sim_cecar_ro", "sim_cecar_tool_if"):
        table = matrix.get(split)
        if not table:
            continue
        lines.append(f"KL MATRIX ({split}): KL(teacher_Tp || student_Sp)")
        header = "            " + "  ".join(f"student_{sp}p".rjust(10) for sp in s_passes)
        lines.append(header)
        for tp in t_passes:
            cells = "  ".join(f"{table.get(f't{tp}_s{sp}', float('nan')):10.4f}" for sp in s_passes)
            lines.append(f"teacher_{tp}p  {cells}")
    return "\n".join(lines)


def _resolve_early_stop_keys(args, ev: dict | None, has_tool_if: bool) -> tuple[str, str | None, str]:
    watch_key = (getattr(args, "early_stop_key", None) or "eval_sim_cecar_kl").strip()
    unbiased_key = (getattr(args, "early_stop_unbiased_key", None) or "eval_kl").strip()
    raw_aux = getattr(args, "early_stop_aux_key", None)
    if raw_aux is not None:
        aux_key = raw_aux.strip() or None
    elif has_tool_if and watch_key.endswith("_kl"):
        cand = watch_key[:-3] + "_tool_if_kl"
        aux_key = cand if (cand != watch_key and (ev is None or cand in ev)) else None
    else:
        aux_key = None
    return watch_key, aux_key, unbiased_key


def init_early_stop_state(ev0: dict, has_sim: bool, has_tool_if: bool = True, args=None) -> dict:
    watch_key, aux_key, unbiased_key = _resolve_early_stop_keys(args, ev0, has_tool_if)
    can_watch = has_sim or ("sim_cecar" not in watch_key)
    best_kl = (
        float(ev0[watch_key])
        if (can_watch and watch_key in ev0 and math.isfinite(float(ev0[watch_key])))
        else None
    )
    can_aux = aux_key is not None and (has_sim or ("sim_cecar" not in aux_key))
    best_tool = (
        float(ev0[aux_key])
        if (
            can_aux and has_tool_if
            and aux_key in ev0
            and math.isfinite(float(ev0[aux_key]))
        )
        else None
    )
    state = {
        "best_sim_kl": best_kl,
        "best_sim_tool_if_kl": best_tool,
        "stall_count": 0,
    }
    if args is not None and (
        watch_key != "eval_sim_cecar_kl"
        or unbiased_key != "eval_kl"
        or getattr(args, "early_stop_aux_key", None) is not None
    ):
        state["watch_key"] = watch_key
        state["aux_key"] = aux_key
        state["unbiased_key"] = unbiased_key
    return state


def update_early_stop(
    es_state: dict, ev: dict, step: int, args, has_tool_if: bool = True,
) -> str | None:
    patience = int(getattr(args, "early_stop_patience", 0) or 0)
    max_unbiased = getattr(args, "early_stop_max_unbiased_kl", None)
    after_step = int(getattr(args, "early_stop_after", 0) or 0)
    if patience <= 0 and max_unbiased is None:
        return None

    watch_key, aux_key, unbiased_key = _resolve_early_stop_keys(args, ev, has_tool_if)
    reasons: list[str] = []
    if max_unbiased is not None and step >= after_step:
        if unbiased_key not in ev:
            raise KeyError(f"early-stop unbiased key {unbiased_key!r} missing from eval keys {sorted(ev)}")
        unbiased_kl = float(ev[unbiased_key])
        if (not math.isfinite(unbiased_kl)) or unbiased_kl > float(max_unbiased):
            reasons.append(f"unbiased {unbiased_key}={unbiased_kl:.4f} > max={float(max_unbiased):.4f}")

    if patience > 0 and watch_key in ev:
        sim_kl = float(ev[watch_key])
        best_kl = es_state.get("best_sim_kl")
        improved_kl = math.isfinite(sim_kl) and (best_kl is None or sim_kl < float(best_kl) - 1e-9)
        if improved_kl:
            es_state["best_sim_kl"] = sim_kl

        improved_tool = False
        has_aux_val = aux_key is not None and has_tool_if and (aux_key in ev)
        sim_tool_kl = float(ev.get(aux_key, 0.0)) if has_aux_val else 0.0
        if has_aux_val:
            best_tool = es_state.get("best_sim_tool_if_kl")
            improved_tool = math.isfinite(sim_tool_kl) and (best_tool is None or sim_tool_kl < float(best_tool) - 1e-9)
            if improved_tool:
                es_state["best_sim_tool_if_kl"] = sim_tool_kl

        if (not improved_kl) and (not improved_tool):
            es_state["stall_count"] = int(es_state.get("stall_count", 0)) + 1
        else:
            es_state["stall_count"] = 0

        if step >= after_step and es_state["stall_count"] >= patience:
            b_kl = es_state.get("best_sim_kl")
            b_kl_s = f"{float(b_kl):.4f}" if b_kl is not None else "none"
            if has_aux_val:
                b_tool = es_state.get("best_sim_tool_if_kl")
                b_tool_s = f"{float(b_tool):.4f}" if b_tool is not None else "none"
                reasons.append(
                    f"sim-routing KLs stalled {es_state['stall_count']}/{patience} consecutive evals "
                    f"({watch_key}={sim_kl:.4f} vs best={b_kl_s}, "
                    f"{aux_key}={sim_tool_kl:.4f} vs best={b_tool_s})"
                )
            else:
                reasons.append(
                    f"watched KL stalled {es_state['stall_count']}/{patience} consecutive evals "
                    f"({watch_key}={sim_kl:.4f} vs best={b_kl_s})"
                )

    return "; ".join(reasons) if reasons else None


@torch.no_grad()
def greedy_samples(parts, tokenizer, prompts, args, device) -> list[dict]:
    out = []
    was_training = parts.full.training
    parts.full.eval()
    for prompt in prompts:
        if tokenizer is None:
            ids = torch.tensor([[int(t) for t in prompt.split()]], device=device)
        else:
            text = render_chat(
                tokenizer,
                [{"role": "user", "content": prompt}, {"role": "assistant", "reasoning_content": " ", "content": ""}],
                reasoning_effort=0.9,
            )
            # Keep only the prompt side so generation continues the assistant turn.
            cut = text.find("<|content_thinking|>")
            text = text[: cut + len("<|content_thinking|>")] if cut >= 0 else text
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        with shape(parts, args.student_passes, args.student_topk, lora=True):
            gen = parts.full.generate(input_ids=ids, max_new_tokens=args.gen_tokens, do_sample=False)
        new = gen[0, ids.shape[1]:].tolist()
        out.append({"prompt": prompt, "student": tokenizer.decode(new, skip_special_tokens=False) if tokenizer else new})
    parts.full.train(was_training)
    return out


# --------------------------------------------------------------------------------------------- chat render + data


def render_chat(tokenizer, messages, tools=None, reasoning_effort=0.0) -> str:
    """Always the tokenizer template. Never paste ``Thinking effort level`` into a system string."""
    kwargs = {"tokenize": False, "reasoning_effort": reasoning_effort}
    if tools:
        kwargs["tools"] = tools
    return tokenizer.apply_chat_template(messages, **kwargs)


def _extract_boxed(sol: str) -> str:
    idx = sol.rfind("\\boxed{")
    if idx < 0:
        return sol.strip().splitlines()[-1].strip()
    depth, out = 0, []
    for ch in sol[idx + 7:]:
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                break
            depth -= 1
        out.append(ch)
    return "".join(out).strip()


def _bad_identity(text: str) -> bool:
    return bool(IDENTITY_RE.search(text or ""))


def _messages_text(messages) -> str:
    parts = []
    for m in messages or []:
        content = m.get("content")
        if isinstance(content, str):
            parts.append(content)
    return "\n".join(parts)


def format_gsm8k_row(row: dict, tokenizer, rng: random.Random) -> dict | None:
    q = str(row.get("question", "")).strip()
    a = str(row.get("answer", "")).strip()
    if not q or "####" not in a:
        return None
    steps, final = a.rsplit("####", 1)
    steps = CALC_ANN_RE.sub("", steps).strip()
    final = final.strip()
    if not steps or not final:
        return None
    eff = rng.choice(EFFORT_MATH)
    messages = [
        {"role": "user", "content": q + "\n\nEnd with: Answer: <final answer as a number>"},
        {"role": "assistant", "reasoning_content": steps, "content": f"Answer: {final}"},
    ]
    return {"text": render_chat(tokenizer, messages, reasoning_effort=eff), "is_gold": True, "has_thinking": True}


def format_math_row(row: dict, tokenizer, rng: random.Random) -> dict | None:
    prob = str(row.get("problem", "")).strip()
    sol = str(row.get("solution", "")).strip()
    if not prob or not sol:
        return None
    ans = _extract_boxed(sol)
    eff = rng.choice(EFFORT_MATH)
    messages = [
        {"role": "user", "content": prob},
        {"role": "assistant", "reasoning_content": sol, "content": f"Answer: {ans}"},
    ]
    return {"text": render_chat(tokenizer, messages, reasoning_effort=eff), "is_gold": True, "has_thinking": True}


def _clean_chat_messages(row: dict, drop_identity: bool, drop_code: bool) -> list[dict] | None:
    src = str(row.get("source", ""))
    if drop_code and (CODING_SOURCE_RE.search(src) or "hardcoded" in src.lower()):
        return None
    raw = row.get("messages") or []
    messages = []
    for m in raw:
        role = m.get("role")
        content = m.get("content")
        if role not in ("system", "user", "assistant", "tool") or not isinstance(content, str):
            continue
        item = {"role": role, "content": content}
        if m.get("reasoning_content"):
            item["reasoning_content"] = m["reasoning_content"]
        messages.append(item)
    if len(messages) < 2 or not any(m["role"] == "assistant" for m in messages):
        return None
    blob = _messages_text(messages)
    if drop_identity and _bad_identity(blob):
        return None
    if drop_code and CODING_SOURCE_RE.search(blob[:400]):
        return None
    return messages


def format_persona_math_row(row: dict, tokenizer, rng: random.Random) -> dict | None:
    messages = _clean_chat_messages(row, drop_identity=True, drop_code=True)
    if messages is None:
        return None
    text = render_chat(tokenizer, messages, reasoning_effort=rng.choice(EFFORT_MATH))
    return {"text": text, "is_gold": True, "has_thinking": "<|content_thinking|>" in text}


def format_if_row(row: dict, tokenizer, rng: random.Random) -> dict | None:
    messages = _clean_chat_messages(row, drop_identity=True, drop_code=False)
    if messages is None:
        return None
    eff = 0.0 if rng.random() < 0.80 else 0.2
    text = render_chat(tokenizer, messages, reasoning_effort=eff)
    return {"text": text, "is_gold": True, "has_thinking": False}


def format_tulu_mix_row(row: dict, tokenizer, rng: random.Random) -> dict | None:
    messages = _clean_chat_messages(row, drop_identity=True, drop_code=True)
    if messages is None:
        return None
    text = render_chat(tokenizer, messages, reasoning_effort=0.0)
    return {"text": text, "is_gold": False, "has_thinking": "<|content_thinking|>" in text}


def _json_objects(text: str) -> list:
    """Pull JSON objects out of a tool block. Strings are skipped so nested braces inside arguments stay intact."""
    raw = (text or "").strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list):
        return [obj for obj in parsed if isinstance(obj, dict)]
    objs = []
    i, n = 0, len(raw)
    while i < n:
        if raw[i] != "{":
            i += 1
            continue
        start, depth, in_str, esc = i, 0, False, False
        closed = False
        for k in range(i, n):
            ch = raw[k]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(raw[start:k + 1])
                    except json.JSONDecodeError:
                        obj = None
                    if isinstance(obj, dict):
                        objs.append(obj)
                    i = k + 1
                    closed = True
                    break
        if not closed:
            break
    return objs


def _as_openai_tool(obj) -> dict | None:
    if not isinstance(obj, dict):
        return None
    fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        return None
    params = fn.get("parameters") if "parameters" in fn else fn.get("params", {})
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except json.JSONDecodeError:
            params = {}
    if not isinstance(params, dict):
        params = {}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": fn.get("description") or "",
            "parameters": params,
        },
    }


def _as_tool_call(obj, idx: int) -> dict | None:
    if not isinstance(obj, dict):
        return None
    fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
    name = obj.get("name") if isinstance(obj.get("name"), str) else fn.get("name")
    if not isinstance(name, str) or not name:
        return None
    args = obj.get("arguments", obj.get("args", fn.get("arguments", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    return {"id": f"call_{idx}", "type": "function", "function": {"name": name, "arguments": args}}


def _tools_from_text(text: str) -> list[dict]:
    tools = []
    match = TOOL_BLOCK_RE.search(text or "")
    blob = match.group(1) if match else (text or "")
    parsed = None
    try:
        parsed = json.loads(blob)
    except json.JSONDecodeError:
        parsed = _json_objects(blob)
    if isinstance(parsed, dict):
        parsed = [parsed]
    if isinstance(parsed, list):
        for obj in parsed:
            tool = _as_openai_tool(obj)
            if tool is not None:
                tools.append(tool)
    return tools


def _tools_from_row(row: dict, system_text: str) -> list[dict]:
    raw = row.get("tools")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = None
    tools = []
    if isinstance(raw, list):
        for obj in raw:
            tool = _as_openai_tool(obj)
            if tool is not None:
                tools.append(tool)
    if not tools:
        tools = _tools_from_text(system_text)
    return tools


def _calls_from_text(text: str) -> list[dict]:
    calls = []
    blobs = TOOL_CALL_RE.findall(text or "")
    if not blobs:
        blobs = FUNCTION_CALL_RE.findall(text or "")
    if not blobs and "<functioncall>" in (text or "").lower():
        for part in re.split(r"<functioncall>", text, flags=re.IGNORECASE)[1:]:
            blobs.append(part.replace("<|endoftext|>", "").strip())
    for blob in blobs:
        for obj in _json_objects(blob):
            call = _as_tool_call(obj, len(calls))
            if call is not None:
                calls.append(call)
    return calls


def _strip_calls(text: str) -> str:
    text = TOOL_CALL_RE.sub("", text or "")
    text = FUNCTION_CALL_RE.sub("", text)
    if "<functioncall>" in text.lower():
        text = re.split(r"<functioncall>", text, maxsplit=1, flags=re.IGNORECASE)[0]
    return text.replace("<|endoftext|>", "").strip()


def _tags_balanced(text: str) -> bool:
    low = (text or "").lower()
    if "<functioncall>" in low or "</functioncall>" in low:
        return False
    depth = 0
    for m in re.finditer(r"</?tool_call>", low):
        depth += -1 if m.group(0).startswith("</") else 1
        if depth < 0 or depth > 1:
            return False
    return depth == 0


def _parse_assistant_turn(text: str) -> tuple[str, list[dict], bool]:
    raw = (text or "").replace("<|endoftext|>", "")
    blobs = TOOL_CALL_RE.findall(raw)
    rem = TOOL_CALL_RE.sub("", raw)
    fc_blobs = FUNCTION_CALL_RE.findall(rem)
    if fc_blobs:
        blobs.extend(fc_blobs)
        rem = FUNCTION_CALL_RE.sub("", rem)
    if "<functioncall>" in rem.lower():
        parts = re.split(r"<functioncall>", rem, flags=re.IGNORECASE)
        rem = parts[0]
        blobs.extend(part.strip() for part in parts[1:])
    if CALL_TAG_RE.search(rem):
        return "", [], False
    calls = []
    for blob in blobs:
        if CALL_TAG_RE.search(blob):
            return "", [], False
        objs = _json_objects(blob)
        parsed = []
        for obj in objs:
            call = _as_tool_call(obj, len(calls) + len(parsed))
            if call is None:
                return "", [], False
            parsed.append(call)
        if not parsed:
            return "", [], False
        calls.extend(parsed)
    return rem.strip(), calls, True


def _format_prompt_calls(content: str, calls: list[dict]) -> str:
    blocks = [
        "<tool_call>"
        + json.dumps({"name": c["function"]["name"], "arguments": c["function"]["arguments"]}, ensure_ascii=False)
        + "</tool_call>"
        for c in calls
    ]
    call_text = "\n".join(blocks)
    return f"{content}\n{call_text}" if content else call_text


def _native_and_prompt(
    tokenizer, system_text: str, turns: list[tuple[str, str]], tools: list[dict], repair_tool_rows: bool = False,
):
    """50/50 is chosen by the caller. Both renders share one reasoning_effort of 0."""
    if not repair_tool_rows:
        prompt_msgs = []
        if system_text.strip():
            prompt_msgs.append({"role": "system", "content": system_text.strip()})
        last_name = "tool"
        for role, val in turns:
            if role == "tool":
                prompt_msgs.append({"role": "tool", "name": last_name, "content": val})
            else:
                prompt_msgs.append({"role": role, "content": val})
                if role == "assistant":
                    calls = _calls_from_text(val)
                    if calls:
                        last_name = calls[-1]["function"]["name"]
        if not any(m["role"] == "assistant" for m in prompt_msgs):
            return None, None
        prompt = render_chat(tokenizer, prompt_msgs, reasoning_effort=0.0)

        native_msgs = []
        last_name = "tool"
        for role, val in turns:
            if role == "user":
                native_msgs.append({"role": "user", "content": val})
            elif role == "tool":
                native_msgs.append({"role": "tool", "name": last_name, "content": val})
            elif role == "assistant":
                calls = _calls_from_text(val)
                content = _strip_calls(val)
                msg = {"role": "assistant"}
                if content:
                    msg["content"] = content
                if calls:
                    msg["tool_calls"] = calls
                    last_name = calls[-1]["function"]["name"]
                if "content" not in msg and "tool_calls" not in msg:
                    continue
                native_msgs.append(msg)
        native = None
        if tools and any(m["role"] == "assistant" for m in native_msgs):
            native = render_chat(tokenizer, native_msgs, tools=tools, reasoning_effort=0.0)
        return native, prompt

    prompt_msgs = []
    if system_text.strip():
        prompt_msgs.append({"role": "system", "content": system_text.strip()})
    native_msgs = []
    last_name = "tool"
    pending_tool = False
    for role, val in turns:
        if role == "user":
            pending_tool = False
            prompt_msgs.append({"role": "user", "content": val})
            native_msgs.append({"role": "user", "content": val})
        elif role == "tool":
            if not pending_tool:
                return None, None
            prompt_msgs.append({"role": "tool", "name": last_name, "content": val})
            native_msgs.append({"role": "tool", "name": last_name, "content": val})
        elif role == "assistant":
            content, calls, ok = _parse_assistant_turn(val)
            if not ok:
                return None, None
            if not content and not calls:
                pending_tool = False
                continue
            pending_tool = bool(calls)
            if calls:
                last_name = calls[-1]["function"]["name"]
                prompt_text = _format_prompt_calls(content, calls)
            else:
                prompt_text = content
            prompt_msgs.append({"role": "assistant", "content": prompt_text})
            msg = {"role": "assistant"}
            if content:
                msg["content"] = content
            if calls:
                msg["tool_calls"] = calls
            native_msgs.append(msg)
    if not any(m["role"] == "assistant" for m in prompt_msgs):
        return None, None
    prompt = render_chat(tokenizer, prompt_msgs, reasoning_effort=0.0)
    if not _tags_balanced(prompt):
        return None, None
    native = None
    if tools and any(m["role"] == "assistant" for m in native_msgs):
        native = render_chat(tokenizer, native_msgs, tools=tools, reasoning_effort=0.0)
        if not _tags_balanced(native):
            native = None
    return native, prompt


def _pack_tool_row(native: str | None, prompt: str | None, which: str) -> dict | None:
    if which == "native" and native:
        return {"text": native, "is_gold": True, "has_thinking": False, "fmt": "native"}
    if which == "prompt" and prompt:
        return {"text": prompt, "is_gold": True, "has_thinking": False, "fmt": "prompt"}
    text = native or prompt
    if not text:
        return None
    return {"text": text, "is_gold": True, "has_thinking": False, "fmt": "native" if text == native else "prompt"}


def format_hermes_variants(row: dict, tokenizer, repair_tool_rows: bool = False) -> tuple[dict | None, dict | None]:
    convs = row.get("conversations") or row.get("messages") or []
    system_parts, turns = [], []
    for m in convs:
        fr = str(m.get("from", m.get("role", ""))).lower()
        val = m.get("value", m.get("content", ""))
        if not isinstance(val, str):
            continue
        val = val.strip()
        if not val:
            continue
        if fr in ("system",):
            system_parts.append(val)
        elif fr in ("human", "user"):
            turns.append(("user", val))
        elif fr in ("gpt", "assistant", "model"):
            turns.append(("assistant", val))
        elif fr in ("tool", "function"):
            turns.append(("tool", val))
    system_text = "\n".join(system_parts)
    tools = _tools_from_row(row, system_text)
    native, prompt = _native_and_prompt(tokenizer, system_text, turns, tools, repair_tool_rows=repair_tool_rows)
    return (
        _pack_tool_row(native, None, "native"),
        _pack_tool_row(None, prompt, "prompt"),
    )


def format_hermes_row(row: dict, tokenizer, rng: random.Random, repair_tool_rows: bool = False) -> dict | None:
    native, prompt = format_hermes_variants(row, tokenizer, repair_tool_rows=repair_tool_rows)
    if rng.random() < 0.5 and native is not None:
        return native
    return prompt or native


def _parse_glaive(text: str) -> tuple[str, list[tuple[str, str]]]:
    cleaned = (text or "").replace("<|endoftext|>", "").strip()
    parts = GLAIVE_SPLIT_RE.split(cleaned)
    system, turns = "", []
    i = 1
    while i + 1 < len(parts):
        marker, content = parts[i], parts[i + 1].strip()
        i += 2
        if not content:
            continue
        if marker == "SYSTEM:":
            system = content
        elif marker == "USER:":
            turns.append(("user", content))
        elif marker == "ASSISTANT:":
            turns.append(("assistant", content))
        elif marker == "FUNCTION RESPONSE:":
            turns.append(("tool", content))
    return system, turns


def format_glaive_variants(row: dict, tokenizer, repair_tool_rows: bool = False) -> tuple[dict | None, dict | None]:
    chat = row.get("chat") or row.get("text") or ""
    system = str(row.get("system") or "").replace("<|endoftext|>", "").strip()
    if system.startswith("SYSTEM:"):
        system = system[len("SYSTEM:"):].strip()
    if chat:
        parsed_system, turns = _parse_glaive(chat)
        system = parsed_system or system
    else:
        turns = []
    if not any(role == "assistant" for role, _ in turns):
        return None, None
    tools = _tools_from_text(system)
    native, prompt = _native_and_prompt(tokenizer, system, turns, tools, repair_tool_rows=repair_tool_rows)
    return (
        _pack_tool_row(native, None, "native"),
        _pack_tool_row(None, prompt, "prompt"),
    )


def format_glaive_row(row: dict, tokenizer, rng: random.Random, repair_tool_rows: bool = False) -> dict | None:
    native, prompt = format_glaive_variants(row, tokenizer, repair_tool_rows=repair_tool_rows)
    if rng.random() < 0.5 and native is not None:
        return native
    return prompt or native


def _label_text(label) -> str:
    if isinstance(label, str):
        low = label.strip().lower()
        if low in ("true", "false", "uncertain"):
            return low.capitalize() if low != "uncertain" else "Uncertain"
        return label.strip()
    if isinstance(label, bool):
        return "True" if label else "False"
    if label in (0, 1, 2):
        return ("False", "True", "Uncertain")[int(label)]
    return str(label)


def format_folio_row(row: dict, tokenizer, rng: random.Random) -> dict | None:
    premises = row.get("premises")
    if isinstance(premises, list):
        premises = "\n".join(str(p) for p in premises)
    premises = str(premises or "").strip()
    conclusion = str(row.get("conclusion", "")).strip()
    if not premises or not conclusion:
        return None
    label = _label_text(row.get("label", row.get("gold_label", "")))
    if label not in ("True", "False", "Uncertain"):
        return None
    p_fol = str(row.get("premises-FOL") or "").strip()
    c_fol = str(row.get("conclusion-FOL") or "").strip()
    reasoning = (
        f"Translate to first-order logic and check entailment.\nPremises FOL:\n{p_fol}\nConclusion FOL: {c_fol}\nTherefore the conclusion is {label}."
        if p_fol and c_fol
        else f"Evaluate whether the premises logically entail the conclusion: {conclusion}\nTherefore the conclusion is {label}."
    )
    messages = [
        {
            "role": "user",
            "content": (
                f"Premises:\n{premises}\n\nConclusion: {conclusion}\n\n"
                "Is the conclusion True, False, or Uncertain? End with Answer: True, Answer: False, or Answer: Uncertain."
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": reasoning,
            "content": f"Answer: {label}",
        },
    ]
    return {"text": render_chat(tokenizer, messages, reasoning_effort=rng.choice(EFFORT_LOGIC)), "is_gold": True, "has_thinking": True}


def format_sciq_row(row: dict, tokenizer, rng: random.Random) -> dict | None:
    question = str(row.get("question", "")).strip()
    correct = str(row.get("correct_answer", "")).strip()
    distractors = [str(row.get(k, "")).strip() for k in ("distractor1", "distractor2", "distractor3")]
    support = str(row.get("support", "")).strip()
    if not question or not correct or not all(distractors):
        return None
    options = [correct, *distractors]
    order = list(range(4))
    rng.shuffle(order)
    shuffled = [options[i] for i in order]
    letter = "ABCD"[shuffled.index(correct)]
    lines = "\n".join(f"{'ABCD'[i]}. {opt}" for i, opt in enumerate(shuffled))
    messages = [
        {"role": "user", "content": f"{question}\n\n{lines}\n\nEnd with Answer: <letter>."},
        {"role": "assistant", "reasoning_content": support or "Use the scientific support to choose the option.", "content": f"Answer: {letter}"},
    ]
    return {"text": render_chat(tokenizer, messages, reasoning_effort=rng.choice(EFFORT_MATH)), "is_gold": True, "has_thinking": True}


def format_openthoughts_row(row: dict, tokenizer, rng: random.Random) -> dict | None:
    prob = str(row.get("problem") or "").strip()
    reas = str(row.get("deepseek_reasoning") or "").strip()
    sol = str(row.get("deepseek_solution") or row.get("ground_truth_solution") or "").strip()
    if not prob or not sol or _bad_identity(sol):
        return None
    if reas:
        # Cap overly verbose teacher reasoning traces so the completion fits comfortably inside seq_len.
        if len(reas) > 2200:
            reas = reas[:2200].rsplit(" ", 1)[0]
        messages = [
            {"role": "user", "content": prob},
            {"role": "assistant", "reasoning_content": reas, "content": sol},
        ]
        return {"text": render_chat(tokenizer, messages, reasoning_effort=rng.choice(EFFORT_LOGIC)), "is_gold": True, "has_thinking": True}
    messages = [{"role": "user", "content": prob}, {"role": "assistant", "content": sol}]
    return {"text": render_chat(tokenizer, messages, reasoning_effort=0.0), "is_gold": True, "has_thinking": False}


def format_logiqa2_row(row: dict, tokenizer, rng: random.Random) -> dict | None:
    prem = str(row.get("premise") or "").strip()
    hyp = str(row.get("hypothesis") or "").strip()
    lab_raw = str(row.get("label") or "").strip().lower()
    if not prem or not hyp or not lab_raw:
        return None
    label = "Entailment" if lab_raw in ("entailment", "entailed", "true", "1") else "Not Entailment"
    messages = [
        {
            "role": "user",
            "content": (
                f"Premise:\n{prem}\n\nHypothesis: {hyp}\n\n"
                "Does the hypothesis logically follow from the premise? End with Answer: Entailment or Answer: Not Entailment."
            ),
        },
        {
            "role": "assistant",
            "reasoning_content": f"Check strictly whether the premise entails the hypothesis without unstated assumptions.\nConclusion: {label}.",
            "content": f"Answer: {label}",
        },
    ]
    return {"text": render_chat(tokenizer, messages, reasoning_effort=rng.choice(EFFORT_LOGIC)), "is_gold": True, "has_thinking": True}


def format_arc_row(row: dict, tokenizer, rng: random.Random) -> dict | None:
    q = str(row.get("question") or "").strip()
    ch = row.get("choices") or {}
    texts = ch.get("text") if isinstance(ch, dict) else None
    labels = ch.get("label") if isinstance(ch, dict) else None
    ans = str(row.get("answerKey") or "").strip()
    if not q or not texts or not labels or not ans or len(texts) != len(labels):
        return None
    lines = "\n".join(f"{lab}. {txt}" for lab, txt in zip(labels, texts))
    ans_txt = next((txt for lab, txt in zip(labels, texts) if str(lab).strip() == ans), "")
    messages = [
        {"role": "user", "content": f"{q}\n\n{lines}\n\nEnd with Answer: <letter>."},
        {
            "role": "assistant",
            "reasoning_content": f"Evaluate each scientific option carefully. Option {ans} ({ans_txt}) is best supported.",
            "content": f"Answer: {ans}",
        },
    ]
    return {"text": render_chat(tokenizer, messages, reasoning_effort=rng.choice(EFFORT_MATH)), "is_gold": True, "has_thinking": True}


def format_mmlu_row(row: dict, tokenizer, rng: random.Random) -> dict | None:
    q = str(row.get("question") or "").strip()
    choices = row.get("choices") or []
    ans_idx = row.get("answer")
    if not q or not isinstance(choices, list) or len(choices) < 2 or not isinstance(ans_idx, int) or not (0 <= ans_idx < len(choices)):
        return None
    letters = "ABCDEFGH"
    lines = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices[:len(letters)]))
    ans = letters[ans_idx]
    messages = [
        {"role": "user", "content": f"{q}\n\n{lines}\n\nEnd with Answer: <letter>."},
        {
            "role": "assistant",
            "reasoning_content": f"Analyze the question and eliminate incorrect options. Option {ans} ({choices[ans_idx]}) is correct.",
            "content": f"Answer: {ans}",
        },
    ]
    return {"text": render_chat(tokenizer, messages, reasoning_effort=rng.choice(EFFORT_LOGIC)), "is_gold": True, "has_thinking": True}


def load_dataset_retry(path: str, name: str | None = None, split: str = "train", streaming: bool = False):
    from datasets import load_dataset
    last = None
    for attempt in range(STREAM_RETRIES):
        try:
            if name is None:
                return load_dataset(path, split=split, streaming=streaming)
            return load_dataset(path, name, split=split, streaming=streaming)
        except Exception as err:
            last = err
            log.warning("HF load %s name=%s split=%s streaming=%s attempt %d/%d: %s", path, name, split, streaming, attempt + 1, STREAM_RETRIES, err)
            time.sleep(min(STREAM_BACKOFF_S, 2 * (attempt + 1)))
    log.error("HF load giving up %s: %s", path, last)
    return None


def _materialize(name: str, load_fn, limit: int | None = None) -> list:
    last = None
    for attempt in range(STREAM_RETRIES):
        rows: list = []
        try:
            ds = load_fn()
            if ds is None:
                raise RuntimeError(f"{name} loader returned None")
            for row in ds:
                rows.append(row)
                if limit is not None and len(rows) >= limit:
                    break
            log.info("stream %-16s loaded=%d", name, len(rows))
            return rows
        except Exception as err:
            last = err
            log.warning("stream %s attempt %d failed after %d rows: %s", name, attempt + 1, len(rows), err)
            if rows and attempt == STREAM_RETRIES - 1:
                log.info("stream %-16s loaded=%d (partial)", name, len(rows))
                return rows
            time.sleep(min(STREAM_BACKOFF_S, 2 * (attempt + 1)))
    log.error("stream %s unavailable: %s", name, last)
    return []


def _cycle(rows: list, seed: int, formatter) -> Iterator[dict]:
    if not rows:
        return
        yield  # pragma: no cover
    rng = random.Random(seed)
    while True:
        order = list(range(len(rows)))
        rng.shuffle(order)
        for i in order:
            out = formatter(rows[i], rng)
            if out is not None:
                yield out


def _holdout(rows: list, n: int) -> tuple[list, list]:
    if n <= 0 or len(rows) <= n * 2:
        return rows, []
    return rows[:-n], rows[-n:]


def prepare_rollout(text: str, is_gold: bool, has_thinking: bool, tokenizer, seq_len: int, teacher_note: str):
    split_at = text.find(MESSAGE_MODEL)
    if split_at < 0:
        return None
    prefix_end = split_at + len(MESSAGE_MODEL)
    s_prefix, completion = text[:prefix_end], text[prefix_end:]
    if not completion.strip():
        return None
    use_note = teacher_note if (teacher_note and has_thinking) else ""
    t_prefix = (
        f"<|message_system|><|content_text|>{use_note}{END_MESSAGE}{s_prefix}"
        if use_note else s_prefix
    )
    s_pre = tokenizer(s_prefix, add_special_tokens=False).input_ids
    t_pre = s_pre if not use_note else tokenizer(t_prefix, add_special_tokens=False).input_ids
    comp = tokenizer(completion, add_special_tokens=False).input_ids
    avail = seq_len - len(s_pre)
    if not s_pre or not t_pre or not comp or avail <= 4:
        return None
    comp = comp[:avail]
    return s_pre + comp, t_pre + comp, len(s_pre) - 1, len(t_pre) - 1, len(comp), is_gold


def collate_rollouts(items, pad_id: int, device) -> RolloutBatch:
    bsz = len(items)
    max_s = max(len(x[0]) for x in items)
    max_t = max(len(x[1]) for x in items)
    s_ids = torch.full((bsz, max_s), pad_id, dtype=torch.long)
    t_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    s_attn = torch.zeros((bsz, max_s), dtype=torch.long)
    t_attn = torch.zeros((bsz, max_t), dtype=torch.long)
    s_mask = torch.zeros((bsz, max_s), dtype=torch.bool)
    t_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    s_targets = torch.full((bsz, max_s), -100, dtype=torch.long)
    any_gold = False
    for b, (si, ti, ss, ts, nc, is_gold) in enumerate(items):
        s_ids[b, :len(si)] = torch.tensor(si, dtype=torch.long)
        t_ids[b, :len(ti)] = torch.tensor(ti, dtype=torch.long)
        s_attn[b, :len(si)] = 1
        t_attn[b, :len(ti)] = 1
        s_mask[b, ss:ss + nc] = True
        t_mask[b, ts:ts + nc] = True
        if is_gold:
            any_gold = True
            s_targets[b, ss:ss + nc] = torch.tensor(si[ss + 1:ss + nc + 1], dtype=torch.long)
    return RolloutBatch(
        s_ids.to(device), s_attn.to(device), s_mask.to(device), s_targets.to(device),
        t_ids.to(device), t_attn.to(device), t_mask.to(device), any_gold,
    )


def rollout_batches(tokenizer, streams, weights, seq_len, batch, seed, teacher_note, pad_id, device):
    picker = random.Random(seed + 1)
    cur, skipped = [], 0
    while True:
        row = next(picker.choices(streams, weights=weights)[0])
        item = prepare_rollout(
            row["text"], bool(row.get("is_gold", False)), bool(row.get("has_thinking", False)),
            tokenizer, seq_len, teacher_note,
        )
        if item is None:
            skipped += 1
            if skipped > 500:
                raise RuntimeError("rollout_batches skipped > 500 rows consecutively")
            continue
        skipped = 0
        cur.append(item)
        if len(cur) == batch:
            yield collate_rollouts(cur, pad_id, device)
            cur = []


def packed_mixed_batches(tokenizer, streams, weights, seq_len, batch, seed, device):
    picker = random.Random(seed + 13)
    buf, cur = [], []
    while True:
        row = next(picker.choices(streams, weights=weights)[0])
        text = row["text"]
        buf.extend(tokenizer(text, add_special_tokens=False).input_ids)
        while len(buf) >= seq_len:
            cur.append(buf[:seq_len])
            buf = buf[seq_len:]
            if len(cur) == batch:
                yield torch.tensor(cur, dtype=torch.long, device=device)
                cur = []


def _stream_local_jsonl(path: str, seed: int) -> Iterator[dict]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    log.info("stream %-16s loaded=%d", "rollouts", len(rows))
    rng = random.Random(seed + 71)
    while True:
        rng.shuffle(rows)
        for r in rows:
            txt = r.get("text")
            if isinstance(txt, str) and MESSAGE_MODEL in txt:
                yield {"text": txt, "is_gold": False, "has_thinking": "<|content_thinking|>" in txt}


def _classify_chat_ce_row(row: dict, tokenizer) -> tuple[dict | None, str]:
    txt = row.get("text")
    if isinstance(txt, str):
        if CHAT_CE_TOOL_TAG_RE.search(txt) or CHAT_CE_TOOL_SYSTEM_RE.search(txt):
            return None, "tool"
        if CONTENT_THINKING in txt:
            return None, "thinking"
        if "Thinking effort level:" in txt and f"Thinking effort level: 0{END_MESSAGE}" not in txt:
            return None, "thinking"
        if MESSAGE_MODEL not in txt or CONTENT_TEXT not in txt:
            return None, "invalid"
        return {"text": txt}, "ok"
    if row.get("tools"):
        return None, "tool"
    raw = row.get("messages")
    if not isinstance(raw, list) or len(raw) < 2:
        return None, "invalid"
    messages = []
    for m in raw:
        if not isinstance(m, dict):
            return None, "invalid"
        role = m.get("role")
        if role in ("tool", "function") or m.get("tool_calls") or m.get("function_call") or m.get("tool_call_id"):
            return None, "tool"
        if role not in ("system", "user", "assistant"):
            return None, "invalid"
        content = m.get("content")
        if not isinstance(content, str):
            return None, "invalid"
        if CHAT_CE_TOOL_TAG_RE.search(content):
            return None, "tool"
        if role == "system" and CHAT_CE_TOOL_SYSTEM_RE.search(content):
            return None, "tool"
        if CONTENT_THINKING in content:
            return None, "thinking"
        messages.append({"role": role, "content": content})
    if len(messages) < 2 or not any(m["role"] == "assistant" for m in messages):
        return None, "invalid"
    rendered = render_chat(tokenizer, messages, reasoning_effort=0.0)
    if CONTENT_THINKING in rendered:
        return None, "thinking"
    if CHAT_CE_TOOL_TAG_RE.search(rendered):
        return None, "tool"
    return {"text": rendered}, "ok"


def format_chat_ce_row(row: dict, tokenizer) -> dict | None:
    return _classify_chat_ce_row(row, tokenizer)[0]


def prepare_chat_ce(text: str, tokenizer, seq_len: int) -> tuple[list[int], list[bool]] | None:
    if MESSAGE_MODEL not in text or CONTENT_TEXT not in text:
        return None
    ids = tokenizer(text, add_special_tokens=False).input_ids[:seq_len]
    if len(ids) < 2:
        return None
    m_ids = tokenizer(MESSAGE_MODEL, add_special_tokens=False).input_ids
    t_ids = tokenizer(CONTENT_TEXT, add_special_tokens=False).input_ids
    th_ids = tokenizer(CONTENT_THINKING, add_special_tokens=False).input_ids
    e_ids = tokenizer(END_MESSAGE, add_special_tokens=False).input_ids
    es_ids = tokenizer(END_SAMPLING, add_special_tokens=False).input_ids
    if len(m_ids) != 1 or len(t_ids) != 1 or len(e_ids) != 1:
        return None
    model_id, text_id, end_id = m_ids[0], t_ids[0], e_ids[0]
    think_id = th_ids[0] if len(th_ids) == 1 else -1
    end_samp_id = es_ids[0] if len(es_ids) == 1 else -1
    in_asst = False
    mask = [False] * len(ids)
    n_asst = 0
    for pos in range(len(ids) - 1):
        tok_id = ids[pos]
        if tok_id == model_id:
            # Only supervise assistant <|content_text|> segments; never <|content_thinking|> or tool calls.
            in_asst = (ids[pos + 1] == text_id)
        elif tok_id == think_id:
            in_asst = False
        elif tok_id == end_samp_id:
            in_asst = False
        elif tok_id == end_id and in_asst:
            nxt = ids[pos + 1]
            if nxt == end_samp_id or (nxt == model_id and pos + 2 < len(ids) and ids[pos + 2] == text_id):
                mask[pos] = True
                n_asst += 1
            in_asst = False
            continue
        if in_asst:
            mask[pos] = True
            n_asst += 1
    if n_asst < 1:
        return None
    return ids, mask


def collate_chat_ce(items: list[tuple[list[int], list[bool]]], pad_id: int, device) -> RolloutBatch:
    bsz = len(items)
    max_s = max(len(x[0]) for x in items)
    s_ids = torch.full((bsz, max_s), pad_id, dtype=torch.long)
    s_attn = torch.zeros((bsz, max_s), dtype=torch.long)
    s_mask = torch.zeros((bsz, max_s), dtype=torch.bool)
    s_targets = torch.full((bsz, max_s), -100, dtype=torch.long)
    for b, (si, m) in enumerate(items):
        n = len(si)
        ids_t = torch.tensor(si, dtype=torch.long)
        mask_t = torch.tensor(m, dtype=torch.bool)
        s_ids[b, :n] = ids_t
        s_attn[b, :n] = 1
        s_mask[b, :n] = mask_t
        if n > 1:
            s_targets[b, :n - 1] = torch.where(mask_t[:n - 1], ids_t[1:], s_targets[b, :n - 1])
    empty = torch.empty((0,), dtype=torch.long, device=device)
    empty_b = torch.empty((0,), dtype=torch.bool, device=device)
    return RolloutBatch(
        s_ids.to(device), s_attn.to(device), s_mask.to(device), s_targets.to(device),
        empty, empty, empty_b, True, kl_off=True,
    )


def load_chat_ce_rows(path: str, tokenizer) -> tuple[list[dict], dict[str, int]]:
    with open(path) as f:
        raw_rows = [json.loads(line) for line in f if line.strip()]
    kept: list[dict] = []
    counts = {
        "total": len(raw_rows),
        "kept": 0,
        "dropped": 0,
        "dropped_tool": 0,
        "dropped_thinking": 0,
        "dropped_invalid": 0,
    }
    for row in raw_rows:
        out, reason = _classify_chat_ce_row(row, tokenizer)
        if out is not None:
            kept.append(out)
            counts["kept"] += 1
        else:
            counts["dropped"] += 1
            counts[f"dropped_{reason}"] += 1
    return kept, counts


def _stream_chat_ce_jsonl(path: str, tokenizer, seed: int) -> Iterator[dict]:
    kept, stats = load_chat_ce_rows(path, tokenizer)
    log.info(
        "stream %-16s total=%d kept=%d dropped=%d (tool=%d thinking=%d invalid=%d)",
        "chat_ce", stats["total"], stats["kept"], stats["dropped"],
        stats["dropped_tool"], stats["dropped_thinking"], stats["dropped_invalid"],
    )
    if not kept:
        raise RuntimeError(
            f"chat_ce jsonl yielded 0 usable rows out of {stats['total']} "
            f"(dropped={stats['dropped']}: tool={stats['dropped_tool']}, "
            f"thinking={stats['dropped_thinking']}, invalid={stats['dropped_invalid']}): {path}"
        )

    def _gen() -> Iterator[dict]:
        rng = random.Random(seed + 131)
        while True:
            order = list(range(len(kept)))
            rng.shuffle(order)
            for i in order:
                yield kept[i]

    return _gen()


def parse_chat_ce_hf_spec(spec: str) -> tuple[str, str, int]:
    if not spec.startswith("hf:"):
        raise ValueError(f"expected hf:<repo>:<split>[:<limit>], got {spec!r}")
    body = spec[len("hf:"):].strip()
    parts = [p.strip() for p in body.split(":")]
    if len(parts) not in (2, 3) or not parts[0] or not parts[1]:
        raise ValueError(f"expected hf:<repo>:<split>[:<limit>], got {spec!r}")
    repo, split = parts[0], parts[1]
    limit = 20000
    if len(parts) == 3:
        limit = int(parts[2])
        if limit < 1:
            raise ValueError(f"hf chat_ce limit must be >= 1, got {limit}")
    return repo, split, limit


def filter_public_chat_ce_rows(raw_rows: list[dict], tokenizer) -> tuple[list[dict], dict[str, int]]:
    kept: list[dict] = []
    counts = {
        "total": len(raw_rows),
        "kept": 0,
        "dropped": 0,
        "dropped_tool": 0,
        "dropped_thinking": 0,
        "dropped_identity": 0,
        "dropped_code": 0,
        "dropped_invalid": 0,
    }
    for row in raw_rows:
        src = str(row.get("source", ""))
        if "hardcoded" in src.lower():
            counts["dropped"] += 1
            counts["dropped_identity"] += 1
            continue
        if CODING_SOURCE_RE.search(src):
            counts["dropped"] += 1
            counts["dropped_code"] += 1
            continue
        raw_msgs = row.get("messages")
        if isinstance(raw_msgs, list) and all(isinstance(m, dict) for m in raw_msgs):
            blob = _messages_text(raw_msgs)
            if _bad_identity(blob):
                counts["dropped"] += 1
                counts["dropped_identity"] += 1
                continue
            if CODING_SOURCE_RE.search(blob[:400]):
                counts["dropped"] += 1
                counts["dropped_code"] += 1
                continue
        out, reason = _classify_chat_ce_row(row, tokenizer)
        if out is not None:
            kept.append(out)
            counts["kept"] += 1
        else:
            counts["dropped"] += 1
            counts[f"dropped_{reason}"] += 1
    return kept, counts


def _stream_chat_ce_hf(
    spec: str, tokenizer, seed: int, preloaded: dict[str, list] | None = None,
) -> Iterator[dict]:
    repo, split, limit = parse_chat_ce_hf_spec(spec)
    cache_key = f"{repo}:{split}"
    if preloaded and cache_key in preloaded and len(preloaded[cache_key]) >= limit:
        raw_rows = list(preloaded[cache_key][:limit])
        log.info("stream %-16s reused=%d from %s", "chat_ce_hf", len(raw_rows), cache_key)
    else:
        raw_rows = _materialize(
            f"chat_ce:{repo}",
            lambda: load_dataset_retry(repo, None, split, streaming=True),
            limit=limit,
        )
    kept, stats = filter_public_chat_ce_rows(raw_rows, tokenizer)
    log.info(
        "stream %-16s source=%s total=%d kept=%d dropped=%d "
        "(tool=%d thinking=%d identity=%d code=%d invalid=%d)",
        "chat_ce", spec, stats["total"], stats["kept"], stats["dropped"],
        stats["dropped_tool"], stats["dropped_thinking"],
        stats["dropped_identity"], stats["dropped_code"], stats["dropped_invalid"],
    )
    if not kept:
        raise RuntimeError(
            f"chat_ce HF source yielded 0 usable rows out of {stats['total']} "
            f"(dropped={stats['dropped']}: tool={stats['dropped_tool']}, "
            f"thinking={stats['dropped_thinking']}, identity={stats['dropped_identity']}, "
            f"code={stats['dropped_code']}, invalid={stats['dropped_invalid']}): {spec}"
        )

    def _gen() -> Iterator[dict]:
        rng = random.Random(seed + 131)
        while True:
            order = list(range(len(kept)))
            rng.shuffle(order)
            for i in order:
                yield kept[i]

    return _gen()


def chat_ce_batches(tokenizer, stream: Iterator[dict], seq_len: int, batch: int, pad_id: int, device) -> Iterator[RolloutBatch]:
    cur, skipped = [], 0
    while True:
        row = next(stream)
        item = prepare_chat_ce(row["text"], tokenizer, seq_len)
        if item is None:
            skipped += 1
            if skipped > 500:
                raise RuntimeError("chat_ce_batches skipped > 500 rows consecutively")
            continue
        skipped = 0
        cur.append(item)
        if len(cur) == batch:
            yield collate_chat_ce(cur, pad_id, device)
            cur = []


def _eval_rollouts(rows: list[dict], tokenizer, args, pad_id: int) -> list[RolloutBatch]:
    items, batches = [], []
    for row in rows:
        item = prepare_rollout(row["text"], True, bool(row.get("has_thinking", False)), tokenizer, args.seq_len, "")
        if item is None:
            continue
        items.append(item)
        if len(items) == args.batch:
            batches.append(collate_rollouts(items, pad_id, args.device))
            items = []
            if len(batches) * args.batch >= args.eval_seqs:
                break
    return batches


def _eval_packed(rows: list[dict], tokenizer, args) -> list[torch.Tensor]:
    ev_buf, ev_batches = [], []
    for row in rows:
        ev_buf.extend(tokenizer(row["text"], add_special_tokens=False).input_ids)
        while len(ev_buf) >= args.seq_len and len(ev_batches) * args.batch < args.eval_seqs:
            if len(ev_batches) == 0 or len(ev_batches[-1]) == args.batch:
                ev_batches.append([])
            ev_batches[-1].append(ev_buf[:args.seq_len])
            ev_buf = ev_buf[args.seq_len:]
    return [torch.tensor(b, dtype=torch.long, device=args.device) for b in ev_batches if len(b) == args.batch]


def make_mixed_batch_iter(
    ord_it, ro_it, ce_it, grad_accum: int, rollout_frac: float, chat_ce_frac: float, seed: int, smoke_mode: bool = False,
):
    rng = random.Random(seed + 99)
    step_idx = 0
    while True:
        if smoke_mode and step_idx == 0:
            src = ro_it if rollout_frac > 0.0 else ord_it
        elif smoke_mode and step_idx == 1 and ce_it is not None:
            src = ce_it
        elif smoke_mode and step_idx == 1 and ce_it is None:
            src = ord_it if rollout_frac < 1.0 else ro_it
        elif smoke_mode and step_idx == 2 and ce_it is not None:
            src = ord_it if rollout_frac < 1.0 else ro_it
        elif ce_it is not None and rng.random() < chat_ce_frac:
            src = ce_it
        else:
            src = ro_it if rng.random() < rollout_frac else ord_it
        step_idx += 1
        for _ in range(grad_accum):
            yield next(src)


def build_real_data_iters(tokenizer, args, pad_id: int):
    rng_eval = random.Random(args.seed + 7)
    repair_tools = bool(getattr(args, "repair_tool_rows", False))
    if repair_tools:
        log.info("tool-row repair enabled (--repair-tool-rows)")

    def fmt_fixed(formatter):
        def _fmt(row, _rng):
            return formatter(row, tokenizer, rng_eval)
        return _fmt

    gsm_all = _materialize("gsm8k", lambda: load_dataset_retry("openai/gsm8k", "main", "train"))
    gsm_train, gsm_hold = _holdout(gsm_all, 100)
    math_all = []
    math_hold = []
    for sub in MATH_SUBSETS:
        rows = _materialize(f"math:{sub}", lambda sub=sub: load_dataset_retry("EleutherAI/hendrycks_math", sub, "train"))
        train, hold = _holdout(rows, 15)
        math_all.extend(train)
        math_hold.extend(hold)
    log.info("stream %-16s loaded=%d holdout=%d", "math", len(math_all), len(math_hold))
    tulu_math = _materialize(
        "tulu_math",
        lambda: load_dataset_retry("allenai/tulu-3-sft-personas-math", None, "train", streaming=True),
        limit=20000,
    )
    if_all = _materialize(
        "tulu_if",
        lambda: load_dataset_retry("allenai/tulu-3-sft-personas-instruction-following", None, "train"),
    )
    if_train, if_hold = _holdout(if_all, 64)
    hermes_train, hermes_hold = [], []
    for cfg in ("func_calling_singleturn", "func_calling", "glaive_func_calling"):
        rows = _materialize(
            f"hermes:{cfg}",
            lambda cfg=cfg: load_dataset_retry("NousResearch/hermes-function-calling-v1", cfg, "train"),
        )
        train, hold = _holdout(rows, 64)
        hermes_train.extend(train)
        hermes_hold.extend(hold)
    log.info("stream %-16s loaded=%d holdout=%d", "hermes", len(hermes_train), len(hermes_hold))
    glaive = _materialize(
        "glaive",
        lambda: load_dataset_retry("glaiveai/glaive-function-calling-v2", None, "train", streaming=True),
        limit=25000,
    )
    folio_all = _materialize("folio", lambda: load_dataset_retry("tasksource/folio", None, "train"))
    folio_train, folio_hold = _holdout(folio_all, 32)
    logiqa2_all = _materialize("logiqa2", lambda: load_dataset_retry("tasksource/logiqa-2.0-nli", None, "train"))
    logiqa2_train, logiqa2_hold = _holdout(logiqa2_all, 64)
    sciq_all = _materialize("sciq", lambda: load_dataset_retry("allenai/sciq", None, "train"))
    sciq_train, sciq_hold = _holdout(sciq_all, 64)
    arc_all = _materialize("arc_challenge", lambda: load_dataset_retry("allenai/ai2_arc", "ARC-Challenge", "train"))
    arc_train, _arc_hold = _holdout(arc_all, 32)
    mmlu_aux = _materialize(
        "mmlu_aux",
        lambda: load_dataset_retry("cais/mmlu", "all", "auxiliary_train", streaming=True),
        limit=15000,
    )
    ot_puzzle, ot_science = [], []
    ot_raw = _materialize(
        "openthoughts_tail",
        lambda: load_dataset_retry("open-thoughts/OpenThoughts-114k", "metadata", "train[104000:]", streaming=False),
    )
    for row in ot_raw:
        dom = str(row.get("domain") or "").lower()
        if dom == "puzzle":
            ot_puzzle.append(row)
        elif dom in ("science", "physics", "chemistry", "biology"):
            ot_science.append(row)
    log.info("stream %-16s loaded=%d | %-16s loaded=%d", "ot_puzzle", len(ot_puzzle), "ot_science", len(ot_science))
    tulu_mix = _materialize(
        "tulu_mix",
        lambda: load_dataset_retry("allenai/tulu-3-sft-mixture", None, "train", streaming=True),
        limit=20000,
    )

    banks = {
        "gsm8k": (gsm_train, lambda row, rng: format_gsm8k_row(row, tokenizer, rng)),
        "math": (math_all, lambda row, rng: format_math_row(row, tokenizer, rng)),
        "tulu_math": (tulu_math, lambda row, rng: format_persona_math_row(row, tokenizer, rng)),
        "ot_puzzle": (ot_puzzle, lambda row, rng: format_openthoughts_row(row, tokenizer, rng)),
        "logiqa2": (logiqa2_train, lambda row, rng: format_logiqa2_row(row, tokenizer, rng)),
        "folio": (folio_train, lambda row, rng: format_folio_row(row, tokenizer, rng)),
        "ot_science": (ot_science, lambda row, rng: format_openthoughts_row(row, tokenizer, rng)),
        "sciq": (sciq_train, lambda row, rng: format_sciq_row(row, tokenizer, rng)),
        "arc_challenge": (arc_train, lambda row, rng: format_arc_row(row, tokenizer, rng)),
        "mmlu_aux": (mmlu_aux, lambda row, rng: format_mmlu_row(row, tokenizer, rng)),
        "tulu_if": (if_train, lambda row, rng: format_if_row(row, tokenizer, rng)),
        "hermes": (hermes_train, lambda row, rng: format_hermes_row(row, tokenizer, rng, repair_tool_rows=repair_tools)),
        "glaive": (glaive, lambda row, rng: format_glaive_row(row, tokenizer, rng, repair_tool_rows=repair_tools)),
        "tulu_mix": (tulu_mix, lambda row, rng: format_tulu_mix_row(row, tokenizer, rng)),
    }
    streams, weights = [], []
    for i, (name, weight) in enumerate(MIX_WEIGHTS):
        if name == "rollouts":
            if args.rollouts_jsonl and Path(args.rollouts_jsonl).is_file():
                streams.append(_stream_local_jsonl(args.rollouts_jsonl, args.seed))
                weights.append(weight)
            else:
                log.warning("stream rollouts missing, dropping weight %.3f", weight)
            continue
        rows, formatter = banks[name]
        if not rows:
            log.warning("stream %s empty, dropping weight %.3f", name, weight)
            continue
        streams.append(_cycle(rows, args.seed + 17 * (i + 1), formatter))
        weights.append(weight)
    if not streams:
        raise RuntimeError("no training streams loaded")
    z = sum(weights)
    weights = [w / z for w in weights]
    log.info("training mix streams=%d weights=%s", len(streams), [round(w, 4) for w in weights])

    ro_it = rollout_batches(tokenizer, streams, weights, args.seq_len, args.batch, args.seed, args.teacher_note, pad_id, args.device)
    # A second pass of the same mix so packed and rollout draws do not share one generator.
    streams2, weights2 = [], []
    for i, (name, weight) in enumerate(MIX_WEIGHTS):
        if name == "rollouts":
            if args.rollouts_jsonl and Path(args.rollouts_jsonl).is_file():
                streams2.append(_stream_local_jsonl(args.rollouts_jsonl, args.seed + 3))
                weights2.append(weight)
            continue
        rows, formatter = banks[name]
        if not rows:
            continue
        streams2.append(_cycle(rows, args.seed + 100 + 17 * (i + 1), formatter))
        weights2.append(weight)
    z2 = sum(weights2)
    weights2 = [w / z2 for w in weights2]
    ord_it = packed_mixed_batches(tokenizer, streams2, weights2, args.seq_len, args.batch, args.seed, args.device)
    ce_it = None
    if args.chat_ce_frac > 0.0:
        if not args.chat_ce_jsonl:
            raise SystemExit(f"--chat-ce-frac={args.chat_ce_frac} requires --chat-ce-jsonl")
        if str(args.chat_ce_jsonl).startswith("hf:"):
            ce_stream = _stream_chat_ce_hf(
                args.chat_ce_jsonl, tokenizer, args.seed,
                preloaded={"allenai/tulu-3-sft-mixture:train": tulu_mix},
            )
        else:
            if not Path(args.chat_ce_jsonl).is_file():
                raise SystemExit(f"--chat-ce-frac={args.chat_ce_frac} requires an existing --chat-ce-jsonl file")
            ce_stream = _stream_chat_ce_jsonl(args.chat_ce_jsonl, tokenizer, args.seed)
        ce_it = chat_ce_batches(tokenizer, ce_stream, args.seq_len, args.batch, pad_id, args.device)
        log.info("chat_ce enabled: frac=%.3f source=%s", args.chat_ce_frac, args.chat_ce_jsonl)

    mixed_it = make_mixed_batch_iter(
        ord_it, ro_it, ce_it, args.grad_accum, args.rollout_frac, args.chat_ce_frac,
        args.seed, smoke_mode=bool(getattr(args, "smoke_mode", False)),
    )

    math_eval_rows = []
    for row in gsm_hold + math_hold + folio_hold + sciq_hold:
        if "question" in row and "answer" in row and "####" in str(row.get("answer", "")):
            out = format_gsm8k_row(row, tokenizer, rng_eval)
        elif "problem" in row and "solution" in row:
            out = format_math_row(row, tokenizer, rng_eval)
        elif "premises" in row:
            out = format_folio_row(row, tokenizer, rng_eval)
        elif "correct_answer" in row:
            out = format_sciq_row(row, tokenizer, rng_eval)
        else:
            out = None
        if out:
            math_eval_rows.append(out)
    packed_eval = _eval_packed(math_eval_rows, tokenizer, args)
    ro_eval = _eval_rollouts(math_eval_rows, tokenizer, args, pad_id)

    tool_rows = []
    for row in hermes_hold:
        native, prompt = format_hermes_variants(row, tokenizer, repair_tool_rows=repair_tools)
        if native:
            tool_rows.append(native)
        if prompt:
            tool_rows.append(prompt)
    for row in if_hold:
        out = format_if_row(row, tokenizer, random.Random(0))
        if out:
            tool_rows.append(out)
    tool_if_eval = _eval_rollouts(tool_rows, tokenizer, args, pad_id)
    log.info(
        "eval batches packed=%d ro=%d tool_if=%d (math/reasoning rows=%d, tool/if rows=%d)",
        len(packed_eval), len(ro_eval), len(tool_if_eval), len(math_eval_rows), len(tool_rows),
    )
    return mixed_it, packed_eval, ro_eval, tool_if_eval


# ---------------------------------------------------------------------------------------- tiny dry-run


class _TinyTokenizer:
    pad_token_id = 298
    SPECIAL = {
        "<|message_tool|>": 288, "<|content_xml|>": 289,
        "<|message_system|>": 290, "<|message_user|>": 291, MESSAGE_MODEL: 292,
        "<|content_text|>": 293, "<|content_thinking|>": 294, END_MESSAGE: 295,
        END_SAMPLING: 296, "<|content_invoke_tool_json|>": 297,
    }

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids, i = [], 0
        while i < len(text):
            hit = next((tok for tok in self.SPECIAL if text.startswith(tok, i)), None)
            if hit is not None:
                ids.append(self.SPECIAL[hit])
                i += len(hit)
            else:
                ids.append(ord(text[i]) % 250)
                i += 1
        return argparse.Namespace(input_ids=ids)

    def apply_chat_template(self, messages, tokenize: bool = False, tools=None, reasoning_effort=0.0) -> str:
        eff = "0" if float(reasoning_effort) == 0.0 else str(float(reasoning_effort))
        out = []
        if tools:
            out.append(f"<|message_system|>tool_declare<|content_xml|>{json.dumps(tools)}{END_MESSAGE}")
        effort_emitted = False
        for m in messages:
            role = m["role"]
            if not effort_emitted and role != "system":
                out.append(f"<|message_system|><|content_text|>Thinking effort level: {eff}{END_MESSAGE}")
                effort_emitted = True
            if role == "system":
                out.append(f"<|message_system|><|content_text|>{m.get('content', '')}{END_MESSAGE}")
            elif role == "user":
                out.append(f"<|message_user|><|content_text|>{m.get('content', '')}{END_MESSAGE}")
            elif role == "tool":
                name = m.get("name") or ""
                out.append(f"<|message_tool|>{name}<|content_text|>{m.get('content', '')}{END_MESSAGE}")
            elif role == "assistant":
                if m.get("reasoning_content"):
                    out.append(f"{MESSAGE_MODEL}<|content_thinking|>{m['reasoning_content']}{END_MESSAGE}")
                if isinstance(m.get("content"), str):
                    out.append(f"{MESSAGE_MODEL}<|content_text|>{m['content']}{END_MESSAGE}")
                for tc in m.get("tool_calls") or []:
                    fn = tc["function"]
                    out.append(
                        f"{MESSAGE_MODEL}{fn['name']}<|content_invoke_tool_json|>"
                        + json.dumps({"name": fn["name"], "args": fn.get("arguments", {})})
                        + END_MESSAGE
                    )
                out.append(END_SAMPLING)
        if not effort_emitted:
            out.append(f"<|message_system|><|content_text|>Thinking effort level: {eff}{END_MESSAGE}")
        return "".join(out)


def tiny_model(args):
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
    cfg = Inkling2LoopTextConfig(
        vocab_size=320, unpadded_vocab_size=300, hidden_size=64, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
        sliding_window_size=16, d_rel=4, rel_extent=32, log_scaling_n_floor=16,
        layer_types=["hybrid_sliding", "hybrid_sliding", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
        n_layers_per_attn_res_block=2, moe_intermediate_size=32, n_routed_experts=16, num_experts_per_tok=8,
        loop_layer_index_start=2, loop_layer_index_end=4, loop_num_passes=3, loop_gate_rank=8,
        eos_token_id=299, pad_token_id=298,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(args.seed)
    model = Inkling2LoopForCausalLM(cfg)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("query") or n.endswith("e_score_correction_bias"):
                p.normal_(0, 0.5)
        model.lm_head.weight.normal_(0, 0.5)
    return model.float(), None


def random_blocks(vocab: int, seq_len: int, seed: int) -> Iterator[list[int]]:
    chain = torch.Generator().manual_seed(12345)
    succ = torch.randint(0, vocab, (vocab, 4), generator=chain)
    g = torch.Generator().manual_seed(seed)
    while True:
        tok = int(torch.randint(0, vocab, (1,), generator=g))
        seq = [tok]
        for _ in range(seq_len - 1):
            tok = int(succ[tok, torch.randint(0, 4, (1,), generator=g)])
            seq.append(tok)
        yield seq


def write_synthetic_qat(parts: Parts, hot_experts: list[list[int]], args, out: Path) -> tuple[Path, Path]:
    """Tiny F32 GGUF whose dense weights already include a run3-style LoRA, plus that LoRA as init-run3.pt."""
    gguf = import_gguf(args.llama_cpp_dir)
    gguf_path = out / "tiny_student.gguf"
    init_path = out / "tiny_run3_init.pt"
    gguf_path.unlink(missing_ok=True)
    init_path.unlink(missing_ok=True)
    mod_of = {module: name for name, module in parts.full.named_modules()}
    trainable = {}
    g = torch.Generator().manual_seed(args.seed + 99)
    writer = gguf.GGUFWriter(str(gguf_path), "inkling2_loop")
    for module, name in list(mod_of.items()):
        if not isinstance(module, LoRALinear) or name == "lm_head":
            continue
        # name is like model.layers.0.self_attn.q_proj.linear
        m = re.search(r"layers\.(\d+)\.(.+)$", name)
        if m is None:
            continue
        layer_idx = int(m.group(1))
        suffix = m.group(2)
        if suffix not in LORA_TARGETS:
            continue
        A = torch.zeros(module.lora_A.shape)
        B = torch.zeros(module.lora_B.shape)
        A[0].uniform_(-0.25, 0.25, generator=g)
        B[:, 0].uniform_(-0.25, 0.25, generator=g)
        trainable[name + ".lora_A"] = A
        trainable[name + ".lora_B"] = B
        w_bf = module.base.weight.detach().to(torch.bfloat16).float()
        # run3 scale is 1 (alpha == rank in the synthetic meta). The GGUF stores the merged weight.
        w_gguf = (w_bf + B @ A).numpy().astype(np.float32)
        writer.add_tensor(f"blk.{layer_idx}.{LORA_TARGETS[suffix]}.weight", np.ascontiguousarray(w_gguf))
    for i, layer in enumerate(parts.text.layers):
        exp = layer.mlp.experts
        hot = hot_experts[i]
        cold = [e for e in range(exp.num_experts) if e not in set(hot)]
        order = list(hot) + cold
        for stem, param in (("ffn_gate_up_exps", exp.gate_up_proj), ("ffn_down_exps", exp.down_proj)):
            base = param.detach().float().cpu().numpy()
            stack = np.empty_like(base)
            for new_i, old_i in enumerate(order):
                stack[new_i] = base[old_i]
            writer.add_tensor(f"blk.{i}.{stem}.weight", np.ascontiguousarray(stack))
            writer.add_tensor(f"blk.{i}.{stem}.scale", np.ones((base.shape[0],), np.float32))
    head = parts.head_owner.lm_head
    head_w = head.base.weight.detach().float().numpy()
    pad = np.zeros((parts.text.config.vocab_size - head_w.shape[0], head_w.shape[1]), np.float32)
    writer.add_tensor("output.weight", np.ascontiguousarray(np.concatenate([head_w, pad])))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    for i, router in enumerate(routers(parts)):
        rname = mod_of[router]
        rank = 4
        A = torch.zeros(rank, router.hidden_dim)
        B = torch.zeros(router.num_experts, rank)
        A[0].uniform_(-0.25, 0.25, generator=g)
        B[:, 0].uniform_(-0.25, 0.25, generator=g)
        trainable[rname + ".lora_A"] = A
        trainable[rname + ".lora_B"] = B
    blob = {
        "trainable": trainable,
        "meta": {"lora_rank": 4, "lora_alpha": 4.0, "router_rank": 4, "router_alpha": 4.0, "mode": "run3"},
        "state": {"step": 0, "seqs": 0, "hours": 0.0},
    }
    torch.save(blob, init_path)
    log.info("wrote synthetic QAT GGUF %s and run3 init %s (%d LoRA tensors)", gguf_path, init_path, len(trainable))
    return gguf_path, init_path


# ---------------------------------------------------------------------------------------- ckpt & training


def parse_archive_steps(spec: str | None) -> tuple[int, ...]:
    if not spec or not spec.strip():
        return ()
    items = [item.strip() for item in spec.split(",")]
    if any(not item for item in items):
        raise ValueError(f"--archive-steps has empty entry in {spec!r}")
    steps: list[int] = []
    for item in items:
        try:
            val = int(item)
        except ValueError as err:
            raise ValueError(f"--archive-steps expects positive integers, got {item!r}") from err
        if val <= 0:
            raise ValueError(f"--archive-steps values must be >= 1, got {val}")
        steps.append(val)
    return tuple(sorted(set(steps)))


def _upload_s3_file(local_path: Path, s3_uri: str, retries: int = 3) -> bool:
    region = os.environ.get("AWS_REGION", "us-east-1")
    cmd = ["aws", "s3", "cp", str(local_path), s3_uri, "--region", region, "--only-show-errors"]
    for attempt in range(retries):
        rc = subprocess.call(cmd)
        if rc == 0:
            return True
        log.warning(
            "S3 archive upload attempt %d/%d failed (rc=%d): %s -> %s",
            attempt + 1, retries, rc, local_path, s3_uri,
        )
        if attempt + 1 < retries:
            time.sleep(min(10, 2 * (attempt + 1)))
    log.error(
        "S3 archive upload failed after %d attempts: %s -> %s (local archive kept)",
        retries, local_path, s3_uri,
    )
    return False


def archive_ckpt(path: Path, step: int, state: dict, archive_s3_prefix: str | None = None) -> Path:
    """Keep an immutable per-step snapshot under ``<path>/archives/step_<step:04d>/`` (local + optional S3)."""
    src_ckpt = path / "ckpt.pt"
    if not src_ckpt.is_file():
        raise FileNotFoundError(f"cannot archive step {step}: {src_ckpt} does not exist")
    step_dir = path / "archives" / f"step_{step:04d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    dst_ckpt = step_dir / "ckpt.pt"
    if (not dst_ckpt.is_file()) or (not os.path.samefile(src_ckpt, dst_ckpt)):
        tmp_ckpt = step_dir / "ckpt.pt.tmp"
        tmp_ckpt.unlink(missing_ok=True)
        try:
            os.link(src_ckpt, tmp_ckpt)
        except OSError:
            shutil.copyfile(src_ckpt, tmp_ckpt)
        os.replace(tmp_ckpt, dst_ckpt)

    state["archived_steps"] = sorted(set(int(s) for s in state.get("archived_steps", [])) | {int(step)})
    dst_state = step_dir / "state.json"
    tmp_state = step_dir / "state.json.tmp"
    tmp_state.write_text(json.dumps(state, indent=1))
    os.replace(tmp_state, dst_state)

    root_tmp = path / "state.json.tmp"
    root_tmp.write_text(json.dumps(state, indent=1))
    os.replace(root_tmp, path / "state.json")

    uploaded = False
    if archive_s3_prefix:
        prefix = archive_s3_prefix.rstrip("/")
        ck_ok = _upload_s3_file(dst_ckpt, f"{prefix}/step_{step:04d}/ckpt.pt")
        st_ok = _upload_s3_file(dst_state, f"{prefix}/step_{step:04d}/state.json")
        uploaded = ck_ok and st_ok
        if uploaded:
            state["archived_steps_s3"] = sorted(set(int(s) for s in state.get("archived_steps_s3", [])) | {int(step)})
            tmp_state.write_text(json.dumps(state, indent=1))
            os.replace(tmp_state, dst_state)
            root_tmp.write_text(json.dumps(state, indent=1))
            os.replace(root_tmp, path / "state.json")
    log.info(
        "archived checkpoint step %d -> %s%s",
        step, dst_ckpt,
        f" (s3={archive_s3_prefix.rstrip('/')}/step_{step:04d}/ ok={uploaded})" if archive_s3_prefix else "",
    )
    return dst_ckpt


def save_ckpt(path: Path, parts: Parts, trainable: dict, hot_experts, opt, sched, state: dict, args) -> None:
    path.mkdir(parents=True, exist_ok=True)
    bias_deltas = {f"blk.{i}.student_bias_delta": r.student_bias_delta.detach().cpu() for i, r in enumerate(routers(parts))}
    tmp = path / "ckpt.pt.tmp"
    meta = {
        "mode": "workingset_v2_qat",
        "n_hot": len(hot_experts[0]),
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "expert_lora_rank": args.expert_lora_rank,
        "expert_lora_alpha": args.expert_lora_alpha,
        "train_small_dense_deltas": bool(args.train_small_dense_deltas),
        "lora_lm_head": bool(args.lora_lm_head),
        "model": args.model,
        "revision": args.revision,
        "gguf_experts_reordered": bool(args.gguf_experts_reordered),
        "student_from_gguf": args.student_from_gguf or "",
    }
    if getattr(args, "chat_ce_frac", 0.0) > 0.0:
        meta["chat_ce_frac"] = float(args.chat_ce_frac)
    if getattr(args, "sim_cecar_layers", None):
        meta["sim_cecar_layers"] = args.sim_cecar_layers
        meta["sim_cecar_prob"] = float(args.sim_cecar_prob)
        meta["sim_cecar_cold_keep"] = float(args.sim_cecar_cold_keep)
        meta["sim_cecar_pin_n"] = int(args.sim_cecar_pin_n)
        if getattr(args, "sim_cecar_mix", None):
            meta["sim_cecar_mix"] = args.sim_cecar_mix
    if getattr(args, "train_loop_gates", False):
        meta["train_loop_gates"] = True
        meta["loop_gate_lora_rank"] = int(getattr(args, "loop_gate_lora_rank", 16))
        meta["loop_gate_lora_alpha"] = float(getattr(args, "loop_gate_lora_alpha", 16.0))
    if getattr(args, "student_pass_mix", None):
        meta["student_pass_mix"] = args.student_pass_mix
    if getattr(args, "repair_tool_rows", False):
        meta["repair_tool_rows"] = True
    if getattr(args, "warm_start_from", None):
        meta["warm_start_from"] = str(args.warm_start_from)
    if getattr(args, "warm_start_zero_cold_bias", False):
        meta["warm_start_zero_cold_bias"] = True
    if getattr(args, "archive_steps", None):
        meta["archive_steps"] = list(parse_archive_steps(args.archive_steps))
    if getattr(args, "early_stop_patience", 0) > 0 or getattr(args, "early_stop_max_unbiased_kl", None) is not None:
        meta["early_stop"] = {
            "after": getattr(args, "early_stop_after", None),
            "patience": int(getattr(args, "early_stop_patience", 0) or 0),
            "max_unbiased_kl": getattr(args, "early_stop_max_unbiased_kl", None),
            "key": getattr(args, "early_stop_key", "eval_sim_cecar_kl"),
            "aux_key": getattr(args, "early_stop_aux_key", None),
            "unbiased_key": getattr(args, "early_stop_unbiased_key", "eval_kl"),
        }
    if getattr(args, "smoke_mode", False):
        meta["smoke_mode"] = True
    torch.save({
        "trainable": {k: v.detach().cpu() for k, v in trainable.items()},
        "bias_deltas": bias_deltas,
        "hot_experts": hot_experts,
        "meta": meta,
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "state": state,
    }, tmp)
    os.replace(tmp, path / "ckpt.pt")
    tmp_st = path / "state.json.tmp"
    tmp_st.write_text(json.dumps(state, indent=1))
    os.replace(tmp_st, path / "state.json")


def load_ckpt(path: Path, parts: Parts, trainable: dict, opt, sched, load_opt: bool = True) -> dict:
    blob = torch.load(path / "ckpt.pt", map_location="cpu", weights_only=False)
    missing = []
    with torch.no_grad():
        for k, v in blob["trainable"].items():
            if k not in trainable:
                missing.append(k)
                continue
            if tuple(trainable[k].shape) != tuple(v.shape):
                raise ValueError(f"resume shape mismatch {k}: ckpt {tuple(v.shape)} vs model {tuple(trainable[k].shape)}")
            trainable[k].copy_(v.to(device=trainable[k].device, dtype=trainable[k].dtype))
        for i, r in enumerate(routers(parts)):
            bk = f"blk.{i}.student_bias_delta"
            if bk in blob.get("bias_deltas", {}):
                r.student_bias_delta.copy_(blob["bias_deltas"][bk].to(r.student_bias_delta.device))
    if missing:
        log.warning("resume ckpt had %d keys not in this model (first=%s)", len(missing), missing[0])
    if load_opt and opt is not None:
        opt.load_state_dict(blob["opt"])
    if load_opt and sched is not None:
        sched.load_state_dict(blob["sched"])
    return blob["state"]


def _group_of(name: str) -> str:
    if _is_small_delta_name(name):
        return "small_dense"
    if "student_weight_delta" in name:
        return "router"
    if "gu_lora_" in name or "dn_lora_" in name:
        return "expert"
    if _is_loop_gate_lora_name(name):
        return "loop_gate"
    if name == "lm_head.lora_A" or name == "lm_head.lora_B" or name.startswith("lm_head."):
        return "lm_head"
    if "lora_" in name:
        return "attn"
    return "other"


def build_optimizer(trainable: dict, args):
    buckets = {"attn": [], "lm_head": [], "expert": [], "loop_gate": [], "router": [], "small_dense": []}
    for name, param in trainable.items():
        buckets[_group_of(name)].append(param)
    lg_lr = getattr(args, "loop_gate_lr", None)
    spec = (
        ("attn", args.lr, args.weight_decay),
        ("lm_head", args.lr, args.weight_decay),
        ("expert", args.expert_lr, args.weight_decay),
        ("loop_gate", args.lr if lg_lr is None else lg_lr, args.weight_decay),
        ("router", args.router_lr, 0.0),
        ("small_dense", args.small_dense_lr, 0.0),
    )
    groups = [{"params": buckets[name], "lr": lr, "weight_decay": wd, "name": name} for name, lr, wd in spec if buckets[name]]
    opt = torch.optim.AdamW(groups, betas=(0.9, args.beta2), eps=1e-8)
    total = max(args.max_steps, 1)

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / max(args.warmup, 1)
        prog = min(1.0, (step - args.warmup) / max(1, total - args.warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def train_step(parts, train_it, opt, sched, trainable, step: int, args, recorder) -> dict:
    opt.zero_grad(set_to_none=True)
    agg: dict[str, float] = {}
    counts: dict[str, int] = {}
    kinds: set[str] = set()
    cold_w = current_cold_weight(step, args)
    has_sim = _has_sim_cecar(parts)
    mix = parse_sim_cecar_mix(getattr(args, "sim_cecar_mix", None)) if has_sim else None
    active_mix_scales = [sc for sc, pr in mix if pr > 0.0] if mix is not None else []
    seen_scales: list[float] = []
    pass_mix = parse_student_pass_mix(getattr(args, "student_pass_mix", None))
    active_pass_counts = [p for p, pr in pass_mix if pr > 0.0] if pass_mix is not None else []
    seen_passes: list[int] = []
    for micro_idx in range(args.grad_accum):
        batch = next(train_it)
        kinds.add(("chat_ce" if batch.kl_off else "rollout") if isinstance(batch, RolloutBatch) else "ordinary")
        if pass_mix is not None:
            if getattr(args, "smoke_mode", False) and step < len(active_pass_counts):
                cur_passes = active_pass_counts[(step + micro_idx) % len(active_pass_counts)]
            else:
                cur_passes = _sample_student_passes(parts, args, mix=pass_mix)
            seen_passes.append(cur_passes)
        else:
            cur_passes = int(getattr(args, "student_passes", 1))
        if mix is not None:
            if getattr(args, "smoke_mode", False) and step < len(active_mix_scales):
                sim_scale = active_mix_scales[step]
            else:
                sim_scale = _sample_sim_cecar_scale(parts, args, mix=mix)
            use_sim = sim_scale > 0.0
            seen_scales.append(sim_scale)
        else:
            if (
                getattr(args, "smoke_mode", False)
                and has_sim
                and getattr(args, "sim_cecar_prob", 0.0) > 0.0
                and step in (0, 2)
            ):
                use_sim = (step == 0) if getattr(args, "sim_cecar_prob", 0.0) < 1.0 else True
            else:
                use_sim = _sample_sim_cecar_flag(parts, args)
            sim_scale = 1.0 if use_sim else 0.0
        with _student_passes_context(parts, cur_passes), sim_cecar_context(
            parts, getattr(args, "sim_cecar_cold_keep", 0.12), seed=args.seed, enabled=use_sim, scale=sim_scale,
        ):
            loss, stats = distill_loss(parts, batch, args, recorder, cold_w, student_passes=cur_passes)
            (loss / args.grad_accum).backward()
        agg["loss"] = agg.get("loss", 0.0) + float(loss.detach()) / args.grad_accum
        for k, v in stats.items():
            agg[k] = agg.get(k, 0.0) + v
            counts[k] = counts.get(k, 0) + 1
    for k, n in counts.items():
        agg[k] /= n
    if mix is not None:
        agg["sim_cecar_scales"] = seen_scales
    if pass_mix is not None:
        agg["student_passes"] = seen_passes
    agg["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(list(trainable.values()), args.clip))
    if getattr(args, "train_loop_gates", False):
        agg["loop_gate_grad_norm"] = _grad_norm(trainable, _is_loop_gate_lora_name)
        agg["loop_msg_query_grad_norm"] = _grad_norm(trainable, _is_loop_msg_query_delta_name)
    agg["batch_kind"] = next(iter(kinds)) if len(kinds) == 1 else "mixed"
    opt.step()
    sched.step()
    agg.update(update_router_workingset(parts, step, args))
    return agg


def _grad_norm(trainable: dict, pred) -> float:
    total = 0.0
    for name, param in trainable.items():
        if pred(name) and param.grad is not None:
            total += float(param.grad.detach().float().norm())
    return total


def dry_run_checks(parts, hot_experts, args, recorder, packed_eval, ro_eval, tool_if_eval, trainable, opt, sched, out: Path) -> None:
    ids = packed_eval[0]
    # Index helper: reordered GGUF position 0 is hot[0], not expert 0.
    assert student_expert_gguf_index(0, hot_experts[0], True) == 0
    assert student_expert_gguf_index(0, hot_experts[0], False) == hot_experts[0][0]
    exp0 = parts.text.layers[0].mlp.experts
    got = exp0.student_hot_gu[0].float()
    ref = exp0.gate_up_proj[hot_experts[0][0]].detach().float()
    other = exp0.gate_up_proj[0].detach().float()
    err_ref = float((got - ref).abs().mean())
    err_other = float((got - other).abs().mean())
    rel = err_ref / max(1e-6, float(ref.abs().mean()))
    log.info("CHECK hot-0 QAT slice matches HF expert %d (rel rms %.4f, closer than expert 0: %s)", hot_experts[0][0], rel, err_ref < err_other)
    assert rel < 0.05, rel
    assert err_ref < err_other

    # 24-layer edge relaxation averages back to the global cold target.
    probe = argparse.Namespace(target_cold_frac=0.065, edge_cold_mult=1.30, start_cold_frac=0.30, cold_ramp_steps=220)
    tgts = [layer_final_target(i, 24, probe) for i in range(24)]
    assert abs(sum(tgts) / 24 - 0.065) < 1e-12
    assert abs(tgts[0] - 0.0845) < 1e-12 and abs(tgts[2] - 0.0611) < 1e-12
    assert abs(current_layer_cold_target(0, 0, 24, probe) - 0.30) < 1e-12
    log.info("CHECK layer-aware cold targets mean=%.4f edge=%.4f mid=%.4f", sum(tgts) / 24, tgts[0], tgts[2])

    with torch.no_grad(), shape(parts, args.teacher_passes, args.teacher_topk, lora=False):
        teacher_before = parts.full(input_ids=ids, use_cache=False).logits
    with torch.no_grad(), shape(parts, args.student_passes, args.student_topk, lora=True):
        student_before = parts.full(input_ids=ids, use_cache=False).logits
    saved_delta = {}
    with torch.no_grad():
        for name, param in parts.full.named_parameters():
            if _is_small_delta_name(name):
                saved_delta[name] = param.detach().clone()
                param.add_(0.25)
    with torch.no_grad(), shape(parts, args.teacher_passes, args.teacher_topk, lora=False):
        teacher_delta = parts.full(input_ids=ids, use_cache=False).logits
    with torch.no_grad(), shape(parts, args.student_passes, args.student_topk, lora=True):
        student_delta = parts.full(input_ids=ids, use_cache=False).logits
    tdiff = float((teacher_before - teacher_delta).abs().max())
    sdiff = float((student_before - student_delta).abs().max())
    log.info("CHECK teacher invariant to student_delta += 0.25: max|diff| = %.3g (student moved %.3g)", tdiff, sdiff)
    assert tdiff == 0.0, tdiff
    assert sdiff > 0.0 and math.isfinite(sdiff)
    with torch.no_grad():
        named = dict(parts.full.named_parameters())
        for name, value in saved_delta.items():
            named[name].copy_(value)

    saved, saved_b = {}, {}
    saved_base, saved_hot = [], []
    with torch.no_grad():
        for name, param in parts.full.named_parameters():
            if "lora_B" in name or "student_weight_delta" in name or _is_small_delta_name(name):
                saved[name] = param.detach().clone()
                param.add_(0.25)
        for i, r in enumerate(routers(parts)):
            saved_b[i] = r.student_bias_delta.clone()
            r.student_bias_delta.add_(-0.5)
        for module in parts.full.modules():
            if isinstance(module, LoRALinear) and module.student_kind == "dense":
                saved_base.append((module, module.student_base.detach().clone()))
                module.student_base.add_(0.25)
        for layer in parts.text.layers:
            exp = layer.mlp.experts
            if getattr(exp, "student_hot_gu", None) is not None:
                saved_hot.append((exp, exp.student_hot_gu.q.detach().clone(), exp.student_hot_dn.q.detach().clone()))
                exp.student_hot_gu.q.bitwise_xor_(torch.tensor(0x0F, dtype=torch.int8, device=exp.student_hot_gu.q.device))
                exp.student_hot_dn.q.bitwise_xor_(torch.tensor(0x0F, dtype=torch.int8, device=exp.student_hot_dn.q.device))
    with torch.no_grad(), shape(parts, args.teacher_passes, args.teacher_topk, lora=False):
        teacher_all = parts.full(input_ids=ids, use_cache=False).logits
    with torch.no_grad():
        named = dict(parts.full.named_parameters())
        for name, value in saved.items():
            named[name].copy_(value)
        for i, r in enumerate(routers(parts)):
            r.student_bias_delta.copy_(saved_b[i])
        for module, value in saved_base:
            module.student_base.copy_(value)
        for exp, gu, dn in saved_hot:
            exp.student_hot_gu.q.copy_(gu)
            exp.student_hot_dn.q.copy_(dn)
    tdiff = float((teacher_before - teacher_all).abs().max())
    log.info("CHECK teacher invariant to QAT base + LoRA + router + bias + small-dense: max|diff| = %.3g", tdiff)
    assert tdiff == 0.0, tdiff

    saved_sim = [
        (r.sim_cecar_bonus, r.sim_cecar_pin_n, r._sim_pin_mask_cpu.clone(), r._sim_unpinned_idx_cpu.clone(), r._sim_cached_f.clone())
        for r in routers(parts)
    ]
    for r in routers(parts):
        r.sim_cecar_bonus = 0.0
    try:
        rargs = argparse.Namespace(**{
            **vars(args),
            "lr": 3e-3, "expert_lr": 3e-3, "router_lr": 5e-3, "small_dense_lr": 3e-3,
            "max_steps": 40, "warmup": 2, "cold_loss": 0.5, "cold_loss_warmup": 1,
            "start_cold_frac": 0.20, "target_cold_frac": 0.05, "cold_ramp_steps": 15,
            "cold_bias_gamma": 0.08, "cold_bias_min": -0.75, "balance_gamma": 0.005, "reverse_kl": 0.0,
            "sim_cecar_prob": 0.0, "sim_cecar_mix": None, "student_pass_mix": None,
        })
        set_resting_shape(parts, rargs.student_passes, rargs.student_topk)
        trainable = freeze_and_select(parts)
        opt, sched = build_optimizer(trainable, rargs)
        expected_groups = 6 if getattr(rargs, "train_loop_gates", False) else 5
        assert len(opt.param_groups) == expected_groups, [g.get("name") for g in opt.param_groups]
        fixed_batch = packed_eval[0]
        ev_before = evaluate(parts, packed_eval, ro_eval, rargs, recorder, tool_if_eval)
        assert "eval_tool_if_kl" in ev_before
        opt.zero_grad(set_to_none=True)
        loss0, stats0 = distill_loss(parts, fixed_batch, rargs, recorder, 0.5)
        assert "cold_mass" in stats0 and loss0.requires_grad
        loss0.backward()
        group_pred = {
            "attn": lambda n: _group_of(n) == "attn" and n.endswith("lora_B"),
            "lm_head": lambda n: _group_of(n) == "lm_head" and n.endswith("lora_B"),
            "expert": lambda n: "gu_lora_B" in n or "dn_lora_B" in n,
            "router": lambda n: "student_weight_delta" in n,
            "small_dense": _is_small_delta_name,
        }
        for name, pred in group_pred.items():
            gn = _grad_norm(trainable, pred)
            log.info("CHECK grad norm [%s] = %.4f", name, gn)
            assert gn > 0.0 and math.isfinite(gn), f"zero/bad grad on {name}: {gn}"
        for tag in ("gu_lora_B", "dn_lora_B"):
            gn = _grad_norm(trainable, lambda n, tag=tag: tag in n)
            assert gn > 0.0 and math.isfinite(gn), tag
        opt.zero_grad(set_to_none=True)
        LoRAState.collect_cold_loss = True
        try:
            parts.text(input_ids=fixed_batch, use_cache=False)
            cl_only = pop_cold_loss(parts)
        finally:
            LoRAState.collect_cold_loss = False
        assert cl_only is not None and cl_only.requires_grad
        cl_only.backward()
        rtr_cold_gn = _grad_norm(trainable, lambda n: "student_weight_delta" in n)
        log.info("CHECK cold_loss-only grad norm on student_weight_delta = %.4f", rtr_cold_gn)
        assert rtr_cold_gn > 0.0 and math.isfinite(rtr_cold_gn)
        opt.zero_grad(set_to_none=True)
        l0 = float(loss0.detach())
        for st in range(35):
            train_step(parts, itertools.repeat(fixed_batch), opt, sched, trainable, st, rargs, recorder)
        ev_after = evaluate(parts, [fixed_batch], [], rargs, recorder, [])
        with torch.no_grad():
            l1 = float(distill_loss(parts, fixed_batch, rargs, recorder, 0.5)[0])
        log.info(
            "CHECK WSD overfit & concentration: loss %.4f->%.4f | cold_pct %.1f%%->%.1f%%",
            l0, l1, ev_before["eval_cold_pct"], ev_after["eval_cold_pct"],
        )
        assert l1 < 0.55 * l0, f"overfit failed: {l0:.4f} -> {l1:.4f}"
        assert ev_after["eval_cold_pct"] <= 10.0, f"cold concentration failed: {ev_before} -> {ev_after}"
        assert float(routers(parts)[0].student_bias_delta.min()) >= rargs.cold_bias_min - 1e-6

        worst_rel = quantize_hf_experts_int8(parts, args.device)
        log.info("CHECK quantize_hf_experts_int8 worst_rel=%.4f", worst_rel)
        assert worst_rel < 0.03
        stats = train_step(parts, itertools.repeat(fixed_batch), opt, sched, trainable, 36, rargs, recorder)
        assert math.isfinite(stats["loss"]) and stats["grad_norm"] > 0
        log.info("CHECK int8 WSD train step: loss=%.4f cold_pct=%.1f%%", stats["loss"], stats["cold_pct"])

        resume_state = {"step": 123, "seqs": 456, "hours": 0.25}
        save_ckpt(out, parts, trainable, hot_experts, opt, sched, resume_state, args)
        snap = {k: v.detach().clone() for k, v in trainable.items()}
        bias_snap = [r.student_bias_delta.detach().clone() for r in routers(parts)]
        with torch.no_grad():
            for param in trainable.values():
                param.add_(0.5)
            for r in routers(parts):
                r.student_bias_delta.add_(0.25)
        restored = load_ckpt(out, parts, trainable, opt, sched)
        for key, value in snap.items():
            if not torch.equal(trainable[key], value):
                raise AssertionError(f"resume mismatch on {key}")
        for router, saved_bias in zip(routers(parts), bias_snap):
            assert torch.equal(router.student_bias_delta, saved_bias)
        assert restored["step"] == 123 and restored["seqs"] == 456
        log.info("CHECK resume restored step=%d seqs=%d tensors=%d bias=%d", restored["step"], restored["seqs"], len(snap), len(bias_snap))

        # Phase 1 path 2: opt-in Glaive tool-row repair (default preserves legacy; repair closes <tool_call>, drops bad/orphan).
        tiny_tok = _TinyTokenizer()
        glaive_unclosed = {
            "system": 'SYSTEM: Use functions if required - {"name": "add", "description": "add", "parameters": {"type": "object", "properties": {"a": {"type": "number"}}}}',
            "chat": 'USER: Add 2?\nASSISTANT: <functioncall> {"name": "add", "arguments": "{\\"a\\": 2}"} <|endoftext|>\nFUNCTION RESPONSE: {"r": 2}\nASSISTANT: Done. <|endoftext|>',
        }
        g_nat_def, g_prm_def = format_glaive_variants(glaive_unclosed, tiny_tok)
        assert g_nat_def is not None and g_prm_def is not None and "<functioncall>" in g_prm_def["text"].lower()
        g_nat, g_prm = format_glaive_variants(glaive_unclosed, tiny_tok, repair_tool_rows=True)
        assert g_nat is not None and g_prm is not None
        assert "<tool_call>" in g_prm["text"] and "</tool_call>" in g_prm["text"]
        assert _tags_balanced(g_prm["text"]) and _tags_balanced(g_nat["text"])
        assert "<functioncall>" not in g_prm["text"].lower() and "<functioncall>" not in g_nat["text"].lower()
        glaive_bad = {
            "system": glaive_unclosed["system"],
            "chat": 'USER: Add 2?\nASSISTANT: <functioncall> {"name": "add", "arguments": "{\'a\': 2}"}\nFUNCTION RESPONSE: {"r": 2}\nASSISTANT: Done.',
        }
        assert format_glaive_variants(glaive_bad, tiny_tok, repair_tool_rows=True) == (None, None)
        glaive_orphan = {
            "system": glaive_unclosed["system"],
            "chat": 'USER: Add 2?\nASSISTANT: Let me check.\nFUNCTION RESPONSE: {"r": 2}\nASSISTANT: Done.',
        }
        assert format_glaive_variants(glaive_orphan, tiny_tok, repair_tool_rows=True) == (None, None)
        log.info("CHECK Glaive repair (opt-in): closed <tool_call>, zero <functioncall>, bad/orphan rows dropped")

        # Phase 1 path 1: KL-off chat CE at effort 0.0 (excludes tools & thinking, no teacher forward, zeroable cold-bias CLI).
        zero_cli = parse_args(["--cold-loss", "0", "--cold-bias-gamma", "0", "--cold-bias-min", "0", "--balance-gamma", "0"])
        assert zero_cli.cold_loss == 0.0 and zero_cli.cold_bias_gamma == 0.0 and zero_cli.cold_bias_min == 0.0 and zero_cli.balance_gamma == 0.0
        assert format_chat_ce_row(
            {"messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": '<tool_call>{"name":"f","arguments":{}}</tool_call>'},
                {"role": "tool", "content": '{"x":1}'},
                {"role": "assistant", "content": "done"},
            ]},
            tiny_tok,
        ) is None
        think_text = (
            f"<|message_system|><|content_text|>Thinking effort level: 0.9{END_MESSAGE}"
            f"<|message_user|><|content_text|>hi{END_MESSAGE}"
            f"{MESSAGE_MODEL}{CONTENT_THINKING}secret{END_MESSAGE}"
            f"{MESSAGE_MODEL}{CONTENT_TEXT}yo{END_MESSAGE}{END_SAMPLING}"
        )
        assert format_chat_ce_row({"text": think_text}, tiny_tok) is None
        think_item = prepare_chat_ce(think_text, tiny_tok, 128)
        assert think_item is not None
        t_ids_c, t_mask_c = think_item
        assert sum(t_mask_c) == 5 and tiny_tok.SPECIAL[CONTENT_THINKING] not in [t_ids_c[p + 1] for p, m in enumerate(t_mask_c) if m]
        ce_path = out / "tiny_chat_ce.jsonl"
        ce_rows = [
            {"messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "yo"},
                {"role": "user", "content": "ok"},
                {"role": "assistant", "content": "yes"},
            ]}
            for _ in range(4)
        ]
        ce_path.write_text("\n".join(json.dumps(r) for r in ce_rows) + "\n")
        ce_fmt = format_chat_ce_row(ce_rows[0], tiny_tok)
        assert ce_fmt is not None and "Thinking effort level: 0" in ce_fmt["text"] and "<|content_thinking|>" not in ce_fmt["text"]
        ce_item = prepare_chat_ce(ce_fmt["text"], tiny_tok, 64)
        assert ce_item is not None
        ce_ids, ce_mask = ce_item
        assert sum(ce_mask) == 11
        usr_id = tiny_tok.SPECIAL["<|message_user|>"]
        for pos, tok_id in enumerate(ce_ids):
            if tok_id == usr_id:
                assert not ce_mask[pos]
                if pos > 0:
                    assert not ce_mask[pos - 1]
        ce_batch = next(chat_ce_batches(tiny_tok, _stream_chat_ce_jsonl(str(ce_path), tiny_tok, args.seed), 64, args.batch, tiny_tok.pad_token_id, args.device))
        assert ce_batch.kl_off and int(ce_batch.t_ids.numel()) == 0
        zero_args = argparse.Namespace(**{
            **vars(rargs),
            "cold_loss": 0.0, "cold_bias_gamma": 0.0, "cold_bias_min": 0.0, "balance_gamma": 0.0,
            "sim_cecar_prob": 0.0, "smoke_mode": False,
        })
        with torch.no_grad():
            for r in routers(parts):
                r.student_bias_delta.zero_()
        orig_tf = globals()["teacher_forward"]
        tf_calls = 0

        def _count_tf(*a, **kw):
            nonlocal tf_calls
            tf_calls += 1
            return orig_tf(*a, **kw)

        globals()["teacher_forward"] = _count_tf
        try:
            ce_stats = train_step(parts, itertools.repeat(ce_batch), opt, sched, trainable, 0, zero_args, recorder)
        finally:
            globals()["teacher_forward"] = orig_tf
        assert tf_calls == 0, f"teacher_forward called {tf_calls} times on kl_off batch"
        assert ce_stats["batch_kind"] == "chat_ce" and "chat_ce" in ce_stats
        assert "layer_mse" not in ce_stats and "ro_kl" not in ce_stats and "cold_mass" not in ce_stats
        assert math.isfinite(ce_stats["loss"]) and ce_stats["grad_norm"] > 0.0
        assert all(float(r.student_bias_delta.abs().max()) == 0.0 for r in routers(parts))
        log.info("CHECK chat_ce (kl_off=True, effort=0.0): loss=%.4f tf_calls=%d zero_cold_bias=OK", ce_stats["loss"], tf_calls)

        # Phase 1 path 3: Sim-CECAR selection-only bonus, separate pin_n mask (< hot_n), unbiased weights, ring, teacher invariance, dual eval.
        n_lay = len(routers(parts))
        ev_off = evaluate(parts, packed_eval, ro_eval, zero_args, recorder, tool_if_eval)
        assert "eval_sim_cecar_kl" not in ev_off
        with torch.no_grad(), shape(parts, args.teacher_passes, args.teacher_topk, lora=False):
            t_ref = parts.full(input_ids=ids, use_cache=False).logits
        configure_sim_cecar(parts, ",".join(["20.0"] * n_lay), pin_n=4)
        r0 = routers(parts)[0]
        assert int(r0.hot_mask.sum().item()) == 6 and len(parts.text.layers[0].mlp.experts._g2l_py) == 6
        assert int(r0._sim_pin_mask_cpu.sum().item()) == 4 and len(r0._sim_unpinned_idx_cpu) == 12
        test_h = torch.randn(2, 8, r0.hidden_dim, device=args.device, dtype=torch.float32)
        with torch.no_grad():
            with sim_cecar_context(parts, cold_keep=0.0, gen=torch.Generator().manual_seed(11), enabled=True):
                assert int(r0._sim_cached_f.sum().item()) == 4
                logits_sim, w_sim, idx_sim = r0(test_h)
                assert bool(r0._sim_pin_mask_cpu[idx_sim.cpu()].all().item()), "large sim-cecar bonus must select pinned experts only"
                sc = r0.score_fn(logits_sim)
                exp_w = sc.gather(1, idx_sim)
                exp_w = exp_w / (exp_w.sum(dim=-1, keepdim=True) + 1e-20) * r0.routed_scaling_factor
                assert float((w_sim - exp_w).abs().max().item()) < 1e-6, "sim-cecar must keep unbiased weights"
            with sim_cecar_context(parts, cold_keep=0.25, gen=torch.Generator().manual_seed(12), enabled=True):
                exp_cached = 4 + int(round(0.25 * len(r0._sim_unpinned_idx_cpu)))
                assert int(r0._sim_cached_f.sum().item()) == exp_cached
                assert bool((r0._sim_cached_f[r0._sim_pin_mask_cpu.to(r0._sim_cached_f.device)] == 1.0).all().item())
            with sim_cecar_context(parts, cold_keep=0.12, gen=torch.Generator().manual_seed(13), enabled=True):
                with shape(parts, args.teacher_passes, args.teacher_topk, lora=False):
                    t_sim = parts.full(input_ids=ids, use_cache=False).logits
        assert float((t_ref - t_sim).abs().max().item()) == 0.0, "teacher must be invariant to sim-cecar"
        sim_args = argparse.Namespace(**{
            **vars(zero_args),
            "sim_cecar_layers": ",".join(["0.35"] * n_lay),
            "sim_cecar_prob": 1.0,
            "sim_cecar_cold_keep": 0.12,
            "sim_cecar_pin_n": 4,
        })
        configure_sim_cecar(parts, sim_args.sim_cecar_layers, pin_n=sim_args.sim_cecar_pin_n)
        ev_sim = evaluate(parts, packed_eval, ro_eval, sim_args, recorder, tool_if_eval)
        assert ev_sim["eval_kl"] == ev_off["eval_kl"]
        for key in (
            "eval_sim_cecar_kl", "eval_sim_cecar_ro_kl", "eval_sim_cecar_tool_if_kl",
            "eval_sim_cecar_cold_pct", "eval_sim_cecar_cold_per_tok",
            "eval_sim_cecar_unpinned_pct", "eval_sim_cecar_unpinned_per_tok",
        ):
            assert key in ev_sim and math.isfinite(ev_sim[key]), (key, ev_sim)
        opt.zero_grad(set_to_none=True)
        with sim_cecar_context(parts, sim_args.sim_cecar_cold_keep, gen=torch.Generator().manual_seed(21), enabled=True):
            l_ck, _ = distill_loss(parts, fixed_batch, sim_args, recorder, 0.0)
            l_ck.backward()
        g_ck = {k: p.grad.detach().clone() for k, p in trainable.items() if p.grad is not None}
        parts.full.activation_checkpointing_disable()
        try:
            opt.zero_grad(set_to_none=True)
            with sim_cecar_context(parts, sim_args.sim_cecar_cold_keep, gen=torch.Generator().manual_seed(21), enabled=True):
                l_nck, _ = distill_loss(parts, fixed_batch, sim_args, recorder, 0.0)
                l_nck.backward()
            g_nck = {k: p.grad.detach().clone() for k, p in trainable.items() if p.grad is not None}
        finally:
            if args.grad_ckpt:
                parts.full.activation_checkpointing_enable({"use_reentrant": False})
        assert abs(float(l_ck.detach()) - float(l_nck.detach())) < 1e-5
        assert g_ck and set(g_ck) == set(g_nck)
        max_gdiff = max(float((g_ck[k] - g_nck[k]).abs().max()) for k in g_ck)
        assert max_gdiff < 1e-4, f"sim-cecar grad_ckpt mismatch: {max_gdiff}"
        sim_step = train_step(parts, itertools.repeat(fixed_batch), opt, sched, trainable, 1, sim_args, recorder)
        assert sim_step["sim_cecar"] == 1.0 and math.isfinite(sim_step["loss"]) and sim_step["grad_norm"] > 0.0
        log.info(
            "CHECK sim-cecar (pin_n=4, hot=6): unbiased_kl=%.4f sim_kl=%.4f cold=%.1f%%->%.1f%% ckpt_gdiff=%.2e",
            ev_sim["eval_kl"], ev_sim["eval_sim_cecar_kl"], ev_sim["eval_cold_pct"], ev_sim["eval_sim_cecar_cold_pct"], max_gdiff,
        )

        # Gate review §1-2 check 1: per-batch sim-cecar mixture & multi-scale evaluate().
        mix_spec = "1.0:0.5,0.5:0.3,0.0:0.2"
        mix_parsed = parse_sim_cecar_mix(mix_spec)
        assert mix_parsed is not None and len(mix_parsed) == 3
        with torch.no_grad():
            _, _, idx_unb = r0(test_h)
            with sim_cecar_context(parts, cold_keep=0.12, gen=torch.Generator().manual_seed(31), enabled=True, scale=0.0):
                _, _, idx_s0 = r0(test_h)
            assert torch.equal(torch.sort(idx_unb, dim=-1).values, torch.sort(idx_s0, dim=-1).values)
            with sim_cecar_context(parts, cold_keep=0.12, gen=torch.Generator().manual_seed(31), enabled=True, scale=0.5):
                assert LoRAState.sim_cecar and abs(LoRAState.sim_cecar_scale - 0.5) < 1e-6
        mix_args = argparse.Namespace(**{**vars(sim_args), "sim_cecar_prob": 0.0, "sim_cecar_mix": mix_spec})
        ev_mix = evaluate(parts, packed_eval, ro_eval, mix_args, recorder, tool_if_eval)
        assert ev_mix["eval_sim_cecar_s0p0_kl"] == ev_mix["eval_kl"]
        assert ev_mix["eval_sim_cecar_s1p0_kl"] == ev_mix["eval_sim_cecar_kl"]
        assert ev_mix["eval_sim_cecar_s0p0_tool_if_kl"] == ev_mix["eval_tool_if_kl"]
        assert ev_mix["eval_sim_cecar_s1p0_tool_if_kl"] == ev_mix["eval_sim_cecar_tool_if_kl"]
        for tag in ("0p0", "0p5", "1p0"):
            for metric in ("kl", "ro_kl", "tool_if_kl"):
                key = f"eval_sim_cecar_s{tag}_{metric}"
                assert key in ev_mix and math.isfinite(ev_mix[key]), (key, ev_mix)
        drawn_scales = {_sample_sim_cecar_scale(parts, mix_args, mix=mix_parsed) for _ in range(200)}
        assert drawn_scales == {0.0, 0.5, 1.0}, drawn_scales
        mix_step = train_step(parts, itertools.repeat(fixed_batch), opt, sched, trainable, 2, mix_args, recorder)
        assert "sim_cecar_scale" in mix_step and "sim_cecar_scales" in mix_step
        assert math.isfinite(mix_step["loss"]) and mix_step["grad_norm"] > 0.0
        log.info(
            "CHECK sim-cecar-mix (%s): s0p0=%.4f s0p5=%.4f s1p0=%.4f (tool_if: %.4f / %.4f / %.4f)",
            mix_spec, ev_mix["eval_sim_cecar_s0p0_kl"], ev_mix["eval_sim_cecar_s0p5_kl"], ev_mix["eval_sim_cecar_s1p0_kl"],
            ev_mix["eval_sim_cecar_s0p0_tool_if_kl"], ev_mix["eval_sim_cecar_s0p5_tool_if_kl"], ev_mix["eval_sim_cecar_s1p0_tool_if_kl"],
        )

        # Gate review §1-2 check 2: warm-start cold-bias zeroing runs AFTER reconstruction self-check & re-evaluates KL.
        saved_b_zero = [r.student_bias_delta.detach().clone() for r in routers(parts)]
        saved_e_bias = [r.e_score_correction_bias.detach().clone() for r in routers(parts)]
        try:
            with torch.no_grad():
                for r in routers(parts):
                    r.student_bias_delta[~r.hot_mask] = -0.25
                    n_h = int(r.hot_mask.sum().item())
                    r.student_bias_delta[r.hot_mask] = torch.linspace(-0.05, 0.05, n_h, device=r.student_bias_delta.device)
            hot_before = [r.student_bias_delta[r.hot_mask].detach().clone() for r in routers(parts)]
            ev_pre_z = evaluate(parts, packed_eval, ro_eval, mix_args, recorder, tool_if_eval)
            verify_warm_start_eval(ev_pre_z, ev_pre_z["eval_kl"], 1e-4, "dry-run-pre-zero")
            zinfo = zero_warm_start_cold_bias(parts)
            assert zinfo["cold_bias_mean_before"] <= -0.24
            for r, hb, eb in zip(routers(parts), hot_before, saved_e_bias):
                assert float(r.student_bias_delta[~r.hot_mask].abs().max().item()) == 0.0
                assert torch.equal(r.student_bias_delta[r.hot_mask], hb)
                assert torch.equal(r.e_score_correction_bias, eb)
            ev_post_z = evaluate(parts, packed_eval, ro_eval, mix_args, recorder, tool_if_eval)
            assert math.isfinite(ev_post_z["eval_kl"])
            log.info("CHECK warm-start-zero-cold-bias: pre_kl=%.4f -> post_kl=%.4f", ev_pre_z["eval_kl"], ev_post_z["eval_kl"])
        finally:
            with torch.no_grad():
                for r, sb in zip(routers(parts), saved_b_zero):
                    r.student_bias_delta.copy_(sb)

        # Gate review §1-2 check 3: --archive-steps preserves immutable per-step checkpoints across rolling overwrites.
        assert parse_archive_steps("60,120,180,240,360") == (60, 120, 180, 240, 360)
        arch_dir = out / "_dry_run_archive_check"
        k0 = next(iter(trainable))
        v60 = trainable[k0].detach().clone()
        try:
            st60 = {"step": 60, "seqs": 480, "hours": 0.5}
            save_ckpt(arch_dir, parts, trainable, hot_experts, opt, sched, st60, args)
            p60 = archive_ckpt(arch_dir, 60, st60)
            with torch.no_grad():
                trainable[k0].add_(0.25)
            st120 = {"step": 120, "seqs": 960, "hours": 1.0, "archived_steps": list(st60["archived_steps"])}
            save_ckpt(arch_dir, parts, trainable, hot_experts, opt, sched, st120, args)
            p120 = archive_ckpt(arch_dir, 120, st120)
            b60 = torch.load(p60, map_location="cpu", weights_only=False)
            b120 = torch.load(p120, map_location="cpu", weights_only=False)
            broll = torch.load(arch_dir / "ckpt.pt", map_location="cpu", weights_only=False)
            assert b60["state"]["step"] == 60 and torch.equal(b60["trainable"][k0], v60.cpu())
            assert b120["state"]["step"] == 120 and not torch.equal(b120["trainable"][k0], v60.cpu())
            assert broll["state"]["step"] == 120 and torch.equal(broll["trainable"][k0], b120["trainable"][k0])
            log.info("CHECK archive-steps: step_0060 preserved independently of rolling overwrite to step_0120")
        finally:
            with torch.no_grad():
                trainable[k0].copy_(v60)
            shutil.rmtree(arch_dir, ignore_errors=True)

        # Gate review §1-2 check 4: early-stop rule on sim-routing KLs + unbiased KL cap.
        es_args = argparse.Namespace(early_stop_after=120, early_stop_patience=2, early_stop_max_unbiased_kl=0.285)
        es = init_early_stop_state({"eval_sim_cecar_kl": 0.30, "eval_sim_cecar_tool_if_kl": 0.25}, has_sim=True, has_tool_if=True)
        assert update_early_stop(es, {"eval_kl": 0.35, "eval_sim_cecar_kl": 0.35, "eval_sim_cecar_tool_if_kl": 0.35}, 80, es_args) is None
        assert update_early_stop(es, {"eval_kl": 0.26, "eval_sim_cecar_kl": 0.31, "eval_sim_cecar_tool_if_kl": 0.22}, 120, es_args) is None
        assert es["stall_count"] == 0
        assert update_early_stop(es, {"eval_kl": 0.26, "eval_sim_cecar_kl": 0.31, "eval_sim_cecar_tool_if_kl": 0.23}, 160, es_args) is None
        assert es["stall_count"] == 1
        stall_msg = update_early_stop(es, {"eval_kl": 0.26, "eval_sim_cecar_kl": 0.32, "eval_sim_cecar_tool_if_kl": 0.24}, 200, es_args)
        assert stall_msg is not None and "stalled" in stall_msg
        cap_msg = update_early_stop(
            init_early_stop_state({"eval_sim_cecar_kl": 0.30, "eval_sim_cecar_tool_if_kl": 0.25}, has_sim=True, has_tool_if=True),
            {"eval_kl": 0.290, "eval_sim_cecar_kl": 0.25, "eval_sim_cecar_tool_if_kl": 0.20}, 120, es_args,
        )
        assert cap_msg is not None and "unbiased eval_kl" in cap_msg
        log.info("CHECK early-stop rule: gate=120 patience=2 max_unbiased_kl=0.285 OK")

        # Phase 2 checks: student-pass-mix, dual 1p/2p eval with visit-aware cold_per_tok, layer_mse 1p filtering, KL matrix.
        p2_args = argparse.Namespace(**{**vars(mix_args), "student_pass_mix": "2:0.65,1:0.35"})
        ev_p2 = evaluate(parts, packed_eval, ro_eval, p2_args, recorder, tool_if_eval)
        assert ev_p2["eval_p1_kl"] == ev_p2["eval_kl"] and ev_p2["eval_p1_sim_cecar_kl"] == ev_p2["eval_sim_cecar_kl"]
        assert "eval_p2_kl" in ev_p2 and "eval_p2_sim_cecar_kl" in ev_p2
        assert math.isfinite(ev_p2["eval_p2_kl"]) and math.isfinite(ev_p2["eval_p2_sim_cecar_kl"])
        assert layer_visits_for_passes(parts, 1) == len(parts.text.layers)
        assert layer_visits_for_passes(parts, 2) == len(parts.text.layers) + (parts.loop_end - parts.loop_start)
        assert _layer_mse_allowed_layers(parts, 1, 3) == {0, 1, 4, 5}
        assert _layer_mse_allowed_layers(parts, 2, 3) is None
        mat = evaluate_kl_matrix(parts, packed_eval, ro_eval, p2_args, tool_if_eval)
        assert set(mat["packed"]) == {"t1_s1", "t1_s2", "t2_s1", "t2_s2", "t3_s1", "t3_s2"}
        log.info("CHECK phase2 dual eval & KL matrix: p1=%.4f p2=%.4f t3_s2=%.4f", ev_p2["eval_p1_kl"], ev_p2["eval_p2_kl"], mat["packed"]["t3_s2"])
    finally:
        for r, (b, pn, pm, ui, cf) in zip(routers(parts), saved_sim):
            r.sim_cecar_bonus = b
            r.sim_cecar_pin_n = pn
            r._sim_pin_mask_cpu = pm
            r._sim_unpinned_idx_cpu = ui
            r._sim_cached_f.copy_(cf)
    log.info("DRY RUN PASSED ALL CHECKS")


EVAL_PROMPTS = [
    "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
    "If 3 machines make 3 widgets in 3 minutes, how many minutes does it take 100 machines to make 100 widgets?",
    "Write a 2-sentence warm reply to a friend who just passed their driving test.",
]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_argument
    a("--dry-run-tiny", action="store_true")
    a("--verify-formats", action="store_true")
    a("--smoke-mode", action="store_true")
    a("--kl-matrix-only", action="store_true")
    a("--model", default=MODEL_ID)
    a("--revision", default=MODEL_REVISION)
    a("--device", default=None)
    a("--hot-plan", default=None)
    a("--out", default=None)
    a("--resume", action="store_true")
    a("--init-from", default=None)
    a("--warm-start-from", default=None)
    a("--warm-start-expect-kl", type=float, default=None)
    a("--warm-start-kl-tol", type=float, default=0.03)
    a("--warm-start-zero-cold-bias", action=argparse.BooleanOptionalAction, default=False)
    a("--student-from-gguf", default=None)
    a("--llama-cpp-dir", default=str(Path(__file__).resolve().parent.parent / "llama.cpp"))
    a("--gguf-experts-reordered", action=argparse.BooleanOptionalAction, default=True)
    a("--gguf-includes-init-dense", action=argparse.BooleanOptionalAction, default=None)
    a("--train-small-dense-deltas", action=argparse.BooleanOptionalAction, default=True)
    a("--train-loop-gates", action=argparse.BooleanOptionalAction, default=False)
    a("--loop-gate-lora-rank", type=int, default=16)
    a("--loop-gate-lora-alpha", type=float, default=16.0)
    a("--loop-gate-lr", type=float, default=None)
    a("--experts-int8-from-hf", action=argparse.BooleanOptionalAction, default=True)
    a("--max-hours", type=float, default=4.0)
    a("--max-steps", type=int, default=None)
    a("--seq-len", type=int, default=1024)
    a("--batch", type=int, default=2)
    a("--grad-accum", type=int, default=4)
    a("--lr", type=float, default=8e-5)
    a("--expert-lr", type=float, default=1.8e-4)
    a("--router-lr", type=float, default=1.2e-4)
    a("--small-dense-lr", type=float, default=5e-5)
    a("--balance-gamma", type=float, default=0.001)
    a("--cold-loss", type=float, default=0.08)
    a("--cold-loss-warmup", type=int, default=60)
    a("--start-cold-frac", type=float, default=0.30)
    a("--target-cold-frac", type=float, default=0.065)
    a("--edge-cold-mult", type=float, default=1.30)
    a("--cold-ramp-steps", type=int, default=220)
    a("--cold-bias-gamma", type=float, default=0.005)
    a("--cold-bias-min", type=float, default=-0.75)
    a("--rollout-frac", type=float, default=0.50)
    a("--warmup", type=int, default=25)
    a("--weight-decay", type=float, default=0.0)
    a("--clip", type=float, default=1.0)
    a("--beta2", type=float, default=0.99)
    a("--seed", type=int, default=42)
    a("--teacher-passes", type=int, default=3)
    a("--teacher-topk", type=int, default=8)
    a("--student-passes", type=int, default=1)
    a("--student-pass-mix", default=None)
    a("--eval-dual-passes", action=argparse.BooleanOptionalAction, default=None)
    a("--student-topk", type=int, default=4)
    a("--lora-rank", type=int, default=32)
    a("--lora-alpha", type=float, default=32.0)
    a("--expert-lora-rank", type=int, default=24)
    a("--expert-lora-alpha", type=float, default=48.0)
    a("--lora-lm-head", action=argparse.BooleanOptionalAction, default=True)
    a("--reverse-kl", type=float, default=0.25)
    a("--rollout-forward-kl", type=float, default=1.0)
    a("--rollout-reverse-kl", type=float, default=0.35)
    a("--sft-ce", type=float, default=0.0)
    a("--layer-mse", type=float, default=0.20)
    a("--layer-mse-skip-loop-1p", action="store_true",
      help="At 1 student pass, drop loop-layer taps from layer_mse (teacher taps there come from its last pass). "
           "Off by default so runs without Phase 2 flags reproduce v2 and Phase 1.")
    a("--teacher-note", default="")
    a("--rollouts-jsonl", default=None)
    a("--repair-tool-rows", action=argparse.BooleanOptionalAction, default=False)
    a("--chat-ce-jsonl", default=None)
    a("--chat-ce-frac", type=float, default=0.0)
    a("--sim-cecar-layers", default=None)
    a("--sim-cecar-prob", type=float, default=0.0)
    a("--sim-cecar-mix", default=None)
    a("--sim-cecar-cold-keep", type=float, default=0.12)
    a("--sim-cecar-pin-n", type=int, default=None)
    a("--archive-steps", default=None)
    a("--archive-s3-prefix", default=None)
    a("--early-stop-after", type=int, default=None)
    a("--early-stop-patience", type=int, default=0)
    a("--early-stop-max-unbiased-kl", type=float, default=None)
    a("--early-stop-key", default="eval_sim_cecar_kl")
    a("--early-stop-aux-key", default=None)
    a("--early-stop-unbiased-key", default="eval_kl")
    a("--kl-temp", type=float, default=1.0)
    a("--logit-chunk", type=int, default=512)
    a("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    a("--eval-every", type=int, default=None)
    a("--eval-seqs", type=int, default=16)
    a("--save-every", type=int, default=None)
    a("--gen-tokens", type=int, default=192)
    args = p.parse_args(argv)
    if not (0.0 <= args.chat_ce_frac <= 1.0):
        p.error("--chat-ce-frac must be in [0, 1]")
    if args.chat_ce_frac > 0.0 and not args.chat_ce_jsonl:
        p.error("--chat-ce-frac > 0 requires --chat-ce-jsonl")
    if args.chat_ce_jsonl and str(args.chat_ce_jsonl).startswith("hf:"):
        try:
            parse_chat_ce_hf_spec(str(args.chat_ce_jsonl))
        except ValueError as err:
            p.error(str(err))
    if not (0.0 <= args.sim_cecar_prob <= 1.0):
        p.error("--sim-cecar-prob must be in [0, 1]")
    if not (0.0 <= args.sim_cecar_cold_keep <= 1.0):
        p.error("--sim-cecar-cold-keep must be in [0, 1]")
    if args.sim_cecar_prob > 0.0 and not (args.sim_cecar_layers and args.sim_cecar_layers.strip()):
        p.error("--sim-cecar-prob > 0 requires --sim-cecar-layers")
    parsed_sim_mix = None
    if args.sim_cecar_mix and args.sim_cecar_mix.strip():
        try:
            parsed_sim_mix = parse_sim_cecar_mix(args.sim_cecar_mix)
        except ValueError as err:
            p.error(str(err))
        if not (args.sim_cecar_layers and args.sim_cecar_layers.strip()):
            p.error("--sim-cecar-mix requires --sim-cecar-layers")
        if args.sim_cecar_prob > 0.0:
            p.error("--sim-cecar-mix cannot be combined with --sim-cecar-prob > 0")
    if args.sim_cecar_pin_n is not None and args.sim_cecar_pin_n < 0:
        p.error("--sim-cecar-pin-n must be >= 0")
    if args.warm_start_zero_cold_bias and not args.warm_start_from:
        p.error("--warm-start-zero-cold-bias requires --warm-start-from")
    if (not math.isfinite(args.warm_start_kl_tol)) or args.warm_start_kl_tol < 0.0:
        p.error("--warm-start-kl-tol must be finite and >= 0")
    if args.warm_start_expect_kl is not None:
        if not args.warm_start_from:
            p.error("--warm-start-expect-kl requires --warm-start-from")
        if (not math.isfinite(args.warm_start_expect_kl)) or args.warm_start_expect_kl < 0.0:
            p.error("--warm-start-expect-kl must be finite and >= 0")
    if (
        args.warm_start_from
        and args.student_from_gguf
        and not args.init_from
        and args.gguf_includes_init_dense is not False
    ):
        p.error(
            "--warm-start-from with --student-from-gguf requires --init-from (the run3 checkpoint) "
            "to subtract the run3 dense delta from the GGUF base"
        )
    parsed_archive_steps: tuple[int, ...] = ()
    if args.archive_steps and args.archive_steps.strip():
        try:
            parsed_archive_steps = parse_archive_steps(args.archive_steps)
        except ValueError as err:
            p.error(str(err))
    if args.archive_s3_prefix:
        if not str(args.archive_s3_prefix).startswith("s3://"):
            p.error("--archive-s3-prefix must start with s3://")
        if not parsed_archive_steps:
            p.error("--archive-s3-prefix requires --archive-steps")
    if args.student_passes < 1:
        p.error("--student-passes must be >= 1")
    if args.teacher_passes < 1:
        p.error("--teacher-passes must be >= 1")
    parsed_pass_mix = None
    if args.student_pass_mix and args.student_pass_mix.strip():
        try:
            parsed_pass_mix = parse_student_pass_mix(args.student_pass_mix)
        except ValueError as err:
            p.error(str(err))
    if args.loop_gate_lora_rank < 1:
        p.error("--loop-gate-lora-rank must be >= 1")
    if (not math.isfinite(args.loop_gate_lora_alpha)) or args.loop_gate_lora_alpha <= 0.0:
        p.error("--loop-gate-lora-alpha must be finite and > 0")
    if args.loop_gate_lr is not None and ((not math.isfinite(args.loop_gate_lr)) or args.loop_gate_lr <= 0.0):
        p.error("--loop-gate-lr must be finite and > 0")
    if args.kl_matrix_only and args.smoke_mode:
        p.error("--kl-matrix-only cannot be combined with --smoke-mode")
    if args.early_stop_after is not None and args.early_stop_after < 0:
        p.error("--early-stop-after must be >= 0")
    if args.early_stop_patience < 0:
        p.error("--early-stop-patience must be >= 0")
    if args.early_stop_max_unbiased_kl is not None:
        if (not math.isfinite(args.early_stop_max_unbiased_kl)) or args.early_stop_max_unbiased_kl <= 0.0:
            p.error("--early-stop-max-unbiased-kl must be finite and > 0")
    args.early_stop_key = str(args.early_stop_key or "").strip()
    args.early_stop_unbiased_key = str(args.early_stop_unbiased_key or "").strip()
    if not args.early_stop_key:
        p.error("--early-stop-key must be non-empty")
    if not args.early_stop_unbiased_key:
        p.error("--early-stop-unbiased-key must be non-empty")
    eval_passes_cfg = _eval_pass_list(args)
    has_sim_layers = bool(args.sim_cecar_layers and args.sim_cecar_layers.strip())
    if args.early_stop_patience > 0:
        if "sim_cecar" in args.early_stop_key and not has_sim_layers:
            p.error("--early-stop-patience > 0 requires --sim-cecar-layers")
        if args.early_stop_key.startswith("eval_p2_") and 2 not in eval_passes_cfg:
            p.error("--early-stop-key watches 2-pass eval but dual-pass eval is disabled")
    if args.early_stop_max_unbiased_kl is not None:
        if "sim_cecar" in args.early_stop_unbiased_key and not has_sim_layers:
            p.error("--early-stop-unbiased-key with sim_cecar requires --sim-cecar-layers")
        if args.early_stop_unbiased_key.startswith("eval_p2_") and 2 not in eval_passes_cfg:
            p.error("--early-stop-unbiased-key watches 2-pass eval but dual-pass eval is disabled")
    if args.early_stop_aux_key is not None and args.early_stop_aux_key.strip():
        aux_k = args.early_stop_aux_key.strip()
        if "sim_cecar" in aux_k and not has_sim_layers:
            p.error("--early-stop-aux-key with sim_cecar requires --sim-cecar-layers")
        if aux_k.startswith("eval_p2_") and 2 not in eval_passes_cfg:
            p.error("--early-stop-aux-key watches 2-pass eval but dual-pass eval is disabled")
    if args.early_stop_after is not None and args.early_stop_patience == 0 and args.early_stop_max_unbiased_kl is None:
        p.error("--early-stop-after requires --early-stop-patience > 0 or --early-stop-max-unbiased-kl")
    if args.dry_run_tiny:
        args.device = args.device or "cpu"
        args.max_steps = 10 if args.max_steps is None else args.max_steps
        args.seq_len, args.batch, args.grad_accum = 32, 2, 1
        args.eval_every = (max(1, min(args.max_steps, 10)) if args.smoke_mode else 5) if args.eval_every is None else args.eval_every
        args.save_every = (max(1, min(args.max_steps, 10)) if args.smoke_mode else 10) if args.save_every is None else args.save_every
        args.eval_seqs, args.gen_tokens = 4, 8
        args.lr, args.expert_lr, args.router_lr, args.small_dense_lr = 1e-3, 1e-3, 2e-3, 1e-3
        args.warmup, args.logit_chunk = 2, 16
        # scale = 2, while the synthetic run3 checkpoint uses scale 1, so B is rescaled.
        args.lora_rank, args.lora_alpha = 4, 8.0
        args.expert_lora_rank, args.expert_lora_alpha = 4, 8.0
        args.loop_gate_lora_rank, args.loop_gate_lora_alpha = 4, 8.0
        args.lora_lm_head = True
        args.grad_ckpt = True
        args.train_small_dense_deltas = True
        if args.out is None:
            args.out = str(Path(__file__).resolve().parent / "runs" / "dry-run-v2-sota")
        if args.sim_cecar_pin_n is None:
            args.sim_cecar_pin_n = 4
    else:
        args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        args.max_steps = (10 if args.smoke_mode else 550) if args.max_steps is None else args.max_steps
        args.eval_every = (max(1, min(args.max_steps, 10)) if args.smoke_mode else 50) if args.eval_every is None else args.eval_every
        args.save_every = (max(1, min(args.max_steps, 10)) if args.smoke_mode else 50) if args.save_every is None else args.save_every
        if args.out is None:
            args.out = "runs/distill_v2"
        if args.sim_cecar_pin_n is None:
            args.sim_cecar_pin_n = 36
    if args.max_steps < 0:
        p.error("--max-steps must be >= 0")
    if args.eval_every < 1:
        p.error("--eval-every must be >= 1")
    if args.save_every < 1:
        p.error("--save-every must be >= 1")
    if args.smoke_mode:
        active_mix = [sc for sc, pr in (parsed_sim_mix or []) if pr > 0.0]
        active_pass_mix = [ps for ps, pr in (parsed_pass_mix or []) if pr > 0.0]
        min_smoke_steps = max(2, len(active_mix), len(active_pass_mix))
        if args.max_steps < min_smoke_steps:
            p.error(f"--smoke-mode requires --max-steps >= {min_smoke_steps}")
        if args.chat_ce_jsonl or args.chat_ce_frac > 0.0:
            if args.chat_ce_frac <= 0.0 or args.chat_ce_frac >= 1.0 or not args.chat_ce_jsonl:
                p.error("--smoke-mode with chat CE requires --chat-ce-jsonl and 0 < --chat-ce-frac < 1")
        if not has_sim_layers:
            p.error("--smoke-mode requires --sim-cecar-layers so eval measures both KLs")
        if args.train_loop_gates:
            has_multi_pass = any(ps >= 2 for ps in active_pass_mix) if active_pass_mix else (args.student_passes >= 2)
            if not has_multi_pass:
                p.error("--smoke-mode with --train-loop-gates requires >= 2 student passes (via --student-pass-mix or --student-passes >= 2)")
        args.eval_every = max(1, min(args.eval_every, min(args.max_steps, 10)))
        args.save_every = max(1, min(args.save_every, args.max_steps))
    return args


def _assert_effort_once(text: str, label: str) -> None:
    n = text.count("Thinking effort level:")
    if n != 1:
        raise AssertionError(f"{label}: expected one Thinking effort header, found {n}\n{text[:500]}")


def _assert_tool_tags(text: str, label: str) -> None:
    if not _tags_balanced(text):
        raise AssertionError(f"{label}: unbalanced <tool_call> tags or <functioncall> leak\n{text[:500]}")


def _assert_completion(tokenizer, text: str, label: str) -> None:
    item = prepare_rollout(text, True, "<|content_thinking|>" in text, tokenizer, 4096, "")
    if item is None or item[4] <= 0:
        raise AssertionError(f"{label}: empty completion span")
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if not ids:
        raise AssertionError(f"{label}: tokenizer returned no ids")


def verify_formats(tokenizer_dir: Path | str | None = None) -> None:
    from transformers import AutoTokenizer
    resolved_dir = resolve_tokenizer_dir(tokenizer_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(resolved_dir))
    rng = random.Random(0)

    gsm = format_gsm8k_row(
        {"question": "What is 2+2?", "answer": "Two plus two is four.\n#### 4"},
        tokenizer, rng,
    )
    assert gsm and "<|content_thinking|>" in gsm["text"] and "Answer: 4" in gsm["text"]
    _assert_effort_once(gsm["text"], "gsm8k")
    assert "Thinking effort level:" in gsm["text"].split("<|message_user|>")[0]
    assert "Thinking effort level:" not in gsm["text"].split("<|content_thinking|>", 1)[0].split("<|message_system|>")[-1].replace("Thinking effort level:", "", 1)
    _assert_completion(tokenizer, gsm["text"], "gsm8k")

    math_row = format_math_row(
        {"problem": "Compute 3*3.", "solution": "Multiply three by three.\n\\boxed{9}"},
        tokenizer, rng,
    )
    assert math_row and "Answer: 9" in math_row["text"] and "<|content_thinking|>" in math_row["text"]
    _assert_effort_once(math_row["text"], "math")
    _assert_completion(tokenizer, math_row["text"], "math")

    persona = format_persona_math_row(
        {"messages": [
            {"role": "user", "content": "A person has 3 apples and gets 2 more. How many apples?"},
            {"role": "assistant", "content": "Answer: 5"},
        ]},
        tokenizer, rng,
    )
    assert persona
    _assert_effort_once(persona["text"], "tulu-math")
    _assert_completion(tokenizer, persona["text"], "tulu-math")
    assert format_persona_math_row(
        {"source": "code", "messages": [
            {"role": "user", "content": "write python"},
            {"role": "assistant", "content": "```python\nprint(1)\n```"},
        ]},
        tokenizer, rng,
    ) is None

    if_row = format_if_row(
        {"messages": [
            {"role": "system", "content": "Follow the constraint exactly."},
            {"role": "user", "content": "Reply with exactly the word: ok"},
            {"role": "assistant", "content": "ok"},
        ]},
        tokenizer, random.Random(1),
    )
    assert if_row and "ok" in if_row["text"]
    _assert_effort_once(if_row["text"], "tulu-if")
    _assert_completion(tokenizer, if_row["text"], "tulu-if")

    hermes = {
        "conversations": [
            {"from": "system", "value": 'You call tools.\n<tools>[{"type":"function","function":{"name":"get_weather","description":"Weather lookup","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]</tools>'},
            {"from": "human", "value": "Weather in Paris?"},
            {"from": "gpt", "value": '<tool_call>{"name": "get_weather", "arguments": "{\\"city\\": \\"Paris\\"}"}</tool_call>'},
            {"from": "tool", "value": '{"temp": 18}'},
            {"from": "gpt", "value": "It is 18 degrees in Paris."},
        ]
    }
    native, prompt = format_hermes_variants(hermes, tokenizer)
    assert native and prompt
    assert "<|message_system|>tool_declare<|content_xml|>" in native["text"]
    assert "<|content_invoke_tool_json|>" in native["text"]
    assert "get_weather" in native["text"] and "Paris" in native["text"]
    assert native["text"].count("<|message_system|>tool_declare") == 1
    _assert_effort_once(native["text"], "hermes-native")
    declare = native["text"].split("<|end_message|>", 1)[0]
    assert "tool_declare" in declare and "Thinking effort level" not in declare
    _assert_completion(tokenizer, native["text"], "hermes-native")
    _assert_tool_tags(native["text"], "hermes-native")
    assert "tool_declare" not in prompt["text"]
    assert "<tool_call>" in prompt["text"] and "</tool_call>" in prompt["text"]
    _assert_tool_tags(prompt["text"], "hermes-prompt")
    _assert_effort_once(prompt["text"], "hermes-prompt")
    _assert_completion(tokenizer, prompt["text"], "hermes-prompt")

    glaive_tool = {
        "chat": (
            'SYSTEM: You are a helpful assistant. Use functions if required -\n'
            '{"name": "add", "description": "add two numbers", "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}}\n'
            'USER: What is 2+2?\n'
            'ASSISTANT: <functioncall> {"name": "add", "arguments": {"a": 2, "b": 2}} </functioncall>\n'
            'FUNCTION RESPONSE: {"result": 4}\n'
            'ASSISTANT: The sum is 4.'
        )
    }
    g_native, g_prompt = format_glaive_variants(glaive_tool, tokenizer)
    assert g_native and "<|message_system|>tool_declare<|content_xml|>" in g_native["text"]
    assert "<|content_invoke_tool_json|>" in g_native["text"]
    _assert_effort_once(g_native["text"], "glaive-native")
    _assert_completion(tokenizer, g_native["text"], "glaive-native")
    assert g_prompt and "tool_declare" not in g_prompt["text"]
    _assert_effort_once(g_prompt["text"], "glaive-prompt")
    _assert_completion(tokenizer, g_prompt["text"], "glaive-prompt")

    g_native_r, g_prompt_r = format_glaive_variants(glaive_tool, tokenizer, repair_tool_rows=True)
    assert g_native_r and "<|content_invoke_tool_json|>" in g_native_r["text"]
    _assert_tool_tags(g_native_r["text"], "glaive-repaired-native")
    assert g_prompt_r and "<tool_call>" in g_prompt_r["text"] and "</tool_call>" in g_prompt_r["text"]
    assert "<functioncall>" not in g_prompt_r["text"].lower()
    _assert_tool_tags(g_prompt_r["text"], "glaive-repaired-prompt")
    _assert_effort_once(g_prompt_r["text"], "glaive-repaired-prompt")
    _assert_completion(tokenizer, g_prompt_r["text"], "glaive-repaired-prompt")

    glaive_irr = {
        "chat": (
            'SYSTEM: You are a helpful assistant. Use functions if required -\n'
            '{"name": "add", "description": "add two numbers", "parameters": {"type": "object", "properties": {"a": {"type": "number"}}, "required": ["a"]}}\n'
            'USER: Tell me a short joke about books.\n'
            'ASSISTANT: Why did the book go to the library? It needed a new chapter.'
        )
    }
    _irr_native, irr_prompt = format_glaive_variants(glaive_irr, tokenizer)
    assert irr_prompt and "tool_declare" not in irr_prompt["text"]
    assert "<|content_invoke_tool_json|>" not in irr_prompt["text"]
    assert "joke" in irr_prompt["text"] or "chapter" in irr_prompt["text"]
    _assert_tool_tags(irr_prompt["text"], "glaive-irrelevance")
    _assert_effort_once(irr_prompt["text"], "glaive-irrelevance")
    _assert_completion(tokenizer, irr_prompt["text"], "glaive-irrelevance")

    folio = format_folio_row(
        {"premises": ["All humans are mortal.", "Socrates is a human."], "conclusion": "Socrates is mortal.", "label": "True"},
        tokenizer, rng,
    )
    assert folio and "Answer: True" in folio["text"] and "<|content_thinking|>" in folio["text"]
    _assert_effort_once(folio["text"], "folio")
    _assert_completion(tokenizer, folio["text"], "folio")

    sciq = format_sciq_row(
        {"question": "What is H2O?", "correct_answer": "water", "distractor1": "gold", "distractor2": "salt", "distractor3": "iron", "support": "Water is the molecule H2O."},
        tokenizer, random.Random(2),
    )
    assert sciq and "Water is the molecule H2O." in sciq["text"] and "Answer: " in sciq["text"]
    _assert_effort_once(sciq["text"], "sciq")
    _assert_completion(tokenizer, sciq["text"], "sciq")

    ot = format_openthoughts_row(
        {"problem": "Three boxes are mislabeled...", "deepseek_reasoning": "Pick from the mixed box.", "deepseek_solution": "Open the mixed box first."},
        tokenizer, rng,
    )
    assert ot and "<|content_thinking|>" in ot["text"]
    _assert_effort_once(ot["text"], "openthoughts")
    _assert_completion(tokenizer, ot["text"], "openthoughts")

    lq2 = format_logiqa2_row(
        {"premise": "All cats sleep.", "hypothesis": "Some cats sleep.", "label": "entailment"},
        tokenizer, rng,
    )
    assert lq2 and "Answer: Entailment" in lq2["text"]
    _assert_effort_once(lq2["text"], "logiqa2")
    _assert_completion(tokenizer, lq2["text"], "logiqa2")

    arc = format_arc_row(
        {"question": "Which produces heat?", "choices": {"text": ["dry palms", "wet palms"], "label": ["A", "B"]}, "answerKey": "A"},
        tokenizer, rng,
    )
    assert arc and "Answer: A" in arc["text"]
    _assert_effort_once(arc["text"], "arc")
    _assert_completion(tokenizer, arc["text"], "arc")

    mmlu = format_mmlu_row(
        {"question": "Capital of France?", "choices": ["Berlin", "Paris", "Rome", "Madrid"], "answer": 1},
        tokenizer, rng,
    )
    assert mmlu and "Answer: B" in mmlu["text"]
    _assert_effort_once(mmlu["text"], "mmlu")
    _assert_completion(tokenizer, mmlu["text"], "mmlu")

    glaive_v2_real = {
        "system": 'SYSTEM: You are a helpful assistant with access to the following functions. Use them if required - {"name": "get_exchange_rate", "description": "Get rate", "parameters": {"type": "object", "properties": {"base": {"type": "string"}}, "required": ["base"]}}',
        "chat": 'USER: Rate for USD?\nASSISTANT: <functioncall> {"name": "get_exchange_rate", "arguments": "{\\"base\\": \\"USD\\"}"} <|endoftext|>\nFUNCTION RESPONSE: {"rate": 1.0}\nASSISTANT: The rate is 1.0. <|endoftext|>',
    }
    gv2_nat, gv2_prm = format_glaive_variants(glaive_v2_real, tokenizer, repair_tool_rows=True)
    assert gv2_nat and "<|content_invoke_tool_json|>" in gv2_nat["text"] and "<|endoftext|>" not in gv2_nat["text"]
    assert gv2_prm and "<|endoftext|>" not in gv2_prm["text"]
    assert "<tool_call>" in gv2_prm["text"] and "</tool_call>" in gv2_prm["text"]
    assert "<functioncall>" not in gv2_prm["text"].lower() and "<functioncall>" not in gv2_nat["text"].lower()
    _assert_tool_tags(gv2_nat["text"], "glaive-v2-real-native")
    _assert_tool_tags(gv2_prm["text"], "glaive-v2-real-prompt")
    _assert_effort_once(gv2_nat["text"], "glaive-v2-real-native")
    _assert_completion(tokenizer, gv2_nat["text"], "glaive-v2-real-native")
    _assert_effort_once(gv2_prm["text"], "glaive-v2-real-prompt")
    _assert_completion(tokenizer, gv2_prm["text"], "glaive-v2-real-prompt")

    glaive_bad = {
        "system": glaive_v2_real["system"],
        "chat": 'USER: Rate for USD?\nASSISTANT: <functioncall> {"name": "get_exchange_rate", "arguments": "{\'base\': \'USD\'}"} <|endoftext|>\nFUNCTION RESPONSE: {"rate": 1.0}\nASSISTANT: The rate is 1.0.',
    }
    assert format_glaive_variants(glaive_bad, tokenizer, repair_tool_rows=True) == (None, None)
    glaive_orphan = {
        "system": glaive_v2_real["system"],
        "chat": 'USER: Rate for USD?\nASSISTANT: Let me check.\nFUNCTION RESPONSE: {"rate": 1.0}\nASSISTANT: The rate is 1.0.',
    }
    assert format_glaive_variants(glaive_orphan, tokenizer, repair_tool_rows=True) == (None, None)
    hermes_unclosed = {
        "conversations": [
            hermes["conversations"][0],
            {"from": "human", "value": "Weather in Paris?"},
            {"from": "gpt", "value": '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}'},
            {"from": "tool", "value": '{"temp": 18}'},
        ]
    }
    assert format_hermes_variants(hermes_unclosed, tokenizer, repair_tool_rows=True) == (None, None)

    ce_row = format_chat_ce_row(
        {"messages": [
            {"role": "user", "content": "Hey there!"},
            {"role": "assistant", "content": "Hi, how can I help?"},
            {"role": "user", "content": "Just saying hello."},
            {"role": "assistant", "content": "Good to hear from you."},
        ]},
        tokenizer,
    )
    assert ce_row and "<|content_thinking|>" not in ce_row["text"]
    assert "Thinking effort level: 0<|end_message|>" in ce_row["text"]
    _assert_effort_once(ce_row["text"], "chat-ce")
    ce_item = prepare_chat_ce(ce_row["text"], tokenizer, 4096)
    assert ce_item is not None
    ce_ids, ce_mask = ce_item
    masked_text = tokenizer.decode([ce_ids[p + 1] for p, m in enumerate(ce_mask) if m], skip_special_tokens=False)
    assert "Hi, how can I help?" in masked_text and "Good to hear from you." in masked_text and END_SAMPLING in masked_text
    assert "Hey there!" not in masked_text and "Just saying hello." not in masked_text and "<|message_user|>" not in masked_text
    assert format_chat_ce_row(
        {"messages": [
            {"role": "user", "content": "Check price"},
            {"role": "assistant", "content": '<tool_call>{"name": "lookup", "arguments": {}}</tool_call>'},
            {"role": "tool", "content": '{"price": 5}'},
            {"role": "assistant", "content": "$5"},
        ]},
        tokenizer,
    ) is None
    assert format_chat_ce_row({"text": gsm["text"]}, tokenizer) is None
    gsm_ce = prepare_chat_ce(gsm["text"], tokenizer, 4096)
    assert gsm_ce is not None
    gsm_ids, gsm_mask = gsm_ce
    gsm_masked = tokenizer.decode([gsm_ids[p + 1] for p, m in enumerate(gsm_mask) if m], skip_special_tokens=False)
    assert "Answer: 4" in gsm_masked and "Two plus two" not in gsm_masked and CONTENT_THINKING not in gsm_masked
    log.info("FORMAT CHECK PASSED (%s)", resolved_dir)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.verify_formats:
        verify_formats()
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    resuming_run = bool(args.resume and (out / "ckpt.pt").exists())
    if args.init_from:
        args.init_from = _resolve_input_path(args.init_from, "init")
    if args.warm_start_from and not resuming_run:
        args.warm_start_from = _resolve_input_path(args.warm_start_from, "warm_start")
    if args.chat_ce_jsonl:
        args.chat_ce_jsonl = _resolve_input_path(args.chat_ce_jsonl, "chat_ce")
    if args.rollouts_jsonl:
        args.rollouts_jsonl = _resolve_input_path(args.rollouts_jsonl, "rollouts")

    if args.dry_run_tiny:
        model, tok = tiny_model(args)
        parts = get_parts(model)
        hot = [3, 1, 7, 0, 12, 9]
        hot_experts = [list(hot) for _ in range(len(parts.text.layers))]
        tap_layers = [1, 3, 5]
    else:
        if not args.hot_plan:
            raise SystemExit("--hot-plan is required for a real run")
        plan = json.loads(Path(args.hot_plan).read_text())
        hot_experts = plan["hot_experts"]
        from transformers import AutoTokenizer, Inkling2LoopForConditionalGeneration
        tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        model = Inkling2LoopForConditionalGeneration.from_pretrained(
            args.model, revision=args.revision, dtype=torch.bfloat16,
            device_map={"": "cpu"},
            experts_implementation="eager",
        )
        model.model.vision_tower = None
        parts = get_parts(model)
        if args.experts_int8_from_hf:
            quantize_hf_experts_int8(parts, args.device)
        tap_layers = [5, 11, 17, 23]

    wrapped = inject_ws_student(parts.text, parts.head_owner, hot_experts, args)
    model.to(args.device)
    set_resting_shape(parts, args.student_passes, args.student_topk)
    sim_vals = configure_sim_cecar(parts, args.sim_cecar_layers, pin_n=args.sim_cecar_pin_n)
    if sim_vals is not None:
        if args.sim_cecar_mix:
            log.info(
                "sim-cecar configured: pin_n=%d (hot=%d) mix=%s cold_keep=%.2f mean_bonus=%.3f max_bonus=%.3f",
                args.sim_cecar_pin_n, len(hot_experts[0]), args.sim_cecar_mix,
                args.sim_cecar_cold_keep, sum(sim_vals) / len(sim_vals), max(sim_vals),
            )
        else:
            log.info(
                "sim-cecar configured: pin_n=%d (hot=%d) prob=%.2f cold_keep=%.2f mean_bonus=%.3f max_bonus=%.3f",
                args.sim_cecar_pin_n, len(hot_experts[0]), args.sim_cecar_prob,
                args.sim_cecar_cold_keep, sum(sim_vals) / len(sim_vals), max(sim_vals),
            )

    if args.dry_run_tiny and not args.student_from_gguf and not args.init_from:
        gguf_path, init_path = write_synthetic_qat(parts, hot_experts, args, out)
        args.student_from_gguf = str(gguf_path)
        args.init_from = str(init_path)
        args.gguf_experts_reordered = True

    if args.student_from_gguf:
        load_student_qat_from_gguf(parts, hot_experts, args.student_from_gguf, args)

    trainable = freeze_and_select(parts)
    real_gguf = Path(os.environ.get("INKLING_V1_GGUF", "models/inkling2-26b-flashpin-1p-hot40-q2k-i8mm.gguf"))
    if args.student_from_gguf and Path(args.student_from_gguf).resolve() == real_gguf.resolve():
        raise SystemExit("refusing to use the reap40 i8mm file as a student base from this trainer entry")

    if args.init_from:
        blob = torch.load(args.init_from, map_location="cpu", weights_only=False)
        if args.student_from_gguf and "hot_experts" in blob and args.gguf_includes_init_dense is not False:
            raise SystemExit(
                f"--init-from {args.init_from} is a v2 working-set checkpoint (contains 'hot_experts'), not a run3 init. "
                "Passing it to --init-from with --student-from-gguf skips run3 dense subtraction and double-counts run3. "
                "Pass the run3 checkpoint to --init-from and the v2 checkpoint to --warm-start-from."
            )
        if gguf_includes_run3_dense(args, blob):
            recon = apply_run3_init(parts, blob, args)
            if args.dry_run_tiny:
                n_attn_modules = sum(
                    1
                    for m in parts.full.modules()
                    if isinstance(m, LoRALinear) and m is not parts.head_owner.lm_head and not getattr(m, "is_loop_gate", False)
                )
                log.info(
                    "CHECK step0 student_base + init LoRA == W_gguf max|diff| = %.3g (%d attn LoRAs, %d router LoRAs)",
                    recon["recon"], recon["n_attn"], recon["n_rtr"],
                )
                assert recon["recon"] == 0.0, recon
                assert recon["n_attn"] == n_attn_modules, (recon["n_attn"], n_attn_modules)
                assert recon["n_rtr"] == len(routers(parts))
        elif not resuming_run:
            copy_matching_trainable(parts, trainable, blob)
            log.info("copied matching tensors from %s", args.init_from)
        del blob
    if args.student_from_gguf:
        for module in parts.full.modules():
            if isinstance(module, LoRALinear) and hasattr(module, "_gguf_f32"):
                if args.gguf_includes_init_dense is False or not args.warm_start_from:
                    del module._gguf_f32

    warm_start_expected_kl: float | None = None
    warm_start_kl_source = ""
    if args.warm_start_from and not resuming_run:
        warm_blob = torch.load(args.warm_start_from, map_location="cpu", weights_only=False)
        if not args.kl_matrix_only or args.warm_start_expect_kl is not None:
            warm_start_expected_kl, warm_start_kl_source = resolve_warm_start_expect_kl(
                args.warm_start_from, warm_blob, args.warm_start_expect_kl,
            )
        apply_warm_start(parts, trainable, hot_experts, warm_blob, args)
        del warm_blob

    if args.grad_ckpt:
        model.activation_checkpointing_enable({"use_reentrant": False})
    model.train()
    n_train = sum(p.numel() for p in trainable.values())
    log.info(
        "WSD-40 v2 student ready: hot=%d/layer, %d wrapped linears, %d trainable tensors (%.2fM params)",
        len(hot_experts[0]), len(wrapped), len(trainable), n_train / 1e6,
    )
    recorder = MultiLayerRecorder(parts.text.layers, tap_layers)
    archive_steps_set = set(parse_archive_steps(args.archive_steps))
    if archive_steps_set:
        log.info(
            "archive checkpoints enabled for steps=%s%s",
            sorted(archive_steps_set),
            f" s3_prefix={args.archive_s3_prefix}" if args.archive_s3_prefix else "",
        )
    opt, sched = (None, None) if args.kl_matrix_only else build_optimizer(trainable, args)
    state = {"step": 0, "seqs": 0, "hours": 0.0}
    if resuming_run:
        state = load_ckpt(out, parts, trainable, opt, sched, load_opt=not args.kl_matrix_only)
        log.info("resumed at step %d (%d seqs)", state["step"], state["seqs"])
        if (not args.kl_matrix_only) and state["step"] in archive_steps_set:
            arch_file = out / "archives" / f"step_{state['step']:04d}" / "ckpt.pt"
            needs_local = not arch_file.is_file()
            needs_s3 = bool(args.archive_s3_prefix) and (state["step"] not in state.get("archived_steps_s3", []))
            if needs_local or needs_s3:
                archive_ckpt(out, state["step"], state, archive_s3_prefix=args.archive_s3_prefix)
    elif args.resume and args.student_from_gguf and not args.init_from:
        log.warning("resume with --student-from-gguf and no run3 --init-from; dense QAT base still includes the merged run3 delta")

    digest0 = expert_digest(parts)
    pad_id = tok.pad_token_id if (tok is not None and getattr(tok, "pad_token_id", None) is not None) else 0
    if args.dry_run_tiny:
        vocab = parts.text.config.unpadded_vocab_size
        tiny_tok = _TinyTokenizer()

        def synth_ro():
            while True:
                yield {
                    "text": (
                        f"<|message_system|><|content_text|>0{END_MESSAGE}"
                        f"<|message_user|><|content_text|>2{END_MESSAGE}"
                        f"{MESSAGE_MODEL}<|content_thinking|>4{END_MESSAGE}"
                        f"{MESSAGE_MODEL}<|content_text|>4{END_MESSAGE}"
                    ),
                    "is_gold": True,
                    "has_thinking": True,
                }

        ro_it = rollout_batches(tiny_tok, [synth_ro()], [1.0], args.seq_len, args.batch, args.seed, "", pad_id, args.device)
        ord_it = (
            torch.tensor([next(random_blocks(vocab, args.seq_len, args.seed + s)) for _ in range(args.batch)], device=args.device)
            for s in itertools.count()
        )
        if args.chat_ce_frac > 0.0:
            if not args.chat_ce_jsonl:
                raise SystemExit(f"--chat-ce-frac={args.chat_ce_frac} requires --chat-ce-jsonl")
            if str(args.chat_ce_jsonl).startswith("hf:"):
                ce_stream = _stream_chat_ce_hf(args.chat_ce_jsonl, tiny_tok, args.seed)
            else:
                if not Path(args.chat_ce_jsonl).is_file():
                    raise SystemExit(f"--chat-ce-frac={args.chat_ce_frac} requires an existing --chat-ce-jsonl file")
                ce_stream = _stream_chat_ce_jsonl(args.chat_ce_jsonl, tiny_tok, args.seed)
            ce_it = chat_ce_batches(
                tiny_tok, ce_stream,
                max(args.seq_len, 128), args.batch, tiny_tok.pad_token_id, args.device,
            )
            train_it = make_mixed_batch_iter(
                ord_it, ro_it, ce_it, args.grad_accum, args.rollout_frac, args.chat_ce_frac,
                args.seed, smoke_mode=args.smoke_mode,
            )
        elif args.smoke_mode:
            train_it = make_mixed_batch_iter(
                ord_it, ro_it, None, args.grad_accum, args.rollout_frac, 0.0,
                args.seed, smoke_mode=True,
            )
        else:
            train_it = (next(ro_it) if s % 2 == 0 else next(ord_it) for s in itertools.count())
        packed_eval = [
            torch.tensor([next(random_blocks(vocab, args.seq_len, args.seed + 100 + s)) for _ in range(args.batch)], device=args.device)
            for s in range(2)
        ]
        ro_eval = [next(ro_it)]
        tool_if_eval = [next(ro_it)]
        if (not args.kl_matrix_only) and state["step"] > 0 and state["step"] >= args.max_steps:
            stats = train_step(parts, train_it, opt, sched, trainable, state["step"], args, recorder)
            log.info("RESUME CHECK PASSED step=%d loss=%.4f grad_norm=%.4f", state["step"], stats["loss"], stats["grad_norm"])
            assert math.isfinite(stats["loss"]) and stats["grad_norm"] > 0
            return
    else:
        train_it, packed_eval, ro_eval, tool_if_eval = build_real_data_iters(tok, args, pad_id)

    if args.kl_matrix_only:
        if warm_start_expected_kl is not None:
            ev0 = evaluate(parts, packed_eval, ro_eval, args, recorder, tool_if_eval)
            verify_warm_start_eval(ev0, warm_start_expected_kl, args.warm_start_kl_tol, warm_start_kl_source)
        if args.warm_start_from and not resuming_run and args.warm_start_zero_cold_bias:
            zero_warm_start_cold_bias(parts)
        matrix = evaluate_kl_matrix(parts, packed_eval, ro_eval, args, tool_if_eval)
        peak_gb = _gpu_peak_gb()
        matrix["gpu_peak_gb"] = peak_gb
        table = format_kl_matrix(matrix)
        print(table, flush=True)
        log.info("KL MATRIX ONLY (gpu_peak_gb=%.2f):\n%s", peak_gb, table)
        (out / "kl_matrix.json").write_text(json.dumps(matrix, indent=2) + "\n")
        return

    t0, hours0, seqs0 = time.time(), state["hours"], state["seqs"]
    start_step = int(state["step"])
    has_sim = _has_sim_cecar(parts)
    sim_mix_cfg = parse_sim_cecar_mix(args.sim_cecar_mix) if (has_sim and args.sim_cecar_mix) else None
    expected_mix_scales = {round(sc, 6) for sc, pr in (sim_mix_cfg or []) if pr > 0.0}
    pass_mix_cfg = parse_student_pass_mix(args.student_pass_mix)
    expected_pass_counts = {p for p, pr in (pass_mix_cfg or []) if pr > 0.0}
    eval_passes = _eval_pass_list(args)
    early_stop_enabled = bool(args.early_stop_patience > 0 or args.early_stop_max_unbiased_kl is not None)
    es_state = dict(state.get("early_stop") or {})
    smoke_ce_steps = 0
    smoke_kl_steps = 0
    smoke_ro_steps = 0
    smoke_ord_steps = 0
    smoke_dual_evals = 0
    smoke_pass_dual_evals = 0
    smoke_sim_scales: set[float] = set()
    smoke_student_passes: set[int] = set()
    smoke_loop_gate_grad_steps = 0
    smoke_loop_msg_query_grad_steps = 0
    if state["step"] == 0:
        ev0 = evaluate(parts, packed_eval, ro_eval, args, recorder, tool_if_eval)
        peak_gb = _gpu_peak_gb()
        log.info("step 0 eval %s gpu_peak_gb %.2f", ev0, peak_gb)
        if warm_start_expected_kl is not None:
            verify_warm_start_eval(ev0, warm_start_expected_kl, args.warm_start_kl_tol, warm_start_kl_source)
        ev0_active = ev0
        if warm_start_expected_kl is not None and args.warm_start_zero_cold_bias:
            with open(out / "eval.jsonl", "a") as f:
                f.write(json.dumps({"step": 0, "warm_start_stage": "pre_zero_cold_bias", "gpu_peak_gb": peak_gb, **ev0}) + "\n")
            zero_info = zero_warm_start_cold_bias(parts)
            ev0_post = evaluate(parts, packed_eval, ro_eval, args, recorder, tool_if_eval)
            peak_gb_post = _gpu_peak_gb()
            log.info(
                "step 0 eval (post-zero-cold-bias) %s (eval_kl %.4f -> %.4f) gpu_peak_gb %.2f",
                ev0_post, ev0["eval_kl"], ev0_post["eval_kl"], peak_gb_post,
            )
            ev0_active = ev0_post
            with open(out / "eval.jsonl", "a") as f:
                f.write(json.dumps({"step": 0, "warm_start_stage": "post_zero_cold_bias", "gpu_peak_gb": peak_gb_post, **zero_info, **ev0_post}) + "\n")
        else:
            with open(out / "eval.jsonl", "a") as f:
                f.write(json.dumps({"step": 0, "gpu_peak_gb": peak_gb, **ev0}) + "\n")
        state["last_eval_kl"] = float(ev0_active["eval_kl"])
        state["last_eval"] = {k: v for k, v in ev0_active.items() if isinstance(v, (int, float))}
        if early_stop_enabled:
            watch_key, _aux_key, unbiased_key = _resolve_early_stop_keys(args, ev0_active, bool(tool_if_eval))
            if args.early_stop_patience > 0 and watch_key not in ev0_active:
                raise ValueError(f"--early-stop-key {watch_key!r} not in eval keys {sorted(ev0_active)}")
            if args.early_stop_max_unbiased_kl is not None and unbiased_key not in ev0_active:
                raise ValueError(f"--early-stop-unbiased-key {unbiased_key!r} not in eval keys {sorted(ev0_active)}")
            es_state = init_early_stop_state(ev0_active, has_sim, has_tool_if=bool(tool_if_eval), args=args)
            state["early_stop"] = dict(es_state)

    while state["step"] < args.max_steps:
        stats = train_step(parts, train_it, opt, sched, trainable, state["step"], args, recorder)
        state["step"] += 1
        state["seqs"] += args.batch * args.grad_accum
        state["hours"] = hours0 + (time.time() - t0) / 3600.0
        if state["step"] <= 10:
            if stats["batch_kind"] == "chat_ce":
                smoke_ce_steps += 1
            elif stats["batch_kind"] == "rollout":
                smoke_kl_steps += 1
                smoke_ro_steps += 1
            elif stats["batch_kind"] == "ordinary":
                smoke_kl_steps += 1
                smoke_ord_steps += 1
            elif stats["batch_kind"] == "mixed":
                if "chat_ce" in stats:
                    smoke_ce_steps += 1
                if "kl" in stats or "ro_kl" in stats:
                    smoke_kl_steps += 1
                if "ro_kl" in stats:
                    smoke_ro_steps += 1
                if "kl" in stats:
                    smoke_ord_steps += 1
            for sc in stats.get("sim_cecar_scales", []):
                smoke_sim_scales.add(round(float(sc), 6))
            for sp in stats.get("student_passes", []):
                smoke_student_passes.add(int(sp))
            if stats.get("loop_gate_grad_norm", 0.0) > 0.0 and math.isfinite(float(stats["loop_gate_grad_norm"])):
                smoke_loop_gate_grad_steps += 1
            if stats.get("loop_msg_query_grad_norm", 0.0) > 0.0 and math.isfinite(float(stats["loop_msg_query_grad_norm"])):
                smoke_loop_msg_query_grad_steps += 1
        tok_s = (state["seqs"] - seqs0) * args.seq_len / max(1e-6, time.time() - t0)
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        log.info(
            "step %d [%s] loss %.4f %s lr %.2e tok/s %.0f gpu_peak_gb %.1f",
            state["step"], stats["batch_kind"], stats["loss"],
            {k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items() if k not in ("loss", "batch_kind")},
            sched.get_last_lr()[0], tok_s, peak_gb,
        )
        early_stop_reason: str | None = None
        if state["step"] % args.eval_every == 0:
            ev = evaluate(parts, packed_eval, ro_eval, args, recorder, tool_if_eval)
            gens = greedy_samples(parts, tok, EVAL_PROMPTS if tok else ["1 2 3 4"], args, args.device)
            eval_peak_gb = _gpu_peak_gb()
            log.info("eval step %d %s gpu_peak_gb %.2f", state["step"], ev, eval_peak_gb)
            state["last_eval_kl"] = float(ev["eval_kl"])
            state["last_eval"] = {k: v for k, v in ev.items() if isinstance(v, (int, float))}
            if (
                state["step"] <= 10
                and "eval_kl" in ev and math.isfinite(ev["eval_kl"])
                and "eval_sim_cecar_kl" in ev and math.isfinite(ev["eval_sim_cecar_kl"])
                and all(
                    f"eval_sim_cecar_s{_sim_scale_tag(sc)}_kl" in ev
                    and math.isfinite(ev[f"eval_sim_cecar_s{_sim_scale_tag(sc)}_kl"])
                    and f"eval_sim_cecar_s{_sim_scale_tag(sc)}_tool_if_kl" in ev
                    and math.isfinite(ev[f"eval_sim_cecar_s{_sim_scale_tag(sc)}_tool_if_kl"])
                    for sc, _pr in (sim_mix_cfg or [])
                )
            ):
                smoke_dual_evals += 1
                if len(eval_passes) > 1 and all(
                    f"eval_p{p}_kl" in ev and math.isfinite(ev[f"eval_p{p}_kl"])
                    and f"eval_p{p}_sim_cecar_kl" in ev and math.isfinite(ev[f"eval_p{p}_sim_cecar_kl"])
                    and all(
                        f"eval_p{p}_sim_cecar_s{_sim_scale_tag(sc)}_kl" in ev
                        and math.isfinite(ev[f"eval_p{p}_sim_cecar_s{_sim_scale_tag(sc)}_kl"])
                        and f"eval_p{p}_sim_cecar_s{_sim_scale_tag(sc)}_tool_if_kl" in ev
                        and math.isfinite(ev[f"eval_p{p}_sim_cecar_s{_sim_scale_tag(sc)}_tool_if_kl"])
                        for sc, _pr in (sim_mix_cfg or [])
                    )
                    for p in eval_passes
                ):
                    smoke_pass_dual_evals += 1
            with open(out / "eval.jsonl", "a") as f:
                f.write(json.dumps({"step": state["step"], "gpu_peak_gb": eval_peak_gb, **ev, "samples": gens}) + "\n")
            if early_stop_enabled:
                early_stop_reason = update_early_stop(
                    es_state, ev, state["step"], args, has_tool_if=bool(tool_if_eval),
                )
                state["early_stop"] = dict(es_state)
        if early_stop_reason is not None:
            state["early_stop_reason"] = early_stop_reason
        hit_cap = (time.time() - t0) / 3600.0 >= args.max_hours
        is_archive_step = state["step"] in archive_steps_set
        if state["step"] % args.save_every == 0 or is_archive_step or hit_cap or early_stop_reason is not None:
            save_ckpt(out, parts, trainable, hot_experts, opt, sched, state, args)
        if is_archive_step:
            archive_ckpt(out, state["step"], state, archive_s3_prefix=args.archive_s3_prefix)
        if early_stop_reason is not None:
            log.info(
                "EARLY STOP at step %d: %s; saved checkpoint and exiting cleanly",
                state["step"], early_stop_reason,
            )
            break
        if hit_cap:
            log.info("wall-clock cap %.2fh reached; saved and stopping", args.max_hours)
            break

    if args.smoke_mode and start_step == 0:
        ce_enabled = args.chat_ce_frac > 0.0
        missing_scales = sorted(expected_mix_scales - smoke_sim_scales)
        missing_passes = sorted(expected_pass_counts - smoke_student_passes)
        bad_ce = (smoke_ce_steps < 1) if ce_enabled else (smoke_ce_steps != 0)
        bad_gate_grad = bool(args.train_loop_gates) and (smoke_loop_gate_grad_steps < 1)
        needs_msg_query_grad = bool(args.train_loop_gates) and (
            (parts.loop_end - parts.loop_start) > parts.text.config.n_layers_per_attn_res_block
        )
        bad_msg_query_grad = needs_msg_query_grad and (smoke_loop_msg_query_grad_steps < 1)
        bad_pass_dual_eval = (len(eval_passes) > 1) and (smoke_pass_dual_evals < 1)
        if (
            bad_ce or smoke_kl_steps < 1 or smoke_dual_evals < 1 or missing_scales
            or missing_passes or bad_gate_grad or bad_msg_query_grad or bad_pass_dual_eval
        ):
            raise RuntimeError(
                f"smoke-mode invariant violated within first 10 steps: "
                f"ce_enabled={ce_enabled}, ce_steps={smoke_ce_steps}, kl_steps={smoke_kl_steps}, "
                f"dual_evals={smoke_dual_evals}, pass_dual_evals={smoke_pass_dual_evals}, "
                f"missing_sim_scales={missing_scales}, missing_passes={missing_passes}, "
                f"loop_gate_grad_steps={smoke_loop_gate_grad_steps}, "
                f"loop_msg_query_grad_steps={smoke_loop_msg_query_grad_steps}"
            )
        log.info(
            "SMOKE MODE PASSED within <=10 steps: ce_enabled=%s ce_steps=%d kl_steps=%d "
            "ro_steps=%d ord_steps=%d dual_evals=%d pass_dual_evals=%d sim_scales=%s "
            "student_passes=%s loop_gate_grad_steps=%d loop_msg_query_grad_steps=%d",
            ce_enabled, smoke_ce_steps, smoke_kl_steps, smoke_ro_steps, smoke_ord_steps,
            smoke_dual_evals, smoke_pass_dual_evals, sorted(smoke_sim_scales),
            sorted(smoke_student_passes), smoke_loop_gate_grad_steps, smoke_loop_msg_query_grad_steps,
        )

    save_ckpt(out, parts, trainable, hot_experts, opt, sched, state, args)
    assert expert_digest(parts) == digest0, "frozen base experts changed"
    log.info("base expert digest unchanged: %s", digest0)
    if args.dry_run_tiny:
        dry_run_checks(parts, hot_experts, args, recorder, packed_eval, ro_eval, tool_if_eval, trainable, opt, sched, out)


if __name__ == "__main__":
    main()
