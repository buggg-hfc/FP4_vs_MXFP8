# Attention path adapted from Transformers 4.51.3 modeling_olmoe.py (Apache-2.0).
"""Random-init OLMoE with V100 simulation or native BF16 attention and linears."""
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from transformers import OlmoeConfig, OlmoeForCausalLM
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers.modeling_utils import no_init_weights
from transformers.models.olmoe.modeling_olmoe import (
    OlmoeAttention,
    OlmoeRotaryEmbedding,
    OlmoeSdpaAttention,
    OlmoeSparseMoeBlock,
    apply_rotary_pos_emb,
    repeat_kv,
)

from quant_sim.quant_linear import install_quantization


def make_config(preset="official"):
    """Mirror allenai/OLMoE-1B-7B-0924 config.json. Tiny uses the same tokenizer."""
    if preset not in {"official", "0924", "olmoe", "tiny"}:
        raise ValueError(f"Unknown OLMoE preset {preset!r}")
    tiny = preset == "tiny"
    return OlmoeConfig(
        architectures=["OlmoeForCausalLM"],
        vocab_size=50304, pad_token_id=1, bos_token_id=None, eos_token_id=50279,
        hidden_size=64 if tiny else 2048,
        intermediate_size=64 if tiny else 1024,
        num_hidden_layers=2 if tiny else 16,
        num_attention_heads=4 if tiny else 16,
        num_key_value_heads=4 if tiny else 16,
        num_experts=4 if tiny else 64,
        num_experts_per_tok=2 if tiny else 8,
        hidden_act="silu", attention_bias=False, attention_dropout=0.0,
        clip_qkv=None, initializer_range=0.02, max_position_embeddings=4096,
        rms_norm_eps=1e-5, rope_scaling=None, rope_theta=10000.0,
        norm_topk_prob=False, tie_word_embeddings=False, router_aux_loss_coef=0.01,
        output_router_logits=True, use_cache=False, attn_implementation="eager",
    )


def _bf16_matmul(left, right):
    # V100 does FP32 arithmetic. Simulate BF16 operands and output; autograd
    # traverses the same FP32 <-> BF16 boundaries on the backward pass.
    with torch.autocast(device_type=left.device.type, enabled=False):
        left = left.to(torch.bfloat16).float()
        right = right.to(torch.bfloat16).float()
        return torch.matmul(left, right).to(torch.bfloat16).float()


def _attention_forward(self, hidden_states, attention_mask=None, position_ids=None,
                       past_key_value=None, output_attentions=False, use_cache=False,
                       cache_position=None, position_embeddings=None, **kwargs):
    """HF 4.51.3 OlmoeAttention eager path, with BF16 boundaries on QK and PV."""
    bsz, length, _ = hidden_states.shape
    q = self.q_norm(self.q_proj(hidden_states))
    k = self.k_norm(self.k_proj(hidden_states))
    v = self.v_proj(hidden_states)
    if self.config.clip_qkv is not None:
        limit = self.config.clip_qkv
        q, k, v = q.clamp(-limit, limit), k.clamp(-limit, limit), v.clamp(-limit, limit)
    q = q.reshape(bsz, length, self.num_heads, self.head_dim).transpose(1, 2)
    k = k.reshape(bsz, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    v = v.reshape(bsz, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    if past_key_value is not None:
        cache_args = {"sin": sin, "cos": cos, "cache_position": cache_position}
        k, v = past_key_value.update(k, v, self.layer_idx, cache_args)
    k = repeat_kv(k, self.num_key_value_groups)
    v = repeat_kv(v, self.num_key_value_groups)
    scores = _bf16_matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
    if attention_mask is not None:
        scores = scores + attention_mask[:, :, :, :k.shape[-2]]
    probabilities = F.softmax(scores, dim=-1, dtype=torch.float32)
    probabilities = F.dropout(probabilities, p=self.attention_dropout, training=self.training)
    context = _bf16_matmul(probabilities, v)
    output = self.o_proj(context.transpose(1, 2).contiguous().reshape(bsz, length, self.hidden_size))
    return output, probabilities if output_attentions else None, past_key_value


def validate_coverage(model, scheme):
    """Fail on missing/fused/extra linears instead of silently training some experts in FP32."""
    config = model.config
    expected = {"lm_head": "bf16"}
    for index in range(config.num_hidden_layers):
        prefix = f"model.layers.{index}"
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
            expected[f"{prefix}.self_attn.{projection}"] = scheme
        expected[f"{prefix}.mlp.gate"] = "bf16"
        for expert_index in range(config.num_experts):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                expected[f"{prefix}.mlp.experts.{expert_index}.{projection}"] = scheme
    layers = model.model.layers
    native = getattr(model, "_precision_backend", "fp32_sim") == "native_bf16"
    if len(layers) != config.num_hidden_layers or any(
        type(layer.self_attn) is not (OlmoeSdpaAttention if native else OlmoeAttention)
        or (not native and getattr(layer.self_attn.forward, "__func__", None) is not _attention_forward)
        or not isinstance(layer.mlp, OlmoeSparseMoeBlock)
        or len(layer.mlp.experts) != config.num_experts for layer in layers
    ):
        raise RuntimeError("Unexpected OLMoE attention, expert layout, or layer count")
    actual = {n: getattr(mod, "_simulation_scheme", None)
              for n, mod in model.named_modules() if isinstance(mod, nn.Linear)}
    if actual != expected:
        mismatches = [n for n in sorted(expected.keys() | actual.keys())
                      if n not in actual or n not in expected or actual[n] != expected[n]]
        raise RuntimeError(f"Incomplete OLMoE precision coverage: {mismatches[:12]}")
    return {"attention_projections": 4 * len(layers),
            "expert_projections": 3 * config.num_experts * len(layers),
            "routers": len(layers), "lm_head": 1, "attention_blocks": len(layers)}


def set_precision(model, scheme, precision_backend=None):
    """Change the forward/backward policy without replacing parameters or loading weights."""
    installed = getattr(model, "_precision_backend", None)
    backend = precision_backend or installed or "fp32_sim"
    if installed is not None and backend != installed:
        raise ValueError(f"Changing the attention and storage backend requires rebuilding the model ({installed} -> {backend})")
    install_quantization(model, scheme, backend=backend)
    model._precision_backend = backend
    if backend == "fp32_sim":
        for layer in model.model.layers:
            if type(layer.self_attn) is not OlmoeAttention:
                raise ValueError("V100 simulation requires Transformers 4.51.3 eager attention")
            layer.self_attn.forward = MethodType(_attention_forward, layer.self_attn)
    validate_coverage(model, scheme)
    return model


class NativeOlmoeForCausalLM(OlmoeForCausalLM):
    def forward(self, *args, packed_router_logits=False, **kwargs):
        if not packed_router_logits:
            return super().forward(*args, **kwargs)
        # Packed pretraining supplies its own shifted targets and the official router
        # losses. HF's other loss would allocate a layers × tokens × top_k × experts
        # one-hot tensor it then discards. Use the same decoder and LM head.
        hidden = self.model(*args, **kwargs)
        return MoeCausalLMOutputWithPast(logits=self.lm_head(hidden.last_hidden_state),
                                         router_logits=hidden.router_logits)


def router_regularization(router_logits, top_k):
    """Unweighted OLMoE-0924 load and router-z terms for equal-length packed layers.

    Both denominators include the number of selected experts, as in the training
    fork of MegaBlocks' batched_load_balancing_loss. HF's legacy loss differs.
    """
    if not router_logits:
        raise ValueError("router_regularization requires router logits from each decoder layer")
    loads, z_losses = [], []
    for layer in router_logits:
        logits = layer.float().reshape(-1, layer.shape[-1])
        tokens, experts = logits.shape
        probabilities = logits.softmax(dim=-1)
        indices = probabilities.detach().topk(top_k, dim=-1).indices.reshape(-1)
        counts = probabilities.new_zeros(experts)
        counts.scatter_add_(0, indices, torch.ones_like(indices, dtype=counts.dtype))
        loads.append(torch.dot(counts, probabilities.mean(0)) * (experts / (tokens * top_k)))
        z_losses.append(torch.logsumexp(logits, dim=-1).square().mean() / top_k)
    return torch.stack(loads).mean(), torch.stack(z_losses).mean()


@torch.no_grad()
def restore_native_rope(model):
    """Rebuild exact FP32 frequencies after DeepSpeed casts the entire module to BF16."""
    for rotary in model.modules():
        if isinstance(rotary, OlmoeRotaryEmbedding):
            frequencies, scale = rotary.rope_init_fn(rotary.config, rotary.inv_freq.device)
            if frequencies.dtype != torch.float32:
                raise RuntimeError("OLMoE's inverse RoPE frequencies must be constructed in FP32")
            rotary.inv_freq = rotary.original_inv_freq = frequencies
            rotary.attention_scaling = scale


@torch.no_grad()
def _native_model(config):
    # Allocate model parameters in BF16 even outside ZeRO. HF explicitly creates
    # FP32 inverse frequencies for RoPE, which a blanket model.bfloat16() would round.
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with no_init_weights():
            model = NativeOlmoeForCausalLM(config)
    finally:
        torch.set_default_dtype(previous_dtype)

    def init_projection(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # OLMoE's normal recipe uses the same truncated distribution for all
            # projections, router, embeddings and LM head. RMSNorm starts at one.
            std = config.initializer_range
            sample = torch.empty_like(module.weight, dtype=torch.float32)
            nn.init.trunc_normal_(sample, std=std, a=-3 * std, b=3 * std)
            module.weight.copy_(sample)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.zero_()

    # ZeRO-3's override_module_apply gathers and broadcasts each leaf before
    # repartitioning; initialize inside the caller's zero.Init context.
    model.apply(init_projection)
    return model


def build_model(config, scheme, *, gradient_checkpointing=False, precision_backend="fp32_sim"):
    """Construct random weights from the caller's seed without fetching a checkpoint."""
    if precision_backend not in {"native_bf16", "fp32_sim"}:
        raise ValueError(f"Unknown precision backend {precision_backend!r}")
    native = precision_backend == "native_bf16"
    config._attn_implementation = "sdpa" if native else "eager"
    config.use_cache = False
    model = _native_model(config) if native else OlmoeForCausalLM(config)
    expected_dtype = torch.bfloat16 if native else torch.float32
    if any(p.dtype != expected_dtype for p in model.parameters()):
        raise ValueError(f"{precision_backend} requires {expected_dtype} model parameters")
    set_precision(model, scheme, precision_backend)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def set_zero3_leaf_modules(model):
    """Gather one complete sparse MLP, so all ranks follow the same gather order."""
    from deepspeed.utils import set_z3_leaf_modules

    set_z3_leaf_modules(model, [OlmoeSparseMoeBlock])
    leaves = [layer.mlp for layer in model.model.layers]
    if not all(getattr(layer, "_z3_leaf", False) for layer in leaves):
        raise RuntimeError("DeepSpeed did not mark every sparse MLP as a ZeRO-3 leaf")
    return len(leaves)


build_config = make_config
set_scheme = set_precision
mark_zero_leaf = set_zero3_leaf_modules
