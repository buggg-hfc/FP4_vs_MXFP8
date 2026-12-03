"""Restore the final committed H20 SFT checkpoint for same-scheme inference."""
import json
from pathlib import Path


SCHEMES = (
    "bf16", "mxfp8_train", "hif4_thr_3mm",
    "nvint4_dy_ts_ue5m3_3mm", "nvfp4_dy_ts_ue5m3_3mm",
)


def inspect_checkpoint(run_dir, scheme):
    """Return checkpoint identity. Requires the source project on sys.path."""
    import train as state
    from sft_train import PROTOCOL

    run_dir = Path(run_dir)
    spec = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if (scheme not in SCHEMES or spec.get("scheme") != scheme
            or spec.get("protocol") != PROTOCOL or spec.get("task") != "sft"
            or spec.get("preset") != "official" or spec.get("synthetic_data") is not False
            or spec.get("backend") != "zero3" or spec.get("precision_backend") != "native_bf16"):
        raise ValueError(f"{run_dir} must be a formal native BF16-carrier OLMoE SFT run for {scheme}")
    digest = state.fingerprint(spec)
    valid = state.complete_checkpoints(run_dir / "checkpoints", digest)
    if not valid or valid[0][0] != spec["steps"]:
        latest = valid[0][0] if valid else None
        raise ValueError(f"{run_dir}: expected a complete checkpoint at step {spec['steps']}, found {latest}")
    step, tag = valid[0]
    if spec["model_config"].get("model_type") != "olmoe":
        raise ValueError(f"Unexpected model type in {run_dir / 'run.json'}")
    code_dir = Path(state.__file__).resolve().parent
    hashes = spec["code_sha256"]
    checked = {"modeling.py", *(k for k in hashes if k.startswith("quant_sim/"))}
    if "quant_sim/quant_linear.py" not in checked:
        raise ValueError(f"Missing original quantization code fingerprint in {run_dir}")
    for name in sorted(checked):
        if name not in hashes or state.sha256(code_dir / name) != hashes[name]:
            raise ValueError(f"Evaluation code differs from SFT fingerprint: {name} ({run_dir})")
    return {
        "scheme": scheme, "tag": tag, "step": step, "seed": spec["seed"], "run_hash": digest,
        "model_config": spec["model_config"], "tokenizer_sha256": spec["tokenizer_sha256"],
        "train_sha256": spec["train_sha256"], "valid_sha256": spec["valid_sha256"],
        "training_torch": spec["torch"], "training_transformers": spec["transformers"],
    }


def load_tokenizer(model_dir, info):
    """Use the exact tokenizer recorded in SFT; the directory need not contain weights."""
    from sft_data import tokenizer_signature
    from transformers import AutoTokenizer

    model_dir = Path(model_dir).expanduser()
    if tokenizer_signature(model_dir) != info["tokenizer_sha256"]:
        raise ValueError(f"Tokenizer files differ from those used to train {info['scheme']}: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False, use_fast=True,
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer is missing the OLMoE EOS ID")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def _copy_state(model, state):
    """Copy each lazy CPU parameter to its destination, checking keys and shapes strictly."""
    import torch

    target = model.state_dict(keep_vars=True)
    # Some DeepSpeed versions record nonpersistent buffers as well. HF rebuilds
    # rotary inv_freq from config. Other unexpected keys indicate an incompatible model.
    runtime_buffers = set(dict(model.named_buffers())) - target.keys()
    missing = target.keys() - state.keys()
    unexpected = state.keys() - target.keys() - runtime_buffers
    if missing or unexpected:
        raise ValueError(f"Checkpoint key mismatch: missing={sorted(missing)[:8]}, extra={sorted(unexpected)[:8]}")
    with torch.no_grad():
        for name, destination in target.items():
            lazy = state[name]
            if tuple(lazy.shape) != tuple(destination.shape):
                raise ValueError(f"Shape mismatch for {name}: {lazy.shape} vs {destination.shape}")
            destination.copy_(lazy.contiguous())


def load_model(run_dir, info, device="cuda:0"):
    """Reconstruct sharded FP32 master parameters lazily into BF16 inference storage."""
    import torch
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("The training project's native BF16 GEMM requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError(f"{device} does not support native BF16")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return _restore_model(run_dir, info, device)


def _restore_model(run_dir, info, device):
    import torch
    from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
    from modeling import restore_native_rope, set_precision
    from transformers import OlmoeConfig, OlmoeForCausalLM
    from transformers.modeling_utils import no_init_weights

    run_dir = Path(run_dir)
    config = OlmoeConfig.from_dict(info["model_config"])
    config._attn_implementation = "sdpa"
    config.output_router_logits = False
    config.use_cache = True
    # NativeOlmoeForCausalLM used during SFT calls the HF forward directly when
    # packed_router_logits=False. The HF class exposes the full generation signature.
    with torch.device("meta"), no_init_weights():
        model = OlmoeForCausalLM(config).to(dtype=torch.bfloat16)
    model.to_empty(device=device)
    model.tie_weights()
    sharded = get_fp32_state_dict_from_zero_checkpoint(
        str(run_dir / "checkpoints"), tag=info["tag"], lazy_mode=True,
    )
    _copy_state(model, sharded)
    del sharded
    restore_native_rope(model)
    set_precision(model, info["scheme"], "native_bf16")
    model.requires_grad_(False)
    return model.eval()
