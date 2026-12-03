"""Load a local HF OLMoE base checkpoint for SFT and install the training precision policy."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from train import fingerprint, sha256


def _weight_files(directory):
    from safetensors import safe_open

    single = directory / "model.safetensors"
    index = directory / "model.safetensors.index.json"
    if (directory / "adapter_config.json").exists():
        raise ValueError("SFT needs the full base model; point --model-dir at its local Hugging Face directory")
    if single.is_file() and index.is_file():
        raise ValueError(f"Ambiguous checkpoint: {directory} has both a single-file model and a shard index")
    if single.is_file():
        # Also catches Git-LFS pointer files before the distributed run starts.
        with safe_open(str(single), framework="pt", device="cpu") as tensor_file:
            if not tensor_file.keys():
                raise ValueError(f"Empty checkpoint: {single}")
        return [single]
    if not index.is_file():
        raise FileNotFoundError(f"Missing local model.safetensors or model.safetensors.index.json in {directory}")
    weight_map = json.loads(index.read_text()).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Empty or invalid weight_map: {index}")
    by_shard = defaultdict(set)
    for name, shard in weight_map.items():
        if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid shard filename for {name}: {shard!r}")
        by_shard[shard].add(name)
    paths = [index]
    for name, expected in sorted(by_shard.items()):
        path = directory / name
        with safe_open(str(path), framework="pt", device="cpu") as tensor_file:
            actual = set(tensor_file.keys())
        if actual != expected:
            raise ValueError(f"Index and safetensors header disagree: {name} (missing {len(expected - actual)}, "
                             f"unexpected {len(actual - expected)})")
        paths.append(path)
    return paths


def model_identity(model_dir, *, tiny=False):
    """Call on rank zero. The same bytes at different absolute paths have the same identity."""
    if tiny:
        recipe = {"kind": "tiny_random_smoke", "recipe": "olmoe_native_tiny_v1"}
        return {**recipe, "sha256": fingerprint(recipe)}
    directory = Path(model_dir)
    files = [directory / "config.json", *_weight_files(directory)]
    checksums = {p.name: sha256(p) for p in files}
    return {"kind": "local_pretrained_safetensors", "sha256": fingerprint(checksums), "files": checksums}


def load_config(model_dir, *, tiny=False):
    from modeling import make_config
    from transformers import OlmoeConfig

    if tiny:
        cfg = make_config("tiny")
    else:
        directory = Path(model_dir)
        raw = json.loads((directory / "config.json").read_text())
        if raw.get("model_type") != "olmoe":
            raise ValueError(f"{directory} is not an OLMoE base checkpoint (model_type={raw.get('model_type')!r})")
        cfg = OlmoeConfig.from_pretrained(str(directory), local_files_only=True)
    cfg.use_cache = False
    cfg.output_router_logits = False
    return cfg


def _load_pretrained(model_dir, config, scheme, precision_backend):
    import torch
    from modeling import NativeOlmoeForCausalLM, restore_native_rope, set_precision

    native = precision_backend == "native_bf16"
    model, info = NativeOlmoeForCausalLM.from_pretrained(
        str(Path(model_dir)), local_files_only=True, use_safetensors=True, config=config,
        attn_implementation="sdpa" if native else "eager",
        torch_dtype=torch.bfloat16 if native else torch.float32, output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info[key]:
            raise RuntimeError(f"Incomplete pretrained OLMoE load, {key}: {info[key][:8]}")
    expected_tied = bool(config.tie_word_embeddings)
    if (model.get_input_embeddings().weight is model.get_output_embeddings().weight) != expected_tied:
        raise RuntimeError("Embedding/LM-head weight tying differs from the source checkpoint configuration")
    if native:
        restore_native_rope(model)
    return set_precision(model, scheme, precision_backend)


def build_sft_engine(a, cfg, device, world):
    """Create training engine, underlying OLMoE, optimizer, and the strong HF ZeRO config reference."""
    import torch
    from modeling import (NativeOlmoeForCausalLM, build_model, restore_native_rope,
                          set_precision, set_zero3_leaf_modules)
    from train import zero_config

    plain = a.backend == "plain"
    backend = a.precision_backend
    if backend != "native_bf16" and not (backend == "fp32_sim" and plain and a.tiny and device.type == "cpu"):
        raise ValueError("fp32_sim is only supported for a tiny CPU SFT smoke test")
    betas = tuple(getattr(a, "betas", (.9, .999)))
    hf_ds = None
    if not plain:
        import deepspeed
        from transformers.integrations import HfDeepSpeedConfig

        settings = zero_config(a, world)
        if "optimizer" in settings:
            settings["optimizer"]["params"]["betas"] = list(betas)
        deepspeed.init_distributed(dist_backend="nccl")
        # HF detects ZeRO-3 via this weakly referenced object. Its from_pretrained
        # constructs the model partitioned and gathers each module to load a shard.
        hf_ds = HfDeepSpeedConfig(settings)

    if not a.tiny:
        model = _load_pretrained(a.model_dir, cfg, a.scheme, backend)
    elif not plain:
        with deepspeed.zero.Init(config_dict_or_path=settings, mem_efficient_linear=False):
            model = build_model(cfg, a.scheme, precision_backend=backend)
    elif backend == "native_bf16":
        model = build_model(cfg, a.scheme, precision_backend=backend)
    else:
        cfg._attn_implementation = "eager"
        model = set_precision(NativeOlmoeForCausalLM(cfg), a.scheme, backend)

    if a.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": not plain})
    model.train()
    if plain:
        model.to(device)
    else:
        set_zero3_leaf_modules(model)
        if any(p.dtype != torch.bfloat16 or not hasattr(p, "ds_id") for p in model.parameters()):
            raise RuntimeError("Expected all native SFT parameters to be BF16 and partitioned by ZeRO-3")
    trainable = list(model.parameters())
    if not all(p.requires_grad for p in trainable):
        raise RuntimeError("The SFT recipe fine-tunes all OLMoE weights")
    optimizer = None
    if plain or a.optimizer_offload == "none":
        optimizer = torch.optim.AdamW(trainable, lr=a.lr, betas=betas, weight_decay=a.weight_decay,
                                      eps=1e-8, foreach=False)
    if plain:
        return model, model, optimizer, hf_ds
    engine, optimizer, _, _ = deepspeed.initialize(
        model=model, model_parameters=trainable, optimizer=optimizer, config=settings, dist_init_required=False,
    )
    restore_native_rope(model)
    return engine, model, optimizer, hf_ds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path,
                        default=Path("/mnt/nvme1n1/wgbias/models/OLMoE-1B-7B-0924"))
    parser.add_argument("--tiny", action="store_true", help="inspect the random offline smoke model")
    args = parser.parse_args()
    cfg = load_config(args.model_dir, tiny=args.tiny)
    identity = model_identity(args.model_dir, tiny=args.tiny)
    print(json.dumps({"initialization": identity["kind"], "sha256": identity["sha256"],
                      "layers": cfg.num_hidden_layers, "experts": cfg.num_experts,
                      "active_experts": cfg.num_experts_per_tok, "vocab": cfg.vocab_size,
                      "tie_word_embeddings": cfg.tie_word_embeddings}, ensure_ascii=False))


if __name__ == "__main__":
    main()
