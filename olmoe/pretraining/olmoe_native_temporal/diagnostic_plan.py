"""Resolve and freeze the operator and KL sampling plan for a whole trajectory."""


def add_arguments(parser):
    parser.add_argument("--diag-every", type=int, help="Operator sampling interval in optimizer updates; 0 disables.")
    parser.add_argument("--diag-layers", default="auto", help="auto (first/middle/last), all, or zero-based comma-separated IDs.")
    parser.add_argument("--diag-experts", default="auto", help="auto (up to four evenly spaced experts), all, or IDs.")
    parser.add_argument("--diag-elements", type=int, default=1024, help="Maximum sampled outputs per GEMM instance and rank.")
    import argparse
    parser.add_argument("--diag-detailed", action=argparse.BooleanOptionalAction, default=True,
                        help="Layer/expert dW percentile bands and full-output alpha/orthogonal L2.")
    parser.add_argument("--diag-tensor-chunk-elements", type=int, default=262144,
                        help="Maximum temporary elements per full-output FP64 reduction chunk.")
    parser.add_argument("--temporal-dtype", choices=("float32", "float64"), default="float64",
                        help="On-disk, elementwise sum precision; per-step deltas are computed in FP32.")
    parser.add_argument("--kl-snapshots", type=int, help="Maximum paired KL snapshots per scheme over the full schedule.")
    parser.add_argument("--kl-positions", type=int, default=16, help="Validation prediction positions kept per KL snapshot.")
    parser.add_argument("--kl-weight-samples", type=int, default=65536, help="Sampled weight coordinate budget per snapshot.")


def validate_arguments(parser, args):
    if args.diag_every is None:
        args.diag_every = 64 if args.precision_backend == "native_bf16" else 0
    if args.kl_snapshots is None:
        args.kl_snapshots = 8 if args.precision_backend == "native_bf16" else 0
    if min(args.diag_every, args.kl_snapshots) < 0 or min(args.diag_elements, args.kl_positions,
                                                       args.kl_weight_samples, args.diag_tensor_chunk_elements) < 1:
        parser.error("diagnostic intervals/snapshot counts must be nonnegative and sample sizes positive")


def select_ids(value, size, auto):
    if value == "auto":
        return sorted(set(auto))
    if value == "all":
        return list(range(size))
    try:
        ids = {int(i) for i in value.split(",")}
    except ValueError as exc:
        raise ValueError(f"Expected auto, all, or comma-separated IDs, got {value!r}") from exc
    if not ids or min(ids) < 0 or max(ids) >= size:
        raise ValueError(f"IDs must be in [0, {size-1}], got {value!r}")
    return sorted(ids)


def kl_steps(total, eval_every, limit):
    if not limit:
        return []
    if limit == 1:
        return [total]
    # Prefer ordinary validation updates. Add step one for an early reference.
    if total == 1:
        return [1]
    regular = range(max(2, eval_every), total, eval_every) if eval_every else ()
    count = len(regular) + 2
    selected = range(count) if count <= limit else (i * (count - 1) // (limit - 1) for i in range(limit))
    return [1 if i == 0 else total if i == count - 1 else regular[i - 1] for i in selected]


def sampling_plan(args, cfg, world):
    if not args.diag_every and not args.kl_snapshots:
        return None
    last_layer = cfg.num_hidden_layers - 1
    last_expert = cfg.num_experts - 1
    plan = {
        "version": 1, "operator_interval": args.diag_every,
        "layers": select_ids(args.diag_layers, last_layer+1, (0, last_layer//2, last_layer)),
        "experts": select_ids(args.diag_experts, last_expert+1, [round(i*last_expert/3) for i in range(4)]),
        "sample_seed": args.seed, "max_elements_per_gemm": args.diag_elements,
        "kl_steps": kl_steps(args.steps, args.eval_every, args.kl_snapshots),
        "kl_positions": min(args.kl_positions, args.eval_batches * world * args.micro_batch * args.seq_len),
        "kl_weight_samples": args.kl_weight_samples,
    }
    if args.diag_detailed:
        from diagnostic_detail import BAND_EDGES, operator_groups
        plan.update(version=2, detail_groups=operator_groups(plan["layers"], plan["experts"]),
                    dw_percentile_edges=list(BAND_EDGES),
                    tensor_chunk_elements=args.diag_tensor_chunk_elements,
                    tensor_scope="full_local_gemm_output_before_bf16_cast",
                    observed_microbatch=0, tensor_step_weighting="equal_valid_tensors",
                    tensor_cumulative_weighting="equal_valid_sampled_steps")
    if args.diag_every:
        plan["temporal"] = {
            "version": 1, "dtype": args.temporal_dtype, "delta_dtype": "float32",
            "directions": ["fwd", "dgrad", "wgrad"], "microbatch": 0,
            "sample_axis": "optimizer_update", "grouping": "rank_full_module_direction_scheme",
            "alignment": "weight_coordinate_or_rank_local_token_slot",
            "bf16_own": "zero_by_construction", "shadow_on_bf16": True,
        }
    return plan


def sample_operators(plan, step, last):
    return bool(plan and plan["operator_interval"] and
                (step == 1 or step == last or step % plan["operator_interval"] == 0))
