import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from diagnostic_kl import (ValidationKL, _local_weight_histograms, compare_probes, probe_path, prune_probes,
                           save_probe, valid_probe)


class TinyWeights(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(3, 3, bias=False)
        self.norm = nn.LayerNorm(3, bias=False)
        with torch.no_grad():
            self.q_proj.weight.copy_(torch.arange(-4., 5.).reshape(3, 3))
            self.norm.weight.copy_(torch.tensor([0., .01, -.02]))


def spec(scheme):
    return dict(scheme=scheme, seed=42, model_config={"vocab_size": 3},
                train_sha256="train", valid_sha256="valid", seq_len=2, code_sha256={"train.py": "old"})


def save_run(folder, cfg):
    folder.mkdir(exist_ok=True)
    (folder / "run.json").write_text(json.dumps(cfg))


def probe(model, logits):
    sample = ValidationKL(total_tokens=4, positions=4)
    sample.observe(logits[1:], 2)
    sample.observe(logits[:1], 0)
    return sample.collect(model, torch.device("cpu"), 8)


def partitioned_model(rank):
    model = TinyWeights()
    for p in model.parameters():
        data = p.data.flatten()
        n = (len(data) + 1) // 2
        shard = torch.full((n,), 123456., dtype=data.dtype)
        owned = data[rank * n:(rank + 1) * n]
        shard[:len(owned)] = owned
        p.ds_tensor, p.ds_shape = shard, tuple(p.shape)
        p.data = torch.empty(0)
    return model


def zero_worker(rank, root):
    import torch.distributed as dist

    root = Path(root)
    dist.init_process_group("gloo", init_method=(root / "init").as_uri(), rank=rank, world_size=2)
    try:
        model = partitioned_model(rank)
        logits = torch.arange(12.).reshape(2, 2, 3)
        sample = ValidationKL(4, 4)
        sample.observe(logits[rank:rank+1], rank * 2)
        payload = sample.collect(model, "cpu", 8)
        if rank == 0:
            save_probe(root, 1, spec("bf16"), payload)
    finally:
        dist.destroy_process_group()


class DiagnosticKLTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = TinyWeights()
        self.logits = torch.tensor([[[1., 0., -3.], [4., 0., -1.]],
                                   [[-1., 1., 3.], [3., 1., -1.]]])

    def test_paired_metrics_and_provenance(self):
        a, b = self.root/"bf16", self.root/"hif4_thr_3mm"
        sa, sb = spec(a.name), spec(b.name)
        save_run(a, sa)
        save_run(b, sb)
        other = self.logits.flip(-1)
        candidate = save_probe(b, 3, None, probe(self.model, other))
        with torch.no_grad():
            self.model.q_proj.weight.fill_(20.)
        ref = save_probe(a, 3, None, probe(self.model, self.logits))
        rows = {r["scope"]: r for r in compare_probes(ref, candidate)}
        lp, lq = self.logits.double().log_softmax(-1), other.double().log_softmax(-1)
        expected = (lp.exp() * (lp - lq)).sum(-1).mean()
        self.assertAlmostEqual(rows["overall"]["next_token_kl"], expected.item(), places=6)
        self.assertEqual(rows["overall"]["sampled_weights"], 11)
        self.assertEqual(rows["overall"]["total_weights"], 12)
        self.assertGreater(rows["q_proj"]["weight_hist_kl"], 0)
        self.assertEqual(rows["norm"]["weight_hist_kl"], 0)
        self.assertIsNone(rows["norm"]["next_token_kl"])
        self.assertTrue(valid_probe(a, 3))
        self.assertFalse(valid_probe(a, 2))
        sb["seed"] = 43
        save_probe(b, 3, sb, probe(self.model, other))
        with self.assertRaisesRegex(ValueError, "protocol"):
            compare_probes(ref, candidate)
        self.assertFalse(valid_probe(b, 3))
        ref.write_bytes(b"incomplete")
        self.assertFalse(valid_probe(a, 3))

    def test_migration_and_rollback(self):
        old, new = self.root / "r", self.root / "q"
        a, b = spec("bf16"), spec("mxfp8_train")
        b.update(code_sha256={"train.py": "new"}, diagnostics={"kl_steps": [1, 2]})
        for folder, cfg in ((old, a), (new, b)):
            save_run(folder, cfg)
            encoded = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
            sidecar = dict(run_hash=hashlib.sha256(encoded).hexdigest(), code_sha256=b["code_sha256"],
                           diagnostics=b["diagnostics"])
            (folder / "diagnostic_config.json").write_text(json.dumps(sidecar))
            for step in (1, 2):
                save_probe(folder, step, None, probe(self.model, self.logits))
        self.assertEqual(compare_probes(probe_path(old, 1), probe_path(new, 1))[0]["next_token_kl"], 0.)
        orphan = probe_path(old, 1).parent / ".kl-crashed"
        orphan.write_bytes(b"partial")
        prune_probes(old, 1)
        self.assertFalse(orphan.exists())
        self.assertTrue(valid_probe(old, 1))
        self.assertFalse(probe_path(old, 2).exists())
        self.assertTrue(probe_path(new, 2).is_file())

    def test_missing_positions_rejected(self):
        sample = ValidationKL(4, 4)
        sample.observe(self.logits[:1], 0)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            sample.collect(self.model, "cpu", 8)

    def test_partition_ownership_matches_whole_model(self):
        _, totals, whole, layout = _local_weight_histograms(self.model, "cpu", 8, 0, 1)
        local = [_local_weight_histograms(partitioned_model(r), "cpu", 8, r, 2) for r in (0, 1)]
        for _, n, _, signature in local:
            np.testing.assert_array_equal(n, totals)
            self.assertEqual(signature, layout)
        torch.testing.assert_close(local[0][2] + local[1][2], whole)

    @unittest.skipUnless(torch.distributed.is_available() and torch.distributed.is_gloo_available(), "Gloo needed")
    def test_two_rank_shard_padding_and_position_aggregation(self):
        try:
            torch.multiprocessing.spawn(zero_worker, args=(str(self.root),), nprocs=2)
        except torch.multiprocessing.ProcessRaisedException as exc:
            if "gloo/transport/tcp/device.cc" in str(exc) and "Operation not permitted" in str(exc):
                self.skipTest("Gloo networking was denied by this execution environment")
            raise
        single = save_probe(self.root / "single", 1, spec("mxfp8_train"),
                            probe(self.model, torch.arange(12.).reshape(2, 2, 3)))
        rows = compare_probes(probe_path(self.root, 1), single)
        self.assertTrue(all(r["weight_hist_kl"] == 0. for r in rows))
        self.assertEqual(rows[0]["next_token_kl"], 0.)


if __name__ == "__main__":
    unittest.main()
