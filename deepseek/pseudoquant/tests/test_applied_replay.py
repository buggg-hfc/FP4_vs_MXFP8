import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import replay_applied as replay
from pq_engine import View
from unified_metrics.records import iter_records
from unified_metrics.stats import finalize


def slots(features):
    x = np.ones((5, features), dtype=np.float32)
    w = np.ones((features, 4), dtype=np.float32)
    dy = np.ones((5, 4), dtype=np.float32)
    def view(arr, role):
        return [View(arr, dict(parameter_layout=None, role=role, key=role, path=role + ".pt",
                               phase="local", call_id=1, identity_evidence={}), False)]
    return {("Y","left"):view(x,"A"), ("Y","right"):view(w,"W"),
            ("dX","left"):view(dy,"dY"), ("dX","right"):view(w.T,"W"),
            ("dW","left"):view(x.T,"A"), ("dW","right"):view(dy,"dY")}


class NumpyBackend:
    reference_gemm = staticmethod(np.matmul)


def perturbed(backend, op, role, scheme, resident, original_operands):
    # Vanishes only if both outputs are rounded to BF16 before the statistics.
    shift = 2**-12 if scheme == replay.runner.SCHEMES[0] else 0.25
    return op.raw_reference + np.float32(shift)


class AppliedScopes(unittest.TestCase):
    def rows(self, phases, steps=(1,15,30)):
        return list(replay.collect({(2,0):phases}, (0,3,"experts.down"),
                                   steps, NumpyBackend(), False, []))

    @patch.object(replay.old, "compute_candidate", side_effect=perturbed)
    def test_directions_bands_and_nonconsecutive_temporal_prefix(self, _):
        rows = self.rows({1:slots(3), 30:slots(3)})
        scheme = replay.runner.SCHEMES[0]
        self.assertEqual({r["group"] for r in rows}, {"Y", "dA", "dW"})
        self.assertTrue(all(r["boundary"] == "applied_bf16" for r in rows))
        single = [r for r in rows if r["scheme"] == scheme and r["step"] == 1 and r["group"] == "dW"
                  and r["kind"] == "pair"]
        self.assertEqual({r["band"] for r in single}, {"all", "0%-10%", "10%-30%", "30%-70%", "70%-100%"})
        self.assertEqual(sum(r["state"]["paired_finite_count"] for r in single if r["band"] != "all"), 12)
        for row in single:
            self.assertEqual(row["state"]["same_direction_equal_count"], row["state"]["paired_finite_count"])
        last = [r for r in rows if r["kind"] == "temporal" and r["step"] == 30]
        self.assertTrue(all(r["summary"]["sampled_steps"] == [1,30] for r in last))
        for row in last:
            self.assertEqual(row["summary"]["n"], 12)
            self.assertEqual(row["summary"]["mean"], 0.0 if row["scheme"] == scheme else .5)

    @patch.object(replay.old, "compute_candidate", side_effect=perturbed)
    def test_parameter_layout_or_shape_change_rejected(self, _):
        with self.assertRaisesRegex(ValueError, "dW 参数分片或形状发生变化"):
            self.rows({1:slots(3), 30:slots(2)})


@unittest.skipUnless(importlib.util.find_spec("torch"), "real .pt fixture needs PyTorch")
class ArchiveIntegration(unittest.TestCase):
    def test_schema2_archive_to_committed_records_and_resume(self):
        fixture_src = replay.REPLAY / "tests/test_pseudoquant.py"
        spec = importlib.util.spec_from_file_location("schema2_fixture", fixture_src)
        fixture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixture)
        import torch
        from pq_vendor.sft.quant_linear import gemm

        with tempfile.TemporaryDirectory() as tmp:
            out, capture = Path(tmp) / "out", Path(tmp) / "capture"
            fixture.make_capture(capture)
            cmd = [sys.executable, str(PROJECT / "replay_applied.py"), "--root", str(capture),
                   "--out", str(out), "--device", "cpu", "--workers", "1", "--blas-threads", "1"]
            subprocess.run(cmd, check=True)
            info = json.loads((out / "summary.json").read_text())
            self.assertEqual((info["status"], info["completed_scopes"]), ("success", 2))
            rows = list(iter_records(out))
            for component, expert in ((fixture.DENSE, None),(fixture.EXPERT,8),(fixture.EXPERT,42)):
                for scheme in fixture.SCHEMES:
                    total = None
                    for step in fixture.STEPS:
                        x, _, dy = fixture.fixture_arrays(expert, step)
                        raw = gemm(dy.T.float(), x.float(), scheme, lhs_is_dy=True, backend="fp32_sim")
                        ref = torch.mm(dy.T.float(), x.float()).to(torch.bfloat16).double().T
                        delta = (raw.to(torch.bfloat16).double().T - ref).numpy()
                        total = delta.copy() if total is None else total + delta
                        matched = [r for r in rows if (r["component"],r["expert"],r["group"],r["scheme"],r["step"])
                                   == (component,expert,"dW",scheme,step)]
                        temporal, = [r["summary"] for r in matched if r["kind"] == "temporal"]
                        np.testing.assert_allclose([temporal[k] for k in ("mean","min","max","rms","std")],
                                                   [total.mean(),total.min(),total.max(),
                                                    np.sqrt(np.mean(total**2)),total.std()],rtol=1e-11)
                        bands = {r["band"]:r["state"] for r in matched if r["kind"] == "pair"}
                        self.assertEqual(len(bands),5)
                        order = np.argsort(abs(ref.numpy()).ravel(), kind="stable")
                        for band_index, name in enumerate(("0%-10%","10%-30%","30%-70%","70%-100%")):
                            lo,hi = (0,10,30,70,100)[band_index:band_index+2]
                            part = delta.ravel()[order[len(order)*lo//100:len(order)*hi//100]]
                            self.assertAlmostEqual(finalize(bands[name])["mae"], np.abs(part).mean())
            original = {p:p.stat().st_mtime_ns for p in (out/"records").rglob("*.jsonl.gz")}
            subprocess.run(cmd, check=True)
            self.assertEqual(original, {p:p.stat().st_mtime_ns for p in original})
            attention, marker = replay.scope_paths(out, (0,0,fixture.DENSE))
            expert, _ = replay.scope_paths(out, (0,0,fixture.EXPERT))
            attention.write_bytes(b"truncated")
            subprocess.run(cmd, check=True)
            self.assertEqual(expert.stat().st_mtime_ns, original[expert])
            self.assertEqual(json.loads(marker.read_text())["sha256"], replay.checksum(attention))
            self.assertEqual(len(list(iter_records(out))), len(rows))
            self.assertFalse(any(p.suffix in (".pt", ".npz", ".npy") for p in out.rglob("*")))


if __name__ == "__main__":
    unittest.main()
