"""Numerical, journal, reporting and two-rank regression checks (CPU is sufficient)."""
from datetime import timedelta
import gzip
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from diagnostic_detail import DetailCumulative, group_key, operator_groups, tensor_metrics
from diagnostic_probe import OperatorProbe
from diagnostic_stats import coordinate_indices, tensor_raw_from_vector, tensor_vector
from diagnostic_store import OperatorRows, prune_after, read_steps, write_step


def geometry(ref, est, chunk=7):
    return tensor_metrics(tensor_raw_from_vector(tensor_vector(ref, est, chunk_elements=chunk)))


def make_probe(step=1, layers=(0,), experts=(0,), limit=100):
    return OperatorProbe(device="cpu", step=step, max_elements=limit, layers=layers, experts=experts,
                         detail_groups=operator_groups(layers, experts), tensor_chunk_elements=7)


def observed(rows):
    return [r for r in rows.tensor_rows if r["raw"]["n"]]


def _distributed_worker(rank, directory, bad):
    root = Path(directory)
    dist.init_process_group("gloo", init_method=(root/"rendezvous").as_uri(), rank=rank,
                            world_size=2, timeout=timedelta(seconds=60))
    try:
        p = make_probe(experts=(0, 1))
        ref = torch.tensor([[1., 2.]]) * (1024 if rank else 1)
        est = ref * (1.5 if rank else .5)
        if bad and rank:
            est[0, 0] = float("nan")
        p.record_pair("model.layers.0.mlp.experts.0.down_proj", "wgrad", ref, est)
        if rank:
            p.record_pair("model.layers.0.mlp.experts.1.down_proj", "wgrad", ref, ref * 2)
        try:
            rows = p.finish()
        except FloatingPointError:
            (root/f"bad-rank-{rank}").write_text("detected")
        else:
            if bad:
                raise AssertionError("every rank must reject a nonfinite probe")
            if rank == 0:
                write_step(root, 1, rows, metadata={"scheme": "bf16", "world": 2, "microbatch": 0})
    finally:
        dist.destroy_process_group()


class GeometryTests(unittest.TestCase):
    def test_equal_and_signed_scaling(self):
        ref = torch.tensor([[1., -2., 4., 8.]])
        for factor in (1., .5, 2., -.5, 0.):
            with self.subTest(factor=factor):
                alpha, orth, status = geometry(ref, ref * factor)
                self.assertEqual(status, "ok")
                self.assertEqual(alpha, factor)
                self.assertEqual(orth, 0.)

    def test_known_orthogonal_error(self):
        ref = torch.tensor([[1., 1.]])
        alpha, orth, _ = geometry(ref, torch.tensor([[1.25, .75]]))
        self.assertEqual(alpha, 1.)
        self.assertEqual(orth, .25)

    def test_small_orthogonal_error_is_not_cancelled(self):
        ref = torch.ones(1, 100)
        est = ref.clone()
        est[0, 0] += 2**-20
        alpha, orth, _ = geometry(ref, est)
        expected = torch.linalg.vector_norm(est.double() - alpha * ref.double()) / 10
        self.assertGreater(orth, 0.)
        self.assertAlmostEqual(orth, expected.item(), places=18)

    def test_chunk_size_does_not_change_geometric_definition(self):
        ref = torch.arange(1., 101.).reshape(10, 10)
        est = ref * .5
        est[0, 0] += .25
        a, b = geometry(ref, est, 1), geometry(ref, est, 1000)
        self.assertAlmostEqual(a[0], b[0], places=16)
        self.assertAlmostEqual(a[1], b[1], places=16)
        self.assertEqual(a[2], b[2])

    def test_zero_reference_is_na(self):
        self.assertEqual(geometry(torch.zeros(2, 2), torch.ones(2, 2)),
                         (None, None, "zero_reference_energy"))

    def test_reduction_does_not_modify_inputs_or_rng(self):
        ref = torch.arange(1., 10.).reshape(3, 3)
        est = ref.clone()
        before = torch.get_rng_state().clone()
        geometry(ref, est)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(torch.equal(ref, est))


class ProbeTests(unittest.TestCase):
    def test_full_tensor_metric_is_independent_of_coordinate_cap(self):
        p = make_probe(limit=1)
        name = "model.layers.0.mlp.experts.0.down_proj"
        ref = torch.ones(1, 20)
        idx = coordinate_indices(p.seed, name, "wgrad", ref.shape, 1, "cpu")
        est = torch.zeros_like(ref)
        est.reshape(-1)[idx] = 1
        p.record_pair(name, "wgrad", ref, est)
        rows = p.finish()
        result = observed(rows)[0]
        alpha, orth, _ = tensor_metrics(result["raw"])
        self.assertEqual(result["raw"]["n"], 20)
        self.assertEqual(alpha, .05)
        self.assertAlmostEqual(orth, math.sqrt(.0475))
        coarse = next(r for r in rows if r["module"] == "down_proj" and r["operation"] == "wgrad")
        self.assertEqual(coarse["raw"]["n"], 1)
        self.assertEqual(coarse["raw"]["error_sum"], 0.)

    def test_layer_expert_projection_and_direction_are_not_merged(self):
        p = make_probe(layers=(0, 1), experts=(0, 1))
        ref = torch.ones(2, 5)
        p.record_pair("model.layers.0.mlp.experts.0.down_proj", "wgrad", ref, ref * .5)
        p.record_pair("model.layers.1.mlp.experts.1.up_proj", "dgrad", ref, ref * 2)
        rows = p.finish()
        actual = {group_key(r): tensor_metrics(r["raw"])[0] for r in observed(rows)}
        self.assertEqual(actual, {(0, 0, "down_proj", "wgrad"): .5,
                                  (1, 1, "up_proj", "dgrad"): 2.})

    def test_dw_percentiles_conserve_count_and_signed_sum(self):
        p = make_probe()
        ref = torch.arange(1., 21.).reshape(4, 5)
        p.record_pair("model.layers.0.mlp.experts.0.down_proj", "wgrad", ref, ref * .5)
        rows = p.finish()
        bands = [r for r in rows.dw_rows if r["module"] == "down_proj"]
        all_row = next(r for r in bands if r["band"] == "all")
        parts = [r for r in bands if r["band"] != "all"]
        self.assertEqual([r["n"] for r in parts], [2, 4, 4, 4, 6])
        self.assertEqual(sum(r["n"] for r in parts), all_row["n"])
        self.assertEqual(sum(r["error_sum"] for r in parts), all_row["error_sum"])
        self.assertEqual(parts[0]["error_sum"] / parts[0]["n"], -.75)

    def test_nonfinite_outside_sample_is_still_rejected(self):
        p = make_probe(limit=1)
        name = "model.layers.0.mlp.experts.0.down_proj"
        ref = torch.ones(1, 20)
        idx = coordinate_indices(p.seed, name, "wgrad", ref.shape, 1, "cpu").item()
        est = ref.clone()
        est[0, (idx+1) % 20] = float("nan")
        p.record_pair(name, "wgrad", ref, est)
        with self.assertRaises(FloatingPointError):
            p.finish()

    def test_idle_expert_is_reported_but_not_averaged_as_zero(self):
        rows = make_probe(experts=(0, 1)).finish()
        self.assertTrue(rows.tensor_rows)
        self.assertTrue(all(tensor_metrics(r["raw"])[2] == "not_observed" for r in rows.tensor_rows))
        cumulative = DetailCumulative()
        cumulative.update(1, rows.dw_rows, rows.tensor_rows)
        self.assertTrue(all(r["valid_steps"] == 0 and r["alpha_mean"] is None
                            for r in cumulative.tensor_rows()))

    def test_shadow_replays_all_four_formats_with_same_coordinates(self):
        from sft_shadow import CANDIDATES, SFTProbe
        from quant_sim.quant_linear import gemm
        p = SFTProbe(trajectory="bf16", shadow=True, device="cpu", step=1, max_elements=3,
                     layers=[0], experts=[0], detail_groups=operator_groups([0], [0]),
                     tensor_chunk_elements=7)
        lhs = torch.arange(1., 17.).reshape(4, 4).bfloat16().float() / 16
        rhs = lhs.T.contiguous()
        ref = gemm(lhs, rhs, "bf16")
        name = "model.layers.0.mlp.experts.0.down_proj"
        p.observe(name, "wgrad", lhs, rhs, ref, "bf16", "fp32_sim")
        p.observe(name, "wgrad", lhs, rhs, ref, "bf16", "fp32_sim")  # checkpoint duplicate
        own, shadow = p.finish()
        self.assertEqual(len(shadow), 4)
        self.assertEqual(tensor_metrics(observed(own)[0]["raw"]), (1., 0., "ok"))
        for scheme in CANDIDATES:
            actual = observed(shadow[scheme])
            self.assertEqual(len(actual), 1)
            expected = geometry(ref, gemm(lhs, rhs, scheme, lhs_is_dy=True))
            self.assertEqual(tensor_metrics(actual[0]["raw"]), expected)
            all_band = next(r for r in shadow[scheme].dw_rows
                            if r["module"] == "down_proj" and r["band"] == "all")
            self.assertEqual(all_band["calls"], 1)
            self.assertEqual(all_band["n"], 3)

    def test_two_rank_packing_and_equal_tensor_weighting_without_network(self):
        # Same real gather payloads as Gloo, with transport replaced on hosts that deny sockets.
        probes = [make_probe(experts=(0, 1)), make_probe(experts=(0, 1))]
        probes[1].rank = 1
        for rank, p in enumerate(probes):
            ref = torch.tensor([[1., 2.]]) * (1024 if rank else 1)
            p.record_pair("model.layers.0.mlp.experts.0.down_proj", "wgrad", ref,
                          ref * (1.5 if rank else .5))
        probes[1].record_pair("model.layers.0.mlp.experts.1.down_proj", "wgrad", ref, ref * 2)
        payloads = [torch.cat((p.vectors.flatten(), p.vectors.new_tensor(p.coverage).flatten(),
                               p.tensor_vectors.flatten(), p.dw_vectors.flatten())) for p in probes]
        def gather(out, local):
            self.assertTrue(torch.equal(local, payloads[0]))
            out.copy_(torch.cat(payloads))
        with patch.object(dist, "is_initialized", return_value=True), \
                patch.object(dist, "get_world_size", return_value=2), \
                patch.object(dist, "all_gather_into_tensor", side_effect=gather):
            rows = probes[0].finish()
        c = DetailCumulative()
        c.update(1, rows.dw_rows, rows.tensor_rows)
        actual = {group_key(r): r for r in c.tensor_rows()}
        self.assertEqual(actual[0, 0, "down_proj", "wgrad"]["alpha_mean"], 1.)
        self.assertEqual(actual[0, 1, "down_proj", "wgrad"]["alpha_mean"], 2.)
        self.assertEqual(actual[0, 1, "down_proj", "wgrad"]["valid_tensors"], 1)

    def test_candidate_trajectory_uses_same_operand_bf16_reference(self):
        from quant_sim.quant_linear import gemm
        lhs = torch.arange(1., 17.).reshape(4, 4).bfloat16().float() / 16
        rhs = lhs.T.contiguous()
        estimate = gemm(lhs, rhs, "hif4_thr_3mm", lhs_is_dy=True)
        p = make_probe()
        p.observe("model.layers.0.mlp.experts.0.down_proj", "wgrad", lhs, rhs,
                  estimate, "hif4_thr_3mm", "fp32_sim")
        actual = observed(p.finish())[0]
        self.assertEqual(tensor_metrics(actual["raw"]), geometry(gemm(lhs, rhs, "bf16"), estimate))

    def test_reentrant_checkpoint_observes_each_direction_once(self):
        from torch import nn
        from torch.utils.checkpoint import checkpoint
        from quant_sim.quant_linear import install_quantization
        root = nn.Module()
        root.model = nn.Module()
        root.model.layers = nn.ModuleList([nn.Module()])
        layer = root.model.layers[0]
        layer.self_attn = nn.Module()
        layer.self_attn.q_proj = nn.Linear(4, 4, bias=False)
        install_quantization(root, "hif4_thr_3mm")
        x = torch.arange(1., 9.).reshape(2, 4).requires_grad_()
        p = make_probe()
        with p.capture():
            y = checkpoint(layer.self_attn.q_proj, x, use_reentrant=True)
            y.square().sum().backward()
        rows = p.finish()
        actual = observed(rows)
        self.assertEqual({r["operation"] for r in actual}, {"fwd", "dgrad", "wgrad"})
        self.assertEqual(len(actual), 3)
        self.assertTrue(all(r["calls"] == 1 for r in rows
                            if r["module"] == "q_proj" and r["band"] == "all"))


class CumulativeAndJournalTests(unittest.TestCase):
    def test_tensor_cumulative_averages_steps_after_instances(self):
        group = dict(layer=0, expert=0, module="down_proj", operation="wgrad")
        def row(rank, alpha):
            return {**group, "rank": rank, "microbatch": 0, "shape": [1, 1],
                    "raw": dict(n=1, ref_energy=1., dot_product=alpha, orthogonal_energy=0.)}
        c = DetailCumulative()
        c.update(1, [], [row(0, .5), row(1, 1.5)])
        c.update(2, [], [row(0, 2.)])
        result = list(c.tensor_rows())[0]
        self.assertEqual(result["alpha_mean"], 1.5)  # not (0.5+1.5+2)/3
        self.assertEqual(result["valid_steps"], 2)
        self.assertEqual(result["valid_tensors"], 3)
        with self.assertRaises(ValueError):
            c.update(2, [], [])

    def test_dw_cumulative_is_sample_weighted(self):
        group = dict(layer=0, expert=0, module="down_proj", operation="wgrad", band="0-10",
                     calls=1, population=100)
        c = DetailCumulative()
        c.update(1, [{**group, "n": 1, "error_sum": 1.}], [])
        c.update(2, [{**group, "n": 9, "error_sum": 27.}], [])
        result = list(c.dw_rows())[0]
        self.assertEqual(result["signed_mean"], 2.8)
        self.assertEqual(result["n"], 10)

    def test_v1_v2_read_idempotency_and_pruning(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = make_probe()
            p.record_pair("model.layers.0.mlp.experts.0.down_proj", "wgrad",
                          torch.ones(2, 5), torch.zeros(2, 5))
            rows = p.finish()
            folder = Path(tmp)/"diagnostics"/"steps"
            folder.mkdir(parents=True)
            with gzip.open(folder/"step-00000001.json.gz", "wt") as f:
                json.dump(dict(version=1, step=1, metadata={}, rows=list(rows)), f)
            write_step(tmp, 2, rows)
            write_step(tmp, 2, rows)
            old, new = list(read_steps(tmp))
            self.assertNotIn("tensor_rows", old)
            key = lambda r: group_key(r) + (r["rank"], r["microbatch"])
            self.assertEqual({key(r): r for r in new["tensor_rows"]},
                             {key(r): r for r in rows.tensor_rows})
            changed = OperatorRows(rows, dw_rows=rows.dw_rows, tensor_rows=rows.tensor_rows)
            changed.dw_rows = [dict(r) for r in changed.dw_rows]
            changed.dw_rows[-1]["error_sum"] += 1
            with self.assertRaises(ValueError):
                write_step(tmp, 2, changed)
            prune_after(tmp, 1)
            self.assertEqual([r["step"] for r in read_steps(tmp)], [1])

    def test_report_contains_four_new_sheets_and_old_rows(self):
        from diagnostic_report import TABLES, Tables, record_operators
        from openpyxl import load_workbook
        with tempfile.TemporaryDirectory() as tmp:
            p = make_probe()
            ref = torch.ones(2, 5)
            p.record_pair("model.layers.0.mlp.experts.0.down_proj", "wgrad", ref, ref * .5)
            write_step(tmp, 1, p.finish(), metadata={"scheme": "bf16", "microbatch": 0})
            captured = []
            record_operators(Path(tmp), {"scheme": "bf16"}, 1,
                             lambda tab, step, rest: captured.append((tab, ("run", 42, "bf16", step) + rest)))
            tables = Tables(io.StringIO())
            for tab, row in captured:
                self.assertEqual(len(row), len(TABLES[tab]))
                tables.append(tab, row)
            path = Path(tmp)/"test.xlsx"
            tables.book.save(path)
            tables.write_html(Path(tmp)/"test.html")
            tables.book.close()
            book = load_workbook(path, read_only=True)
            for name in ("dW分段_逐步", "dW分段_累计", "张量指标_逐步", "张量指标_累计"):
                self.assertIn(name, book.sheetnames)
                self.assertGreater(len(list(book[name].values)), 1)
            self.assertGreater(len(list(book["误差_逐步"].values)), 1)
            book.close()


@unittest.skipIf(os.environ.get("OLMOE_SKIP_GLOO_TESTS") == "1",
                 "host denies local Gloo sockets; run these checks on the training host")
@unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo unavailable")
class DistributedTests(unittest.TestCase):
    def test_two_ranks_keep_instances_and_idle_experts(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_distributed_worker, args=(tmp, False), nprocs=2, join=True)
            record = next(read_steps(tmp))
            c = DetailCumulative()
            c.update(1, record["dw_rows"], record["tensor_rows"])
            actual = {group_key(r): r for r in c.tensor_rows()}
            self.assertEqual(actual[0, 0, "down_proj", "wgrad"]["alpha_mean"], 1.)
            self.assertEqual(actual[0, 1, "down_proj", "wgrad"]["alpha_mean"], 2.)
            self.assertEqual(actual[0, 1, "down_proj", "wgrad"]["valid_tensors"], 1)

    def test_nonfinite_is_reported_on_every_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_distributed_worker, args=(tmp, True), nprocs=2, join=True)
            self.assertTrue((Path(tmp)/"bad-rank-0").is_file())
            self.assertTrue((Path(tmp)/"bad-rank-1").is_file())


if __name__ == "__main__":
    unittest.main()
