"""Exercise the strict real-statistics ULP gate using controlled FP32 inputs."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "requires PyTorch")
class ULPBoundaryGate(unittest.TestCase):
    def test_reference_edges_and_populations(self):
        from pq_verify_stats import _ulp_boundary_pairs
        from pq_sft import sft_pair_stats
        ref, val = _ulp_boundary_pairs()
        hist = sft_pair_stats(ref,val,chunk_size=257,sample_size=389,seed=42)["charts"]["error_ulp_hist"]
        self.assertEqual(hist["x"], [2.**-13, 2.**-12, 2.**-11])
        self.assertEqual(hist["y"], [573, 573, 382])

    def test_one_ulp_under_boundary_is_reported_with_input_bits(self):
        import pq_gpu_pair
        from pq_verify_stats import _check_pair, _ulp_boundary_pairs
        old = pq_gpu_pair._bf16_ulp_error
        def slip_below_boundary(reference, abs_delta):
            values = old(reference,abs_delta)
            return torch.nextafter(values,torch.zeros_like(values))

        ref, val = _ulp_boundary_pairs()
        with patch.object(pq_gpu_pair,"_bf16_ulp_error",side_effect=slip_below_boundary):
            with self.assertRaises(AssertionError) as error:
                _check_pair(ref,val,"cpu","probe",dict(chunk_size=257,sample_size=389,seed=42))
        message = str(error.exception)
        self.assertIn("probe/charts.error_ulp_hist", message)
        details = json.loads(message.split("; ULP probe: ")[1])
        self.assertEqual(details["shape"],list(ref.shape))
        self.assertEqual(len(details["examples"]),4)
        self.assertTrue(details["differing_bins"])
        for example in details["examples"]:
            self.assertEqual(example["cpu_bin"],example["device_bin"]+1)
            self.assertLess(example["device_ulp"], example["cpu_ulp"])
            self.assertRegex(example["ref_fp32_bits"],r"^0x[0-9a-f]{8}$")

if __name__ == "__main__":
    unittest.main()
