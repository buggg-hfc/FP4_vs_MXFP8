"""CPU regression checks for the B200 temporal dW contract (no model weights required)."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from temporal_state import TemporalState


PROJ = "model.layers.0.self_attn.q_proj"
SCHEME = "hif4_thr_3mm"


def step(state, number, delta):
    state.begin(number)
    state.observe(SCHEME, PROJ, "wgrad", np.zeros_like(delta), delta)
    state.finish()


def tensors(folder):
    base = folder / "temporal/rank-00000"
    manifest = json.loads((base / "state.json").read_text())
    entry, = manifest["entries"]
    return np.load(base / entry["sum_file"]), np.load(base / entry["count_file"]), entry


class CoordinateBiasTest(unittest.TestCase):
    def test_signed_sum_and_full_matrix_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = TemporalState(root, rank=0, chunk_elements=2)
            state.restore(None, 0)
            step(state, 1, np.array([[1., -1.], [2., -2.]], np.float32))
            step(state, 64, np.array([[3., -3.], [-2., 2.]], np.float32))
            cp = root / "checkpoint64"
            state.snapshot(cp, 64)
            total, count, entry = tensors(cp)
            np.testing.assert_array_equal(total, [[4., -4.], [0., 0.]])
            np.testing.assert_array_equal(count, [2, 2])
            saved = entry["stats"]["temporal_sum"]
            for field, value in {"mean": 0., "min": -4., "max": 4.,
                                 "rms": 8. ** 0.5, "std": 8. ** 0.5}.items():
                self.assertAlmostEqual(saved[field], value)
            self.assertEqual(entry["stats"]["temporal_mean"]["max"], 2.)
            hist = json.loads((cp / "temporal/rank-00000/history/step-00000064.json").read_text())
            self.assertEqual(hist["entries"][0]["temporal_sum"], saved)

    def test_replay_from_checkpoint_discards_uncommitted_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = np.array([[2., -3.]], np.float32)
            state = TemporalState(root, rank=0)
            state.restore(None, 0)
            step(state, 1, base)
            first = root / "checkpoint1"
            state.snapshot(first, 1)
            state.begin(64)
            state.observe(SCHEME, PROJ, "wgrad", base, base + 99)
            resumed = TemporalState(root, rank=0)
            resumed.restore(first, 1)
            step(resumed, 64, -base)
            latest = root / "checkpoint64"
            resumed.snapshot(latest, 64)
            np.testing.assert_array_equal(tensors(first)[0], base)
            np.testing.assert_array_equal(tensors(latest)[0], [[0., 0.]])
            np.testing.assert_array_equal(tensors(latest)[1], [2])


if __name__ == "__main__":
    unittest.main()
