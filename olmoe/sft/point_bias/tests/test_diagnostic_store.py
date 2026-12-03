"""Durability, bounded storage and cumulative weighting of the sampled operator journal."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import diagnostic_store as store


def row(module, operation, n, total, band="all"):
    return dict(module=module, operation=operation, band=band, calls=2, population=128,
                raw={"n": n, "error_sum": total})


class JournalTests(unittest.TestCase):
    def test_atomic_idempotent_step_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = row("q_proj", "fwd", 2, 1.), row("down_proj", "wgrad", 1, -2.)
            def attempt(i):
                return store.write_step(tmp, 5, [a, b] if i % 2 else [b, a], metadata={"seed": 2})
            with ThreadPoolExecutor(max_workers=3) as workers:
                paths = list(workers.map(attempt, range(9)))
            self.assertEqual(len(set(paths)), 1)
            folder = paths[0].parent
            self.assertEqual(list(folder.iterdir()), [paths[0]])
            with self.assertRaisesRegex(ValueError, "different data"):
                store.write_step(tmp, 5, [a])
            self.assertEqual(next(store.read_steps(tmp))["metadata"], {"seed": 2})
            with patch.object(store.os, "link", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    store.write_step(tmp, 6, [b])
            self.assertEqual(list(folder.iterdir()), [paths[0]])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                store.write_step(tmp, 6, [a, a])

    def test_report_watermark_rollback_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = [row("q_proj", "fwd", 2, 1.)]
            for step in (20, 1, 10):
                target = store.write_step(tmp, step, records)
            partial = target.parent / ".writing-operator-step-left-by-killed-process"
            partial.write_bytes(b"truncated")
            other = target.parent / "my-notes"
            other.write_text("keep")
            self.assertEqual([r["step"] for r in store.read_steps(tmp, through_step=10)], [1, 10])
            store.prune_after(tmp, 10)
            self.assertFalse(partial.exists())
            self.assertTrue(other.is_file())
            self.assertEqual([r["step"] for r in store.read_steps(tmp)], [1, 10])
            records[0]["raw"]["error_sum"] = 30
            store.write_step(tmp, 20, records)
            self.assertEqual(list(store.read_steps(tmp))[-1]["rows"][0]["raw"]["error_sum"], 30)
            with self.assertRaises((OSError, EOFError, ValueError)):
                target.write_bytes(b"truncated")
                list(store.read_steps(tmp))
            store.prune_after(tmp, 0)
            self.assertEqual(list(store.read_steps(tmp)), [])

    def test_sampled_prefix_bias_is_count_weighted_and_excludes_duplicate_small_bands(self):
        with tempfile.TemporaryDirectory() as tmp:
            initial = [row("down_proj", "fwd", 1, -2.), row("q_proj", "fwd", 1, 3.),
                       row("q_proj", "fwd", 1, 3., band="0-10"), row("down_proj", "wgrad", 9, 9.)]
            final = [row("down_proj", "fwd", 0, 0.), row("q_proj", "fwd", 2, -4.)]
            store.write_step(tmp, 10, initial)
            store.write_step(tmp, 30, final)
            data = list(store.iter_cumulative_bias(tmp))
            def find(step, scope, module=None, operation=None):
                return next(r for r in data if (r["step"], r["scope"], r["module"], r["operation"])
                            == (step, scope, module, operation))
            self.assertAlmostEqual(find(10, "overall")["mean_bias"], 10 / 11)
            all_end = find(30, "overall")
            self.assertEqual(all_end["n"], 13)
            self.assertEqual(all_end["sampled_steps"], 2)
            self.assertAlmostEqual(all_end["mean_bias"], 6 / 13)
            self.assertAlmostEqual(find(30, "operation", operation="fwd")["mean_bias"], -3 / 4)
            self.assertEqual(find(30, "module", "down_proj")["sampled_steps"], 1)
            self.assertEqual(find(30, "module_operation", "down_proj", "wgrad")["error_sum"], 9.)
            state = store.CumulativeBias()
            state.update(10, initial)
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                state.update(10, initial)


if __name__ == "__main__":
    unittest.main()
