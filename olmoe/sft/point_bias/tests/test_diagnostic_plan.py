import unittest

from diagnostic_plan import kl_steps, sample_operators, select_ids


class SamplingPlanTests(unittest.TestCase):
    def test_kl_reuses_validation_and_keeps_final_without_duplicate_steps(self):
        self.assertEqual(kl_steps(3072, 256, 8), [1, 256, 768, 1280, 1536, 2048, 2560, 3072])
        for total in range(1, 25):
            for every in (0, 1, 2, 3, 32):
                for limit in (0, 1, 3, 8, 40):
                    found = kl_steps(total, every, limit)
                    allowed = sorted({1, total} | (set(range(every, total, every)) if every else set()))
                    self.assertEqual(found, sorted(set(found)))
                    self.assertEqual(len(found), min(len(allowed), limit))
                    self.assertTrue(set(found) <= set(allowed))
                    if found:
                        self.assertEqual(found[-1], total)
        self.assertEqual(len(kl_steps(5_000_000_000, 1, 8)), 8)

    def test_operator_default_and_id_bounds(self):
        self.assertEqual(sum(sample_operators({"operator_interval": 64}, i, 3072)
                             for i in range(1, 3073)), 49)
        self.assertEqual(select_ids("all", 3, (0, 1)), [0, 1, 2])
        with self.assertRaises(ValueError):
            select_ids("0,3", 3, (0, 1))
