import tempfile
import unittest
from pathlib import Path

import numpy as np

from deepseek_numeric.replay import replay_pairs


class Spool:
    def __init__(self):
        self.budget = 850
        self.used, self.peak = 0, 0

    def put(self, key, a):
        size = a.nbytes+256
        self.used += size
        self.peak = max(self.peak, self.used)
        if self.used > self.budget:
            raise AssertionError("over budget")
        return (key, a.copy(), size)

    def drop(self, saved):
        self.used -= saved[2]

    def get(self, saved):
        return saved[1]


class ReplayTest(unittest.TestCase):
    def test_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = []
            for i in range(4):
                pair = []
                for j, run in enumerate(("bf16","mxfp8")):
                    # Reverse lexical order of estimates to exercise disordered arrival.
                    path = f"{run}/layer_{i if not j else 8-i}/activation.npy"
                    full = root / path
                    full.parent.mkdir(parents=True)
                    np.save(full, np.full(32, i+j, dtype=np.float32))
                    pair.append(dict(key="",representation="stored_float32", dtype="float32", shape=[32],
                                     path=path,id=f"{i}-{j}"))
                tasks.append((i, *pair))
            spool, calls = Spool(), []
            def verify(k, rr, vv, r, v):
                np.testing.assert_array_equal(r, k*np.ones(32))
                np.testing.assert_array_equal(v-r, np.ones(32))
                calls.append(k)
            options = dict(work_dir=root/"tmp", budget=spool.budget, rules=[], metadata_for=lambda path:{},spool=spool)
            self.assertEqual(replay_pairs(root,tasks,on_pair=verify,**options),4)
            self.assertEqual(set(calls),{0,1,2,3})
            self.assertEqual(spool.peak,2*(256+128))
            self.assertEqual(spool.used,0)
            def fail(*unused):
                raise ArithmeticError("injected")
            with self.assertRaisesRegex(ArithmeticError,"injected"):
                replay_pairs(root,tasks,on_pair=fail,**options)
            self.assertEqual(spool.used,0)
            with self.assertRaisesRegex(OSError,"单个张量"):
                replay_pairs(root,tasks,on_pair=verify,**{**options,"budget":100})
            self.assertEqual(spool.used,0)
