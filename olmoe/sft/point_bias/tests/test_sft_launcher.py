"""Command-line contracts on a shared GPU host; no actual GPU allocation required."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

LAUNCHER = Path(__file__).resolve().parents[1] / "run_sft_h20.sh"

# Exercise actual shell argument construction and deadline/stop Python. Log training
# subprocesses in place of needing an H20 to check the launch contract.
PROBE = '''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
stdin = sys.stdin.read() if args[:1] == ["-"] else ""
if args[:1] == ["-"] and "import math" in stdin:
    sys.argv = [sys.argv[0], *args[1:]]
    exec(stdin)
else:
    with open(os.environ["PROBE_LOG"], "a") as out:
        out.write(json.dumps([args, os.getenv("CUDA_VISIBLE_DEVICES"), os.getenv("HF_HUB_OFFLINE"),
                              os.getenv("OLMOE_SESSION_DEADLINE")]) + "\\n")
    if args[:1] == ["-c"] and "run_finished" in args[1]:
        print(os.getenv("FAKE_FINISHED", "1"))
'''


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        interpreter = base / "env python"
        interpreter.write_text(PROBE)
        interpreter.chmod(0o755)
        self.log = base / "calls.jsonl"
        self.env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG")}
        self.env.update(WGBIAS_BASE=str(base), PYTHON_BIN=str(interpreter), PROBE_LOG=str(self.log))

    def run_launcher(self, *args, **env):
        return subprocess.run(["bash", str(LAUNCHER), *args], text=True,
                              capture_output=True, env={**self.env, **env}, check=False)

    def calls(self):
        return [json.loads(row) for row in self.log.read_text().splitlines()]

    def test_three_gpus_keep_sixteen_and_share_deadline_across_formats(self):
        before = time.time()
        result = self.run_launcher("all", "4,5,6", WINDOW_HOURS="2")
        after = time.time()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertTrue(any(r[0][0] == "sft_data.py" for r in calls))
        train = [r for r in calls if r[0][:2] == ["-m", "torch.distributed.run"]]
        self.assertEqual([r[0][r[0].index("--scheme")+1] for r in train],
                         ["bf16", "mxfp8_train", "hif4_thr_3mm",
                          "nvint4_dy_ts_ue5m3_3mm", "nvfp4_dy_ts_ue5m3_3mm"])
        self.assertEqual(len(set(r[3] for r in train)), 1)
        for args, mask, offline, deadline in train:
            self.assertLessEqual(before + 7200, float(deadline))
            self.assertLessEqual(float(deadline), after + 7200)
            self.assertEqual(args[args.index("--walltime-hours")+1], "2")
            self.assertEqual((mask, offline), ("4,5,6", "1"))
            self.assertIn("--nproc-per-node=3", args)
            self.assertIn("--shadow", args)
            self.assertEqual(args[args.index("--global-batch")+1], "16")
            self.assertEqual(args[args.index("--data-seed")+1], "42")
        self.assertEqual(calls[-1][0][0], "report.py")

    def test_default_and_zero_window_keep_periodic_saves_without_deadline(self):
        for env in ({}, {"WINDOW_HOURS": "0"}):
            with self.subTest(env=env):
                result = self.run_launcher("train", "bf16", "6,7", **env)
                self.assertEqual(result.returncode, 0, result.stderr)
                args, _, _, deadline = self.calls()[-1]
                self.assertFalse(deadline)
                self.assertEqual(float(args[args.index("--walltime-hours")+1]), 0)
                self.assertEqual(args[args.index("--save-every")+1], "20")
                self.assertEqual(args[args.index("--save-minutes")+1], "30")
                self.assertEqual(args[args.index("--resume")+1], "auto")

    def test_inherited_earlier_deadline_applies_with_or_without_window(self):
        inherited = time.time() + 3600
        for env in ({}, {"WINDOW_HOURS": "2"}):
            with self.subTest(env=env):
                result = self.run_launcher("train", "bf16", "2,3",
                                           OLMOE_SESSION_DEADLINE=str(inherited), **env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(float(self.calls()[-1][3]), inherited)

    def test_one_gpu_pauses_pipeline_before_next_format(self):
        result = self.run_launcher("all", CUDA_VISIBLE_DEVICES="7", FAKE_FINISHED="0", SHADOW="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        cmds = [r[0] for r in self.calls()]
        train = [args for args in cmds if "--nproc-per-node=1" in args]
        self.assertEqual(len(train), 1)
        self.assertEqual(train[0][train[0].index("--optimizer-offload")+1], "cpu")
        self.assertIn("--no-shadow", train[0])
        self.assertFalse(any(args[0] == "report.py" for args in cmds))

    def test_reject_unauthorized_or_duplicate_cards_before_opening_runtime(self):
        for args, env in [(("smoke", "2,4"), {"CUDA_VISIBLE_DEVICES": "0,1"}),
                          (("check", "2,2"), {}), (("all",), {})]:
            with self.subTest(args=args):
                self.assertNotEqual(self.run_launcher(*args, **env).returncode, 0)
                self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
