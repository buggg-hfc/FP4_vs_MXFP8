"""Exercise the standalone pause helper against real Linux flock and pidfd objects."""
from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest

TOOL=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOOL))
from pq_reuse import NVFIX_CODE

OWNER_SCRIPT="""
import fcntl, pathlib, signal, sys, time
directory=pathlib.Path(sys.argv[1])
def finish(*args):
    time.sleep(.2)
    (directory/'finished').touch()
    sys.exit(0)
signal.signal(signal.SIGTERM,finish)
with (directory/'.pq.lock').open('a') as handle:
    fcntl.flock(handle,fcntl.LOCK_EX)
    print('ready',flush=True)
    signal.pause()
"""


@unittest.skipUnless(sys.platform=='linux' and hasattr(os,'pidfd_open') and
                     hasattr(signal,'pidfd_send_signal'),'requires Linux pidfds')
class PauseOld(unittest.TestCase):
    def invoke(self,root):
        return subprocess.run(['bash',str(TOOL/'pause_old_replay.sh'),str(root)],
                              capture_output=True,text=True,timeout=7)

    def test_exact_owner_and_wait_for_release(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            script=root/'run_pseudoquant.py'
            script.write_text(OWNER_SCRIPT)
            (root/'configuration.json').write_text(json.dumps({'code':NVFIX_CODE,'options':{'device':'cuda'}}))
            with subprocess.Popen([sys.executable,'-u',str(script),d],stdout=subprocess.PIPE,text=True) as proc:
                try:
                    self.assertEqual(proc.stdout.readline(),'ready\n')
                    result=self.invoke(root)
                    self.assertEqual(result.returncode,0,result.stderr)
                    self.assertIn(str(proc.pid),result.stdout)
                    self.assertTrue((root/'finished').exists())
                finally:
                    if proc.poll() is None:
                        proc.kill()
            self.assertEqual(self.invoke(root).returncode,0)

    def test_other_owner_other_config_and_free_directory(self):
        for name,code,reason in [('other.py',NVFIX_CODE,'命令与回放主程序不匹配'),
                                 ('run_pseudoquant.py','unknown','继续保留原任务')]:
            with self.subTest(script=name),tempfile.TemporaryDirectory() as d:
                root=Path(d)
                self.assertEqual(self.invoke(root).returncode,0)
                (root/name).write_text(OWNER_SCRIPT)
                (root/'configuration.json').write_text(json.dumps({'code':code,'options':{'device':'cuda'}}))
                with subprocess.Popen([sys.executable,str(root/name),d],stdout=subprocess.PIPE,text=True) as proc:
                    try:
                        self.assertEqual(proc.stdout.readline(),'ready\n')
                        result=self.invoke(root)
                        self.assertNotEqual(result.returncode,0)
                        self.assertIn(reason,result.stderr)
                        self.assertIsNone(proc.poll())
                        self.assertFalse((root/'finished').exists())
                    finally:
                        proc.kill()

if __name__=='__main__':
    unittest.main()
