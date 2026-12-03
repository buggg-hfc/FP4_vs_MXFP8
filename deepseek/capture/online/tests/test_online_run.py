"""End-to-end checks for RAM-backed analysis with split zstd input."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'tests')]

from deepseek_numeric import reader
import run_full_analysis
from test_batch_replay import ATT, MOE, VALUES, fixture, model_expert, read_coverage

RAM_DISK = Path('/dev/shm')
IDENTITY = ('kind', 'run', 'step', 'layer', 'rank', 'component', 'expert', 'role',
            'consumer_role', 'microbatch', 'phase', 'representation')


def json_lines(file):
    return [json.loads(line) for line in file.read_text().splitlines() if line]


def options(root, out, work, workers=1):
    return ['--root', str(root), '--out', str(out), '--work-dir', str(work),
            '--workers', str(workers), '--blas-threads', '1', '--layers-per-batch', '1']


def read_object(objects):
    def load(path, stream):
        return objects[stream.read()]
    return load


@unittest.skipUnless(RAM_DISK.is_dir() and os.access(RAM_DISK, os.W_OK),
                     'requires a writable /dev/shm')
class OnlineAcceptance(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        # Keep inputs and published reports on the project filesystem; /tmp can also be tmpfs.
        test_output_parent = PACKAGE.parent if os.access(PACKAGE.parent, os.W_OK) else None
        self.folder = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=test_output_parent)))
        self.work = Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=RAM_DISK)))
        self.root = self.folder / 'capture'
        self.out = self.folder / 'online'

    def run_online(self, objects, *extra):
        import run_online
        with patch.object(reader, '_load', side_effect=read_object(objects)):
            with contextlib.redirect_stdout(io.StringIO()):
                return run_online.main(options(self.root, self.out, self.work) + list(extra))

    def compare_rows(self, expected, actual):
        def index(rows):
            indexed = {tuple(row.get(field) for field in IDENTITY): row for row in rows}
            self.assertEqual(len(indexed), len(rows), 'duplicate tensor identity')
            return indexed
        legacy, online = index(expected), index(actual)
        self.assertEqual(online.keys(), legacy.keys())
        for key, row in legacy.items():
            with self.subTest(identity=key):
                metrics = online[key]['metrics']
                self.assertEqual({k: metrics[k] for k in row['metrics']}, row['metrics'])
                self.assertEqual(row.get('shape'), online[key].get('shape'))

    def check_public_files(self):
        for path in self.out.rglob('*'):
            self.assertNotIn(path.suffix, {'.pt', '.npy', '.npz', '.zst'}, path)
        for section in ['operands', 'dw_all']:
            report = self.out / section / 'report'
            for row in json_lines(report / 'records.jsonl'):
                self.assertFalse(row.get('latest_file'), row['id'])
                if row.get('chart_js'):
                    self.assertTrue((report / row['chart_js']).is_file(), row['id'])
        self.assertEqual([p for p in self.work.rglob('*') if p.is_file()], [])

    @contextlib.contextmanager
    def verify_tensor_writes(self):
        observed = set()
        def guard(path):
            path = Path(path).resolve()
            if path.suffix in {'.pt', '.npy', '.npz'}:
                self.assertIn(self.work, path.parents, f'tensor written outside tmpfs: {path}')
                observed.add(path.suffix)
        original_open, original_save = Path.open, np.save
        original_memmap = np.lib.format.open_memmap
        original_link = os.link
        def checked_link(source, target, *args, **kwargs):
            guard(target)
            return original_link(source, target, *args, **kwargs)
        def checked_open(path, mode='r', *args, **kwargs):
            if any(flag in mode for flag in ('w', 'x', 'a', '+')):
                guard(path)
            return original_open(path, mode, *args, **kwargs)
        def checked_save(path, *args, **kwargs):
            guard(path)
            return original_save(path, *args, **kwargs)
        def checked_memmap(path, mode='r+', *args, **kwargs):
            if mode != 'r':
                guard(path)
            return original_memmap(path, mode, *args, **kwargs)
        with patch.object(Path, 'open', checked_open), patch.object(np, 'save', checked_save), \
                patch.object(np.lib.format, 'open_memmap', checked_memmap), patch.object(os, 'link', checked_link):
            yield
        self.assertEqual(observed, {'.pt', '.npy'})

    def test_resource_plan_precedes_read_and_publication(self):
        import run_online
        messages = io.StringIO()
        with contextlib.redirect_stdout(messages):
            self.assertEqual(run_online.main(options(self.root, self.out, self.work)+['--plan']), 0)
        self.assertIn('tmpfs', messages.getvalue())
        self.assertFalse(self.out.exists())
        self.assertFalse(any(self.work.iterdir()))

    def test_serial_matches_materialized_and_resumes(self):
        import run_online
        objects = fixture(self.root)
        legacy = self.folder / 'full'
        with patch.object(reader, '_load', side_effect=read_object(objects)), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_full_analysis.main(['--root', str(self.root), '--out', str(legacy),
                                                     '--work-dir', str(self.folder/'full_work')]), 0)
        with self.verify_tensor_writes():
            self.assertEqual(self.run_online(objects), 0)
        operands = Path('operands/report/records.jsonl')
        self.compare_rows(json_lines(legacy/operands), json_lines(self.out/operands))
        replay_rows = [row for f in (legacy/'dw_all').rglob('replay.json')
                       for row in json.loads(f.read_text())['records']]
        online_replay = json_lines(self.out/'dw_all/report/records.jsonl')
        self.compare_rows(replay_rows, online_replay)
        final_sums = [r for r in online_replay if r['kind']=='temporal' and r['step']==15]
        self.assertEqual({r['expert'] for r in final_sums}, {None, 9, 42})
        for row in final_sums:
            if row['component'] == ATT:
                truth = 6*(VALUES.T @ VALUES)
            else:
                truth = 0
                for step in (1, 15):
                    x, g, _ = model_expert(row['expert'], step)
                    truth += 3*(x.T @ g)
            truth = truth.astype(np.float64)
            stats = dict(min=truth.min(), max=truth.max(), mean=truth.mean(),
                         std=truth.std(), rms=np.sqrt(np.mean(truth**2)))
            for label, value in stats.items():
                self.assertAlmostEqual(row['metrics']['temporal_sum_'+label], value)
            self.assertEqual(row['metrics']['temporal_samples'], 2)
        self.assertEqual(json.loads((self.out/'summary.json').read_text())['status'], 'success')
        with patch.object(reader, '_load', side_effect=AssertionError('unexpected second decode')), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_online.main(options(self.root, self.out, self.work)), 0)
        self.check_public_files()

    def test_missing_operand_and_global_expert(self):
        objects = fixture(self.root, missing=True)
        for obj in objects.values():
            ident = obj['identity']
            if (ident['precision'], ident['step'], ident['module']) == ('bf16', 15, MOE):
                obj['metadata']['expert_global_ids'] = [42, 100]
        self.assertNotEqual(self.run_online(objects), 0)
        self.assertEqual(json.loads((self.out/'summary.json').read_text())['status'], 'partial')
        cells = {(r['component'], r['expert']): r for r in read_coverage(self.out/'dw_all')}
        for key, steps in [((ATT, ''), [1]), ((MOE, '9'), [1]),
                           ((MOE, '42'), [1, 15]), ((MOE, '100'), [])]:
            with self.subTest(key=key):
                self.assertEqual(json.loads(cells[key]['matched_steps']), steps)
                self.assertEqual(cells[key]['status']=='complete', len(steps)==2)
        self.check_public_files()

    def test_spawned_workers_match_serial(self):
        # Real archive reader, extractors, workers, BLAS, metric and chart writers.
        # Each subprocess replaces only .pt decoding, as in the single-worker fixture.
        objects = fixture(self.root)
        self.assertEqual(self.run_online(objects), 0)
        expected = {}
        for key, obj in objects.items():
            ident = obj['identity']
            for name in ('weights.pt', 'activation.pt', 'activation_grad.pt'):
                run, step, component = ident['precision'], ident['step'], ident['module']
                member = f'{run}/module_dump/step_{step:04}/rank_0/layer_00/{component}/{name}'
                if hashlib.sha256(member.encode()).hexdigest().encode() == key:
                    expected[key.decode()] = (run, step, component, name)
        self.assertEqual(len(expected), len(objects))
        startup = self.folder/'startup'
        startup.mkdir()
        (startup/'objects.json').write_text(json.dumps(expected))
        (startup/'sitecustomize.py').write_text(textwrap.dedent("""\
            import json
            import multiprocessing
            import os
            from pathlib import Path
            from deepseek_numeric import reader
            from test_batch_replay import dense, expert, MOE
            here = Path(__file__).parent
            objects = json.loads((here/'objects.json').read_text())
            def fixture_load(path, stream):
                run, step, component, name = objects[stream.read().decode()]
                obj = expert(run, step, name) if component == MOE else dense(run, name)
                obj['identity']['step'] = obj['metadata']['step'] = step
                if multiprocessing.current_process().name != 'MainProcess':
                    (here/('pid_' + str(os.getpid()))).touch()
                return obj
            reader._load = fixture_load
            """))
        output = self.folder/'parallel'
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [startup, PACKAGE, PACKAGE/'tests'])),
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        result = subprocess.run([sys.executable, str(PACKAGE/'run_online.py'),
                                 *options(self.root, output, self.work, workers=2)],
                                capture_output=True, text=True, env=env, timeout=150)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertGreaterEqual(len(list(startup.glob('pid_*'))), 2, result.stdout)
        for section in ('operands', 'dw_all'):
            rows = Path(section)/'report/records.jsonl'
            self.compare_rows(json_lines(self.out/rows), json_lines(output/rows))
        self.out = output
        self.check_public_files()


if __name__ == '__main__':
    unittest.main()
