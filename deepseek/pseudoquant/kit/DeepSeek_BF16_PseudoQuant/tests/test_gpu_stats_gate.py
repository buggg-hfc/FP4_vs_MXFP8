"""Reject report mismatches and exercise the production real-sample statistics gate."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TOOL))
from pq_verify_stats import compare_report, fixed_checks

try:
    import torch
except ImportError:
    torch = None


class StatisticsOracle(unittest.TestCase):
    def test_exact_counts_bins_encoding_and_numerical_bounds(self):
        base = {
            "metrics": {"mean": 0., "abs_max": 1., "std": 2., "valid_count": 72,
                        "quantile_source": "bf16-bits", "undefined": None},
            "charts": {"signed_hist": {"x": [-2., 1.], "y": [0., 1.]}}
        }
        close = deepcopy(base)
        close["metrics"].update(mean=2e-16, std=2.+3e-12)
        compare_report(base,close,"cancelled mean")
        for section,key,replacement in (
                ("metrics","valid_count",71),("metrics","quantile_source","sample"),
                ("metrics","undefined",0.),("metrics","std",2.+1e-6),("metrics","mean",1e-12),
                ("charts","signed_hist",{"x":[1.,-2.],"y":[0.,1.]}),
                ("charts","signed_hist",{"x":[-2.,1.],"y":[0.,1.+1e-13]})):
            broken = deepcopy(base)
            broken[section][key] = replacement
            with self.subTest(key=key), self.assertRaises(AssertionError):
                compare_report(base,broken,"broken")


@unittest.skipUnless(torch is not None, 'requires PyTorch')
class CaptureStatisticsGate(unittest.TestCase):
    def test_all_fields_and_fixed_prefixes(self):
        rows = fixed_checks('cpu')
        self.assertEqual(len(rows),11)
        self.assertIn("stats/pair/exact-BF16-ULP-octaves",{r["label"] for r in rows})
        self.assertGreater(sum(r['fields_exact'] for r in rows),2000)
        for mode in ('resident','host'):
            prefixes = [r for r in rows if r.get('accumulator')==mode]
            self.assertEqual(len(prefixes),3)
            self.assertTrue(all(r['coordinates_checked']==629 for r in prefixes))

    def test_compare_all_real_sample_reducers_at_normal_capture_entry(self):
        from pq_cuda_engine import CudaBackend
        from pq_formats import SCHEMES, set_profile
        import pq_formats
        import pq_real_validation as gate
        from run_pseudoquant import locate, stage_selected
        from test_pseudoquant import make_capture, DENSE, STEPS
        import verify_gpu

        self.addCleanup(set_profile,*pq_formats._CURRENT)
        set_profile('sft-v2','fp32')
        with tempfile.TemporaryDirectory(dir='/dev/shm') as temp:
            base = Path(temp)
            source = base/'capture'
            make_capture(source)
            work = base/'work'
            work.mkdir()
            staged=stage_selected(locate(source)[0], work, [(0,0,DENSE)], STEPS)
            _,inputs,origins,skinny,skinny_info = next(gate._real_candidates(staged,STEPS,[]))
            backend = CudaBackend('sft-v2',tile_mib=2,device='cpu')
            result = gate._evaluate(inputs,origins,skinny,skinny_info,STEPS,backend,verify_gpu,stats_device='cpu')
        json.dumps(result, allow_nan=False)
        rows=result['statistics_validation']
        self.assertEqual(len(rows),1+len(SCHEMES)*(len(STEPS)+1))
        self.assertEqual(sum(r.get('coordinates_checked',0)>0 for r in rows),len(STEPS)*len(SCHEMES))
        for gemm in result['gemms']:
            if gemm['output']=='dW':
                self.assertTrue(gemm['resident_reference'])
                for row in gemm['by_scheme'].values():
                    self.assertTrue(row['resident_gemm'])
                    self.assertGreaterEqual(len(row['resident_checks']),6)
